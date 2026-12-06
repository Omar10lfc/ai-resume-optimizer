"""Unified document export, measured compaction, and verification gate.

This module owns the full artifact-export policy over a narrow ``RenderEngine``
seam so callers (the LangGraph ``pdf_exporter_node`` and ``server/app.py``
artifact regeneration) share one path with zero engine-branching leakage:

1. Normalize resume typography and strip residual placeholder text once.
2. Parse markdown into ``ResumeData`` once.
3. Select and invoke the primary ``RenderEngine`` adapter
   (``LatexRenderEngine`` or ``ChromiumRenderEngine``), delegating any
   measured multi-tier compaction to ``pdf_verify.run_compaction_tiers``.
4. Fall back across adapters (HTML -> LaTeX -> ``Xhtml2PdfFallbackEngine``) so
   both resume and cover letter PDFs still ship when a primary tool is absent
   or times out, while preserving ``.tex``/``.docx`` side artifacts.
5. Run layout telemetry and the shipped text-layer + geometry verification
   gate (retrying compact LaTeX, then Chromium HTML, or raising
   ``PdfGeometryError`` and removing the invalid file).
"""
from __future__ import annotations

from dataclasses import dataclass
import logging
from pathlib import Path
import re
from typing import Callable, Optional, Protocol

from .ats import compute_ats_match
from .fallback_pdf import _html_to_pdf
from .helpers import _safe_print, normalize_resume_typography
from .pdf_verify import (
    normalize_text,
    pdf_page_count,
    run_compaction_tiers,
    verify_pdf,
)
from .resume_integrity import strip_placeholder_text
from .resume_parser import ResumeData, parse_markdown_resume

logger = logging.getLogger(__name__)


class PdfGeometryError(RuntimeError):
    """Raised when no render engine can produce a PDF passing geometric bounds."""


@dataclass
class EngineRender:
    """Normalized artifact bundle returned by a ``RenderEngine`` adapter."""

    pdf_path: str
    engine_id: str
    pages: int = 0
    compacted: bool = False
    tier: int = 0
    tex_path: str = ""
    docx_path: str = ""
    html_path: str = ""
    overflow_warning: str = ""


class RenderEngine(Protocol):
    """Engine seam implemented by LaTeX, Chromium HTML, and test fakes."""

    engine_id: str

    def is_available(self) -> bool:
        ...

    def render_resume(
        self,
        data: ResumeData,
        output_dir: Path,
        *,
        theme: str = "",
        target_pages: int = 1,
        filename: str = "Optimized_Resume.pdf",
    ) -> Optional[EngineRender]:
        ...

    def compact_resume(
        self,
        data: ResumeData,
        output_dir: Path,
        *,
        theme: str = "",
        target_pages: int = 1,
        filename: str = "Optimized_Resume.pdf",
    ) -> Optional[EngineRender]:
        ...


def _clamp_target_pages(target_pages: int) -> int:
    return max(1, min(2, int(target_pages or 1)))


def _overflow_warning(pages: int, target_pages: int) -> str:
    return (
        f"Optimized resume is {pages} pages after compaction attempt. "
        f"Target is {target_pages} page(s) - trim content in Step 2 review "
        "or hide low-value sections."
    )


class LatexRenderEngine:
    """Adapter around ``agent.latex_render`` (.tex + pdflatex + pandoc)."""

    engine_id = "latex@1"

    def __init__(
        self,
        *,
        render_tex: Optional[Callable[..., str]] = None,
        compile_pdf: Optional[Callable[..., Optional[str]]] = None,
        compile_docx: Optional[Callable[..., Optional[str]]] = None,
        page_counter: Optional[Callable[[object], Optional[int]]] = None,
        baseline_measurer: Optional[Callable[[object], Optional[float]]] = None,
        geometry_checker: Optional[Callable[[object], dict]] = None,
        available: Optional[bool] = None,
    ) -> None:
        self._render_tex = render_tex
        self._compile_pdf = compile_pdf
        self._compile_docx = compile_docx
        self._page_counter = page_counter
        self._baseline_measurer = baseline_measurer
        self._geometry_checker = geometry_checker
        self._available = available

    def is_available(self) -> bool:
        if self._available is not None:
            return bool(self._available)
        from . import latex_render as lr
        return bool(lr.HAVE_PDFLATEX)

    def _tex_renderer(self):
        if self._render_tex is not None:
            return self._render_tex
        from . import latex_render as lr
        return lr.render_resume_tex

    def _pdf_compiler(self):
        if self._compile_pdf is not None:
            return self._compile_pdf
        from . import latex_render as lr
        return lr.latex_to_pdf

    def _docx_compiler(self):
        if self._compile_docx is not None:
            return self._compile_docx
        from . import latex_render as lr
        return lr.latex_to_docx

    def compact_resume(
        self,
        data: ResumeData,
        output_dir: Path,
        *,
        theme: str = "",
        target_pages: int = 1,
        filename: str = "Optimized_Resume.pdf",
    ) -> Optional[EngineRender]:
        from . import latex_render as lr

        target_pages = _clamp_target_pages(target_pages)
        output_dir = Path(output_dir)
        render_tex = self._tex_renderer()
        result = run_compaction_tiers(
            render_tier=lambda tier: render_tex(data, compact=True, compact_tier=tier),
            compile_probe=self._pdf_compiler(),
            output_dir=output_dir,
            filename=filename,
            probe_prefix="__compact_tier",
            bottom_stop=lr._COMPACT_BOTTOM_STOP,
            target_pages=target_pages,
            page_counter=self._page_counter,
            baseline_measurer=self._baseline_measurer,
            geometry_checker=self._geometry_checker,
        )
        if result is None:
            return None

        output_dir.mkdir(mode=0o700, parents=True, exist_ok=True)
        tex_file = output_dir / "Optimized_Resume.tex"
        tex_file.write_text(result["source"], encoding="utf-8")
        compact_docx = self._docx_compiler()(
            result["source"], output_dir, "Optimized_Resume.docx"
        )
        return EngineRender(
            pdf_path=result["pdf_path"],
            engine_id=self.engine_id,
            pages=result["pages"],
            compacted=True,
            tier=result["tier"],
            tex_path=str(tex_file),
            docx_path=compact_docx or "",
        )

    def render_resume(
        self,
        data: ResumeData,
        output_dir: Path,
        *,
        theme: str = "",
        target_pages: int = 1,
        filename: str = "Optimized_Resume.pdf",
    ) -> EngineRender:
        target_pages = _clamp_target_pages(target_pages)
        output_dir = Path(output_dir)
        count_pages = self._page_counter or pdf_page_count

        tex_path = ""
        pdf_path: Optional[str] = None
        docx_path: Optional[str] = None
        pages = 0
        compacted = False
        tier = 0
        warning = ""
        try:
            tex_content = self._tex_renderer()(data)
            if tex_content:
                output_dir.mkdir(mode=0o700, parents=True, exist_ok=True)
                tex_file = output_dir / "Optimized_Resume.tex"
                tex_file.write_text(tex_content, encoding="utf-8")
                tex_path = str(tex_file)

            pdf_path = self._pdf_compiler()(tex_content, output_dir, filename)
            docx_path = self._docx_compiler()(
                tex_content, output_dir, "Optimized_Resume.docx"
            )

            if pdf_path:
                pages = int(count_pages(pdf_path) or 0)
                if pages and pages > target_pages:
                    _safe_print(
                        f"   [LaTeX] Compiled {pages} pages (target={target_pages}) - "
                        "trying auto-compact tiers (airy first)."
                    )
                    tiered = self.compact_resume(
                        data,
                        output_dir,
                        target_pages=target_pages,
                        filename=filename,
                    )
                    if tiered is not None:
                        pdf_path = tiered.pdf_path
                        if tiered.docx_path:
                            docx_path = tiered.docx_path
                        if tiered.tex_path:
                            tex_path = tiered.tex_path
                        compacted = True
                        pages = tiered.pages
                        tier = tiered.tier
                        _safe_print(
                            f"   [LaTeX] Adopted auto-compact tier {tiered.tier} "
                            f"({'airy' if tiered.tier == 1 else 'tight'} spacing)."
                        )
                    else:
                        warning = _overflow_warning(pages, target_pages)
                        _safe_print(f"   [WARN] {warning}")
        except Exception as exc:
            _safe_print(f"   [LaTeX Render] Error: {exc}. Falling back to HTML→PDF for resume.")

        return EngineRender(
            pdf_path=pdf_path or "",
            engine_id=self.engine_id,
            pages=pages,
            compacted=compacted,
            tier=tier,
            tex_path=tex_path,
            docx_path=docx_path or "",
            html_path="",
            overflow_warning=warning,
        )


class ChromiumRenderEngine:
    """Adapter around ``agent.html_render`` with LaTeX/DOCX side artifacts."""

    engine_id = "html-chromium@1"

    def __init__(
        self,
        *,
        render_html: Optional[Callable[..., str]] = None,
        compile_pdf: Optional[Callable[..., Optional[str]]] = None,
        render_tex: Optional[Callable[..., str]] = None,
        compile_docx: Optional[Callable[..., Optional[str]]] = None,
        page_counter: Optional[Callable[[object], Optional[int]]] = None,
        baseline_measurer: Optional[Callable[[object], Optional[float]]] = None,
        geometry_checker: Optional[Callable[[object], dict]] = None,
        available: Optional[bool] = None,
        browser_path: Optional[str] = None,
        print_runner=None,
        timeout: float = 90,
        tiers_fn: Optional[Callable[..., Optional[dict]]] = None,
    ) -> None:
        self._render_html = render_html
        self._compile_pdf = compile_pdf
        self._render_tex = render_tex
        self._compile_docx = compile_docx
        self._page_counter = page_counter
        self._baseline_measurer = baseline_measurer
        self._geometry_checker = geometry_checker
        self._available = available
        self._browser_path = browser_path
        self._print_runner = print_runner
        self._timeout = timeout
        self._tiers_fn = tiers_fn

    def is_available(self) -> bool:
        if self._available is not None:
            return bool(self._available)
        if self._browser_path is not None:
            return bool(self._browser_path)
        from . import html_render as hr
        return bool(hr.HAVE_BROWSER)

    def _resolve_theme(self, theme: str) -> str:
        from . import html_render as hr
        return theme if theme in hr.THEMES else hr.DEFAULT_THEME

    def _html_renderer(self):
        if self._render_html is not None:
            return self._render_html
        from . import html_render as hr
        return hr.render_resume_html

    def _compile_html(self, page_html: str, output_dir: Path, filename: str) -> Optional[str]:
        if self._compile_pdf is not None:
            return self._compile_pdf(page_html, output_dir, filename)
        from . import html_render as hr
        if self._browser_path is None and self._print_runner is None:
            return hr.html_to_pdf(page_html, output_dir, filename, timeout=self._timeout)
        return hr.html_to_pdf(
            page_html,
            output_dir,
            filename,
            timeout=self._timeout,
            browser_path=self._browser_path,
            print_runner=self._print_runner,
        )

    def _probe_tiers(
        self,
        data: ResumeData,
        output_dir: Path,
        *,
        theme: str,
        target_pages: int,
        filename: str,
    ) -> Optional[dict]:
        from . import html_render as hr

        resolved_theme = self._resolve_theme(theme)
        if self._tiers_fn is not None:
            return self._tiers_fn(
                data,
                output_dir,
                filename=filename,
                theme=resolved_theme,
                target_pages=target_pages,
            )
        render_html = self._html_renderer()
        result = run_compaction_tiers(
            render_tier=lambda t: render_html(data, density=t, theme=resolved_theme),
            compile_probe=self._compile_html,
            output_dir=output_dir,
            filename=filename,
            probe_prefix="__density_tier",
            bottom_stop=hr._HTML_BOTTOM_STOP,
            target_pages=target_pages,
            page_counter=self._page_counter,
            baseline_measurer=self._baseline_measurer,
            geometry_checker=self._geometry_checker,
        )
        if result is None:
            return None
        return {
            "pdf_path": result["pdf_path"],
            "html": result["source"],
            "density": result["tier"],
            "pages": result["pages"],
        }

    def compact_resume(
        self,
        data: ResumeData,
        output_dir: Path,
        *,
        theme: str = "",
        target_pages: int = 1,
        filename: str = "Optimized_Resume.pdf",
    ) -> Optional[EngineRender]:
        output_dir = Path(output_dir)
        target_pages = _clamp_target_pages(target_pages)
        tiered = self._probe_tiers(
            data,
            output_dir,
            theme=theme,
            target_pages=target_pages,
            filename=filename,
        )
        if not tiered:
            return None
        html_path = ""
        try:
            preview_file = output_dir / "Optimized_Resume.html"
            preview_file.write_text(tiered["html"], encoding="utf-8")
            html_path = str(preview_file)
        except Exception as exc:
            _safe_print(f"   [HTML] Preview artifact skipped: {exc}")
        return EngineRender(
            pdf_path=tiered["pdf_path"],
            engine_id=self.engine_id,
            pages=int(tiered.get("pages") or 0),
            compacted=True,
            tier=int(tiered.get("density") or 0),
            html_path=html_path,
        )

    def render_resume(
        self,
        data: ResumeData,
        output_dir: Path,
        *,
        theme: str = "",
        target_pages: int = 1,
        filename: str = "Optimized_Resume.pdf",
    ) -> Optional[EngineRender]:
        from . import html_render as hr

        resolved_theme = self._resolve_theme(theme)
        target_pages = _clamp_target_pages(target_pages)
        output_dir = Path(output_dir)
        count_pages = self._page_counter or pdf_page_count
        render_html = self._html_renderer()
        try:
            base_html = render_html(data, theme=resolved_theme)
            resume_pdf_path = self._compile_html(base_html, output_dir, filename)
            if not resume_pdf_path:
                return None

            resume_pages = int(count_pages(resume_pdf_path) or 0)
            compacted = False
            warning = ""
            density_used = 0
            adopted_html = base_html
            if resume_pages and resume_pages > target_pages:
                _safe_print(
                    f"   [HTML] Rendered {resume_pages} pages (target={target_pages}) - "
                    "trying density tiers (airy-tight first)."
                )
                tiered = self._probe_tiers(
                    data,
                    output_dir,
                    theme=resolved_theme,
                    target_pages=target_pages,
                    filename=filename,
                )
                if tiered:
                    resume_pdf_path = tiered["pdf_path"]
                    compacted = True
                    resume_pages = int(tiered["pages"] or 0)
                    density_used = int(tiered["density"] or 0)
                    adopted_html = tiered["html"]
                    _safe_print(
                        f"   [HTML] Adopted density tier {density_used} "
                        "(tighter typography)."
                    )
                else:
                    warning = _overflow_warning(resume_pages, target_pages)
                    _safe_print(f"   [WARN] {warning}")

            # Persist the adopted HTML page so preview matches the printed PDF.
            html_path = ""
            try:
                preview_file = output_dir / "Optimized_Resume.html"
                preview_file.write_text(adopted_html, encoding="utf-8")
                html_path = str(preview_file)
            except Exception as exc:
                _safe_print(f"   [HTML] Preview artifact skipped: {exc}")

            # Keep .tex and .docx side artifacts generated from the same parsed data.
            tex_path = ""
            docx_path: Optional[str] = None
            try:
                from . import latex_render as lr

                tex_renderer = self._render_tex or lr.render_resume_tex
                docx_compiler = self._compile_docx or lr.latex_to_docx
                tex_content = tex_renderer(data)
                if tex_content:
                    output_dir.mkdir(mode=0o700, parents=True, exist_ok=True)
                    tex_file = output_dir / "Optimized_Resume.tex"
                    tex_file.write_text(tex_content, encoding="utf-8")
                    tex_path = str(tex_file)
                    docx_path = docx_compiler(
                        tex_content, output_dir, "Optimized_Resume.docx"
                    )
            except Exception as exc:
                _safe_print(f"   [HTML] .tex/DOCX side artifacts skipped: {exc}")

            _safe_print(
                f"   [Renderer] HTML theme '{resolved_theme}' (Chromium), "
                f"density tier {density_used} (0 = base)."
            )
            return EngineRender(
                pdf_path=resume_pdf_path,
                engine_id=hr.HTML_RENDERER_VERSION,
                pages=resume_pages,
                compacted=compacted,
                tier=density_used,
                tex_path=tex_path,
                docx_path=docx_path or "",
                html_path=html_path,
                overflow_warning=warning,
            )
        except Exception as exc:
            _safe_print(f"   [HTML Render] Error: {exc}. Falling back to LaTeX.")
            return None


class Xhtml2PdfFallbackEngine:
    """Last-resort xhtml2pdf engine used for cover letters and resume fallback."""

    engine_id = "xhtml2pdf@1"

    def __init__(
        self,
        *,
        render_pdf: Optional[Callable[..., str]] = None,
        page_counter: Optional[Callable[[object], Optional[int]]] = None,
    ) -> None:
        self._render_pdf = render_pdf or _html_to_pdf
        self._page_counter = page_counter or pdf_page_count

    def render_markdown(
        self,
        markdown_text: str,
        output_dir: Path,
        filename: str,
        title: str,
    ) -> str:
        return self._render_pdf(markdown_text, filename, title, output_dir) or ""

    def count_pages(self, pdf_path: str) -> int:
        if not pdf_path:
            return 0
        return int(self._page_counter(pdf_path) or 0)


def resume_required_literals(
    resume_text: str,
    job_text: str = "",
    *,
    data: Optional[ResumeData] = None,
    ats_matcher: Optional[Callable[[str, str], dict]] = None,
) -> list[str]:
    """Name, email, and up to three literal ATS-credited keywords."""
    literals: list[str] = []
    try:
        parsed = data if data is not None else parse_markdown_resume(resume_text)
        name = (parsed.contact.name or "").strip()
        if name:
            literals.append(name)
        email = re.search(
            r"[\w.+-]+@[\w-]+\.[\w.-]+",
            parsed.contact.details or resume_text or "",
        )
        if email:
            literals.append(email.group(0))
    except Exception:
        pass
    if job_text:
        matcher = ats_matcher or compute_ats_match
        try:
            match = matcher(job_text, resume_text)
            haystack = normalize_text(resume_text)
            for row in match.get("keywords", []):
                keyword = str(row.get("keyword") or "")
                if (
                    row.get("found")
                    and row.get("method") in {"exact", "stem", "synonym"}
                    and len(keyword) >= 3
                    and normalize_text(keyword) in haystack
                ):
                    literals.append(keyword)
                if len(literals) >= 5:
                    break
        except Exception:
            pass
    return literals


def verify_exported_pdfs(
    resume_pdf: str,
    cover_pdf: str,
    literals: list[str],
    expected_resume_pages: int = 1,
    *,
    verifier: Optional[Callable[..., dict]] = None,
) -> list[dict]:
    """Read both shipped PDFs back into one flat check list for the UI."""
    check_pdf = verifier or verify_pdf
    checks: list[dict] = []
    for target, path, expected, required in (
        ("resume", resume_pdf, expected_resume_pages, literals),
        ("cover", cover_pdf, 1, ()),
    ):
        if not path or not Path(path).exists():
            continue
        result = check_pdf(
            path,
            expected_pages=expected,
            required_literals=required,
        )
        failed = [c for c in result["checks"] if not c["ok"]]
        if failed:
            from .tracing import _redact_pii
            _safe_print(
                f"   [PDF verify] {target}: "
                + "; ".join(f"{c['name']}: {_redact_pii(c['detail'])}" for c in failed)
            )
        checks.extend({"target": target, **check} for check in result["checks"])
    return checks


def _select_and_render_primary(
    data: ResumeData,
    request_dir: Path,
    *,
    mode: str,
    theme: str,
    target_pages: int,
    latex_engine: RenderEngine,
    html_engine: RenderEngine,
) -> Optional[EngineRender]:
    if mode == "latex":
        return latex_engine.render_resume(
            data, request_dir, target_pages=target_pages
        )
    if mode == "html" or (mode == "auto" and theme not in ("", "classic")):
        if mode == "html" or html_engine.is_available():
            result = html_engine.render_resume(
                data, request_dir, theme=theme, target_pages=target_pages
            )
            if result is not None:
                return result
    return latex_engine.render_resume(
        data, request_dir, target_pages=target_pages
    )


def _measure_layout(
    resume_pdf: str,
    cover_path: str,
    *,
    layout_measurer: Optional[Callable[[str], list[dict]]] = None,
) -> list[dict]:
    if layout_measurer is None:
        from . import verify_layout as vl
        layout_measurer = vl.measure_pdf_layout

    findings: list[dict] = []
    for target, path in (("resume", resume_pdf), ("cover", cover_path)):
        if not path:
            continue
        from .tracing import _redact_pii
        for finding in layout_measurer(path):
            _safe_print(
                f"   [PDF layout] {target} {finding['kind']}: "
                f"{_redact_pii(finding['detail'])}"
            )
            findings.append({"target": target, **finding})
    return findings


def _geometry_failure(checks: list[dict]) -> Optional[dict]:
    return next(
        (
            c for c in checks
            if c.get("target") == "resume"
            and c.get("name") == "geometry"
            and not c.get("ok")
        ),
        None,
    )


def _enforce_geometry_gate(
    rendered: EngineRender,
    data: ResumeData,
    cover_path: str,
    literals: list[str],
    request_dir: Path,
    *,
    mode: str,
    theme: str,
    target_pages: int,
    effective_expected: int,
    latex_engine: RenderEngine,
    html_engine: RenderEngine,
    verifier: Optional[Callable[..., dict]] = None,
) -> tuple[EngineRender, list[dict]]:
    gate_checks: list[dict] = []
    resume_pdf = rendered.pdf_path
    pdf_checks = verify_exported_pdfs(
        resume_pdf,
        cover_path,
        literals,
        expected_resume_pages=effective_expected,
        verifier=verifier,
    )
    geom_fail = _geometry_failure(pdf_checks)
    if not (geom_fail and resume_pdf):
        return rendered, pdf_checks

    # Step 1: retry compact LaTeX if not yet compacted (margins expand slightly).
    if rendered.engine_id == "latex@1" and not rendered.compacted:
        gate_checks.append({
            "target": "resume",
            "name": "render_retry",
            "ok": True,
            "detail": f"LaTeX geometry failed ({geom_fail['detail']}); retrying compact tiers",
        })
        try:
            tiered = latex_engine.compact_resume(
                data, request_dir, target_pages=target_pages
            )
            if tiered and tiered.pdf_path:
                rendered = EngineRender(
                    pdf_path=tiered.pdf_path,
                    engine_id=rendered.engine_id,
                    pages=tiered.pages or rendered.pages,
                    compacted=True,
                    tier=tiered.tier,
                    tex_path=tiered.tex_path or rendered.tex_path,
                    docx_path=tiered.docx_path or rendered.docx_path,
                    html_path=rendered.html_path,
                    overflow_warning=rendered.overflow_warning,
                )
                pdf_checks = verify_exported_pdfs(
                    rendered.pdf_path,
                    cover_path,
                    literals,
                    expected_resume_pages=effective_expected,
                    verifier=verifier,
                )
                geom_fail = _geometry_failure(pdf_checks)
        except Exception as exc:
            gate_checks.append({
                "target": "resume",
                "name": "render_retry",
                "ok": False,
                "detail": f"LaTeX compact retry failed: {exc}",
            })

    # Step 2: if geometry still fails on LaTeX, fall back to HTML classic/theme.
    if (
        geom_fail
        and mode != "latex"
        and rendered.engine_id == "latex@1"
        and html_engine.is_available()
    ):
        fb_theme = theme or "classic"
        html_out = html_engine.render_resume(
            data, request_dir, theme=fb_theme, target_pages=target_pages
        )
        if html_out and html_out.pdf_path:
            gate_checks.append({
                "target": "resume",
                "name": "engine_fallback",
                "ok": True,
                "detail": (
                    f"LaTeX failed geometry ({geom_fail['detail']}); "
                    f"fell back to HTML ({fb_theme})"
                ),
            })
            rendered = html_out
            pdf_checks = verify_exported_pdfs(
                rendered.pdf_path,
                cover_path,
                literals,
                expected_resume_pages=effective_expected,
                verifier=verifier,
            )
            geom_fail = _geometry_failure(pdf_checks)
        else:
            gate_checks.append({
                "target": "resume",
                "name": "engine_fallback",
                "ok": False,
                "detail": (
                    f"LaTeX failed geometry ({geom_fail['detail']}) "
                    "and HTML fallback produced no PDF"
                ),
            })

    # Step 3: hard block if neither engine passed geometric bounds.
    if geom_fail:
        Path(rendered.pdf_path).unlink(missing_ok=True)
        rendered.pdf_path = ""
        raise PdfGeometryError(
            "Resume PDF failed geometric layout bounds and could not be "
            f"exported cleanly: {geom_fail['detail']}"
        )

    return rendered, [*gate_checks, *pdf_checks]


def export_documents(
    resume_text: str,
    cover_text: str,
    request_dir: Path,
    theme: str = "",
    job_text: str = "",
    target_pages: int = 1,
    input_pages: int = 0,
    has_human_notes: bool = False,
    *,
    renderer_mode: Optional[str] = None,
    latex_engine: Optional[RenderEngine] = None,
    html_engine: Optional[RenderEngine] = None,
    fallback_engine: Optional[Xhtml2PdfFallbackEngine] = None,
    verifier: Optional[Callable[..., dict]] = None,
    layout_measurer: Optional[Callable[[str], list[dict]]] = None,
    required_literals_fn: Optional[Callable[[str, str], list[str]]] = None,
) -> dict:
    """Render the optimized resume and cover letter into ``request_dir``.

    Normalizes typography and strips placeholder artifacts once, parses the
    markdown resume once, routes through the configured ``RenderEngine`` seam
    with deterministic fallbacks, checks layout telemetry, and enforces the
    post-render verification/geometry gate.
    """
    from . import config

    request_dir = Path(request_dir)
    target_pages = _clamp_target_pages(target_pages)
    normalized_resume, _ = strip_placeholder_text(
        normalize_resume_typography(resume_text or "")
    )
    data = parse_markdown_resume(normalized_resume)

    mode = renderer_mode if renderer_mode is not None else config.RESUME_RENDERER
    tex_adapter = latex_engine or LatexRenderEngine()
    html_adapter = html_engine or ChromiumRenderEngine()
    fb_adapter = fallback_engine or Xhtml2PdfFallbackEngine()

    rendered = _select_and_render_primary(
        data,
        request_dir,
        mode=mode,
        theme=theme,
        target_pages=target_pages,
        latex_engine=tex_adapter,
        html_engine=html_adapter,
    )

    if rendered is None or not rendered.pdf_path:
        fallback_pdf = fb_adapter.render_markdown(
            normalized_resume, request_dir, "Optimized_Resume.pdf", "Resume"
        )
        fallback_pages = (
            rendered.pages
            if rendered is not None and rendered.pages
            else fb_adapter.count_pages(fallback_pdf)
        )
        rendered = EngineRender(
            pdf_path=fallback_pdf,
            engine_id=fb_adapter.engine_id,
            pages=fallback_pages,
            compacted=rendered.compacted if rendered is not None else False,
            tier=rendered.tier if rendered is not None else 0,
            tex_path=rendered.tex_path if rendered is not None else "",
            docx_path=rendered.docx_path if rendered is not None else "",
            html_path="",
            overflow_warning=rendered.overflow_warning if rendered is not None else "",
        )

    cover_path = fb_adapter.render_markdown(
        cover_text, request_dir, "Cover_Letter.pdf", "Cover Letter"
    )
    layout_findings = _measure_layout(
        rendered.pdf_path, cover_path, layout_measurer=layout_measurer
    )

    shipped_pages = int(rendered.pages or 0)
    effective_expected = target_pages
    expanded_from_notes = False
    if shipped_pages > target_pages:
        if target_pages == 1 and has_human_notes and shipped_pages == 2:
            effective_expected = 2
            expanded_from_notes = True
            rendered.overflow_warning = "Added content moved this to 2 pages."
        elif shipped_pages > 2:
            rendered.overflow_warning = (
                f"Optimized resume is {shipped_pages} pages (exceeds hard 2-page cap). "
                "Trim content before exporting."
            )

    literals = (
        required_literals_fn(normalized_resume, job_text)
        if required_literals_fn is not None
        else resume_required_literals(normalized_resume, job_text, data=data)
    )
    rendered, pdf_checks = _enforce_geometry_gate(
        rendered,
        data,
        cover_path,
        literals,
        request_dir,
        mode=mode,
        theme=theme,
        target_pages=target_pages,
        effective_expected=effective_expected,
        latex_engine=tex_adapter,
        html_engine=html_adapter,
        verifier=verifier,
    )

    shipped_pages = int(rendered.pages or shipped_pages or 0)
    if target_pages != 1 or expanded_from_notes or shipped_pages > target_pages:
        target_ok = (shipped_pages == 0) or (
            shipped_pages <= 2 and shipped_pages <= effective_expected
        )
        detail = (
            f"input={input_pages or 'text/unknown'}p, "
            f"target={target_pages}p, output={shipped_pages}p"
        )
        if expanded_from_notes:
            detail += " — Added content moved this to 2 pages."
        pdf_checks = [
            {
                "target": "resume",
                "name": "page_target",
                "ok": target_ok,
                "detail": detail,
            },
            *pdf_checks,
        ]

    return {
        "resume_pdf_path": rendered.pdf_path or "",
        "cover_letter_pdf_path": cover_path,
        "resume_docx_path": rendered.docx_path or "",
        "resume_tex_path": rendered.tex_path or "",
        "resume_html_path": rendered.html_path or "",
        "resume_pages": rendered.pages or 0,
        "target_pages": effective_expected,
        "input_pages": input_pages,
        "page_target_expanded": expanded_from_notes,
        "resume_compacted": rendered.compacted,
        "page_overflow_warning": rendered.overflow_warning or "",
        "render_engine": rendered.engine_id or "",
        "pdf_checks": pdf_checks,
        "layout_findings": layout_findings,
    }


__all__ = [
    "ChromiumRenderEngine",
    "EngineRender",
    "LatexRenderEngine",
    "PdfGeometryError",
    "RenderEngine",
    "Xhtml2PdfFallbackEngine",
    "export_documents",
    "resume_required_literals",
    "run_compaction_tiers",
    "verify_exported_pdfs",
]
