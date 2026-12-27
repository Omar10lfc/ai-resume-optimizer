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
import unicodedata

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

PAPER_SIZES = frozenset({"letter", "a4"})
DEFAULT_PAPER_SIZE = "letter"
LATEX_TEMPLATES = frozenset({"jake", "r3sume-modern", "r3sume-classic"})
DEFAULT_LATEX_TEMPLATE = "jake"

_WINDOWS_RESERVED_NAMES = frozenset(
    {"CON", "PRN", "AUX", "NUL"}
    | {f"COM{i}" for i in range(1, 10)}
    | {f"LPT{i}" for i in range(1, 10)}
)
_FILENAME_TRANSLIT = str.maketrans({
    "\u00df": "ss",
    "\u00e6": "ae",
    "\u00c6": "AE",
    "\u00f8": "o",
    "\u00d8": "O",
    "\u0142": "l",
    "\u0141": "L",
    "\u0111": "d",
    "\u0110": "D",
    "\u0153": "oe",
    "\u0152": "OE",
})
_NOISE_SEGMENT_RE = re.compile(
    r"^(?:remote|hybrid|on-?site|onsite|full-?time|part-?time|contract|worldwide|global|anywhere)$",
    re.IGNORECASE,
)


def resolve_paper_size(paper_size: str | None) -> str:
    """Normalize paper size to ``letter`` or ``a4`` (default ``letter``)."""
    norm = (paper_size or "").strip().lower()
    return norm if norm in PAPER_SIZES else DEFAULT_PAPER_SIZE


def resolve_latex_template(latex_template: str | None) -> str:
    """Normalize LaTeX template id (default ``jake``)."""
    norm = (latex_template or "").strip().lower()
    return norm if norm in LATEX_TEMPLATES else DEFAULT_LATEX_TEMPLATE


def sanitize_filename_segment(value: str | None, *, max_len: int = 40) -> str:
    """Convert arbitrary text into a safe ASCII hyphen-separated filename segment."""
    if not value:
        return ""
    text = str(value).translate(_FILENAME_TRANSLIT)
    text = unicodedata.normalize("NFKD", text)
    text = "".join(ch for ch in text if unicodedata.category(ch) != "Mn")
    text = re.sub(r"[\x00-\x1f\x7f]+", "-", text)
    text = re.sub(r"[^A-Za-z0-9]+", "-", text)
    text = text.strip("-")
    if not text:
        return ""
    if text.upper() in _WINDOWS_RESERVED_NAMES:
        return ""
    if len(text) > max_len:
        text = text[:max_len].rstrip("-")
    if text.upper() in _WINDOWS_RESERVED_NAMES:
        return ""
    return text


def _looks_like_prose(line: str) -> bool:
    words = line.split()
    if len(words) > 10:
        return True
    if line.endswith(".") and len(words) > 5:
        return True
    if re.match(r"^(?:we\s+are|about\s+|join\s+|overview|summary|description|requirements|responsibilities|location\s*:)", line, re.IGNORECASE):
        return True
    return False


def extract_role_and_company(job_text: str | None) -> tuple[str, str]:
    """Best-effort extraction of ``(role, company)`` from a job posting header."""
    if not job_text:
        return "", ""
    lines = [ln.strip() for ln in str(job_text).splitlines() if ln.strip()][:12]
    if not lines:
        return "", ""

    role = ""
    company = ""
    for ln in lines:
        m_role = re.match(r"^(?:job\s*title|role|position)\s*:\s*(.+)$", ln, re.IGNORECASE)
        if m_role and not role:
            cand = m_role.group(1).strip()
            if not _looks_like_prose(cand) and len(cand.split()) <= 8:
                role = cand
            continue
        m_comp = re.match(r"^(?:company|organization|employer)\s*:\s*(.+)$", ln, re.IGNORECASE)
        if m_comp and not company:
            cand = m_comp.group(1).strip()
            if not _looks_like_prose(cand) and len(cand.split()) <= 6:
                company = cand
    if role or company:
        return role, company

    first = lines[0]
    if re.match(r"^(?:https?://|www\.)", first, re.IGNORECASE):
        return "", ""

    m_at = re.match(r"^(.+?)\s+(?:at|@)\s+(.+)$", first, re.IGNORECASE)
    if m_at:
        cand_role, cand_comp = m_at.group(1).strip(), m_at.group(2).strip()
        if not _looks_like_prose(cand_role) and len(cand_comp.split()) <= 6:
            return cand_role, cand_comp

    parts = [p.strip() for p in re.split(r"\s+(?:[-–—|])\s+", first) if p.strip()]
    if len(parts) >= 2:
        parts = [p for p in parts if not _NOISE_SEGMENT_RE.match(p)]
        if len(parts) >= 2 and not _looks_like_prose(parts[0]) and len(parts[1].split()) <= 6:
            return parts[0], parts[1]
        if len(parts) == 1 and not _looks_like_prose(parts[0]):
            return parts[0], ""

    if _looks_like_prose(first) or len(first) > 65 or len(first.split()) > 8 or ":" in first:
        return "", ""
    role = first
    if len(lines) >= 2:
        second = lines[1]
        if (
            not _looks_like_prose(second)
            and not re.match(r"^(?:https?://|www\.)", second, re.IGNORECASE)
            and ":" not in second
            and len(second) <= 45
            and len(second.split()) <= 5
            and not _NOISE_SEGMENT_RE.match(second)
        ):
            company = second
    return role, company


def build_export_filenames(candidate_name: str | None, job_text: str | None) -> dict[str, str]:
    """Build recruiter-ready ASCII filenames for resume and cover-letter artifacts."""
    raw_name = (candidate_name or "").strip()
    if raw_name.lower() == "candidate":
        raw_name = ""
    raw_role, raw_company = extract_role_and_company(job_text)

    name_seg = sanitize_filename_segment(raw_name, max_len=36)
    role_seg = sanitize_filename_segment(raw_role, max_len=40)
    company_seg = sanitize_filename_segment(raw_company, max_len=28)

    segments = [s for s in (name_seg, role_seg, company_seg) if s]
    stem = "-".join(segments)
    max_stem_len = 102  # keeps f"{stem}-Cover-Letter.html" <= 120 chars
    if len(stem) > max_stem_len:
        stem = stem[:max_stem_len].rstrip("-")

    resume_stem = stem or "Resume"
    cover_stem = f"{stem}-Cover-Letter" if stem else "Cover-Letter"
    return {
        "resume_pdf": f"{resume_stem}.pdf",
        "resume_docx": f"{resume_stem}.docx",
        "resume_tex": f"{resume_stem}.tex",
        "resume_html": f"{resume_stem}.html",
        "cover_pdf": f"{cover_stem}.pdf",
        "cover_tex": f"{cover_stem}.tex",
    }


def build_content_disposition(filename: str) -> str:
    """Build a safe ASCII ``Content-Disposition: attachment`` header value."""
    raw = str(filename or "").replace("\r", "").replace("\n", "")
    raw = re.sub(r"[\x00-\x1f\x7f]+", "", raw)
    # Take basename across both POSIX and Windows separators.
    base = raw.replace("\\", "/").rsplit("/", 1)[-1]
    base = base.strip().strip('"').strip("'")
    if "." in base:
        stem_raw, ext_raw = base.rsplit(".", 1)
        stem_ascii = "".join(
            ch for ch in unicodedata.normalize("NFKD", stem_raw.translate(_FILENAME_TRANSLIT))
            if unicodedata.category(ch) != "Mn"
        )
        stem = re.sub(r"[^A-Za-z0-9_-]+", "-", stem_ascii).strip("-_")[:100].rstrip("-_")
        if not stem or stem.upper() in _WINDOWS_RESERVED_NAMES:
            stem = "download"
        ext = re.sub(r"[^A-Za-z0-9]+", "", ext_raw)[:10].lower()
        safe = f"{stem}.{ext}" if ext else stem
    else:
        stem_ascii = "".join(
            ch for ch in unicodedata.normalize("NFKD", base.translate(_FILENAME_TRANSLIT))
            if unicodedata.category(ch) != "Mn"
        )
        stem = re.sub(r"[^A-Za-z0-9_-]+", "-", stem_ascii).strip("-_")[:110].rstrip("-_")
        safe = stem if stem and stem.upper() not in _WINDOWS_RESERVED_NAMES else "download"
    return f'attachment; filename="{safe}"'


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
        paper_size: str = DEFAULT_PAPER_SIZE,
        latex_template: str = DEFAULT_LATEX_TEMPLATE,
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
        paper_size: str = DEFAULT_PAPER_SIZE,
        latex_template: str = DEFAULT_LATEX_TEMPLATE,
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
        paper_size: str = DEFAULT_PAPER_SIZE,
        latex_template: str = DEFAULT_LATEX_TEMPLATE,
    ) -> Optional[EngineRender]:
        from . import latex_render as lr

        resolved_paper = resolve_paper_size(paper_size)
        resolved_tpl = resolve_latex_template(latex_template)
        target_pages = _clamp_target_pages(target_pages)
        output_dir = Path(output_dir)
        render_tex = self._tex_renderer()
        pass_opts = (
            self._render_tex is None
            or resolved_paper != DEFAULT_PAPER_SIZE
            or resolved_tpl != DEFAULT_LATEX_TEMPLATE
        )
        result = run_compaction_tiers(
            render_tier=lambda tier: (
                render_tex(
                    data,
                    compact=True,
                    compact_tier=tier,
                    paper_size=resolved_paper,
                    latex_template=resolved_tpl,
                )
                if pass_opts
                else render_tex(data, compact=True, compact_tier=tier)
            ),
            compile_probe=self._pdf_compiler(),
            output_dir=output_dir,
            filename=filename,
            probe_prefix="__compact_tier",
            bottom_stop=lr._compact_bottom_stop(resolved_paper),
            target_pages=target_pages,
            page_counter=self._page_counter,
            baseline_measurer=self._baseline_measurer,
            geometry_checker=self._geometry_checker,
        )
        if result is None:
            return None

        stem = Path(filename).stem or "Resume"
        output_dir.mkdir(mode=0o700, parents=True, exist_ok=True)
        tex_file = output_dir / f"{stem}.tex"
        tex_file.write_text(result["source"], encoding="utf-8")
        compact_docx = self._docx_compiler()(
            result["source"], output_dir, f"{stem}.docx"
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
        paper_size: str = DEFAULT_PAPER_SIZE,
        latex_template: str = DEFAULT_LATEX_TEMPLATE,
    ) -> EngineRender:
        resolved_paper = resolve_paper_size(paper_size)
        resolved_tpl = resolve_latex_template(latex_template)
        target_pages = _clamp_target_pages(target_pages)
        output_dir = Path(output_dir)
        count_pages = self._page_counter or pdf_page_count
        stem = Path(filename).stem or "Resume"

        tex_path = ""
        pdf_path: Optional[str] = None
        docx_path: Optional[str] = None
        pages = 0
        compacted = False
        tier = 0
        warning = ""
        try:
            render_tex = self._tex_renderer()
            pass_opts = (
                self._render_tex is None
                or resolved_paper != DEFAULT_PAPER_SIZE
                or resolved_tpl != DEFAULT_LATEX_TEMPLATE
            )
            tex_content = (
                render_tex(
                    data,
                    paper_size=resolved_paper,
                    latex_template=resolved_tpl,
                )
                if pass_opts
                else render_tex(data)
            )
            if tex_content:
                output_dir.mkdir(mode=0o700, parents=True, exist_ok=True)
                tex_file = output_dir / f"{stem}.tex"
                tex_file.write_text(tex_content, encoding="utf-8")
                tex_path = str(tex_file)

            pdf_path = self._pdf_compiler()(tex_content, output_dir, filename)
            docx_path = self._docx_compiler()(
                tex_content, output_dir, f"{stem}.docx"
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
                        paper_size=resolved_paper,
                        latex_template=resolved_tpl,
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
        paper_size: str = DEFAULT_PAPER_SIZE,
    ) -> Optional[dict]:
        from . import html_render as hr

        resolved_theme = self._resolve_theme(theme)
        resolved_paper = resolve_paper_size(paper_size)
        if self._tiers_fn is not None:
            tier_kwargs = {
                "filename": filename,
                "theme": resolved_theme,
                "target_pages": target_pages,
            }
            if resolved_paper != DEFAULT_PAPER_SIZE:
                tier_kwargs["paper_size"] = resolved_paper
            return self._tiers_fn(data, output_dir, **tier_kwargs)
        render_html = self._html_renderer()
        pass_paper = (
            self._render_html is None
            or resolved_paper != DEFAULT_PAPER_SIZE
        )
        result = run_compaction_tiers(
            render_tier=lambda t: (
                render_html(
                    data,
                    density=t,
                    theme=resolved_theme,
                    paper_size=resolved_paper,
                )
                if pass_paper
                else render_html(data, density=t, theme=resolved_theme)
            ),
            compile_probe=self._compile_html,
            output_dir=output_dir,
            filename=filename,
            probe_prefix="__density_tier",
            bottom_stop=hr._html_bottom_stop(resolved_paper),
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
        paper_size: str = DEFAULT_PAPER_SIZE,
        latex_template: str = DEFAULT_LATEX_TEMPLATE,
    ) -> Optional[EngineRender]:
        output_dir = Path(output_dir)
        target_pages = _clamp_target_pages(target_pages)
        stem = Path(filename).stem or "Resume"
        tiered = self._probe_tiers(
            data,
            output_dir,
            theme=theme,
            target_pages=target_pages,
            filename=filename,
            paper_size=paper_size,
        )
        if not tiered:
            return None
        html_path = ""
        try:
            preview_file = output_dir / f"{stem}.html"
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
        paper_size: str = DEFAULT_PAPER_SIZE,
        latex_template: str = DEFAULT_LATEX_TEMPLATE,
    ) -> Optional[EngineRender]:
        from . import html_render as hr

        resolved_theme = self._resolve_theme(theme)
        resolved_paper = resolve_paper_size(paper_size)
        resolved_tpl = resolve_latex_template(latex_template)
        target_pages = _clamp_target_pages(target_pages)
        output_dir = Path(output_dir)
        count_pages = self._page_counter or pdf_page_count
        render_html = self._html_renderer()
        stem = Path(filename).stem or "Resume"
        pass_html_paper = (
            self._render_html is None
            or resolved_paper != DEFAULT_PAPER_SIZE
        )
        try:
            base_html = (
                render_html(data, theme=resolved_theme, paper_size=resolved_paper)
                if pass_html_paper
                else render_html(data, theme=resolved_theme)
            )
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
                    paper_size=resolved_paper,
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
                preview_file = output_dir / f"{stem}.html"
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
                pass_tex_opts = (
                    self._render_tex is None
                    or resolved_paper != DEFAULT_PAPER_SIZE
                    or resolved_tpl != DEFAULT_LATEX_TEMPLATE
                )
                tex_content = (
                    tex_renderer(
                        data,
                        paper_size=resolved_paper,
                        latex_template=resolved_tpl,
                    )
                    if pass_tex_opts
                    else tex_renderer(data)
                )
                if tex_content:
                    output_dir.mkdir(mode=0o700, parents=True, exist_ok=True)
                    tex_file = output_dir / f"{stem}.tex"
                    tex_file.write_text(tex_content, encoding="utf-8")
                    tex_path = str(tex_file)
                    docx_path = docx_compiler(
                        tex_content, output_dir, f"{stem}.docx"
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
        *,
        paper_size: str = DEFAULT_PAPER_SIZE,
    ) -> str:
        resolved_paper = resolve_paper_size(paper_size)
        if self._render_pdf is _html_to_pdf or resolved_paper != DEFAULT_PAPER_SIZE:
            return self._render_pdf(
                markdown_text, filename, title, output_dir, paper_size=resolved_paper
            ) or ""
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


def _engine_call_kwargs(
    engine: RenderEngine,
    *,
    target_pages: int,
    filename: str,
    paper_size: str,
    latex_template: str,
    theme: str | None = None,
) -> dict:
    kwargs: dict = {"target_pages": target_pages, "filename": filename}
    if theme is not None:
        kwargs["theme"] = theme
    if (
        isinstance(engine, (LatexRenderEngine, ChromiumRenderEngine))
        or paper_size != DEFAULT_PAPER_SIZE
        or latex_template != DEFAULT_LATEX_TEMPLATE
    ):
        kwargs["paper_size"] = paper_size
        kwargs["latex_template"] = latex_template
    return kwargs


def _select_and_render_primary(
    data: ResumeData,
    request_dir: Path,
    *,
    mode: str,
    theme: str,
    target_pages: int,
    resume_filename: str,
    paper_size: str,
    latex_template: str,
    latex_engine: RenderEngine,
    html_engine: RenderEngine,
) -> Optional[EngineRender]:
    if mode == "latex":
        return latex_engine.render_resume(
            data,
            request_dir,
            **_engine_call_kwargs(
                latex_engine,
                target_pages=target_pages,
                filename=resume_filename,
                paper_size=paper_size,
                latex_template=latex_template,
            ),
        )
    if mode == "html" or (mode == "auto" and theme not in ("", "classic")):
        if mode == "html" or html_engine.is_available():
            result = html_engine.render_resume(
                data,
                request_dir,
                **_engine_call_kwargs(
                    html_engine,
                    target_pages=target_pages,
                    filename=resume_filename,
                    paper_size=paper_size,
                    latex_template=latex_template,
                    theme=theme,
                ),
            )
            if result is not None:
                return result
    return latex_engine.render_resume(
        data,
        request_dir,
        **_engine_call_kwargs(
            latex_engine,
            target_pages=target_pages,
            filename=resume_filename,
            paper_size=paper_size,
            latex_template=latex_template,
        ),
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
    resume_filename: str,
    paper_size: str,
    latex_template: str,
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
                data,
                request_dir,
                **_engine_call_kwargs(
                    latex_engine,
                    target_pages=target_pages,
                    filename=resume_filename,
                    paper_size=paper_size,
                    latex_template=latex_template,
                ),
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
            data,
            request_dir,
            **_engine_call_kwargs(
                html_engine,
                target_pages=target_pages,
                filename=resume_filename,
                paper_size=paper_size,
                latex_template=latex_template,
                theme=fb_theme,
            ),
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
    paper_size: str = DEFAULT_PAPER_SIZE,
    latex_template: str = DEFAULT_LATEX_TEMPLATE,
    renderer_mode: Optional[str] = None,
    latex_engine: Optional[RenderEngine] = None,
    html_engine: Optional[RenderEngine] = None,
    fallback_engine: Optional[Xhtml2PdfFallbackEngine] = None,
    verifier: Optional[Callable[..., dict]] = None,
    layout_measurer: Optional[Callable[[str], list[dict]]] = None,
    required_literals_fn: Optional[Callable[[str, str], list[str]]] = None,
    docx_fallback: Optional[Callable[..., Optional[str]]] = None,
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
    resolved_paper = resolve_paper_size(paper_size)
    resolved_tpl = resolve_latex_template(latex_template)
    normalized_resume, _ = strip_placeholder_text(
        normalize_resume_typography(resume_text or "")
    )
    data = parse_markdown_resume(normalized_resume)
    names = build_export_filenames(data.contact.name, job_text)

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
        resume_filename=names["resume_pdf"],
        paper_size=resolved_paper,
        latex_template=resolved_tpl,
        latex_engine=tex_adapter,
        html_engine=html_adapter,
    )

    if rendered is None or not rendered.pdf_path:
        fallback_pdf = fb_adapter.render_markdown(
            normalized_resume,
            request_dir,
            names["resume_pdf"],
            "Resume",
            paper_size=resolved_paper,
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
        cover_text,
        request_dir,
        names["cover_pdf"],
        "Cover Letter",
        paper_size=resolved_paper,
    )
    cover_tex_path = ""
    if (cover_text or "").strip():
        try:
            from . import latex_render as lr

            cover_tex_content = lr.render_cover_letter_tex(
                cover_text,
                contact=data.contact,
                paper_size=resolved_paper,
                latex_template=resolved_tpl,
            )
            request_dir.mkdir(mode=0o700, parents=True, exist_ok=True)
            cover_tex_file = request_dir / names["cover_tex"]
            cover_tex_file.write_text(cover_tex_content, encoding="utf-8")
            cover_tex_path = str(cover_tex_file)
        except Exception as exc:
            _safe_print(f"   [LaTeX] Cover letter .tex side artifact skipped: {exc}")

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
        resume_filename=names["resume_pdf"],
        paper_size=resolved_paper,
        latex_template=resolved_tpl,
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

    docx_path = rendered.docx_path or ""
    if not docx_path and (data.contact.name or data.sections):
        try:
            if docx_fallback is None:
                from .docx_render import export_resume_docx_python

                fb_docx = export_resume_docx_python
            else:
                fb_docx = docx_fallback
            docx_path = (
                fb_docx(
                    data,
                    request_dir,
                    names["resume_docx"],
                    paper_size=resolved_paper,
                )
                or ""
            )
        except Exception as exc:
            _safe_print(f"   [DOCX] Pure-Python fallback skipped: {exc}")

    return {
        "resume_pdf_path": rendered.pdf_path or "",
        "cover_letter_pdf_path": cover_path,
        "cover_letter_tex_path": cover_tex_path,
        "resume_docx_path": docx_path,
        "resume_tex_path": rendered.tex_path or "",
        "resume_html_path": rendered.html_path or "",
        "resume_pages": rendered.pages or 0,
        "target_pages": effective_expected,
        "input_pages": input_pages,
        "page_target_expanded": expanded_from_notes,
        "resume_compacted": rendered.compacted,
        "page_overflow_warning": rendered.overflow_warning or "",
        "render_engine": rendered.engine_id or "",
        "paper_size": resolved_paper,
        "latex_template": resolved_tpl,
        "pdf_checks": pdf_checks,
        "layout_findings": layout_findings,
    }


__all__ = [
    "ChromiumRenderEngine",
    "DEFAULT_LATEX_TEMPLATE",
    "DEFAULT_PAPER_SIZE",
    "EngineRender",
    "LATEX_TEMPLATES",
    "LatexRenderEngine",
    "PAPER_SIZES",
    "PdfGeometryError",
    "RenderEngine",
    "Xhtml2PdfFallbackEngine",
    "build_content_disposition",
    "build_export_filenames",
    "export_documents",
    "extract_role_and_company",
    "resolve_latex_template",
    "resolve_paper_size",
    "resume_required_literals",
    "run_compaction_tiers",
    "sanitize_filename_segment",
    "verify_exported_pdfs",
]
