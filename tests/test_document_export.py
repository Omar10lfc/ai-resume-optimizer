"""Deep export, compaction, and seam invariant tests for agent/document_export.py.

Tests here inject RenderEngine fakes / callables directly across the seam
(zero monkeypatching of renderer internals or subprocess.run).
"""
from __future__ import annotations

import ast
import os
from pathlib import Path
import re
import subprocess
import sys

import pytest

from agent.document_export import (
    ChromiumRenderEngine,
    EngineRender,
    LatexRenderEngine,
    PdfGeometryError,
    Xhtml2PdfFallbackEngine,
    export_documents,
    resume_required_literals,
    verify_exported_pdfs,
)
from agent.pdf_verify import pdf_last_baseline, pdf_page_count, run_compaction_tiers
from agent.resume_parser import parse_markdown_resume

REPO_ROOT = Path(__file__).resolve().parents[1]


class _FakeRenderEngine:
    """In-memory RenderEngine adapter for seam-level export_documents tests."""

    def __init__(
        self,
        engine_id: str,
        *,
        available: bool = True,
        render_result: EngineRender | None = None,
        compact_result: EngineRender | None = None,
        render_fn=None,
        compact_fn=None,
    ) -> None:
        self.engine_id = engine_id
        self._available = available
        self._render_result = render_result
        self._compact_result = compact_result
        self._render_fn = render_fn
        self._compact_fn = compact_fn
        self.render_calls: list[dict] = []
        self.compact_calls: list[dict] = []

    def is_available(self) -> bool:
        return self._available

    def render_resume(
        self,
        data,
        output_dir: Path,
        *,
        theme: str = "",
        target_pages: int = 1,
        filename: str = "Optimized_Resume.pdf",
    ) -> EngineRender | None:
        self.render_calls.append({
            "theme": theme,
            "target_pages": target_pages,
            "filename": filename,
        })
        if self._render_fn is not None:
            return self._render_fn(
                data, output_dir, theme=theme, target_pages=target_pages, filename=filename
            )
        return self._render_result

    def compact_resume(
        self,
        data,
        output_dir: Path,
        *,
        theme: str = "",
        target_pages: int = 1,
        filename: str = "Optimized_Resume.pdf",
    ) -> EngineRender | None:
        self.compact_calls.append({
            "theme": theme,
            "target_pages": target_pages,
            "filename": filename,
        })
        if self._compact_fn is not None:
            return self._compact_fn(
                data, output_dir, theme=theme, target_pages=target_pages, filename=filename
            )
        return self._compact_result


# ---------------------------------------------------------------------------
# Architectural & static seam invariants
# ---------------------------------------------------------------------------


def _all_imports(path: Path) -> list[tuple[int, str, list[str]]]:
    tree = ast.parse(path.read_text(encoding="utf-8"))
    out: list[tuple[int, str, list[str]]] = []
    for node in ast.walk(tree):
        if isinstance(node, ast.ImportFrom):
            mod = "." * node.level + (node.module or "")
            out.append((node.lineno, mod, [a.name for a in node.names]))
        elif isinstance(node, ast.Import):
            for alias in node.names:
                out.append((node.lineno, alias.name, []))
    return out


def test_cross_engine_couplings_and_test_hacks_eliminated():
    html_src = (REPO_ROOT / "agent/html_render.py").read_text(encoding="utf-8")
    loader_src = (REPO_ROOT / "agent/nodes/loader.py").read_text(encoding="utf-8")
    exporter_src = (REPO_ROOT / "agent/nodes/pdf_exporter.py").read_text(encoding="utf-8")

    # 1) html_render and loader never import latex_render (measurements moved to pdf_verify).
    for label, path in (
        ("agent/html_render.py", REPO_ROOT / "agent/html_render.py"),
        ("agent/nodes/loader.py", REPO_ROOT / "agent/nodes/loader.py"),
    ):
        for lineno, mod, _ in _all_imports(path):
            assert "latex_render" not in mod, f"{label}:{lineno} still imports {mod}"

    assert "latex_render" not in loader_src
    # 2) Production test-detection hack removed from html_render._run_print.
    assert "__module__" not in html_src
    # 3) Node adapter has zero inspect.signature or target_pages == 1 ternaries.
    assert "inspect" not in exporter_src
    assert "if target_pages == 1 else" not in exporter_src
    # 4) No private imports from resume_parser across renderer/trim modules.
    for mod_file in ("agent/html_render.py", "agent/latex_render.py", "agent/docx_render.py", "agent/trim.py"):
        for lineno, mod, names in _all_imports(REPO_ROOT / mod_file):
            if "resume_parser" in mod:
                priv = [n for n in names if n.startswith("_")]
                assert not priv, f"{mod_file}:{lineno} imports private {priv}"
    # 5) Pure-Python DOCX renderer never imports latex_render or html_render.
    for lineno, mod, _ in _all_imports(REPO_ROOT / "agent/docx_render.py"):
        assert "latex_render" not in mod, f"agent/docx_render.py:{lineno} imports {mod}"
        assert "html_render" not in mod, f"agent/docx_render.py:{lineno} imports {mod}"


def test_export_dependency_dag_is_acyclic():
    modules = {
        "agent.resume_parser": REPO_ROOT / "agent/resume_parser.py",
        "agent.pdf_verify": REPO_ROOT / "agent/pdf_verify.py",
        "agent.fallback_pdf": REPO_ROOT / "agent/fallback_pdf.py",
        "agent.latex_render": REPO_ROOT / "agent/latex_render.py",
        "agent.html_render": REPO_ROOT / "agent/html_render.py",
        "agent.docx_render": REPO_ROOT / "agent/docx_render.py",
        "agent.document_export": REPO_ROOT / "agent/document_export.py",
        "agent.nodes.pdf_exporter": REPO_ROOT / "agent/nodes/pdf_exporter.py",
        "agent.nodes.loader": REPO_ROOT / "agent/nodes/loader.py",
    }
    graph: dict[str, set[str]] = {m: set() for m in modules}
    for mod_name, path in modules.items():
        pkg = mod_name.rsplit(".", 1)[0]
        for _, raw_mod, names in _all_imports(path):
            if raw_mod.startswith(".."):
                base = pkg.rsplit(".", 1)[0]
                rest = raw_mod[2:]
                resolved = f"{base}.{rest}" if rest else base
            elif raw_mod.startswith("."):
                resolved = f"{pkg}.{raw_mod[1:]}" if len(raw_mod) > 1 else pkg
            else:
                resolved = raw_mod
            for candidate in [resolved] + [f"{resolved}.{n}" for n in names]:
                if candidate in modules:
                    graph[mod_name].add(candidate)

    visiting: set[str] = set()
    visited: set[str] = set()

    def dfs(node: str) -> None:
        if node in visited:
            return
        assert node not in visiting, f"Cycle detected involving {node}"
        visiting.add(node)
        for nxt in graph[node]:
            dfs(nxt)
        visiting.remove(node)
        visited.add(node)

    for mod_name in graph:
        dfs(mod_name)


def test_document_export_import_is_in_process_and_lazy():
    """Importing agent.document_export does not eagerly probe pdflatex/browser or load LLMs."""
    script = (
        "import json, sys; "
        "import agent.document_export; "
        "banned = ('langchain', 'langgraph', 'groq', 'fastapi', 'uvicorn', 'playwright', "
        "'docx', 'agent.docx_render', 'agent.latex_render', 'agent.html_render'); "
        "loaded = sorted(m for m in sys.modules if any(m == b or m.startswith(b + '.') for b in banned)); "
        "print(json.dumps(loaded))"
    )
    proc = subprocess.run(
        [sys.executable, "-c", script],
        cwd=str(REPO_ROOT),
        capture_output=True,
        text=True,
        check=True,
        env={**os.environ, "LANGCHAIN_TRACING_V2": "false"},
    )
    assert proc.stdout.strip() == "[]"


# ---------------------------------------------------------------------------
# Shared measured compaction helper (run_compaction_tiers)
# ---------------------------------------------------------------------------


def test_run_compaction_tiers_handles_bottom_stop_geometry_and_cleanup(tmp_path):
    calls: list[int] = []

    def compile_probe(source: str, out_dir: Path, name: str):
        p = Path(out_dir) / name
        p.write_bytes(b"%PDF-1.4")
        calls.append(int(source.split("-")[1]))
        return str(p)

    # Tier 1 crosses bottom_stop (750 > 743.2), Tier 2 fits cleanly -> adopts Tier 2
    got = run_compaction_tiers(
        render_tier=lambda t: f"tier-{t}",
        compile_probe=compile_probe,
        output_dir=tmp_path,
        filename="shipped.pdf",
        probe_prefix="__test_tier",
        bottom_stop=743.2,
        target_pages=1,
        page_counter=lambda _p: 1,
        baseline_measurer=lambda p: 750.0 if "__test_tier1_" in str(p) else 700.0,
        geometry_checker=lambda _p: {"ok": True, "detail": "ok"},
    )
    assert got is not None
    assert got["tier"] == 2
    assert got["source"] == "tier-2"
    assert calls == [1, 2]
    assert (tmp_path / "shipped.pdf").exists()
    assert not list(tmp_path.glob("__test_tier*"))

    # Target=2 skips tier-1 bottom-stop gate; tolerance for "geometry measurement failed"
    got_2p = run_compaction_tiers(
        render_tier=lambda t: f"tier-{t}",
        compile_probe=compile_probe,
        output_dir=tmp_path,
        filename="shipped2p.pdf",
        probe_prefix="__test2p_tier",
        bottom_stop=743.2,
        target_pages=2,
        page_counter=lambda _p: 2,
        baseline_measurer=lambda _p: 770.0,
        geometry_checker=lambda _p: {"ok": False, "detail": "geometry measurement failed: mock"},
    )
    assert got_2p is not None and got_2p["tier"] == 1 and got_2p["pages"] == 2

    # When all tiers exceed target_pages -> returns None and cleans all probes
    none_res = run_compaction_tiers(
        render_tier=lambda t: f"tier-{t}",
        compile_probe=compile_probe,
        output_dir=tmp_path,
        filename="never.pdf",
        probe_prefix="__none_tier",
        bottom_stop=743.2,
        target_pages=1,
        page_counter=lambda _p: 2,
        baseline_measurer=lambda _p: 700.0,
        geometry_checker=lambda _p: {"ok": True, "detail": "ok"},
    )
    assert none_res is None
    assert not list(tmp_path.glob("__none_tier*"))


# ---------------------------------------------------------------------------
# Engine seam tests via export_documents (zero monkeypatching)
# ---------------------------------------------------------------------------


def test_export_documents_normalizes_typography_and_strips_placeholders_once(tmp_path):
    cover_pdf = tmp_path / "Cover_Letter.pdf"
    resume_pdf = tmp_path / "Optimized_Resume.pdf"
    cover_pdf.write_bytes(b"%PDF-fake")
    resume_pdf.write_bytes(b"%PDF-fake")

    seen_names: list[str] = []

    def latex_render(data, out_dir, *, theme="", target_pages=1, filename="Optimized_Resume.pdf"):
        seen_names.append(data.contact.name)
        body = " ".join(
            s.title + " " + " ".join(s.simple_lines)
            for s in data.sections
        )
        assert "\u2011" not in body
        assert "\u2014" not in body
        assert "Location not specified" not in body
        return EngineRender(pdf_path=str(resume_pdf), engine_id="latex@1", pages=1)

    got = export_documents(
        "# Jane Doe\njane@example.com\n\n## Summary\nLocation not specified. Built LLM\u2011driven agents\u2014fast.\n",
        "Dear team,\n",
        tmp_path,
        renderer_mode="latex",
        latex_engine=_FakeRenderEngine("latex@1", render_fn=latex_render),
        html_engine=_FakeRenderEngine("html-chromium@1", available=False),
        fallback_engine=Xhtml2PdfFallbackEngine(
            render_pdf=lambda *_a: str(cover_pdf), page_counter=lambda _p: 1
        ),
        verifier=lambda *_a, **_k: {"pages": 1, "ok": True, "checks": []},
        layout_measurer=lambda _p: [],
    )
    assert seen_names == ["Jane Doe"]
    assert got["render_engine"] == "latex@1"
    assert got["resume_pages"] == 1


def test_export_documents_human_notes_expansion_and_hard_cap(tmp_path):
    resume_pdf = tmp_path / "Optimized_Resume.pdf"
    cover_pdf = tmp_path / "Cover_Letter.pdf"
    resume_pdf.write_bytes(b"%PDF-fake")
    cover_pdf.write_bytes(b"%PDF-fake")

    verifies: list[int] = []

    def fake_verify(path, expected_pages=1, required_literals=()):
        if Path(path) == resume_pdf:
            verifies.append(expected_pages)
        return {"pages": expected_pages, "ok": True, "checks": []}

    got_2p = export_documents(
        "# Alex\nalex@example.com\n",
        "Dear,\n",
        tmp_path,
        target_pages=1,
        input_pages=1,
        has_human_notes=True,
        renderer_mode="latex",
        latex_engine=_FakeRenderEngine(
            "latex@1",
            render_result=EngineRender(pdf_path=str(resume_pdf), engine_id="latex@1", pages=2),
        ),
        html_engine=_FakeRenderEngine("html-chromium@1", available=False),
        fallback_engine=Xhtml2PdfFallbackEngine(
            render_pdf=lambda *_a: str(cover_pdf), page_counter=lambda _p: 1
        ),
        verifier=fake_verify,
        layout_measurer=lambda _p: [],
    )
    assert verifies == [2]
    assert got_2p["target_pages"] == 2
    assert got_2p["page_target_expanded"] is True
    assert "Added content moved this to 2 pages" in got_2p["page_overflow_warning"]
    pt = next(c for c in got_2p["pdf_checks"] if c["name"] == "page_target")
    assert pt["ok"] is True

    # 3 pages always exceeds hard 2-page cap
    got_3p = export_documents(
        "# Alex\nalex@example.com\n",
        "Dear,\n",
        tmp_path,
        target_pages=2,
        renderer_mode="latex",
        latex_engine=_FakeRenderEngine(
            "latex@1",
            render_result=EngineRender(pdf_path=str(resume_pdf), engine_id="latex@1", pages=3),
        ),
        html_engine=_FakeRenderEngine("html-chromium@1", available=False),
        fallback_engine=Xhtml2PdfFallbackEngine(
            render_pdf=lambda *_a: str(cover_pdf), page_counter=lambda _p: 1
        ),
        verifier=lambda *_a, **_k: {"pages": 3, "ok": True, "checks": []},
        layout_measurer=lambda _p: [],
    )
    assert "exceeds hard 2-page cap" in got_3p["page_overflow_warning"]


def test_export_documents_xhtml2pdf_preserves_tex_and_docx_side_artifacts(tmp_path):
    from docx import Document

    cover_pdf = tmp_path / "Alex-Cover-Letter.pdf"
    fb_pdf = tmp_path / "Alex.pdf"
    tex_file = tmp_path / "Alex.tex"
    for p in (cover_pdf, fb_pdf, tex_file):
        p.write_bytes(b"ok")

    latex_eng = LatexRenderEngine(
        render_tex=lambda _d, **_k: "% tex",
        compile_pdf=lambda *_a: None,
    )

    def fb_render(_text, filename, _title, out_dir, **_k):
        return str(Path(out_dir) / filename)

    got = export_documents(
        "# Alex\nalex@example.com\n",
        "Dear,\n",
        tmp_path,
        renderer_mode="latex",
        latex_engine=latex_eng,
        html_engine=_FakeRenderEngine("html-chromium@1", available=False),
        fallback_engine=Xhtml2PdfFallbackEngine(
            render_pdf=fb_render, page_counter=lambda _p: 1
        ),
        verifier=lambda *_a, **_k: {"pages": 1, "ok": True, "checks": []},
        layout_measurer=lambda _p: [],
    )
    expected_docx = tmp_path / "Alex.docx"
    assert got["render_engine"] == "xhtml2pdf@1"
    assert got["resume_pdf_path"] == str(fb_pdf)
    assert got["resume_tex_path"] == str(tex_file)
    assert got["resume_docx_path"] == str(expected_docx)
    assert expected_docx.exists() and expected_docx.stat().st_size > 0
    doc = Document(str(expected_docx))
    assert "Alex" in "\n".join(p.text for p in doc.paragraphs)
    assert got["resume_pages"] == 1


def test_pdf_verify_measurements_work_on_real_and_missing_files(tmp_path):
    assert pdf_page_count(tmp_path / "missing.pdf") is None
    assert pdf_last_baseline(tmp_path / "missing.pdf") is None


# ---------------------------------------------------------------------------
# Primary pure-Python python-docx renderer (pandoc removed)
# ---------------------------------------------------------------------------

_RICH_RESUME_MD = """# Jane Doe
Senior AI Engineer
Seattle, WA | jane@example.com | linkedin.com/in/janedoe | https://janedoe.dev

## Summary
Built production ML systems with measurable latency wins across cloud platforms.

## Experience
Senior ML Engineer | Acme Corp | Seattle, WA
Jan 2022 - Present
- Reduced **p99 latency** by 42% using `PyTorch` and [Triton](https://example.com/triton).
- Shipped *streaming* inference pipelines serving 10M requests/day.

## Projects
RAG Engine | Python, FastAPI, FAISS | [GitHub](https://github.com/janedoe/rag) | Jan 2024 - Mar 2024
- Built hybrid retrieval over 500k docs with sub-100ms recall.

## Technical Skills
**Languages**: Python, TypeScript, SQL
Frameworks: PyTorch, FastAPI

## Education
University of Washington, Seattle, WA
B.S. Computer Science, May 2020
"""

_SAMPLE_JOB = "ML Platform Engineer\nExample Corp\n\nBuild inference systems.\n"


def _docx_hyperlink_urls(doc) -> list[str]:
    from docx.oxml.ns import qn

    urls: list[str] = []
    for p in doc.paragraphs:
        for child in p._p.iter(qn("w:hyperlink")):
            r_id = child.get(qn("r:id"))
            if r_id and r_id in p.part.rels:
                urls.append(p.part.rels[r_id].target_ref)
    return urls


def test_export_documents_primary_docx_across_all_engines(tmp_path):
    from docx import Document
    import agent.latex_render as lr

    assert not hasattr(lr, "latex_to_docx")
    assert not hasattr(lr, "HAVE_PANDOC")

    expected_name = "Jane-Doe-ML-Platform-Engineer-Example-Corp.docx"

    # 1) LatexRenderEngine
    latex_dir = tmp_path / "latex"
    latex_dir.mkdir()
    got_latex = export_documents(
        _RICH_RESUME_MD,
        "Dear hiring team,\n",
        latex_dir,
        job_text=_SAMPLE_JOB,
        renderer_mode="latex",
        latex_engine=LatexRenderEngine(
            render_tex=lambda _d, **_k: "% tex",
            compile_pdf=lambda _t, out_dir, fname: (
                (Path(out_dir) / fname).write_bytes(b"%PDF-fake")
                and str(Path(out_dir) / fname)
            ),
            page_counter=lambda _p: 1,
        ),
        html_engine=_FakeRenderEngine("html-chromium@1", available=False),
        fallback_engine=Xhtml2PdfFallbackEngine(
            render_pdf=lambda _t, fname, _title, out_dir, **_k: str(Path(out_dir) / fname),
            page_counter=lambda _p: 1,
        ),
        verifier=lambda *_a, **_k: {"pages": 1, "ok": True, "checks": []},
        layout_measurer=lambda _p: [],
    )
    expected_docx = latex_dir / expected_name
    assert got_latex["resume_docx_path"] == str(expected_docx)
    assert expected_docx.exists() and expected_docx.stat().st_size > 0

    doc = Document(str(expected_docx))
    assert len(doc.tables) == 0
    full_text = "\n".join(p.text for p in doc.paragraphs)
    assert "Jane Doe" in full_text
    assert "Senior AI Engineer" in full_text
    assert "Summary" in full_text
    assert "Experience" in full_text
    assert "RAG Engine" in full_text
    assert "Python, FastAPI, FAISS" in full_text
    assert "Languages:" in full_text
    assert "University of Washington" in full_text
    assert "**" not in full_text
    assert "###" not in full_text
    assert "`" not in full_text

    bold_runs = [r.text for p in doc.paragraphs for r in p.runs if r.bold]
    assert any("Languages:" in t for t in bold_runs)

    urls = _docx_hyperlink_urls(doc)
    assert "mailto:jane@example.com" in urls
    assert any("linkedin.com/in/janedoe" in u for u in urls)
    assert "https://janedoe.dev" in urls
    assert "https://example.com/triton" in urls
    assert "https://github.com/janedoe/rag" in urls

    # 2) ChromiumRenderEngine
    chrom_dir = tmp_path / "chromium"
    chrom_dir.mkdir()
    got_chrom = export_documents(
        _RICH_RESUME_MD,
        "Dear,\n",
        chrom_dir,
        job_text=_SAMPLE_JOB,
        renderer_mode="html",
        latex_engine=_FakeRenderEngine("latex@1", available=False),
        html_engine=ChromiumRenderEngine(
            available=True,
            render_html=lambda _d, **_k: "<html></html>",
            compile_pdf=lambda _h, od, fname: (
                (Path(od) / fname).write_bytes(b"%PDF-fake") and str(Path(od) / fname)
            ),
            render_tex=lambda _d, **_k: "% tex",
            page_counter=lambda _p: 1,
        ),
        fallback_engine=Xhtml2PdfFallbackEngine(
            render_pdf=lambda _t, fname, _title, od, **_k: str(Path(od) / fname),
            page_counter=lambda _p: 1,
        ),
        verifier=lambda *_a, **_k: {"pages": 1, "ok": True, "checks": []},
        layout_measurer=lambda _p: [],
    )
    assert got_chrom["render_engine"].startswith("html-chromium")
    assert Path(got_chrom["resume_docx_path"]).name == expected_name
    assert len(Document(got_chrom["resume_docx_path"]).tables) == 0

    # 3) Xhtml2PdfFallbackEngine (starter tier)
    starter_dir = tmp_path / "starter"
    starter_dir.mkdir()
    got_starter = export_documents(
        _RICH_RESUME_MD,
        "Dear,\n",
        starter_dir,
        job_text=_SAMPLE_JOB,
        renderer_mode="auto",
        latex_engine=_FakeRenderEngine("latex@1", available=False),
        html_engine=_FakeRenderEngine("html-chromium@1", available=False),
        fallback_engine=Xhtml2PdfFallbackEngine(
            render_pdf=lambda _t, fname, _title, od, **_k: (
                (Path(od) / fname).write_bytes(b"%PDF-fake") and str(Path(od) / fname)
            ),
            page_counter=lambda _p: 1,
        ),
        verifier=lambda *_a, **_k: {"pages": 1, "ok": True, "checks": []},
        layout_measurer=lambda _p: [],
    )
    assert got_starter["render_engine"] == "xhtml2pdf@1"
    assert Path(got_starter["resume_docx_path"]).name == expected_name
    assert len(Document(got_starter["resume_docx_path"]).tables) == 0

    # Verify bold/italic/code inline runs on AST
    from agent.docx_render import export_resume_docx_python
    from agent.resume_parser import Contact, Entry, ResumeData, Section

    inline_ast = ResumeData(
        contact=Contact(name="Jane Doe"),
        sections=[
            Section(
                title="Experience",
                entries=[
                    Entry(
                        header="ML Engineer",
                        right="Seattle, WA",
                        sub="Acme",
                        sub_right="2023 - Present",
                        items=[
                            "Reduced **p99 latency** with *streaming* `PyTorch` and [Docs](https://example.com/docs)."
                        ],
                    )
                ],
            )
        ],
    )
    inline_doc = Document(export_resume_docx_python(inline_ast, tmp_path, "inline.docx"))
    inline_text = "\n".join(p.text for p in inline_doc.paragraphs)
    assert "**" not in inline_text and "*" not in inline_text and "`" not in inline_text
    assert any("p99 latency" in r.text for p in inline_doc.paragraphs for r in p.runs if r.bold)
    assert any("streaming" in r.text for p in inline_doc.paragraphs for r in p.runs if r.italic)
    assert "https://example.com/docs" in _docx_hyperlink_urls(inline_doc)


def test_docx_render_template_styles(tmp_path):
    from docx import Document
    from agent.docx_render import export_resume_docx_python

    data = parse_markdown_resume(_RICH_RESUME_MD)

    jake_doc = Document(export_resume_docx_python(data, tmp_path, "jake.docx", latex_template="jake"))
    jake_name_run = jake_doc.paragraphs[0].runs[0]
    assert jake_name_run.font.name == "Cambria"
    assert abs(jake_name_run.font.size.pt - 20.0) < 0.1
    assert jake_name_run.bold is True
    assert jake_name_run.font.small_caps is True
    jake_bullets = [p for p in jake_doc.paragraphs if p.style.name == "List Bullet"]
    assert jake_bullets
    assert abs(jake_bullets[0].paragraph_format.left_indent.inches - 0.24) < 0.01
    assert abs(jake_bullets[0].paragraph_format.first_line_indent.inches - (-0.14)) < 0.01

    classic_doc = Document(export_resume_docx_python(data, tmp_path, "classic.docx", latex_template="r3sume-classic"))
    classic_name_run = classic_doc.paragraphs[0].runs[0]
    assert classic_name_run.font.name == "Georgia"
    assert not classic_name_run.font.small_caps

    modern_doc = Document(export_resume_docx_python(data, tmp_path, "modern.docx", latex_template="r3sume-modern"))
    modern_name_run = modern_doc.paragraphs[0].runs[0]
    assert modern_name_run.font.name == "Calibri"
    assert not modern_name_run.font.small_caps
    assert str(modern_name_run.font.color.rgb).upper() == "003366"
    summary_p = next(p for p in modern_doc.paragraphs if p.text == "Summary")
    assert str(summary_p.runs[0].font.color.rgb).upper() == "003366"


def test_export_documents_docx_paper_size_letter_and_a4(tmp_path):
    from docx import Document

    def _run(sub: str, paper: str) -> Document:
        out_dir = tmp_path / sub
        out_dir.mkdir()
        fb_eng = Xhtml2PdfFallbackEngine(
            render_pdf=lambda _t, fname, _title, od, **_k: (
                (Path(od) / fname).write_bytes(b"%PDF-fake")
                and str(Path(od) / fname)
            ),
            page_counter=lambda _p: 1,
        )
        got = export_documents(
            _RICH_RESUME_MD,
            "Dear,\n",
            out_dir,
            paper_size=paper,
            renderer_mode="auto",
            latex_engine=LatexRenderEngine(
                available=False,
                render_tex=lambda _d, **_k: "",
                compile_pdf=lambda *_a: None,
            ),
            html_engine=ChromiumRenderEngine(available=False),
            fallback_engine=fb_eng,
            verifier=lambda *_a, **_k: {"pages": 1, "ok": True, "checks": []},
            layout_measurer=lambda _p: [],
        )
        return Document(got["resume_docx_path"])

    letter_doc = _run("letter", "letter")
    letter_sec = letter_doc.sections[0]
    assert abs(letter_sec.page_width.inches - 8.5) < 0.02
    assert abs(letter_sec.page_height.inches - 11.0) < 0.02
    letter_tabs = [p.paragraph_format.tab_stops[0].position.inches for p in letter_doc.paragraphs if p.paragraph_format.tab_stops]
    assert letter_tabs and all(abs(pos - 7.40) < 0.02 for pos in letter_tabs)

    a4_doc = _run("a4", "a4")
    a4_sec = a4_doc.sections[0]
    assert abs(a4_sec.page_width.mm - 210.0) < 0.5
    assert abs(a4_sec.page_height.mm - 297.0) < 0.5
    a4_tabs = [p.paragraph_format.tab_stops[0].position.inches for p in a4_doc.paragraphs if p.paragraph_format.tab_stops]
    assert a4_tabs and all(abs(pos - (210.0 / 25.4 - 1.10)) < 0.02 for pos in a4_tabs)


def test_export_documents_injects_docx_renderer_seam(tmp_path):
    captured: dict = {}
    resume_pdf = tmp_path / "Resume.pdf"
    resume_pdf.write_bytes(b"%PDF-fake")

    def fake_docx_renderer(data, request_dir, filename, *, paper_size, latex_template):
        captured.update({
            "name": data.contact.name,
            "request_dir": request_dir,
            "filename": filename,
            "paper_size": paper_size,
            "latex_template": latex_template,
        })
        out = Path(request_dir) / filename
        out.write_bytes(b"PK-fake")
        return str(out)

    got = export_documents(
        _RICH_RESUME_MD,
        "Dear,\n",
        tmp_path,
        job_text=_SAMPLE_JOB,
        paper_size="a4",
        latex_template="r3sume-modern",
        renderer_mode="latex",
        latex_engine=LatexRenderEngine(
            render_tex=lambda _d, **_k: "% tex",
            compile_pdf=lambda _t, od, fname: str(resume_pdf),
            page_counter=lambda _p: 1,
        ),
        html_engine=_FakeRenderEngine("html-chromium@1", available=False),
        fallback_engine=Xhtml2PdfFallbackEngine(
            render_pdf=lambda _t, fname, _title, od, **_k: str(Path(od) / fname),
            page_counter=lambda _p: 1,
        ),
        docx_renderer=fake_docx_renderer,
        verifier=lambda *_a, **_k: {"pages": 1, "ok": True, "checks": []},
        layout_measurer=lambda _p: [],
    )
    expected = tmp_path / "Jane-Doe-ML-Platform-Engineer-Example-Corp.docx"
    assert got["resume_docx_path"] == str(expected)
    assert captured == {
        "name": "Jane Doe",
        "request_dir": tmp_path,
        "filename": expected.name,
        "paper_size": "a4",
        "latex_template": "r3sume-modern",
    }


def test_docx_render_balanced_paren_project_url(tmp_path):
    from docx import Document
    from agent.docx_render import export_resume_docx_python

    md = (
        "# Jane Doe\njane@example.com\n\n"
        "## Projects\n"
        "**WikiRanker** | Python, FastAPI | [Wiki](https://en.wikipedia.org/wiki/Python_(programming_language)) | May 2024 - Aug 2024\n"
        "- Ranked technical articles by link centrality.\n"
    )
    doc = Document(export_resume_docx_python(parse_markdown_resume(md), tmp_path, "wiki.docx"))
    full_text = "\n".join(p.text for p in doc.paragraphs)
    assert "WikiRanker" in full_text
    assert "Python, FastAPI" in full_text
    assert "May 2024 - Aug 2024" in full_text
    assert "Wiki)" not in full_text and "))" not in full_text
    urls = _docx_hyperlink_urls(doc)
    assert "https://en.wikipedia.org/wiki/Python_(programming_language)" in urls


def test_link_item_and_trim_separators_are_linear_time():
    import time
    from agent.resume_parser import is_link_item, trim_separators

    t0 = time.perf_counter()
    assert is_link_item("| " * 40 + "x") is False
    assert is_link_item("[a](https://a.com) " * 40 + "x") is False
    assert trim_separators("| " * 40 + "x" + " |" * 40) == "x"
    elapsed = time.perf_counter() - t0
    assert elapsed < 0.1, f"Unexpected backtracking delay: {elapsed:.4f}s"

    assert is_link_item(
        "[Live Demo](https://a.com) | [Wiki](https://en.wikipedia.org/wiki/Python_(programming_language))"
    ) is True
    assert is_link_item("[Live Demo](https://a.com)/[Repo](https://b.com)") is True
    assert trim_separators(" \u00a0 | — – - :  Python, FastAPI  : - – — | ") == "Python, FastAPI"


def test_docx_render_sanitizes_control_chars_and_rejects_unsafe_urls(tmp_path):
    from docx import Document
    from docx.oxml.ns import qn
    from agent.docx_render import export_resume_docx_python
    from agent.resume_parser import Contact, Entry, ResumeData, Section

    # Build ResumeData directly so \x0b/\x0c reach docx_render (splitlines() splits them in markdown).
    data = ResumeData(
        contact=Contact(
            name="Bad\x00Name\x0bHere",
            title="\x00",
            details=(
                "bad@example.com | medium.com/@janedoe | "
                "[Evil](javascript:alert(1)) | [Tab](java\tscript:alert(1)) | "
                "[Nl](https://evil.example/\nfoo) | [Cr](https://evil.example/\rfoo) | "
                "[Proto](//evil.example) | [Custom](custom:123) | "
                "[BadMail](mailto:user:123@evil.com) | [Localhost](localhost:3000/api) | "
                "[LocalQuery](localhost:3000?a=1) | "
                "[HostPort](example.com:8080/health) | "
                "[HostHash](example.com:8080#top) | "
                "[EmptyMail](mailto:) | [EmptyHttp](https://) | "
                "[Data](data:text/html,hi) | [File](file:///etc/passwd)"
            ),
        ),
        sections=[
            Section(title="\x00", simple_lines=["Ignored title section body."]),
            Section(
                title="Summary",
                simple_lines=[
                    "Clean\x0ctext\x1fwith [Click](javascript:void(0)) and "
                    "[Wiki](https://en.wikipedia.org/wiki/Python_(programming_language)) and "
                    "bare https://en.wikipedia.org/wiki/C_(programming_language)."
                ],
            ),
            Section(
                title="Experience",
                entries=[
                    Entry(
                        header="Engineer",
                        right="*Remote*",
                        sub="Acme",
                        sub_right="**2024 - Present**",
                        items=[
                            "- ",
                            "\x00",
                            "Shipped ***critical*** pipelines.",
                        ],
                    )
                ],
            ),
        ],
    )
    out = export_resume_docx_python(data, tmp_path, "safe.docx")
    assert out and Path(out).exists()
    doc = Document(out)
    text = "\n".join(p.text for p in doc.paragraphs)
    assert "\x00" not in text and "\x0b" not in text and "\x0c" not in text and "\x1f" not in text
    assert "BadNameHere" in text
    assert "Cleantextwith Click and Wiki and bare en.wikipedia.org/wiki/C_(programming_language)." in text
    assert "javascript:" not in text
    assert "Remote" in text and "*Remote*" not in text
    assert "2024 - Present" in text and "**" not in text
    assert "***" not in text and "*" not in text
    # Verify bold+italic run emitted for ***critical***
    assert any(
        "critical" in r.text for p in doc.paragraphs for r in p.runs if r.bold and r.italic
    )
    # Verify empty bullets / \x00-only title & heading produced zero blank paragraphs
    assert all(p.text != "" for p in doc.paragraphs)
    assert all(p.style.name != "List Bullet" or p.text.strip() for p in doc.paragraphs)
    assert "medium.com/@janedoe" in text

    urls = _docx_hyperlink_urls(doc)
    assert "https://medium.com/@janedoe" in urls
    assert "mailto:bad@example.com" in urls
    assert "https://en.wikipedia.org/wiki/Python_(programming_language)" in urls
    assert "https://en.wikipedia.org/wiki/C_(programming_language)" in urls
    assert not any(
        u.lower().startswith(("javascript:", "java", "data:", "file:", "//"))
        for u in urls
    )
    assert not any("custom:123" in u.lower() for u in urls)
    assert "mailto:user:123@evil.com" not in urls
    assert "https://localhost:3000/api" in urls
    assert "https://localhost:3000?a=1" in urls
    assert "https://example.com:8080/health" in urls
    assert "https://example.com:8080#top" in urls
    assert "mailto:" not in urls
    assert "https://" not in urls

    # Verify ECMA-376 CT_RPr ordering on hyperlinks and CT_PPr ordering on headings
    w_ns = "{http://schemas.openxmlformats.org/wordprocessingml/2006/main}"
    rpr_seq = (
        "rStyle", "rFonts", "b", "bCs", "i", "iCs", "caps", "smallCaps", "strike",
        "dstrike", "outline", "shadow", "emboss", "imprint", "noProof", "snapToGrid",
        "vanish", "webHidden", "color", "spacing", "w", "kern", "position", "sz",
        "szCs", "highlight", "u", "effect", "bdr", "shd", "fitText", "vertAlign",
        "rtl", "cs", "em", "lang", "eastAsianLayout", "specVanish", "oMath",
    )
    ppr_seq = (
        "pStyle", "keepNext", "keepLines", "pageBreakBefore", "framePr",
        "widowControl", "numPr", "suppressLineNumbers", "pBdr", "shd", "tabs",
        "suppressAutoHyphens", "kinsoku", "wordWrap", "overflowPunct",
        "topLinePunct", "autoSpaceDE", "autoSpaceDN", "bidi", "adjustRightInd",
        "snapToGrid", "spacing", "ind", "contextualSpacing", "mirrorIndents",
        "suppressOverlap", "jc", "textDirection", "textAlignment",
        "textboxTightWrap", "outlineLvl", "divId", "cnfStyle", "rPr", "sectPr",
        "pPrChange",
    )
    rpr_order = {f"{w_ns}{t}": i for i, t in enumerate(rpr_seq)}
    ppr_order = {f"{w_ns}{t}": i for i, t in enumerate(ppr_seq)}
    for p in doc.paragraphs:
        if p._p.pPr is not None:
            ppr_idx = [ppr_order[c.tag] for c in p._p.pPr if c.tag in ppr_order]
            assert ppr_idx == sorted(ppr_idx), f"Invalid CT_PPr order: {[c.tag for c in p._p.pPr]}"
        for r_pr in p._p.iter(qn("w:rPr")):
            rpr_idx = [rpr_order[c.tag] for c in r_pr if c.tag in rpr_order]
            assert rpr_idx == sorted(rpr_idx), f"Invalid CT_RPr order: {[c.tag for c in r_pr]}"

    assert any(p._p.find(".//" + qn("w:smallCaps")) is not None for p in doc.paragraphs)
    assert any(p._p.find(".//" + qn("w:ind")) is not None for p in doc.paragraphs if p.style.name == "List Bullet")
    # Path traversal filename must be rejected
    assert export_resume_docx_python(data, tmp_path, "../escape.docx") is None
    assert not (tmp_path.parent / "escape.docx").exists()


def test_docx_render_round_trips_through_load_resume_docx(tmp_path):
    from agent.docx_render import export_resume_docx_python
    from agent.url_fetch import _load_resume_docx

    data = parse_markdown_resume(_RICH_RESUME_MD)
    out = export_resume_docx_python(data, tmp_path, "roundtrip.docx")
    assert out
    extracted = _load_resume_docx(out)

    positions = [
        extracted.index(label)
        for label in ("Jane Doe", "Summary", "Experience", "Projects", "Technical Skills", "Education")
    ]
    assert positions == sorted(positions)
    assert "mailto:jane@example.com" in extracted
    assert "https://example.com/triton" in extracted
    assert "https://github.com/janedoe/rag" in extracted
    assert "(Seattle, WA)\tJan 2022 - Present" in extracted
    assert "Python, FastAPI, FAISS\tJan 2024 - Mar 2024" in extracted
    assert "University of Washington\tSeattle, WA" in extracted
    assert "B.S. Computer Science\tMay 2020" in extracted


def test_five_field_project_header_preserves_both_links_across_renderers(tmp_path):
    from docx import Document
    from agent.docx_render import export_resume_docx_python
    from agent.html_render import render_resume_html
    from agent.latex_render import render_resume_tex

    md = (
        "# Nadia Haddad\nnadia@example.com\n\n"
        "## Projects\n"
        "**RoutePulse Telemetry** | Python, FastAPI, PostgreSQL | "
        "[GitHub](https://github.com/nadiahaddad/routepulse) | "
        "[Docs](https://en.wikipedia.org/wiki/Python_(programming_language)) | "
        "May 2024 - Aug 2024\n"
        "- Built telemetry ingestion pipelines with sub-second alerting.\n"
    )
    data = parse_markdown_resume(md)
    github_url = "https://github.com/nadiahaddad/routepulse"
    docs_url = "https://en.wikipedia.org/wiki/Python_(programming_language)"

    # DOCX
    doc = Document(export_resume_docx_python(data, tmp_path, "routepulse.docx"))
    docx_text = "\n".join(p.text for p in doc.paragraphs)
    docx_urls = _docx_hyperlink_urls(doc)
    assert "RoutePulse Telemetry" in docx_text
    assert "Python, FastAPI, PostgreSQL" in docx_text
    assert "May 2024 - Aug 2024" in docx_text
    assert github_url in docx_urls
    assert docs_url in docx_urls

    # LaTeX
    tex = render_resume_tex(data)
    assert "RoutePulse Telemetry" in tex
    assert "Python, FastAPI, PostgreSQL" in tex
    assert "May 2024 - Aug 2024" in tex
    assert f"\\href{{{github_url}}}{{\\underline{{GitHub}}}}" in tex
    tex_docs_url = docs_url.replace("_", "\\%5F")
    assert f"\\href{{{tex_docs_url}}}{{\\underline{{Docs}}}}" in tex

    # HTML
    html = render_resume_html(data)
    assert "RoutePulse Telemetry" in html
    assert "Python, FastAPI, PostgreSQL" in html
    assert "May 2024 - Aug 2024" in html
    assert f'href="{github_url}"' in html
    assert f'href="{docs_url}"' in html
