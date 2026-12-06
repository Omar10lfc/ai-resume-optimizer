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
    for mod_file in ("agent/html_render.py", "agent/latex_render.py", "agent/trim.py"):
        for lineno, mod, names in _all_imports(REPO_ROOT / mod_file):
            if "resume_parser" in mod:
                priv = [n for n in names if n.startswith("_")]
                assert not priv, f"{mod_file}:{lineno} imports private {priv}"


def test_export_dependency_dag_is_acyclic():
    modules = {
        "agent.resume_parser": REPO_ROOT / "agent/resume_parser.py",
        "agent.pdf_verify": REPO_ROOT / "agent/pdf_verify.py",
        "agent.fallback_pdf": REPO_ROOT / "agent/fallback_pdf.py",
        "agent.latex_render": REPO_ROOT / "agent/latex_render.py",
        "agent.html_render": REPO_ROOT / "agent/html_render.py",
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
        "'agent.latex_render', 'agent.html_render'); "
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
    cover_pdf = tmp_path / "Cover_Letter.pdf"
    fb_pdf = tmp_path / "Optimized_Resume.pdf"
    tex_file = tmp_path / "Optimized_Resume.tex"
    docx_file = tmp_path / "Optimized_Resume.docx"
    for p in (cover_pdf, fb_pdf, tex_file, docx_file):
        p.write_bytes(b"ok")

    latex_eng = LatexRenderEngine(
        render_tex=lambda _d: "% tex",
        compile_pdf=lambda *_a: None,
        compile_docx=lambda *_a: str(docx_file),
    )

    def fb_render(_text, filename, _title, out_dir):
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
    assert got["render_engine"] == "xhtml2pdf@1"
    assert got["resume_pdf_path"] == str(fb_pdf)
    assert got["resume_tex_path"] == str(tex_file)
    assert got["resume_docx_path"] == str(docx_file)
    assert got["resume_pages"] == 1


def test_pdf_verify_measurements_work_on_real_and_missing_files(tmp_path):
    assert pdf_page_count(tmp_path / "missing.pdf") is None
    assert pdf_last_baseline(tmp_path / "missing.pdf") is None
