"""NODE 8: PDF Exporter - thin LangGraph node adapter over ``agent.document_export``."""
from __future__ import annotations

from pathlib import Path
from uuid import uuid4

from ..config import OUTPUT_ROOT
from ..document_export import (
    PdfGeometryError,
    export_documents,
    resume_required_literals as _resume_required_literals,
    verify_exported_pdfs as _verify_exported_pdfs,
)
from ..helpers import _safe_print
from ..resume_lint import lint_resume
from ..state import AgentState
from ..trim import suggest_trims


def _collect_decision_checks(state: AgentState) -> list[dict]:
    checks: list[dict] = []
    if state.get("polish_decision"):
        checks.append({
            "target": "resume",
            "name": "polish_gate",
            "ok": True,
            "detail": str(state["polish_decision"]),
        })
    if state.get("best_of_decision"):
        checks.append({
            "target": "resume",
            "name": "best_of_guard",
            "ok": True,
            "detail": str(state["best_of_decision"]),
        })
    for leak in (state.get("prompt_prevention_failures") or []):
        if isinstance(leak, dict) and leak.get("terms"):
            stage_name = str(leak.get("stage") or "pipeline")
            checks.append({
                "target": "cover" if stage_name == "cover_letter" else "resume",
                "name": "prompt_prevention_failure",
                "ok": True,
                "detail": f"{stage_name}: stripped leaked term(s) {', '.join(leak['terms'])}",
            })
    return checks


def pdf_exporter_node(state: AgentState) -> dict:
    """Export optimized resume + cover letter artifacts and attach trim/gate checks."""
    _safe_print("\n--- PDF EXPORT ---")

    request_dir = Path(state.get("output_dir") or str(OUTPUT_ROOT / uuid4()))
    target_pages = int(state.get("target_pages") or 1)
    input_pages = int(state.get("input_pages") or 0)
    has_notes = bool((state.get("human_notes") or "").strip())

    exported = export_documents(
        state["optimized_resume"],
        state["cover_letter"],
        request_dir,
        theme=state.get("resume_theme") or "",
        job_text=state.get("job_text") or "",
        target_pages=target_pages,
        input_pages=input_pages,
        has_human_notes=has_notes,
        paper_size=state.get("paper_size") or "",
        latex_template=state.get("latex_template") or "",
    )

    still_overflows = (
        bool(exported.get("page_overflow_warning"))
        and not exported.get("page_target_expanded")
    )
    exported["trim_suggestions"] = suggest_trims(
        state.get("optimized_resume") or "",
        job_text=state.get("job_text") or "",
        cover_text=state.get("cover_letter") or "",
        requirement_matches=state.get("requirement_matches") or [],
        bullet_impact=state.get("bullet_impact") or [],
        overflowed=still_overflows,
    )
    exported["craft_hints"] = lint_resume(
        state["optimized_resume"],
        job_text=state.get("job_text") or "",
        source_resume=state.get("resume_text") or "",
        bullet_impact=state.get("bullet_impact") or [],
        target_pages=target_pages,
        resume_pages=int(exported.get("resume_pages") or 0),
    )
    decision_checks = _collect_decision_checks(state)
    if decision_checks:
        exported["pdf_checks"] = [
            *(exported.get("pdf_checks") or []),
            *decision_checks,
        ]

    _safe_print(f"-> Saved resume PDF:  {exported['resume_pdf_path']}")
    _safe_print(f"-> Saved resume DOCX: {exported['resume_docx_path']}")
    _safe_print(f"-> Saved resume TEX:  {exported['resume_tex_path']}")
    _safe_print(f"-> Saved cover:       {exported['cover_letter_pdf_path']}")

    return exported


__all__ = [
    "PdfGeometryError",
    "_resume_required_literals",
    "_verify_exported_pdfs",
    "export_documents",
    "pdf_exporter_node",
]
