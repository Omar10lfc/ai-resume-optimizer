"""Tests for Candidate 6: unified WorkspaceStore and co-located AgentState lifecycle."""

import ast
import sqlite3
import subprocess
import sys
from pathlib import Path

from agent.state import (
    ARTIFACT_KIND_STATE_KEYS,
    RESULT_PLACEHOLDERS,
    STATE_FIELDS,
    AgentState,
    initial_state,
    merge_step2_snapshot,
    project_result_fields,
    recovery_reset_state,
)
from server.workspace_store import (
    NullCheckpointDeleter,
    WorkspaceStore,
    default_workspace_store,
    use_workspace_store,
)

REPO = Path(__file__).resolve().parents[1]


def test_legacy_split_store_modules_deleted_and_callers_rewired():
    assert not (REPO / "server" / "profile_store.py").exists()
    assert not (REPO / "server" / "run_store.py").exists()
    assert not (REPO / "server" / "db.py").exists()

    def _imported_and_names(src: str) -> tuple[set[str], set[str]]:
        tree = ast.parse(src)
        imported: set[str] = set()
        names: set[str] = set()
        for node in ast.walk(tree):
            if isinstance(node, ast.Import):
                for alias in node.names:
                    imported.add(alias.name)
            elif isinstance(node, ast.ImportFrom):
                mod = node.module or ""
                imported.add(mod)
                for alias in node.names:
                    imported.add(f"{mod}.{alias.name}" if mod else alias.name)
            elif isinstance(node, ast.Name):
                names.add(node.id)
            elif isinstance(node, ast.Attribute):
                names.add(node.attr)
        return imported, names

    app_src = (REPO / "server" / "app.py").read_text(encoding="utf-8")
    app_imports, app_names = _imported_and_names(app_src)
    for forbidden in ("agent.graphs", "server.profile_store", "server.run_store", "server.db"):
        assert not any(imp == forbidden or imp.startswith(forbidden + ".") for imp in app_imports)
    assert not {"graphs", "profile_store", "run_store", "_delete_output_root_dirs", "_ARTIFACT_KINDS"} & app_names

    runners_src = (REPO / "server" / "runners.py").read_text(encoding="utf-8")
    runners_imports, runners_names = _imported_and_names(runners_src)
    for forbidden in ("server.profile_store", "server.run_store", "server.db"):
        assert not any(imp == forbidden or imp.startswith(forbidden + ".") for imp in runners_imports)
    assert not {"profile_store", "run_store", "_recovery_reset", "_initial_inputs", "_ARTIFACT_KINDS"} & runners_names


def test_workspace_store_and_state_import_without_heavy_dependencies():
    probe = (
        "import sys; "
        "import agent.state, server.workspace_store; "
        "bad = [m for m in ('langgraph', 'langchain', 'fastapi', 'starlette') if m in sys.modules]; "
        "assert bad == [], bad; "
        "print('OK')"
    )
    res = subprocess.run(
        [sys.executable, "-c", probe],
        cwd=REPO,
        capture_output=True,
        text=True,
        check=True,
    )
    assert res.stdout.strip() == "OK"


def test_agent_state_schema_and_lifecycle_parity():
    names = [spec.name for spec in STATE_FIELDS]
    assert len(names) == len(set(names)), "Duplicate StateFieldSpec names"
    assert set(names) == set(AgentState.__annotations__.keys())

    init = initial_state("  Build Python APIs  ", "Jane Roe\nPython")
    assert init["job_description"] == "Build Python APIs"
    assert init["original_resume"] == "Jane Roe\nPython"
    assert len(init) == 20

    # Recovery reset covers ALL 12 previously drifted step2_derived keys plus review_input,
    # while keeping inputs, step1 durable artifacts, and reducers intact.
    reset = recovery_reset_state()
    expected_reset = {
        spec.name
        for spec in STATE_FIELDS
        if spec.lifecycle in ("step2_derived", "review_input")
    }
    assert set(reset.keys()) == expected_reset
    drifted_before = {
        "ats_keywords",
        "best_of_decision",
        "context_weave_attempted",
        "layout_findings",
        "page_target_expanded",
        "polish_decision",
        "polisher_timings",
        "polisher_token_usage",
        "reviewer_fallback_used",
        "reviewer_method",
        "reviewer_model",
        "score_label",
    }
    assert drifted_before <= set(reset.keys())
    for kept in ("job_description", "resume_text", "gap_triage", "posting_integrity", "prompt_versions", "resume_theme"):
        assert kept not in reset

    # Mutable defaults are freshly allocated per call.
    reset2 = recovery_reset_state()
    reset["guardrail_warnings"].append("stale")
    assert reset2["guardrail_warnings"] == []


def test_merge_step2_snapshot_and_project_result_fields():
    merged = merge_step2_snapshot(
        {"optimized_resume": "Draft", "guardrail_warnings": ["stream-only"]},
        {
            "job_posting_findings": [{"kind": "hidden", "detail": "x"}],
            "posting_integrity": {"verdict": "flagged", "summary": "1 hidden block", "flags": [{"kind": "hidden", "detail": "x"}]},
            "guardrail_warnings": ["stream-only", "snapshot-accumulated"],
            "prompt_versions": {"improver": "v2"},
            "input_pages": 2,
            "target_pages": 2,
        },
        resume_theme="modern",
    )
    assert merged["guardrail_warnings"] == ["stream-only", "snapshot-accumulated"]
    assert merged["job_posting_findings"] == [{"kind": "hidden", "detail": "x"}]
    assert merged["posting_integrity"]["verdict"] == "flagged"
    assert merged["prompt_versions"] == {"improver": "v2"}
    assert merged["resume_theme"] == "modern"

    # Empty stream_state falls back cleanly to snapshot values.
    fallback_merged = merge_step2_snapshot({}, {"score": 77, "ats_percentage": 55.0})
    assert fallback_merged["score"] == 77

    projected = project_result_fields({
        "review_failed": True,
        "score": 60,
        "ats_percentage": 60.0,
        "posting_integrity": {"verdict": "clean", "summary": "", "flags": []},
    })
    assert projected["optimized_resume"] == RESULT_PLACEHOLDERS["optimized_resume"]
    assert projected["cover_letter"] == RESULT_PLACEHOLDERS["cover_letter"]
    assert projected["score_label"] == "ATS-only (review unavailable)"
    assert projected["posting_integrity"] == {"verdict": "clean", "summary": "", "flags": []}
    assert projected["target_pages"] == 1
    assert "resume-pdf" in ARTIFACT_KIND_STATE_KEYS


def test_workspace_store_isolated_4store_delete_and_wipe(tmp_path):
    deleted_threads: list[list[str]] = []
    wiped_all_count = 0

    class RecordingDeleter:
        def delete_threads(self, sessions: list[str]) -> int:
            deleted_threads.append(list(sessions))
            return len(sessions)

        def delete_all(self) -> int:
            nonlocal wiped_all_count
            wiped_all_count += 1
            return 3

    out_root = tmp_path / "artifacts"
    req_dir = out_root / "req-dir-1"
    req_dir.mkdir(parents=True)
    (req_dir / "resume.pdf").write_bytes(b"%PDF-1.4")

    store = WorkspaceStore(
        profile_db_path=tmp_path / "profile.sqlite3",
        runs_db_path=tmp_path / "runs.sqlite3",
        profile_enabled=True,
        output_root=out_root,
        checkpoint_deleter=RecordingDeleter(),
    )

    store.start_run("sess-a", "step1")
    store.finish_scan("sess-a", "- Docker")
    store.record_step("sess-a", "improver")
    store.finish_run("sess-a", {"optimized_resume": "R1"})
    assert store.get_run("sess-a")["status"] == "done"

    run_id = store.record_application_run(
        "Python Engineer",
        "Jane Roe",
        "sess-a",
        {
            "score": 82,
            "ats_percentage": 75.0,
            "llm_quality_score": 88,
            "artifacts": [
                {
                    "kind": "resume-pdf",
                    "filename": "resume.pdf",
                    "url": "api/v1/artifacts/req-dir-1/resume-pdf?file=resume.pdf",
                }
            ],
        },
    )
    assert run_id is not None
    apps = store.list_applications()
    assert len(apps) == 1
    app_id = apps[0]["id"]

    assert store.delete_application(app_id) is True
    assert store.delete_application(app_id) is False
    assert store.get_application(app_id) is None
    assert store.get_run("sess-a") is None
    assert deleted_threads == [["sess-a"]]
    assert not req_dir.exists()

    # Delete-all wipes across all 4 stores and cleans WAL residue.
    store.start_run("sess-b", "step2")
    store.record_application_run("Go Engineer", "John Doe", "sess-b", {"score": 70})
    (out_root / "extra-dir").mkdir()
    summary = store.delete_all_data()
    assert summary == {
        "applications": 1,
        "proof_items": 0,
        "ledger_rows": 1,
        "checkpoint_threads": 3,
        "artifact_dirs": 1,
    }
    assert wiped_all_count == 1
    assert not Path(str(tmp_path / "profile.sqlite3") + "-wal").exists()
    assert not Path(str(tmp_path / "runs.sqlite3") + "-wal").exists()


def test_use_workspace_store_restores_default_and_handles_missing_run(tmp_path):
    orig = default_workspace_store()
    custom = WorkspaceStore(
        profile_db_path=tmp_path / "p.sqlite3",
        runs_db_path=tmp_path / "r.sqlite3",
        profile_enabled=False,
        output_root=tmp_path,
        checkpoint_deleter=NullCheckpointDeleter(),
    )
    with use_workspace_store(custom) as active:
        assert active is custom
        assert default_workspace_store() is custom
        assert active.get_run("missing") is None
        assert active.record_application_run("JD", "Resume", "s", {}) is None
        assert active.list_applications() == []
        assert active.get_run_for_app(1, 1) == ("missing_app", None)
        assert active.wipe_applications() == 0
    assert default_workspace_store() is orig
