from __future__ import annotations

import json
from pathlib import Path

import pytest
from fastapi.testclient import TestClient

from server import app as server_app
from server.workspace_store import NullCheckpointDeleter, WorkspaceStore, use_workspace_store


@pytest.fixture
def store_and_client(monkeypatch: pytest.MonkeyPatch, tmp_path: Path):
    monkeypatch.setenv("SKIP_STARTUP_HEALTHCHECK", "1")
    store = WorkspaceStore(
        profile_db_path=tmp_path / "profile.sqlite3",
        runs_db_path=tmp_path / "runs.sqlite3",
        profile_enabled=True,
        output_root=tmp_path / "artifacts",
        checkpoint_deleter=NullCheckpointDeleter(),
    )
    with use_workspace_store(store):
        client = TestClient(server_app.create_app())
        yield store, client


def test_backup_export_import_roundtrip_and_idempotency(store_and_client):
    store, client = store_and_client
    run_id = store.record_application_run(
        "Senior Backend Engineer\nDistributed Python services.",
        "Alex Rivera\nBuilt high-throughput APIs in Python and Postgres.",
        "sess-bk-v2",
        {
            "type": "done",
            "score": 87,
            "ats_percentage": 82,
            "llm_quality_score": 91,
            "optimized_resume": "Optimized resume text",
            "cover_letter": "Cover letter text",
            "artifacts": [{"kind": "resume-pdf", "url": "/api/v1/artifacts/11111111-1111-4111-8111-111111111111/resume-pdf?file=resume.pdf", "filename": "resume.pdf"}],
        },
    )
    assert run_id is not None
    app_id = store.list_applications()[0]["id"]
    store.update_application(
        app_id,
        status="interviewing",
        note="Great team chat",
        company_values="Ownership, craft",
    )
    proof_landed = store.create_proof_item(
        "Queue latency cut",
        "Reduced p99 latency by 42% using bounded queues.",
        ["Python", "Postgres"],
        story_lens="success",
        source_app_id=app_id,
    )
    proof_flat = store.create_proof_item(
        "Legacy migration",
        "Migrated cron workers to event bus.",
        ["Kafka"],
        story_lens="failure",
    )
    debrief = store.create_debrief(
        app_id,
        round_label="Technical",
        interviewed_at=1767225600.0,
        interviewer_names="Samira Ali",
        raw_thoughts="Team prioritizes tail latency and clear observability.",
        questions=[
            {
                "id": "q-1",
                "prompt": "How do you prevent Postgres hot partitions?",
                "category": "technical",
                "stumped_me": True,
                "my_answer": "Mentioned indexing.",
                "better_next_time": "Cover hash partitioning and write spreading.",
                "tags": ["postgres", "scale"],
            }
        ],
        landed_vault_ids=[proof_landed["id"]],
        flat_vault_ids=[proof_flat["id"]],
        next_step_note="Send thank-you note before Friday.",
    )

    exp_resp = client.get("/api/v1/backup/export")
    assert exp_resp.status_code == 200
    envelope = exp_resp.json()
    assert envelope["format"] == "canto-workspace-backup"
    assert envelope["schema_version"] == 2
    assert len(envelope["applications"]) == 1
    assert len(envelope["applications"][0]["runs"]) == 1
    assert len(envelope["proof_items"]) == 2
    assert len(envelope["interview_debriefs"]) == 1
    assert envelope["interview_debriefs"][0]["id"] == debrief["id"]

    # Wipe DB completely and restore from backup envelope.
    store.delete_all_data()
    assert store.list_applications() == []
    assert store.list_proof_items() == []

    imp_resp = client.post("/api/v1/backup/import", json=envelope)
    assert imp_resp.status_code == 200
    summary = imp_resp.json()
    assert summary == {
        "applications_added": 1,
        "proof_items_added": 2,
        "debriefs_added": 1,
    }

    restored_apps = store.list_applications()
    assert len(restored_apps) == 1
    restored_app = store.get_application(restored_apps[0]["id"])
    assert restored_app is not None
    assert restored_app["status"] == "interviewing"
    assert restored_app["note"] == "Great team chat"
    assert restored_app["company_values"] == "Ownership, craft"
    assert len(restored_app["runs"]) == 1

    restored_proofs = store.list_proof_items()
    assert len(restored_proofs) == 2
    by_title = {p["title"]: p for p in restored_proofs}
    assert by_title["Queue latency cut"]["source_app_id"] == restored_app["id"]
    assert by_title["Legacy migration"]["source_app_id"] is None

    restored_debriefs = store.list_debriefs(restored_app["id"])
    assert len(restored_debriefs) == 1
    rd = restored_debriefs[0]
    assert rd["round_label"] == "Technical"
    assert rd["raw_thoughts"] == "Team prioritizes tail latency and clear observability."
    assert rd["questions"][0]["better_next_time"] == "Cover hash partitioning and write spreading."
    assert rd["landed_vault_ids"] == [by_title["Queue latency cut"]["id"]]
    assert rd["flat_vault_ids"] == [by_title["Legacy migration"]["id"]]

    # Re-importing the same envelope is idempotent.
    second_resp = client.post("/api/v1/backup/import", json=envelope)
    assert second_resp.status_code == 200
    assert second_resp.json() == {
        "applications_added": 0,
        "proof_items_added": 0,
        "debriefs_added": 0,
    }


def test_backup_import_v1_compat_sanitizes_artifacts_and_is_atomic(store_and_client):
    store, client = store_and_client

    v1_payload = {
        "format": "canto-workspace-backup",
        "schema_version": 1,
        "exported_at": "2026-12-01T00:00:00Z",
        "applications": [
            {
                "id": 10,
                "title": "ML Engineer at Harbor",
                "job_text": "Train ranking models at scale.",
                "resume_text": "Trained XGBoost and PyTorch rankers.",
                "status": "applied",
                "note": "Applied via referral",
                "company_values": "Curiosity",
                "artifact_paths": [
                    {"kind": "resume-pdf", "url": "javascript:alert(1)", "filename": "xss.pdf"},
                    {"kind": "cover-pdf", "url": "https://evil.example/a.pdf", "filename": "evil.pdf"},
                    {"kind": "resume-docx", "url": "/api/v1/artifacts/11111111-1111-4111-8111-111111111111/resume-docx?file=..%2f..%2fetc%2fpasswd", "filename": "trav.docx"},
                    {"kind": "resume-pdf", "url": "/api/v1/artifacts/11111111-1111-4111-8111-111111111111/bad-kind?file=ok.pdf", "filename": "bad.pdf"},
                    {"kind": "resume-pdf", "url": "/api/v1/artifacts/11111111-1111-4111-8111-111111111111/resume-pdf?file=ok.pdf", "filename": "ok.pdf"},
                ],
                "runs": [],
            }
        ],
        "proof_items": [
            {
                "id": 20,
                "title": "Ranking lift",
                "story": "Improved NDCG by 9%.",
                "skills": ["PyTorch"],
                "story_lens": "success",
                "source_app_id": 10,
            }
        ],
    }
    resp = client.post("/api/v1/backup/import", json=v1_payload)
    assert resp.status_code == 200
    assert resp.json() == {
        "applications_added": 1,
        "proof_items_added": 1,
        "debriefs_added": 0,
    }
    app = store.get_application(store.list_applications()[0]["id"])
    assert app is not None
    assert [a["url"] for a in app["artifact_paths"]] == [
        "/api/v1/artifacts/11111111-1111-4111-8111-111111111111/resume-pdf?file=ok.pdf"
    ]

    # Reject invalid format / version without touching existing data.
    bad_format = client.post(
        "/api/v1/backup/import",
        json={"format": "wrong", "schema_version": 2, "applications": [], "proof_items": []},
    )
    assert bad_format.status_code == 400
    bad_ver = client.post(
        "/api/v1/backup/import",
        json={"format": "canto-workspace-backup", "schema_version": 99, "applications": [], "proof_items": []},
    )
    assert bad_ver.status_code == 400
    assert len(store.list_applications()) == 1

    # Reject malformed JSON.
    bad_json = client.post(
        "/api/v1/backup/import",
        content=b"{truncated",
        headers={"Content-Type": "application/json"},
    )
    assert bad_json.status_code == 400

    # Reject payloads exceeding 15 MB with 413.
    oversized = b"x" * (15 * 1024 * 1024 + 1)
    too_big = client.post(
        "/api/v1/backup/import",
        content=oversized,
        headers={"Content-Type": "application/json"},
    )
    assert too_big.status_code == 413
    assert too_big.json()["error"]["code"] == "PAYLOAD_TOO_LARGE"
    assert len(store.list_applications()) == 1


def test_backup_routes_return_409_when_profile_disabled(monkeypatch: pytest.MonkeyPatch, tmp_path: Path):
    monkeypatch.setenv("SKIP_STARTUP_HEALTHCHECK", "1")
    store = WorkspaceStore(
        profile_db_path=None,
        runs_db_path=tmp_path / "runs.sqlite3",
        profile_enabled=False,
        output_root=tmp_path / "artifacts",
        checkpoint_deleter=NullCheckpointDeleter(),
    )
    with use_workspace_store(store):
        client = TestClient(server_app.create_app())
        assert client.get("/api/v1/backup/export").status_code == 409
        assert client.post("/api/v1/backup/import", content=json.dumps({})).status_code == 409
