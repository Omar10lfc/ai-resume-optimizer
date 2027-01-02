"""Tests for Post-Interview Debrief CRUD, v4 migration, Question Bank filters, and Insights wiring."""

from __future__ import annotations

from pathlib import Path
import sqlite3
import time

from fastapi.testclient import TestClient
import pytest

import agent.config
from server import app as server_app
from server.workspace_store import (
    NullCheckpointDeleter,
    WorkspaceStore,
    use_workspace_store,
)


@pytest.fixture()
def store_and_client(monkeypatch: pytest.MonkeyPatch, tmp_path: Path):
    monkeypatch.setenv("SKIP_STARTUP_HEALTHCHECK", "1")
    monkeypatch.setattr(agent.config, "OUTPUT_ROOT", tmp_path / "artifacts")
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


def _create_app(client: TestClient, title: str = "Senior Backend Engineer") -> int:
    resp = client.post(
        "/api/v1/applications",
        json={
            "title": title,
            "job_text": f"Role: {title}. Requires Python, PostgreSQL, and distributed queues.",
        },
    )
    assert resp.status_code == 201
    return resp.json()["id"]


def test_legacy_v3_profile_migrates_to_v4_with_interview_debriefs(tmp_path: Path):
    db_path = tmp_path / "legacy_v3.sqlite3"
    conn = sqlite3.connect(str(db_path))
    conn.executescript(
        """
        CREATE TABLE applications (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            jd_hash TEXT NOT NULL,
            resume_hash TEXT NOT NULL,
            title TEXT NOT NULL DEFAULT '',
            job_text TEXT NOT NULL DEFAULT '',
            resume_text TEXT NOT NULL DEFAULT '',
            status TEXT NOT NULL DEFAULT 'tailored',
            note TEXT NOT NULL DEFAULT '',
            company_values TEXT NOT NULL DEFAULT '',
            applied_at REAL,
            created_at REAL NOT NULL,
            updated_at REAL NOT NULL,
            cover_letter_text TEXT NOT NULL DEFAULT '',
            artifact_paths TEXT NOT NULL DEFAULT '[]'
        );
        CREATE TABLE proof_items (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            title TEXT NOT NULL,
            story TEXT NOT NULL,
            skills_json TEXT NOT NULL DEFAULT '[]',
            story_lens TEXT NOT NULL DEFAULT '',
            source_app_id INTEGER,
            created_at REAL NOT NULL,
            updated_at REAL NOT NULL
        );
        PRAGMA user_version = 3;
        """
    )
    conn.commit()
    conn.close()

    store = WorkspaceStore(
        profile_db_path=db_path,
        runs_db_path=tmp_path / "runs.sqlite3",
        profile_enabled=True,
        output_root=tmp_path / "artifacts",
        checkpoint_deleter=NullCheckpointDeleter(),
    )
    c = store.connect_profile()
    try:
        tables = {r[0] for r in c.execute("SELECT name FROM sqlite_master WHERE type='table'")}
        ver = c.execute("PRAGMA user_version").fetchone()[0]
    finally:
        c.close()
    assert "interview_debriefs" in tables
    assert ver >= 4


def test_debrief_crud_validation_cascade_and_wipe(store_and_client):
    store, client = store_and_client
    app_id = _create_app(client, "Staff Platform Engineer")
    now = time.time()

    # Unknown app -> 404
    missing_app = client.post(
        "/api/v1/applications/9999/debriefs",
        json={"round_label": "Technical", "raw_thoughts": "Test"},
    )
    assert missing_app.status_code == 404
    assert missing_app.json()["error"]["code"] == "UNKNOWN_APPLICATION"

    # Validation cap on raw_thoughts (> 6000) and questions (> 30)
    too_long = client.post(
        f"/api/v1/applications/{app_id}/debriefs",
        json={"round_label": "Technical", "raw_thoughts": "x" * 6001},
    )
    assert too_long.status_code == 422

    too_many_q = client.post(
        f"/api/v1/applications/{app_id}/debriefs",
        json={
            "round_label": "Technical",
            "questions": [
                {"prompt": f"Question {i}?", "category": "technical"}
                for i in range(31)
            ],
        },
    )
    assert too_many_q.status_code == 422

    # Create
    create_resp = client.post(
        f"/api/v1/applications/{app_id}/debriefs",
        json={
            "round_label": "System Design",
            "interviewed_at": now,
            "interviewer_names": "Alex Chen, Priya Patel",
            "raw_thoughts": "Team prioritizes reliability over rapid feature shipping. Mentioned Postgres partitioning.",
            "questions": [
                {
                    "id": "q1",
                    "prompt": "How would you handle backpressure in a webhook queue?",
                    "category": "system_design",
                    "stumped_me": True,
                    "my_answer": "Mentioned retries and dead letter queues.",
                    "better_next_time": "Cover bounded queues, exponential backoff, and idempotency keys.",
                    "tags": ["queues", "reliability"],
                },
                {
                    "id": "q2",
                    "prompt": "Tell me about a time you disagreed with a product spec.",
                    "category": "behavioral",
                    "stumped_me": False,
                    "my_answer": "Shared checkout latency trade-off story.",
                    "better_next_time": "",
                    "tags": ["alignment"],
                },
            ],
            "landed_vault_ids": [1],
            "flat_vault_ids": [2],
            "next_step_note": "Send thank-you note mentioning Postgres partitioning.",
        },
    )
    assert create_resp.status_code == 201
    created = create_resp.json()
    debrief_id = created["id"]
    assert created["application_id"] == app_id
    assert created["round_label"] == "System Design"
    assert len(created["questions"]) == 2
    assert created["questions"][0]["stumped_me"] is True
    assert created["landed_vault_ids"] == [1]

    # List for app
    list_resp = client.get(f"/api/v1/applications/{app_id}/debriefs")
    assert list_resp.status_code == 200
    assert len(list_resp.json()["debriefs"]) == 1

    # Patch
    patch_resp = client.patch(
        f"/api/v1/debriefs/{debrief_id}",
        json={
            "next_step_note": "Thank-you sent.",
            "questions": [
                {
                    "id": "q1",
                    "prompt": "How would you handle backpressure in a webhook queue?",
                    "category": "system_design",
                    "stumped_me": False,
                    "my_answer": "Mentioned retries.",
                    "better_next_time": "Mention bounded queues and rate limits.",
                    "tags": ["queues"],
                }
            ],
        },
    )
    assert patch_resp.status_code == 200
    assert patch_resp.json()["next_step_note"] == "Thank-you sent."
    assert len(patch_resp.json()["questions"]) == 1
    assert patch_resp.json()["questions"][0]["stumped_me"] is False

    # Unknown debrief patch/delete -> 404
    assert client.patch("/api/v1/debriefs/99999", json={"round_label": "Final"}).status_code == 404
    assert client.delete("/api/v1/debriefs/99999").status_code == 404

    # Delete debrief
    del_resp = client.delete(f"/api/v1/debriefs/{debrief_id}")
    assert del_resp.status_code == 200
    assert del_resp.json()["deleted"] is True
    assert client.get(f"/api/v1/applications/{app_id}/debriefs").json()["debriefs"] == []

    # Cascade delete when parent application is deleted
    d2 = client.post(
        f"/api/v1/applications/{app_id}/debriefs",
        json={"round_label": "Recruiter Screen", "raw_thoughts": "Comp band 160-185k."},
    )
    assert d2.status_code == 201
    assert client.delete(f"/api/v1/applications/{app_id}").status_code == 200
    assert store.list_debrief_questions() == []

    # Wipe all data clears debriefs too
    app2 = _create_app(client, "Data Engineer")
    assert client.post(
        f"/api/v1/applications/{app2}/debriefs",
        json={"round_label": "Final", "questions": [{"prompt": "Why us?", "category": "curveball"}]},
    ).status_code == 201
    store.delete_all_data()
    assert store.list_debrief_questions() == []


def test_question_bank_filters_and_insights_analytics_wiring(store_and_client):
    _store, client = store_and_client
    app_a = _create_app(client, "Backend Engineer at Northline")
    app_b = _create_app(client, "Product Data Scientist at Harbor")

    client.post(
        f"/api/v1/applications/{app_a}/debriefs",
        json={
            "round_label": "Technical",
            "questions": [
                {
                    "id": "qa1",
                    "prompt": "Explain Postgres MVCC vacuum bloat.",
                    "category": "technical",
                    "stumped_me": True,
                    "better_next_time": "Explain tuple visibility and autovacuum thresholds.",
                    "tags": ["postgres", "databases"],
                },
                {
                    "id": "qa2",
                    "prompt": "Unexpected outage during peak traffic, how do you triage?",
                    "category": "curveball",
                    "stumped_me": False,
                    "better_next_time": "Lead with blast radius and rollback option.",
                    "tags": ["incident"],
                },
            ],
        },
    )
    client.post(
        f"/api/v1/applications/{app_b}/debriefs",
        json={
            "round_label": "Hiring Manager",
            "questions": [
                {
                    "id": "qb1",
                    "prompt": "How do you pick guardrails for an experimentation rollout?",
                    "category": "domain",
                    "stumped_me": True,
                    "better_next_time": "",
                    "tags": ["experimentation"],
                },
            ],
        },
    )

    all_q = client.get("/api/v1/debriefs/questions").json()["questions"]
    assert len(all_q) == 3

    stumped = client.get("/api/v1/debriefs/questions?stumped_only=true").json()["questions"]
    assert len(stumped) == 2
    assert all(item["stumped_me"] is True for item in stumped)

    by_cat = client.get("/api/v1/debriefs/questions?category=domain").json()["questions"]
    assert len(by_cat) == 1
    assert by_cat[0]["application_title"] == "Product Data Scientist at Harbor"

    by_search = client.get("/api/v1/debriefs/questions?q=mvcc").json()["questions"]
    assert len(by_search) == 1
    assert by_search[0]["prompt"] == "Explain Postgres MVCC vacuum bloat."

    # Insights analytics live feed
    insights = client.get("/api/v1/insights/analytics?range=1y&bucket=month").json()
    assert insights["totals"]["debriefs_logged"] == 2
    by_category = {row["category"]: row for row in insights["question_breakdown"]}
    assert by_category["technical"]["stumped_count"] == 1
    assert by_category["technical"]["recovered_count"] == 1
    assert by_category["curveball"]["recovered_count"] == 1
    assert by_category["domain"]["stumped_count"] == 1
    assert by_category["domain"]["recovered_count"] == 0

    # Unknown application_id returns 404 UNKNOWN_APPLICATION
    missing = client.get("/api/v1/applications/99999/debriefs")
    assert missing.status_code == 404
    assert missing.json()["error"]["code"] == "UNKNOWN_APPLICATION"

    # Non-string weak_spot_questions_json items are rejected with 422
    from fastapi import HTTPException
    with pytest.raises(HTTPException) as exc_info:
        server_app._parse_weak_spot_questions("[123]")
    assert exc_info.value.status_code == 422


def test_debrief_endpoints_return_409_when_profile_disabled(monkeypatch: pytest.MonkeyPatch, tmp_path: Path):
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
        assert client.get("/api/v1/applications/1/debriefs").status_code == 409
        assert client.post("/api/v1/applications/1/debriefs", json={"round_label": "Final"}).status_code == 409
        assert client.patch("/api/v1/debriefs/1", json={"round_label": "Final"}).status_code == 409
        assert client.delete("/api/v1/debriefs/1").status_code == 409
        assert client.get("/api/v1/debriefs/questions").status_code == 409
