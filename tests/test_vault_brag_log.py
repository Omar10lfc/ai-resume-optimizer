from __future__ import annotations

import sqlite3
import time
from pathlib import Path

import pytest
from fastapi.testclient import TestClient

from agent.db_utils import db_schema_version, ensure_db_migrations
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
        yield store, client, tmp_path


def test_legacy_v4_proof_items_migrate_to_v5_preserving_rows(tmp_path: Path):
    db_path = tmp_path / "profile.sqlite3"
    now = time.time()
    conn = sqlite3.connect(str(db_path))
    conn.execute(
        """CREATE TABLE applications (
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
        )"""
    )
    conn.execute(
        """CREATE TABLE proof_items (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            title TEXT NOT NULL,
            story TEXT NOT NULL,
            skills_json TEXT NOT NULL DEFAULT '[]',
            story_lens TEXT NOT NULL DEFAULT '',
            source_app_id INTEGER,
            created_at REAL NOT NULL,
            updated_at REAL NOT NULL
        )"""
    )
    conn.execute(
        "INSERT INTO proof_items(title, story, skills_json, story_lens, created_at, updated_at)"
        " VALUES(?,?,?,?,?,?)",
        ("Legacy win", "Cut query time 30%.", '["Postgres"]', "success", now - 86400, now - 86400),
    )
    ensure_db_migrations(conn, 4)
    conn.execute("PRAGMA user_version = 4")
    conn.commit()
    conn.close()

    store = WorkspaceStore(
        profile_db_path=db_path,
        runs_db_path=tmp_path / "runs.sqlite3",
        profile_enabled=True,
        output_root=tmp_path / "artifacts",
        checkpoint_deleter=NullCheckpointDeleter(),
    )
    store.connect_profile().close()
    assert db_schema_version(db_path) == 5

    items = store.list_proof_items()
    assert len(items) == 1
    assert items[0]["title"] == "Legacy win"
    assert items[0]["happened_at"] is None
    assert items[0]["project_tag"] == ""
    assert items[0]["evidence_url"] == ""


def test_vault_career_log_crud_url_validation_and_clear_happened_at(store_and_client):
    _store, client, _tmp = store_and_client
    happened = 1767225600.0  # 2026-01-01T00:00:00Z

    create_resp = client.post(
        "/api/v1/vault",
        json={
            "title": "Shipped batched webhook retries",
            "story": "Cut retry queue backlog by 62% during peak traffic.",
            "skills": ["Python", "Redis"],
            "story_lens": "brag",
            "happened_at": happened,
            "project_tag": "Platform Core",
            "evidence_url": "https://github.com/org/repo/pull/42",
        },
    )
    assert create_resp.status_code == 201
    created = create_resp.json()
    assert created["story_lens"] == "brag"
    assert created["happened_at"] == pytest.approx(happened)
    assert created["project_tag"] == "Platform Core"
    assert created["evidence_url"] == "https://github.com/org/repo/pull/42"

    # Search by project_tag works.
    by_tag = client.get("/api/v1/vault?q=platform%20core").json()["items"]
    assert len(by_tag) == 1
    assert by_tag[0]["id"] == created["id"]

    # Reject unsafe/non-HTTPS evidence URLs with 422.
    for bad_url in (
        "javascript:alert(1)",
        "data:text/html,<script>alert(1)</script>",
        "http://example.com/pr/42",
        "https://",
        "https://github.com:pass@evil.example/pr/1",
        "https://github.com\\@evil.example/pr/1",
        "https://example.com:99999/pr/1",
        "https://example.com/has space",
        "https://example.com/a\nb",
        "https://example.com/" + ("x" * 500),
    ):
        bad_resp = client.post(
            "/api/v1/vault",
            json={
                "title": "Bad link test",
                "story": "Should fail validation.",
                "evidence_url": bad_url,
            },
        )
        assert bad_resp.status_code == 422, f"Expected 422 for {bad_url!r}, got {bad_resp.status_code}"

    # PATCH clears happened_at cleanly when explicitly set to null.
    patch_resp = client.patch(
        f"/api/v1/vault/{created['id']}",
        json={
            "happened_at": None,
            "project_tag": "Reliability",
            "evidence_url": "https://docs.example.com/postmortem-12",
        },
    )
    assert patch_resp.status_code == 200
    patched = patch_resp.json()
    assert patched["happened_at"] is None
    assert patched["project_tag"] == "Reliability"
    assert patched["evidence_url"] == "https://docs.example.com/postmortem-12"


def test_backup_and_insights_use_happened_at_and_sanitize_evidence_url(store_and_client):
    store, client, _tmp = store_and_client
    now = time.time()
    # Dated 2 months ago so Insights groups it by happened_at rather than created_at.
    two_months_ago = now - 60 * 86400
    created = client.post(
        "/api/v1/vault",
        json={
            "title": "Zero-downtime shard rebalance",
            "story": "Rebalanced 8 shards with zero dropped writes.",
            "skills": ["Postgres"],
            "story_lens": "brag",
            "happened_at": two_months_ago,
            "project_tag": "Data Infra",
            "evidence_url": "https://github.com/org/db/pull/9",
        },
    ).json()

    insights = client.get("/api/v1/insights/analytics?range=90d&bucket=month").json()
    assert insights["totals"]["brag_entries"] == 1
    assert insights["vault_by_lens"]["brag"] == 1

    # Export/wipe/import preserves new fields.
    envelope = client.get("/api/v1/backup/export").json()
    assert envelope["proof_items"][0]["project_tag"] == "Data Infra"
    assert envelope["proof_items"][0]["evidence_url"] == "https://github.com/org/db/pull/9"
    assert envelope["proof_items"][0]["happened_at"] == pytest.approx(two_months_ago, abs=1)

    store.delete_all_data()
    envelope["proof_items"].append({
        "id": 999,
        "title": "Hostile link win",
        "story": "Should strip bad URL on import.",
        "skills": [],
        "story_lens": "brag",
        "happened_at": two_months_ago,
        "project_tag": "SecTest",
        "evidence_url": "javascript:alert(1)",
    })
    imp = client.post("/api/v1/backup/import", json=envelope)
    assert imp.status_code == 200
    items = {it["title"]: it for it in store.list_proof_items()}
    assert items[created["title"]]["project_tag"] == "Data Infra"
    assert items[created["title"]]["evidence_url"] == "https://github.com/org/db/pull/9"
    assert items[created["title"]]["happened_at"] == pytest.approx(two_months_ago, abs=1)
    assert items["Hostile link win"]["evidence_url"] == ""


def test_project_tag_trims_before_max_length(store_and_client):
    _store, client, _tmp = store_and_client
    exact_60 = "a" * 60
    padded_ok = f"  {exact_60}  "

    ok_resp = client.post(
        "/api/v1/vault",
        json={
            "title": "Trimmed 60-char tag",
            "story": "Should accept whitespace padding around 60 chars.",
            "project_tag": padded_ok,
        },
    )
    assert ok_resp.status_code == 201
    created = ok_resp.json()
    assert created["project_tag"] == exact_60

    patch_ok = client.patch(
        f"/api/v1/vault/{created['id']}",
        json={"project_tag": f"\t{exact_60}\n"},
    )
    assert patch_ok.status_code == 200
    assert patch_ok.json()["project_tag"] == exact_60

    too_long = "b" * 61
    bad_create = client.post(
        "/api/v1/vault",
        json={
            "title": "Overlong tag",
            "story": "Should fail with 422.",
            "project_tag": too_long,
        },
    )
    assert bad_create.status_code == 422

    bad_patch = client.patch(
        f"/api/v1/vault/{created['id']}",
        json={"project_tag": f"  {too_long}  "},
    )
    assert bad_patch.status_code == 422
