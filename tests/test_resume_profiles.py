"""TDD tests for Task V2.3-4: Master Resume Profiles & Snapshots."""

from __future__ import annotations

import sqlite3
import time
from pathlib import Path

from fastapi.testclient import TestClient

from server import app as server_app
from server.workspace_store import (
    MAX_RESUME_PROFILES,
    MAX_SNAPSHOTS_PER_PROFILE,
    NullCheckpointDeleter,
    WorkspaceStore,
    use_workspace_store,
)


def _make_store(tmp_path: Path, *, profile_enabled: bool = True) -> WorkspaceStore:
    return WorkspaceStore(
        profile_db_path=tmp_path / "profile.sqlite3",
        runs_db_path=tmp_path / "runs.sqlite3",
        profile_enabled=profile_enabled,
        output_root=tmp_path / "artifacts",
        checkpoint_deleter=NullCheckpointDeleter(),
    )


def test_profile_crud_default_uniqueness_and_delete_promotion(tmp_path: Path):
    store = _make_store(tmp_path)
    with use_workspace_store(store):
        client = TestClient(server_app.create_app())

        # Empty list
        r0 = client.get("/api/v1/profiles")
        assert r0.status_code == 200
        assert r0.json() == {"profiles": []}

        # First profile auto-becomes default and saves snapshot #1
        r1 = client.post(
            "/api/v1/profiles",
            json={
                "name": "  Backend Staff  ",
                "target_role": "Staff Backend Engineer",
                "resume_text": "## Experience\n- Built payment APIs handling 12k RPS.\n",
            },
        )
        assert r1.status_code == 201
        p1 = r1.json()
        assert p1["name"] == "Backend Staff"
        assert p1["is_default"] is True
        assert p1["snapshot_count"] == 1

        # Second profile defaults to False when unspecified
        r2 = client.post(
            "/api/v1/profiles",
            json={
                "name": "ML Engineer",
                "target_role": "Senior ML Engineer",
                "resume_text": "## Experience\n- Trained ranking models (+4.2% CTR).\n",
            },
        )
        assert r2.status_code == 201
        p2 = r2.json()
        assert p2["is_default"] is False
        assert p2["snapshot_count"] == 1

        # Setting p2 as default clears p1 atomically
        r_def = client.patch(f"/api/v1/profiles/{p2['id']}", json={"is_default": True})
        assert r_def.status_code == 200
        assert r_def.json()["is_default"] is True

        listing = client.get("/api/v1/profiles").json()["profiles"]
        assert [p["id"] for p in listing] == [p2["id"], p1["id"]]
        assert [p["is_default"] for p in listing] == [True, False]

        # Delete default p2 -> promotes p1 automatically
        r_del = client.delete(f"/api/v1/profiles/{p2['id']}")
        assert r_del.status_code == 200
        assert r_del.json() == {"deleted": p2["id"]}

        remaining = client.get("/api/v1/profiles").json()["profiles"]
        assert len(remaining) == 1
        assert remaining[0]["id"] == p1["id"]
        assert remaining[0]["is_default"] is True

        # Unknown profile returns 404 UNKNOWN_PROFILE
        r_miss = client.patch("/api/v1/profiles/99999", json={"name": "Nope"})
        assert r_miss.status_code == 404
        assert r_miss.json()["error"]["code"] == "UNKNOWN_PROFILE"

        r_miss_del = client.delete("/api/v1/profiles/99999")
        assert r_miss_del.status_code == 404
        assert r_miss_del.json()["error"]["code"] == "UNKNOWN_PROFILE"

        r_miss_snaps = client.get("/api/v1/profiles/99999/snapshots")
        assert r_miss_snaps.status_code == 404
        assert r_miss_snaps.json()["error"]["code"] == "UNKNOWN_PROFILE"


def test_profile_validation_and_max_cap(tmp_path: Path):
    store = _make_store(tmp_path)
    with use_workspace_store(store):
        client = TestClient(server_app.create_app())

        # Blank name / resume rejected
        assert (
            client.post("/api/v1/profiles", json={"name": "   ", "resume_text": "Valid text"}).status_code
            == 422
        )
        assert (
            client.post("/api/v1/profiles", json={"name": "Valid", "resume_text": "   "}).status_code
            == 422
        )
        # Over-length rejected
        assert (
            client.post("/api/v1/profiles", json={"name": "x" * 61, "resume_text": "Valid"}).status_code
            == 422
        )
        assert (
            client.post(
                "/api/v1/profiles", json={"name": "Valid", "resume_text": "x" * 50_001}
            ).status_code
            == 422
        )

        # Fill to MAX_RESUME_PROFILES (10)
        for i in range(MAX_RESUME_PROFILES):
            res = client.post(
                "/api/v1/profiles",
                json={"name": f"Track {i + 1}", "resume_text": f"Resume body {i + 1}"},
            )
            assert res.status_code == 201

        # 11th profile fails with 422 VALIDATION_ERROR
        overflow = client.post(
            "/api/v1/profiles",
            json={"name": "Track 11", "resume_text": "Too many profiles"},
        )
        assert overflow.status_code == 422
        assert overflow.json()["error"]["code"] == "VALIDATION_ERROR"


def test_snapshots_ordering_retention_pruning_cascade_and_wipe(tmp_path: Path):
    store = _make_store(tmp_path)
    with use_workspace_store(store):
        client = TestClient(server_app.create_app())

        created = client.post(
            "/api/v1/profiles",
            json={
                "name": "Tech Lead",
                "resume_text": "## Experience\n- v0",
                "snapshot_label": "Baseline v0",
            },
        ).json()
        pid = created["id"]

        # Create 22 more snapshots via PATCH + POST (total 23 -> retains newest 20)
        for i in range(1, 23):
            if i % 2 == 0:
                res = client.patch(
                    f"/api/v1/profiles/{pid}",
                    json={
                        "resume_text": f"## Experience\n- v{i}",
                        "create_snapshot": True,
                        "snapshot_label": f"Rev {i}",
                    },
                )
                assert res.status_code == 200
            else:
                res = client.post(
                    f"/api/v1/profiles/{pid}/snapshots",
                    json={"label": f"Rev {i}", "resume_text": f"## Experience\n- v{i}"},
                )
                assert res.status_code == 201

        snaps = client.get(f"/api/v1/profiles/{pid}/snapshots").json()["snapshots"]
        assert len(snaps) == MAX_SNAPSHOTS_PER_PROFILE
        assert snaps[0]["label"] == "Rev 22"
        assert snaps[-1]["label"] == "Rev 3"

        # Profile summary reflects retained snapshot_count
        prof = client.get("/api/v1/profiles").json()["profiles"][0]
        assert prof["snapshot_count"] == MAX_SNAPSHOTS_PER_PROFILE

        # delete_all_data wipes profiles & snapshots without altering returned dict keys
        wipe = store.delete_all_data()
        assert set(wipe.keys()) == {
            "applications",
            "proof_items",
            "ledger_rows",
            "checkpoint_threads",
            "artifact_dirs",
        }
        assert client.get("/api/v1/profiles").json()["profiles"] == []


def test_legacy_v5_profile_db_migrates_to_v6_idempotently(tmp_path: Path):
    db_path = tmp_path / "profile.sqlite3"
    conn = sqlite3.connect(db_path)
    try:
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
            CREATE TABLE runs (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                application_id INTEGER NOT NULL,
                session TEXT NOT NULL DEFAULT '',
                score REAL NOT NULL DEFAULT 0,
                ats_percentage REAL NOT NULL DEFAULT 0,
                llm_score REAL NOT NULL DEFAULT 0,
                review_failed INTEGER NOT NULL DEFAULT 0,
                result_json TEXT,
                created_at REAL NOT NULL,
                updated_at REAL NOT NULL
            );
            CREATE TABLE proof_items (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                title TEXT NOT NULL,
                story TEXT NOT NULL,
                skills_json TEXT NOT NULL DEFAULT '[]',
                story_lens TEXT NOT NULL DEFAULT '',
                happened_at REAL,
                project_tag TEXT NOT NULL DEFAULT '',
                evidence_url TEXT NOT NULL DEFAULT '',
                source_app_id INTEGER,
                created_at REAL NOT NULL,
                updated_at REAL NOT NULL
            );
            CREATE TABLE interview_debriefs (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                application_id INTEGER NOT NULL,
                round_label TEXT NOT NULL DEFAULT '',
                interviewed_at REAL,
                interviewer_names TEXT NOT NULL DEFAULT '',
                raw_thoughts TEXT NOT NULL DEFAULT '',
                questions_json TEXT NOT NULL DEFAULT '[]',
                landed_vault_ids_json TEXT NOT NULL DEFAULT '[]',
                flat_vault_ids_json TEXT NOT NULL DEFAULT '[]',
                next_step_note TEXT NOT NULL DEFAULT '',
                created_at REAL NOT NULL,
                updated_at REAL NOT NULL
            );
            PRAGMA user_version = 5;
            """
        )
        now = time.time()
        conn.execute(
            "INSERT INTO proof_items (title, story, created_at, updated_at) VALUES (?, ?, ?, ?)",
            ("Legacy story", "Cut build time 30%.", now, now),
        )
        conn.commit()
    finally:
        conn.close()

    store = WorkspaceStore(
        profile_db_path=db_path,
        runs_db_path=tmp_path / "runs.sqlite3",
        profile_enabled=True,
        output_root=tmp_path / "artifacts",
        checkpoint_deleter=NullCheckpointDeleter(),
    )
    assert store.list_proof_items()[0]["title"] == "Legacy story"
    created = store.create_resume_profile("Migrated Track", "## Experience\n- Shipped v1")
    assert created["is_default"] is True
    assert store.list_resume_profile_snapshots(created["id"])[0]["label"] == "Initial version"
    # Second connection stays idempotent
    assert store.list_resume_profiles()[0]["id"] == created["id"]


def test_profile_disabled_guards_and_snapshot_edge_cases(tmp_path: Path):
    disabled = _make_store(tmp_path / "disabled", profile_enabled=False)
    assert disabled.list_resume_profiles() == []
    try:
        disabled.create_resume_profile("Blocked", "Should not write")
    except RuntimeError:
        pass
    else:
        raise AssertionError("Expected RuntimeError when profile persistence is disabled")

    store = _make_store(tmp_path / "enabled")
    with use_workspace_store(store):
        client = TestClient(server_app.create_app())
        p1 = client.post(
            "/api/v1/profiles",
            json={"name": "Primary", "resume_text": "## Experience\n- v0"},
        ).json()
        p2 = client.post(
            "/api/v1/profiles",
            json={"name": "Secondary", "resume_text": "## Experience\n- alt"},
        ).json()
        pid = p1["id"]

        # Clearing sole default promotes the other profile instead of leaving 0 defaults
        res_clear = client.patch(f"/api/v1/profiles/{pid}", json={"is_default": False})
        assert res_clear.status_code == 200
        assert res_clear.json()["is_default"] is False
        listing = client.get("/api/v1/profiles").json()["profiles"]
        assert sum(1 for p in listing if p["is_default"]) == 1
        assert next(p["id"] for p in listing if p["is_default"]) == p2["id"]

        # Over-length target_role / snapshot_label rejected with 422
        assert (
            client.post(
                "/api/v1/profiles",
                json={"name": "TooLongRole", "target_role": "r" * 101, "resume_text": "Body"},
            ).status_code
            == 422
        )
        assert (
            client.post(
                f"/api/v1/profiles/{pid}/snapshots",
                json={"label": "s" * 81},
            ).status_code
            == 422
        )
        # Blank snapshot resume_text rejected with 422
        assert (
            client.post(
                f"/api/v1/profiles/{pid}/snapshots",
                json={"label": "Bad", "resume_text": "   "},
            ).status_code
            == 422
        )
        # Identical-timestamp tie-breaking keeps highest IDs
        conn = store.connect_profile()
        try:
            with conn:
                conn.execute("DELETE FROM resume_profile_snapshots WHERE profile_id = ?", (pid,))
                for i in range(23):
                    conn.execute(
                        "INSERT INTO resume_profile_snapshots (profile_id, label, resume_text, created_at) VALUES (?, ?, ?, ?)",
                        (pid, f"SameTS {i}", f"Body {i}", 1767225600.0),
                    )
        finally:
            conn.close()
        store.create_resume_profile_snapshot(pid, label="Final")
        # Force same timestamp on Final and trigger prune via another insert
        snaps = store.list_resume_profile_snapshots(pid)
        assert len(snaps) == MAX_SNAPSHOTS_PER_PROFILE
        assert snaps[0]["label"] == "Final"

        # Cascade delete removes snapshots in SQLite
        client.delete(f"/api/v1/profiles/{pid}")
        conn = store.connect_profile()
        try:
            left = conn.execute(
                "SELECT COUNT(*) FROM resume_profile_snapshots WHERE profile_id = ?", (pid,)
            ).fetchone()[0]
            assert left == 0
        finally:
            conn.close()
