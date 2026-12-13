"""Unit & migration tests for Canto v2 WorkspaceStore (bookmarks, Proof Vault, Journey insights)."""

import json
import sqlite3
import sys
import time
from pathlib import Path

import pytest

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO))

from agent.db_utils import db_schema_version, ensure_db_migrations  # noqa: E402
from server.workspace_store import (  # noqa: E402
    NullCheckpointDeleter,
    WorkspaceStore,
    _hash_text,
)


def _make_store(tmp_path: Path, *, profile_enabled: bool = True) -> WorkspaceStore:
    return WorkspaceStore(
        profile_db_path=tmp_path / "profile.sqlite3",
        runs_db_path=tmp_path / "runs.sqlite3",
        profile_enabled=profile_enabled,
        output_root=tmp_path / "artifacts",
        checkpoint_deleter=NullCheckpointDeleter(),
    )


def test_legacy_v1_profile_migration_and_status_aliasing(tmp_path):
    """Opening a real v1 profile.sqlite3 upgrades idempotently to v2, preserves
    legacy 'active' rows with defaulted note/applied_at, allows 'saved' rows,
    and aliases ?status=tailored with ?status=active."""
    profile_path = tmp_path / "profile.sqlite3"
    jd = "Senior Backend Engineer\nBuild Python APIs"
    resume = "Jane Doe\nPython, SQLite"

    conn = sqlite3.connect(str(profile_path))
    conn.execute(
        """CREATE TABLE applications (
            id                INTEGER PRIMARY KEY AUTOINCREMENT,
            jd_hash           TEXT NOT NULL,
            resume_hash       TEXT NOT NULL,
            title             TEXT NOT NULL DEFAULT '',
            job_text          TEXT NOT NULL DEFAULT '',
            resume_text       TEXT NOT NULL DEFAULT '',
            status            TEXT NOT NULL DEFAULT 'active',
            created_at        REAL NOT NULL,
            updated_at        REAL NOT NULL,
            cover_letter_text TEXT NOT NULL DEFAULT '',
            artifact_paths    TEXT NOT NULL DEFAULT '[]'
        )"""
    )
    conn.execute(
        "CREATE UNIQUE INDEX idx_applications_pair ON applications(jd_hash, resume_hash)"
    )
    conn.execute(
        """CREATE TABLE runs (
            id             INTEGER PRIMARY KEY AUTOINCREMENT,
            application_id INTEGER NOT NULL REFERENCES applications(id) ON DELETE CASCADE,
            session        TEXT NOT NULL DEFAULT '',
            score          REAL NOT NULL DEFAULT 0,
            ats_percentage REAL NOT NULL DEFAULT 0,
            llm_score      REAL NOT NULL DEFAULT 0,
            review_failed  INTEGER NOT NULL DEFAULT 0,
            result_json    TEXT,
            created_at     REAL NOT NULL,
            updated_at     REAL NOT NULL
        )"""
    )
    conn.execute(
        "CREATE INDEX idx_runs_application ON runs(application_id, created_at)"
    )
    cur = conn.execute(
        "INSERT INTO applications(jd_hash, resume_hash, title, job_text,"
        " resume_text, status, created_at, updated_at)"
        " VALUES(?,?,?,?,?,?,?,?)",
        (
            _hash_text(jd),
            _hash_text(resume),
            "Senior Backend Engineer",
            jd,
            resume,
            "active",
            100.0,
            200.0,
        ),
    )
    legacy_app_id = cur.lastrowid
    conn.execute(
        "INSERT INTO runs(application_id, session, score, ats_percentage,"
        " llm_score, review_failed, result_json, created_at, updated_at)"
        " VALUES(?,?,?,?,?,?,?,?,?)",
        (legacy_app_id, "sess-v1", 81.0, 72.0, 84.0, 0, "{}", 150.0, 150.0),
    )
    ensure_db_migrations(conn, 1)
    conn.execute("PRAGMA user_version = 1")
    conn.commit()
    conn.close()

    store = _make_store(tmp_path)
    # Connect twice to verify migration idempotency.
    store.connect_profile().close()
    store.connect_profile().close()

    assert db_schema_version(profile_path) == 2

    saved_row, created = store.save_application_bookmark(
        "Staff SRE\nKubernetes and Go", note="Check team culture"
    )
    assert created is True
    assert saved_row["status"] == "saved"
    assert saved_row["attempts"] == 0

    tailored_items, tailored_total = store.list_applications_page(status="tailored")
    active_items, active_total = store.list_applications_page(status="active")
    saved_items, saved_total = store.list_applications_page(status="saved")

    assert tailored_total == 1
    assert active_total == 1
    assert saved_total == 1
    assert tailored_items[0]["id"] == legacy_app_id
    assert active_items[0]["id"] == legacy_app_id
    assert tailored_items[0]["status"] == "active"
    assert tailored_items[0]["note"] == ""
    assert tailored_items[0]["applied_at"] is None
    assert tailored_items[0]["attempts"] == 1
    assert saved_items[0]["note"] == "Check team culture"

    assert store.count_applications("tailored") == 1
    assert store.count_applications("active") == 1
    assert store.count_applications("saved") == 1
    assert store.count_applications() == 2


def test_bookmark_dedup_and_step2_upgrade_preserves_note(tmp_path):
    """Bookmarking the same normalized JD twice returns created=False without
    duplicating; tailoring that role upgrades the exact row in place to
    'tailored' while preserving its note (both implicit jd_hash and explicit
    application_id with edited JD text)."""
    store = _make_store(tmp_path)
    jd = "Backend Engineer\nBuild Python APIs"

    row1, created1 = store.save_application_bookmark(jd, note="Love this team")
    assert created1 is True
    assert row1["status"] == "saved"
    assert row1["attempts"] == 0
    assert row1["note"] == "Love this team"
    assert "resume_text" not in row1
    assert "job_text" not in row1
    assert "jd_hash" not in row1
    assert "resume_hash" not in row1

    row2, created2 = store.save_application_bookmark(
        "  Backend Engineer\nBuild   Python APIs  ",
        title="Should Not Overwrite",
        note="Should Not Overwrite Note",
    )
    assert created2 is False
    assert row2["id"] == row1["id"]
    assert row2["note"] == "Love this team"
    assert store.count_applications() == 1

    app_id, run_id = store.record_application_attempt(
        jd,
        "Resume A",
        "sess-1",
        {"score": 82, "optimized_resume": "Opt"},
    )
    assert app_id == row1["id"]
    assert run_id is not None
    assert store.count_applications() == 1

    apps = store.list_applications()
    assert len(apps) == 1
    assert apps[0]["status"] == "tailored"
    assert apps[0]["note"] == "Love this team"
    assert apps[0]["attempts"] == 1

    detail = store.get_application(app_id)
    assert detail is not None
    assert detail["status"] == "tailored"
    assert detail["note"] == "Love this team"
    assert detail["resume_text"] == "Resume A"
    assert len(detail["runs"]) == 1

    # Explicit application_id upgrade even when JD text was edited slightly.
    stub2, created_stub2 = store.save_application_bookmark(
        "ML Engineer\nPyTorch",
        title="Custom ML Title",
        note="Ask recruiter about evals",
    )
    assert created_stub2 is True
    upgraded_id, upgraded_run_id = store.record_application_attempt(
        "ML Engineer\nPyTorch and CUDA",
        "Resume B",
        "sess-2",
        {"score": 89, "optimized_resume": "Opt ML"},
        application_id=stub2["id"],
    )
    assert upgraded_id == stub2["id"]
    assert upgraded_run_id is not None

    detail2 = store.get_application(stub2["id"])
    assert detail2 is not None
    assert detail2["status"] == "tailored"
    assert detail2["title"] == "Custom ML Title"
    assert detail2["note"] == "Ask recruiter about evals"
    assert detail2["job_text"] == "ML Engineer\nPyTorch and CUDA"
    assert detail2["resume_text"] == "Resume B"
    assert len(detail2["runs"]) == 1


def test_stub_merge_preserves_notes_on_collision(tmp_path):
    """When upgrading a saved stub via explicit application_id collides with an
    existing (jd_hash, resume_hash) row, the surviving row keeps its own
    non-empty note (Case B) or adopts the stub's note when empty (Case A), and
    the empty saved stub is deleted."""
    store = _make_store(tmp_path)

    # Case A: surviving row note is empty -> adopts stub's note.
    surv_a, _ = store.record_application_attempt(
        "Role Alpha\nPython", "Resume Alpha", "sess-a1", {"score": 75}
    )
    assert surv_a is not None
    stub_a, _ = store.save_application_bookmark(
        "Role Alpha\nPython (draft posting)",
        note="Reach out to hiring manager",
    )
    merged_a, run_a2 = store.record_application_attempt(
        "Role Alpha\nPython",
        "Resume Alpha",
        "sess-a2",
        {"score": 81},
        application_id=stub_a["id"],
    )
    assert merged_a == surv_a
    assert run_a2 is not None
    assert store.get_application(stub_a["id"]) is None
    detail_a = store.get_application(surv_a)
    assert detail_a is not None
    assert detail_a["note"] == "Reach out to hiring manager"
    assert len(detail_a["runs"]) == 2

    # Case B: surviving row already has a note -> preserves existing note.
    surv_b, _ = store.record_application_attempt(
        "Role Beta\nGo", "Resume Beta", "sess-b1", {"score": 70}
    )
    assert surv_b is not None
    store.update_application(surv_b, note="Keep existing note")
    stub_b, _ = store.save_application_bookmark(
        "Role Beta\nGo (draft posting)",
        note="Stub note",
    )
    merged_b, run_b2 = store.record_application_attempt(
        "Role Beta\nGo",
        "Resume Beta",
        "sess-b2",
        {"score": 79},
        application_id=stub_b["id"],
    )
    assert merged_b == surv_b
    assert run_b2 is not None
    assert store.get_application(stub_b["id"]) is None
    detail_b = store.get_application(surv_b)
    assert detail_b is not None
    assert detail_b["note"] == "Keep existing note"
    assert len(detail_b["runs"]) == 2


def test_applied_at_stamped_once_and_preserved_across_note_edits(tmp_path):
    """Transitioning into applied/interviewing/offer stamps applied_at once;
    note edits, clearing notes, and later stage transitions keep the exact
    timestamp, while invalid statuses raise ValueError."""
    store = _make_store(tmp_path)
    app_id, _ = store.record_application_attempt(
        "Platform Engineer", "Resume", "sess-stage", {"score": 84}
    )
    assert app_id is not None
    assert store.get_application(app_id)["applied_at"] is None

    applied = store.update_application(app_id, status="applied")
    assert applied is not None
    assert applied["status"] == "applied"
    first_ts = applied["applied_at"]
    assert isinstance(first_ts, float) and first_ts > 0

    time.sleep(0.02)
    noted = store.update_application(app_id, note="Referred by Sam")
    assert noted is not None
    assert noted["note"] == "Referred by Sam"
    assert noted["applied_at"] == first_ts

    time.sleep(0.02)
    interviewing = store.update_application(app_id, status="interviewing")
    assert interviewing is not None
    assert interviewing["status"] == "interviewing"
    assert interviewing["applied_at"] == first_ts

    time.sleep(0.02)
    offer = store.update_application(app_id, status="offer")
    assert offer is not None
    assert offer["status"] == "offer"
    assert offer["applied_at"] == first_ts

    cleared = store.update_application(app_id, note="")
    assert cleared is not None
    assert cleared["note"] == ""
    assert cleared["applied_at"] == first_ts

    assert store.update_application(999999, status="applied") is None
    with pytest.raises(ValueError):
        store.update_application(app_id, status="not-a-stage")


def test_vault_crud_dedup_match_and_delete_all(tmp_path):
    """Proof Vault supports CRUD, exact (title, story) deduplication, query &
    skill filtering, ordered ID lookup, deterministic gap matching via
    agent.ats._keyword_found_in_text, and deletion in delete_all_data()."""
    store = _make_store(tmp_path)

    with pytest.raises(ValueError):
        store.create_proof_item("   ", "Valid story", ["Python"])
    with pytest.raises(ValueError):
        store.create_proof_item("Valid title", "   ", ["Python"])

    item1 = store.create_proof_item(
        "  Docker platform migration  ",
        "  Containerized 6 services and backed them with PostgreSQL.  ",
        ["Docker", "PostgreSQL", "docker", "  "],
    )
    assert item1["title"] == "Docker platform migration"
    assert item1["skills"] == ["Docker", "PostgreSQL"]

    item2 = store.create_proof_item(
        "Incident response automation",
        "Cut MTTR by 45% using Grafana alert pipelines.",
        ["Grafana", "Prometheus"],
    )

    # Exact stripped (title, story) match returns the existing row without inserting.
    dup = store.create_proof_item(
        "Docker platform migration",
        "Containerized 6 services and backed them with PostgreSQL.",
        ["Kubernetes"],
    )
    assert dup["id"] == item1["id"]
    assert len(store.list_proof_items()) == 2

    assert [i["id"] for i in store.list_proof_items(q="docker")] == [item1["id"]]
    assert [i["id"] for i in store.list_proof_items(skill="postgresql")] == [item1["id"]]
    assert store.list_proof_items(skill="postgres") == []

    by_ids = store.get_proof_items_by_ids(
        [item2["id"], 999999, item1["id"], item2["id"]]
    )
    assert [i["id"] for i in by_ids] == [item2["id"], item1["id"]]

    updated = store.update_proof_item(
        item2["id"],
        title="Observability overhaul",
        skills=["Grafana", "OpenTelemetry"],
    )
    assert updated is not None
    assert updated["title"] == "Observability overhaul"
    assert updated["skills"] == ["Grafana", "OpenTelemetry"]
    assert store.update_proof_item(999999, title="Missing") is None

    matches = store.match_proof_items_to_gaps(
        ["Docker containers", "Kubernetes", "Postgres"]
    )
    assert len(matches) == 1
    assert matches[0]["item"]["id"] == item1["id"]
    assert matches[0]["matched_gaps"] == ["Docker containers", "Postgres"]

    assert store.delete_proof_item(item2["id"]) is True
    assert store.delete_proof_item(item2["id"]) is False

    summary = store.delete_all_data()
    assert summary["proof_items"] >= 1
    assert store.list_proof_items() == []


def test_journey_insights_aggregates_non_archived_including_rejected(tmp_path):
    """get_journey_insights aggregates weekly effort, stage_counts (folding
    'active' -> 'tailored'), and top recurring field_gaps from the latest run
    of every non-archived application (including 'rejected' and gap_potentials
    fallback), checking Proof Vault coverage deterministically."""
    disabled = _make_store(tmp_path, profile_enabled=False)
    assert disabled.get_journey_insights() == {
        "weekly_effort": {
            "crafted_7d": 0,
            "applied_7d": 0,
            "stories_total": 0,
            "active_chapters": 0,
        },
        "stage_counts": {
            "saved": 0,
            "tailored": 0,
            "applied": 0,
            "interviewing": 0,
            "offer": 0,
            "archived": 0,
        },
        "field_gaps": [],
    }

    store = _make_store(tmp_path)

    # App 1 (tailored): older run had GraphQL (must be ignored); latest run has Docker & Kafka.
    app1, _ = store.record_application_attempt(
        "Platform Role\nDocker & Kafka",
        "Resume 1",
        "sess-1a",
        {
            "score": 65,
            "requirement_matches": [
                {"status": "gap", "requirement": "API", "missing": ["GraphQL"]}
            ],
        },
    )
    assert app1 is not None
    store.record_application_attempt(
        "Platform Role\nDocker & Kafka",
        "Resume 1",
        "sess-1b",
        {
            "score": 78,
            "requirement_matches": [
                {"status": "gap", "requirement": "Infra", "missing": ["Docker", "Kafka"]},
                {"status": "partial", "requirement": "Containers", "missing": ["docker"]},
            ],
        },
    )

    # App 2 (rejected): included in field_gaps as learning signal, excluded from active_chapters.
    app2, _ = store.record_application_attempt(
        "Backend Role\nDocker",
        "Resume 2",
        "sess-2",
        {
            "score": 71,
            "requirement_matches": [
                {"status": "gap", "requirement": "Deploy", "missing": ["  docker  "]}
            ],
        },
    )
    assert app2 is not None
    store.update_application(app2, status="rejected")

    # App 3 (archived): excluded from field_gaps and active_chapters, counted in stage_counts.
    app3, _ = store.record_application_attempt(
        "Systems Role\nRust",
        "Resume 3",
        "sess-3",
        {
            "score": 60,
            "requirement_matches": [
                {"status": "gap", "requirement": "Systems", "missing": ["Rust"]}
            ],
        },
    )
    assert app3 is not None
    store.update_application(app3, status="archived")

    # App 4 (legacy 'active'): empty requirement_matches triggers gap_potentials fallback.
    app4, _ = store.record_application_attempt(
        "Cloud Role\nTerraform",
        "Resume 4",
        "sess-4",
        {
            "score": 74,
            "requirement_matches": [],
            "gap_potentials": [{"label": "Terraform", "skill": "terraform", "points": 4}],
        },
    )
    assert app4 is not None
    store.update_application(app4, status="active")

    # App 5 (saved) + App 6 (applied).
    store.save_application_bookmark("Data Role\nAirflow")
    app6, _ = store.record_application_attempt(
        "API Role\nFastAPI",
        "Resume 6",
        "sess-6",
        {"score": 88, "requirement_matches": []},
    )
    assert app6 is not None
    store.update_application(app6, status="applied")

    # Make one older run + applied_at fall outside the 7-day window to verify cutoff.
    old_ts = time.time() - 8 * 86400
    app_old, run_old = store.record_application_attempt(
        "Legacy Old Role\nGo",
        "Resume Old",
        "sess-old",
        {"score": 80, "requirement_matches": []},
    )
    assert app_old is not None and run_old is not None
    store.update_application(app_old, status="applied")
    conn = store.connect_profile()
    try:
        with conn:
            conn.execute(
                "UPDATE runs SET created_at = ? WHERE id = ?", (old_ts, run_old)
            )
            conn.execute(
                "UPDATE applications SET applied_at = ? WHERE id = ?",
                (old_ts, app_old),
            )
    finally:
        conn.close()

    # Vault item covering Docker.
    store.create_proof_item(
        "Docker builds", "Built multi-stage Docker images for CI.", ["Docker"]
    )

    insights = store.get_journey_insights()
    assert insights["weekly_effort"] == {
        "crafted_7d": 6,  # app1 (2 runs) + app2 + app3 + app4 + app6 (excludes old run)
        "applied_7d": 1,  # app6 only (excludes app_old)
        "stories_total": 1,
        "active_chapters": 5,  # app1 + app4 + app5(saved) + app6 + app_old (excludes rejected & archived)
    }
    assert insights["stage_counts"] == {
        "saved": 1,
        "tailored": 2,  # app1 tailored + app4 legacy 'active'
        "applied": 2,   # app6 + app_old
        "interviewing": 0,
        "offer": 0,
        "archived": 1,
    }

    by_skill = {g["skill"]: g for g in insights["field_gaps"]}
    assert list(by_skill.keys()) == ["docker", "kafka", "terraform"]
    assert by_skill["docker"]["role_count"] == 2
    assert by_skill["docker"]["covered_in_vault"] is True
    assert len(by_skill["docker"]["example_roles"]) == 2
    assert by_skill["kafka"]["role_count"] == 1
    assert by_skill["kafka"]["covered_in_vault"] is False
    assert by_skill["terraform"]["role_count"] == 1
    assert by_skill["terraform"]["covered_in_vault"] is False
    assert "rust" not in by_skill
    assert "graphql" not in by_skill
