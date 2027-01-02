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

    assert db_schema_version(profile_path) == 5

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
        "overdue_followups": [],
        "funnel": {
            "tailored": 0,
            "applied": 0,
            "interviewing": 0,
            "offer": 0,
            "tailored_to_applied": None,
            "applied_to_interviewing": None,
            "interviewing_to_offer": None,
        },
        "diagnostic": {
            "stage": "insufficient_data",
            "headline": "Gathering signal",
            "explanation": "Log at least 5 applied chapters to see reliable conversion bottlenecks and tailored next steps.",
            "next_action_label": "Tailor a chapter",
            "next_action_target": "craft",
        },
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


def test_journey_insights_overdue_followups_and_funnel_conversion(tmp_path):
    store = _make_store(tmp_path)
    now = time.time()

    def _set_applied_at(app_id: int, days_ago: float) -> None:
        conn = store.connect_profile()
        try:
            with conn:
                conn.execute(
                    "UPDATE applications SET applied_at = ? WHERE id = ?",
                    (now - days_ago * 86400, app_id),
                )
        finally:
            conn.close()

    # Saved bookmark: excluded from both funnel and overdue_followups.
    store.save_application_bookmark("Saved Role\nPython")

    # Tailored (1) + legacy active (1) = 2 tailored-only.
    app_tailored, _ = store.record_application_attempt(
        "Tailored Role\nFastAPI", "R", "s-t1", {"score": 70}
    )
    assert app_tailored is not None
    app_active, _ = store.record_application_attempt(
        "Legacy Active Role\nGo", "R", "s-t2", {"score": 72}
    )
    assert app_active is not None
    store.update_application(app_active, status="active")

    # Applied 3 days ago: counted in funnel, NOT overdue.
    app_recent, _ = store.record_application_attempt(
        "Recent Applied Role\nAPI", "R", "s-a3", {"score": 75}
    )
    assert app_recent is not None
    store.update_application(app_recent, status="applied")
    _set_applied_at(app_recent, 3)

    # Applied 9 days ago with note: overdue #2.
    app_9d, _ = store.record_application_attempt(
        "Nine Day Role\nBackend", "R", "s-a9", {"score": 80}
    )
    assert app_9d is not None
    store.update_application(app_9d, status="applied", note="Met hiring manager")
    _set_applied_at(app_9d, 9)

    # Applied 14 days ago: overdue #1 (oldest first).
    app_14d, _ = store.record_application_attempt(
        "Fourteen Day Role\nPlatform", "R", "s-a14", {"score": 82}
    )
    assert app_14d is not None
    store.update_application(app_14d, status="applied")
    _set_applied_at(app_14d, 14)

    # Interviewing (12d) and offer (20d): in funnel, NOT overdue.
    app_int, _ = store.record_application_attempt(
        "Interview Role\nML", "R", "s-int", {"score": 85}
    )
    assert app_int is not None
    store.update_application(app_int, status="interviewing")
    _set_applied_at(app_int, 12)

    app_offer, _ = store.record_application_attempt(
        "Offer Role\nInfra", "R", "s-off", {"score": 90}
    )
    assert app_offer is not None
    store.update_application(app_offer, status="offer")
    _set_applied_at(app_offer, 20)

    # Archived and rejected applied 30 days ago: excluded from both.
    app_arch, _ = store.record_application_attempt(
        "Archived Role\nRust", "R", "s-arch", {"score": 60}
    )
    assert app_arch is not None
    store.update_application(app_arch, status="archived")
    _set_applied_at(app_arch, 30)

    app_rej, _ = store.record_application_attempt(
        "Rejected Role\nRuby", "R", "s-rej", {"score": 55}
    )
    assert app_rej is not None
    store.update_application(app_rej, status="rejected")
    _set_applied_at(app_rej, 30)

    insights = store.get_journey_insights()
    overdue = insights["overdue_followups"]
    assert [row["application_id"] for row in overdue] == [app_14d, app_9d]
    assert overdue[0]["title"] == "Fourteen Day Role"
    assert overdue[0]["days_since_applied"] >= 14
    assert overdue[0]["note"] == ""
    assert overdue[1]["title"] == "Nine Day Role"
    assert overdue[1]["days_since_applied"] >= 9
    assert overdue[1]["note"] == "Met hiring manager"

    # Cumulative funnel: offer=1, interviewing=2, applied=5, tailored=7.
    assert insights["funnel"] == {
        "tailored": 7,
        "applied": 5,
        "interviewing": 2,
        "offer": 1,
        "tailored_to_applied": round(5 / 7, 3),
        "applied_to_interviewing": round(2 / 5, 3),
        "interviewing_to_offer": round(1 / 2, 3),
    }

    # Cap overdue_followups at 10 when more than 10 applied chapters are overdue.
    for idx in range(12):
        extra_id, _ = store.record_application_attempt(
            f"Old Applied {idx}\nSQL", "R", f"s-cap-{idx}", {"score": 70}
        )
        assert extra_id is not None
        store.update_application(extra_id, status="applied")
        _set_applied_at(extra_id, 10 + idx)

    capped = store.get_journey_insights()["overdue_followups"]
    assert len(capped) == 10
    assert capped[0]["days_since_applied"] >= 21


def test_delete_run_sessions_purges_matching_idempotency_keys_and_guards_bad_json(tmp_path):
    store = _make_store(tmp_path)
    store.start_run("sess-del", "done")
    store.start_run("sess-keep", "done")
    claim_del = store.claim_idempotency_key("k-del", "step2", "h1")
    assert claim_del.status == "acquired"
    store.complete_idempotency_key("k-del", {"session": "sess-del", "optimized_resume": "PRIVATE"})
    claim_keep = store.claim_idempotency_key("k-keep", "step2", "h2")
    assert claim_keep.status == "acquired"
    store.complete_idempotency_key("k-keep", {"session": "sess-keep", "optimized_resume": "KEEP"})

    # Malformed response_json must never crash deletion.
    conn = store.connect_runs()
    try:
        with conn:
            conn.execute(
                "INSERT INTO idempotency_keys(key, endpoint, request_hash, state, response_json, error_message, created_at, updated_at, expires_at)"
                " VALUES ('k-bad', 'step2', 'h3', 'succeeded', 'not-json', '', 0, 0, ?)",
                (time.time() + 3600,),
            )
    finally:
        conn.close()

    assert store.delete_run_sessions(["sess-del"]) == 1

    conn = store.connect_runs()
    try:
        keys = {r[0] for r in conn.execute("SELECT key FROM idempotency_keys")}
    finally:
        conn.close()
    assert keys == {"k-keep", "k-bad"}
    assert not Path(str(tmp_path / "runs.sqlite3") + "-wal").exists()
    assert not Path(str(tmp_path / "runs.sqlite3") + "-shm").exists()


def test_delete_artifact_dirs_rejects_traversal_empty_and_trailing_artifacts(tmp_path):
    store = _make_store(tmp_path)
    root = tmp_path / "artifacts"
    root.mkdir()
    sentinel = root / "runs.sqlite3"
    sentinel.write_text("keep", encoding="utf-8")
    valid_dir = root / "sess-valid"
    valid_dir.mkdir()
    (valid_dir / "resume.pdf").write_bytes(b"pdf")
    outside_dir = tmp_path / "outside"
    outside_dir.mkdir()

    removed = store._delete_artifact_dirs(
        ["", ".", "..", "nested/bad"],
        [
            {"url": "/api/v1/artifacts"},
            {"url": "/api/v1/artifacts//resume-pdf"},
            {"url": "/api/v1/artifacts/./resume-pdf"},
            {"url": "/api/v1/artifacts/../outside/resume-pdf"},
            {"url": "/api/v1/artifacts/sess-valid/resume-pdf"},
        ],
    )
    assert removed == 1
    assert sentinel.exists()
    assert outside_dir.exists()
    assert not valid_dir.exists()


def test_delete_artifact_dirs_protects_output_upload_dir(tmp_path, monkeypatch):
    import agent.config as cfg

    store = _make_store(tmp_path)
    root = tmp_path / "artifacts"
    uploads = root / "uploads"
    uploads.mkdir(parents=True)
    uploaded = uploads / "foo.pdf"
    uploaded.write_bytes(b"%PDF-1.4")
    monkeypatch.setattr(cfg, "OUTPUT_UPLOAD_DIR", uploads)

    removed = store._delete_artifact_dirs(
        [],
        [{"url": "/api/v1/artifacts/uploads/foo.pdf"}],
    )
    assert removed == 0
    assert uploads.is_dir()
    assert uploaded.exists()


def test_mark_idempotency_unknown_does_not_overwrite_terminal_states(tmp_path):
    store = _make_store(tmp_path)
    assert store.claim_idempotency_key("k-succ", "step1", "h1").status == "acquired"
    store.complete_idempotency_key("k-succ", {"session": "s-succ"})
    store.mark_idempotency_unknown("k-succ", "late disconnect")

    assert store.claim_idempotency_key("k-fail", "step1", "h2").status == "acquired"
    store.fail_idempotency_key("k-fail", "pipeline boom")
    store.mark_idempotency_unknown("k-fail", "late disconnect")

    assert store.claim_idempotency_key("k-prog", "step1", "h3").status == "acquired"
    store.mark_idempotency_unknown("k-prog", "dropped")

    conn = store.connect_runs()
    try:
        rows = {
            r["key"]: (r["state"], r["response_json"], r["error_message"])
            for r in conn.execute(
                "SELECT key, state, response_json, error_message FROM idempotency_keys"
            )
        }
    finally:
        conn.close()

    assert rows["k-succ"][0] == "succeeded"
    assert json.loads(rows["k-succ"][1]) == {"session": "s-succ"}
    assert rows["k-succ"][2] == ""
    assert rows["k-fail"] == ("failed", None, "pipeline boom")
    assert rows["k-prog"] == ("unknown", None, "dropped")


def test_skills_skip_none_and_non_strings_and_stub_merge_repoints_proof_items(tmp_path):
    from server.workspace_store import _normalize_skills, _parse_skills_json

    assert _normalize_skills(["Python", None, 123, "  ", "python", "SQL"]) == ["Python", "SQL"]  # type: ignore[list-item]
    assert _parse_skills_json(json.dumps(["Python", None, 42, "", {"a": 1}, "SQL"])) == ["Python", "SQL"]

    store = _make_store(tmp_path)
    survivor, _ = store.record_application_attempt(
        "Role X\nPython", "Resume X", "sess-x1", {"score": 77}
    )
    stub, _ = store.save_application_bookmark("Role X\nPython (saved)", note="Saved note")
    proof = store.create_proof_item(
        "Linked story", "Built APIs.", ["Python"], source_app_id=stub["id"]
    )
    assert proof["source_app_id"] == stub["id"]

    merged_id, _ = store.record_application_attempt(
        "Role X\nPython", "Resume X", "sess-x2", {"score": 85}, application_id=stub["id"]
    )
    assert merged_id == survivor
    reloaded = store.get_proof_items_by_ids([proof["id"]])[0]
    assert reloaded["source_app_id"] == survivor

    with pytest.raises(LookupError):
        store.create_proof_item("Bad FK", "Story", [], source_app_id=999999)
    with pytest.raises(LookupError):
        store.update_proof_item(proof["id"], source_app_id=999999)


def test_journey_insights_malformed_json_and_vault_match_parity(tmp_path):
    store = _make_store(tmp_path)
    app_bad, _ = store.record_application_attempt(
        "Malformed Role", "Resume Bad", "sess-bad", {"score": 50}
    )
    conn = store.connect_profile()
    try:
        with conn:
            conn.execute(
                "UPDATE runs SET result_json = 'not-valid-json' WHERE application_id = ?",
                (app_bad,),
            )
    finally:
        conn.close()

    # Cross-item bleed check: item 1 ends with 'google', item 2 starts with 'cloud'.
    # Reverse-skill parity check: item 3 has skill 'Docker', gap is 'docker containers'.
    store.record_application_attempt(
        "Cloud Role",
        "Resume Cloud",
        "sess-cloud",
        {
            "score": 70,
            "requirement_matches": [
                {"status": "gap", "requirement": "Cloud", "missing": ["google cloud", "docker containers"]}
            ],
        },
    )
    store.create_proof_item("Item One", "Worked at Google", [])
    store.create_proof_item("Item Two", "Cloud migration project", [])
    store.create_proof_item("Container Work", "Shipped services.", ["Docker"])

    insights = store.get_journey_insights()
    by_skill = {g["skill"]: g for g in insights["field_gaps"]}
    assert by_skill["google cloud"]["covered_in_vault"] is False
    assert by_skill["docker containers"]["covered_in_vault"] is True


def test_cleanup_protects_uploads_and_background_worker_sweeps_orphans(tmp_path, monkeypatch):
    import agent.config as cfg

    root = tmp_path / "artifacts"
    uploads = root / "uploads"
    stale_req = root / "old-session"
    uploads.mkdir(parents=True)
    stale_req.mkdir(parents=True)
    orphan = uploads / "resume_upload_stale.pdf"
    orphan.write_bytes(b"pdf")
    old_mtime = time.time() - 48 * 3600
    import os
    os.utime(uploads, (old_mtime, old_mtime))
    os.utime(stale_req, (old_mtime, old_mtime))
    os.utime(orphan, (old_mtime, old_mtime))

    monkeypatch.setattr(cfg, "OUTPUT_ROOT", root)
    monkeypatch.setattr(cfg, "OUTPUT_UPLOAD_DIR", uploads)

    assert cfg._cleanup_stale_request_dirs(max_age_hours=24) == 1
    assert uploads.is_dir()
    assert not stale_req.exists()

    # Run exactly one iteration of the background cleanup worker loop.
    class StopLoop(BaseException):
        pass

    calls = {"n": 0}
    def fake_sleep(_):
        calls["n"] += 1
        if calls["n"] > 1:
            raise StopLoop()

    monkeypatch.setattr(time, "sleep", fake_sleep)
    monkeypatch.setattr(cfg, "_cleanup_stale_request_dirs", lambda max_age_hours=24: 0)
    captured_target = {}

    class FakeThread:
        def __init__(self, *, target, name, daemon):
            captured_target["fn"] = target
        def start(self):
            pass

    import threading
    monkeypatch.setattr(threading, "Thread", FakeThread)
    cfg.start_background_cleanup(interval_seconds=1, max_age_hours=24)
    with pytest.raises(StopLoop):
        captured_target["fn"]()
    assert not orphan.exists()


def test_graph_checkpoint_delete_checkpoints_wal_without_unlinking(tmp_path, monkeypatch):
    import agent.db_utils as db_utils
    import agent.graphs as graphs

    unlinked = []
    monkeypatch.setattr(db_utils, "remove_wal_residue", lambda p: unlinked.append(p))

    db_path = tmp_path / "cp.sqlite3"
    conn = sqlite3.connect(str(db_path))
    conn.execute("PRAGMA journal_mode = WAL")
    conn.execute("CREATE TABLE checkpoints (thread_id TEXT)")
    conn.execute("CREATE TABLE writes (thread_id TEXT)")
    conn.execute("INSERT INTO checkpoints VALUES ('s1'), ('s2')")
    conn.execute("INSERT INTO writes VALUES ('s1'), ('s2')")
    conn.commit()

    executed = []
    class ProxyConn:
        def __enter__(self):
            conn.__enter__()
            return self
        def __exit__(self, *args):
            return conn.__exit__(*args)
        def execute(self, sql, params=()):
            executed.append(sql)
            return conn.execute(sql, params)

    class FakeCP:
        def __init__(self):
            self.conn = ProxyConn()

    class FakeApp:
        checkpointer = FakeCP()

    monkeypatch.setattr(graphs, "agent_app", FakeApp())
    try:
        graphs.delete_checkpoint_threads(["s1"])
        graphs.delete_all_checkpoint_threads()
    finally:
        conn.close()

    assert unlinked == []
    assert executed.count("PRAGMA wal_checkpoint(TRUNCATE)") == 2


def test_story_lens_company_values_and_v3_stub_merge(tmp_path):
    """Profile schema v3 adds applications.company_values and proof_items.story_lens,
    validates story_lens, and preserves company_values on stub-collision merge."""
    store = _make_store(tmp_path)
    store.connect_profile().close()
    assert db_schema_version(tmp_path / "profile.sqlite3") == 5

    proof = store.create_proof_item(
        "Cut forecast error",
        "Goal: Improve short-shelf-life forecast.\nOutcome: 33% relative error drop.",
        ["Forecasting"],
        story_lens="failure",
    )
    assert proof["story_lens"] == "failure"
    updated_proof = store.update_proof_item(proof["id"], story_lens="leadership")
    assert updated_proof is not None and updated_proof["story_lens"] == "leadership"
    with pytest.raises(ValueError, match="story_lens"):
        store.create_proof_item("Bad lens", "Some real story", [], story_lens="myth")

    jd = "Senior Data Scientist\nBuild production demand forecasts."
    resume = "Jane Doe\nData scientist building forecasting pipelines."
    survivor, _ = store.record_application_attempt(
        jd, resume, "sess-existing", {"score": 80, "ats_percentage": 70, "llm_quality_score": 85}
    )
    stub, created = store.save_application_bookmark(f"{jd} (saved)", note="Keep me")
    assert created is True
    assert stub["id"] != survivor
    updated_stub = store.update_application(
        stub["id"], company_values="Ownership, customer focus"
    )
    assert updated_stub is not None and updated_stub["company_values"] == "Ownership, customer focus"

    merged_id, _ = store.record_application_attempt(
        jd,
        resume,
        "sess-merge",
        {"score": 88, "ats_percentage": 78, "llm_quality_score": 90},
        application_id=stub["id"],
    )
    assert merged_id == survivor
    detail = store.get_application(survivor)
    assert detail is not None
    assert detail["note"] == "Keep me"
    assert detail["company_values"] == "Ownership, customer focus"


def test_legacy_applied_chapters_with_null_applied_at_trigger_followups(tmp_path):
    now = time.time()

    # 1) v1 -> v3 migration backfills applied_at only for applied/interviewing/offer rows.
    v1_dir = tmp_path / "v1"
    v1_dir.mkdir()
    v1_db = v1_dir / "profile.sqlite3"
    conn = sqlite3.connect(str(v1_db))
    conn.execute(
        """CREATE TABLE applications (
            id                INTEGER PRIMARY KEY AUTOINCREMENT,
            jd_hash           TEXT NOT NULL,
            resume_hash       TEXT NOT NULL,
            title             TEXT NOT NULL DEFAULT '',
            job_text          TEXT NOT NULL DEFAULT '',
            resume_text       TEXT NOT NULL DEFAULT '',
            status            TEXT NOT NULL DEFAULT 'tailored',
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
    ids = {}
    for key, status, created_at, updated_at in (
        ("applied", "applied", now - 13 * 86400, now - 12 * 86400),
        ("interviewing", "interviewing", now - 13 * 86400, now - 11 * 86400),
        ("offer", "offer", now - 13 * 86400, now - 10 * 86400),
        ("zero_updated", "applied", now - 14 * 86400, 0.0),
        ("zero_with_run", "applied", 0.0, 0.0),
        ("active", "active", now - 13 * 86400, now - 12 * 86400),
    ):
        cur = conn.execute(
            "INSERT INTO applications(jd_hash, resume_hash, title, job_text, resume_text, status, created_at, updated_at)"
            " VALUES(?,?,?,?,?,?,?,?)",
            (f"jd-{key}", f"r-{key}", f"Legacy {key}", "JD", "Res", status, created_at, updated_at),
        )
        ids[key] = cur.lastrowid
    conn.execute(
        "INSERT INTO runs(application_id, session, score, ats_percentage, llm_score, review_failed, result_json, created_at, updated_at)"
        " VALUES(?,?,?,?,?,?,?,?,?)",
        (ids["zero_with_run"], "s-v1-run", 80.0, 75.0, 85.0, 0, "{}", now - 15 * 86400, now - 15 * 86400),
    )
    ensure_db_migrations(conn, 1)
    conn.execute("PRAGMA user_version = 1")
    conn.commit()
    conn.close()

    v1_store = _make_store(v1_dir)
    v1_store.connect_profile().close()
    v1_store.connect_profile().close()
    assert db_schema_version(v1_db) == 5
    assert v1_store.get_application(ids["active"])["applied_at"] is None
    assert v1_store.get_application(ids["applied"])["applied_at"] == pytest.approx(now - 12 * 86400, abs=2)
    assert v1_store.get_application(ids["interviewing"])["applied_at"] == pytest.approx(now - 11 * 86400, abs=2)
    assert v1_store.get_application(ids["offer"])["applied_at"] == pytest.approx(now - 10 * 86400, abs=2)
    # Zero updated_at falls back to positive created_at rather than poisoning applied_at with 0.0.
    assert v1_store.get_application(ids["zero_updated"])["applied_at"] == pytest.approx(now - 14 * 86400, abs=2)
    # Zero created_at/updated_at recovers the latest positive run timestamp when one exists.
    assert v1_store.get_application(ids["zero_with_run"])["applied_at"] == pytest.approx(now - 15 * 86400, abs=2)
    v1_overdue = v1_store.get_journey_insights()["overdue_followups"]
    assert [row["application_id"] for row in v1_overdue] == [
        ids["zero_with_run"],
        ids["zero_updated"],
        ids["applied"],
    ]
    assert v1_overdue[0]["days_since_applied"] >= 15
    assert v1_overdue[1]["days_since_applied"] >= 14
    assert v1_overdue[2]["days_since_applied"] >= 12

    # 2) Already-v3 DB edge cases: NULL applied_at, 0.0 updated_at, negative ts, both zero (no runs vs runs), re-tailor, archive.
    v3_store = _make_store(tmp_path / "v3")
    old_null_id, _ = v3_store.record_application_attempt(
        "Old Null Applied\nPython", "R1", "s-null-old", {"score": 80}
    )
    zero_upd_id, _ = v3_store.record_application_attempt(
        "Zero Updated Applied\nSQL", "R2", "s-zero-upd", {"score": 79}
    )
    both_zero_id, _ = v3_store.record_application_attempt(
        "Both Zero Applied\nBash", "R3", "s-both-zero", {"score": 77}
    )
    zero_with_run_id, _ = v3_store.record_application_attempt(
        "Zero With Run Applied\nTypeScript", "R8", "s-zero-run", {"score": 83}
    )
    retailor_zero_run_id, _ = v3_store.record_application_attempt(
        "Retailor Zero Run Role\nElixir", "R9", "s-retailor-zero-run", {"score": 84}
    )
    neg_ts_id, _ = v3_store.record_application_attempt(
        "Negative Ts Applied\nC", "R4", "s-neg-ts", {"score": 76}
    )
    retailor_id, _ = v3_store.record_application_attempt(
        "Retailor Legacy Role\nRust", "R5", "s-retailor", {"score": 81}
    )
    archive_id, _ = v3_store.record_application_attempt(
        "Archive Legacy Role\nGo", "R6", "s-archive", {"score": 82}
    )
    recent_null_id, _ = v3_store.record_application_attempt(
        "Recent Null Applied\nJava", "R7", "s-null-new", {"score": 78}
    )
    for app_id in (
        old_null_id,
        zero_upd_id,
        both_zero_id,
        zero_with_run_id,
        retailor_zero_run_id,
        neg_ts_id,
        retailor_id,
        archive_id,
        recent_null_id,
    ):
        assert app_id is not None
        v3_store.update_application(app_id, status="applied")

    conn = v3_store.connect_profile()
    try:
        with conn:
            conn.execute(
                "UPDATE applications SET applied_at = NULL, created_at = ?, updated_at = ? WHERE id = ?",
                (now - 11 * 86400, now - 10 * 86400, old_null_id),
            )
            conn.execute(
                "UPDATE applications SET applied_at = NULL, created_at = ?, updated_at = 0.0 WHERE id = ?",
                (now - 15 * 86400, zero_upd_id),
            )
            conn.execute(
                "UPDATE applications SET applied_at = NULL, created_at = 0.0, updated_at = 0.0 WHERE id = ?",
                (both_zero_id,),
            )
            conn.execute("DELETE FROM runs WHERE application_id = ?", (both_zero_id,))
            conn.execute(
                "UPDATE applications SET applied_at = NULL, created_at = 0.0, updated_at = 0.0 WHERE id = ?",
                (zero_with_run_id,),
            )
            conn.execute(
                "UPDATE runs SET created_at = ?, updated_at = ? WHERE application_id = ?",
                (now - 16 * 86400, now - 16 * 86400, zero_with_run_id),
            )
            conn.execute(
                "UPDATE applications SET applied_at = NULL, created_at = 0.0, updated_at = 0.0 WHERE id = ?",
                (retailor_zero_run_id,),
            )
            conn.execute(
                "UPDATE runs SET created_at = ?, updated_at = ? WHERE application_id = ?",
                (now - 15.5 * 86400, now - 15.5 * 86400, retailor_zero_run_id),
            )
            conn.execute(
                "UPDATE applications SET applied_at = NULL, created_at = ?, updated_at = -1.0 WHERE id = ?",
                (now - 13 * 86400, neg_ts_id),
            )
            conn.execute(
                "UPDATE applications SET applied_at = NULL, created_at = ?, updated_at = ? WHERE id = ?",
                (now - 12 * 86400, now - 9 * 86400, retailor_id),
            )
            conn.execute(
                "UPDATE applications SET applied_at = NULL, created_at = ?, updated_at = ? WHERE id = ?",
                (now - 12 * 86400, now - 8 * 86400, archive_id),
            )
            conn.execute(
                "UPDATE applications SET applied_at = NULL, created_at = ?, updated_at = ? WHERE id = ?",
                (now - 3 * 86400, now - 2 * 86400, recent_null_id),
            )
    finally:
        conn.close()

    insights = v3_store.get_journey_insights()
    assert insights["weekly_effort"]["applied_7d"] == 0
    overdue_ids = [row["application_id"] for row in insights["overdue_followups"]]
    assert overdue_ids == [
        zero_with_run_id,
        retailor_zero_run_id,
        zero_upd_id,
        neg_ts_id,
        old_null_id,
        retailor_id,
        archive_id,
    ]

    # Note edit preserves positive historical timestamp or latest run timestamp, never stamps now when none exists.
    updated_old = v3_store.update_application(old_null_id, note="Followed up on LinkedIn")
    assert updated_old is not None and updated_old["applied_at"] == pytest.approx(now - 10 * 86400, abs=2)
    updated_zero_run = v3_store.update_application(zero_with_run_id, note="Checked runs")
    assert updated_zero_run is not None and updated_zero_run["applied_at"] == pytest.approx(now - 16 * 86400, abs=2)
    updated_zero = v3_store.update_application(both_zero_id, note="Unknown date")
    assert updated_zero is not None and updated_zero["applied_at"] is None
    assert v3_store.get_journey_insights()["weekly_effort"]["applied_7d"] == 0
    updated_neg = v3_store.update_application(neg_ts_id, company_values="Craft")
    assert updated_neg is not None and updated_neg["applied_at"] == pytest.approx(now - 13 * 86400, abs=2)

    # Transitioning legacy applied (NULL applied_at) -> archived freezes historical applied_at.
    archived = v3_store.update_application(archive_id, status="archived")
    assert archived is not None and archived["applied_at"] == pytest.approx(now - 8 * 86400, abs=2)

    # Re-tailoring via record_application_attempt freezes legacy applied_at before bumping updated_at or inserting a new run.
    merged_id, _ = v3_store.record_application_attempt(
        "Retailor Legacy Role\nRust", "R5", "s-retailor-2", {"score": 85}
    )
    assert merged_id == retailor_id
    after_retailor = v3_store.get_application(retailor_id)
    assert after_retailor is not None and after_retailor["applied_at"] == pytest.approx(now - 9 * 86400, abs=2)

    merged_zero_run_id, _ = v3_store.record_application_attempt(
        "Retailor Zero Run Role\nElixir", "R9", "s-retailor-zero-2", {"score": 86}
    )
    assert merged_zero_run_id == retailor_zero_run_id
    after_retailor_zero_run = v3_store.get_application(retailor_zero_run_id)
    assert after_retailor_zero_run is not None
    assert after_retailor_zero_run["applied_at"] == pytest.approx(now - 15.5 * 86400, abs=2)
