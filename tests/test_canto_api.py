"""API contract, validation, auth, and lifecycle tests for Canto REST endpoints."""

import os
import sys
import time
from pathlib import Path

import pytest

os.environ["LANGCHAIN_TRACING_V2"] = "false"
os.environ.setdefault("GROQ_API_KEY", "gsk_test_dummy_key_for_tests")

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from fastapi.testclient import TestClient  # noqa: E402

import agent  # noqa: E402
import agent.config  # noqa: E402
import agent.tracing  # noqa: E402
import server.app as server_app  # noqa: E402
from server.workspace_store import (  # noqa: E402
    NullCheckpointDeleter,
    WorkspaceStore,
    use_workspace_store,
)

JD = "Senior Backend Engineer\nBuild Python FastAPI services and PostgreSQL pipelines."


def _make_store(tmp_path: Path, *, profile_enabled: bool = True) -> WorkspaceStore:
    return WorkspaceStore(
        profile_db_path=tmp_path / "profile.sqlite3",
        runs_db_path=tmp_path / "runs.sqlite3",
        profile_enabled=profile_enabled,
        output_root=tmp_path / "artifacts",
        checkpoint_deleter=NullCheckpointDeleter(),
    )


@pytest.fixture
def isolated_env(monkeypatch, tmp_path):
    monkeypatch.setattr(agent.tracing, "_KNOWN_NAMES", [])
    monkeypatch.setattr(agent.tracing, "_NAME_MASKS", None)
    monkeypatch.setattr(agent.config, "OUTPUT_ROOT", tmp_path / "artifacts")
    monkeypatch.setattr(agent.config, "OUTPUT_UPLOAD_DIR", tmp_path / "uploads")
    store = _make_store(tmp_path)
    app_instance = server_app.create_app()
    with use_workspace_store(store):
        yield {
            "client": TestClient(app_instance),
            "store": store,
            "app": app_instance,
            "tmp_path": tmp_path,
        }


def test_bookmark_create_dedup_and_validation(isolated_env, tmp_path):
    client = isolated_env["client"]
    store = isolated_env["store"]

    # 1. Create bookmark -> 201 saved chapter
    r1 = client.post(
        "/api/v1/applications",
        json={"job_text": JD, "note": "Strong engineering culture"},
    )
    assert r1.status_code == 201
    created = r1.json()
    assert created["status"] == "saved"
    assert created["title"] == "Senior Backend Engineer"
    assert created["note"] == "Strong engineering culture"
    assert created["applied_at"] is None
    assert created["attempts"] == 0

    # 2. Duplicate whitespace-normalized JD -> 200 with exact same row
    r2 = client.post(
        "/api/v1/applications",
        json={
            "title": "Should Not Duplicate",
            "job_text": "  Senior Backend Engineer\nBuild   Python FastAPI services and PostgreSQL pipelines.  ",
            "note": "Different note",
        },
    )
    assert r2.status_code == 200
    deduped = r2.json()
    assert deduped["id"] == created["id"]
    assert deduped["note"] == "Strong engineering culture"

    saved_list = client.get("/api/v1/applications?status=saved").json()
    assert saved_list["pagination"]["total_items"] == 1
    assert saved_list["applications"][0]["id"] == created["id"]
    assert saved_list["applications"][0]["note"] == "Strong engineering culture"
    assert saved_list["applications"][0]["applied_at"] is None

    # 3. Legacy 'active' row matches both ?status=tailored and ?status=active
    legacy_app_id, _ = store.record_application_attempt(
        "Platform Engineer\nKubernetes & Go",
        "Alex Rivera\nGo and Kubernetes",
        "sess-legacy",
        {"score": 81},
    )
    assert legacy_app_id is not None
    store.update_application(legacy_app_id, status="active")

    tailored_page = client.get("/api/v1/applications?status=tailored").json()
    active_page = client.get("/api/v1/applications?status=active").json()
    assert tailored_page["pagination"]["total_items"] == 1
    assert active_page["pagination"]["total_items"] == 1
    assert tailored_page["applications"][0]["id"] == legacy_app_id
    assert active_page["applications"][0]["id"] == legacy_app_id

    # 4. Boundary validation (422 VALIDATION_ERROR and 413 PAYLOAD_TOO_LARGE)
    r_blank = client.post("/api/v1/applications", json={"job_text": "   "})
    assert r_blank.status_code == 422
    assert r_blank.json()["error"]["code"] == "VALIDATION_ERROR"

    r_oversize = client.post(
        "/api/v1/applications",
        json={"job_text": "x" * (agent.config.MAX_JOB_CHARS + 1)},
    )
    assert r_oversize.status_code == 413
    assert r_oversize.json()["error"]["code"] == "PAYLOAD_TOO_LARGE"

    r_title = client.post(
        "/api/v1/applications",
        json={"title": "t" * 121, "job_text": JD},
    )
    assert r_title.status_code == 422
    assert r_title.json()["error"]["code"] == "VALIDATION_ERROR"

    r_note = client.post(
        "/api/v1/applications",
        json={"job_text": JD, "note": "n" * 1001},
    )
    assert r_note.status_code == 422
    assert r_note.json()["error"]["code"] == "VALIDATION_ERROR"

    # 5. Profile-disabled store -> 409 CONFLICT
    disabled = _make_store(tmp_path / "disabled", profile_enabled=False)
    with use_workspace_store(disabled):
        r_disabled = client.post("/api/v1/applications", json={"job_text": JD})
    assert r_disabled.status_code == 409
    body_disabled = r_disabled.json()
    assert body_disabled["error"]["code"] == "CONFLICT"
    assert body_disabled["detail"] == body_disabled["error"]["message"]


def test_patch_application_stage_and_note(isolated_env):
    client = isolated_env["client"]

    created = client.post(
        "/api/v1/applications",
        json={"title": "Staff API Engineer", "job_text": JD},
    ).json()
    app_id = created["id"]
    assert created["applied_at"] is None

    # Stamp applied_at on transition to applied
    r_applied = client.patch(
        f"/api/v1/applications/{app_id}",
        json={"status": "applied", "note": "Referred by Sam"},
    )
    assert r_applied.status_code == 200
    applied_body = r_applied.json()
    assert applied_body["status"] == "applied"
    assert applied_body["note"] == "Referred by Sam"
    first_applied_at = applied_body["applied_at"]
    assert isinstance(first_applied_at, float) and first_applied_at > 0

    # Preserve applied_at across subsequent stage progressions and note edits/clearing
    time.sleep(0.02)
    r_note = client.patch(
        f"/api/v1/applications/{app_id}",
        json={"note": "Recruiter screen scheduled"},
    )
    assert r_note.status_code == 200
    assert r_note.json()["applied_at"] == first_applied_at
    assert r_note.json()["note"] == "Recruiter screen scheduled"

    time.sleep(0.02)
    r_interview = client.patch(
        f"/api/v1/applications/{app_id}",
        json={"status": "interviewing"},
    )
    assert r_interview.status_code == 200
    assert r_interview.json()["status"] == "interviewing"
    assert r_interview.json()["applied_at"] == first_applied_at

    r_clear = client.patch(f"/api/v1/applications/{app_id}", json={"note": ""})
    assert r_clear.status_code == 200
    assert r_clear.json()["note"] == ""
    assert r_clear.json()["applied_at"] == first_applied_at

    # Detail endpoint exposes additive note & applied_at
    detail = client.get(f"/api/v1/applications/{app_id}").json()
    assert detail["note"] == ""
    assert detail["applied_at"] == first_applied_at

    # Validation & 404 checks
    r_bad_status = client.patch(
        f"/api/v1/applications/{app_id}", json={"status": "not-a-stage"}
    )
    assert r_bad_status.status_code == 422
    assert r_bad_status.json()["error"]["code"] == "VALIDATION_ERROR"

    r_bad_note = client.patch(
        f"/api/v1/applications/{app_id}", json={"note": "x" * 1001}
    )
    assert r_bad_note.status_code == 422
    assert r_bad_note.json()["error"]["code"] == "VALIDATION_ERROR"

    r_bad_id = client.patch("/api/v1/applications/0", json={"note": "ok"})
    assert r_bad_id.status_code == 422
    assert r_bad_id.json()["error"]["code"] == "VALIDATION_ERROR"

    r_missing = client.patch("/api/v1/applications/999999", json={"status": "applied"})
    assert r_missing.status_code == 404
    assert r_missing.json()["error"]["code"] == "UNKNOWN_APPLICATION"


def test_journey_insights_endpoint(isolated_env):
    client = isolated_env["client"]
    store = isolated_env["store"]

    app1, _ = store.record_application_attempt(
        "Platform Role\nDocker & Kafka",
        "Resume 1",
        "sess-j1",
        {
            "score": 78,
            "requirement_matches": [
                {"status": "gap", "requirement": "Infra", "missing": ["Docker", "Kafka"]}
            ],
        },
    )
    assert app1 is not None

    app2, _ = store.record_application_attempt(
        "Backend Role\nDocker",
        "Resume 2",
        "sess-j2",
        {
            "score": 71,
            "requirement_matches": [
                {"status": "gap", "requirement": "Deploy", "missing": ["docker"]}
            ],
        },
    )
    assert app2 is not None
    store.update_application(app2, status="rejected")

    app3, _ = store.record_application_attempt(
        "Systems Role\nRust",
        "Resume 3",
        "sess-j3",
        {
            "score": 65,
            "requirement_matches": [
                {"status": "gap", "requirement": "Systems", "missing": ["Rust"]}
            ],
        },
    )
    assert app3 is not None
    store.update_application(app3, status="archived")

    store.save_application_bookmark("Data Role\nAirflow")
    store.create_proof_item(
        "Docker builds", "Containerized 6 services with Docker.", ["Docker"]
    )

    resp = client.get("/api/v1/journey/insights")
    assert resp.status_code == 200
    body = resp.json()
    assert set(body.keys()) == {"weekly_effort", "stage_counts", "field_gaps"}
    assert body["weekly_effort"] == {
        "crafted_7d": 3,
        "applied_7d": 0,
        "stories_total": 1,
        "active_chapters": 2,
    }
    assert body["stage_counts"] == {
        "saved": 1,
        "tailored": 1,
        "applied": 0,
        "interviewing": 0,
        "offer": 0,
        "archived": 1,
    }
    by_skill = {row["skill"]: row for row in body["field_gaps"]}
    assert list(by_skill.keys()) == ["docker", "kafka"]
    assert by_skill["docker"]["role_count"] == 2
    assert by_skill["docker"]["covered_in_vault"] is True
    assert len(by_skill["docker"]["example_roles"]) == 2
    assert by_skill["kafka"]["role_count"] == 1
    assert by_skill["kafka"]["covered_in_vault"] is False


def test_vault_crud_dedup_and_match_endpoints(isolated_env, tmp_path):
    client = isolated_env["client"]

    app_row = client.post("/api/v1/applications", json={"job_text": JD}).json()
    app_id = app_row["id"]

    # 1. Create -> 201
    r_create = client.post(
        "/api/v1/vault",
        json={
            "title": "  Docker platform migration  ",
            "story": "  Containerized 6 services and backed them with PostgreSQL.  ",
            "skills": ["Docker", "PostgreSQL"],
            "source_app_id": app_id,
        },
    )
    assert r_create.status_code == 201
    item1 = r_create.json()
    assert item1["title"] == "Docker platform migration"
    assert item1["story"] == "Containerized 6 services and backed them with PostgreSQL."
    assert item1["skills"] == ["Docker", "PostgreSQL"]
    assert item1["source_app_id"] == app_id

    # 2. Duplicate exact stripped (title, story) -> 201 returning existing row, no duplicate
    r_dup = client.post(
        "/api/v1/vault",
        json={
            "title": "Docker platform migration",
            "story": "Containerized 6 services and backed them with PostgreSQL.",
            "skills": ["Kubernetes"],
        },
    )
    assert r_dup.status_code == 201
    assert r_dup.json()["id"] == item1["id"]

    r_second = client.post(
        "/api/v1/vault",
        json={
            "title": "Incident response automation",
            "story": "Cut MTTR by 45% using Grafana alert pipelines.",
            "skills": ["Grafana", "Prometheus"],
        },
    )
    assert r_second.status_code == 201
    item2 = r_second.json()

    # 3. GET /api/v1/vault with q and skill filters
    all_items = client.get("/api/v1/vault").json()["items"]
    assert len(all_items) == 2

    q_items = client.get("/api/v1/vault?q=docker").json()["items"]
    assert [i["id"] for i in q_items] == [item1["id"]]

    skill_items = client.get("/api/v1/vault?skill=postgresql").json()["items"]
    assert [i["id"] for i in skill_items] == [item1["id"]]

    # 4. PATCH /api/v1/vault/{id}
    r_patch = client.patch(
        f"/api/v1/vault/{item2['id']}",
        json={
            "title": "Observability overhaul",
            "skills": ["Grafana", "OpenTelemetry"],
            "source_app_id": app_id,
        },
    )
    assert r_patch.status_code == 200
    patched = r_patch.json()
    assert patched["title"] == "Observability overhaul"
    assert patched["skills"] == ["Grafana", "OpenTelemetry"]
    assert patched["source_app_id"] == app_id

    # 5. POST /api/v1/vault/match
    r_match = client.post(
        "/api/v1/vault/match",
        json={"gap_labels": ["Docker containers", "Kubernetes", "Postgres"]},
    )
    assert r_match.status_code == 200
    matches = r_match.json()["matches"]
    assert len(matches) == 1
    assert matches[0]["item"]["id"] == item1["id"]
    assert matches[0]["matched_gaps"] == ["Docker containers", "Postgres"]

    # 6. DELETE /api/v1/vault/{id} & subsequent 404 UNKNOWN_PROOF_ITEM
    r_del = client.delete(f"/api/v1/vault/{item2['id']}")
    assert r_del.status_code == 200
    assert r_del.json() == {"deleted": item2["id"]}

    r_patch_404 = client.patch(f"/api/v1/vault/{item2['id']}", json={"title": "Missing"})
    assert r_patch_404.status_code == 404
    assert r_patch_404.json()["error"]["code"] == "UNKNOWN_PROOF_ITEM"

    r_del_404 = client.delete(f"/api/v1/vault/{item2['id']}")
    assert r_del_404.status_code == 404
    assert r_del_404.json()["error"]["code"] == "UNKNOWN_PROOF_ITEM"

    # 7. Boundary validation -> 422 VALIDATION_ERROR
    invalid_creates = [
        {"title": "   ", "story": "Valid story", "skills": []},
        {"title": "t" * 121, "story": "Valid story", "skills": []},
        {"title": "Valid title", "story": "   ", "skills": []},
        {"title": "Valid title", "story": "s" * 1501, "skills": []},
        {"title": "Valid title", "story": "Valid story", "skills": [f"s{i}" for i in range(21)]},
        {"title": "Valid title", "story": "Valid story", "skills": ["k" * 121]},
        {"title": "Valid title", "story": "Valid story", "skills": [], "source_app_id": 0},
    ]
    for bad_payload in invalid_creates:
        res = client.post("/api/v1/vault", json=bad_payload)
        assert res.status_code == 422
        assert res.json()["error"]["code"] == "VALIDATION_ERROR"

    r_bad_gaps_count = client.post(
        "/api/v1/vault/match",
        json={"gap_labels": [f"gap-{i}" for i in range(101)]},
    )
    assert r_bad_gaps_count.status_code == 422
    assert r_bad_gaps_count.json()["error"]["code"] == "VALIDATION_ERROR"

    r_bad_gap_len = client.post(
        "/api/v1/vault/match",
        json={"gap_labels": ["g" * 301]},
    )
    assert r_bad_gap_len.status_code == 422
    assert r_bad_gap_len.json()["error"]["code"] == "VALIDATION_ERROR"

    for method, url, kw in [
        ("GET", f"/api/v1/vault?q={'q' * 201}", {}),
        ("GET", f"/api/v1/vault?skill={'s' * 121}", {}),
        ("PATCH", "/api/v1/vault/0", {"json": {"title": "Valid"}}),
        ("DELETE", "/api/v1/vault/0", {}),
    ]:
        bad = client.request(method, url, **kw)
        assert bad.status_code == 422
        assert bad.json()["error"]["code"] == "VALIDATION_ERROR"

    # 8. Missing source_app_id -> 404 UNKNOWN_APPLICATION (never 500 FK IntegrityError)
    r_fk_create = client.post(
        "/api/v1/vault",
        json={"title": "FK check", "story": "FK story", "skills": [], "source_app_id": 999999},
    )
    assert r_fk_create.status_code == 404
    assert r_fk_create.json()["error"]["code"] == "UNKNOWN_APPLICATION"

    r_fk_patch = client.patch(
        f"/api/v1/vault/{item1['id']}",
        json={"source_app_id": 999999},
    )
    assert r_fk_patch.status_code == 404
    assert r_fk_patch.json()["error"]["code"] == "UNKNOWN_APPLICATION"

    # 9. Profile-disabled store -> 409 CONFLICT on POST /api/v1/vault
    disabled = _make_store(tmp_path / "disabled_vault", profile_enabled=False)
    with use_workspace_store(disabled):
        r_disabled = client.post(
            "/api/v1/vault",
            json={"title": "Disabled", "story": "Story", "skills": []},
        )
        assert r_disabled.status_code == 409
        assert r_disabled.json()["error"]["code"] == "CONFLICT"

        r_disabled_fk = client.post(
            "/api/v1/vault",
            json={"title": "Disabled", "story": "Story", "skills": [], "source_app_id": 999999},
        )
        assert r_disabled_fk.status_code == 409
        assert r_disabled_fk.json()["error"]["code"] == "CONFLICT"


def test_delete_all_data_includes_proof_items_and_app_title_is_canto(isolated_env, monkeypatch):
    client = isolated_env["client"]
    app_instance = isolated_env["app"]

    assert app_instance.title == "Canto API"

    app_row = client.post("/api/v1/applications", json={"job_text": JD}).json()
    client.post(
        "/api/v1/vault",
        json={
            "title": "Latency win",
            "story": "Cut checkout p99 by 40%.",
            "skills": ["PostgreSQL"],
            "source_app_id": app_row["id"],
        },
    )

    r_wipe = client.delete("/api/v1/data")
    assert r_wipe.status_code == 200
    wipe_body = r_wipe.json()
    assert wipe_body["applications"] >= 1
    assert wipe_body["proof_items"] >= 1
    assert client.get("/api/v1/vault").json() == {"items": []}

    # Basic Auth enforcement across every new endpoint
    monkeypatch.setattr(server_app, "AUTH_CREDENTIALS", ("alice", "secret"))
    auth_cases = [
        ("POST", "/api/v1/applications", {"json": {"job_text": JD}}),
        ("PATCH", "/api/v1/applications/1", {"json": {"note": "x"}}),
        ("GET", "/api/v1/journey/insights", {}),
        ("GET", "/api/v1/vault", {}),
        ("POST", "/api/v1/vault", {"json": {"title": "Auth item", "story": "Auth story", "skills": []}}),
        ("PATCH", "/api/v1/vault/1", {"json": {"title": "Auth updated"}}),
        ("DELETE", "/api/v1/vault/1", {}),
        ("POST", "/api/v1/vault/match", {"json": {"gap_labels": ["Python"]}}),
    ]
    for method, path, kwargs in auth_cases:
        unauth = client.request(method, path, **kwargs)
        assert unauth.status_code == 401
        assert unauth.json()["error"]["code"] == "UNAUTHORIZED"

        authed = client.request(method, path, auth=("alice", "secret"), **kwargs)
        assert authed.status_code != 401
