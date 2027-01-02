"""TDD tests for Task V2.4-6: Actionable 'Close the Gap' Skill Planner."""

from __future__ import annotations

import sqlite3
import time
from pathlib import Path

from fastapi.testclient import TestClient

from server import app as server_app
from server.workspace_store import (
    MAX_GAP_MILESTONES,
    MAX_GAP_PLANS,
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


def test_gap_plan_crud_status_derivation_and_validation(tmp_path: Path):
    store = _make_store(tmp_path)
    with use_workspace_store(store):
        client = TestClient(server_app.create_app())

        assert client.get("/api/v1/gap-plans").json() == {"plans": []}

        # Create plan -> starts "planned"
        r1 = client.post(
            "/api/v1/gap-plans",
            json={
                "skill": "  Kubernetes  ",
                "project_title": "Deploy sample API with Helm",
                "milestones": [
                    {"id": "m-1", "label": "Write Deployment and Service manifests", "done": False},
                    {"id": "m-2", "label": "Add readiness probe and HPA", "done": False},
                ],
                "evidence_url": "https://github.com/org/k8s-lab",
            },
        )
        assert r1.status_code == 201
        plan = r1.json()
        assert plan["skill"] == "Kubernetes"
        assert plan["status"] == "planned"
        assert plan["graduated_proof_id"] is None
        pid = plan["id"]

        # Filter by skill (case-insensitive)
        assert len(client.get("/api/v1/gap-plans?skill=kubernetes").json()["plans"]) == 1
        assert len(client.get("/api/v1/gap-plans?skill=rust").json()["plans"]) == 0

        # Toggle 1 milestone -> auto-derives "in_progress"
        r_prog = client.patch(
            f"/api/v1/gap-plans/{pid}",
            json={
                "milestones": [
                    {"id": "m-1", "label": "Write Deployment and Service manifests", "done": True},
                    {"id": "m-2", "label": "Add readiness probe and HPA", "done": False},
                ]
            },
        )
        assert r_prog.status_code == 200
        assert r_prog.json()["status"] == "in_progress"

        # Toggle all milestones -> auto-derives "completed"
        r_done = client.patch(
            f"/api/v1/gap-plans/{pid}",
            json={
                "milestones": [
                    {"id": "m-1", "label": "Write Deployment and Service manifests", "done": True},
                    {"id": "m-2", "label": "Add readiness probe and HPA", "done": True},
                ]
            },
        )
        assert r_done.status_code == 200
        assert r_done.json()["status"] == "completed"

        # Validation errors
        assert client.post("/api/v1/gap-plans", json={"skill": "  ", "project_title": "X"}).status_code == 422
        assert client.post("/api/v1/gap-plans", json={"skill": "Go", "project_title": "  "}).status_code == 422
        assert (
            client.post(
                "/api/v1/gap-plans",
                json={"skill": "Go", "project_title": "X", "evidence_url": "javascript:alert(1)"},
            ).status_code
            == 422
        )
        assert (
            client.post(
                "/api/v1/gap-plans",
                json={"skill": "Go", "project_title": "X", "evidence_url": "https://@example.com"},
            ).status_code
            == 422
        )
        assert (
            client.post(
                "/api/v1/gap-plans",
                json={
                    "skill": "Go",
                    "project_title": "Too many",
                    "milestones": [{"id": f"m-{i}", "label": f"Step {i}", "done": False} for i in range(MAX_GAP_MILESTONES + 1)],
                },
            ).status_code
            == 422
        )

        # Delete & 404 UNKNOWN_GAP_PLAN
        assert client.delete(f"/api/v1/gap-plans/{pid}").json() == {"deleted": pid}
        miss = client.delete(f"/api/v1/gap-plans/{pid}")
        assert miss.status_code == 404
        assert miss.json()["error"]["code"] == "UNKNOWN_GAP_PLAN"
        assert client.patch(f"/api/v1/gap-plans/{pid}", json={"status": "in_progress"}).status_code == 404
        assert client.post(f"/api/v1/gap-plans/{pid}/graduate", json={}).status_code == 404


def test_idempotent_graduation_updates_vault_coverage_and_handles_proof_delete(tmp_path: Path):
    store = _make_store(tmp_path)
    # Seed a role gap for Kubernetes
    store.record_application_attempt(
        "Platform Engineer\nKubernetes and Docker",
        "Resume",
        "sess-gp-1",
        {
            "score": 74,
            "requirement_matches": [
                {"status": "gap", "requirement": "Infra", "missing": ["Kubernetes"]}
            ],
        },
    )

    with use_workspace_store(store):
        client = TestClient(server_app.create_app())

        # Initially uncovered in Vault
        gaps_before = client.get("/api/v1/journey/insights").json()["field_gaps"]
        k8s_before = next(g for g in gaps_before if g["skill"] == "kubernetes")
        assert k8s_before["covered_in_vault"] is False

        # Create gap plan
        plan = client.post(
            "/api/v1/gap-plans",
            json={
                "skill": "Kubernetes",
                "project_title": "Built local Helm deployment lab",
                "milestones": [{"id": "m-1", "label": "Configure HPA autoscaling", "done": True}],
                "evidence_url": "https://github.com/org/helm-lab",
            },
        ).json()

        # First graduate -> created: True
        g1 = client.post(
            f"/api/v1/gap-plans/{plan['id']}/graduate",
            json={"story": "Deployed a Go API to Kind with Helm and autoscaling under load."},
        )
        assert g1.status_code == 200
        body1 = g1.json()
        assert body1["created"] is True
        assert body1["plan"]["status"] == "completed"
        proof_id = body1["proof_item"]["id"]
        assert body1["plan"]["graduated_proof_id"] == proof_id
        assert "Kubernetes" in body1["proof_item"]["skills"]
        assert body1["proof_item"]["evidence_url"] == "https://github.com/org/helm-lab"
        assert body1["proof_item"]["story_lens"] == "brag"

        # Second graduate -> idempotent, created: False, same proof_id
        g2 = client.post(f"/api/v1/gap-plans/{plan['id']}/graduate", json={})
        assert g2.status_code == 200
        body2 = g2.json()
        assert body2["created"] is False
        assert body2["proof_item"]["id"] == proof_id
        assert len(client.get("/api/v1/vault").json()["items"]) == 1

        # Journey field_gaps now shows covered_in_vault == True!
        gaps_after = client.get("/api/v1/journey/insights").json()["field_gaps"]
        k8s_after = next(g for g in gaps_after if g["skill"] == "kubernetes")
        assert k8s_after["covered_in_vault"] is True

        # Deleting the graduated proof item clears graduated_proof_id via ON DELETE SET NULL
        assert client.delete(f"/api/v1/vault/{proof_id}").status_code == 200
        refreshed = client.get("/api/v1/gap-plans").json()["plans"][0]
        assert refreshed["graduated_proof_id"] is None

        # Re-graduating creates a fresh proof item cleanly and explicit empty evidence_url clears it
        g3 = client.post(f"/api/v1/gap-plans/{plan['id']}/graduate", json={"evidence_url": ""})
        assert g3.status_code == 200
        assert g3.json()["created"] is True
        assert g3.json()["proof_item"]["id"] != proof_id
        assert g3.json()["proof_item"]["evidence_url"] == ""
        assert g3.json()["plan"]["evidence_url"] == ""

        # Direct store rejects non-object milestone entries
        try:
            store.create_gap_plan("Go", "Bad milestone", milestones=["not-a-dict"])  # type: ignore[list-item]
        except ValueError:
            pass
        else:
            raise AssertionError("Expected ValueError for non-object milestone entry")


def test_gap_plans_cap_disabled_guard_wipe_and_v6_migration(tmp_path: Path):
    disabled = _make_store(tmp_path / "disabled", profile_enabled=False)
    assert disabled.list_gap_plans() == []
    try:
        disabled.create_gap_plan("Go", "Blocked project")
    except RuntimeError:
        pass
    else:
        raise AssertionError("Expected RuntimeError when profile persistence is disabled")

    store = _make_store(tmp_path / "enabled")
    for i in range(MAX_GAP_PLANS):
        store.create_gap_plan(f"Skill {i}", f"Project {i}")
    with use_workspace_store(store):
        client = TestClient(server_app.create_app())
        overflow = client.post("/api/v1/gap-plans", json={"skill": "Extra", "project_title": "Too many"})
        assert overflow.status_code == 422
        assert overflow.json()["error"]["code"] == "VALIDATION_ERROR"

    wipe = store.delete_all_data()
    assert set(wipe.keys()) == {
        "applications",
        "proof_items",
        "ledger_rows",
        "checkpoint_threads",
        "artifact_dirs",
    }
    assert store.list_gap_plans() == []

    # Legacy v6 DB migrates idempotently to v7
    v6_db = tmp_path / "v6" / "profile.sqlite3"
    v6_db.parent.mkdir(parents=True)
    conn = sqlite3.connect(v6_db)
    try:
        conn.executescript(
            """
            CREATE TABLE applications (
                id INTEGER PRIMARY KEY AUTOINCREMENT, jd_hash TEXT NOT NULL, resume_hash TEXT NOT NULL,
                title TEXT NOT NULL DEFAULT '', job_text TEXT NOT NULL DEFAULT '', resume_text TEXT NOT NULL DEFAULT '',
                status TEXT NOT NULL DEFAULT 'tailored', note TEXT NOT NULL DEFAULT '', company_values TEXT NOT NULL DEFAULT '',
                applied_at REAL, created_at REAL NOT NULL, updated_at REAL NOT NULL,
                cover_letter_text TEXT NOT NULL DEFAULT '', artifact_paths TEXT NOT NULL DEFAULT '[]'
            );
            CREATE TABLE runs (
                id INTEGER PRIMARY KEY AUTOINCREMENT, application_id INTEGER NOT NULL, session TEXT NOT NULL DEFAULT '',
                score REAL NOT NULL DEFAULT 0, ats_percentage REAL NOT NULL DEFAULT 0, llm_score REAL NOT NULL DEFAULT 0,
                review_failed INTEGER NOT NULL DEFAULT 0, result_json TEXT, created_at REAL NOT NULL, updated_at REAL NOT NULL
            );
            CREATE TABLE proof_items (
                id INTEGER PRIMARY KEY AUTOINCREMENT, title TEXT NOT NULL, story TEXT NOT NULL,
                skills_json TEXT NOT NULL DEFAULT '[]', story_lens TEXT NOT NULL DEFAULT '', happened_at REAL,
                project_tag TEXT NOT NULL DEFAULT '', evidence_url TEXT NOT NULL DEFAULT '', source_app_id INTEGER,
                created_at REAL NOT NULL, updated_at REAL NOT NULL
            );
            CREATE TABLE interview_debriefs (
                id INTEGER PRIMARY KEY AUTOINCREMENT, application_id INTEGER NOT NULL, round_label TEXT NOT NULL DEFAULT '',
                interviewed_at REAL, interviewer_names TEXT NOT NULL DEFAULT '', raw_thoughts TEXT NOT NULL DEFAULT '',
                questions_json TEXT NOT NULL DEFAULT '[]', landed_vault_ids_json TEXT NOT NULL DEFAULT '[]',
                flat_vault_ids_json TEXT NOT NULL DEFAULT '[]', next_step_note TEXT NOT NULL DEFAULT '',
                created_at REAL NOT NULL, updated_at REAL NOT NULL
            );
            CREATE TABLE resume_profiles (
                id INTEGER PRIMARY KEY AUTOINCREMENT, name TEXT NOT NULL, target_role TEXT NOT NULL DEFAULT '',
                resume_text TEXT NOT NULL, is_default INTEGER NOT NULL DEFAULT 0, created_at REAL NOT NULL, updated_at REAL NOT NULL
            );
            CREATE TABLE resume_profile_snapshots (
                id INTEGER PRIMARY KEY AUTOINCREMENT, profile_id INTEGER NOT NULL, label TEXT NOT NULL DEFAULT '',
                resume_text TEXT NOT NULL, created_at REAL NOT NULL
            );
            PRAGMA user_version = 6;
            """
        )
        now = time.time()
        conn.execute("INSERT INTO resume_profiles (name, resume_text, is_default, created_at, updated_at) VALUES (?, ?, 1, ?, ?)", ("Backend", "Resume", now, now))
        conn.commit()
    finally:
        conn.close()

    migrated = WorkspaceStore(
        profile_db_path=v6_db,
        runs_db_path=tmp_path / "v6" / "runs.sqlite3",
        profile_enabled=True,
        output_root=tmp_path / "v6" / "artifacts",
        checkpoint_deleter=NullCheckpointDeleter(),
    )
    assert migrated.list_resume_profiles()[0]["name"] == "Backend"
    created = migrated.create_gap_plan("Terraform", "Provision staging VPC module")
    assert created["status"] == "planned"
    assert migrated.list_gap_plans()[0]["id"] == created["id"]
