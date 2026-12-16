"""API contract, boundary validation, pagination, error envelope, and Idempotency-Key tests."""

import concurrent.futures
import json
import os
import sys
import uuid
from pathlib import Path

import pytest

os.environ["LANGCHAIN_TRACING_V2"] = "false"
os.environ.setdefault("GROQ_API_KEY", "gsk_test_dummy_key_for_tests")

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from fastapi.testclient import TestClient  # noqa: E402
from langchain_core.messages import AIMessage  # noqa: E402

import agent  # noqa: E402
import agent.config  # noqa: E402
from agent.llm_gateway import FakeProviderAdapter, LLMGateway, use_gateway  # noqa: E402
import agent.tracing  # noqa: E402
import server.app as server_app  # noqa: E402
from server.workspace_store import (  # noqa: E402
    NullCheckpointDeleter,
    WorkspaceStore,
    use_workspace_store,
)

JD = "Senior Python Engineer building distributed FastAPI APIs and Docker pipelines."
RESUME_TEXT = "Alex Rivera\nSenior Python developer with FastAPI and SQLite."


class _CountingStrictLLM:
    def __init__(self) -> None:
        self.calls = 0

    def invoke(self, messages):
        self.calls += 1
        return AIMessage(content="- Kubernetes\n- Terraform")

    def with_structured_output(self, schema):
        outer = self

        class Structured:
            def invoke(self, messages):
                outer.calls += 1
                return agent.ReviewOutput(score=88, feedback="Looks strong.")

        return Structured()


class _CountingCreativeLLM:
    def __init__(self) -> None:
        self.calls = 0

    def invoke(self, messages):
        self.calls += 1
        return AIMessage(content="## Skills\nPython, FastAPI\n## Experience\nBuilt APIs.")

    def with_structured_output(self, schema):
        outer = self

        class Structured:
            def invoke(self, messages):
                outer.calls += 1
                prompt = messages[-1].content
                markdown = "## Skills\nPython, FastAPI\n## Experience\nBuilt APIs."
                return agent.improver_output_from_markdown(
                    markdown, whole_document='[id="Resume"]' in prompt
                )

        return Structured()


class _CountingFastLLM:
    def __init__(self) -> None:
        self.calls = 0

    def invoke(self, messages):
        self.calls += 1
        prompt = messages[-1].content
        if "Cover Letter" in prompt:
            content = "Dear Hiring Team,\nExcited to apply.\nBest, Alex"
        else:
            content = "1. Describe your FastAPI design approach?"
        return AIMessage(content=content)

    def with_structured_output(self, schema):
        class Structured:
            def invoke(self, messages):
                return agent.SemanticReview(verdicts=[])

        return Structured()


@pytest.fixture
def isolated_env(monkeypatch, tmp_path):
    monkeypatch.setattr(agent.tracing, "_KNOWN_NAMES", [])
    monkeypatch.setattr(agent.tracing, "_NAME_MASKS", None)
    monkeypatch.setattr(agent.config, "OUTPUT_ROOT", tmp_path / "artifacts")
    monkeypatch.setattr(agent.config, "OUTPUT_UPLOAD_DIR", tmp_path / "uploads")
    store = WorkspaceStore(
        profile_db_path=tmp_path / "profile.sqlite3",
        runs_db_path=tmp_path / "runs.sqlite3",
        profile_enabled=True,
        output_root=tmp_path / "artifacts",
        checkpoint_deleter=NullCheckpointDeleter(),
    )
    strict = _CountingStrictLLM()
    creative = _CountingCreativeLLM()
    fast = _CountingFastLLM()
    adapter = FakeProviderAdapter(strict=strict, creative=creative, fast=fast)
    with use_workspace_store(store), use_gateway(LLMGateway(adapter=adapter)):
        yield {
            "client": TestClient(server_app.app),
            "store": store,
            "strict": strict,
            "creative": creative,
            "fast": fast,
            "tmp_path": tmp_path,
        }


def _parse_sse(text: str) -> list[tuple[str, dict]]:
    events = []
    for block in text.split("\n\n"):
        block = block.strip("\r\n")
        if not block:
            continue
        event, data = None, None
        for line in block.splitlines():
            if line.startswith("event: "):
                event = line[len("event: "):].strip()
            elif line.startswith("data: "):
                data = json.loads(line[len("data: "):])
        if event and data is not None:
            events.append((event, data))
    return events


# ---------------------------------------------------------------------------
# Unified error envelope & boundary validation
# ---------------------------------------------------------------------------


def test_unified_error_envelope_across_http_statuses(isolated_env, monkeypatch):
    client = isolated_env["client"]
    store = isolated_env["store"]

    # 400 MISSING_JOB_DESCRIPTION
    r400 = client.post("/api/v1/step1", data={"job_description": "  ", "resume_text": RESUME_TEXT})
    assert r400.status_code == 400
    body400 = r400.json()
    assert body400["error"]["code"] == "MISSING_JOB_DESCRIPTION"
    assert "Job Description" in body400["error"]["message"]
    assert body400["detail"] == body400["error"]["message"]

    # 404 UNKNOWN_APPLICATION
    r404 = client.get("/api/v1/applications/1")
    assert r404.status_code == 404
    assert r404.json()["error"]["code"] == "UNKNOWN_APPLICATION"

    # 422 VALIDATION_ERROR on invalid path/query & form params
    r422_query = client.get("/api/v1/applications?offset=-1")
    assert r422_query.status_code == 422
    assert r422_query.json()["error"]["code"] == "VALIDATION_ERROR"
    assert isinstance(r422_query.json()["error"]["details"], list)

    r422_path = client.get("/api/v1/applications/0")
    assert r422_path.status_code == 422
    assert r422_path.json()["error"]["code"] == "VALIDATION_ERROR"

    r422_diff = client.post(
        "/api/v1/step2",
        data={"job_description": JD, "resume_text": RESUME_TEXT, "include_diff": "bogus"},
    )
    assert r422_diff.status_code == 422
    assert r422_diff.json()["error"]["code"] == "VALIDATION_ERROR"

    r422_pages = client.post(
        "/api/v1/step2",
        data={"job_description": JD, "resume_text": RESUME_TEXT, "target_pages": "5"},
    )
    assert r422_pages.status_code == 422
    assert r422_pages.json()["error"]["code"] == "VALIDATION_ERROR"

    # 429 REGENERATE_RATE_LIMITED with Retry-After header
    monkeypatch.setattr(server_app, "_REGEN_LIMITS", {})
    rid = store.record_application_run(
        JD, RESUME_TEXT, "sess-rate", {"score": 80, "optimized_resume": "Draft resume"}
    )
    assert rid is not None
    app_id = store.list_applications()[0]["id"]
    regen_url = f"/api/v1/applications/{app_id}/runs/{rid}/artifacts/resume-pdf"
    first = client.get(regen_url)
    assert first.status_code == 200
    second = client.get(regen_url)
    assert second.status_code == 429
    assert second.json()["error"]["code"] == "REGENERATE_RATE_LIMITED"
    assert int(second.headers["retry-after"]) >= 1

    # 401 UNAUTHORIZED
    monkeypatch.setattr(server_app, "AUTH_CREDENTIALS", ("admin", "secret"))
    r401 = client.get("/api/v1/health")
    assert r401.status_code == 401
    assert r401.json()["error"]["code"] == "UNAUTHORIZED"
    assert "basic" in r401.headers["www-authenticate"].lower()


def test_unhandled_500_is_sanitized_without_leaking_internals(isolated_env, monkeypatch):
    def boom(*args, **kwargs):
        raise RuntimeError("secret-db-password-leak")

    monkeypatch.setattr(isolated_env["store"], "list_applications_page", boom)
    safe_client = TestClient(server_app.app, raise_server_exceptions=False)
    r500 = safe_client.get("/api/v1/applications")
    assert r500.status_code == 500
    body = r500.json()
    assert body["error"]["code"] == "INTERNAL_ERROR"
    assert "secret-db-password-leak" not in r500.text


def test_review_classify_boundary_validation(isolated_env):
    client = isolated_env["client"]

    # Bad override key (non-integer) -> 422 JSON-serializable validation error
    r_bad_key = client.post(
        "/api/v1/review/classify",
        json={"free_text": "Docker", "chip_labels": ["Docker"], "overrides": {"abc": "experience"}},
    )
    assert r_bad_key.status_code == 422
    assert r_bad_key.json()["error"]["code"] == "VALIDATION_ERROR"

    # Bad override value -> 422
    r_bad_val = client.post(
        "/api/v1/review/classify",
        json={"free_text": "Docker", "chip_labels": ["Docker"], "overrides": {"0": "invalid_class"}},
    )
    assert r_bad_val.status_code == 422
    assert r_bad_val.json()["error"]["code"] == "VALIDATION_ERROR"

    # Oversized single chip label -> 422
    r_bad_chip = client.post(
        "/api/v1/review/classify",
        json={"free_text": "Docker", "chip_labels": ["x" * 301]},
    )
    assert r_bad_chip.status_code == 422
    assert r_bad_chip.json()["error"]["code"] == "VALIDATION_ERROR"


# ---------------------------------------------------------------------------
# Pagination, filtering, internal field stripping & Step 2 include_diff
# ---------------------------------------------------------------------------


def test_applications_pagination_filtering_and_hash_stripping(isolated_env):
    client = isolated_env["client"]
    store = isolated_env["store"]

    for i in range(5):
        store.record_application_run(
            f"Job Posting {i}",
            f"Resume {i}",
            f"sess-page-{i}",
            {"score": 70 + i, "optimized_resume": f"Opt {i}"},
        )

    page1 = client.get("/api/v1/applications?limit=2&offset=0").json()
    assert len(page1["applications"]) == 2
    assert page1["pagination"] == {
        "limit": 2,
        "offset": 0,
        "total_items": 5,
        "has_more": True,
    }

    page3 = client.get("/api/v1/applications?limit=2&offset=4").json()
    assert len(page3["applications"]) == 1
    assert page3["pagination"] == {
        "limit": 2,
        "offset": 4,
        "total_items": 5,
        "has_more": False,
    }

    active_page = client.get("/api/v1/applications?status=active&limit=10").json()
    assert active_page["pagination"]["total_items"] == 5
    archived_page = client.get("/api/v1/applications?status=archived&limit=10").json()
    assert archived_page["applications"] == []
    assert archived_page["pagination"]["total_items"] == 0

    bad_status = client.get("/api/v1/applications?status=bogus")
    assert bad_status.status_code == 422
    assert bad_status.json()["error"]["code"] == "VALIDATION_ERROR"

    app_id = page1["applications"][0]["id"]
    detail = client.get(f"/api/v1/applications/{app_id}").json()
    assert "jd_hash" not in detail
    assert "resume_hash" not in detail
    assert detail["job_text"].startswith("Job Posting")


def test_step2_include_diff_works_via_form_and_query(isolated_env):
    client = isolated_env["client"]

    r_form = client.post(
        "/api/v1/step2",
        data={
            "job_description": JD,
            "resume_text": RESUME_TEXT,
            "include_diff": "original",
        },
    )
    assert r_form.status_code == 200
    ev_form = [p for k, p in _parse_sse(r_form.text) if k == "result"][-1]
    assert ev_form["original_resume"] == RESUME_TEXT

    r_query = client.post(
        "/api/v1/step2?include_diff=original",
        data={"job_description": JD, "resume_text": RESUME_TEXT},
    )
    assert r_query.status_code == 200
    ev_query = [p for k, p in _parse_sse(r_query.text) if k == "result"][-1]
    assert ev_query["original_resume"] == RESUME_TEXT


# ---------------------------------------------------------------------------
# Idempotency-Key protocol (atomic claim, replay, mismatch, in-flight, unknown)
# ---------------------------------------------------------------------------


def test_idempotency_key_validation_and_replay_step1_and_step2(isolated_env):
    client = isolated_env["client"]
    strict = isolated_env["strict"]
    creative = isolated_env["creative"]

    # Blank or oversized Idempotency-Key -> 400 INVALID_IDEMPOTENCY_KEY
    assert (
        client.post(
            "/api/v1/step1",
            headers={"Idempotency-Key": "   "},
            data={"job_description": JD, "resume_text": RESUME_TEXT},
        ).json()["error"]["code"]
        == "INVALID_IDEMPOTENCY_KEY"
    )
    assert (
        client.post(
            "/api/v1/step1",
            headers={"Idempotency-Key": "k" * 256},
            data={"job_description": JD, "resume_text": RESUME_TEXT},
        ).json()["error"]["code"]
        == "INVALID_IDEMPOTENCY_KEY"
    )

    # Step 1: initial run executes once; retry replays terminal done without extra LLM call
    k1 = f"step1-{uuid.uuid4()}"
    r1 = client.post(
        "/api/v1/step1",
        headers={"Idempotency-Key": k1},
        data={"job_description": JD, "resume_text": RESUME_TEXT},
    )
    assert r1.status_code == 200
    assert "idempotency-replayed" not in r1.headers
    done1 = [p for kind, p in _parse_sse(r1.text) if kind == "done"][-1]
    calls_after_step1 = strict.calls
    assert calls_after_step1 >= 1

    r1_replay = client.post(
        "/api/v1/step1",
        headers={"Idempotency-Key": k1},
        data={"job_description": JD, "resume_text": RESUME_TEXT},
    )
    assert r1_replay.status_code == 200
    assert r1_replay.headers.get("idempotency-replayed") == "true"
    done_replay = [p for kind, p in _parse_sse(r1_replay.text) if kind == "done"][-1]
    assert done_replay == done1
    assert strict.calls == calls_after_step1

    # Same key with different payload or endpoint -> 422 IDEMPOTENCY_KEY_REUSED
    r_mismatch = client.post(
        "/api/v1/step1",
        headers={"Idempotency-Key": k1},
        data={"job_description": JD + " Different", "resume_text": RESUME_TEXT},
    )
    assert r_mismatch.status_code == 422
    assert r_mismatch.json()["error"]["code"] == "IDEMPOTENCY_KEY_REUSED"

    r_wrong_ep = client.post(
        "/api/v1/step2",
        headers={"Idempotency-Key": k1},
        data={"job_description": JD, "resume_text": RESUME_TEXT},
    )
    assert r_wrong_ep.status_code == 422
    assert r_wrong_ep.json()["error"]["code"] == "IDEMPOTENCY_KEY_REUSED"

    # Step 2: initial run executes; replay returns stored result with zero extra LLM calls
    k2 = f"step2-{uuid.uuid4()}"
    r2 = client.post(
        "/api/v1/step2?include_diff=original",
        headers={"Idempotency-Key": k2},
        data={
            "job_description": JD,
            "resume_text": RESUME_TEXT,
            "session": done1["session"],
            "notes": "- Kubernetes",
        },
    )
    assert r2.status_code == 200
    result1 = [p for kind, p in _parse_sse(r2.text) if kind == "result"][-1]
    creative_calls = creative.calls
    assert creative_calls >= 1

    r2_replay = client.post(
        "/api/v1/step2?include_diff=original",
        headers={"Idempotency-Key": k2},
        data={
            "job_description": JD,
            "resume_text": RESUME_TEXT,
            "session": done1["session"],
            "notes": "- Kubernetes",
        },
    )
    assert r2_replay.status_code == 200
    assert r2_replay.headers.get("idempotency-replayed") == "true"
    result_replay = [p for kind, p in _parse_sse(r2_replay.text) if kind == "result"][-1]
    assert result_replay["session"] == result1["session"]
    assert creative.calls == creative_calls


def test_idempotency_key_atomic_race_inflight_unknown_failed_expiry_and_wipe(isolated_env):
    client = isolated_env["client"]
    store = isolated_env["store"]

    # 1. Atomic concurrent claim race: 1 acquired, 7 in_progress
    race_key = f"race-{uuid.uuid4()}"
    with concurrent.futures.ThreadPoolExecutor(max_workers=8) as pool:
        futs = [
            pool.submit(store.claim_idempotency_key, race_key, "step1", "hash-1")
            for _ in range(8)
        ]
        outcomes = [f.result().status for f in futs]
    assert outcomes.count("acquired") == 1
    assert outcomes.count("in_progress") == 7

    # 2. HTTP call while key is in_progress -> 409 IDEMPOTENCY_KEY_IN_FLIGHT + Retry-After
    exact_hash = server_app._hash_step_request(
        "step1",
        {"job_description": JD, "resume_text": RESUME_TEXT, "session": ""},
        None,
    )
    inflight_key = f"inflight-{uuid.uuid4()}"
    assert store.claim_idempotency_key(inflight_key, "step1", exact_hash).status == "acquired"
    r_inflight = client.post(
        "/api/v1/step1",
        headers={"Idempotency-Key": inflight_key},
        data={"job_description": JD, "resume_text": RESUME_TEXT},
    )
    assert r_inflight.status_code == 409
    assert r_inflight.json()["error"]["code"] == "IDEMPOTENCY_KEY_IN_FLIGHT"
    assert r_inflight.headers["retry-after"] == "5"

    # 3. Crash / restart recovery marks in_progress -> unknown (409 IDEMPOTENCY_OUTCOME_UNKNOWN)
    store.recover_interrupted_runs()
    r_unknown = client.post(
        "/api/v1/step1",
        headers={"Idempotency-Key": inflight_key},
        data={"job_description": JD, "resume_text": RESUME_TEXT},
    )
    assert r_unknown.status_code == 409
    assert r_unknown.json()["error"]["code"] == "IDEMPOTENCY_OUTCOME_UNKNOWN"

    # 4. Failed stream (e.g. URL import blocked) records failure -> 409 IDEMPOTENCY_PREVIOUSLY_FAILED
    fail_key = f"fail-{uuid.uuid4()}"
    r_fail = client.post(
        "/api/v1/step1",
        headers={"Idempotency-Key": fail_key},
        data={"job_description": "http://insecure.example.com/job", "resume_text": RESUME_TEXT},
    )
    assert r_fail.status_code == 200
    fail_events = _parse_sse(r_fail.text)
    assert fail_events[0][0] == "error"
    assert fail_events[0][1]["code"] == "URL_IMPORT_BLOCKED"

    r_after_fail = client.post(
        "/api/v1/step1",
        headers={"Idempotency-Key": fail_key},
        data={"job_description": "http://insecure.example.com/job", "resume_text": RESUME_TEXT},
    )
    assert r_after_fail.status_code == 409
    assert r_after_fail.json()["error"]["code"] == "IDEMPOTENCY_PREVIOUSLY_FAILED"

    # 5. Expired key can be re-claimed atomically
    exp_key = f"exp-{uuid.uuid4()}"
    assert store.claim_idempotency_key(exp_key, "step1", "h1", ttl_hours=-1.0).status == "acquired"
    assert store.claim_idempotency_key(exp_key, "step1", "h2", ttl_hours=1.0).status == "acquired"

    # 6. DELETE /api/v1/data purges idempotency_keys alongside application history
    assert client.delete("/api/v1/data").status_code == 200
    conn = store.connect_runs()
    try:
        remaining = conn.execute("SELECT COUNT(*) FROM idempotency_keys").fetchone()[0]
    finally:
        conn.close()
    assert remaining == 0


def test_sse_error_events_carry_structured_codes(isolated_env, monkeypatch):
    client = isolated_env["client"]

    # QUEUE_FULL
    monkeypatch.setattr(server_app, "_QUEUE_LEN", server_app._QUEUE_MAX)
    r_q = client.post("/api/v1/step1", data={"job_description": JD, "resume_text": RESUME_TEXT})
    assert _parse_sse(r_q.text)[-1][1]["code"] == "QUEUE_FULL"
    monkeypatch.setattr(server_app, "_QUEUE_LEN", 0)

    # PIPELINE_TIMEOUT
    monkeypatch.setattr(agent.config, "MAX_PIPELINE_TIMEOUT_SECONDS", -1)
    r_t = client.post("/api/v1/step1", data={"job_description": JD, "resume_text": RESUME_TEXT})
    assert _parse_sse(r_t.text)[-1][1]["code"] == "PIPELINE_TIMEOUT"
    monkeypatch.setattr(agent.config, "MAX_PIPELINE_TIMEOUT_SECONDS", 900)

    # PIPELINE_ERROR
    def explode(*args, **kwargs):
        raise RuntimeError("graph boom")

    monkeypatch.setattr(agent.agent_app, "stream", explode)
    r_e = client.post("/api/v1/step1", data={"job_description": JD, "resume_text": RESUME_TEXT})
    ev = _parse_sse(r_e.text)[-1]
    assert ev[0] == "error"
    assert ev[1]["code"] == "PIPELINE_ERROR"
