"""Task 5 tests: Step 2 Vault provenance, bullet talking points, prose guard hits, and bookmark upgrades."""

import io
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
import server.runners as runners  # noqa: E402
from server.workspace_store import (  # noqa: E402
    NullCheckpointDeleter,
    WorkspaceStore,
    use_workspace_store,
)

JD = (
    "Senior Backend Engineer\n"
    "Build Python FastAPI services and PostgreSQL pipelines."
)
RESUME_TEXT = (
    "Alex Rivera\n"
    "Senior Python developer with FastAPI, PostgreSQL, and SQLite."
)
TALKING_POINTS_MD = (
    "1. Describe your FastAPI design approach?\n\n"
    "## Preparation Tips\n"
    "- Keep SQL plans handy.\n\n"
    "## Bullet Talking Points\n"
    "- **Cut p95 latency by 40%**: I profiled Postgres queries and added covering indexes.\n"
)


class _StrictLLM:
    def invoke(self, messages):
        return AIMessage(content="- Kubernetes\n- Terraform")

    def with_structured_output(self, schema):
        class Structured:
            def invoke(self, messages):
                return agent.ReviewOutput(score=88, feedback="Looks strong.")

        return Structured()


class _CreativeLLM:
    def invoke(self, messages):
        return AIMessage(content="## Skills\nPython, FastAPI, PostgreSQL\n## Experience\nBuilt APIs.")

    def with_structured_output(self, schema):
        outer = self

        class Structured:
            def invoke(self, messages):
                prompt = messages[-1].content
                markdown = outer.invoke(messages).content
                return agent.improver_output_from_markdown(
                    markdown, whole_document='[id="Resume"]' in prompt
                )

        return Structured()


class _FastLLM:
    def __init__(self, *, cover_letter_text: str | None = None, interview_text: str | None = None):
        self.cover_letter_text = cover_letter_text or (
            "Dear Hiring Team,\nExcited to apply.\nBest, Alex"
        )
        self.interview_text = interview_text if interview_text is not None else TALKING_POINTS_MD

    def invoke(self, messages):
        prompt = messages[-1].content
        if "Cover Letter" in prompt or "cover-letter" in prompt.lower() or "PROSE QUALITY REVISION REQUIRED" in prompt:
            return AIMessage(content=self.cover_letter_text)
        return AIMessage(content=self.interview_text)

    def with_structured_output(self, schema):
        class Structured:
            def invoke(self, messages):
                return agent.SemanticReview(verdicts=[])

        return Structured()


def _make_store(tmp_path: Path, *, profile_enabled: bool = True) -> WorkspaceStore:
    return WorkspaceStore(
        profile_db_path=tmp_path / "profile.sqlite3",
        runs_db_path=tmp_path / "runs.sqlite3",
        profile_enabled=profile_enabled,
        output_root=tmp_path / "artifacts",
        checkpoint_deleter=NullCheckpointDeleter(),
    )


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


def _extract_sse_result(text: str) -> dict:
    results = [payload for kind, payload in _parse_sse(text) if kind == "result"]
    assert results, f"Expected SSE result event, got: {_parse_sse(text)}"
    return results[-1]


@pytest.fixture
def isolated_env(monkeypatch, tmp_path):
    monkeypatch.setattr(agent.tracing, "_KNOWN_NAMES", [])
    monkeypatch.setattr(agent.tracing, "_NAME_MASKS", None)
    monkeypatch.setattr(agent.config, "OUTPUT_ROOT", tmp_path / "artifacts")
    monkeypatch.setattr(agent.config, "OUTPUT_UPLOAD_DIR", tmp_path / "uploads")
    store = _make_store(tmp_path)
    adapter = FakeProviderAdapter(
        strict=_StrictLLM(),
        creative=_CreativeLLM(),
        fast=_FastLLM(),
    )
    app_instance = server_app.create_app()
    with use_workspace_store(store), use_gateway(LLMGateway(adapter=adapter)):
        yield {
            "client": TestClient(app_instance),
            "store": store,
            "adapter": adapter,
            "tmp_path": tmp_path,
        }


def test_step2_upgrades_saved_bookmark_and_attaches_vault_sources_and_talking_points(
    isolated_env,
):
    client = isolated_env["client"]
    tmp_path = isolated_env["tmp_path"]

    bookmark_resp = client.post(
        "/api/v1/applications",
        json={"job_text": JD, "note": "Priority team"},
    )
    assert bookmark_resp.status_code == 201
    saved_id = bookmark_resp.json()["id"]
    assert bookmark_resp.json()["status"] == "saved"

    vault_resp = client.post(
        "/api/v1/vault",
        json={
            "title": "Postgres Query Tuning",
            "story": "Profiled Postgres queries and added covering indexes.",
            "skills": ["PostgreSQL", "Performance"],
        },
    )
    assert vault_resp.status_code == 201
    vid = vault_resp.json()["id"]

    step2_resp = client.post(
        "/api/v1/step2",
        data={
            "job_description": JD,
            "resume_text": RESUME_TEXT,
            "application_id": str(saved_id),
            "vault_item_ids": f"[{vid}]",
        },
    )
    assert step2_resp.status_code == 200
    result = _extract_sse_result(step2_resp.text)

    expected_vault_sources = [
        {
            "id": vid,
            "title": "Postgres Query Tuning",
            "skills": ["PostgreSQL", "Performance"],
        }
    ]
    expected_talking_points = [
        {
            "bullet_excerpt": "Cut p95 latency by 40%",
            "talking_point": "I profiled Postgres queries and added covering indexes.",
        }
    ]

    assert result["application_id"] == saved_id
    assert result["vault_sources"] == expected_vault_sources
    assert result["bullet_talking_points"] == expected_talking_points
    assert "prose_guard_hits" in result
    assert result["prose_guard_hits"] == []

    detail = client.get(f"/api/v1/applications/{saved_id}").json()
    assert detail["status"] == "tailored"
    assert detail["note"] == "Priority team"
    assert len(detail["runs"]) == 1
    assert detail["runs"][0]["result"]["vault_sources"] == expected_vault_sources
    assert detail["runs"][0]["result"]["bullet_talking_points"] == expected_talking_points
    assert detail["runs"][0]["result"]["prose_guard_hits"] == []

    run_detail = client.get(f"/api/v1/runs/{result['session']}").json()
    assert run_detail["result"]["application_id"] == saved_id
    assert run_detail["result"]["vault_sources"] == expected_vault_sources
    assert run_detail["result"]["bullet_talking_points"] == expected_talking_points
    assert run_detail["result"]["prose_guard_hits"] == []

    # Disabled profile persistence must degrade non-fatally.
    disabled_store = _make_store(tmp_path / "disabled", profile_enabled=False)
    with use_workspace_store(disabled_store):
        disabled_resp = client.post(
            "/api/v1/step2",
            data={
                "job_description": JD,
                "resume_text": RESUME_TEXT,
                "application_id": str(saved_id),
                "vault_item_ids": f"[{vid}]",
            },
        )
    assert disabled_resp.status_code == 200
    disabled_result = _extract_sse_result(disabled_resp.text)
    assert disabled_result["application_id"] is None
    assert disabled_result["vault_sources"] == []
    assert disabled_result["bullet_talking_points"] == expected_talking_points
    assert disabled_result["prose_guard_hits"] == []


def test_step2_upgrades_matching_saved_bookmark_by_jd_hash(isolated_env):
    client = isolated_env["client"]

    bookmark_resp = client.post(
        "/api/v1/applications",
        json={"job_text": JD, "note": "Bookmark matched by JD"},
    )
    assert bookmark_resp.status_code == 201
    saved_id = bookmark_resp.json()["id"]

    # Omit application_id: Step 2 matches the saved row by jd_hash and upgrades in place.
    resp = client.post(
        "/api/v1/step2",
        data={"job_description": JD, "resume_text": RESUME_TEXT},
    )
    assert resp.status_code == 200
    result = _extract_sse_result(resp.text)
    assert result["application_id"] == saved_id

    detail = client.get(f"/api/v1/applications/{saved_id}").json()
    assert detail["status"] == "tailored"
    assert detail["note"] == "Bookmark matched by JD"
    assert len(detail["runs"]) == 1


def test_step2_propagates_non_empty_prose_guard_hits(isolated_env):
    client = isolated_env["client"]
    adapter = isolated_env["adapter"]

    with adapter.override(
        fast=_FastLLM(
            cover_letter_text=(
                "Dear Hiring Team,\n"
                "I spearheaded backend API work across PostgreSQL services.\n"
                "Best, Alex"
            )
        )
    ):
        resp = client.post(
            "/api/v1/step2",
            data={"job_description": JD, "resume_text": RESUME_TEXT},
        )
    assert resp.status_code == 200
    result = _extract_sse_result(resp.text)
    assert result["prose_guard_hits"] == [
        {"stage": "cover_letter", "terms": ["spearheaded"]}
    ]

    run_detail = client.get(f"/api/v1/runs/{result['session']}").json()
    assert run_detail["result"]["prose_guard_hits"] == [
        {"stage": "cover_letter", "terms": ["spearheaded"]}
    ]


def test_step2_ignores_deleted_vault_item_ids(isolated_env):
    client = isolated_env["client"]

    vault_resp = client.post(
        "/api/v1/vault",
        json={
            "title": "Existing Vault Story",
            "story": "Maintained zero-downtime Postgres migrations.",
            "skills": ["PostgreSQL"],
        },
    )
    assert vault_resp.status_code == 201
    vid = vault_resp.json()["id"]

    # Only nonexistent ID -> succeeds with empty vault_sources.
    missing_only_resp = client.post(
        "/api/v1/step2",
        data={
            "job_description": JD,
            "resume_text": RESUME_TEXT,
            "vault_item_ids": "[999999]",
        },
    )
    assert missing_only_resp.status_code == 200
    missing_only_result = _extract_sse_result(missing_only_resp.text)
    assert missing_only_result["vault_sources"] == []

    # Mixed existing + missing + duplicate -> deduplicated existing item only.
    mixed_resp = client.post(
        "/api/v1/step2",
        data={
            "job_description": JD,
            "resume_text": RESUME_TEXT,
            "vault_item_ids": f"[{vid}, 999999, {vid}]",
        },
    )
    assert mixed_resp.status_code == 200
    mixed_result = _extract_sse_result(mixed_resp.text)
    assert mixed_result["vault_sources"] == [
        {
            "id": vid,
            "title": "Existing Vault Story",
            "skills": ["PostgreSQL"],
        }
    ]

    # Direct store lookup also skips >64-bit signed SQLite integers without dropping valid sibling items.
    direct_items = isolated_env["store"].get_proof_items_by_ids([vid, 1 << 63])
    assert [item["id"] for item in direct_items] == [vid]

    # Deleted item -> silently skipped without failing Step 2.
    assert client.delete(f"/api/v1/vault/{vid}").status_code == 200
    deleted_resp = client.post(
        "/api/v1/step2",
        data={
            "job_description": JD,
            "resume_text": RESUME_TEXT,
            "vault_item_ids": f"[{vid}]",
        },
    )
    assert deleted_resp.status_code == 200
    assert _extract_sse_result(deleted_resp.text)["vault_sources"] == []


@pytest.mark.parametrize(
    "bad_vault_ids",
    [
        "not-json",
        "[true]",
        "[0]",
        "[-2]",
        "{}",
        "[1.5]",
        '["1"]',
        pytest.param(json.dumps(list(range(1, 52))), id="51-items"),
        pytest.param("[" + "1," * 2048 + "1]", id="oversized-payload"),
        pytest.param(f"[1, {1 << 63}]", id="int64-overflow"),
    ],
)
def test_step2_rejects_invalid_vault_item_ids(isolated_env, bad_vault_ids):
    client = isolated_env["client"]
    upload_dir = isolated_env["tmp_path"] / "uploads"

    resp = client.post(
        "/api/v1/step2",
        data={
            "job_description": JD,
            "vault_item_ids": bad_vault_ids,
        },
        files={
            "resume_file": (
                "resume.pdf",
                io.BytesIO(b"%PDF-1.4\nfake"),
                "application/pdf",
            )
        },
    )
    assert resp.status_code == 400
    assert resp.json()["error"]["code"] == "INVALID_INPUT"
    if upload_dir.exists():
        assert list(upload_dir.iterdir()) == []


@pytest.mark.parametrize(
    "bad_application_id",
    ["0", "-1", pytest.param(str(1 << 63), id="int64-overflow")],
)
def test_step2_rejects_non_positive_application_id(isolated_env, bad_application_id):
    client = isolated_env["client"]
    upload_dir = isolated_env["tmp_path"] / "uploads"

    resp = client.post(
        "/api/v1/step2",
        data={
            "job_description": JD,
            "application_id": bad_application_id,
        },
        files={
            "resume_file": (
                "resume.pdf",
                io.BytesIO(b"%PDF-1.4\nfake"),
                "application/pdf",
            )
        },
    )
    assert resp.status_code == 422
    assert resp.json()["error"]["code"] == "VALIDATION_ERROR"
    if upload_dir.exists():
        assert list(upload_dir.iterdir()) == []


def test_step2_idempotency_hash_distinguishes_vault_item_ids(isolated_env):
    client = isolated_env["client"]

    # 1. Legacy 8-key payload matches omitting fields as well as vault_item_ids="[]".
    legacy_key = f"legacy-{uuid.uuid4()}"
    r_omitted = client.post(
        "/api/v1/step2",
        headers={"Idempotency-Key": legacy_key},
        data={"job_description": JD, "resume_text": RESUME_TEXT},
    )
    assert r_omitted.status_code == 200
    omitted_result = _extract_sse_result(r_omitted.text)

    r_empty_list = client.post(
        "/api/v1/step2",
        headers={"Idempotency-Key": legacy_key},
        data={
            "job_description": JD,
            "resume_text": RESUME_TEXT,
            "vault_item_ids": "[]",
        },
    )
    assert r_empty_list.status_code == 200
    assert r_empty_list.headers.get("idempotency-replayed") == "true"
    assert _extract_sse_result(r_empty_list.text) == omitted_result

    # Direct check against exact legacy 8-key digest.
    expected_legacy_digest = server_app._hash_step_request(
        "step2",
        {
            "job_description": JD,
            "resume_text": RESUME_TEXT,
            "notes": "",
            "review_decisions": "",
            "session": "",
            "resume_theme": "",
            "target_pages": 0,
            "include_diff": "",
        },
        None,
    )
    conn = isolated_env["store"].connect_runs()
    try:
        stored_hash = conn.execute(
            "SELECT request_hash FROM idempotency_keys WHERE key = ?",
            (legacy_key,),
        ).fetchone()[0]
    finally:
        conn.close()
    assert stored_hash == expected_legacy_digest

    # 2. Distinct non-empty vault_item_ids or application_id triggers 422 IDEMPOTENCY_KEY_REUSED.
    vault_key = f"vault-{uuid.uuid4()}"
    r_v1 = client.post(
        "/api/v1/step2",
        headers={"Idempotency-Key": vault_key},
        data={
            "job_description": JD,
            "resume_text": RESUME_TEXT,
            "vault_item_ids": "[1]",
        },
    )
    assert r_v1.status_code == 200
    v1_result = _extract_sse_result(r_v1.text)

    r_v2 = client.post(
        "/api/v1/step2",
        headers={"Idempotency-Key": vault_key},
        data={
            "job_description": JD,
            "resume_text": RESUME_TEXT,
            "vault_item_ids": "[2]",
        },
    )
    assert r_v2.status_code == 422
    assert r_v2.json()["error"]["code"] == "IDEMPOTENCY_KEY_REUSED"

    r_v1_with_app = client.post(
        "/api/v1/step2",
        headers={"Idempotency-Key": vault_key},
        data={
            "job_description": JD,
            "resume_text": RESUME_TEXT,
            "vault_item_ids": "[1]",
            "application_id": "5",
        },
    )
    assert r_v1_with_app.status_code == 422
    assert r_v1_with_app.json()["error"]["code"] == "IDEMPOTENCY_KEY_REUSED"

    r_v1_replay = client.post(
        "/api/v1/step2",
        headers={"Idempotency-Key": vault_key},
        data={
            "job_description": JD,
            "resume_text": RESUME_TEXT,
            "vault_item_ids": "[1]",
        },
    )
    assert r_v1_replay.status_code == 200
    assert r_v1_replay.headers.get("idempotency-replayed") == "true"
    assert _extract_sse_result(r_v1_replay.text) == v1_result

    # 3. Different application_id values also produce distinct hashes.
    app_key = f"app-{uuid.uuid4()}"
    r_app1 = client.post(
        "/api/v1/step2",
        headers={"Idempotency-Key": app_key},
        data={
            "job_description": JD,
            "resume_text": RESUME_TEXT,
            "application_id": "10",
        },
    )
    assert r_app1.status_code == 200
    r_app2 = client.post(
        "/api/v1/step2",
        headers={"Idempotency-Key": app_key},
        data={
            "job_description": JD,
            "resume_text": RESUME_TEXT,
            "application_id": "11",
        },
    )
    assert r_app2.status_code == 422
    assert r_app2.json()["error"]["code"] == "IDEMPOTENCY_KEY_REUSED"


def test_extract_results_projects_bullet_talking_points_and_prose_guard_hits():
    populated = runners._extract_results(
        {
            "interview_questions": TALKING_POINTS_MD,
            "prose_guard_hits": [{"stage": "improver", "terms": ["leveraged"]}],
        }
    )
    assert populated["bullet_talking_points"] == [
        {
            "bullet_excerpt": "Cut p95 latency by 40%",
            "talking_point": "I profiled Postgres queries and added covering indexes.",
        }
    ]
    assert populated["prose_guard_hits"] == [
        {"stage": "improver", "terms": ["leveraged"]}
    ]

    empty_default = runners._extract_results({})
    assert empty_default["bullet_talking_points"] == []
    assert empty_default["prose_guard_hits"] == []

    no_section = runners._extract_results(
        {
            "interview_questions": "1. Walk me through your Postgres indexing strategy.",
            "prose_guard_hits": [],
        }
    )
    assert no_section["bullet_talking_points"] == []
    assert no_section["prose_guard_hits"] == []


def test_step2_reports_surviving_cover_letter_em_dash_and_delete_erases_idempotency_pii(
    isolated_env,
):
    client = isolated_env["client"]
    store = isolated_env["store"]
    adapter = isolated_env["adapter"]

    with adapter.override(
        fast=_FastLLM(
            cover_letter_text=(
                "Dear Hiring Team,\n"
                "I built FastAPI services\u2014cutting latency across PostgreSQL pipelines.\n"
                "Best, Alex"
            )
        )
    ):
        resp = client.post(
            "/api/v1/step2",
            headers={"Idempotency-Key": "step2-pii-key"},
            data={"job_description": JD, "resume_text": RESUME_TEXT},
        )
    assert resp.status_code == 200
    result = _extract_sse_result(resp.text)
    assert result["prose_guard_hits"] == [
        {"stage": "cover_letter", "terms": ["em dash"]}
    ]

    app_id = result["application_id"]
    assert app_id is not None
    assert client.delete(f"/api/v1/applications/{app_id}").status_code == 200
    conn = store.connect_runs()
    try:
        row = conn.execute(
            "SELECT key FROM idempotency_keys WHERE key = 'step2-pii-key'"
        ).fetchone()
    finally:
        conn.close()
    assert row is None


def test_step2_stateless_company_values_forwarded_validated_and_hashed(
    isolated_env, tmp_path
):
    client = isolated_env["client"]
    adapter = isolated_env["adapter"]

    too_long = client.post(
        "/api/v1/step2",
        data={
            "job_description": JD,
            "resume_text": RESUME_TEXT,
            "company_values": "v" * 1501,
        },
    )
    assert too_long.status_code == 422
    assert too_long.json()["error"]["code"] == "VALIDATION_ERROR"

    ws_too_long = client.post(
        "/api/v1/step2",
        data={
            "job_description": JD,
            "resume_text": RESUME_TEXT,
            "company_values": " " * 1501,
        },
    )
    assert ws_too_long.status_code == 422
    assert ws_too_long.json()["error"]["code"] == "VALIDATION_ERROR"

    stateless = _make_store(tmp_path / "stateless_values", profile_enabled=False)
    captured_values = []
    orig_stream = runners.stream_step2

    def spy_stream(*args, **kwargs):
        captured_values.append(kwargs.get("company_values", ""))
        return orig_stream(*args, **kwargs)

    with use_workspace_store(stateless), adapter.override(fast=_FastLLM()):
        r1 = client.post(
            "/api/v1/step2",
            headers={"Idempotency-Key": "step2-values-key"},
            data={
                "job_description": JD,
                "resume_text": RESUME_TEXT,
                "company_values": "Craft, ownership",
            },
        )
        assert r1.status_code == 200
        assert _extract_sse_result(r1.text)["application_id"] is None

        # Same Idempotency-Key with different company_values must fail with 422.
        r_reuse = client.post(
            "/api/v1/step2",
            headers={"Idempotency-Key": "step2-values-key"},
            data={
                "job_description": JD,
                "resume_text": RESUME_TEXT,
                "company_values": "Speed, frugality",
            },
        )
        assert r_reuse.status_code == 422
        assert r_reuse.json()["error"]["code"] == "IDEMPOTENCY_KEY_REUSED"

        orig_fn = runners.stream_step2
        try:
            runners.stream_step2 = spy_stream
            r2 = client.post(
                "/api/v1/step2",
                data={
                    "job_description": JD,
                    "resume_text": RESUME_TEXT,
                    "company_values": "Reliability",
                },
            )
            assert r2.status_code == 200
            _extract_sse_result(r2.text)
        finally:
            runners.stream_step2 = orig_fn

    assert captured_values == ["Reliability"]
