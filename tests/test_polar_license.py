"""Tests for Polar license key validation, 2-run trial gating, and API endpoints."""

from __future__ import annotations

from datetime import datetime, timedelta, timezone
import json
from pathlib import Path
from typing import Any

import httpx
import pytest
from fastapi.testclient import TestClient

import agent.config
from server import app as server_app
from server import runners
from server.polar_license import (
    CLIENT_LICENSE_KEY_HEADER,
    CLIENT_TRIAL_ID_HEADER,
    DEFAULT_POLAR_ORGANIZATION_ID,
    LicenseValidationResult,
    TrialUsageTracker,
    clear_license_cache,
    load_polar_config,
    reset_trial_tracker,
    validate_polar_license_key,
)
from server.workspace_store import (
    NullCheckpointDeleter,
    WorkspaceStore,
    use_workspace_store,
)


@pytest.fixture(autouse=True)
def _reset_polar_state(monkeypatch: pytest.MonkeyPatch, tmp_path: Path):
    clear_license_cache()
    reset_trial_tracker()
    for var in (
        "POLAR_ORGANIZATION_ID",
        "POLAR_ENVIRONMENT",
        "POLAR_BENEFIT_ID",
        "POLAR_ACCESS_TOKEN",
        "POLAR_LICENSE_REQUIRED",
        "POLAR_FREE_TRIAL_RUNS",
        "POLAR_FREE_TRIAL_IP_RUNS",
        "POLAR_TRIAL_DB_PATH",
        "POLAR_TRIAL_HASH_SECRET",
        "POLAR_CHECKOUT_URL",
        "POLAR_LICENSE_CACHE_TTL_SECONDS",
        "TRUSTED_PROXY_HOPS",
        "K_SERVICE",
    ):
        monkeypatch.delenv(var, raising=False)
    monkeypatch.setattr(agent.config, "OUTPUT_ROOT", tmp_path / "artifacts")
    store = WorkspaceStore(
        profile_db_path=tmp_path / "profile.sqlite3",
        runs_db_path=tmp_path / "runs.sqlite3",
        profile_enabled=True,
        output_root=tmp_path / "artifacts",
        checkpoint_deleter=NullCheckpointDeleter(),
    )
    with use_workspace_store(store):
        yield
    clear_license_cache()
    reset_trial_tracker()


def _make_response(status_code: int, payload: Any) -> httpx.Response:
    return httpx.Response(
        status_code=status_code,
        json=payload,
        request=httpx.Request("POST", "https://api.polar.sh/v1/customer-portal/license-keys/validate"),
    )


def _valid_polar_payload(
    *,
    organization_id: str = DEFAULT_POLAR_ORGANIZATION_ID,
    status: str = "granted",
    expires_at: str | None = None,
    usage: int = 0,
    limit_usage: int | None = None,
    display_key: str = "CANTO-****-ABCD",
) -> dict[str, Any]:
    return {
        "id": "11111111-1111-4111-8111-111111111111",
        "organization_id": organization_id,
        "customer_id": "22222222-2222-4222-8222-222222222222",
        "benefit_id": "33333333-3333-4333-8333-333333333333",
        "key": "CANTO-TEST-1234-ABCD",
        "display_key": display_key,
        "status": status,
        "usage": usage,
        "limit_usage": limit_usage,
        "expires_at": expires_at,
    }


def test_default_polar_config_matches_canto_production():
    cfg = load_polar_config()
    assert cfg.organization_id == "4912c183-234e-42a6-9ecb-e45379f669b2"
    assert cfg.environment == "production"
    assert cfg.required is False
    assert cfg.trial_runs_limit == 2
    assert cfg.checkout_url is None
    assert cfg.benefit_id is None
    assert cfg.access_token is None


@pytest.mark.parametrize(
    "bad_url",
    [
        "javascript:alert(1)",
        "http://buy.polar.sh/polar_cl_123",
        "ftp://example.com/checkout",
        "not-a-url",
        "https://",
    ],
)
def test_checkout_url_rejects_non_https_values(monkeypatch: pytest.MonkeyPatch, bad_url: str):
    monkeypatch.setenv("POLAR_CHECKOUT_URL", bad_url)
    cfg = load_polar_config()
    assert cfg.checkout_url is None


def test_validate_uses_public_endpoint_and_caches(monkeypatch: pytest.MonkeyPatch):
    monkeypatch.setenv("POLAR_BENEFIT_ID", "33333333-3333-4333-8333-333333333333")
    calls: list[dict[str, Any]] = []

    def fake_post(url: str, *, json: dict[str, Any], headers: dict[str, str], timeout: float):
        calls.append({"url": url, "json": json, "headers": headers, "timeout": timeout})
        return _make_response(200, _valid_polar_payload())

    first = validate_polar_license_key("CANTO-TEST-1234-ABCD", http_post=fake_post)
    second = validate_polar_license_key("CANTO-TEST-1234-ABCD", http_post=fake_post)

    assert first.valid is True
    assert first.status == "granted"
    assert first.display_key == "CANTO-****-ABCD"
    assert first.cached is False
    assert second.valid is True
    assert second.cached is True
    assert len(calls) == 1
    assert calls[0]["url"] == "https://api.polar.sh/v1/customer-portal/license-keys/validate"
    assert "Authorization" not in calls[0]["headers"]
    assert calls[0]["json"] == {
        "key": "CANTO-TEST-1234-ABCD",
        "organization_id": DEFAULT_POLAR_ORGANIZATION_ID,
        "benefit_id": "33333333-3333-4333-8333-333333333333",
    }


def test_validate_uses_server_endpoint_and_sandbox_host(monkeypatch: pytest.MonkeyPatch):
    monkeypatch.setenv("POLAR_ENVIRONMENT", "sandbox")
    monkeypatch.setenv("POLAR_ACCESS_TOKEN", "polar_oat_secret")
    captured: list[dict[str, Any]] = []

    def fake_post(url: str, *, json: dict[str, Any], headers: dict[str, str], timeout: float):
        captured.append({"url": url, "json": json, "headers": headers})
        return _make_response(200, _valid_polar_payload())

    res = validate_polar_license_key("CANTO-SBX-1", http_post=fake_post)
    assert res.valid is True
    assert captured[0]["url"] == "https://sandbox-api.polar.sh/v1/license-keys/validate"
    assert captured[0]["headers"]["Authorization"] == "Bearer polar_oat_secret"
    assert "benefit_id" not in captured[0]["json"]


def test_validate_handles_org_mismatch_expiry_usage_and_errors():
    past = (datetime.now(timezone.utc) - timedelta(days=1)).isoformat()

    res_org = validate_polar_license_key(
        "KEY-ORG",
        http_post=lambda *_a, **_kw: _make_response(
            200, _valid_polar_payload(organization_id="aaaaaaaa-aaaa-4aaa-8aaa-aaaaaaaaaaaa")
        ),
    )
    assert res_org.valid is False
    assert res_org.status == "invalid"

    res_exp = validate_polar_license_key(
        "KEY-EXP",
        http_post=lambda *_a, **_kw: _make_response(200, _valid_polar_payload(expires_at=past)),
    )
    assert res_exp.valid is False
    assert res_exp.status == "expired"

    res_usage = validate_polar_license_key(
        "KEY-USAGE",
        http_post=lambda *_a, **_kw: _make_response(
            200, _valid_polar_payload(usage=5, limit_usage=5)
        ),
    )
    assert res_usage.valid is False
    assert res_usage.status == "limit_exceeded"

    res_404 = validate_polar_license_key(
        "KEY-404",
        http_post=lambda *_a, **_kw: _make_response(404, {"detail": "Not found"}),
    )
    assert res_404.valid is False
    assert res_404.status == "invalid"

    res_400 = validate_polar_license_key(
        "KEY-400",
        http_post=lambda *_a, **_kw: _make_response(400, {"detail": "License key is revoked."}),
    )
    assert res_400.valid is False
    assert res_400.status == "invalid"

    upstream_calls = 0

    def fail_500(*_a, **_kw):
        nonlocal upstream_calls
        upstream_calls += 1
        return _make_response(503, {"detail": "Unavailable"})

    res_503_a = validate_polar_license_key("KEY-503", http_post=fail_500)
    res_503_b = validate_polar_license_key("KEY-503", http_post=fail_500)
    assert res_503_a.valid is False
    assert res_503_a.status == "upstream_error"
    assert res_503_b.status == "upstream_error"
    assert upstream_calls == 2  # upstream errors are never cached

    def raise_timeout(*_a, **_kw):
        raise httpx.ConnectTimeout("timed out")

    res_to = validate_polar_license_key("KEY-TO", http_post=raise_timeout)
    assert res_to.valid is False
    assert res_to.status == "upstream_error"


def test_trial_usage_tracker_bounds_and_counts():
    tracker = TrialUsageTracker(max_entries=2)
    assert tracker.remaining("c1", 2) == 2
    assert tracker.record_run("c1") == 1
    assert tracker.remaining("c1", 2) == 1
    assert tracker.record_run("c1") == 2
    assert tracker.remaining("c1", 2) == 0
    tracker.record_run("c2")
    tracker.record_run("c3")
    # Oldest entry evicted once capacity exceeded.
    assert tracker.get_used("c1") == 0


def _make_client(monkeypatch: pytest.MonkeyPatch) -> TestClient:
    monkeypatch.setenv("SKIP_STARTUP_HEALTHCHECK", "1")
    return TestClient(server_app.create_app())


def test_health_and_license_endpoints_default_optional(monkeypatch: pytest.MonkeyPatch):
    monkeypatch.setenv("POLAR_CHECKOUT_URL", "https://buy.polar.sh/polar_cl_canto")
    client = _make_client(monkeypatch)

    health = client.get("/api/v1/health")
    assert health.status_code == 200
    body = health.json()
    assert body["license"] == {
        "required": False,
        "trial_runs_limit": 2,
        "checkout_url": "https://buy.polar.sh/polar_cl_canto",
        "organization_id": DEFAULT_POLAR_ORGANIZATION_ID,
        "environment": "production",
    }

    status_res = client.get("/api/v1/license/status")
    assert status_res.status_code == 200
    sdata = status_res.json()
    assert sdata["required"] is False
    assert sdata["unlocked"] is True
    assert sdata["status"] == "not_required"
    assert sdata["trial_runs_remaining"] == 2

    def fake_validate(key: str, **_kw):
        if key == "CANTO-GOOD":
            return LicenseValidationResult(
                valid=True,
                status="granted",
                message="Lifetime license is active.",
                display_key="CANTO-****-GOOD",
            )
        return LicenseValidationResult(
            valid=False,
            status="invalid",
            message="This license key was not found.",
        )

    monkeypatch.setattr(server_app, "validate_polar_license_key", fake_validate)

    ok_res = client.post("/api/v1/license/validate", json={"license_key": "CANTO-GOOD"})
    assert ok_res.status_code == 200
    assert ok_res.json()["unlocked"] is True
    assert ok_res.json()["display_key"] == "CANTO-****-GOOD"

    bad_res = client.post("/api/v1/license/validate", json={"license_key": "CANTO-BAD"})
    assert bad_res.status_code == 200
    assert bad_res.json()["unlocked"] is False
    assert bad_res.json()["status"] == "invalid"


def _step2_form() -> dict[str, str]:
    return {
        "job_description": "Senior Python engineer building FastAPI APIs with PostgreSQL and Docker.",
        "resume_text": "Python engineer with 5 years building FastAPI services and PostgreSQL systems.",
        "notes": "",
    }


def _parse_sse_events(text: str) -> list[dict[str, Any]]:
    events: list[dict[str, Any]] = []
    for block in text.strip().split("\n\n"):
        for line in block.splitlines():
            if line.startswith("data: "):
                events.append(json.loads(line[6:]))
    return events


def test_step2_trial_gate_and_license_enforcement(monkeypatch: pytest.MonkeyPatch):
    monkeypatch.setenv("POLAR_LICENSE_REQUIRED", "1")
    monkeypatch.setenv("POLAR_FREE_TRIAL_RUNS", "2")
    monkeypatch.setenv("POLAR_CHECKOUT_URL", "https://buy.polar.sh/polar_cl_canto")

    should_fail = False

    def fake_stream_step2(*_args, **_kwargs):
        if should_fail:
            yield {"type": "error", "code": "PIPELINE_ERROR", "message": "boom"}
            return
        yield {"type": "status", "message": "Running"}
        yield {"type": "result", "status": "ok", "optimized_resume": "ok"}

    def fake_validate(key: str, **_kw):
        if key == "CANTO-VALID":
            return LicenseValidationResult(
                valid=True,
                status="granted",
                message="Lifetime license is active.",
                display_key="CANTO-****-VAL",
            )
        if key == "CANTO-DOWN":
            return LicenseValidationResult(
                valid=False,
                status="upstream_error",
                message="Polar license service is temporarily unavailable.",
            )
        return LicenseValidationResult(
            valid=False,
            status="invalid",
            message="This license key is invalid or revoked.",
        )

    monkeypatch.setattr(runners, "stream_step2", fake_stream_step2)
    monkeypatch.setattr(server_app, "validate_polar_license_key", fake_validate)

    client = _make_client(monkeypatch)
    headers = {CLIENT_TRIAL_ID_HEADER: "client-abc-123"}

    # An errored Step 2 stream must NOT consume a trial run.
    should_fail = True
    r_err = client.post("/api/v1/step2", data=_step2_form(), headers=headers)
    assert r_err.status_code == 200
    assert _parse_sse_events(r_err.text)[-1]["type"] == "error"
    assert client.get("/api/v1/license/status", headers=headers).json()["trial_runs_remaining"] == 2

    # Trial run 1 succeeds and decrements remaining to 1.
    should_fail = False
    r1 = client.post("/api/v1/step2", data=_step2_form(), headers=headers)
    assert r1.status_code == 200
    assert _parse_sse_events(r1.text)[-1]["type"] == "result"
    assert client.get("/api/v1/license/status", headers=headers).json()["trial_runs_remaining"] == 1

    # Trial run 2 succeeds and decrements remaining to 0.
    r2 = client.post("/api/v1/step2", data=_step2_form(), headers=headers)
    assert r2.status_code == 200
    assert _parse_sse_events(r2.text)[-1]["type"] == "result"
    assert client.get("/api/v1/license/status", headers=headers).json()["trial_runs_remaining"] == 0

    # Run 3 without license key -> 402 LICENSE_REQUIRED with checkout_url.
    r3_none = client.post("/api/v1/step2", data=_step2_form(), headers=headers)
    assert r3_none.status_code == 402
    err_none = r3_none.json()["error"]
    assert err_none["code"] == "LICENSE_REQUIRED"
    assert err_none["details"]["checkout_url"] == "https://buy.polar.sh/polar_cl_canto"

    # Run 3 with invalid key -> 403 LICENSE_INVALID.
    r3_bad = client.post(
        "/api/v1/step2",
        data=_step2_form(),
        headers={**headers, CLIENT_LICENSE_KEY_HEADER: "CANTO-BAD"},
    )
    assert r3_bad.status_code == 403
    assert r3_bad.json()["error"]["code"] == "LICENSE_INVALID"

    # Run 3 when Polar is unreachable -> 503 LICENSE_VERIFICATION_UNAVAILABLE.
    r3_down = client.post(
        "/api/v1/step2",
        data=_step2_form(),
        headers={**headers, CLIENT_LICENSE_KEY_HEADER: "CANTO-DOWN"},
    )
    assert r3_down.status_code == 503
    assert r3_down.json()["error"]["code"] == "LICENSE_VERIFICATION_UNAVAILABLE"

    # Run 3 with valid license key succeeds!
    r3_ok = client.post(
        "/api/v1/step2",
        data=_step2_form(),
        headers={**headers, CLIENT_LICENSE_KEY_HEADER: "CANTO-VALID"},
    )
    assert r3_ok.status_code == 200
    assert _parse_sse_events(r3_ok.text)[-1]["type"] == "result"


def test_review_fixes_benefit_bool_reservations_step1_and_idempotency(
    monkeypatch: pytest.MonkeyPatch,
):
    # benefit_id mismatch rejected and Polar-Version pinned.
    monkeypatch.setenv("POLAR_BENEFIT_ID", "33333333-3333-4333-8333-333333333333")
    seen_headers: dict[str, str] = {}

    def wrong_benefit(_url: str, *, json: dict[str, Any], headers: dict[str, str], timeout: float):
        seen_headers.update(headers)
        payload = _valid_polar_payload()
        payload["benefit_id"] = "99999999-9999-4999-8999-999999999999"
        return _make_response(200, payload)

    res_b = validate_polar_license_key("KEY-BENEFIT", http_post=wrong_benefit)
    assert res_b.valid is False
    assert seen_headers["Polar-Version"] == "2026-10"

    # Unparseable expires_at fails closed; bool usage/limit_usage ignored cleanly.
    res_bad_exp = validate_polar_license_key(
        "KEY-BAD-EXP",
        http_post=lambda *_a, **_kw: _make_response(
            200, _valid_polar_payload(expires_at="not-a-date")
        ),
    )
    assert res_bad_exp.valid is False
    assert res_bad_exp.status == "invalid"

    # Atomic reservations prevent concurrent overshoot.
    tracker = TrialUsageTracker(max_entries=10)
    assert tracker.reserve("u1", 2) is True
    assert tracker.reserve("u1", 2) is True
    assert tracker.reserve("u1", 2) is False
    assert tracker.remaining("u1", 2) == 0
    tracker.release_reservation("u1")
    assert tracker.remaining("u1", 2) == 1
    tracker.commit_reservation("u1")
    assert tracker.get_used("u1") == 1
    assert tracker.remaining("u1", 2) == 1

    # Step 1 stays open after trial exhaustion, and Step 2 replays completed Idempotency-Key.
    monkeypatch.delenv("POLAR_BENEFIT_ID", raising=False)
    monkeypatch.setenv("POLAR_LICENSE_REQUIRED", "1")
    monkeypatch.setenv("POLAR_FREE_TRIAL_RUNS", "1")

    monkeypatch.setattr(
        runners,
        "stream_step1",
        lambda *_a, **_kw: iter([{"type": "done", "session": "00000000-0000-4000-8000-000000000001", "missing_skills": ""}]),
    )
    monkeypatch.setattr(
        runners,
        "stream_step2",
        lambda *_a, **_kw: iter([{"type": "result", "status": "ok", "optimized_resume": "cached"}]),
    )

    client = _make_client(monkeypatch)
    headers = {CLIENT_TRIAL_ID_HEADER: "trial-idem-user", "Idempotency-Key": "idem-final-trial"}

    # Consume the single free trial run.
    first = client.post("/api/v1/step2", data=_step2_form(), headers=headers)
    assert first.status_code == 200
    assert _parse_sse_events(first.text)[-1]["type"] == "result"

    # Replaying the exact same succeeded Idempotency-Key works even with 0 trial runs left!
    replay = client.post("/api/v1/step2", data=_step2_form(), headers=headers)
    assert replay.status_code == 200
    assert replay.headers.get("Idempotency-Replayed") == "true"
    assert _parse_sse_events(replay.text)[-1]["optimized_resume"] == "cached"

    # Fresh key is rejected with 402 and does NOT poison the key.
    fresh_headers = {CLIENT_TRIAL_ID_HEADER: "trial-idem-user", "Idempotency-Key": "idem-fresh-key"}
    blocked = client.post("/api/v1/step2", data=_step2_form(), headers=fresh_headers)
    assert blocked.status_code == 402
    assert blocked.json()["error"]["code"] == "LICENSE_REQUIRED"
    monkeypatch.setattr(
        server_app,
        "validate_polar_license_key",
        lambda *_a, **_kw: LicenseValidationResult(valid=True, status="granted", message="ok"),
    )
    unlocked_retry = client.post(
        "/api/v1/step2",
        data=_step2_form(),
        headers={**fresh_headers, CLIENT_LICENSE_KEY_HEADER: "CANTO-UNLOCKED"},
    )
    assert unlocked_retry.status_code == 200

    # Step 1 enforces license pre-check on server key when trial_runs_remaining == 0.
    s1_blocked = client.post(
        "/api/v1/step1",
        data={
            "job_description": _step2_form()["job_description"],
            "resume_text": _step2_form()["resume_text"],
        },
        headers={CLIENT_TRIAL_ID_HEADER: "trial-idem-user"},
    )
    assert s1_blocked.status_code == 402
    assert s1_blocked.json()["error"]["code"] == "LICENSE_REQUIRED"

    # GET /api/v1/license/status validates a supplied key even when POLAR_LICENSE_REQUIRED=false.
    monkeypatch.setenv("POLAR_LICENSE_REQUIRED", "0")
    opt_status = client.get(
        "/api/v1/license/status",
        headers={CLIENT_LICENSE_KEY_HEADER: "CANTO-UNLOCKED"},
    )
    assert opt_status.status_code == 200
    assert opt_status.json()["status"] == "granted"
    assert opt_status.json()["unlocked"] is True


def test_step1_byok_and_license_access_guards(monkeypatch: pytest.MonkeyPatch):
    monkeypatch.setattr(
        runners,
        "stream_step1",
        lambda *_a, **_kw: iter([{"type": "done", "session": "00000000-0000-4000-8000-000000000002", "missing_skills": ""}]),
    )
    monkeypatch.setattr(
        server_app,
        "validate_polar_license_key",
        lambda key, **_kw: (
            LicenseValidationResult(valid=True, status="granted", message="ok")
            if key == "CANTO-GOOD"
            else LicenseValidationResult(valid=False, status="upstream_error", message="down")
            if key == "CANTO-DOWN"
            else LicenseValidationResult(valid=False, status="invalid", message="bad")
        ),
    )
    form = {
        "job_description": _step2_form()["job_description"],
        "resume_text": _step2_form()["resume_text"],
    }
    client = _make_client(monkeypatch)

    # 1) Pure-BYOK server (no server key) + no client key -> 400 API_KEY_REQUIRED & releases idempotency key.
    monkeypatch.setenv("GROQ_API_KEY", "")
    monkeypatch.setattr(agent.config, "LLM_BASE_URL", "")
    monkeypatch.setattr(agent.config, "LLM_PROVIDER", "groq")
    r_nokey = client.post("/api/v1/step1", data=form, headers={"Idempotency-Key": "idem-s1-nokey"})
    assert r_nokey.status_code == 400
    assert r_nokey.json()["error"]["code"] == "API_KEY_REQUIRED"
    assert ".env" not in r_nokey.json()["error"]["message"]

    # Retry with same Idempotency-Key + client BYOK key succeeds (key was released).
    r_byok_retry = client.post(
        "/api/v1/step1",
        data=form,
        headers={
            "Idempotency-Key": "idem-s1-nokey",
            "X-LLM-Provider": "groq",
            "X-LLM-Api-Key": "gsk_client_key",
        },
    )
    assert r_byok_retry.status_code == 200
    assert _parse_sse_events(r_byok_retry.text)[-1]["type"] == "done"

    # 2) Server key + POLAR_LICENSE_REQUIRED=1
    monkeypatch.setenv("GROQ_API_KEY", "gsk_server_key")
    monkeypatch.setenv("POLAR_LICENSE_REQUIRED", "1")
    monkeypatch.setenv("POLAR_FREE_TRIAL_RUNS", "1")
    trial_headers = {CLIENT_TRIAL_ID_HEADER: "step1-trial-client"}

    # Remaining trial > 0 -> 200 without decrementing trial quota.
    r_trial_ok = client.post("/api/v1/step1", data=form, headers=trial_headers)
    assert r_trial_ok.status_code == 200
    assert client.get("/api/v1/license/status", headers=trial_headers).json()["trial_runs_remaining"] == 1

    # Invalid / upstream error / valid license key checks.
    assert client.post(
        "/api/v1/step1", data=form, headers={**trial_headers, CLIENT_LICENSE_KEY_HEADER: "CANTO-BAD"}
    ).status_code == 403
    assert client.post(
        "/api/v1/step1", data=form, headers={**trial_headers, CLIENT_LICENSE_KEY_HEADER: "CANTO-DOWN"}
    ).status_code == 503
    assert client.post(
        "/api/v1/step1", data=form, headers={**trial_headers, CLIENT_LICENSE_KEY_HEADER: "CANTO-GOOD"}
    ).status_code == 200

    # Exhaust trials -> 402 LICENSE_REQUIRED on server key, but 200 with client BYOK key.
    server_app.default_trial_tracker().record_run("step1-trial-client")
    r_exhausted = client.post("/api/v1/step1", data=form, headers=trial_headers)
    assert r_exhausted.status_code == 402
    assert r_exhausted.json()["error"]["code"] == "LICENSE_REQUIRED"
    r_byok_bypass = client.post(
        "/api/v1/step1",
        data=form,
        headers={**trial_headers, "X-LLM-Provider": "gemini", "X-LLM-Api-Key": "AIza_client"},
    )
    assert r_byok_bypass.status_code == 200


def test_trial_usage_tracker_persists_hashed_counts_and_evicts_oldest(tmp_path: Path):
    import sqlite3

    db_path = tmp_path / "nested" / "trials.sqlite3"
    t1 = TrialUsageTracker(max_entries=10, db_path=db_path)
    assert t1.reserve("client-1", 2, client_ip="203.0.113.10", ip_limit=3) is True
    t1.commit_reservation("client-1", client_ip="203.0.113.10")
    assert t1.reserve("client-1", 2, client_ip="203.0.113.10", ip_limit=3) is True
    t1.commit_reservation("client-1", client_ip="203.0.113.10")

    # Simulate process restart with a fresh tracker instance.
    t2 = TrialUsageTracker(max_entries=10, db_path=db_path)
    assert t2.get_used("client-1") == 2
    assert t2.remaining("client-1", 2) == 0
    assert t2.get_ip_used("203.0.113.10") == 2
    assert t2.remaining("other-client", 2, client_ip="203.0.113.10", ip_limit=3) == 1

    # Confirm zero raw IP or raw client ID strings exist in SQLite.
    conn = sqlite3.connect(str(db_path))
    try:
        rows = conn.execute("SELECT key_hash, used FROM trial_usage").fetchall()
    finally:
        conn.close()
    assert len(rows) == 2
    for key_hash, _used in rows:
        assert "client-1" not in key_hash
        assert "203.0.113.10" not in key_hash
        assert len(key_hash) == 64

    # Bounded eviction prunes oldest hash when capacity exceeded.
    evict_db = tmp_path / "evict.sqlite3"
    te = TrialUsageTracker(max_entries=2, db_path=evict_db)
    te.record_run("oldest")
    te.record_run("middle")
    te.record_run("newest")
    assert te.get_used("oldest") == 0
    assert te.get_used("middle") == 1
    assert te.get_used("newest") == 1


def test_trial_secondary_ip_ceiling_blocks_client_id_rotation_and_spoofed_xff(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
):
    monkeypatch.setenv("POLAR_LICENSE_REQUIRED", "1")
    monkeypatch.setenv("POLAR_FREE_TRIAL_RUNS", "2")
    monkeypatch.setenv("POLAR_FREE_TRIAL_IP_RUNS", "3")
    monkeypatch.setenv("POLAR_TRIAL_DB_PATH", str(tmp_path / "trials.sqlite3"))
    monkeypatch.setenv("TRUSTED_PROXY_HOPS", "1")
    monkeypatch.setattr(
        runners,
        "stream_step1",
        lambda *_a, **_kw: iter([{"type": "done", "session": "00000000-0000-4000-8000-000000000010", "missing_skills": ""}]),
    )
    monkeypatch.setattr(
        runners,
        "stream_step2",
        lambda *_a, **_kw: iter([{"type": "result", "status": "ok", "optimized_resume": "ok"}]),
    )
    form_s1 = {
        "job_description": _step2_form()["job_description"],
        "resume_text": _step2_form()["resume_text"],
    }
    client = _make_client(monkeypatch)

    # Client A uses 2 runs from 198.51.100.7.
    h_a = {CLIENT_TRIAL_ID_HEADER: "id-a", "X-Forwarded-For": "198.51.100.7"}
    assert client.post("/api/v1/step2", data=_step2_form(), headers=h_a).status_code == 200
    assert client.post("/api/v1/step2", data=_step2_form(), headers=h_a).status_code == 200

    # Client B rotates client ID from same IP -> gets 1 run (IP total = 3).
    h_b = {CLIENT_TRIAL_ID_HEADER: "id-b", "X-Forwarded-For": "198.51.100.7"}
    assert client.post("/api/v1/step2", data=_step2_form(), headers=h_b).status_code == 200

    # Client C rotates client ID again -> blocked on status, Step 1, and Step 2.
    h_c = {CLIENT_TRIAL_ID_HEADER: "id-c", "X-Forwarded-For": "198.51.100.7"}
    st_c = client.get("/api/v1/license/status", headers=h_c).json()
    assert st_c["trial_runs_remaining"] == 0
    assert st_c["unlocked"] is False
    assert client.post("/api/v1/step2", data=_step2_form(), headers=h_c).status_code == 402
    assert client.post("/api/v1/step1", data=form_s1, headers=h_c).status_code == 402

    # Spoofed leftmost XFF still resolves to rightmost trusted hop 198.51.100.7.
    h_spoof = {CLIENT_TRIAL_ID_HEADER: "id-spoof", "X-Forwarded-For": "1.2.3.4, 198.51.100.7"}
    assert client.post("/api/v1/step2", data=_step2_form(), headers=h_spoof).status_code == 402

    # Different IP succeeds cleanly.
    h_d = {CLIENT_TRIAL_ID_HEADER: "id-d", "X-Forwarded-For": "198.51.100.8"}
    assert client.post("/api/v1/step2", data=_step2_form(), headers=h_d).status_code == 200


def test_missing_client_id_keys_on_cloud_run_forwarded_ip_and_failed_run_releases_both(
    monkeypatch: pytest.MonkeyPatch,
):
    monkeypatch.setenv("POLAR_LICENSE_REQUIRED", "1")
    monkeypatch.setenv("POLAR_FREE_TRIAL_RUNS", "1")
    monkeypatch.setenv("POLAR_FREE_TRIAL_IP_RUNS", "1")
    monkeypatch.setenv("K_SERVICE", "canto")

    should_fail = False

    def fake_step2(*_a, **_kw):
        if should_fail:
            yield {"type": "error", "code": "PIPELINE_ERROR", "message": "boom"}
            return
        yield {"type": "result", "status": "ok", "optimized_resume": "ok"}

    monkeypatch.setattr(runners, "stream_step2", fake_step2)
    client = _make_client(monkeypatch)

    # Failed stream from 198.51.100.11 releases both client and IP reservations.
    should_fail = True
    r_fail = client.post("/api/v1/step2", data=_step2_form(), headers={"X-Forwarded-For": "198.51.100.11"})
    assert r_fail.status_code == 200
    assert _parse_sse_events(r_fail.text)[-1]["type"] == "error"
    assert client.get(
        "/api/v1/license/status", headers={"X-Forwarded-For": "198.51.100.11"}
    ).json()["trial_runs_remaining"] == 1

    # Succeeding run consumes 198.51.100.11 quota only.
    should_fail = False
    assert client.post("/api/v1/step2", data=_step2_form(), headers={"X-Forwarded-For": "198.51.100.11"}).status_code == 200
    assert client.post("/api/v1/step2", data=_step2_form(), headers={"X-Forwarded-For": "198.51.100.11"}).status_code == 402

    # Distinct forwarded IP without X-Canto-Client-Id tracks independently.
    assert client.post("/api/v1/step2", data=_step2_form(), headers={"X-Forwarded-For": "198.51.100.12"}).status_code == 200


def test_default_trial_tracker_honors_env_db_path(monkeypatch: pytest.MonkeyPatch, tmp_path: Path):
    db_path = tmp_path / "env_trials.sqlite3"
    monkeypatch.setenv("POLAR_TRIAL_DB_PATH", str(db_path))
    monkeypatch.setenv("POLAR_LICENSE_REQUIRED", "1")
    monkeypatch.setenv("POLAR_FREE_TRIAL_RUNS", "2")
    monkeypatch.setattr(
        runners,
        "stream_step2",
        lambda *_a, **_kw: iter([{"type": "result", "status": "ok", "optimized_resume": "ok"}]),
    )
    client = _make_client(monkeypatch)
    headers = {CLIENT_TRIAL_ID_HEADER: "persist-me"}
    assert client.post("/api/v1/step2", data=_step2_form(), headers=headers).status_code == 200

    # Drop in-memory tracker reference to simulate process restart (do not delete SQLite file).
    server_app.default_trial_tracker()._counts.clear()
    server_app.default_trial_tracker()._inflight.clear()
    assert db_path.exists()
    status = client.get("/api/v1/license/status", headers=headers).json()
    assert status["trial_runs_used"] == 1
    assert status["trial_runs_remaining"] == 1


def test_trial_review_fixes_inflight_eviction_ipv6_hmac_and_env_edge_cases(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
):
    import sqlite3

    # 1) _evict_locked() skips active in-flight reservations.
    t_ev = TrialUsageTracker(max_entries=2)
    assert t_ev.reserve("active-1", 1) is True
    assert t_ev.record_run("idle-2") == 1
    assert t_ev.record_run("idle-3") == 1
    assert t_ev.remaining("active-1", 1) == 0
    t_ev.release_reservation("active-1")
    assert t_ev.remaining("active-1", 1) == 1

    # 2) IPv6 and IPv4-mapped IPv6 canonicalize identically before hashing.
    t_ip = TrialUsageTracker(max_entries=10)
    t_ip.record_run("c-v6-a", client_ip="2001:0DB8::1")
    assert t_ip.get_ip_used("2001:db8::1") == 1
    t_ip.record_run("c-v4-a", client_ip="::ffff:192.0.2.1")
    assert t_ip.get_ip_used("192.0.2.1") == 1

    # 3) POLAR_TRIAL_HASH_SECRET switches digests to keyed HMAC-SHA256.
    monkeypatch.setenv("POLAR_TRIAL_HASH_SECRET", "secret-alpha")
    d_alpha = t_ip._ip_key("203.0.113.5")
    monkeypatch.setenv("POLAR_TRIAL_HASH_SECRET", "secret-beta")
    d_beta = t_ip._ip_key("203.0.113.5")
    assert d_alpha != d_beta
    monkeypatch.delenv("POLAR_TRIAL_HASH_SECRET", raising=False)

    # 4) Negative POLAR_FREE_TRIAL_IP_RUNS falls back to default (2x trial_runs_limit).
    monkeypatch.setenv("POLAR_FREE_TRIAL_RUNS", "2")
    monkeypatch.setenv("POLAR_FREE_TRIAL_IP_RUNS", "-1")
    assert load_polar_config().trial_ip_limit == 4

    # 5) POLAR_TRIAL_DB_PATH=:memory: safely maps to None (no OperationalError).
    monkeypatch.setenv("POLAR_TRIAL_DB_PATH", ":memory:")
    assert load_polar_config().trial_db_path is None

    # 6) POLAR_FREE_TRIAL_IP_RUNS=0 writes zero IP rows to SQLite.
    db_path = tmp_path / "no_ip.sqlite3"
    monkeypatch.setenv("POLAR_TRIAL_DB_PATH", str(db_path))
    monkeypatch.setenv("POLAR_LICENSE_REQUIRED", "1")
    monkeypatch.setenv("POLAR_FREE_TRIAL_IP_RUNS", "0")
    monkeypatch.setattr(
        runners,
        "stream_step2",
        lambda *_a, **_kw: iter([{"type": "result", "status": "ok", "optimized_resume": "ok"}]),
    )
    client = _make_client(monkeypatch)
    r = client.post(
        "/api/v1/step2",
        data=_step2_form(),
        headers={CLIENT_TRIAL_ID_HEADER: "only-client"},
    )
    assert r.status_code == 200
    conn = sqlite3.connect(str(db_path))
    try:
        rows = conn.execute("SELECT key_hash FROM trial_usage").fetchall()
    finally:
        conn.close()
    assert len(rows) == 1
