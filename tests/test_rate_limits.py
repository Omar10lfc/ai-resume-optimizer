"""Tests for HTTP 429 rate-limit counting, retry-backoff timing in trace
metadata, and interview_prep model separation (Follow-up Item 3)."""
import json
import httpx
from langchain_core.messages import HumanMessage
from langchain_core.runnables import RunnableLambda
from langchain_groq import ChatGroq


def test_rate_limit_tracker_counts_429s_and_backoff_in_trace_metadata(monkeypatch):
    """HTTP 429 responses and SDK retry-backoff sleep time are counted per run
    and stamped into the root run's trace metadata."""
    from agent import tracing as agent_tracing
    from agent.llm_gateway import RateLimitTracker, instrument_rate_limit_hooks

    attempts = {"n": 0}

    def handler(request: httpx.Request) -> httpx.Response:
        attempts["n"] += 1
        if attempts["n"] <= 2:
            return httpx.Response(
                429,
                headers={"retry-after": "0.05", "content-type": "application/json"},
                json={"error": {"message": "Rate limit reached", "type": "tokens"}},
            )
        return httpx.Response(
            200,
            headers={"content-type": "application/json"},
            content=json.dumps({
                "id": "chatcmpl-test",
                "object": "chat.completion",
                "created": 1700000000,
                "model": "openai/gpt-oss-20b",
                "choices": [{
                    "index": 0,
                    "message": {"role": "assistant", "content": "ok"},
                    "finish_reason": "stop",
                }],
                "usage": {"prompt_tokens": 10, "completion_tokens": 2, "total_tokens": 12},
            }).encode("utf-8"),
        )

    http_client = httpx.Client(transport=httpx.MockTransport(handler))
    model = ChatGroq(
        model="openai/gpt-oss-20b",
        groq_api_key="gsk_test_key",
        max_retries=3,
        http_client=http_client,
    )
    instrument_rate_limit_hooks(model)

    from langchain_core.callbacks import BaseCallbackHandler

    class DummyRun:
        def __init__(self, rid: str):
            self.id = rid
            self.extra: dict = {"metadata": {}}

    class DummyTracer(BaseCallbackHandler):
        def __init__(self):
            self.run_map: dict[str, DummyRun] = {}
            self.flushed_metadata: dict[str, dict] = {}

        def on_chain_start(self, serialized, inputs, *, run_id=None, parent_run_id=None, **kwargs):
            if parent_run_id is None and run_id is not None:
                self.run_map[str(run_id)] = DummyRun(str(run_id))

        def on_chain_end(self, outputs, *, run_id=None, parent_run_id=None, **kwargs):
            if parent_run_id is None and run_id is not None:
                r = self.run_map.pop(str(run_id), None)
                if r is not None:
                    self.flushed_metadata[str(run_id)] = dict(r.extra.get("metadata") or {})

    dummy_tracer = DummyTracer()
    monkeypatch.setattr(agent_tracing, "TRACE_CALLBACKS", [dummy_tracer])

    root_id = "11111111-2222-3333-4444-555555555555"

    rl_tracker = RateLimitTracker()
    chain = RunnableLambda(lambda x: model.invoke([HumanMessage(content=x)]).content)
    with rl_tracker:
        out = chain.invoke(
            "ping",
            config={"run_id": root_id, "callbacks": [rl_tracker, dummy_tracer]},
        )

    assert out == "ok"
    assert attempts["n"] == 3
    stats = rl_tracker.totals()
    assert stats["rate_limit_429_count"] == 2
    assert stats["retry_backoff_seconds"] >= 0.08

    meta = dummy_tracer.flushed_metadata[root_id]
    assert meta["rate_limit_429_count"] == 2
    assert meta["retry_backoff_seconds"] >= 0.08

    # A second root segment sharing the same RateLimitTracker (e.g. Step 1 -> Step 2
    # inside stream_step2) must also receive the stamped trace metadata before flush.
    second_root_id = "22222222-3333-4444-5555-666666666666"
    with rl_tracker:
        out2 = chain.invoke(
            "ping2",
            config={"run_id": second_root_id, "callbacks": [rl_tracker, dummy_tracer]},
        )
    assert out2 == "ok"
    meta2 = dummy_tracer.flushed_metadata[second_root_id]
    assert meta2["rate_limit_429_count"] == 2
    assert meta2["retry_backoff_seconds"] >= 0.08


def test_interview_prep_uses_separate_model_from_cover_letter_and_honors_byok():
    """Follow-up Item 3: interview_prep routes to INTERVIEW_PREP_MODEL (distinct
    from llm_fast / cover_letter) so the fan-out burst after reviewer #2 does
    not hit a single model's rate-limit bucket."""
    from langchain_core.messages import AIMessage
    import agent.config as agent_config
    from agent.llm_gateway import (
        FakeProviderAdapter,
        LLMGateway,
        LiveProviderAdapter,
        use_gateway,
    )
    from agent.nodes.interview_prep import interview_prep_node

    live_gw = LLMGateway(adapter=LiveProviderAdapter())
    prep_chain = live_gw.get_model("interview_prep")
    fast_chain = live_gw.get_model("fast")

    prep_primary = getattr(prep_chain.runnable, "model_name", None) or getattr(prep_chain.runnable, "model", "")
    fast_primary = getattr(fast_chain.runnable, "model_name", None) or getattr(fast_chain.runnable, "model", "")
    assert prep_primary == agent_config.INTERVIEW_PREP_MODEL
    assert prep_primary != fast_primary

    # BYO key must propagate to both primary and fallback tiers of interview_prep profile
    with live_gw.key_override("gsk_byo_prep_key"):
        scoped = live_gw.get_model("interview_prep")
        primary_key = scoped.runnable.groq_api_key.get_secret_value()
        fallback_key = scoped.fallbacks[0].groq_api_key.get_secret_value()
        assert primary_key == "gsk_byo_prep_key"
        assert fallback_key == "gsk_byo_prep_key"

    # interview_prep_node invokes interview_prep profile rather than hitting fast
    called = {"prep": 0, "fast": 0}

    class DummyPrep:
        def invoke(self, _msgs):
            called["prep"] += 1
            return AIMessage(content="## Top 7 Likely Interview Questions\n1. Q1")

    class BoomFast:
        def invoke(self, _msgs):
            called["fast"] += 1
            raise AssertionError("interview_prep_node should not invoke fast")

    with use_gateway(LLMGateway(adapter=FakeProviderAdapter(interview_prep=DummyPrep(), fast=BoomFast()))):
        res = interview_prep_node({
            "job_text": "Python engineer",
            "optimized_resume": "Jane Doe - Python engineer",
            "missing_skills": "None",
        })
    assert called["prep"] == 1
    assert called["fast"] == 0
    assert "Top 7 Likely Interview Questions" in res["interview_questions"]


def test_rate_limit_tracker_survives_cross_context_generator_yields():
    """Verify both context-bound streaming tracking and safe bare exit:
    (a) a _bind_context-wrapped generator keeps record_rate_limit_429 scoped to
        its tracker across fresh copy_context().run(next, ...) calls;
    (b) a bare unwrapped generator exiting RateLimitTracker in a different
        Context never raises ValueError and does not leak the tracker globally."""
    import contextvars
    from agent.llm_gateway import RateLimitTracker, default_gateway, record_rate_limit_429
    from server.runners import _bind_context

    @_bind_context
    def bound_stream():
        with RateLimitTracker() as rl:
            yield "chunk-1"
            record_rate_limit_429(1)
            yield rl.totals()

    gen = bound_stream()
    first = contextvars.copy_context().run(next, gen)
    second = contextvars.copy_context().run(next, gen)
    assert first == "chunk-1"
    assert second["rate_limit_429_count"] == 1
    try:
        contextvars.copy_context().run(next, gen)
    except StopIteration:
        pass
    assert default_gateway().current_rl_tracker() is None

    def bare_stream():
        with RateLimitTracker() as rl:
            yield "chunk-1"
            yield rl.totals()

    bare = bare_stream()
    assert contextvars.copy_context().run(next, bare) == "chunk-1"
    assert contextvars.copy_context().run(next, bare)["rate_limit_429_count"] == 0
    try:
        contextvars.copy_context().run(next, bare)
    except StopIteration:
        pass
    assert default_gateway().current_rl_tracker() is None


def test_proactive_token_limiter_waits_on_retry_after_and_caps_concurrency_under_tpm():
    """Follow-up Item 2: ProactiveTokenLimiter waits out Retry-After cooldowns
    before dispatching subsequent calls AND serializes/throttles concurrent
    requests when their combined estimated tokens would exceed the TPM budget."""
    import threading
    import time
    from agent.llm_gateway import ProactiveTokenLimiter, instrument_rate_limit_hooks

    # 1. Retry-After wait check via fake clock
    fake_now = {"t": 100.0}
    slept: list[float] = []

    def fake_time() -> float:
        return fake_now["t"]

    def fake_sleep(dt: float) -> None:
        if dt > 0:
            slept.append(round(dt, 3))
            fake_now["t"] += dt

    limiter = ProactiveTokenLimiter(tpm_budget=2000, time_fn=fake_time, sleep_fn=fake_sleep)
    r1 = limiter.acquire("openai/gpt-oss-120b", 800)
    limiter.release(
        "openai/gpt-oss-120b",
        r1,
        status_code=429,
        headers={"retry-after": "4.5"},
        actual_tokens=0,
    )
    # Next request must proactively wait ~4.5s before firing
    r2 = limiter.acquire("openai/gpt-oss-120b", 800)
    assert sum(slept) >= 4.49, f"Expected Retry-After wait >= 4.5s, got {slept}"
    limiter.release("openai/gpt-oss-120b", r2, status_code=200, headers={}, actual_tokens=800)

    # Sliding-window TPM budget check: 800 used at t=104.5; requesting 1500 (> 2000-800)
    # must wait until the 60s window expires (at t=164.5)
    slept.clear()
    r3 = limiter.acquire("openai/gpt-oss-120b", 1500)
    assert sum(slept) >= 59.9, f"Expected TPM window wait ~60s, got {slept}"
    limiter.release("openai/gpt-oss-120b", r3, status_code=200, headers={}, actual_tokens=1500)

    # 2. Concurrency cap under TPM budget with real threads + httpx transport hook:
    # Budget = 1500 tokens; two concurrent calls each estimate ~900 tokens (900+900 > 1500),
    # so peak in-flight concurrency MUST stay 1 (second waits until first finishes & window clears
    # or header_remaining replenishes).
    live_limiter = ProactiveTokenLimiter(tpm_budget=1500)
    in_flight = {"cur": 0, "peak": 0}
    lock = threading.Lock()

    def slow_handler(request: httpx.Request) -> httpx.Response:
        with lock:
            in_flight["cur"] += 1
            in_flight["peak"] = max(in_flight["peak"], in_flight["cur"])
        time.sleep(0.08)
        with lock:
            in_flight["cur"] -= 1
        return httpx.Response(
            200,
            headers={
                "content-type": "application/json",
                "x-ratelimit-remaining-tokens": "1400",
                "x-ratelimit-reset-tokens": "0.05s",
            },
            content=json.dumps({
                "id": "chatcmpl-conc",
                "object": "chat.completion",
                "created": 1700000000,
                "model": "openai/gpt-oss-120b",
                "choices": [{
                    "index": 0,
                    "message": {"role": "assistant", "content": "done"},
                    "finish_reason": "stop",
                }],
                "usage": {"prompt_tokens": 300, "completion_tokens": 50, "total_tokens": 350},
            }).encode("utf-8"),
        )

    http_client = httpx.Client(transport=httpx.MockTransport(slow_handler))
    model = ChatGroq(
        model="openai/gpt-oss-120b",
        groq_api_key="gsk_test_key",
        max_retries=0,
        http_client=http_client,
    )
    instrument_rate_limit_hooks(model, token_limiter=live_limiter)

    big_text = "x" * 2400  # ~600 prompt + 350 overhead = ~950 est tokens (> half of 1500 budget)
    results: list[str] = []

    def worker() -> None:
        ans = model.invoke([HumanMessage(content=big_text)])
        results.append(str(ans.content))

    t1 = threading.Thread(target=worker)
    t2 = threading.Thread(target=worker)
    t1.start()
    t2.start()
    t1.join(timeout=5)
    t2.join(timeout=5)

    assert results == ["done", "done"]
    assert in_flight["peak"] == 1, f"Expected concurrency capped at 1 under TPM budget, got {in_flight['peak']}"


# ---------------------------------------------------------------------------
# HTTP sliding-window IP rate limiter (Task L-3)
# ---------------------------------------------------------------------------

import pytest
from fastapi import Request
from fastapi.testclient import TestClient

from server import app as server_app
from server import runners
from server.polar_license import LicenseValidationResult


def test_sliding_window_limiter_threshold_expiry_and_bounded_eviction():
    limiter = server_app._SlidingWindowRateLimiter(max_keys=2)

    # Threshold and retry_after
    allowed1, retry1 = limiter.allow("health:1.1.1.1", limit=2, window_seconds=60.0, now=100.0)
    allowed2, retry2 = limiter.allow("health:1.1.1.1", limit=2, window_seconds=60.0, now=110.0)
    allowed3, retry3 = limiter.allow("health:1.1.1.1", limit=2, window_seconds=60.0, now=115.0)
    assert (allowed1, retry1) == (True, 0)
    assert (allowed2, retry2) == (True, 0)
    assert allowed3 is False
    assert retry3 == 45

    # Window expiry frees the oldest slot
    allowed4, retry4 = limiter.allow("health:1.1.1.1", limit=2, window_seconds=60.0, now=160.1)
    assert (allowed4, retry4) == (True, 0)

    # Inserting k2 and k3 evicts LRU key (k1)
    limiter.allow("health:2.2.2.2", limit=1, window_seconds=60.0, now=161.0)
    limiter.allow("health:3.3.3.3", limit=1, window_seconds=60.0, now=162.0)
    assert len(limiter._hits) == 2
    assert "health:1.1.1.1" not in limiter._hits
    allowed_reborn, _ = limiter.allow("health:1.1.1.1", limit=2, window_seconds=60.0, now=163.0)
    assert allowed_reborn is True


def test_client_ip_trusts_xff_rightmost_hops_only_when_configured(monkeypatch: pytest.MonkeyPatch):
    def _req(xff: str, client_host: str = "10.0.0.9") -> Request:
        headers = [(b"x-forwarded-for", xff.encode("ascii"))] if xff else []
        return Request(
            {
                "type": "http",
                "query_string": b"",
                "headers": headers,
                "client": (client_host, 12345),
            }
        )

    monkeypatch.delenv("TRUSTED_PROXY_HOPS", raising=False)
    monkeypatch.delenv("K_SERVICE", raising=False)

    # Local bind: ignore XFF.
    monkeypatch.setenv("APP_BIND_HOST", "127.0.0.1")
    assert server_app._client_ip(_req("203.0.113.5, 10.0.0.1", "127.0.0.1")) == "127.0.0.1"

    # Bare non-local bind without TRUSTED_PROXY_HOPS / K_SERVICE: still ignore XFF.
    monkeypatch.setenv("APP_BIND_HOST", "0.0.0.0")
    monkeypatch.setenv("FORWARDED_ALLOW_IPS", "*")
    assert server_app._client_ip(_req("1.2.3.4, 203.0.113.9", "10.0.0.9")) == "10.0.0.9"

    # Cloud Run (K_SERVICE set, default 1 hop): rightmost hop wins over spoofed prefix.
    monkeypatch.setenv("K_SERVICE", "canto-api")
    assert server_app._client_ip(_req("1.2.3.4, 203.0.113.9", "1.2.3.4")) == "203.0.113.9"

    # Explicit TRUSTED_PROXY_HOPS=2 selects 2nd hop from the right.
    monkeypatch.setenv("TRUSTED_PROXY_HOPS", "2")
    assert server_app._client_ip(_req("1.2.3.4, 203.0.113.9, 10.0.0.1", "10.0.0.9")) == "203.0.113.9"

    # Separate X-Forwarded-For headers resolve identically to comma-joined entries.
    multi_req = Request(
        {
            "type": "http",
            "query_string": b"",
            "headers": [
                (b"x-forwarded-for", b"1.2.3.4"),
                (b"x-forwarded-for", b"203.0.113.9"),
            ],
            "client": ("10.0.0.9", 12345),
        }
    )
    monkeypatch.delenv("TRUSTED_PROXY_HOPS", raising=False)
    monkeypatch.setenv("K_SERVICE", "canto-api")
    assert server_app._client_ip(multi_req) == "203.0.113.9"
    monkeypatch.setenv("TRUSTED_PROXY_HOPS", "2")
    assert server_app._client_ip(multi_req) == "1.2.3.4"

    # Invalid / negative / zero TRUSTED_PROXY_HOPS disables XFF trust even on Cloud Run.
    for bad in ("0", "-1", "abc"):
        monkeypatch.setenv("TRUSTED_PROXY_HOPS", bad)
        assert server_app._client_ip(_req("1.2.3.4, 203.0.113.9", "10.0.0.9")) == "10.0.0.9"

    # Varying spoofed leftmost prefix must NOT bypass the per-IP rate limit.
    monkeypatch.delenv("TRUSTED_PROXY_HOPS", raising=False)
    monkeypatch.setenv("K_SERVICE", "canto-api")
    monkeypatch.setenv("RATE_LIMIT_HEALTH_PER_MIN", "1")
    client = TestClient(server_app.create_app())
    r1 = client.get("/api/v1/health", headers={"X-Forwarded-For": "1.1.1.1, 203.0.113.9"})
    r2 = client.get("/api/v1/health", headers={"X-Forwarded-For": "8.8.8.8, 203.0.113.9"})
    assert r1.status_code == 200
    assert r2.status_code == 429
    assert r2.json()["error"]["code"] == "RATE_LIMITED"


def test_rate_limits_enforced_across_all_guarded_endpoints(monkeypatch: pytest.MonkeyPatch):
    monkeypatch.setenv("RATE_LIMIT_HEALTH_PER_MIN", "2")
    monkeypatch.setenv("RATE_LIMIT_LICENSE_PER_MIN", "1")
    monkeypatch.setenv("RATE_LIMIT_CLASSIFY_PER_MIN", "1")
    monkeypatch.setenv("RATE_LIMIT_STEP1_PER_MIN", "1")
    monkeypatch.setenv("RATE_LIMIT_STEP2_PER_MIN", "1")
    monkeypatch.setattr(
        server_app,
        "validate_polar_license_key",
        lambda *_a, **_kw: LicenseValidationResult(valid=False, status="invalid", message="invalid"),
    )
    monkeypatch.setattr(
        runners,
        "stream_step1",
        lambda *_a, **_kw: iter([{"type": "done", "session": "00000000-0000-4000-8000-000000000001"}]),
    )
    monkeypatch.setattr(
        runners,
        "stream_step2",
        lambda *_a, **_kw: iter([{"type": "result", "session": "00000000-0000-4000-8000-000000000001"}]),
    )

    client = TestClient(server_app.create_app())

    # health: 2 ok, 3rd -> 429
    assert client.get("/api/v1/health").status_code == 200
    assert client.get("/api/v1/health").status_code == 200
    r_health = client.get("/api/v1/health")
    assert r_health.status_code == 429
    assert r_health.json()["error"]["code"] == "RATE_LIMITED"
    assert int(r_health.headers["retry-after"]) >= 1

    # license/validate: 1 ok, 2nd -> 429
    assert client.post("/api/v1/license/validate", json={"license_key": "K1"}).status_code == 200
    r_lic = client.post("/api/v1/license/validate", json={"license_key": "K2"})
    assert r_lic.status_code == 429
    assert r_lic.json()["error"]["code"] == "RATE_LIMITED"
    assert int(r_lic.headers["retry-after"]) >= 1

    # review/classify: 1 ok, 2nd -> 429
    assert client.post("/api/v1/review/classify", json={"free_text": "Python", "chip_labels": []}).status_code == 200
    r_cls = client.post("/api/v1/review/classify", json={"free_text": "Python", "chip_labels": []})
    assert r_cls.status_code == 429
    assert r_cls.json()["error"]["code"] == "RATE_LIMITED"
    assert int(r_cls.headers["retry-after"]) >= 1

    # step1: 1 ok, 2nd -> 429
    form = {"job_description": "Python FastAPI engineer", "resume_text": "Jane Roe\nPython FastAPI"}
    assert client.post("/api/v1/step1", data=form).status_code == 200
    r_s1 = client.post("/api/v1/step1", data=form)
    assert r_s1.status_code == 429
    assert r_s1.json()["error"]["code"] == "RATE_LIMITED"
    assert int(r_s1.headers["retry-after"]) >= 1

    # step2: 1 ok, 2nd -> 429
    assert client.post("/api/v1/step2", data=form).status_code == 200
    r_s2 = client.post("/api/v1/step2", data=form)
    assert r_s2.status_code == 429
    assert r_s2.json()["error"]["code"] == "RATE_LIMITED"
    assert int(r_s2.headers["retry-after"]) >= 1

    # Invalid / non-positive override falls back to positive default (does not disable limit)
    monkeypatch.setenv("RATE_LIMIT_HEALTH_PER_MIN", "0")
    assert server_app._rate_limit_from_env("RATE_LIMIT_HEALTH_PER_MIN", 60) == 60
    monkeypatch.setenv("RATE_LIMIT_HEALTH_PER_MIN", "abc")
    assert server_app._rate_limit_from_env("RATE_LIMIT_HEALTH_PER_MIN", 60) == 60


def test_concurrent_rate_limit_trackers_do_not_cross_attribute():
    import threading
    from agent.llm_gateway import FakeProviderAdapter, LLMGateway, RateLimitTracker

    gw = LLMGateway(adapter=FakeProviderAdapter())
    barrier = threading.Barrier(2, timeout=5.0)
    results: dict[str, dict] = {}
    errors: list[BaseException] = []

    def _run_a() -> None:
        try:
            with RateLimitTracker(gateway=gw) as rl:
                barrier.wait()
                gw._record_429(2)
                gw._record_backoff(0.5)
                barrier.wait()
                results["A"] = rl.totals()
        except BaseException as exc:
            errors.append(exc)

    def _run_b() -> None:
        try:
            with RateLimitTracker(gateway=gw) as rl:
                barrier.wait()
                gw._record_429(1)
                barrier.wait()
                results["B"] = rl.totals()
        except BaseException as exc:
            errors.append(exc)

    ta = threading.Thread(target=_run_a)
    tb = threading.Thread(target=_run_b)
    ta.start()
    tb.start()
    ta.join(timeout=10)
    tb.join(timeout=10)

    assert errors == [], errors
    assert results["A"] == {"rate_limit_429_count": 2, "retry_backoff_seconds": 0.5}
    assert results["B"] == {"rate_limit_429_count": 1, "retry_backoff_seconds": 0.0}


def test_proactive_token_limiter_isolates_buckets_by_hashed_api_key():
    from agent.llm_gateway import ProactiveTokenLimiter, instrument_rate_limit_hooks

    fake_now = {"t": 100.0}
    slept: list[float] = []

    def fake_time() -> float:
        return fake_now["t"]

    def fake_sleep(dt: float) -> None:
        if dt > 0:
            slept.append(round(dt, 3))
            fake_now["t"] += dt

    limiter = ProactiveTokenLimiter(tpm_budget=7000, time_fn=fake_time, sleep_fn=fake_sleep)
    a_calls = {"n": 0}

    def handler_a(request: httpx.Request) -> httpx.Response:
        a_calls["n"] += 1
        if a_calls["n"] == 1:
            return httpx.Response(
                429,
                headers={"retry-after": "5", "content-type": "application/json"},
                json={"error": {"message": "Rate limit reached", "type": "tokens"}},
            )
        return httpx.Response(
            200,
            headers={"content-type": "application/json"},
            content=json.dumps({
                "id": "chatcmpl-a",
                "object": "chat.completion",
                "created": 1700000000,
                "model": "openai/gpt-oss-20b",
                "choices": [{
                    "index": 0,
                    "message": {"role": "assistant", "content": "ok-a"},
                    "finish_reason": "stop",
                }],
                "usage": {"prompt_tokens": 10, "completion_tokens": 2, "total_tokens": 12},
            }).encode("utf-8"),
        )

    def handler_b(request: httpx.Request) -> httpx.Response:
        return httpx.Response(
            200,
            headers={"content-type": "application/json"},
            content=json.dumps({
                "id": "chatcmpl-b",
                "object": "chat.completion",
                "created": 1700000000,
                "model": "openai/gpt-oss-20b",
                "choices": [{
                    "index": 0,
                    "message": {"role": "assistant", "content": "ok-b"},
                    "finish_reason": "stop",
                }],
                "usage": {"prompt_tokens": 10, "completion_tokens": 2, "total_tokens": 12},
            }).encode("utf-8"),
        )

    key_a = "gsk_real_user_A_secret_12345"
    key_b = "gsk_real_user_B_secret_67890"
    model_a = ChatGroq(
        model="openai/gpt-oss-20b",
        groq_api_key=key_a,
        max_retries=0,
        http_client=httpx.Client(transport=httpx.MockTransport(handler_a)),
    )
    model_b = ChatGroq(
        model="openai/gpt-oss-20b",
        groq_api_key=key_b,
        max_retries=0,
        http_client=httpx.Client(transport=httpx.MockTransport(handler_b)),
    )
    instrument_rate_limit_hooks(model_a, token_limiter=limiter)
    instrument_rate_limit_hooks(model_b, token_limiter=limiter)

    # User A hits a 429 with Retry-After: 5.
    with pytest.raises(Exception):
        model_a.invoke([HumanMessage(content="ping a")])

    # User B must succeed immediately with zero sleep.
    out_b = model_b.invoke([HumanMessage(content="ping b")])
    assert out_b.content == "ok-b"
    assert slept == []

    # User A's subsequent call waits for its own Retry-After cooldown.
    out_a = model_a.invoke([HumanMessage(content="ping a retry")])
    assert out_a.content == "ok-a"
    assert sum(slept) >= 4.99

    # Raw API keys never appear in limiter bucket keys.
    assert all(key_a not in k and key_b not in k for k in limiter._buckets)


def test_proactive_token_limiter_prunes_stale_reservations_and_skips_unknown_release():
    from agent.llm_gateway import ProactiveTokenLimiter

    fake_now = {"t": 100.0}

    def fake_time() -> float:
        return fake_now["t"]

    def fake_sleep(dt: float) -> None:
        if dt > 0:
            fake_now["t"] += dt

    limiter = ProactiveTokenLimiter(
        tpm_budget=7000,
        time_fn=fake_time,
        sleep_fn=fake_sleep,
        stale_reservation_seconds=10.0,
        max_buckets=2,
    )
    # 1. Acquire a reservation that is never released (goes stale at t=110).
    limiter.acquire("stale-model", 100)
    # 2. Acquire an active bucket and place it on Retry-After cooldown until t=135.
    fake_now["t"] = 105.0
    active_res = limiter.acquire("active-model", 100)
    limiter.release(
        "active-model",
        active_res,
        status_code=429,
        headers={"retry-after": "30"},
        actual_tokens=0,
    )

    # 3. Advance past stale_reservation_seconds. Releasing an unknown/evicted
    # key with 200 and no rate-limit headers must not allocate or evict peers.
    fake_now["t"] = 112.0
    limiter.release("unknown-model", 999, status_code=200, headers={}, actual_tokens=10)
    assert "unknown-model" not in limiter._buckets
    assert "active-model" in limiter._buckets
    assert len(limiter._buckets) == 2

    # 4. Acquiring a new bucket prunes the expired reservation and evicts
    # stale-model while preserving active-model and its cooldown state.
    new_res = limiter.acquire("new-model", 100)
    limiter.release("new-model", new_res, status_code=200, headers={}, actual_tokens=100)
    assert len(limiter._buckets) == 2
    assert "stale-model" not in limiter._buckets
    assert "active-model" in limiter._buckets
    assert limiter._buckets["active-model"].cooldown_until == 135.0
