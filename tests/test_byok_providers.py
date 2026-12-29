"""Tests for per-user multi-provider BYOK, scoped ProviderOverride, and SSRF allowlist."""

from __future__ import annotations

import os
import sys
from pathlib import Path

import pytest

os.environ["LANGCHAIN_TRACING_V2"] = "false"
os.environ.setdefault("GROQ_API_KEY", "gsk_test_dummy_key_for_tests")

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from fastapi.testclient import TestClient  # noqa: E402
from langchain_anthropic import ChatAnthropic  # noqa: E402
from langchain_openai import ChatOpenAI  # noqa: E402

import agent.config as agent_config  # noqa: E402
import agent.llm_gateway as llm_gateway  # noqa: E402
from agent.llm_gateway import (  # noqa: E402
    FakeProviderAdapter,
    LLMGateway,
    LiveProviderAdapter,
    ProviderOverride,
    ProviderValidationError,
    use_gateway,
    validate_client_provider_override,
)
import server.app as server_app  # noqa: E402
import server.runners as runners  # noqa: E402
from server.workspace_store import (  # noqa: E402
    NullCheckpointDeleter,
    WorkspaceStore,
    use_workspace_store,
)

JD = "Senior Python Engineer building FastAPI APIs and PostgreSQL services."
RESUME_TEXT = "Alex Rivera\nBackend engineer with Python, FastAPI, and PostgreSQL."


def _secret_value(val) -> str:
    if hasattr(val, "get_secret_value"):
        return val.get_secret_value()
    return str(val or "")


def _client_with_tmp_store(tmp_path: Path):
    store = WorkspaceStore(
        profile_db_path=tmp_path / "profile.sqlite3",
        runs_db_path=tmp_path / "runs.sqlite3",
        profile_enabled=True,
        output_root=tmp_path / "artifacts",
        checkpoint_deleter=NullCheckpointDeleter(),
    )
    return store, TestClient(server_app.app)


def test_validate_cloud_presets_resolve_hardcoded_endpoints():
    gem = validate_client_provider_override(
        provider="gemini",
        api_key="AIza_test_key",
        model="gemini-2.5-flash",
        base_url=None,
        allow_local=False,
    )
    assert gem == ProviderOverride(
        provider="gemini",
        api_key="AIza_test_key",
        model="gemini-2.5-flash",
        base_url="https://generativelanguage.googleapis.com/v1beta/openai",
    )

    op = validate_client_provider_override(
        provider="openrouter",
        api_key="sk-or-test",
        model="openai/gpt-4.1-mini",
        base_url=None,
        allow_local=False,
    )
    assert op == ProviderOverride(
        provider="openrouter",
        api_key="sk-or-test",
        model="openai/gpt-4.1-mini",
        base_url="https://openrouter.ai/api/v1",
    )

    for cloud in ("groq", "openai", "anthropic"):
        ov = validate_client_provider_override(
            provider=cloud,
            api_key="k_test",
            model=None,
            base_url=None,
            allow_local=False,
        )
        assert ov is not None
        assert ov.provider == cloud
        assert ov.base_url is None


def test_validate_rejects_unknown_provider_cloud_base_url_and_bad_model():
    with pytest.raises(ProviderValidationError) as exc_info:
        validate_client_provider_override(provider="evil-provider", api_key="k")
    assert exc_info.value.code == "INVALID_LLM_PROVIDER"

    with pytest.raises(ProviderValidationError) as exc_info:
        validate_client_provider_override(
            provider="openai",
            api_key="k",
            base_url="http://169.254.169.254/latest",
        )
    assert exc_info.value.code == "LLM_BASE_URL_BLOCKED"

    for bad_model in ("gpt-4\nInjected", "model with spaces", "bad\x00name"):
        with pytest.raises(ProviderValidationError) as exc_info:
            validate_client_provider_override(
                provider="openai",
                api_key="k",
                model=bad_model,
            )
        assert exc_info.value.code == "INVALID_INPUT"


def test_validate_local_providers_enforce_ssrf_rules():
    # Hosted mode blocks local providers outright
    for local_name in ("ollama", "lmstudio"):
        with pytest.raises(ProviderValidationError) as exc_info:
            validate_client_provider_override(
                provider=local_name,
                api_key="",
                allow_local=False,
            )
        assert exc_info.value.code == "LLM_BASE_URL_BLOCKED"

    # Local mode accepts defaults and explicit loopback ports
    ollama = validate_client_provider_override(
        provider="ollama",
        api_key="",
        model="gpt-oss:20b",
        allow_local=True,
    )
    assert ollama is not None
    assert ollama.base_url == "http://localhost:11434/v1"

    lm = validate_client_provider_override(
        provider="lmstudio",
        api_key="",
        base_url="http://127.0.0.1:1234/v1",
        allow_local=True,
    )
    assert lm is not None
    assert lm.base_url == "http://127.0.0.1:1234/v1"

    for bad_url in (
        "http://169.254.169.254:11434/v1",
        "http://10.0.0.1:11434/v1",
        "http://evil.com:11434/v1",
        "http://user:pass@localhost:11434/v1",
        "http://localhost:80/v1",
        "file:///etc/passwd",
    ):
        with pytest.raises(ProviderValidationError) as exc_info:
            validate_client_provider_override(
                provider="ollama",
                api_key="",
                base_url=bad_url,
                allow_local=True,
            )
        assert exc_info.value.code == "LLM_BASE_URL_BLOCKED", bad_url


def test_live_adapter_builds_multi_provider_chains_and_restores_scope():
    adapter = LiveProviderAdapter()
    gw = LLMGateway(adapter=adapter)

    gem_ov = ProviderOverride(
        provider="gemini",
        api_key="AIza_test",
        model="gemini-2.5-flash",
        base_url="https://generativelanguage.googleapis.com/v1beta/openai",
    )
    with gw.provider_override(gem_ov):
        assert gw.active_override() == gem_ov
        assert gw.active_api_key() == "AIza_test"
        gem_chain = gw.get_model("strict")
        assert gw.get_model("fast").runnable.model_name == "gemini-2.5-flash"
        assert not any("AIza_test" in str(k) for k in adapter._cache)
        assert any(
            k[0] == llm_gateway._hash_api_key("AIza_test") and k[1] == "gemini" and k[3] == "strict"
            for k in adapter._cache
        )
        primary = gem_chain.runnable
        assert isinstance(primary, ChatOpenAI)
        assert primary.model_name == "gemini-2.5-flash"
        assert _secret_value(primary.openai_api_key) == "AIza_test"
        assert str(primary.openai_api_base).rstrip("/") == "https://generativelanguage.googleapis.com/v1beta/openai"
        assert not getattr(primary, "reasoning_effort", None)
        assert llm_gateway._is_real_api_key_for_limiter(primary) is False

        with pytest.raises(RuntimeError):
            with gw.provider_override(
                ProviderOverride(
                    provider="openrouter",
                    api_key="sk-or-test",
                    model="openai/gpt-4.1-mini",
                    base_url="https://openrouter.ai/api/v1",
                )
            ):
                or_chain = gw.get_model("creative")
                assert isinstance(or_chain.runnable, ChatOpenAI)
                assert str(or_chain.runnable.openai_api_base).rstrip("/") == "https://openrouter.ai/api/v1"
                raise RuntimeError("inner boom")
        assert gw.active_override() == gem_ov

    assert gw.active_override() is None
    assert gw.active_api_key() is None

    ollama_ov = ProviderOverride(
        provider="ollama",
        api_key="",
        model="qwen2.5:14b",
        base_url="http://localhost:11434/v1",
    )
    with gw.provider_override(ollama_ov):
        for profile in ("strict", "creative", "fast", "interview_prep"):
            chain = gw.get_model(profile)
            assert isinstance(chain.runnable, ChatOpenAI)
            assert chain.runnable.model_name == "qwen2.5:14b"
            assert _secret_value(chain.runnable.openai_api_key) == "ollama"
            assert str(chain.runnable.openai_api_base).rstrip("/") == "http://localhost:11434/v1"

    anth_ov = ProviderOverride(
        provider="anthropic",
        api_key="sk-ant-test",
    )
    with gw.provider_override(anth_ov):
        anth_chain = gw.get_model("strict")
        assert isinstance(anth_chain.runnable, ChatAnthropic)
        assert _secret_value(anth_chain.runnable.anthropic_api_key) == "sk-ant-test"
        assert anth_chain.runnable.max_tokens == agent_config.LLM_MAX_TOKENS
        assert anth_chain.runnable.default_request_timeout == agent_config.LLM_TIMEOUT_SECONDS

    openai_ov = ProviderOverride(provider="openai", api_key="sk-openai-test")
    with gw.provider_override(openai_ov):
        oa_chain = gw.get_model("strict")
        tiers = [oa_chain.runnable, *oa_chain.fallbacks]
        assert all(isinstance(m, ChatOpenAI) for m in tiers)
        assert [m.model_name for m in tiers] == ["gpt-4.1", "gpt-4.1-mini", "gpt-4.1-nano"]

    # Cache keys store SHA-256 hashes (never raw API keys), keep k[3] == profile,
    # and isolate provider/model entries without evicting active peers prematurely.
    assert not any(raw in str(k) for k in adapter._cache for raw in ("AIza_test", "sk-openai-test"))
    assert any(
        k[0] == llm_gateway._hash_api_key("AIza_test") and k[1] == "gemini" and k[3] == "strict"
        for k in adapter._cache
    )
    assert any(
        k[0] == llm_gateway._hash_api_key("sk-openai-test") and k[1] == "openai" and k[3] == "strict"
        for k in adapter._cache
    )


def test_health_endpoint_reports_llm_info_and_probes_gemini(tmp_path):
    store, client = _client_with_tmp_store(tmp_path)
    seen: dict = {}

    def fake_get(url, headers, timeout):
        seen["url"] = url
        seen["headers"] = headers
        return (200, {"data": [{"id": "gemini-2.5-flash"}]})

    adapter = LiveProviderAdapter(http_get=fake_get)
    with use_workspace_store(store), use_gateway(LLMGateway(adapter=adapter)):
        base_health = client.get("/api/v1/health").json()
        assert "llm" in base_health
        assert base_health["llm"]["default_provider"] == agent_config.LLM_PROVIDER
        assert "gemini" in base_health["llm"]["supported_providers"]
        assert "ollama" in base_health["llm"]["supported_providers"]

        gem_health = client.get(
            "/api/v1/health",
            headers={
                "X-LLM-Provider": "gemini",
                "X-LLM-Api-Key": "AIza_health_test",
                "X-LLM-Model": "gemini-2.5-flash",
            },
        )
        assert gem_health.status_code == 200
        assert gem_health.json()["ok"] is True
        assert seen["url"] == "https://generativelanguage.googleapis.com/v1beta/openai/models"
        assert seen["headers"]["Authorization"] == "Bearer AIza_health_test"

        bad_provider = client.get("/api/v1/health", headers={"X-LLM-Provider": "bogus"})
        assert bad_provider.status_code == 400
        assert bad_provider.json()["error"]["code"] == "INVALID_LLM_PROVIDER"

        blocked_url = client.get(
            "/api/v1/health",
            headers={
                "X-LLM-Provider": "openai",
                "X-LLM-Api-Key": "sk-secret-must-not-echo",
                "X-LLM-Base-Url": "http://169.254.169.254/latest",
            },
        )
        assert blocked_url.status_code == 400
        assert blocked_url.json()["error"]["code"] == "LLM_BASE_URL_BLOCKED"
        assert "sk-secret-must-not-echo" not in blocked_url.text


def test_step_routes_enforce_ssrf_and_forward_override_without_hashing_key(tmp_path, monkeypatch):
    store, client = _client_with_tmp_store(tmp_path)
    captured: dict = {}

    def spy_step1(job_description, resume_source, session, groq_api_key=None, llm_override=None):
        captured["step1_key"] = groq_api_key
        captured["step1_override"] = llm_override
        yield {"type": "done", "session": "s1", "missing_skills": ""}

    def spy_step2(job_description, resume_source, notes, session, groq_api_key=None, llm_override=None, **kwargs):
        captured["step2_key"] = groq_api_key
        captured["step2_override"] = llm_override
        yield {"type": "result", "session": "s2", "score": 80, "artifacts": []}

    monkeypatch.setattr(runners, "stream_step1", spy_step1)
    monkeypatch.setattr(runners, "stream_step2", spy_step2)
    monkeypatch.setattr(agent_config, "local_llm_providers_allowed", lambda: False)

    with use_workspace_store(store), use_gateway(LLMGateway(adapter=FakeProviderAdapter())):
        # Cloud SSRF base URL blocked
        r_ssrf = client.post(
            "/api/v1/step1",
            data={"job_description": JD, "resume_text": RESUME_TEXT},
            headers={
                "X-LLM-Provider": "openai",
                "X-LLM-Api-Key": "sk-never-leak",
                "X-LLM-Base-Url": "http://169.254.169.254/latest",
            },
        )
        assert r_ssrf.status_code == 400
        assert r_ssrf.json()["error"]["code"] == "LLM_BASE_URL_BLOCKED"
        assert "sk-never-leak" not in r_ssrf.text

        # Local provider blocked when hosted
        r_local = client.post(
            "/api/v1/step1",
            data={"job_description": JD, "resume_text": RESUME_TEXT},
            headers={"X-LLM-Provider": "ollama"},
        )
        assert r_local.status_code == 400
        assert r_local.json()["error"]["code"] == "LLM_BASE_URL_BLOCKED"

        # Valid cloud override forwarded to both step1 and step2
        r1 = client.post(
            "/api/v1/step1",
            data={"job_description": JD, "resume_text": RESUME_TEXT},
            headers={
                "X-LLM-Provider": "gemini",
                "X-LLM-Api-Key": "AIza_s1_key",
                "X-LLM-Model": "gemini-2.5-flash",
                "Idempotency-Key": "idem-byok-1",
            },
        )
        assert r1.status_code == 200
        assert captured["step1_override"] == ProviderOverride(
            provider="gemini",
            api_key="AIza_s1_key",
            model="gemini-2.5-flash",
            base_url="https://generativelanguage.googleapis.com/v1beta/openai",
        )
        assert captured["step1_key"] == "AIza_s1_key"

        # Idempotency row never stores the API key
        conn = store.connect_runs()
        try:
            rows = conn.execute("SELECT key, request_hash, response_json FROM idempotency_keys").fetchall()
        finally:
            conn.close()
        assert rows
        assert all("AIza_s1_key" not in str(r) for r in rows)

        # Legacy X-Groq-Api-Key alone still works on step2
        r2 = client.post(
            "/api/v1/step2",
            data={"job_description": JD, "resume_text": RESUME_TEXT},
            headers={"X-Groq-Api-Key": "gsk_legacy_only"},
        )
        assert r2.status_code == 200
        assert captured["step2_key"] == "gsk_legacy_only"
        assert captured["step2_override"] == ProviderOverride(
            provider=None,
            api_key="gsk_legacy_only",
            model=None,
            base_url=None,
        )


def test_no_server_key_leak_when_client_omits_key(tmp_path, monkeypatch):
    monkeypatch.setenv("GROQ_API_KEY", "gsk_server_secret_never_leak")
    store, client = _client_with_tmp_store(tmp_path)
    calls: list[tuple[str, dict[str, str]]] = []

    def fake_get(url, headers, timeout):
        calls.append((url, dict(headers)))
        return (200, {"data": [{"id": "qwen2.5:14b"}]})

    adapter = LiveProviderAdapter(http_get=fake_get)
    gw = LLMGateway(adapter=adapter)
    with use_workspace_store(store), use_gateway(gw):
        # Cloud override without its own key (even with stale X-Groq-Api-Key)
        # must fail closed with zero outbound HTTP calls and no key leakage.
        r_gem = client.get(
            "/api/v1/health",
            headers={
                "X-LLM-Provider": "gemini",
                "X-Groq-Api-Key": "gsk_stale_user",
            },
        )
        assert r_gem.status_code == 200
        gem_body = r_gem.json()
        assert gem_body["ok"] is False
        assert "API key" in gem_body["message"]
        assert "gsk_server_secret_never_leak" not in r_gem.text
        assert "gsk_stale_user" not in r_gem.text
        assert calls == []

        # Local provider override must never attach Authorization from server env.
        monkeypatch.setattr(agent_config, "local_llm_providers_allowed", lambda: True)
        r_ollama = client.get(
            "/api/v1/health",
            headers={
                "X-LLM-Provider": "ollama",
                "X-Groq-Api-Key": "gsk_stale_user",
            },
        )
        assert r_ollama.status_code == 200
        assert r_ollama.json()["ok"] is True
        assert calls == [("http://localhost:11434/v1/models", {"User-Agent": "JobApplicationOptimizer/1.0"})]
        assert "Authorization" not in calls[0][1]

        # Direct model creation inside a keyless cloud ProviderOverride raises EnvironmentError.
        with gw.provider_override(
            ProviderOverride(
                provider="gemini",
                api_key=None,
                base_url="https://generativelanguage.googleapis.com/v1beta/openai",
            )
        ):
            with pytest.raises(EnvironmentError, match="API key is required for gemini"):
                gw.get_model("strict")


def test_validate_rejects_control_chars_and_local_path_traversal():
    for bad_key in ("sk-bad\r\nX-Injected: 1", "sk-bad\x00key"):
        with pytest.raises(ProviderValidationError) as exc_info:
            validate_client_provider_override(provider="openai", api_key=bad_key)
        assert exc_info.value.code == "INVALID_INPUT", repr(bad_key)

    for bad_url in (
        "http://localhost:11434/v1\r\nX: 1",
        "http://localhost:11434/v1/../admin",
    ):
        with pytest.raises(ProviderValidationError) as exc_info:
            validate_client_provider_override(
                provider="ollama",
                base_url=bad_url,
                allow_local=True,
            )
        assert exc_info.value.code == "LLM_BASE_URL_BLOCKED", repr(bad_url)


def test_idempotency_key_reused_with_different_local_base_url_fails_loudly(tmp_path, monkeypatch):
    store, client = _client_with_tmp_store(tmp_path)

    def stub_step1(job_description, resume_source, session, groq_api_key=None, llm_override=None):
        yield {"type": "done", "session": "s-local-1", "missing_skills": ""}

    monkeypatch.setattr(runners, "stream_step1", stub_step1)
    monkeypatch.setattr(agent_config, "local_llm_providers_allowed", lambda: True)

    with use_workspace_store(store), use_gateway(LLMGateway(adapter=FakeProviderAdapter())):
        r1 = client.post(
            "/api/v1/step1",
            data={"job_description": JD, "resume_text": RESUME_TEXT},
            headers={
                "Idempotency-Key": "idem-local-1",
                "X-LLM-Provider": "ollama",
                "X-LLM-Base-Url": "http://localhost:11434/v1",
            },
        )
        assert r1.status_code == 200

        r2 = client.post(
            "/api/v1/step1",
            data={"job_description": JD, "resume_text": RESUME_TEXT},
            headers={
                "Idempotency-Key": "idem-local-1",
                "X-LLM-Provider": "ollama",
                "X-LLM-Base-Url": "http://localhost:11435/v1",
            },
        )
        assert r2.status_code == 422
        assert r2.json()["error"]["code"] == "IDEMPOTENCY_KEY_REUSED"


@pytest.mark.parametrize("flag_env", ["POLAR_LICENSE_REQUIRED", "SKIP_STARTUP_HEALTHCHECK"])
def test_ensure_provider_configured_uses_user_copy_in_hosted_byok_mode(monkeypatch, flag_env):
    monkeypatch.delenv("POLAR_LICENSE_REQUIRED", raising=False)
    monkeypatch.delenv("SKIP_STARTUP_HEALTHCHECK", raising=False)
    monkeypatch.setenv(flag_env, "1")
    monkeypatch.setenv("GROQ_API_KEY", "")
    monkeypatch.setattr(agent_config, "LLM_PROVIDER", "groq")
    monkeypatch.setattr(agent_config, "LLM_BASE_URL", "")
    with pytest.raises(EnvironmentError) as exc_info:
        llm_gateway.ensure_provider_configured()
    msg = str(exc_info.value)
    assert "Settings" in msg
    assert ".env" not in msg
    assert "GROQ_API_KEY" not in msg


def test_concurrent_over_the_wire_byok_requests_never_mix_keys():
    """Two threads issuing overlapping OpenAI and Anthropic requests on one
    shared LLMGateway must never leak or swap auth headers on the wire."""
    from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
    import json
    import threading
    import time
    from langchain_core.messages import HumanMessage

    captured: list[tuple[str, str | None, str | None, str]] = []
    cap_lock = threading.Lock()

    class _MockProviderHandler(BaseHTTPRequestHandler):
        def log_message(self, format, *args):  # noqa: A002
            return

        def do_POST(self):  # noqa: N802
            length = int(self.headers.get("content-length") or 0)
            body = self.rfile.read(length).decode("utf-8", errors="replace")
            tag = "USER_A_TAG" if "USER_A_TAG" in body else ("USER_B_TAG" if "USER_B_TAG" in body else "UNKNOWN")
            with cap_lock:
                captured.append((
                    tag,
                    self.headers.get("Authorization"),
                    self.headers.get("x-api-key"),
                    self.path,
                ))
            time.sleep(0.03)
            if self.path.endswith("/v1/messages"):
                resp = {
                    "id": "msg_1",
                    "type": "message",
                    "role": "assistant",
                    "model": "claude-b",
                    "content": [{"type": "text", "text": "ok"}],
                    "stop_reason": "end_turn",
                    "usage": {"input_tokens": 1, "output_tokens": 1},
                }
            else:
                resp = {
                    "id": "chatcmpl-1",
                    "object": "chat.completion",
                    "created": 1700000000,
                    "model": "gpt-a",
                    "choices": [{
                        "index": 0,
                        "message": {"role": "assistant", "content": "ok"},
                        "finish_reason": "stop",
                    }],
                    "usage": {"prompt_tokens": 1, "completion_tokens": 1, "total_tokens": 2},
                }
            raw = json.dumps(resp).encode("utf-8")
            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(raw)))
            self.end_headers()
            self.wfile.write(raw)

    server = ThreadingHTTPServer(("127.0.0.1", 0), _MockProviderHandler)
    port = server.server_address[1]
    srv_thread = threading.Thread(target=server.serve_forever, daemon=True)
    srv_thread.start()

    gw = LLMGateway(adapter=LiveProviderAdapter())
    barrier = threading.Barrier(2, timeout=5.0)
    errors: list[BaseException] = []

    def _run_user(override: ProviderOverride, tag: str) -> None:
        try:
            for _ in range(3):
                with gw.provider_override(override):
                    barrier.wait()
                    res = gw.invoke_text("strict", [HumanMessage(content=f"hello {tag}")])
                    assert res.text == "ok"
        except BaseException as exc:
            errors.append(exc)

    ov_a = ProviderOverride(
        provider="openai",
        api_key="sk-user-A-secret",
        model="gpt-a",
        base_url=f"http://127.0.0.1:{port}/v1",
    )
    ov_b = ProviderOverride(
        provider="anthropic",
        api_key="sk-ant-user-B-secret",
        model="claude-b",
        base_url=f"http://127.0.0.1:{port}",
    )

    try:
        ta = threading.Thread(target=_run_user, args=(ov_a, "USER_A_TAG"))
        tb = threading.Thread(target=_run_user, args=(ov_b, "USER_B_TAG"))
        ta.start()
        tb.start()
        ta.join(timeout=15)
        tb.join(timeout=15)
    finally:
        server.shutdown()
        server.server_close()

    assert errors == [], errors
    assert len(captured) == 6
    a_reqs = [c for c in captured if c[0] == "USER_A_TAG"]
    b_reqs = [c for c in captured if c[0] == "USER_B_TAG"]
    assert len(a_reqs) == 3
    assert len(b_reqs) == 3
    for _, auth, x_key, path in a_reqs:
        assert path == "/v1/chat/completions"
        assert auth == "Bearer sk-user-A-secret"
        assert x_key is None
        assert "sk-ant-user-B-secret" not in str((auth, x_key))
    for _, auth, x_key, path in b_reqs:
        assert path == "/v1/messages"
        assert (x_key == "sk-ant-user-B-secret" or auth == "Bearer sk-ant-user-B-secret")
        assert "sk-user-A-secret" not in str((auth, x_key))


def test_stream_step1_preserves_provider_override_across_fresh_contexts(tmp_path, monkeypatch):
    """Starlette's iterate_in_threadpool invokes each next(gen) inside a fresh
    contextvars.Context; stream_step1 must keep the BYOK override bound across
    every yield and close cleanly on both completion and early disconnect."""
    import contextvars
    from types import SimpleNamespace
    from agent.llm_gateway import active_groq_key, active_provider_override

    store, _ = _client_with_tmp_store(tmp_path)
    seen: list[tuple[ProviderOverride | None, str | None]] = []

    class _FakeGraph:
        def stream(self, state, config=None, stream_mode="updates", subgraphs=False):
            seen.append((active_provider_override(), active_groq_key()))
            yield {"loader": {"resume_text": RESUME_TEXT}}
            seen.append((active_provider_override(), active_groq_key()))
            yield {"scanner": {"missing_skills": "Docker"}}
            seen.append((active_provider_override(), active_groq_key()))

        def get_state(self, config):
            return SimpleNamespace(values={"missing_skills": "Docker", "job_posting_findings": []})

    monkeypatch.setattr(runners, "agent_app", _FakeGraph())
    ov = ProviderOverride(provider="openai", api_key="sk-ctx-step1", model="gpt-4.1-mini")

    with use_workspace_store(store), use_gateway(LLMGateway(adapter=FakeProviderAdapter())):
        # 1. Full iteration with each next() in a fresh copy_context().
        gen = runners.stream_step1(JD, RESUME_TEXT, None, llm_override=ov)
        events = []
        while True:
            try:
                events.append(contextvars.copy_context().run(next, gen))
            except StopIteration:
                break
        assert events[-1]["type"] == "done"
        assert len(seen) == 3
        assert all(s == (ov, "sk-ctx-step1") for s in seen), seen
        assert active_provider_override() is None
        assert active_groq_key() is None

        # 2. Early disconnect (gen.close() in a fresh context) must not raise ValueError.
        seen.clear()
        gen2 = runners.stream_step1(JD, RESUME_TEXT, None, llm_override=ov)
        _ = contextvars.copy_context().run(next, gen2)
        _ = contextvars.copy_context().run(next, gen2)
        contextvars.copy_context().run(gen2.close)
        assert active_provider_override() is None
        assert active_groq_key() is None

        # 3. stream_step2 also preserves provider_override across fresh contexts.
        class _FakeStep2Graph:
            def stream(self, state, config=None, stream_mode="updates", subgraphs=False):
                seen.append((active_provider_override(), active_groq_key()))
                yield {"improver": {"optimized_resume": RESUME_TEXT}}
                seen.append((active_provider_override(), active_groq_key()))

            def get_state(self, config):
                return SimpleNamespace(
                    next=("improver",),
                    values={"missing_skills": "Docker", "resume_text": RESUME_TEXT, "job_posting_findings": []},
                )

            def update_state(self, config, values, as_node=None):
                seen.append((active_provider_override(), active_groq_key()))

        monkeypatch.setattr(runners, "agent_app", _FakeStep2Graph())
        seen.clear()
        gen_s2 = runners.stream_step2(JD, RESUME_TEXT, "notes", None, llm_override=ov)
        events_s2 = []
        while True:
            try:
                events_s2.append(contextvars.copy_context().run(next, gen_s2))
            except StopIteration:
                break
        assert events_s2[-1]["type"] == "result"
        assert len(seen) == 3
        assert all(s == (ov, "sk-ctx-step1") for s in seen), seen
        assert active_provider_override() is None
        assert active_groq_key() is None


def test_concurrent_langgraph_fanout_propagates_isolated_provider_overrides():
    """Two concurrent LangGraph fan-out graphs on one shared LLMGateway must
    propagate each run's exact BYOK key into both parallel branches."""
    import operator
    import threading
    import time
    from typing import Annotated, TypedDict
    from langgraph.graph import END, StateGraph

    _FanState = TypedDict(
        "_FanState",
        {
            "tag": str,
            "seen": Annotated[list[tuple[str, str | None, str | None]], operator.add],
        },
    )

    gw = LLMGateway(adapter=FakeProviderAdapter())
    entry_barrier = threading.Barrier(2, timeout=5.0)

    def _branch(name: str):
        def _node(state: _FanState):
            time.sleep(0.03)
            ov = gw.active_override()
            return {"seen": [(name, ov.api_key if ov else None, gw.active_api_key())]}
        return _node

    def _start(_state: _FanState):
        entry_barrier.wait()
        return {}

    wf = StateGraph(_FanState)
    wf.add_node("start", _start)
    wf.add_node("cover_letter", _branch("cover_letter"))
    wf.add_node("interview_prep", _branch("interview_prep"))
    wf.set_entry_point("start")
    wf.add_edge("start", "cover_letter")
    wf.add_edge("start", "interview_prep")
    wf.add_edge(["cover_letter", "interview_prep"], END)
    compiled = wf.compile()

    results: dict[str, list[tuple[str, str | None, str | None]]] = {}
    errors: list[BaseException] = []

    def _run(tag: str, api_key: str) -> None:
        try:
            ov = ProviderOverride(provider="openai", api_key=api_key, model="gpt-4.1-mini")
            with gw.provider_override(ov):
                out = compiled.invoke({"tag": tag, "seen": []})
                results[tag] = out["seen"]
        except BaseException as exc:
            errors.append(exc)

    ta = threading.Thread(target=_run, args=("A", "sk-fanout-user-A"))
    tb = threading.Thread(target=_run, args=("B", "sk-fanout-user-B"))
    ta.start()
    tb.start()
    ta.join(timeout=10)
    tb.join(timeout=10)

    assert errors == [], errors
    assert sorted(results["A"]) == [
        ("cover_letter", "sk-fanout-user-A", "sk-fanout-user-A"),
        ("interview_prep", "sk-fanout-user-A", "sk-fanout-user-A"),
    ]
    assert sorted(results["B"]) == [
        ("cover_letter", "sk-fanout-user-B", "sk-fanout-user-B"),
        ("interview_prep", "sk-fanout-user-B", "sk-fanout-user-B"),
    ]


def test_delete_checkpoint_threads_real_sqlite_saver_no_deadlock_and_locked(tmp_path, monkeypatch):
    """Real SqliteSaver deletion must not deadlock on non-reentrant saver.lock,
    and delete_all_checkpoint_threads must hold saver.lock around raw SQL."""
    import sqlite3
    import threading
    from types import SimpleNamespace
    from langgraph.checkpoint.sqlite import SqliteSaver
    import agent.graphs as graphs

    conn = sqlite3.connect(str(tmp_path / "cp.sqlite3"), check_same_thread=False)
    conn.execute("PRAGMA journal_mode = WAL")
    saver = SqliteSaver(conn)
    saver.setup()

    for tid in ("sess-1", "sess-2"):
        saver.put(
            {"configurable": {"thread_id": tid, "checkpoint_ns": ""}},
            {"v": 1, "id": f"cp-{tid}", "ts": "2026-01-01T00:00:00+00:00",
             "channel_values": {}, "channel_versions": {}, "versions_seen": {}, "pending_sends": []},
            {"source": "input", "step": 0, "writes": {}},
            {},
        )

    monkeypatch.setattr(graphs, "agent_app", SimpleNamespace(checkpointer=saver))

    class _RecordingLock:
        def __init__(self, inner):
            self._inner = inner
            self.depth = 0
            self.entries = 0

        def __enter__(self):
            acquired = self._inner.acquire(timeout=2.0)
            if not acquired:
                raise RuntimeError("deadlock acquiring checkpointer.lock")
            self.depth += 1
            self.entries += 1
            return self

        def __exit__(self, *args):
            self.depth -= 1
            self._inner.release()

    wrapped_lock = _RecordingLock(saver.lock)
    monkeypatch.setattr(saver, "lock", wrapped_lock)

    outcome: dict = {}

    def _run_del():
        try:
            outcome["deleted"] = graphs.delete_checkpoint_threads(["sess-1"])
        except BaseException as exc:
            outcome["error"] = exc

    t = threading.Thread(target=_run_del, daemon=True)
    t.start()
    t.join(timeout=5.0)
    assert not t.is_alive(), "delete_checkpoint_threads deadlocked!"
    assert "error" not in outcome, outcome.get("error")
    assert outcome["deleted"] == 1
    assert conn.execute("SELECT COUNT(*) FROM checkpoints WHERE thread_id = ?", ("sess-1",)).fetchone()[0] == 0
    assert conn.execute("SELECT COUNT(*) FROM checkpoints WHERE thread_id = ?", ("sess-2",)).fetchone()[0] == 1

    entries_before_all = wrapped_lock.entries
    deleted_all = graphs.delete_all_checkpoint_threads()
    assert deleted_all >= 1
    assert wrapped_lock.entries > entries_before_all
    assert conn.execute("SELECT COUNT(*) FROM checkpoints").fetchone()[0] == 0
    conn.close()
