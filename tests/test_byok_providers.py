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
        assert any(k[0] == "AIza_test" and k[1] == "gemini" and k[3] == "strict" for k in adapter._cache)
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

    # Cache keys keep k[0] == api_key and k[3] == profile, isolate provider/model pairs,
    # and evict prior client BYO entries when a new BYO key runs.
    assert not any(k[0] == "AIza_test" for k in adapter._cache)
    assert any(k[0] == "sk-openai-test" and k[1] == "openai" and k[3] == "strict" for k in adapter._cache)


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
