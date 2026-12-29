"""Tests for the unified deep agent/llm_gateway.py module and ProviderAdapter seam."""
from __future__ import annotations

import ast
import os
from pathlib import Path
import subprocess
import sys

from langchain_core.messages import AIMessage, HumanMessage
import pytest

from agent.llm_gateway import (
    FakeProviderAdapter,
    LLMGateway,
    LiveProviderAdapter,
    StructuredCallResult,
    TextCallResult,
    check_models_status,
    ensure_provider_configured,
    use_gateway,
)
from agent.state import ReviewOutput

REPO_ROOT = Path(__file__).resolve().parents[1]


# ---------------------------------------------------------------------------
# Architectural & static seam invariants
# ---------------------------------------------------------------------------


def _imports_in(path: Path) -> list[tuple[int, str, list[str]]]:
    tree = ast.parse(path.read_text(encoding="utf-8"))
    out: list[tuple[int, str, list[str]]] = []
    for node in ast.walk(tree):
        if isinstance(node, ast.ImportFrom):
            out.append((node.lineno, "." * node.level + (node.module or ""), [a.name for a in node.names]))
        elif isinstance(node, ast.Import):
            for a in node.names:
                out.append((node.lineno, a.name, []))
    return out


def test_legacy_llms_and_provider_deleted_and_test_hacks_removed():
    assert not (REPO_ROOT / "agent/llms.py").exists()
    assert not (REPO_ROOT / "agent/provider.py").exists()

    config_src = (REPO_ROOT / "agent/config.py").read_text(encoding="utf-8")
    assert "raise EnvironmentError" not in config_src

    gw_src = (REPO_ROOT / "agent/llm_gateway.py").read_text(encoding="utf-8")
    assert "urllib.request" not in gw_src
    assert "_KeyScopedLLM" not in gw_src

    reviewer_src = (REPO_ROOT / "agent/nodes/reviewer.py").read_text(encoding="utf-8")
    polisher_src = (REPO_ROOT / "agent/nodes/polisher.py").read_text(encoding="utf-8")
    interview_src = (REPO_ROOT / "agent/nodes/interview_prep.py").read_text(encoding="utf-8")
    assert "def _resolve_model_name" not in reviewer_src
    assert "def _extract_call_token_usage" not in polisher_src
    assert 'hasattr(_llms, "reviewer_model")' not in reviewer_src
    assert 'hasattr(_llms, "polisher_model")' not in polisher_src
    assert 'hasattr(_llms, "interview_prep_model")' not in interview_src

    for p in sorted((REPO_ROOT / "agent/nodes").glob("*.py")):
        for lineno, mod, names in _imports_in(p):
            assert "llms" not in mod and "llms" not in names, f"{p.name}:{lineno}"
            assert "provider" not in mod and "provider" not in names, f"{p.name}:{lineno}"

    app_src = (REPO_ROOT / "server/app.py").read_text(encoding="utf-8")
    assert "_groq_models_status" not in app_src


def test_config_and_gateway_import_without_keys_or_eager_providers():
    """Importing agent.config and agent.llm_gateway succeeds with empty env and no SDK loads."""
    clean_env = {
        k: v
        for k, v in os.environ.items()
        if k not in {"GROQ_API_KEY", "LLM_BASE_URL", "OPENAI_API_KEY", "ANTHROPIC_API_KEY"}
    }
    clean_env["LANGCHAIN_TRACING_V2"] = "false"
    script = (
        "import json, sys; "
        "import agent.config, agent.llm_gateway; "
        "banned = ('groq', 'openai', 'anthropic', 'langchain_groq', "
        "'langchain_openai', 'langchain_anthropic', 'httpx'); "
        "loaded = sorted(m for m in sys.modules if any(m == b or m.startswith(b + '.') for b in banned)); "
        "print(json.dumps(loaded))"
    )
    proc = subprocess.run(
        [sys.executable, "-c", script],
        cwd=str(REPO_ROOT),
        capture_output=True,
        text=True,
        check=True,
        env=clean_env,
    )
    assert proc.stdout.strip() == "[]"


def test_ensure_provider_configured_defers_missing_key_error(monkeypatch):
    monkeypatch.delenv("GROQ_API_KEY", raising=False)
    with pytest.raises(EnvironmentError, match="GROQ_API_KEY is not set"):
        ensure_provider_configured(provider="groq", base_url="", api_key="")
    # Custom base_url or openai-compatible skips key requirement
    ensure_provider_configured(provider="groq", base_url="http://localhost:11434/v1", api_key="")
    ensure_provider_configured(provider="openai-compatible", base_url="", api_key="")


# ---------------------------------------------------------------------------
# LLMGateway + FakeProviderAdapter + LiveProviderAdapter seam tests
# ---------------------------------------------------------------------------


def test_gateway_invoke_text_and_structured_telemetry():
    class _StubChat:
        model_name = "stub-model-v1"

        def invoke(self, _messages):
            return AIMessage(
                content="Sharpened summary.",
                response_metadata={
                    "token_usage": {
                        "prompt_tokens": 110,
                        "completion_tokens": 45,
                        "completion_tokens_details": {"reasoning_tokens": 12},
                    }
                },
            )

        def with_structured_output(self, _schema):
            class _S:
                def invoke(self, _msgs):
                    return ReviewOutput(score=91, feedback="Tight.", sections=["Summary"])
            return _S()

    adapter = FakeProviderAdapter(strict=_StubChat(), creative=_StubChat())
    # Profile aliasing: polisher -> creative, reviewer -> strict
    gw = LLMGateway(adapter=adapter)
    with use_gateway(gw):
        t_res = gw.invoke_text("polisher", [HumanMessage(content="hi")], label="polisher")
        assert isinstance(t_res, TextCallResult)
        assert t_res.text == "Sharpened summary."
        assert t_res.model == "stub-model-v1"
        assert t_res.tokens.to_dict() == {
            "prompt_tokens": 110,
            "completion_tokens": 45,
            "reasoning_tokens": 12,
        }

        s_res = gw.invoke_structured(
            "reviewer", ReviewOutput, [HumanMessage(content="grade")], fallback_profile="fast"
        )
        assert isinstance(s_res, StructuredCallResult)
        assert s_res.value.score == 91
        assert s_res.method == "direct"
        assert s_res.model == "stub-model-v1"
        assert s_res.fallback_used is False


def test_fake_provider_adapter_override_and_isolation():
    m1 = object()
    m2 = object()
    adapter = FakeProviderAdapter(strict=m1)
    assert adapter.get_model("reviewer") is m1
    assert adapter.get_fallback_model("fast") is None
    with adapter.override(strict=m2):
        assert adapter.get_model("strict") is m2
    assert adapter.get_model("strict") is m1


def test_live_provider_adapter_byo_key_lru_and_hashed_keys():
    from agent.llm_gateway import _hash_api_key

    built: list[tuple[str, str | None]] = []

    class _FakeBuiltModel:
        def __init__(self, model: str, api_key: str | None):
            self.model_name = model
            self.api_key = api_key

        def with_fallbacks(self, _fallbacks, exceptions_to_handle=()):
            return self

    def fake_factory(*, provider, model, temperature, reasoning_effort=None,
                     api_key=None, timeout_seconds=None, max_retries=None, base_url=None):
        built.append((model, api_key))
        return _FakeBuiltModel(model, api_key)

    adapter = LiveProviderAdapter(model_factory=fake_factory, max_cache_entries=2)
    gw = LLMGateway(adapter=adapter)

    with gw.key_override("gsk_key_one"):
        m1 = gw.get_model("strict")
        m1_again = gw.get_model("strict")
        assert m1 is m1_again
    count_after_first = len(built)
    assert count_after_first == 3  # primary + fallback + emergency

    with gw.key_override("gsk_key_two"):
        m2 = gw.get_model("strict")
        assert m2 is not m1
        assert all("gsk_key_one" not in str(k) and "gsk_key_two" not in str(k) for k in adapter._cache)
        assert any(k[0] == _hash_api_key("gsk_key_one") for k in adapter._cache)
        assert any(k[0] == _hash_api_key("gsk_key_two") for k in adapter._cache)

    with gw.key_override("gsk_key_three"):
        gw.get_model("strict")
        assert len(adapter._cache) <= 2
        assert all(
            raw not in str(k)
            for k in adapter._cache
            for raw in ("gsk_key_one", "gsk_key_two", "gsk_key_three")
        )
        assert not any(k[0] == _hash_api_key("gsk_key_one") for k in adapter._cache)
        assert any(k[0] == _hash_api_key("gsk_key_two") for k in adapter._cache)
        assert any(k[0] == _hash_api_key("gsk_key_three") for k in adapter._cache)
    assert gw.active_api_key() is None


def test_check_models_status_injectable_http_get():
    ok, msg = check_models_status(
        "k",
        provider="openai",
        base_url="",
        http_get=lambda _u, _h, _t: (200, {"data": [{"id": "gpt-4.1"}]}),
    )
    assert ok is True and "1 models" in msg

    ok_401, msg_401 = check_models_status(
        "k",
        provider="groq",
        base_url="",
        http_get=lambda _u, _h, _t: (401, None),
    )
    assert ok_401 is False and "HTTP 401" in msg_401


def test_live_provider_adapter_concurrent_lru_cache_and_hashed_keys():
    import hashlib
    import threading

    built: list[tuple[str, str | None]] = []
    built_lock = threading.Lock()

    class _FakeBuiltModel:
        def __init__(self, model: str, api_key: str | None):
            self.model_name = model
            self.api_key = api_key

        def with_fallbacks(self, _fallbacks, exceptions_to_handle=()):
            return self

    def fake_factory(*, provider, model, temperature, reasoning_effort=None,
                     api_key=None, timeout_seconds=None, max_retries=None, base_url=None):
        with built_lock:
            built.append((model, api_key))
        return _FakeBuiltModel(model, api_key)

    adapter = LiveProviderAdapter(model_factory=fake_factory, max_cache_entries=2)
    gw = LLMGateway(adapter=adapter)
    barrier = threading.Barrier(2, timeout=5.0)
    models_seen: dict[str, list] = {"gsk_key_one": [], "gsk_key_two": []}
    errors: list[BaseException] = []

    def _worker(key: str) -> None:
        try:
            with gw.key_override(key):
                for _ in range(3):
                    barrier.wait()
                    models_seen[key].append(gw.get_model("strict"))
        except BaseException as exc:
            errors.append(exc)

    t1 = threading.Thread(target=_worker, args=("gsk_key_one",))
    t2 = threading.Thread(target=_worker, args=("gsk_key_two",))
    t1.start()
    t2.start()
    t1.join(timeout=10)
    t2.join(timeout=10)

    assert errors == [], errors
    # Each key builds its 3-tier strict chain once and reuses it across rounds.
    assert len([b for b in built if b[1] == "gsk_key_one"]) == 3
    assert len([b for b in built if b[1] == "gsk_key_two"]) == 3
    assert len({id(m) for m in models_seen["gsk_key_one"]}) == 1
    assert len({id(m) for m in models_seen["gsk_key_two"]}) == 1
    assert models_seen["gsk_key_one"][0] is not models_seen["gsk_key_two"][0]

    # Raw API keys never appear in cache keys.
    h1 = hashlib.sha256(b"gsk_key_one").hexdigest()
    h2 = hashlib.sha256(b"gsk_key_two").hexdigest()
    h3 = hashlib.sha256(b"gsk_key_three").hexdigest()
    assert all("gsk_key_one" not in str(k) and "gsk_key_two" not in str(k) for k in adapter._cache)
    assert any(k[0] == h1 for k in adapter._cache)
    assert any(k[0] == h2 for k in adapter._cache)

    # Touch key_one so key_two is LRU; inserting key_three evicts key_two.
    with gw.key_override("gsk_key_one"):
        gw.get_model("strict")
    with gw.key_override("gsk_key_three"):
        gw.get_model("strict")
    assert len(adapter._cache) <= 2
    assert any(k[0] == h1 for k in adapter._cache)
    assert any(k[0] == h3 for k in adapter._cache)
    assert not any(k[0] == h2 for k in adapter._cache)
