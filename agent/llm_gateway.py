"""Deep LLM Gateway collapsing model construction, repair ladder, and telemetry.

Unifies the former ``agent/llms.py`` factory/proxy globals and ``agent/provider.py``
structured-output ladder + rate-limit/usage tracking into one lazily configured,
in-process gateway over a narrow ``ProviderAdapter`` seam:

- Zero import-time ``EnvironmentError`` or eager SDK/chain construction:
  ``agent.config`` and ``agent.llm_gateway`` import cleanly with no API keys
  configured; live credentials are checked when building a live model or running
  ``check_provider_health()``.
- No mutable module-global chain/cache dictionaries or ``isinstance``/``urlopen``
  test-detection hacks: runtime caches, BYO-key scoping, rate-limit tracking, and
  provider health checks live inside ``LiveProviderAdapter`` / ``LLMGateway``, and
  tests swap ``FakeProviderAdapter`` via ``use_gateway(...)``.
- Task-execution methods ``invoke_text`` and ``invoke_structured`` centralize
  timing, token breakdown extraction, resolved model identity, fallback flags,
  structured schema repair/salvage, and proactive TPM / Retry-After throttling.
"""
from __future__ import annotations

from collections import OrderedDict, deque
from contextlib import contextmanager
import contextvars
from dataclasses import dataclass
import hashlib
import importlib
import json
import logging
import os
import re
import threading
import time
from typing import Any, Callable, Generic, Iterator, Optional, Protocol, TypeVar
from urllib.parse import urlparse

from langchain_core.callbacks import BaseCallbackHandler
from langchain_core.messages import AIMessage, HumanMessage

from . import config as _cfg
from .helpers import _safe_print

logger = logging.getLogger(__name__)

T = TypeVar("T")

# --- Provider construction table -------------------------------------------
_PROVIDER_MODEL_IDS = {
    "groq": "groq",
    "gemini": "openai",
    "openai": "openai",
    "anthropic": "anthropic",
    "openrouter": "openai",
    "ollama": "openai",
    "lmstudio": "openai",
    "openai-compatible": "groq",
}
_PROVIDER_KEY_FIELDS = {
    "groq": "groq_api_key",
    "gemini": "openai_api_key",
    "openai": "openai_api_key",
    "anthropic": "anthropic_api_key",
    "openrouter": "openai_api_key",
    "ollama": "openai_api_key",
    "lmstudio": "openai_api_key",
    "openai-compatible": "groq_api_key",
}
_PROVIDER_TIMEOUT_FIELDS = {
    "groq": "request_timeout",
    "gemini": "request_timeout",
    "openai": "request_timeout",
    "anthropic": "default_request_timeout",
    "openrouter": "request_timeout",
    "ollama": "request_timeout",
    "lmstudio": "request_timeout",
    "openai-compatible": "request_timeout",
}
_PROVIDER_PACKAGES = {
    "groq": "langchain-groq",
    "gemini": "langchain-openai",
    "openai": "langchain-openai",
    "anthropic": "langchain-anthropic",
    "openrouter": "langchain-openai",
    "ollama": "langchain-openai",
    "lmstudio": "langchain-openai",
    "openai-compatible": "langchain-groq",
}

SUPPORTED_CLIENT_PROVIDERS: tuple[str, ...] = (
    "groq",
    "gemini",
    "openai",
    "anthropic",
    "openrouter",
    "ollama",
    "lmstudio",
)
CLOUD_CLIENT_PROVIDERS = frozenset({"groq", "gemini", "openai", "anthropic", "openrouter"})
LOCAL_CLIENT_PROVIDERS = frozenset({"ollama", "lmstudio"})
_CLOUD_PROVIDER_BASE_URLS: dict[str, str] = {
    "gemini": "https://generativelanguage.googleapis.com/v1beta/openai",
    "openrouter": "https://openrouter.ai/api/v1",
}
_LOCAL_PROVIDER_DEFAULT_URLS: dict[str, str] = {
    "ollama": "http://localhost:11434/v1",
    "lmstudio": "http://localhost:1234/v1",
}
_LOCAL_ALLOWED_HOSTS = frozenset({"localhost", "127.0.0.1", "::1"})
_MODEL_NAME_RE = re.compile(r"^[A-Za-z0-9._:/-]{1,128}$")
_CONTROL_CHAR_RE = re.compile(r"[\x00-\x1f\x7f]")


class ProviderValidationError(ValueError):
    """Raised when a client-supplied LLM provider override fails validation or SSRF rules."""

    def __init__(self, code: str, message: str) -> None:
        super().__init__(message)
        self.code = code
        self.message = message


@dataclass(frozen=True)
class ProviderOverride:
    """Scoped per-request LLM provider, API key, model, and validated endpoint."""

    provider: str | None = None
    api_key: str | None = None
    model: str | None = None
    base_url: str | None = None


def _validate_local_loopback_url(raw_url: str) -> str:
    candidate = raw_url.strip()
    if _CONTROL_CHAR_RE.search(candidate):
        raise ProviderValidationError(
            "LLM_BASE_URL_BLOCKED",
            "Local LLM endpoint URL contains invalid control characters.",
        )
    try:
        parsed = urlparse(candidate)
    except ValueError:
        raise ProviderValidationError(
            "LLM_BASE_URL_BLOCKED",
            "Local LLM endpoint URL could not be parsed.",
        ) from None
    if parsed.scheme not in {"http", "https"}:
        raise ProviderValidationError(
            "LLM_BASE_URL_BLOCKED",
            "Local LLM endpoint must use http:// or https://.",
        )
    if parsed.username or parsed.password:
        raise ProviderValidationError(
            "LLM_BASE_URL_BLOCKED",
            "Local LLM endpoint URL must not include embedded credentials.",
        )
    host = (parsed.hostname or "").strip().lower().strip("[]")
    if host not in _LOCAL_ALLOWED_HOSTS:
        raise ProviderValidationError(
            "LLM_BASE_URL_BLOCKED",
            "Local LLM endpoint must point to localhost or 127.0.0.1.",
        )
    try:
        port = parsed.port
    except ValueError:
        port = None
    if port is None or port < 1024 or port > 65535:
        raise ProviderValidationError(
            "LLM_BASE_URL_BLOCKED",
            "Local LLM endpoint must include a non-privileged port (1024 to 65535).",
        )
    if parsed.query or parsed.fragment:
        raise ProviderValidationError(
            "LLM_BASE_URL_BLOCKED",
            "Local LLM endpoint must not include query parameters or fragments.",
        )
    if ".." in parsed.path.split("/"):
        raise ProviderValidationError(
            "LLM_BASE_URL_BLOCKED",
            "Local LLM endpoint URL must not contain path traversal segments.",
        )
    path = parsed.path.rstrip("/")
    netloc_host = f"[{host}]" if ":" in host else host
    return f"{parsed.scheme}://{netloc_host}:{port}{path}"


def validate_client_provider_override(
    *,
    provider: str | None = None,
    api_key: str | None = None,
    model: str | None = None,
    base_url: str | None = None,
    allow_local: bool | None = None,
) -> ProviderOverride | None:
    """Validate per-request BYOK headers with strict server-side SSRF allowlisting."""
    clean_provider = (provider or "").strip().lower()
    raw_key = api_key or ""
    if _CONTROL_CHAR_RE.search(raw_key):
        raise ProviderValidationError(
            "INVALID_INPUT",
            "API key contains invalid control characters.",
        )
    clean_key = raw_key.strip()[:512]
    clean_model = (model or "").strip()
    clean_base = (base_url or "").strip()

    if clean_model and not _MODEL_NAME_RE.fullmatch(clean_model):
        raise ProviderValidationError(
            "INVALID_INPUT",
            "Requested model name contains unsupported characters or whitespace.",
        )

    if not clean_provider:
        if clean_base:
            raise ProviderValidationError(
                "LLM_BASE_URL_BLOCKED",
                "Custom base URLs are not allowed without a supported local provider.",
            )
        if not clean_key and not clean_model:
            return None
        return ProviderOverride(
            provider=None,
            api_key=clean_key or None,
            model=clean_model or None,
            base_url=None,
        )

    if clean_provider not in SUPPORTED_CLIENT_PROVIDERS:
        supported = ", ".join(SUPPORTED_CLIENT_PROVIDERS)
        raise ProviderValidationError(
            "INVALID_LLM_PROVIDER",
            f"Unsupported LLM provider '{clean_provider}'. Choose one of: {supported}.",
        )

    if clean_provider in CLOUD_CLIENT_PROVIDERS:
        if clean_base:
            raise ProviderValidationError(
                "LLM_BASE_URL_BLOCKED",
                "Custom base URLs are blocked for cloud providers. Use the built-in provider preset.",
            )
        return ProviderOverride(
            provider=clean_provider,
            api_key=clean_key or None,
            model=clean_model or None,
            base_url=_CLOUD_PROVIDER_BASE_URLS.get(clean_provider),
        )

    local_ok = _cfg.local_llm_providers_allowed() if allow_local is None else bool(allow_local)
    if not local_ok:
        raise ProviderValidationError(
            "LLM_BASE_URL_BLOCKED",
            "Local LLM providers (Ollama, LM Studio) are disabled on this hosted server.",
        )
    resolved_base = (
        _validate_local_loopback_url(clean_base)
        if clean_base
        else _LOCAL_PROVIDER_DEFAULT_URLS[clean_provider]
    )
    return ProviderOverride(
        provider=clean_provider,
        api_key=clean_key or None,
        model=clean_model or None,
        base_url=resolved_base,
    )


# ---------------------------------------------------------------------------
# Typed invocation & telemetry results
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class TokenBreakdown:
    """Normalized prompt/completion/reasoning token counts for a single call."""

    prompt_tokens: int = 0
    completion_tokens: int = 0
    reasoning_tokens: int = 0

    def to_dict(self) -> dict[str, int]:
        return {
            "prompt_tokens": self.prompt_tokens,
            "completion_tokens": self.completion_tokens,
            "reasoning_tokens": self.reasoning_tokens,
        }


@dataclass
class TextCallResult:
    """Result and telemetry returned by ``LLMGateway.invoke_text``."""

    text: str
    raw: Any
    model: str
    latency_s: float
    tokens: TokenBreakdown


@dataclass
class StructuredCallResult(Generic[T]):
    """Result and telemetry returned by ``LLMGateway.invoke_structured``."""

    value: T
    method: str
    model: str
    fallback_used: bool
    latency_s: float


def extract_call_token_usage(answer: Any) -> dict[str, int]:
    """Extract prompt, completion, and reasoning token counts from an AIMessage."""
    resp_meta = getattr(answer, "response_metadata", None) or {}
    tu = resp_meta.get("token_usage") if isinstance(resp_meta, dict) else None
    usage_meta = getattr(answer, "usage_metadata", None) or {}

    prompt_tok = 0
    comp_tok = 0
    reas_tok = 0

    if isinstance(tu, dict):
        prompt_tok = int(tu.get("prompt_tokens", 0) or 0)
        comp_tok = int(tu.get("completion_tokens", 0) or 0)
        details = tu.get("completion_tokens_details")
        if isinstance(details, dict):
            reas_tok = int(details.get("reasoning_tokens", 0) or 0)

    if isinstance(usage_meta, dict):
        if not prompt_tok:
            prompt_tok = int(usage_meta.get("input_tokens", 0) or 0)
        if not comp_tok:
            comp_tok = int(usage_meta.get("output_tokens", 0) or 0)
        if not reas_tok:
            out_details = usage_meta.get("output_token_details")
            if isinstance(out_details, dict):
                reas_tok = int(
                    out_details.get("reasoning", out_details.get("reasoning_tokens", 0)) or 0
                )

    return {
        "prompt_tokens": prompt_tok,
        "completion_tokens": comp_tok,
        "reasoning_tokens": reas_tok,
    }


def resolve_model_name(chain: Any, *, default: str = "") -> str:
    """Resolve the underlying model identifier from a chat model / fallback chain."""
    cur = chain
    seen: set[int] = set()
    while cur is not None and id(cur) not in seen:
        seen.add(id(cur))
        name = getattr(cur, "model_name", None) or getattr(cur, "model", None)
        if isinstance(name, str) and name.strip():
            return name.strip()
        if hasattr(cur, "runnable"):
            cur = cur.runnable
        elif hasattr(cur, "first"):
            cur = cur.first
        elif hasattr(cur, "bound"):
            cur = cur.bound
        else:
            break
    return default


# ---------------------------------------------------------------------------
# Deferred provider configuration & model kwargs builders
# ---------------------------------------------------------------------------


def _is_keyless_endpoint(provider: str, base_url: str) -> bool:
    """True when ``provider`` + ``base_url`` legitimately requires no API key."""
    if provider in LOCAL_CLIENT_PROVIDERS or provider == "openai-compatible":
        return True
    return bool(base_url) and base_url != _CLOUD_PROVIDER_BASE_URLS.get(provider, "")


def ensure_provider_configured(
    *,
    provider: str | None = None,
    base_url: str | None = None,
    api_key: str | None = None,
) -> None:
    """Validate credentials lazily at live model creation time rather than import time."""
    active_provider = _cfg.LLM_PROVIDER if provider is None else provider
    active_base = _cfg.LLM_BASE_URL if base_url is None else base_url
    active_key = api_key if api_key is not None else os.environ.get("GROQ_API_KEY", "")
    if _is_keyless_endpoint(active_provider, active_base):
        return
    if not str(active_key or "").strip():
        if (
            provider is not None
            and api_key is not None
            and (active_provider != "groq" or bool(os.environ.get("GROQ_API_KEY", "").strip()))
        ):
            raise EnvironmentError(
                f"API key is required for {active_provider}. "
                f"Enter your {active_provider} API key in Settings."
            )
        if _cfg.is_hosted_byok_mode():
            raise EnvironmentError(
                "Add your API key in Settings (free Groq or Gemini keys work) to run Canto."
            )
        raise EnvironmentError(
            "GROQ_API_KEY is not set. "
            "Please set it in your .env file or as an environment variable.\n"
            "Get a free key at: https://console.groq.com/keys\n"
            "(Or set LLM_BASE_URL to an OpenAI-compatible endpoint that needs no key,"
            " e.g. a local Ollama/LM Studio server.)"
        )


def _provider_kwargs(
    provider: str,
    model: str,
    temperature: float,
    *,
    reasoning_effort: str | None = None,
    api_key: str | None = None,
    timeout_seconds: float | None = None,
    max_retries: int | None = None,
    base_url: str | None = None,
    max_tokens: int | None = None,
) -> dict:
    """Single construction-point kwargs builder, per provider."""
    raw_base = _cfg.LLM_BASE_URL if base_url is None else base_url
    active_base_url = raw_base or _CLOUD_PROVIDER_BASE_URLS.get(provider, "") or _LOCAL_PROVIDER_DEFAULT_URLS.get(provider, "")
    active_timeout = _cfg.LLM_TIMEOUT_SECONDS if timeout_seconds is None else float(timeout_seconds)
    active_max_tokens = _cfg.LLM_MAX_TOKENS if max_tokens is None else int(max_tokens)

    kwargs = dict(
        model=model,
        temperature=temperature,
        max_retries=2 if max_retries is None else max_retries,
    )
    kwargs[_PROVIDER_TIMEOUT_FIELDS[provider]] = active_timeout
    if reasoning_effort and provider == "groq" and not active_base_url:
        kwargs["reasoning_effort"] = reasoning_effort
    if provider == "anthropic":
        kwargs["max_tokens"] = active_max_tokens
    if active_base_url:
        kwargs["base_url"] = active_base_url
    effective_key = api_key or (provider if provider in LOCAL_CLIENT_PROVIDERS else "")
    if effective_key:
        kwargs[_PROVIDER_KEY_FIELDS[provider]] = effective_key
    return kwargs


_RETRYABLE_CACHE: dict[str, tuple] = {}


def _retryable_exceptions(provider: str) -> tuple:
    """Per-provider retryable SDK exception tuple (imported lazily)."""
    if provider in {"openai", "gemini", "openrouter", "ollama", "lmstudio"}:
        cache_key = "openai"
    elif provider == "anthropic":
        cache_key = "anthropic"
    else:
        cache_key = "groq"
    cached = _RETRYABLE_CACHE.get(cache_key)
    if cached is not None:
        return cached
    if cache_key == "openai":
        try:
            from openai import APIConnectionError, APITimeoutError, InternalServerError, RateLimitError
            res = (RateLimitError, InternalServerError, APIConnectionError, APITimeoutError)
            _RETRYABLE_CACHE[cache_key] = res
            return res
        except ImportError:
            pass
    elif cache_key == "anthropic":
        try:
            from anthropic import APIConnectionError, APITimeoutError, InternalServerError, RateLimitError
            res = (RateLimitError, InternalServerError, APIConnectionError, APITimeoutError)
            _RETRYABLE_CACHE[cache_key] = res
            return res
        except ImportError:
            pass
    try:
        from groq import APIConnectionError, APITimeoutError, InternalServerError, RateLimitError
        res = (RateLimitError, InternalServerError, APIConnectionError, APITimeoutError)
    except ImportError:
        res = (Exception,)
    _RETRYABLE_CACHE[cache_key] = res
    return res


def _hash_api_key(key: str | None) -> str:
    """Return a SHA-256 hex digest for cache/bucket scoping without storing raw keys."""
    if not key:
        return ""
    return hashlib.sha256(key.encode("utf-8")).hexdigest()


def _extract_model_api_key(chat_model) -> str:
    """Extract the configured API key string from a chat model (falling back to GROQ_API_KEY)."""
    key = ""
    for attr in ("groq_api_key", "openai_api_key", "anthropic_api_key", "api_key"):
        val = getattr(chat_model, attr, None)
        if val is not None:
            key = val.get_secret_value() if hasattr(val, "get_secret_value") else str(val)
            if key:
                break
    if not key:
        key = os.environ.get("GROQ_API_KEY", "")
    return key.strip()


def _is_real_api_key_for_limiter(chat_model) -> bool:
    """Enable TPM limiter on real Groq keys or PROACTIVE_TPM_LIMITER=1, zero sleep on non-Groq or gsk_test_*."""
    if os.environ.get("PROACTIVE_TPM_LIMITER", "").strip().lower() in {"1", "true", "yes", "on"}:
        return True
    if type(chat_model).__name__ != "ChatGroq":
        return False
    if getattr(chat_model, "groq_api_base", None):
        return False
    k = _extract_model_api_key(chat_model)
    if not k or k.startswith("gsk_test") or k.lower() in {"dummy", "test", "fake"}:
        return False
    return True


def instrument_rate_limit_hooks(chat_model, *, token_limiter=None, gateway=None):
    """Attach HTTP 429 response counting, retry-backoff timing, and proactive
    TPM / Retry-After transport throttling to a constructed chat model."""
    import httpx as _httpx

    sdk_client = (
        getattr(getattr(chat_model, "client", None), "_client", None)
        or getattr(chat_model, "_client", None)
    )
    if sdk_client is None:
        return chat_model

    active_limiter = token_limiter
    if active_limiter is None and _is_real_api_key_for_limiter(chat_model):
        active_limiter = GLOBAL_TOKEN_LIMITER

    def _rec_429() -> None:
        if gateway is not None:
            gateway._record_429(1)
        else:
            record_rate_limit_429(1)

    def _rec_backoff(sec: float) -> None:
        if gateway is not None:
            gateway._record_backoff(sec)
        else:
            record_retry_backoff(sec)

    try:
        http_client = getattr(sdk_client, "_client", None)
        if not getattr(sdk_client, "_rl_instrumented", False):
            hooks = getattr(http_client, "event_hooks", None)
            if isinstance(hooks, dict):
                resp_hooks = hooks.setdefault("response", [])

                def _on_response(response) -> None:
                    if getattr(response, "status_code", None) == 429:
                        _rec_429()

                resp_hooks.append(_on_response)

            orig_sleep = getattr(sdk_client, "_sleep_for_retry", None)
            if callable(orig_sleep):
                def _tracked_sleep(*args, **kwargs):
                    t0 = time.perf_counter()
                    try:
                        return orig_sleep(*args, **kwargs)
                    finally:
                        _rec_backoff(time.perf_counter() - t0)

                sdk_client._sleep_for_retry = _tracked_sleep

            sdk_client._rl_instrumented = True

        if (
            active_limiter is not None
            and http_client is not None
            and hasattr(http_client, "_transport")
            and not getattr(http_client._transport, "_tpm_wrapped", False)
        ):
            inner_transport = http_client._transport
            default_model = (
                getattr(chat_model, "model_name", None)
                or getattr(chat_model, "model", None)
                or "default"
            )
            key_scope = _hash_api_key(_extract_model_api_key(chat_model))[:16]

            class _RateLimitedTransport(_httpx.BaseTransport):
                _tpm_wrapped = True

                def __init__(self, inner: _httpx.BaseTransport, limiter) -> None:
                    self._inner = inner
                    self._limiter = limiter

                def handle_request(self, request: _httpx.Request) -> _httpx.Response:
                    raw_bytes = request.content or b""
                    model_id = str(default_model)
                    is_stream = False
                    effort = ""
                    if raw_bytes:
                        try:
                            payload = json.loads(raw_bytes)
                            if isinstance(payload, dict):
                                model_id = str(payload.get("model") or model_id)
                                is_stream = bool(payload.get("stream"))
                                effort = str(payload.get("reasoning_effort") or "").strip().lower()
                        except Exception:
                            pass
                    bucket_key = f"{key_scope}:{model_id}" if key_scope else model_id
                    base_budget = int(getattr(self._limiter, "tpm_budget", 7000) or 7000)
                    is_heavy_reasoning = ("120b" in model_id.lower() or "qwen3" in model_id.lower()) and effort != "low"
                    comp_reserve = min(1200 if is_heavy_reasoning else 450, max(350, base_budget // 4))
                    est_tokens = max(250, len(raw_bytes) // 4 + comp_reserve)
                    res_id = self._limiter.acquire(bucket_key, est_tokens)
                    released = False
                    try:
                        resp = self._inner.handle_request(request)
                        actual_tok = None
                        if not is_stream and 200 <= resp.status_code < 300:
                            try:
                                body_bytes = resp.read()
                                data = json.loads(body_bytes)
                                if isinstance(data, dict):
                                    usage = data.get("usage")
                                    if isinstance(usage, dict):
                                        actual_tok = int(usage.get("total_tokens") or 0) or None
                            except Exception:
                                actual_tok = None
                        self._limiter.release(
                            bucket_key,
                            res_id,
                            status_code=resp.status_code,
                            headers=resp.headers,
                            actual_tokens=actual_tok,
                        )
                        released = True
                        return resp
                    finally:
                        if not released:
                            self._limiter.release(
                                bucket_key, res_id, status_code=599, headers={}, actual_tokens=0
                            )

                def close(self) -> None:
                    self._inner.close()

            http_client._transport = _RateLimitedTransport(inner_transport, active_limiter)
    except Exception:
        pass
    return chat_model


def _build_chat_model(
    provider: str,
    model: str,
    temperature: float,
    *,
    reasoning_effort: str | None = None,
    api_key: str | None = None,
    timeout_seconds: float | None = None,
    max_retries: int | None = None,
    base_url: str | None = None,
    token_limiter=None,
    init_fn=None,
):
    """Build one chat model via ``init_chat_model`` with actionable missing-package errors."""
    ensure_provider_configured(provider=provider, base_url=base_url, api_key=api_key)
    try:
        if init_fn is None:
            from langchain.chat_models import init_chat_model as init_fn
        kwargs = _provider_kwargs(
            provider,
            model,
            temperature,
            reasoning_effort=reasoning_effort,
            api_key=api_key,
            timeout_seconds=timeout_seconds,
            max_retries=max_retries,
            base_url=base_url,
        )
        model_name = kwargs.pop("model")
        model_obj = init_fn(model_name, model_provider=_PROVIDER_MODEL_IDS[provider], **kwargs)
        return instrument_rate_limit_hooks(model_obj, token_limiter=token_limiter)
    except ImportError as exc:
        package = _PROVIDER_PACKAGES[provider]
        raise RuntimeError(
            f"LLM_PROVIDER={provider} needs the {package} package - "
            f"pip install {package} ({exc})"
        ) from exc


# ---------------------------------------------------------------------------
# Health & model-catalog status checks
# ---------------------------------------------------------------------------


def _catalog_gap_warning(ids: list[str]) -> str | None:
    """Soft warning listing every configured tier absent from the live catalog."""
    if not ids:
        return None
    missing = [
        f"{label} '{model}' (set {env_name})"
        for label, env_name, model in (
            ("primary", "PRIMARY_MODEL", _cfg._PRIMARY_MODEL),
            ("fallback", "FALLBACK_MODEL", _cfg._FALLBACK_MODEL),
            ("emergency", "EMERGENCY_MODEL", _cfg._EMERGENCY_MODEL),
        )
        if model not in ids
    ]
    if not missing:
        return None
    return (
        f"API reachable ({len(ids)} models), but missing from this account's "
        f"catalog: {', '.join(missing)}. Update the *_MODEL overrides in .env "
        f"to models the account can access."
    )


def _models_endpoint(provider: str | None = None, *, base_url: str | None = None) -> tuple[str, bool]:
    """Return ``(models_url, is_groq_catalog)`` for ``provider`` / ``base_url``."""
    active_provider = _cfg.LLM_PROVIDER if provider is None else provider
    active_base = _cfg.LLM_BASE_URL if base_url is None else base_url
    if active_base:
        return active_base.rstrip("/") + "/models", False
    if active_provider in _CLOUD_PROVIDER_BASE_URLS:
        return _CLOUD_PROVIDER_BASE_URLS[active_provider].rstrip("/") + "/models", False
    if active_provider in _LOCAL_PROVIDER_DEFAULT_URLS:
        return _LOCAL_PROVIDER_DEFAULT_URLS[active_provider].rstrip("/") + "/models", False
    if active_provider == "openai":
        return "https://api.openai.com/v1/models", False
    if active_provider == "anthropic":
        return "https://api.anthropic.com/v1/models", False
    return "https://api.groq.com/openai/v1/models", True


def _models_headers(provider: str, key: str) -> dict[str, str]:
    """Build auth headers for the configured provider's /models endpoint."""
    if provider == "anthropic":
        headers = {
            "User-Agent": "JobApplicationOptimizer/1.0",
            "anthropic-version": "2023-06-01",
        }
        if key:
            headers["x-api-key"] = key
        return headers
    headers = {"User-Agent": "JobApplicationOptimizer/1.0"}
    if key:
        headers["Authorization"] = f"Bearer {key}"
    return headers


def _provider_package_ok(provider: str) -> tuple[bool, str]:
    """Check whether ``provider``'s langchain integration package is importable."""
    try:
        importlib.import_module(_PROVIDER_PACKAGES[provider].replace("-", "_"))
        return True, ""
    except ImportError as exc:
        package = _PROVIDER_PACKAGES[provider]
        return False, (
            f"LLM_PROVIDER={provider} needs the {package} package - "
            f"pip install {package} ({exc})."
        )


def _run_models_status_check(
    key: str,
    timeout_seconds: float = 8.0,
    *,
    provider: str | None = None,
    base_url: str | None = None,
    model: str | None = None,
    http_get: Optional[Callable[[str, dict[str, str], float], Any]] = None,
) -> tuple[bool, str]:
    """One cheap GET <provider>/models status probe with explicit ``http_get`` seam."""
    active_provider = _cfg.LLM_PROVIDER if provider is None else provider
    url, is_groq = _models_endpoint(active_provider, base_url=base_url)
    key_label = "GROQ_API_KEY" if active_provider == "groq" else "API key"
    provider_label = {
        "groq": "the Groq API",
        "gemini": "the Google Gemini API",
        "openai": "the OpenAI API",
        "anthropic": "the Anthropic API",
        "openrouter": "OpenRouter",
        "ollama": "local Ollama",
        "lmstudio": "local LM Studio",
        "openai-compatible": "the provider",
    }.get(active_provider, "the provider")

    def _finish(ok: bool, ids: list[int | str] | None, status: int | None,
                err: str | None) -> tuple[bool, str]:
        if ids is not None:
            if is_groq and not model:
                gap = _catalog_gap_warning(ids)
                if gap:
                    return True, gap
            if model and ids and model not in ids:
                return True, f"API reachable ({len(ids)} models), though '{model}' was not listed in the catalog."
            return True, f"API reachable ({len(ids)} models)."
        if err is not None:
            return False, (
                f"Could not reach {provider_label} ({err}) - check connectivity. "
                "Nothing was spent (models list call, zero generation tokens)."
            )
        if status in (401, 403):
            return False, f"{key_label} rejected by the API (HTTP {status}) - check the key."
        if status == 429:
            return True, "API rate-limited (HTTP 429) - the key is valid; free-tier quota resets shortly."
        return True, f"API reachable but returned HTTP {status} - key looks valid."

    headers = _models_headers(active_provider, key)
    try:
        if http_get is not None:
            raw = http_get(url, headers, timeout_seconds)
            if isinstance(raw, tuple):
                status_code, payload = raw
            else:
                status_code = int(getattr(raw, "status_code", 0))
                payload = raw.json() if status_code == 200 else None
        else:
            import httpx
            with httpx.Client(timeout=timeout_seconds, follow_redirects=False) as client:
                resp = client.get(url, headers=headers)
                status_code = int(resp.status_code)
                payload = resp.json() if status_code == 200 else None

        if status_code == 200:
            ids = [m.get("id", "") for m in (payload or {}).get("data", [])]
            return _finish(True, ids, None, None)
        return _finish(False, None, status_code, None)
    except Exception as exc:
        code = getattr(exc, "code", None)
        if isinstance(code, int):
            if code in (401, 403):
                return _finish(False, None, code, None)
            if code == 429:
                return _finish(True, None, code, None)
            return _finish(True, None, code, None)
        return _finish(False, None, None, str(exc))


# ---------------------------------------------------------------------------
# Structured-output repair ladder
# ---------------------------------------------------------------------------


def extract_failed_generation(exc: BaseException) -> str | None:
    """Best-effort extraction of the model's prose answer from a structured-output failure."""
    candidates: list = []
    body = getattr(exc, "body", None)
    if isinstance(body, dict):
        err = body.get("error")
        if isinstance(err, dict):
            candidates.append(err.get("failed_generation"))
        candidates.append(body.get("failed_generation"))
    if not any(isinstance(c, str) and c.strip() for c in candidates):
        try:
            resp = getattr(exc, "response", None)
            payload = resp.json() if resp is not None else None
            err = payload.get("error") if isinstance(payload, dict) else None
            if isinstance(err, dict):
                candidates.append(err.get("failed_generation"))
        except Exception:
            pass
    if not any(isinstance(c, str) and c.strip() for c in candidates):
        m = re.search(
            r"failed_generation[\"']?\s*:?\s*'(.+?)'\s*\}\}",
            str(exc) or "",
            re.DOTALL,
        )
        if m:
            raw = m.group(1)
            raw = re.sub(r"\\u([0-9a-fA-F]{4})", lambda x: chr(int(x.group(1), 16)), raw)
            raw = raw.replace("\\n", "\n").replace("\\'", "'").replace('\\"', '"')
            candidates.append(raw)
    for candidate in candidates:
        if isinstance(candidate, str) and candidate.strip():
            return candidate
    return None


_JSON_FENCE_RE = re.compile(r"```(?:json)?[ \t]*\n?([\s\S]*?)```", re.IGNORECASE)


def _first_json_span(text: str) -> str | None:
    """First complete ``{...}`` or ``[...]`` in ``text``, ignoring braces in strings."""
    starts = [index for index in (text.find("{"), text.find("[")) if index >= 0]
    if not starts:
        return None
    start = min(starts)
    stack: list[str] = []
    in_string = False
    escaped = False
    for index in range(start, len(text)):
        char = text[index]
        if escaped:
            escaped = False
        elif in_string:
            if char == "\\":
                escaped = True
            elif char == '"':
                in_string = False
        elif char == '"':
            in_string = True
        elif char in "{[":
            stack.append("}" if char == "{" else "]")
        elif char in "}]":
            if not stack or stack.pop() != char:
                return None
            if not stack:
                return text[start:index + 1]
    return None


def _json_candidates(text: str) -> list[str]:
    """Candidate JSON strings from prose: full text, fenced blocks, then bracket span."""
    trimmed = (text or "").strip()
    if not trimmed:
        return []
    candidates = [trimmed]
    candidates.extend(match.group(1).strip() for match in _JSON_FENCE_RE.finditer(trimmed))
    span = _first_json_span(trimmed)
    if span is not None:
        candidates.append(span.strip())
    return candidates


def extract_structured_candidate(schema, text: str):
    """First candidate that parses as JSON and validates against ``schema``."""
    for candidate in _json_candidates(text):
        try:
            data = json.loads(candidate)
        except ValueError:
            continue
        if not isinstance(data, dict):
            continue
        try:
            if hasattr(schema, "model_validate"):
                return schema.model_validate(data)
            return schema(**data)
        except Exception:
            continue
    return None


_SCHEMA_REFUSED_MARKERS = (
    "tool choice is required",
    "tool_use_failed",
    "failed to call a function",
    "tool calling is not supported",
    "tool use is not supported",
    "function calling is not supported",
)


def _is_schema_refused(exc: BaseException) -> bool:
    body = getattr(exc, "body", None)
    if isinstance(body, dict):
        err = body.get("error")
        if isinstance(err, dict) and str(err.get("code") or "").strip().lower() == "tool_use_failed":
            return True
    try:
        resp = getattr(exc, "response", None)
        payload = resp.json() if resp is not None else None
        err = payload.get("error") if isinstance(payload, dict) else None
        if isinstance(err, dict) and str(err.get("code") or "").strip().lower() == "tool_use_failed":
            return True
    except Exception:
        pass
    text = str(exc or "").lower()
    return any(marker in text for marker in _SCHEMA_REFUSED_MARKERS)


def _is_timeout_error(exc: BaseException) -> bool:
    if isinstance(exc, TimeoutError):
        return True
    name = type(exc).__name__.lower()
    msg = str(exc or "").lower()
    return "timeout" in name or "timed out" in msg or "timeout" in msg


def _json_schema_messages(messages: list, schema) -> list:
    spec = json.dumps(schema.model_json_schema())
    return list(messages) + [HumanMessage(content=(
        "Respond with ONLY a JSON object that matches this JSON schema -"
        " no prose, no markdown fence:\n" + spec))]


def _message_text(answer) -> str:
    content = getattr(answer, "content", answer)
    if isinstance(content, str):
        return content
    if isinstance(content, list):
        return "".join(
            block.get("text", "") if isinstance(block, dict) else str(block)
            for block in content
        )
    return str(content)


class _JsonSchemaAnswerFailed(Exception):
    """Carry failed prompt-schema output inside ``failed_generation`` for salvage."""

    def __init__(self, answer: str):
        super().__init__("json-schema answer failed to parse/validate: " + (answer or "")[:160])
        self.body = {"error": {"failed_generation": answer or ""}}


def _repair_messages(messages: list, schema_name: str, answer: str) -> list:
    return list(messages) + [
        AIMessage(content=answer),
        HumanMessage(content=(
            "Your previous response could not be parsed as the required"
            f" structured output ({schema_name} tool call). Respond again:"
            " call the tool EXACTLY once with arguments matching the"
            " required schema. Do not write prose outside the tool call.")),
    ]


def invoke_structured_with_repair(
    llm,
    schema,
    messages,
    *,
    salvage=None,
    label: str = "",
    fallback_llm=None,
):
    """Run one structured-output call through extract -> repair/prompt-schema -> salvage."""
    schema_name = getattr(schema, "__name__", None) or str(schema)
    try:
        return llm.with_structured_output(schema).invoke(messages), "direct"
    except Exception as exc:
        _safe_print(f"   [Warning] [{label or 'provider'}] structured"
                    f" attempt 1/2 failed: {type(exc).__name__}")
        answer = extract_failed_generation(exc)
        if answer:
            extracted = extract_structured_candidate(schema, answer)
            if extracted is not None:
                _safe_print(f"-> [{label or 'provider'}] recovered the"
                            " structured result from the failed generation"
                            " (extract; no repair call needed)")
                return extracted, "extract"

        exc2: Exception
        if _is_schema_refused(exc):
            prompt_msgs = _json_schema_messages(messages, schema)
            use_fallback = fallback_llm is not None and fallback_llm is not llm
            try:
                fresh = _message_text(llm.invoke(prompt_msgs))
                result = extract_structured_candidate(schema, fresh)
                if result is not None:
                    _safe_print(f"-> [{label or 'provider'}] recovered on"
                                " attempt 2/2 (prompt schema; same model)")
                    return result, "json_schema"
                exc2 = _JsonSchemaAnswerFailed(fresh)
            except Exception as e2:
                exc2 = e2
            if use_fallback:
                try:
                    fresh_fb = _message_text(fallback_llm.invoke(prompt_msgs))
                    result_fb = extract_structured_candidate(schema, fresh_fb)
                    if result_fb is not None:
                        _safe_print(f"-> [{label or 'provider'}] recovered on"
                                    " fallback (prompt schema)")
                        return result_fb, "json_schema_fallback"
                    exc2 = _JsonSchemaAnswerFailed(fresh_fb)
                except Exception as e3:
                    exc2 = e3
        elif fallback_llm is not None and _is_timeout_error(exc):
            try:
                result = fallback_llm.with_structured_output(schema).invoke(messages)
                _safe_print(f"-> [{label or 'provider'}] recovered on attempt 2/2 (fast fallback)")
                return result, "fast_fallback"
            except Exception as e2:
                exc2 = e2
        else:
            second = _repair_messages(messages, schema_name, answer) if answer else messages
            mode = "repair" if answer else "retry"
            try:
                result = llm.with_structured_output(schema).invoke(second)
                _safe_print(f"-> [{label or 'provider'}] recovered on attempt 2/2"
                            f" ({'schema repair' if answer else 'retry'})")
                return result, mode
            except Exception as e2:
                exc2 = e2

        _safe_print(f"   [Warning] [{label or 'provider'}] structured"
                    f" attempt 2/2 failed: {type(exc2).__name__}")
        if salvage is not None:
            salvaged = salvage(exc2)
            if salvaged is not None:
                _safe_print(f"-> [{label or 'provider'}] salvaged a result"
                            " from the failed generation")
                return salvaged, "salvage"
        raise exc2


# ---------------------------------------------------------------------------
# Token usage, rate-limit tracking, and proactive TPM limiting
# ---------------------------------------------------------------------------


class TokenUsageTracker(BaseCallbackHandler):
    """Thread-safe per-task token accounting across LangGraph node calls."""

    _TASK_ALIASES = {
        "ats_check": "ats-semantic",
        "cover_letter": "cover-letter",
        "interview_prep": "interview-prep",
    }

    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._prompt = 0
        self._completion = 0
        self._calls = 0
        self._tasks: dict[str, dict[str, int]] = {}
        self._run_task: dict = {}

    def on_chat_model_start(self, serialized, messages, *, run_id=None,
                            parent_run_id=None, metadata=None, tags=None,
                            **kwargs) -> None:
        self._capture(run_id, metadata)

    def on_llm_start(self, serialized, prompts, *, run_id=None,
                     parent_run_id=None, metadata=None, tags=None,
                     **kwargs) -> None:
        self._capture(run_id, metadata)

    def _capture(self, run_id, metadata) -> None:
        if run_id is None:
            return
        node = metadata.get("langgraph_node") if isinstance(metadata, dict) else None
        name = str(node) if node else "unknown"
        with self._lock:
            self._run_task[run_id] = self._TASK_ALIASES.get(name, name)

    def on_llm_end(self, response, *, run_id=None, parent_run_id=None, **kwargs) -> None:
        usage = None
        llm_output = getattr(response, "llm_output", None)
        if isinstance(llm_output, dict):
            usage = llm_output.get("token_usage")
        if not usage:
            try:
                usage = response.generations[0][0].message.usage_metadata
            except (AttributeError, IndexError, TypeError):
                usage = None
        if not isinstance(usage, dict):
            if run_id is not None:
                with self._lock:
                    self._run_task.pop(run_id, None)
            return
        prompt = int(usage.get("prompt_tokens", usage.get("input_tokens", 0)) or 0)
        completion = int(usage.get("completion_tokens", usage.get("output_tokens", 0)) or 0)
        with self._lock:
            self._prompt += prompt
            self._completion += completion
            self._calls += 1
            task = self._run_task.pop(run_id, None) if run_id is not None else None
            bucket = self._tasks.setdefault(task or "unknown", {
                "prompt_tokens": 0, "completion_tokens": 0,
                "total_tokens": 0, "llm_calls": 0,
            })
            bucket["prompt_tokens"] += prompt
            bucket["completion_tokens"] += completion
            bucket["total_tokens"] += prompt + completion
            bucket["llm_calls"] += 1

    def on_llm_error(self, error, *, run_id=None, parent_run_id=None, **kwargs) -> None:
        if run_id is None:
            return
        with self._lock:
            self._run_task.pop(run_id, None)

    def totals(self) -> dict:
        with self._lock:
            return {
                "prompt_tokens": self._prompt,
                "completion_tokens": self._completion,
                "total_tokens": self._prompt + self._completion,
                "llm_calls": self._calls,
            }

    def task_totals(self) -> dict:
        with self._lock:
            return {task: dict(stats) for task, stats in sorted(self._tasks.items())}


class RateLimitTracker(BaseCallbackHandler):
    """Per-run HTTP 429 count + retry-backoff time tracker scoped to a gateway."""

    def __init__(self, *, gateway: "LLMGateway | None" = None) -> None:
        self._lock = threading.Lock()
        self._gateway = gateway
        self._count_429 = 0
        self._backoff_seconds = 0.0
        self._root_run_ids: set[str] = set()

    def _gw(self) -> "LLMGateway":
        return self._gateway or default_gateway()

    def __enter__(self) -> "RateLimitTracker":
        self._gw()._push_rl_tracker(self)
        return self

    def __exit__(self, exc_type, exc, tb) -> bool:
        self._gw()._pop_rl_tracker(self)
        return False

    def add_429(self, count: int = 1) -> None:
        with self._lock:
            self._count_429 += int(count)
            rids = tuple(self._root_run_ids)
        for rid in rids:
            self._stamp_tracer_metadata(rid)

    def add_backoff(self, seconds: float) -> None:
        with self._lock:
            self._backoff_seconds += float(seconds)
            rids = tuple(self._root_run_ids)
        for rid in rids:
            self._stamp_tracer_metadata(rid)

    def totals(self) -> dict[str, int | float]:
        with self._lock:
            return {
                "rate_limit_429_count": self._count_429,
                "retry_backoff_seconds": round(self._backoff_seconds, 3),
            }

    def _stamp_tracer_metadata(self, run_id_str: str) -> None:
        try:
            from . import tracing as _tracing
            stats = self.totals()
            for cb in (_tracing.TRACE_CALLBACKS or ()):
                run_map = getattr(cb, "run_map", None)
                if isinstance(run_map, dict):
                    run_obj = run_map.get(run_id_str)
                    if run_obj is not None:
                        extra = getattr(run_obj, "extra", None)
                        if isinstance(extra, dict):
                            meta = extra.setdefault("metadata", {})
                            if isinstance(meta, dict):
                                meta.update(stats)
        except Exception:
            pass

    def on_chain_start(self, serialized, inputs, *, run_id=None,
                       parent_run_id=None, **kwargs) -> None:
        if parent_run_id is None and run_id is not None:
            rid = str(run_id)
            with self._lock:
                self._root_run_ids.add(rid)
            self._gw()._push_rl_tracker(self)
            self._stamp_tracer_metadata(rid)

    def on_chain_end(self, outputs, *, run_id=None, parent_run_id=None, **kwargs) -> None:
        if run_id is not None:
            rid = str(run_id)
            if rid in self._root_run_ids:
                self._stamp_tracer_metadata(rid)

    def on_chain_error(self, error, *, run_id=None, parent_run_id=None, **kwargs) -> None:
        if run_id is not None:
            rid = str(run_id)
            if rid in self._root_run_ids:
                self._stamp_tracer_metadata(rid)


_DURATION_PART_RE = re.compile(r"(\d+(?:\.\d+)?)\s*(ms|s|m|h)?", re.IGNORECASE)


def _parse_duration_seconds(raw: str | None) -> float:
    """Parse HTTP Retry-After or Groq x-ratelimit-reset-tokens into seconds."""
    if raw is None:
        return 0.0
    s = str(raw).strip()
    if not s:
        return 0.0
    try:
        return max(0.0, float(s))
    except ValueError:
        pass
    total = 0.0
    matched = False
    for m in _DURATION_PART_RE.finditer(s):
        val = float(m.group(1))
        unit = (m.group(2) or "s").lower()
        matched = True
        if unit == "ms":
            total += val / 1000.0
        elif unit == "m":
            total += val * 60.0
        elif unit == "h":
            total += val * 3600.0
        else:
            total += val
    return max(0.0, total) if matched else 0.0


class _ModelTokenBucket:
    __slots__ = (
        "cooldown_until",
        "in_flight",
        "window",
        "header_limit",
        "header_remaining",
        "header_updated_at",
        "header_reset_until",
    )

    def __init__(self) -> None:
        self.cooldown_until: float = 0.0
        self.in_flight: dict[int, tuple[float, int]] = {}
        self.window: deque[tuple[float, int]] = deque()
        self.header_limit: int | None = None
        self.header_remaining: int | None = None
        self.header_updated_at: float = 0.0
        self.header_reset_until: float = 0.0


class ProactiveTokenLimiter:
    """Thread-safe per-model proactive TPM & Retry-After limiter."""

    def __init__(
        self,
        tpm_budget: int = 7000,
        *,
        explicit_budget: bool = True,
        time_fn=None,
        sleep_fn=None,
        window_seconds: float = 60.0,
        stale_reservation_seconds: float = 130.0,
        max_buckets: int = 256,
    ) -> None:
        self.tpm_budget = max(250, int(tpm_budget))
        self._explicit_budget = bool(explicit_budget)
        self._time = time_fn or time.monotonic
        self._sleep = sleep_fn or time.sleep
        self._custom_clock = (time_fn is not None) or (sleep_fn is not None)
        self._window_seconds = float(window_seconds)
        self._stale_seconds = float(stale_reservation_seconds)
        self._max_buckets = max(1, int(max_buckets))
        self._cond = threading.Condition()
        self._buckets: OrderedDict[str, _ModelTokenBucket] = OrderedDict()
        self._next_res_id = 0

    def _bucket(self, model: str, now: float | None = None) -> _ModelTokenBucket:
        key = (model or "default").strip().lower() or "default"
        b = self._buckets.get(key)
        if b is not None:
            self._buckets.move_to_end(key)
            return b
        ts = self._time() if now is None else now
        while len(self._buckets) >= self._max_buckets:
            evict_key = None
            for k, existing in self._buckets.items():
                self._prune(existing, ts)
                if not existing.in_flight:
                    evict_key = k
                    break
            if evict_key is None:
                break
            self._buckets.pop(evict_key, None)
        b = _ModelTokenBucket()
        self._buckets[key] = b
        return b

    def _effective_budget(self, b: _ModelTokenBucket) -> int:
        if b.header_limit and b.header_limit > 0:
            safe_hdr = max(500, int(b.header_limit * 0.85))
            if self._explicit_budget:
                return min(self.tpm_budget, safe_hdr)
            return safe_hdr
        return self.tpm_budget

    def _prune(self, b: _ModelTokenBucket, now: float) -> tuple[int, int]:
        cutoff = now - self._window_seconds
        while b.window and b.window[0][0] <= cutoff:
            b.window.popleft()
        stale_cutoff = now - self._stale_seconds
        stale_ids = [rid for rid, (ts, _) in b.in_flight.items() if ts <= stale_cutoff]
        for rid in stale_ids:
            b.in_flight.pop(rid, None)
        win_tok = sum(tok for _, tok in b.window)
        inf_tok = sum(tok for _, tok in b.in_flight.values())
        return win_tok, inf_tok

    def acquire(self, model: str, estimated_tokens: int) -> int:
        with self._cond:
            b = self._bucket(model)
            while True:
                now = self._time()
                budget = self._effective_budget(b)
                needed = min(max(1, int(estimated_tokens)), budget)
                win_tok, inf_tok = self._prune(b, now)

                wait_s = 0.0
                if now < b.cooldown_until:
                    wait_s = max(wait_s, b.cooldown_until - now)

                if b.header_limit and b.header_limit > 0 and b.header_remaining is not None:
                    refill_rate = b.header_limit / self._window_seconds
                    replenished = max(0.0, now - b.header_updated_at) * refill_rate
                    safety_cushion = max(400.0, float(b.header_limit) * 0.12)
                    raw_live_rem = min(float(b.header_limit), float(b.header_remaining) + replenished)
                    live_rem = max(0.0, min(float(budget), raw_live_rem - safety_cushion))
                    avail = live_rem - float(inf_tok)
                    if avail < needed:
                        if inf_tok > 0 and live_rem >= needed:
                            wait_s = max(wait_s, 0.05)
                        else:
                            deficit = float(needed) - avail
                            refill_wait = (deficit / refill_rate) + 0.5 if refill_rate > 0 else 1.0
                            wait_s = max(wait_s, refill_wait)
                else:
                    if (
                        b.header_remaining is not None
                        and now < b.header_reset_until
                        and (b.header_remaining - inf_tok) < needed
                    ):
                        wait_s = max(wait_s, b.header_reset_until - now)

                    if win_tok + inf_tok + needed > budget:
                        if win_tok + needed <= budget and inf_tok > 0:
                            wait_s = max(wait_s, 0.04)
                        elif b.window:
                            excess = (win_tok + inf_tok + needed) - budget
                            freed = 0
                            exp_ts = b.window[0][0]
                            for ts, tok in b.window:
                                freed += tok
                                exp_ts = ts
                                if freed >= excess:
                                    break
                            win_wait = max(0.02, (exp_ts + self._window_seconds) - now)
                            wait_s = max(wait_s, win_wait)
                        else:
                            wait_s = max(wait_s, 0.04)

                if wait_s <= 0.0:
                    self._next_res_id += 1
                    rid = self._next_res_id
                    b.in_flight[rid] = (now, needed)
                    return rid

                if self._custom_clock:
                    self._cond.release()
                    try:
                        self._sleep(wait_s)
                    finally:
                        self._cond.acquire()
                else:
                    self._cond.wait(timeout=min(wait_s, 30.0))

    def release(
        self,
        model: str,
        reservation_id: int | None,
        *,
        status_code: int = 200,
        headers=None,
        actual_tokens: int | None = None,
    ) -> None:
        key = (model or "default").strip().lower() or "default"
        hdrs = {str(k).lower(): str(v) for k, v in (headers.items() if headers else ())}
        has_rl_headers = (
            "x-ratelimit-limit-tokens" in hdrs
            or "x-ratelimit-remaining-tokens" in hdrs
        )
        with self._cond:
            now = self._time()
            b = self._buckets.get(key)
            if b is None:
                if status_code != 429 and not has_rl_headers:
                    self._cond.notify_all()
                    return
                b = self._bucket(model, now=now)
            else:
                self._buckets.move_to_end(key)
            _, est = b.in_flight.pop(reservation_id, (now, 0)) if reservation_id is not None else (now, 0)

            lim_raw = hdrs.get("x-ratelimit-limit-tokens")
            if lim_raw and lim_raw.isdigit():
                b.header_limit = int(lim_raw)

            rem_raw = hdrs.get("x-ratelimit-remaining-tokens")
            rst_s = _parse_duration_seconds(hdrs.get("x-ratelimit-reset-tokens"))
            if rem_raw is not None:
                try:
                    b.header_remaining = int(float(rem_raw))
                    b.header_updated_at = now
                    b.header_reset_until = now + (rst_s if rst_s > 0 else 2.0)
                except ValueError:
                    pass

            if status_code == 429:
                ra_s = _parse_duration_seconds(hdrs.get("retry-after"))
                cooldown = ra_s if ra_s > 0 else (rst_s if rst_s > 0 else 2.0)
                b.cooldown_until = max(b.cooldown_until, now + cooldown)
            elif 200 <= status_code < 400:
                used = int(actual_tokens) if (actual_tokens is not None and actual_tokens > 0) else est
                if used > 0:
                    b.window.append((now, used))

            self._cond.notify_all()


GLOBAL_TOKEN_LIMITER = ProactiveTokenLimiter(
    tpm_budget=getattr(_cfg, "LLM_TPM_BUDGET", 7000),
    explicit_budget=bool(getattr(_cfg, "LLM_TPM_BUDGET_EXPLICIT", False)),
)


# ---------------------------------------------------------------------------
# ProviderAdapter seam + Live & Fake implementations
# ---------------------------------------------------------------------------


class ProviderAdapter(Protocol):
    """Seam swapping live LangChain provider chains vs hermetic test doubles."""

    def get_model(
        self,
        profile: str,
        *,
        api_key: str | None = None,
        override: ProviderOverride | None = None,
    ) -> Any:
        ...

    def get_fallback_model(
        self,
        profile: str,
        *,
        api_key: str | None = None,
        override: ProviderOverride | None = None,
    ) -> Any:
        ...

    def default_model_name(self, profile: str) -> str:
        ...

    def check_health(
        self,
        timeout_seconds: float = 8.0,
        *,
        api_key: str | None = None,
        provider: str | None = None,
        base_url: str | None = None,
        model: str | None = None,
    ) -> tuple[bool, str]:
        ...

    def check_models_status(
        self,
        key: str,
        timeout_seconds: float = 8.0,
        *,
        provider: str | None = None,
        base_url: str | None = None,
        model: str | None = None,
        http_get: Optional[Callable[[str, dict[str, str], float], Any]] = None,
    ) -> tuple[bool, str]:
        ...


class LiveProviderAdapter:
    """Lazy live LangChain provider builder with instance-owned BYO-key cache."""

    def __init__(
        self,
        *,
        provider: str | None = None,
        base_url: str | None = None,
        model_factory: Optional[Callable[..., Any]] = None,
        http_get: Optional[Callable[[str, dict[str, str], float], Any]] = None,
        token_limiter=None,
        max_cache_entries: int = 64,
    ) -> None:
        self._provider = provider
        self._base_url = base_url
        self._model_factory = model_factory
        self._http_get = http_get
        self._token_limiter = token_limiter
        self._max_cache_entries = max(1, int(max_cache_entries))
        self._lock = threading.Lock()
        self._cache: OrderedDict[tuple, Any] = OrderedDict()

    def _active_provider(self) -> str:
        return _cfg.LLM_PROVIDER if self._provider is None else self._provider

    def _active_base_url(self) -> str:
        return _cfg.LLM_BASE_URL if self._base_url is None else self._base_url

    def _effective(
        self,
        *,
        api_key: str | None = None,
        override: ProviderOverride | None = None,
    ) -> tuple[str, str, str | None, str | None]:
        eff_provider = (
            override.provider
            if (override is not None and override.provider)
            else self._active_provider()
        )
        if override is not None and override.base_url is not None:
            eff_base = override.base_url
        elif override is not None and override.provider:
            eff_base = (
                _CLOUD_PROVIDER_BASE_URLS.get(eff_provider, "")
                or _LOCAL_PROVIDER_DEFAULT_URLS.get(eff_provider, "")
            )
        else:
            eff_base = self._active_base_url()
        eff_key = (
            (override.api_key or "")
            if (override is not None and override.provider)
            else (
                override.api_key
                if (override is not None and override.api_key is not None)
                else api_key
            )
        )
        eff_model = override.model if (override is not None and override.model) else None
        return eff_provider, eff_base, eff_key, eff_model

    def _models_for(
        self,
        provider: str,
        *,
        has_provider_override: bool,
        model_override: str | None,
    ) -> tuple[str, str, str]:
        if model_override:
            if provider in LOCAL_CLIENT_PROVIDERS:
                return (model_override, model_override, model_override)
            defaults = _cfg._PROVIDER_MODEL_DEFAULTS.get(
                provider,
                (_cfg._PRIMARY_MODEL, _cfg._FALLBACK_MODEL, _cfg._EMERGENCY_MODEL),
            )
            return (model_override, defaults[1], defaults[2])
        if has_provider_override:
            return _cfg._PROVIDER_MODEL_DEFAULTS.get(
                provider,
                (_cfg._PRIMARY_MODEL, _cfg._FALLBACK_MODEL, _cfg._EMERGENCY_MODEL),
            )
        return (_cfg._PRIMARY_MODEL, _cfg._FALLBACK_MODEL, _cfg._EMERGENCY_MODEL)

    def _build_one(
        self,
        model: str,
        temperature: float,
        *,
        reasoning_effort: str | None = None,
        api_key: str | None = None,
        timeout_seconds: float | None = None,
        max_retries: int | None = None,
        provider: str | None = None,
        base_url: str | None = None,
    ) -> Any:
        active_provider = self._active_provider() if provider is None else provider
        active_base = self._active_base_url() if base_url is None else base_url
        if self._model_factory is not None:
            return self._model_factory(
                provider=active_provider,
                model=model,
                temperature=temperature,
                reasoning_effort=reasoning_effort,
                api_key=api_key,
                timeout_seconds=timeout_seconds,
                max_retries=max_retries,
                base_url=active_base,
            )
        return _build_chat_model(
            active_provider,
            model,
            temperature,
            reasoning_effort=reasoning_effort,
            api_key=api_key,
            timeout_seconds=timeout_seconds,
            max_retries=max_retries,
            base_url=active_base,
            token_limiter=self._token_limiter,
        )

    def _create_chain(
        self,
        temperature: float,
        *,
        reasoning_effort: str | None = None,
        api_key: str | None = None,
        timeout_seconds: float | None = None,
        max_retries: int | None = None,
        override: ProviderOverride | None = None,
    ) -> Any:
        provider, base_url, eff_key, model_override = self._effective(
            api_key=api_key, override=override
        )
        primary_m, fallback_m, emergency_m = self._models_for(
            provider,
            has_provider_override=bool(override and override.provider),
            model_override=model_override,
        )
        retryable = _retryable_exceptions(provider)
        emergency = self._build_one(
            emergency_m,
            temperature,
            api_key=eff_key,
            timeout_seconds=timeout_seconds,
            max_retries=max_retries,
            provider=provider,
            base_url=base_url,
        )
        return self._build_one(
            primary_m,
            temperature,
            reasoning_effort=reasoning_effort,
            api_key=eff_key,
            timeout_seconds=timeout_seconds,
            max_retries=max_retries,
            provider=provider,
            base_url=base_url,
        ).with_fallbacks(
            [
                self._build_one(
                    fallback_m,
                    temperature,
                    api_key=eff_key,
                    timeout_seconds=timeout_seconds,
                    max_retries=max_retries,
                    provider=provider,
                    base_url=base_url,
                ),
                emergency,
            ],
            exceptions_to_handle=retryable,
        )

    def _create_fast_chain(
        self,
        temperature: float,
        *,
        api_key: str | None = None,
        override: ProviderOverride | None = None,
    ) -> Any:
        provider, base_url, eff_key, model_override = self._effective(
            api_key=api_key, override=override
        )
        primary_m, fallback_m, emergency_m = self._models_for(
            provider,
            has_provider_override=bool(override and override.provider),
            model_override=model_override,
        )
        first_m = model_override if model_override else fallback_m
        return self._build_one(
            first_m,
            temperature,
            reasoning_effort="low",
            api_key=eff_key,
            provider=provider,
            base_url=base_url,
        ).with_fallbacks(
            [
                self._build_one(
                    emergency_m,
                    temperature,
                    api_key=eff_key,
                    provider=provider,
                    base_url=base_url,
                )
            ],
            exceptions_to_handle=_retryable_exceptions(provider),
        )

    def _create_interview_prep_chain(
        self,
        *,
        api_key: str | None = None,
        override: ProviderOverride | None = None,
    ) -> Any:
        provider, base_url, eff_key, model_override = self._effective(
            api_key=api_key, override=override
        )
        primary_m, fallback_m, emergency_m = self._models_for(
            provider,
            has_provider_override=bool(override and override.provider),
            model_override=model_override,
        )
        first_m = (
            model_override
            if model_override
            else (emergency_m if (override and override.provider) else _cfg.INTERVIEW_PREP_MODEL)
        )
        return self._build_one(
            first_m,
            0.3,
            api_key=eff_key,
            provider=provider,
            base_url=base_url,
        ).with_fallbacks(
            [
                self._build_one(
                    fallback_m,
                    0.3,
                    api_key=eff_key,
                    provider=provider,
                    base_url=base_url,
                )
            ],
            exceptions_to_handle=_retryable_exceptions(provider),
        )

    def _build_profile(
        self,
        profile: str,
        *,
        api_key: str | None = None,
        override: ProviderOverride | None = None,
    ) -> Any:
        if profile == "strict":
            return self._create_chain(
                temperature=0, reasoning_effort="low", api_key=api_key, override=override
            )
        if profile == "creative":
            return self._create_chain(temperature=0.3, api_key=api_key, override=override)
        if profile == "fast":
            return self._create_fast_chain(temperature=0.3, api_key=api_key, override=override)
        if profile == "polisher":
            effort = (_cfg.POLISHER_REASONING_EFFORT or "").strip().lower()
            if not effort:
                return self.get_model("creative", api_key=api_key, override=override)
            return self._create_chain(
                temperature=0.3, reasoning_effort=effort, api_key=api_key, override=override
            )
        if profile == "reviewer":
            return self._create_chain(
                temperature=0,
                reasoning_effort="low",
                api_key=api_key,
                timeout_seconds=float(_cfg.REVIEWER_TIMEOUT_SECONDS),
                max_retries=1,
                override=override,
            )
        if profile == "interview_prep":
            return self._create_interview_prep_chain(api_key=api_key, override=override)
        raise ValueError(f"Unknown LLM profile: {profile!r}")

    def _cache_key(
        self,
        profile: str,
        api_key: str | None,
        override: ProviderOverride | None = None,
    ) -> tuple:
        provider, base, eff_key, eff_model = self._effective(
            api_key=api_key, override=override
        )
        models_tuple = self._models_for(
            provider,
            has_provider_override=bool(override and override.provider),
            model_override=eff_model,
        )
        extra: tuple = ()
        if profile == "polisher":
            extra = ((_cfg.POLISHER_REASONING_EFFORT or "").strip().lower(),)
        elif profile == "reviewer":
            extra = (float(_cfg.REVIEWER_TIMEOUT_SECONDS),)
        elif profile == "interview_prep":
            extra = (eff_model or _cfg.INTERVIEW_PREP_MODEL,)
        if eff_model:
            extra = (*extra, eff_model)
        extra = (*extra, models_tuple)
        return (_hash_api_key(eff_key), provider, base, profile, *extra)

    def get_model(
        self,
        profile: str,
        *,
        api_key: str | None = None,
        override: ProviderOverride | None = None,
    ) -> Any:
        if profile == "polisher" and not (_cfg.POLISHER_REASONING_EFFORT or "").strip():
            profile = "creative"
        cache_key = self._cache_key(profile, api_key, override=override)
        with self._lock:
            cached = self._cache.get(cache_key)
            if cached is not None:
                self._cache.move_to_end(cache_key)
                return cached
        built = self._build_profile(profile, api_key=api_key, override=override)
        with self._lock:
            existing = self._cache.get(cache_key)
            if existing is not None:
                self._cache.move_to_end(cache_key)
                return existing
            self._cache[cache_key] = built
            while len(self._cache) > self._max_cache_entries:
                self._cache.popitem(last=False)
            return built

    def get_fallback_model(
        self,
        profile: str,
        *,
        api_key: str | None = None,
        override: ProviderOverride | None = None,
    ) -> Any:
        return self.get_model(profile, api_key=api_key, override=override)

    def default_model_name(self, profile: str) -> str:
        if profile in ("fast",):
            return _cfg._FALLBACK_MODEL
        if profile == "interview_prep":
            return _cfg.INTERVIEW_PREP_MODEL
        return _cfg._PRIMARY_MODEL

    def check_models_status(
        self,
        key: str,
        timeout_seconds: float = 8.0,
        *,
        provider: str | None = None,
        base_url: str | None = None,
        model: str | None = None,
        http_get: Optional[Callable[[str, dict[str, str], float], Any]] = None,
    ) -> tuple[bool, str]:
        return _run_models_status_check(
            key,
            timeout_seconds,
            provider=self._active_provider() if provider is None else provider,
            base_url=self._active_base_url() if base_url is None else base_url,
            model=model,
            http_get=http_get if http_get is not None else self._http_get,
        )

    def check_health(
        self,
        timeout_seconds: float = 8.0,
        *,
        api_key: str | None = None,
        provider: str | None = None,
        base_url: str | None = None,
        model: str | None = None,
    ) -> tuple[bool, str]:
        eff_provider = self._active_provider() if provider is None else provider
        if base_url is not None:
            eff_base = base_url
        elif provider is not None:
            eff_base = (
                _CLOUD_PROVIDER_BASE_URLS.get(eff_provider, "")
                or _LOCAL_PROVIDER_DEFAULT_URLS.get(eff_provider, "")
            )
        else:
            eff_base = self._active_base_url()
        if provider is not None:
            key = api_key or ""
        else:
            key = os.environ.get("GROQ_API_KEY", "") if api_key is None else api_key
        if eff_provider == "openai-compatible" and not eff_base:
            return False, (
                "LLM_PROVIDER=openai-compatible needs LLM_BASE_URL - "
                "point it at an OpenAI-wire endpoint, e.g. "
                "http://localhost:11434/v1 for a local Ollama."
            )
        if _is_keyless_endpoint(eff_provider, eff_base):
            pass
        elif not key or "your_groq_key" in key.lower():
            hint = {
                "groq": "get a free key: https://console.groq.com/keys",
                "gemini": "get a free key: https://aistudio.google.com/apikey",
                "openai": "get a key: https://platform.openai.com/api-keys",
                "anthropic": "get a key: https://console.anthropic.com",
                "openrouter": "get a key: https://openrouter.ai/keys",
            }.get(eff_provider, "set it to your provider's key")
            if provider is not None:
                return False, f"API key is required for {eff_provider} ({hint})."
            return False, (
                "GROQ_API_KEY is not set (the universal API-key slot - "
                f"historical name). {hint}."
            )
        package_ok, package_message = _provider_package_ok(eff_provider)
        if not package_ok:
            return False, package_message
        return self.check_models_status(
            key,
            timeout_seconds,
            provider=eff_provider,
            base_url=eff_base,
            model=model,
        )


class FakeProviderAdapter:
    """In-memory ``ProviderAdapter`` seam for deterministic, monkeypatch-free testing."""

    _ALIASES = {
        "polisher": "creative",
        "reviewer": "strict",
        "interview_prep": "fast",
    }

    def __init__(
        self,
        models: dict[str, Any] | None = None,
        *,
        strict: Any = None,
        creative: Any = None,
        fast: Any = None,
        polisher: Any = None,
        reviewer: Any = None,
        interview_prep: Any = None,
        health_fn: Optional[Callable[[], tuple[bool, str]]] = None,
        models_status_fn: Optional[Callable[[str, float], tuple[bool, str]]] = None,
    ) -> None:
        self._models: dict[str, Any] = dict(models or {})
        for name, val in (
            ("strict", strict),
            ("creative", creative),
            ("fast", fast),
            ("polisher", polisher),
            ("reviewer", reviewer),
            ("interview_prep", interview_prep),
        ):
            if val is not None:
                self._models[name] = val
        self._health_fn = health_fn
        self._models_status_fn = models_status_fn

    def set(self, profile: str, model: Any) -> None:
        self._models[profile] = model

    @contextmanager
    def override(self, **profiles: Any) -> Iterator[None]:
        prev = {k: self._models.get(k) for k in profiles}
        present = {k: (k in self._models) for k in profiles}
        self._models.update(profiles)
        try:
            yield
        finally:
            for k in profiles:
                if present[k]:
                    self._models[k] = prev[k]
                else:
                    self._models.pop(k, None)

    def get_model(
        self,
        profile: str,
        *,
        api_key: str | None = None,
        override: ProviderOverride | None = None,
    ) -> Any:
        if profile in self._models:
            return self._models[profile]
        alias = self._ALIASES.get(profile)
        if alias and alias in self._models:
            return self._models[alias]
        raise KeyError(f"FakeProviderAdapter has no model registered for profile {profile!r}")

    def get_fallback_model(
        self,
        profile: str,
        *,
        api_key: str | None = None,
        override: ProviderOverride | None = None,
    ) -> Any:
        if profile in self._models:
            return self._models[profile]
        alias = self._ALIASES.get(profile)
        if alias and alias in self._models:
            return self._models[alias]
        return None

    def default_model_name(self, profile: str) -> str:
        return ""

    def check_health(
        self,
        timeout_seconds: float = 8.0,
        *,
        api_key: str | None = None,
        provider: str | None = None,
        base_url: str | None = None,
        model: str | None = None,
    ) -> tuple[bool, str]:
        if self._health_fn is not None:
            return self._health_fn()
        return True, "Fake provider healthy."

    def check_models_status(
        self,
        key: str,
        timeout_seconds: float = 8.0,
        *,
        provider: str | None = None,
        base_url: str | None = None,
        model: str | None = None,
        http_get: Optional[Callable[[str, dict[str, str], float], Any]] = None,
    ) -> tuple[bool, str]:
        if self._models_status_fn is not None:
            return self._models_status_fn(key, timeout_seconds)
        return True, "Fake API reachable (0 models)."


# ---------------------------------------------------------------------------
# Deep LLMGateway coordinating execution, key scope, and telemetry
# ---------------------------------------------------------------------------


class LLMGateway:
    """Single task-execution gateway owning key scope, repair ladder, and telemetry."""

    def __init__(self, adapter: Optional[ProviderAdapter] = None) -> None:
        self._adapter: ProviderAdapter = adapter or LiveProviderAdapter()
        self._active_api_key_var: contextvars.ContextVar[str | None] = contextvars.ContextVar(
            f"llm_gateway_api_key_{id(self)}", default=None
        )
        self._active_override_var: contextvars.ContextVar[ProviderOverride | None] = contextvars.ContextVar(
            f"llm_gateway_override_{id(self)}", default=None
        )
        self._rl_trackers_var: contextvars.ContextVar[tuple[RateLimitTracker, ...]] = contextvars.ContextVar(
            f"llm_gateway_rl_trackers_{id(self)}", default=()
        )

    @property
    def adapter(self) -> ProviderAdapter:
        return self._adapter

    def active_api_key(self) -> str | None:
        ov = self._active_override_var.get()
        if ov is not None and ov.api_key is not None:
            return ov.api_key
        return self._active_api_key_var.get()

    def active_override(self) -> ProviderOverride | None:
        return self._active_override_var.get()

    @contextmanager
    def key_override(self, api_key: str | None) -> Iterator[None]:
        key_tok = self._active_api_key_var.set(api_key)
        ov_tok = self._active_override_var.set(None)
        try:
            yield
        finally:
            self._active_override_var.reset(ov_tok)
            self._active_api_key_var.reset(key_tok)

    @contextmanager
    def provider_override(self, override: ProviderOverride | None) -> Iterator[None]:
        ov_tok = self._active_override_var.set(override)
        key_tok = self._active_api_key_var.set(override.api_key if override is not None else None)
        try:
            yield
        finally:
            self._active_api_key_var.reset(key_tok)
            self._active_override_var.reset(ov_tok)

    def _push_rl_tracker(self, tracker: RateLimitTracker) -> None:
        cur = self._rl_trackers_var.get()
        if tracker not in cur:
            self._rl_trackers_var.set((*cur, tracker))

    def _pop_rl_tracker(self, tracker: RateLimitTracker) -> None:
        cur = self._rl_trackers_var.get()
        if tracker in cur:
            self._rl_trackers_var.set(tuple(t for t in cur if t is not tracker))

    def current_rl_tracker(self) -> Optional[RateLimitTracker]:
        cur = self._rl_trackers_var.get()
        return cur[-1] if cur else None

    def _record_429(self, count: int = 1) -> None:
        tracker = self.current_rl_tracker()
        if tracker is not None:
            tracker.add_429(count)
        try:
            from langsmith.run_helpers import get_current_run_tree
            rt = get_current_run_tree()
            if rt is not None and tracker is not None:
                rt.add_metadata(tracker.totals())
        except Exception:
            pass

    def _record_backoff(self, seconds: float) -> None:
        if seconds < 0:
            return
        tracker = self.current_rl_tracker()
        if tracker is not None:
            tracker.add_backoff(seconds)
        try:
            from langsmith.run_helpers import get_current_run_tree
            rt = get_current_run_tree()
            if rt is not None and tracker is not None:
                rt.add_metadata(tracker.totals())
        except Exception:
            pass

    def get_model(self, profile: str) -> Any:
        return self._adapter.get_model(
            profile,
            api_key=self.active_api_key(),
            override=self.active_override(),
        )

    def invoke_text(self, profile: str, messages: list, *, label: str = "") -> TextCallResult:
        model = self.get_model(profile)
        t0 = time.perf_counter()
        answer = model.invoke(messages)
        elapsed_s = round(time.perf_counter() - t0, 3)
        tokens = TokenBreakdown(**extract_call_token_usage(answer))
        model_name = resolve_model_name(
            model, default=self._adapter.default_model_name(profile)
        )
        return TextCallResult(
            text=_message_text(answer),
            raw=answer,
            model=model_name,
            latency_s=elapsed_s,
            tokens=tokens,
        )

    def invoke_structured(
        self,
        profile: str,
        schema: type[T],
        messages: list,
        *,
        salvage=None,
        label: str = "",
        fallback_profile: str | None = None,
    ) -> StructuredCallResult[T]:
        primary = self.get_model(profile)
        fallback = (
            self._adapter.get_fallback_model(
                fallback_profile,
                api_key=self.active_api_key(),
                override=self.active_override(),
            )
            if fallback_profile
            else None
        )
        t0 = time.perf_counter()
        value, method = invoke_structured_with_repair(
            primary,
            schema,
            messages,
            salvage=salvage,
            label=label,
            fallback_llm=fallback,
        )
        elapsed_s = round(time.perf_counter() - t0, 3)
        fallback_used = method in {"fast_fallback", "json_schema_fallback"}
        used_chain = fallback if (fallback_used and fallback is not None) else primary
        default_name = self._adapter.default_model_name(
            fallback_profile if (fallback_used and fallback_profile) else profile
        )
        used_model = resolve_model_name(used_chain, default=default_name)
        return StructuredCallResult(
            value=value,
            method=method,
            model=used_model,
            fallback_used=fallback_used,
            latency_s=elapsed_s,
        )

    def check_health(
        self,
        timeout_seconds: float = 8.0,
        *,
        api_key: str | None = None,
        provider: str | None = None,
        base_url: str | None = None,
        model: str | None = None,
    ) -> tuple[bool, str]:
        return self._adapter.check_health(
            timeout_seconds,
            api_key=api_key,
            provider=provider,
            base_url=base_url,
            model=model,
        )

    def check_models_status(
        self,
        key: str,
        timeout_seconds: float = 8.0,
        *,
        provider: str | None = None,
        base_url: str | None = None,
        model: str | None = None,
        http_get: Optional[Callable[[str, dict[str, str], float], Any]] = None,
    ) -> tuple[bool, str]:
        return self._adapter.check_models_status(
            key,
            timeout_seconds,
            provider=provider,
            base_url=base_url,
            model=model,
            http_get=http_get,
        )


# ---------------------------------------------------------------------------
# Process-level default gateway accessor + thin convenience helpers
# ---------------------------------------------------------------------------

_GATEWAY_LOCK = threading.Lock()
_DEFAULT_GATEWAY: Optional[LLMGateway] = None


def default_gateway() -> LLMGateway:
    """Return the active process ``LLMGateway`` (lazily created, zero import side effects)."""
    global _DEFAULT_GATEWAY
    with _GATEWAY_LOCK:
        if _DEFAULT_GATEWAY is None:
            _DEFAULT_GATEWAY = LLMGateway(adapter=LiveProviderAdapter())
        return _DEFAULT_GATEWAY


@contextmanager
def use_gateway(gateway: LLMGateway) -> Iterator[LLMGateway]:
    """Swap the active process ``LLMGateway`` cleanly across worker/portal threads."""
    global _DEFAULT_GATEWAY
    with _GATEWAY_LOCK:
        prev = _DEFAULT_GATEWAY
        _DEFAULT_GATEWAY = gateway
    try:
        yield gateway
    finally:
        with _GATEWAY_LOCK:
            _DEFAULT_GATEWAY = prev


@contextmanager
def groq_key_override(api_key: str | None) -> Iterator[None]:
    """Bind all ``default_gateway()`` calls to ``api_key`` while active."""
    with default_gateway().key_override(api_key):
        yield


@contextmanager
def provider_override(override: ProviderOverride | None) -> Iterator[None]:
    """Bind all ``default_gateway()`` calls to a validated ``ProviderOverride``."""
    with default_gateway().provider_override(override):
        yield


def active_groq_key() -> str | None:
    """Return the active BYO Groq key on ``default_gateway()``, if any."""
    return default_gateway().active_api_key()


def active_provider_override() -> ProviderOverride | None:
    """Return the active ``ProviderOverride`` on ``default_gateway()``, if any."""
    return default_gateway().active_override()


def check_provider_health(
    timeout_seconds: float = 8.0,
    *,
    api_key: str | None = None,
    provider: str | None = None,
    base_url: str | None = None,
    model: str | None = None,
) -> tuple[bool, str]:
    """Startup or BYOK health check for the active or requested LLM provider (never raises)."""
    return default_gateway().check_health(
        timeout_seconds,
        api_key=api_key,
        provider=provider,
        base_url=base_url,
        model=model,
    )


def check_models_status(
    key: str,
    timeout_seconds: float = 8.0,
    *,
    provider: str | None = None,
    base_url: str | None = None,
    model: str | None = None,
    http_get: Optional[Callable[[str, dict[str, str], float], Any]] = None,
) -> tuple[bool, str]:
    """One cheap GET <provider>/models status check via the active gateway or overrides."""
    if provider is not None or base_url is not None or model is not None or http_get is not None:
        return _run_models_status_check(
            key,
            timeout_seconds,
            provider=provider,
            base_url=base_url,
            model=model,
            http_get=http_get,
        )
    return default_gateway().check_models_status(key, timeout_seconds)


def record_rate_limit_429(count: int = 1) -> None:
    """Record HTTP 429 response(s) against the active gateway tracker."""
    default_gateway()._record_429(count)


def record_retry_backoff(seconds: float) -> None:
    """Record SDK retry-backoff seconds against the active gateway tracker."""
    default_gateway()._record_backoff(seconds)


def __getattr__(name: str):
    if name == "_RETRYABLE_EXCEPTIONS":
        return _retryable_exceptions("groq")
    if name in ("llm_strict", "llm_creative", "llm_fast"):
        profile = name.removeprefix("llm_")
        return default_gateway().get_model(profile)
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")


__all__ = [
    "CLOUD_CLIENT_PROVIDERS",
    "FakeProviderAdapter",
    "GLOBAL_TOKEN_LIMITER",
    "LLMGateway",
    "LOCAL_CLIENT_PROVIDERS",
    "LiveProviderAdapter",
    "ProactiveTokenLimiter",
    "ProviderAdapter",
    "ProviderOverride",
    "ProviderValidationError",
    "RateLimitTracker",
    "SUPPORTED_CLIENT_PROVIDERS",
    "StructuredCallResult",
    "TextCallResult",
    "TokenBreakdown",
    "TokenUsageTracker",
    "active_groq_key",
    "active_provider_override",
    "check_models_status",
    "check_provider_health",
    "default_gateway",
    "ensure_provider_configured",
    "extract_call_token_usage",
    "extract_failed_generation",
    "extract_structured_candidate",
    "groq_key_override",
    "instrument_rate_limit_hooks",
    "invoke_structured_with_repair",
    "provider_override",
    "record_rate_limit_429",
    "record_retry_backoff",
    "resolve_model_name",
    "use_gateway",
    "validate_client_provider_override",
]
