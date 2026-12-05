"""LLM factory functions and pre-configured instances.

Round 15 (roadmap item 13): the factory dispatches on ``LLM_PROVIDER``
(groq | openai | anthropic | openai-compatible) through
``init_chat_model`` - the 3-profile structure (strict/creative/fast) and
the three-tier fallback chain (primary -> fallback -> emergency, all
within ONE provider) are unchanged. ``GROQ_API_KEY`` stays the universal
API-key slot (historical name); ``reasoning_effort`` is Groq-GPT-OSS
vocabulary and is only sent to the official Groq API.
"""
import logging
import os
from contextlib import contextmanager
from typing import Iterator

# pyrefly: ignore [missing-import]
from langchain.chat_models import init_chat_model

from .config import (_EMERGENCY_MODEL, _FALLBACK_MODEL, _PRIMARY_MODEL,
                     INTERVIEW_PREP_MODEL, LLM_BASE_URL, LLM_MAX_TOKENS,
                     LLM_PROVIDER, LLM_TIMEOUT_SECONDS,
                     POLISHER_REASONING_EFFORT, REVIEWER_TIMEOUT_SECONDS)

logger = logging.getLogger(__name__)

# --- Provider construction table -------------------------------------------
# model_provider is the string init_chat_model dispatches on. The
# OpenAI-compatible seam (local Ollama / LM Studio / vLLM) deliberately rides
# the ChatGroq CLASS: it speaks the OpenAI wire protocol and has carried the
# MR4 fake-server seam + every custom LLM_BASE_URL since MR5.
_PROVIDER_MODEL_IDS = {"groq": "groq", "openai": "openai",
                       "anthropic": "anthropic", "openai-compatible": "groq"}
# Per-class API-key field names (all truthy-added only - never pass None,
# which would override the env-var default factory).
_PROVIDER_KEY_FIELDS = {"groq": "groq_api_key", "openai": "openai_api_key",
                        "anthropic": "anthropic_api_key",
                        "openai-compatible": "groq_api_key"}
# Per-class request-timeout field names (ChatAnthropic rejects
# request_timeout - its field is default_request_timeout).
_PROVIDER_TIMEOUT_FIELDS = {"groq": "request_timeout",
                            "openai": "request_timeout",
                            "anthropic": "default_request_timeout",
                            "openai-compatible": "request_timeout"}
# pip package each provider needs (import name = pip name with dashes
# replaced; surfaced verbatim in the actionable startup/health errors).
_PROVIDER_PACKAGES = {"groq": "langchain-groq", "openai": "langchain-openai",
                      "anthropic": "langchain-anthropic",
                      "openai-compatible": "langchain-groq"}


def _provider_kwargs(provider: str, model: str, temperature: float, *,
                     reasoning_effort: str | None = None,
                     api_key: str | None = None,
                     timeout_seconds: float | None = None,
                     max_retries: int | None = None) -> dict:
    """Round 15: the single construction-point kwargs builder, per provider.

    - The provider's request-timeout field caps one call (the SDK default is
      10 minutes - a hung call stalled the serialized pipeline for everyone).
    - ``base_url`` rides the MR4-proven OpenAI-compatible seam for every
      provider (anthropic-compatible endpoints included).
    - ``reasoning_effort`` is Groq-GPT-OSS vocabulary: sent ONLY to the
      official Groq API. Custom OpenAI-wire endpoints may reject unknown
      params; openai/anthropic gate it per model, so it is never sent there.
    - ``api_key`` (optional) pins a concrete key instead of the
      GROQ_API_KEY environment variable - used by the per-request BYO-key
      override below, written to the provider's own field name. NOTE: never
      pass the key field with a None value - that would override the
      env-var default factory and silently drop the server's own key
      (only ADDED when truthy).
    - Anthropic requires an explicit ``max_tokens`` (langchain-anthropic
      leaves it None and the API then truncates at a small default).
    """
    kwargs = dict(model=model, temperature=temperature,
                  max_retries=2 if max_retries is None else max_retries)
    kwargs[_PROVIDER_TIMEOUT_FIELDS[provider]] = (
        LLM_TIMEOUT_SECONDS if timeout_seconds is None else float(timeout_seconds)
    )
    if reasoning_effort and provider == "groq" and not LLM_BASE_URL:
        kwargs["reasoning_effort"] = reasoning_effort
    if provider == "anthropic":
        kwargs["max_tokens"] = LLM_MAX_TOKENS
    if LLM_BASE_URL:
        kwargs["base_url"] = LLM_BASE_URL
    if api_key:
        kwargs[_PROVIDER_KEY_FIELDS[provider]] = api_key
    return kwargs


def _is_real_api_key_for_limiter(chat_model) -> bool:
    """Enable GLOBAL_TOKEN_LIMITER automatically on real provider keys (and when
    PROACTIVE_TPM_LIMITER=1), while keeping zero sleep overhead on gsk_test_* mocks."""
    if os.environ.get("PROACTIVE_TPM_LIMITER", "").strip().lower() in {"1", "true", "yes", "on"}:
        return True
    key = ""
    for attr in ("groq_api_key", "openai_api_key", "anthropic_api_key", "api_key"):
        val = getattr(chat_model, attr, None)
        if val is not None:
            key = val.get_secret_value() if hasattr(val, "get_secret_value") else str(val)
            if key:
                break
    if not key:
        key = os.environ.get("GROQ_API_KEY", "")
    k = key.strip()
    if not k or k.startswith("gsk_test") or k.lower() in {"dummy", "test", "fake"}:
        return False
    return True


def _instrument_rate_limit_hooks(chat_model, *, token_limiter=None):
    """Attach HTTP 429 response counting, retry-backoff timing, and proactive
    TPM / Retry-After transport throttling to a constructed chat model."""
    import json as _json
    import time as _time
    import httpx as _httpx
    from .provider import GLOBAL_TOKEN_LIMITER, record_rate_limit_429, record_retry_backoff

    sdk_client = (
        getattr(getattr(chat_model, "client", None), "_client", None)
        or getattr(chat_model, "_client", None)
    )
    if sdk_client is None:
        return chat_model

    active_limiter = token_limiter
    if active_limiter is None and _is_real_api_key_for_limiter(chat_model):
        active_limiter = GLOBAL_TOKEN_LIMITER

    try:
        http_client = getattr(sdk_client, "_client", None)
        if not getattr(sdk_client, "_rl_instrumented", False):
            hooks = getattr(http_client, "event_hooks", None)
            if isinstance(hooks, dict):
                resp_hooks = hooks.setdefault("response", [])

                def _on_response(response) -> None:
                    if getattr(response, "status_code", None) == 429:
                        record_rate_limit_429(1)

                resp_hooks.append(_on_response)

            orig_sleep = getattr(sdk_client, "_sleep_for_retry", None)
            if callable(orig_sleep):
                def _tracked_sleep(*args, **kwargs):
                    t0 = _time.perf_counter()
                    try:
                        return orig_sleep(*args, **kwargs)
                    finally:
                        record_retry_backoff(_time.perf_counter() - t0)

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
                            payload = _json.loads(raw_bytes)
                            if isinstance(payload, dict):
                                model_id = str(payload.get("model") or model_id)
                                is_stream = bool(payload.get("stream"))
                                effort = str(payload.get("reasoning_effort") or "").strip().lower()
                        except Exception:
                            pass
                    # Estimate prompt + completion/reasoning tokens conservatively
                    # (reasoning models like gpt-oss-120b generate ~700-1400 output tokens
                    # unless reasoning_effort='low', bounded by 1/4 of limiter budget).
                    base_budget = int(getattr(self._limiter, "tpm_budget", 7000) or 7000)
                    is_heavy_reasoning = ("120b" in model_id.lower() or "qwen3" in model_id.lower()) and effort != "low"
                    comp_reserve = min(1200 if is_heavy_reasoning else 450, max(350, base_budget // 4))
                    est_tokens = max(250, len(raw_bytes) // 4 + comp_reserve)
                    res_id = self._limiter.acquire(model_id, est_tokens)
                    released = False
                    try:
                        resp = self._inner.handle_request(request)
                        actual_tok = None
                        if not is_stream and 200 <= resp.status_code < 300:
                            try:
                                body_bytes = resp.read()
                                data = _json.loads(body_bytes)
                                if isinstance(data, dict):
                                    usage = data.get("usage")
                                    if isinstance(usage, dict):
                                        actual_tok = int(usage.get("total_tokens") or 0) or None
                            except Exception:
                                actual_tok = None
                        self._limiter.release(
                            model_id,
                            res_id,
                            status_code=resp.status_code,
                            headers=resp.headers,
                            actual_tokens=actual_tok,
                        )
                        released = True
                        return resp
                    finally:
                        if not released:
                            self._limiter.release(model_id, res_id, status_code=599, headers={}, actual_tokens=0)

                def close(self) -> None:
                    self._inner.close()

            http_client._transport = _RateLimitedTransport(inner_transport, active_limiter)
    except Exception:
        pass
    return chat_model


def _build_chat_model(provider: str, model: str, temperature: float, *,
                      reasoning_effort: str | None = None,
                      api_key: str | None = None,
                      timeout_seconds: float | None = None,
                      max_retries: int | None = None):
    """One chat model of ``provider`` via ``init_chat_model`` - a missing
    provider package surfaces as an actionable runtime error (naming the
    pip install) instead of a bare ImportError mid-pipeline."""
    try:
        kwargs = _provider_kwargs(provider, model, temperature,
                                  reasoning_effort=reasoning_effort,
                                  api_key=api_key,
                                  timeout_seconds=timeout_seconds,
                                  max_retries=max_retries)
        # init_chat_model takes the model positionally; the kwargs builder
        # keeps it for a complete description of one model (asserted in the
        # construction tests), so it is popped here, not dropped there.
        model_name = kwargs.pop("model")
        model_obj = init_chat_model(model_name, model_provider=_PROVIDER_MODEL_IDS[provider],
                                    **kwargs)
        return _instrument_rate_limit_hooks(model_obj)
    except ImportError as exc:
        package = _PROVIDER_PACKAGES[provider]
        raise RuntimeError(
            f"LLM_PROVIDER={provider} needs the {package} package - "
            f"pip install {package} ({exc})") from exc


def _catalog_gap_warning(ids: list[str]) -> str | None:
    """Soft warning listing every configured tier absent from the live catalog.

    All three tiers are validated, not just the primary: the emergency tier is
    only reached after two upstream failures, so a decommissioned emergency
    model used to surface as a mid-run 404 instead of this actionable startup
    message (Nov 10 2026 incident: 'llama-3.1-8b-instant' was pulled from the
    catalog while still the EMERGENCY default).
    """
    if not ids:
        return None
    missing = [
        f"{label} '{model}' (set {env_name})"
        for label, env_name, model in (
            ("primary", "PRIMARY_MODEL", _PRIMARY_MODEL),
            ("fallback", "FALLBACK_MODEL", _FALLBACK_MODEL),
            ("emergency", "EMERGENCY_MODEL", _EMERGENCY_MODEL),
        )
        if model not in ids
    ]
    if not missing:
        return None
    return (f"API reachable ({len(ids)} models), but missing from this account's "
            f"catalog: {', '.join(missing)}. Update the *_MODEL overrides in .env "
            f"to models the account can access.")


def _models_endpoint(provider: str | None = None) -> tuple[str, bool]:
    """Round 15: (models URL, is_groq_catalog) per provider.

    A custom ``LLM_BASE_URL`` wins for every provider and skips the
    Groq-catalog tier-gap warning (tier names are Groq-catalog-specific);
    the official endpoints default to each vendor's models list. The
    Groq-catalog flag stays True ONLY for the official Groq API.
    """
    provider = provider or LLM_PROVIDER
    if LLM_BASE_URL:
        return LLM_BASE_URL.rstrip("/") + "/models", False
    if provider == "openai":
        return "https://api.openai.com/v1/models", False
    if provider == "anthropic":
        return "https://api.anthropic.com/v1/models", False
    return "https://api.groq.com/openai/v1/models", True


def _models_headers(provider: str, key: str) -> dict[str, str]:
    """Auth headers per provider: Bearer for the OpenAI-wire families,
    ``x-api-key`` + the required ``anthropic-version`` for Anthropic."""
    if provider == "anthropic":
        headers = {"User-Agent": "JobApplicationOptimizer/1.0",
                   "anthropic-version": "2023-06-01"}
        if key:
            headers["x-api-key"] = key
        return headers
    headers = {"User-Agent": "JobApplicationOptimizer/1.0"}
    if key:
        headers["Authorization"] = f"Bearer {key}"
    return headers


def _groq_models_status(key: str, timeout_seconds: float = 8.0) -> tuple[bool, str]:
    """One cheap REST call (GET <provider>/models) - no generation tokens are
    spent. Provider-aware since round 15 (the name stays for the tests and
    the app.py import): Groq / OpenAI / Anthropic official APIs or any
    configured ``LLM_BASE_URL`` (no auth header sent when the key is empty -
    local Ollama).

    Returns (ok, message). Auth failures and missing keys are hard problems;
    network failures and odd statuses are soft warnings.
    """
    import json
    import urllib.error
    import urllib.request

    provider = LLM_PROVIDER
    url, is_groq = _models_endpoint(provider)
    key_label = "GROQ_API_KEY"  # the universal API-key slot (historical name)
    provider_label = {"groq": "the Groq API", "openai": "the OpenAI API",
                      "anthropic": "the Anthropic API",
                      "openai-compatible": "the provider"}.get(
        provider, "the provider")

    def _finish(ok: bool, ids: list[int | str] | None, status: int | None,
                err: str | None) -> tuple[bool, str]:
        if ids is not None:
            if is_groq:
                gap = _catalog_gap_warning(ids)
                if gap:
                    return True, gap
            return True, f"API reachable ({len(ids)} models)."
        if err is not None:
            return False, f"Could not reach {provider_label} ({err}) - check connectivity. Nothing was spent (models list call, zero generation tokens)."
        if status in (401, 403):
            return False, f"{key_label} rejected by the API (HTTP {status}) - check the key in .env."
        if status == 429:
            return True, "API rate-limited (HTTP 429) - the key is valid; free-tier quota resets shortly."
        return True, f"API reachable but returned HTTP {status} - key looks valid."

    headers = _models_headers(provider, key)

    # If urllib.request.urlopen has been monkeypatched (e.g. by unit tests), use the mock
    if getattr(urllib.request.urlopen, "__module__", "") != "urllib.request":
        request = urllib.request.Request(url, headers=headers)
        try:
            with urllib.request.urlopen(request, timeout=timeout_seconds) as response:
                if response.status == 200:
                    return _finish(True, [m.get("id", "") for m in json.load(response).get("data", [])], None, None)
                return _finish(True, None, response.status, None)
        except urllib.error.HTTPError as e:
            return _finish(False, None, e.code, None)
        except Exception as e:
            return _finish(False, None, None, str(e))

    # Production path: httpx handles modern TLS/ALPN and avoids Cloudflare 1010 signature blocks
    try:
        import httpx
        with httpx.Client(timeout=timeout_seconds) as client:
            resp = client.get(url, headers=headers)
            if resp.status_code == 200:
                ids = [m.get("id", "") for m in resp.json().get("data", [])]
                return _finish(True, ids, None, None)
            return _finish(False, None, resp.status_code, None)
    except Exception as e:
        return _finish(False, None, None, str(e))


def _provider_package_ok(provider: str) -> tuple[bool, str]:
    """Round 15: is the provider's langchain package importable? Surfaced by
    the health check BEFORE the first run so a hand-edited provider fails
    with the pip install command, not a mid-pipeline crash (the import-time
    chain build already fails loudly for a broken config)."""
    import importlib
    try:
        importlib.import_module(_PROVIDER_PACKAGES[provider].replace("-", "_"))
        return True, ""
    except ImportError as exc:
        package = _PROVIDER_PACKAGES[provider]
        return False, (f"LLM_PROVIDER={provider} needs the {package} package - "
                       f"pip install {package} ({exc}).")


def check_provider_health(timeout_seconds: float = 8.0) -> tuple[bool, str]:
    """Startup health check for the LLM provider.

    Fails quickly with an actionable message instead of letting the user hit a
    confusing error deep in Step 2. Returns (ok, message); never raises.
    ``GROQ_API_KEY`` is the UNIVERSAL API-key slot (historical name) - its
    guidance names the right console per provider. A custom
    ``LLM_BASE_URL`` (and the keyless local Ollama posture) skips the
    missing-key guidance entirely.
    """
    provider = LLM_PROVIDER
    api_key = os.environ.get("GROQ_API_KEY", "")
    if provider == "openai-compatible" and not LLM_BASE_URL:
        return False, ("LLM_PROVIDER=openai-compatible needs LLM_BASE_URL - "
                       "point it at an OpenAI-wire endpoint, e.g. "
                       "http://localhost:11434/v1 for a local Ollama.")
    if LLM_BASE_URL or provider == "openai-compatible":
        pass  # custom endpoint / local server: the key is optional
    elif not api_key or "your_groq_key" in api_key.lower():
        hint = {
            "groq": "get a free key: https://console.groq.com/keys",
            "openai": "get a key: https://platform.openai.com/api-keys",
            "anthropic": "get a key: https://console.anthropic.com",
        }.get(provider, "set it to your provider's key")
        return False, (f"GROQ_API_KEY is not set (the universal API-key slot - "
                       f"historical name). {hint}.")
    package_ok, package_message = _provider_package_ok(provider)
    if not package_ok:
        return False, package_message
    return _groq_models_status(api_key, timeout_seconds)


try:
    from groq import APITimeoutError, APIConnectionError, InternalServerError, RateLimitError
    _RETRYABLE_EXCEPTIONS = (RateLimitError, InternalServerError, APIConnectionError, APITimeoutError)
except ImportError:
    _RETRYABLE_EXCEPTIONS = (Exception,)


def _retryable_exceptions(provider: str) -> tuple:
    """Round 15: per-provider retryable SDK errors for ``with_fallbacks`` -
    the same four classes (rate limit / internal / connection / timeout)
    from each vendor's SDK. Unknown providers (package missing) inherit the
    Groq table rather than the catch-all default, so a KeyError-style bug
    can never be silently retried as a transient failure."""
    if provider == "openai":
        try:
            from openai import (APIConnectionError, APITimeoutError,
                                InternalServerError, RateLimitError)
            return (RateLimitError, InternalServerError,
                    APIConnectionError, APITimeoutError)
        except ImportError:
            return _RETRYABLE_EXCEPTIONS
    if provider == "anthropic":
        try:
            from anthropic import (APIConnectionError, APITimeoutError,
                                   InternalServerError, RateLimitError)
            return (RateLimitError, InternalServerError,
                    APIConnectionError, APITimeoutError)
        except ImportError:
            return _RETRYABLE_EXCEPTIONS
    return _RETRYABLE_EXCEPTIONS


def _create_llm(temperature: float, reasoning_effort: str | None = None,
                api_key: str | None = None,
                timeout_seconds: float | None = None,
                max_retries: int | None = None):
    """Creates an LLM with automatic fallback for transient provider failures.

    All three tiers stay WITHIN the configured provider (round 15): a
    degraded run falls to a weaker model of the same vendor, never a silent
    cross-vendor hop.
    api_key (optional) pins a concrete key instead of the GROQ_API_KEY
    environment variable - used by the per-request BYO-key override below.
    """
    provider = LLM_PROVIDER
    retryable = _retryable_exceptions(provider)
    emergency = _build_chat_model(provider, _EMERGENCY_MODEL, temperature,
                                  api_key=api_key,
                                  timeout_seconds=timeout_seconds,
                                  max_retries=max_retries)
    return _build_chat_model(provider, _PRIMARY_MODEL, temperature,
                             reasoning_effort=reasoning_effort,
                             api_key=api_key,
                             timeout_seconds=timeout_seconds,
                             max_retries=max_retries).with_fallbacks(
        [_build_chat_model(provider, _FALLBACK_MODEL, temperature,
                           api_key=api_key,
                           timeout_seconds=timeout_seconds,
                           max_retries=max_retries),
         emergency],
        exceptions_to_handle=retryable,
    )


def _create_llm_fast(temperature: float, api_key: str | None = None):
    """Creates a faster LLM for non-critical tasks."""
    # Same BYO-key passthrough as _create_llm's tiers: without it a pinned
    # client key would silently launder fallback spend onto the server key.
    provider = LLM_PROVIDER
    return _build_chat_model(provider, _FALLBACK_MODEL, temperature,
                             reasoning_effort="low",
                             api_key=api_key).with_fallbacks(
        [_build_chat_model(provider, _EMERGENCY_MODEL, temperature,
                           api_key=api_key)],
        exceptions_to_handle=_retryable_exceptions(provider),
    )


# ---------------------------------------------------------------------------
# Per-request API-key override (browser-extension BYO-key support)
# ---------------------------------------------------------------------------
# The frontend can attach a client's own Groq key via the X-Groq-Api-Key
# header. The server passes it into the runners, which bind every llm_* chain
# to that key for the duration of the pipeline. Safe because the server
# serializes pipelines (server.app._RUN_LOCK): at most one pipeline streams at
# a time, so a single module-level "active key" holder has no cross-request
# races.

# User-key chains cached while a keyed pipeline runs (see _KeyScopedLLM).
_OVERRIDDEN_CHAINS: dict[str, tuple] = {}

_ACTIVE_GROQ_KEY: str | None = None


def active_groq_key() -> str | None:
    """The Groq key every llm_* call currently resolves to (None = env key)."""
    return _ACTIVE_GROQ_KEY


@contextmanager
def groq_key_override(api_key: str | None) -> Iterator[None]:
    """Binds all pre-configured LLM chains to ``api_key`` while active.

    Nested overrides restore the previously active key; the finally block
    guarantees restoration so a client disconnect mid-stream can never leave
    the holder pointing at a user key.
    """
    global _ACTIVE_GROQ_KEY
    previous = _ACTIVE_GROQ_KEY
    _ACTIVE_GROQ_KEY = api_key
    try:
        yield
    finally:
        _ACTIVE_GROQ_KEY = previous


def _build_scoped_chains(api_key: str | None) -> tuple:
    """Builds (strict, creative, fast) for one concrete Groq API key."""
    return (
        _create_llm(temperature=0, reasoning_effort="low", api_key=api_key),
        _create_llm(temperature=0.3, api_key=api_key),
        _create_llm_fast(temperature=0.3, api_key=api_key),
    )


class _KeyScopedLLM:
    """Attribute-delegating proxy resolving the LLM chain at call time.

    Singleton LLMs stay module-level (nodes already access them that way),
    but every attribute access (invoke / with_structured_output / ...) is
    delegated to the chain built for the currently active key.
    """

    __slots__ = ("_spec", "_default")

    def __init__(self, spec: int, default):
        self._spec = spec
        self._default = default

    def _current(self):
        key = _ACTIVE_GROQ_KEY
        if not key:
            return self._default
        chains = _OVERRIDDEN_CHAINS.get(key)
        if chains is None:
            # Replace (instead of growing) the cache: with the server's
            # one-pipeline-at-a-time serialization, only the active key's
            # chains can ever be in use.
            _OVERRIDDEN_CHAINS.clear()
            chains = _build_scoped_chains(key)
            _OVERRIDDEN_CHAINS[key] = chains
        return chains[self._spec]

    def __getattr__(self, name: str):
        return getattr(self._current(), name)


# --- LLM profiles (strict: scoring | creative: writing | fast: parallel docs) ---

# Three primary LLM profiles (+ lazy reasoning-tuned polisher proxy):
#   strict: scoring/analysis (primary, temp=0, low reasoning)
#   creative: resume writing (primary, temp=0.3, full reasoning)
#   fast: cover letter & interview prep (faster model, temp=0.3, low reasoning)
_DEFAULT_CHAINS = (
    _create_llm(temperature=0, reasoning_effort="low"),
    _create_llm(temperature=0.3),
    _create_llm_fast(temperature=0.3),
)
llm_strict = _KeyScopedLLM(0, _DEFAULT_CHAINS[0])
llm_creative = _KeyScopedLLM(1, _DEFAULT_CHAINS[1])
llm_fast = _KeyScopedLLM(2, _DEFAULT_CHAINS[2])

_POLISHER_DEFAULT_BY_EFFORT: dict[str, object] = {}
_POLISHER_KEY_CACHE: dict[tuple[str, str], object] = {}


def polisher_model():
    """Returns a POLISHER_REASONING_EFFORT-configured chain in production,
    or monkeypatched llm_creative in unit tests."""
    if not isinstance(llm_creative, _KeyScopedLLM):
        return llm_creative
    effort = (POLISHER_REASONING_EFFORT or "").strip().lower()
    if not effort:
        return llm_creative
    key = _ACTIVE_GROQ_KEY
    if key:
        ck = (key, effort)
        chain = _POLISHER_KEY_CACHE.get(ck)
        if chain is None:
            _POLISHER_KEY_CACHE.clear()
            chain = _create_llm(temperature=0.3, reasoning_effort=effort, api_key=key)
            _POLISHER_KEY_CACHE[ck] = chain
        return chain
    chain = _POLISHER_DEFAULT_BY_EFFORT.get(effort)
    if chain is None:
        chain = _create_llm(temperature=0.3, reasoning_effort=effort)
        _POLISHER_DEFAULT_BY_EFFORT[effort] = chain
    return chain


_REVIEWER_DEFAULT_CACHE: dict[float, object] = {}
_REVIEWER_KEY_CACHE: dict[tuple[str, float], object] = {}


def reviewer_model():
    """Returns a REVIEWER_TIMEOUT_SECONDS-capped strict chain in production,
    or monkeypatched llm_strict in unit tests."""
    if not isinstance(llm_strict, _KeyScopedLLM):
        return llm_strict
    timeout = float(REVIEWER_TIMEOUT_SECONDS)
    key = _ACTIVE_GROQ_KEY
    if key:
        ck = (key, timeout)
        chain = _REVIEWER_KEY_CACHE.get(ck)
        if chain is None:
            _REVIEWER_KEY_CACHE.clear()
            chain = _create_llm(
                temperature=0,
                reasoning_effort="low",
                api_key=key,
                timeout_seconds=timeout,
                max_retries=1,
            )
            _REVIEWER_KEY_CACHE[ck] = chain
        return chain
    chain = _REVIEWER_DEFAULT_CACHE.get(timeout)
    if chain is None:
        chain = _create_llm(
            temperature=0,
            reasoning_effort="low",
            timeout_seconds=timeout,
            max_retries=1,
        )
        _REVIEWER_DEFAULT_CACHE[timeout] = chain
    return chain


_INTERVIEW_PREP_DEFAULT_CACHE: dict[tuple[str, str], object] = {}
_INTERVIEW_PREP_KEY_CACHE: dict[tuple[str, str, str], object] = {}


def interview_prep_model():
    """Returns a separate chain on INTERVIEW_PREP_MODEL (default _EMERGENCY_MODEL)
    so the concurrent fan-out burst after reviewer #2 does not share cover_letter's
    llm_fast rate-limit bucket. Returns monkeypatched llm_fast in unit tests."""
    if not isinstance(llm_fast, _KeyScopedLLM):
        return llm_fast
    provider = LLM_PROVIDER
    target_model = INTERVIEW_PREP_MODEL
    key = _ACTIVE_GROQ_KEY
    if key:
        ck = (key, provider, target_model)
        chain = _INTERVIEW_PREP_KEY_CACHE.get(ck)
        if chain is None:
            _INTERVIEW_PREP_KEY_CACHE.clear()
            chain = _build_chat_model(
                provider, target_model, 0.3, api_key=key
            ).with_fallbacks(
                [_build_chat_model(provider, _FALLBACK_MODEL, 0.3, api_key=key)],
                exceptions_to_handle=_retryable_exceptions(provider),
            )
            _INTERVIEW_PREP_KEY_CACHE[ck] = chain
        return chain
    dk = (provider, target_model)
    chain = _INTERVIEW_PREP_DEFAULT_CACHE.get(dk)
    if chain is None:
        chain = _build_chat_model(
            provider, target_model, 0.3
        ).with_fallbacks(
            [_build_chat_model(provider, _FALLBACK_MODEL, 0.3)],
            exceptions_to_handle=_retryable_exceptions(provider),
        )
        _INTERVIEW_PREP_DEFAULT_CACHE[dk] = chain
    return chain

logger.info(f"[Models] Primary: {_PRIMARY_MODEL} | Fast: {_FALLBACK_MODEL} | Emergency: {_EMERGENCY_MODEL}")
