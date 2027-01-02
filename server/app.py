"""FastAPI backend serving the Vite + React SPA and Chrome side panel extension.

Runtime guarantees:

- lifespan: ``init_output_dirs()`` + ``start_background_cleanup()`` + the
  optional provider startup health check (``SKIP_STARTUP_HEALTHCHECK=1`` opts out).
- Bounded pipeline concurrency: up to ``MAX_CONCURRENT_RUNS`` concurrent runs
  (default ``1``, clamped to ``1..16``) with a waiter queue capped at
  ``_QUEUE_MAX = 5``. Queue waits are streamed to clients as status events.
- Optional basic auth for public deployments (``APP_AUTH_USERNAME`` /
  ``APP_AUTH_PASSWORD``, both required to enable) to gate access and protect
  shared provider quota.

Transport notes:
- Step 1 / Step 2 accept multipart inputs (job description + resume file OR
  pasted text) and respond with a ``text/event-stream`` carrying runner dict
  events (status / warning / error / done / result).
- Artifact downloads validate the session id (UUID), restrict the file to
  a gated allowlist, and resolve strictly inside OUTPUT_ROOT.
"""

import hashlib
import inspect
import json
import math
import os
import secrets
import tempfile
import threading
import time
import traceback
from collections import OrderedDict, deque
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Any, AsyncIterator, Callable, Iterator, Literal
from uuid import UUID, uuid4

import anyio
from fastapi import Depends, FastAPI, File, Form, HTTPException, Path as FastAPIPath, Query, Request, UploadFile
from fastapi.encoders import jsonable_encoder
from fastapi.exceptions import RequestValidationError
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse, JSONResponse, Response
from fastapi.security import HTTPBasic, HTTPBasicCredentials
from pydantic import ValidationError
from starlette.background import BackgroundTask
from starlette.responses import StreamingResponse
from starlette.status import (HTTP_201_CREATED, HTTP_400_BAD_REQUEST,
                              HTTP_402_PAYMENT_REQUIRED, HTTP_403_FORBIDDEN,
                              HTTP_404_NOT_FOUND,
                              HTTP_409_CONFLICT,
                              HTTP_413_CONTENT_TOO_LARGE,
                              HTTP_422_UNPROCESSABLE_CONTENT,
                              HTTP_429_TOO_MANY_REQUESTS,
                              HTTP_503_SERVICE_UNAVAILABLE)

from agent import config as agent_config
from agent import logging_config
from agent.llm_gateway import (
    LOCAL_CLIENT_PROVIDERS,
    ProviderOverride,
    ProviderValidationError,
    SUPPORTED_CLIENT_PROVIDERS,
    check_models_status,
    check_provider_health,
    provider_override,
    validate_client_provider_override,
)
from agent.docx_render import render_review_packet_docx_bytes
from agent.review_packet import (
    build_review_packet,
    build_review_packet_filename,
    polish_review_packet_with_llm,
)
from agent.document_export import (
    DEFAULT_LATEX_TEMPLATE,
    DEFAULT_PAPER_SIZE,
    LATEX_TEMPLATES,
    PAPER_SIZES,
    build_content_disposition,
    export_documents,
)
from agent.review_intake import classify_note_lines, parse_review_decisions
from agent.state import ARTIFACT_KIND_STATE_KEYS, RESULT_PLACEHOLDERS
from agent.triage import normalize_triage_prefs
from server import runners
from server.polar_license import (
    CLIENT_LICENSE_KEY_HEADER,
    CLIENT_TRIAL_ID_HEADER,
    default_trial_tracker,
    load_polar_config,
    validate_polar_license_key,
)
from server.schemas import (
    ApplicationDetailResponse,
    ApplicationListResponse,
    ApplicationStatusFilter,
    ApplicationSummaryResponse,
    ClassifyNotesRequest,
    ClassifyNotesResponse,
    CreateApplicationRequest,
    DebriefCreateRequest,
    DebriefListResponse,
    DebriefQuestionCategory,
    DebriefUpdateRequest,
    DeleteAllDataResponse,
    DeleteApplicationResponse,
    DeleteDebriefResponse,
    DeleteGapPlanResponse,
    DeleteProofItemResponse,
    DeleteResumeProfileResponse,
    GapPlanCreateRequest,
    GapPlanGraduateRequest,
    GapPlanGraduateResponse,
    GapPlanListResponse,
    GapPlanResponse,
    GapPlanUpdateRequest,
    HealthResponse,
    InsightsAnalyticsResponse,
    InsightsBucket,
    InsightsRange,
    InterviewDebriefResponse,
    JourneyInsightsResponse,
    LicenseStatusResponse,
    LicenseValidateRequest,
    ProofItemCreateRequest,
    ProofItemListResponse,
    ProofItemResponse,
    ProofItemUpdateRequest,
    QuestionBankResponse,
    ResumeProfileCreateRequest,
    ResumeProfileListResponse,
    ResumeProfileResponse,
    ResumeProfileSnapshotCreateRequest,
    ResumeProfileSnapshotListResponse,
    ResumeProfileSnapshotResponse,
    ResumeProfileUpdateRequest,
    ReviewPacketRequest,
    ReviewPacketResponse,
    RunStatusResponse,
    TriagePreferencesModel,
    UpdateApplicationRequest,
    VaultMatchRequest,
    VaultMatchResponse,
    WorkspaceBackupImportSummaryResponse,
)
from server.workspace_store import default_workspace_store

# ---------------------------------------------------------------------------
# Pipeline queue: bounded concurrency (MAX_CONCURRENT_RUNS) and waiter cap
# ---------------------------------------------------------------------------

_MAX_CONCURRENT_RUNS_CAP = 16
_QUEUE_MAX = 5          # max waiters queued for a free pipeline slot
_QUEUE_LEN = 0          # current waiters holding a queue slot
_QUEUE_LOCK = threading.Lock()


def _max_concurrent_runs_from_env() -> int:
    raw = os.environ.get("MAX_CONCURRENT_RUNS", "").strip()
    if not raw:
        return 1
    try:
        parsed = int(raw)
    except ValueError:
        return 1
    if parsed <= 0:
        return 1
    return min(parsed, _MAX_CONCURRENT_RUNS_CAP)


class _PipelineSlotPool:
    """Bounded, Lock-compatible pool of concurrent pipeline execution slots."""

    def __init__(self) -> None:
        self._cond = threading.Condition()
        self._active = 0

    @property
    def capacity(self) -> int:
        return _max_concurrent_runs_from_env()

    def locked(self) -> bool:
        with self._cond:
            return self._active >= self.capacity

    def acquire(self, blocking: bool = True, timeout: float = -1) -> bool:
        with self._cond:
            if not blocking:
                if self._active < self.capacity:
                    self._active += 1
                    return True
                return False
            deadline = None if timeout is None or timeout < 0 else (time.monotonic() + timeout)
            while self._active >= self.capacity:
                if deadline is None:
                    self._cond.wait()
                else:
                    remaining = deadline - time.monotonic()
                    if remaining <= 0:
                        return False
                    self._cond.wait(timeout=remaining)
            self._active += 1
            return True

    def release(self) -> None:
        with self._cond:
            if self._active <= 0:
                raise RuntimeError("release unlocked pipeline slot")
            self._active -= 1
            self._cond.notify_all()


_RUN_LOCK = _PipelineSlotPool()


# Item 8: per-app rate guard for the regenerate endpoint (app_id -> last attempt).
_REGEN_LIMITS: dict[int, float] = {}
_REGEN_LIMITS_LOCK = threading.Lock()
_REGEN_LIMIT_PER_APP_SECONDS = 60.0

_RATE_LIMIT_WINDOW_SECONDS = 60.0


class _SlidingWindowRateLimiter:
    """Bounded per-(bucket, ip) sliding-window limiter using monotonic time."""

    def __init__(self, max_keys: int = 4096) -> None:
        self._max_keys = max(1, int(max_keys))
        self._hits: OrderedDict[str, deque[float]] = OrderedDict()
        self._lock = threading.Lock()

    def allow(
        self,
        key: str,
        limit: int,
        window_seconds: float = _RATE_LIMIT_WINDOW_SECONDS,
        now: float | None = None,
    ) -> tuple[bool, int]:
        ts = time.monotonic() if now is None else now
        cutoff = ts - window_seconds
        with self._lock:
            dq = self._hits.get(key)
            if dq is None:
                while len(self._hits) >= self._max_keys:
                    self._hits.popitem(last=False)
                dq = deque()
                self._hits[key] = dq
            else:
                self._hits.move_to_end(key)
            while dq and dq[0] <= cutoff:
                dq.popleft()
            if len(dq) >= limit:
                retry_after = max(1, math.ceil((dq[0] + window_seconds) - ts))
                return False, retry_after
            dq.append(ts)
            return True, 0

    def reset(self) -> None:
        with self._lock:
            self._hits.clear()


def _trusted_proxy_hops() -> int:
    raw = os.environ.get("TRUSTED_PROXY_HOPS", "").strip()
    if raw:
        try:
            hops = int(raw)
        except ValueError:
            return 0
        return hops if hops >= 0 else 0
    return 1 if os.environ.get("K_SERVICE", "").strip() else 0


def _client_ip(request: Request) -> str:
    """Resolve client IP from the rightmost trusted X-Forwarded-For hop so
    spoofed leftmost prefixes cannot bypass per-IP rate limits."""
    hops_trusted = _trusted_proxy_hops()
    if hops_trusted > 0:
        xff_values = request.headers.getlist("x-forwarded-for")
        entries = [
            part.strip()
            for header_val in xff_values
            for part in header_val.split(",")
            if part.strip()
        ]
        if len(entries) >= hops_trusted:
            return entries[-hops_trusted][:64]
    host = request.client.host if request.client else ""
    return (host or "unknown")[:64]


def _rate_limit_from_env(env_var: str, default_limit: int) -> int:
    raw = os.environ.get(env_var, "").strip()
    if not raw:
        return default_limit
    try:
        parsed = int(raw)
    except ValueError:
        return default_limit
    return parsed if parsed > 0 else default_limit


def _enforce_ip_rate_limit(
    request: Request,
    bucket: str,
    env_var: str,
    default_limit: int,
) -> None:
    limiter: _SlidingWindowRateLimiter | None = getattr(request.app.state, "rate_limiter", None)
    if limiter is None:
        return
    limit = _rate_limit_from_env(env_var, default_limit)
    key = f"{bucket}:{_client_ip(request)}"
    allowed, retry_after = limiter.allow(key, limit, _RATE_LIMIT_WINDOW_SECONDS)
    if not allowed:
        raise APIHTTPException(
            HTTP_429_TOO_MANY_REQUESTS,
            "Rate limit exceeded. Try again shortly.",
            code="RATE_LIMITED",
            headers={"Retry-After": str(retry_after)},
        )


def reset_rate_limits(target_app: FastAPI | None = None) -> None:
    instance = app if target_app is None else target_app
    limiter = getattr(instance.state, "rate_limiter", None)
    if limiter is not None:
        limiter.reset()

_UPLOAD_SUFFIXES = {".pdf", ".docx"}
_ARTIFACT_CONTENT_TYPES = {
    ".pdf": "application/pdf",
    ".docx": "application/vnd.openxmlformats-officedocument.wordprocessingml.document",
    ".tex": "text/x-tex",
    ".html": "text/html",
}

# Optional basic auth (both env vars required to enable, read once at import)
def _load_auth() -> tuple[str, str] | None:
    user = os.environ.get("APP_AUTH_USERNAME")
    password = os.environ.get("APP_AUTH_PASSWORD")
    return (user, password) if user and password else None


AUTH_CREDENTIALS = _load_auth()


# Headers carrying client-supplied BYOK credentials and provider selection.
_CLIENT_GROQ_KEY_HEADER = "X-Groq-Api-Key"
_CLIENT_LLM_PROVIDER_HEADER = "X-LLM-Provider"
_CLIENT_LLM_API_KEY_HEADER = "X-LLM-Api-Key"
_CLIENT_LLM_MODEL_HEADER = "X-LLM-Model"
_CLIENT_LLM_BASE_URL_HEADER = "X-LLM-Base-Url"
_IDEMPOTENCY_KEY_HEADER = "Idempotency-Key"

_STATUS_DEFAULT_CODES = {
    400: "INVALID_INPUT",
    401: "UNAUTHORIZED",
    402: "LICENSE_REQUIRED",
    403: "FORBIDDEN",
    404: "NOT_FOUND",
    409: "CONFLICT",
    413: "PAYLOAD_TOO_LARGE",
    422: "VALIDATION_ERROR",
    429: "RATE_LIMITED",
    500: "INTERNAL_ERROR",
    503: "LICENSE_VERIFICATION_UNAVAILABLE",
}


class APIHTTPException(HTTPException):
    """Structured HTTP error carrying a stable machine code alongside ``detail``."""

    def __init__(
        self,
        status_code: int,
        detail: str,
        *,
        code: str | None = None,
        details: Any = None,
        headers: dict[str, str] | None = None,
    ) -> None:
        super().__init__(status_code=status_code, detail=detail, headers=headers)
        self.code = code or _STATUS_DEFAULT_CODES.get(status_code, "INTERNAL_ERROR")
        self.details = details


def _error_body(code: str, message: str, *, details: Any = None, detail: Any = None) -> dict[str, Any]:
    return {
        "error": {
            "code": code,
            "message": message,
            "details": details,
        },
        "detail": message if detail is None else detail,
    }


def _cleanup_paths(paths: list[str]) -> None:
    for path in paths:
        try:
            os.unlink(path)
        except OSError:
            pass


def _parse_idempotency_key(request: Request) -> str | None:
    """Validate optional ``Idempotency-Key`` header at the API boundary."""
    for header_name, raw_val in request.headers.items():
        if header_name.lower() == _IDEMPOTENCY_KEY_HEADER.lower():
            key = raw_val.strip()
            if not key or len(key) > 255:
                raise APIHTTPException(
                    HTTP_400_BAD_REQUEST,
                    "Idempotency-Key must be a non-empty string up to 255 characters.",
                    code="INVALID_IDEMPOTENCY_KEY",
                )
            return key
    return None


def _hash_step_request(
    endpoint: str,
    fields: dict[str, Any],
    resume_path: str | None,
) -> str:
    """Compute a deterministic SHA-256 fingerprint over form fields + uploaded bytes."""
    h = hashlib.sha256()
    canonical = json.dumps({"endpoint": endpoint, "fields": fields}, sort_keys=True, ensure_ascii=False)
    h.update(canonical.encode("utf-8"))
    if resume_path:
        h.update(b"|file:")
        with open(resume_path, "rb") as fh:
            while chunk := fh.read(64 * 1024):
                h.update(chunk)
    else:
        h.update(b"|nofile")
    return h.hexdigest()


def _claim_or_replay_idempotency(
    key: str,
    endpoint: str,
    request_hash: str,
    temp_paths: list[str],
    terminal_event: str,
) -> StreamingResponse | None:
    """Atomically claim ``key`` or turn duplicate states into replay / 409 / 422."""
    claim = default_workspace_store().claim_idempotency_key(key, endpoint, request_hash)
    if claim.status == "acquired":
        return None

    _cleanup_paths(temp_paths)

    if claim.status == "succeeded" and claim.response is not None:
        return StreamingResponse(
            iter([_sse_line(terminal_event, claim.response)]),
            media_type="text/event-stream",
            headers={**_SSE_HEADERS, "Idempotency-Replayed": "true"},
        )
    if claim.status == "payload_mismatch":
        raise APIHTTPException(
            HTTP_422_UNPROCESSABLE_CONTENT,
            "Idempotency key reused with a different payload.",
            code="IDEMPOTENCY_KEY_REUSED",
        )
    if claim.status == "in_progress":
        raise APIHTTPException(
            HTTP_409_CONFLICT,
            "A request with this Idempotency-Key is currently in progress.",
            code="IDEMPOTENCY_KEY_IN_FLIGHT",
            headers={"Retry-After": "5"},
        )
    if claim.status == "failed":
        raise APIHTTPException(
            HTTP_409_CONFLICT,
            f"Previous request for this Idempotency-Key failed: {claim.error_message}",
            code="IDEMPOTENCY_PREVIOUSLY_FAILED",
        )
    raise APIHTTPException(
        HTTP_409_CONFLICT,
        f"Previous request outcome is unknown ({claim.error_message}). Use a fresh Idempotency-Key if safe to re-run.",
        code="IDEMPOTENCY_OUTCOME_UNKNOWN",
    )


def _client_groq_key(request: Request) -> str | None:
    """Reads (and sanity-caps) the optional client Groq key from a request."""
    key = (request.headers.get(_CLIENT_GROQ_KEY_HEADER) or "").strip()
    # Cap beyond any realistic key length: untrusted input should never reach
    # the LLM client constructor unchecked.
    return key[:512] if key else None


def _client_llm_override(request: Request) -> ProviderOverride | None:
    """Validate optional multi-provider BYOK headers with SSRF allowlisting."""
    raw_provider = request.headers.get(_CLIENT_LLM_PROVIDER_HEADER)
    clean_provider = (raw_provider or "").strip().lower()
    raw_key = request.headers.get(_CLIENT_LLM_API_KEY_HEADER)
    if not (raw_key or "").strip() and clean_provider in ("", "groq"):
        raw_key = request.headers.get(_CLIENT_GROQ_KEY_HEADER)
    raw_model = request.headers.get(_CLIENT_LLM_MODEL_HEADER)
    raw_base_url = request.headers.get(_CLIENT_LLM_BASE_URL_HEADER)
    try:
        return validate_client_provider_override(
            provider=raw_provider,
            api_key=raw_key,
            model=raw_model,
            base_url=raw_base_url,
        )
    except ProviderValidationError as exc:
        raise APIHTTPException(
            HTTP_400_BAD_REQUEST,
            exc.message,
            code=exc.code,
        ) from None


def _parse_weak_spot_questions(raw_json: str) -> list[str]:
    text = (raw_json or "").strip()
    if not text:
        return []
    if len(text) > 4000:
        raise APIHTTPException(
            HTTP_422_UNPROCESSABLE_CONTENT,
            "weak_spot_questions_json exceeds size limit.",
            code="VALIDATION_ERROR",
        )
    try:
        def _reject_const(val: str) -> None:
            raise ValueError(f"Invalid JSON constant: {val}")
        parsed = json.loads(text, parse_constant=_reject_const)
    except (json.JSONDecodeError, ValueError, RecursionError):
        raise APIHTTPException(
            HTTP_422_UNPROCESSABLE_CONTENT,
            "weak_spot_questions_json must be a JSON array of strings.",
            code="VALIDATION_ERROR",
        ) from None
    if not isinstance(parsed, list):
        raise APIHTTPException(
            HTTP_422_UNPROCESSABLE_CONTENT,
            "weak_spot_questions_json must be a JSON array of strings.",
            code="VALIDATION_ERROR",
        )
    out: list[str] = []
    for item in parsed:
        if not isinstance(item, str):
            raise APIHTTPException(
                HTTP_422_UNPROCESSABLE_CONTENT,
                "weak_spot_questions_json must be a JSON array of strings.",
                code="VALIDATION_ERROR",
            )
        cleaned = item.strip()[:240]
        if cleaned:
            out.append(cleaned)
            if len(out) >= 5:
                break
    return out


def _client_license_key(request: Request) -> str | None:
    """Reads (and sanity-caps) the optional client Polar license key."""
    key = (request.headers.get(CLIENT_LICENSE_KEY_HEADER) or "").strip()
    return key[:256] if key else None


def _trial_client_ip(request: Request) -> str | None:
    ip = _client_ip(request)
    if not ip or ip.lower() == "unknown":
        return None
    return ip


def _client_trial_id(request: Request) -> str:
    """Resolve a bounded anonymous trial identifier using trusted proxy IP fallback."""
    raw = (request.headers.get(CLIENT_TRIAL_ID_HEADER) or "").strip()
    if raw:
        return raw[:128]
    ip = _trial_client_ip(request)
    if ip:
        return ip[:128]
    return "anonymous"


def _build_license_status(
    request: Request,
    *,
    license_key_override: str | None = None,
    force_validate: bool = False,
) -> dict[str, Any]:
    cfg = load_polar_config()
    trial_id = _client_trial_id(request)
    client_ip = _trial_client_ip(request)
    tracker = default_trial_tracker()
    raw_used, remaining = tracker.status(
        trial_id,
        cfg.trial_runs_limit,
        client_ip=client_ip,
        ip_limit=cfg.trial_ip_limit,
    )
    used = max(raw_used, cfg.trial_runs_limit - remaining) if cfg.trial_runs_limit > 0 else raw_used
    key = (
        license_key_override.strip()
        if license_key_override is not None
        else (_client_license_key(request) or "")
    )
    if key:
        check = validate_polar_license_key(key, config=cfg)
        return {
            "required": cfg.required,
            "environment": cfg.environment,
            "organization_id": cfg.organization_id,
            "unlocked": check.valid if (force_validate or cfg.required) else True,
            "status": check.status,
            "message": check.message,
            "display_key": check.display_key,
            "expires_at": check.expires_at,
            "trial_runs_used": used,
            "trial_runs_limit": cfg.trial_runs_limit,
            "trial_runs_remaining": remaining,
            "checkout_url": cfg.checkout_url,
        }
    if not cfg.required:
        return {
            "required": False,
            "environment": cfg.environment,
            "organization_id": cfg.organization_id,
            "unlocked": True,
            "status": "not_required",
            "message": "License check is optional on this server.",
            "display_key": None,
            "expires_at": None,
            "trial_runs_used": used,
            "trial_runs_limit": cfg.trial_runs_limit,
            "trial_runs_remaining": remaining,
            "checkout_url": cfg.checkout_url,
        }
    unlocked = remaining > 0
    return {
        "required": True,
        "environment": cfg.environment,
        "organization_id": cfg.organization_id,
        "unlocked": unlocked,
        "status": "trial" if unlocked else "required",
        "message": (
            f"{remaining} of {cfg.trial_runs_limit} free trial "
            f"{'run' if remaining == 1 else 'runs'} remaining."
            if unlocked
            else "Free trial runs used. Enter a Polar license key to continue."
        ),
        "display_key": None,
        "expires_at": None,
        "trial_runs_used": used,
        "trial_runs_limit": cfg.trial_runs_limit,
        "trial_runs_remaining": remaining,
        "checkout_url": cfg.checkout_url,
    }


def _enforce_step1_access(request: Request, llm_override: ProviderOverride | None) -> None:
    """Require a BYOK or server key and pre-check license/trial status without consuming quota."""
    client_has_key = bool(
        llm_override
        and (llm_override.api_key or llm_override.provider in LOCAL_CLIENT_PROVIDERS)
    )
    if not client_has_key and not agent_config.server_has_llm_key():
        raise APIHTTPException(
            HTTP_400_BAD_REQUEST,
            "Add your API key in Settings (free Groq or Gemini keys work) to run Canto.",
            code="API_KEY_REQUIRED",
        )
    if not client_has_key:
        cfg = load_polar_config()
        if cfg.required:
            key = _client_license_key(request)
            if key:
                check = validate_polar_license_key(key, config=cfg)
                if check.valid:
                    return
                if check.status == "upstream_error":
                    raise APIHTTPException(
                        HTTP_503_SERVICE_UNAVAILABLE,
                        check.message,
                        code="LICENSE_VERIFICATION_UNAVAILABLE",
                        details={"checkout_url": cfg.checkout_url},
                    )
                raise APIHTTPException(
                    HTTP_403_FORBIDDEN,
                    check.message,
                    code="LICENSE_INVALID",
                    details={"status": check.status, "checkout_url": cfg.checkout_url},
                )
            if (
                default_trial_tracker().remaining(
                    _client_trial_id(request),
                    cfg.trial_runs_limit,
                    client_ip=_trial_client_ip(request),
                    ip_limit=cfg.trial_ip_limit,
                )
                <= 0
            ):
                raise APIHTTPException(
                    HTTP_402_PAYMENT_REQUIRED,
                    "Your free trial runs are used. Enter a Polar license key in Settings or get a lifetime license.",
                    code="LICENSE_REQUIRED",
                    details={
                        "trial_runs_limit": cfg.trial_runs_limit,
                        "checkout_url": cfg.checkout_url,
                    },
                )


def _enforce_step2_license(
    request: Request,
) -> tuple[Callable[[], None] | None, Callable[[], None] | None]:
    """Gate Step 2 compute with atomic trial reservations when license enforcement is on."""
    cfg = load_polar_config()
    if not cfg.required:
        return None, None
    key = _client_license_key(request)
    if key:
        check = validate_polar_license_key(key, config=cfg)
        if check.valid:
            return None, None
        if check.status == "upstream_error":
            raise APIHTTPException(
                HTTP_503_SERVICE_UNAVAILABLE,
                check.message,
                code="LICENSE_VERIFICATION_UNAVAILABLE",
                details={"checkout_url": cfg.checkout_url},
            )
        raise APIHTTPException(
            HTTP_403_FORBIDDEN,
            check.message,
            code="LICENSE_INVALID",
            details={"status": check.status, "checkout_url": cfg.checkout_url},
        )
    trial_id = _client_trial_id(request)
    client_ip = _trial_client_ip(request)
    tracked_ip = client_ip if cfg.trial_ip_limit > 0 else None
    tracker = default_trial_tracker()
    if tracker.reserve(
        trial_id,
        cfg.trial_runs_limit,
        client_ip=tracked_ip,
        ip_limit=cfg.trial_ip_limit,
    ):
        return (
            lambda: tracker.commit_reservation(trial_id, client_ip=tracked_ip),
            lambda: tracker.release_reservation(trial_id, client_ip=tracked_ip),
        )
    raise APIHTTPException(
        HTTP_402_PAYMENT_REQUIRED,
        "Your free trial runs are used. Enter a Polar license key in Settings or get a lifetime license.",
        code="LICENSE_REQUIRED",
        details={
            "trial_runs_limit": cfg.trial_runs_limit,
            "checkout_url": cfg.checkout_url,
        },
    )


def _edge_limits() -> dict:
    """Item 8: HTTP-edge size limits + the pipeline deadline, surfaced so the
    UI can show users the allowed character counts before they hit a 413."""
    return {
        "resume_chars": agent_config.MAX_RESUME_CHARS,
        "job_chars": agent_config.MAX_JOB_CHARS,
        "notes_chars": agent_config.MAX_NOTES_CHARS,
        "pipeline_timeout_seconds": agent_config.MAX_PIPELINE_TIMEOUT_SECONDS,
    }


def _health_with_url_import(payload: dict) -> dict:
    """Add the URL-import configuration the UI needs to tell the truth.

    Health is also the config surface for the job-URL panel: whether import
    is enabled and which domains are allowed. No secrets - just the opt-in
    allowlist read at process start.
    """
    cfg = load_polar_config()
    profile_enabled = default_workspace_store()._is_profile_enabled()
    return {
        **payload,
        "url_import": {
            "enabled": bool(agent_config.ALLOWED_JOB_URL_DOMAINS),
            "allowed_domains": sorted(agent_config.ALLOWED_JOB_URL_DOMAINS),
        },
        "limits": _edge_limits(),
        "license": {
            "required": cfg.required,
            "trial_runs_limit": cfg.trial_runs_limit,
            "checkout_url": cfg.checkout_url,
            "organization_id": cfg.organization_id,
            "environment": cfg.environment,
        },
        "llm": {
            "default_provider": agent_config.LLM_PROVIDER,
            "local_providers_enabled": agent_config.local_llm_providers_allowed(),
            "supported_providers": list(SUPPORTED_CLIENT_PROVIDERS),
        },
        "storage": {
            "profile_enabled": profile_enabled,
            "mode": "local_sqlite" if profile_enabled else "stateless",
        },
    }


_security = HTTPBasic(auto_error=False)


def require_auth(
    credentials: HTTPBasicCredentials | None = Depends(_security),
) -> None:
    """Basic auth dependency - open access when APP_AUTH_* is not configured."""
    if AUTH_CREDENTIALS is None:
        return
    if credentials is None:
        raise APIHTTPException(
            status_code=401,
            detail="Unauthorized",
            code="UNAUTHORIZED",
            headers={"WWW-Authenticate": "Basic realm=canto"},
        )
    user, password = AUTH_CREDENTIALS
    user_ok = secrets.compare_digest(credentials.username.encode("utf-8"),
                                     user.encode("utf-8"))
    pass_ok = secrets.compare_digest(credentials.password.encode("utf-8"),
                                     password.encode("utf-8"))
    if not (user_ok and pass_ok):
        raise APIHTTPException(
            status_code=401,
            detail="Unauthorized",
            code="UNAUTHORIZED",
            headers={"WWW-Authenticate": "Basic realm=canto"},
        )


def _sse_line(event: str, payload: dict) -> str:
    return f"event: {event}\ndata: {json.dumps(payload, ensure_ascii=False)}\n\n"


def _wrapped_pipeline(
    gen,
    temp_paths: list[str],
    *,
    idempotency_key: str | None = None,
    terminal_event: str | None = None,
    stream_state: dict[str, Any] | None = None,
    on_terminal: Callable[[], None] | None = None,
    on_release: Callable[[], None] | None = None,
):
    """Queues one pipeline run, updates optional idempotency record, and cleans temp uploads.

    Bounded queue semantics: max ``_QUEUE_MAX`` waiters and bounded concurrent
    pipeline slots (``MAX_CONCURRENT_RUNS``). Client-visible waits stream as
    regular status events. On disconnect mid-stream the generator is closed:
    the finally blocks release the slot, transition unresolved idempotency
    keys to ``unknown``, and delete temp files.
    """
    global _QUEUE_LEN
    queued = False
    acquired = False
    full = False
    ahead = 0
    terminal_recorded = False
    terminal_notified = False
    store = default_workspace_store() if idempotency_key else None
    try:
        # Lock order invariant: always acquire _QUEUE_LOCK before _RUN_LOCK._cond.
        # _RUN_LOCK.acquire(blocking=False) enters and releases _cond immediately.
        with _QUEUE_LOCK:
            if _QUEUE_LEN >= _QUEUE_MAX:
                full = True
            else:
                if _QUEUE_LEN == 0:
                    acquired = _RUN_LOCK.acquire(blocking=False)
                if not acquired:
                    _QUEUE_LEN += 1
                    queued = True
                    ahead = _QUEUE_LEN - 1
        if full:
            msg = f"Pipeline queue is full ({_QUEUE_MAX} waiting). Try again shortly."
            if idempotency_key and store is not None:
                store.fail_idempotency_key(idempotency_key, msg)
                terminal_recorded = True
            yield _sse_line("error", {
                "type": "error",
                "code": "QUEUE_FULL",
                "message": msg,
            })
            return

        if not acquired:
            wait_msg = ("Waiting for a free pipeline slot..." if ahead == 0
                        else f"Waiting for a free pipeline slot ({ahead} ahead of you)...")
            yield _sse_line("status", {"type": "status", "message": wait_msg})
            acquired = _RUN_LOCK.acquire()
            with _QUEUE_LOCK:
                _QUEUE_LEN = max(0, _QUEUE_LEN - 1)
            queued = False

        for event in gen:
            etype = event.get("type")
            if idempotency_key and store is not None and not terminal_recorded:
                if terminal_event and etype == terminal_event:
                    store.complete_idempotency_key(idempotency_key, event)
                    terminal_recorded = True
                elif etype == "error":
                    store.fail_idempotency_key(
                        idempotency_key,
                        str(event.get("message") or "Pipeline error"),
                    )
                    terminal_recorded = True
            if terminal_event and etype == terminal_event and on_terminal is not None and not terminal_notified:
                on_terminal()
                terminal_notified = True
            yield _sse_line(etype, event)
    finally:
        try:
            close_gen = getattr(gen, "close", None)
            if callable(close_gen):
                close_gen()
        finally:
            if acquired:
                _RUN_LOCK.release()
            if stream_state is not None:
                with stream_state["lock"]:
                    stream_state["cleaned"] = True
                    stream_state["wrapped_cleaned"] = True
            if on_release is not None and not terminal_notified:
                on_release()
            if idempotency_key and store is not None and not terminal_recorded:
                store.mark_idempotency_unknown(
                    idempotency_key,
                    "Request stream ended before completion.",
                )
            if queued:
                with _QUEUE_LOCK:
                    _QUEUE_LEN = max(0, _QUEUE_LEN - 1)
            _cleanup_paths(temp_paths)


class _StreamExhausted(Exception):
    pass


def _next_or_stop(it: Iterator[str]) -> str:
    try:
        return next(it)
    except StopIteration:
        raise _StreamExhausted from None


async def _async_pipeline_stream(sync_gen: Iterator[str]) -> AsyncIterator[str]:
    it = iter(sync_gen)
    try:
        while True:
            try:
                chunk = await anyio.to_thread.run_sync(_next_or_stop, it)
            except _StreamExhausted:
                return
            yield chunk
    finally:
        close = getattr(it, "close", None)
        if callable(close):
            with anyio.CancelScope(shield=True):
                await anyio.to_thread.run_sync(close)


class _ClosingStreamingResponse(StreamingResponse):
    def __init__(
        self,
        *args: Any,
        on_finally: Callable[[], None] | None = None,
        **kwargs: Any,
    ) -> None:
        super().__init__(*args, **kwargs)
        self._on_finally = on_finally

    async def stream_response(self, send) -> None:
        try:
            await super().stream_response(send)
        finally:
            with anyio.CancelScope(shield=True):
                try:
                    aclose = getattr(self.body_iterator, "aclose", None)
                    if callable(aclose):
                        await aclose()
                finally:
                    if self._on_finally is not None:
                        await anyio.to_thread.run_sync(self._on_finally)


def _pipeline_streaming_response(
    gen,
    temp_paths: list[str],
    *,
    idempotency_key: str | None,
    terminal_event: str,
    on_terminal: Callable[[], None] | None = None,
    on_release: Callable[[], None] | None = None,
) -> StreamingResponse:
    stream_lock = threading.Lock()
    stream_state: dict[str, Any] = {
        "cleaned": False,
        "wrapped_cleaned": False,
        "lock": stream_lock,
    }
    wrapped = _wrapped_pipeline(
        gen,
        temp_paths,
        idempotency_key=idempotency_key,
        terminal_event=terminal_event,
        stream_state=stream_state,
        on_terminal=on_terminal,
        on_release=on_release,
    )

    def _finalize_unstarted_stream() -> None:
        with stream_lock:
            if stream_state["cleaned"]:
                return
            stream_state["cleaned"] = True
        close_error: BaseException | None = None
        try:
            close_wrapped = getattr(wrapped, "close", None)
            if callable(close_wrapped):
                try:
                    close_wrapped()
                except BaseException as exc:
                    close_error = exc
            with stream_lock:
                wrapped_cleaned = bool(stream_state.get("wrapped_cleaned"))
            if not wrapped_cleaned:
                close_gen = getattr(gen, "close", None)
                if callable(close_gen):
                    try:
                        close_gen()
                    except BaseException as exc:
                        if close_error is None:
                            close_error = exc
        finally:
            with stream_lock:
                wrapped_cleaned = bool(stream_state.get("wrapped_cleaned"))
            if not wrapped_cleaned:
                if on_release is not None:
                    on_release()
                if idempotency_key:
                    default_workspace_store().mark_idempotency_unknown(
                        idempotency_key,
                        "Request stream disconnected before completion.",
                    )
                _cleanup_paths(temp_paths)
        if close_error is not None:
            raise close_error

    return _ClosingStreamingResponse(
        _async_pipeline_stream(wrapped),
        media_type="text/event-stream",
        headers=_SSE_HEADERS,
        background=BackgroundTask(_finalize_unstarted_stream),
        on_finally=_finalize_unstarted_stream,
    )


_SSE_HEADERS = {
    "Cache-Control": "no-cache",
    "X-Accel-Buffering": "no",  # disable proxy buffering for live streaming
}


def _save_upload(upload: UploadFile) -> str:
    """Saves an UploadFile into the app-owned uploads dir with its suffix.

    Enforces the type gate and MAX_PDF_BYTES while copying. The caller owns
    cleanup (handled in _wrapped_pipeline's finally).
    """
    suffix = Path(upload.filename or "").suffix.lower()
    if suffix not in _UPLOAD_SUFFIXES:
        raise APIHTTPException(
            HTTP_400_BAD_REQUEST,
            "Unsupported resume file type (PDF or DOCX only).",
            code="UNSUPPORTED_FILE_TYPE",
        )
    max_bytes = agent_config.MAX_PDF_BYTES
    upload_dir = agent_config.OUTPUT_UPLOAD_DIR
    upload_dir.mkdir(mode=0o700, parents=True, exist_ok=True)
    tmp = tempfile.NamedTemporaryFile(delete=False, prefix="resume_upload_",
                                      suffix=suffix, dir=str(upload_dir))
    try:
        written = 0
        with tmp:
            while chunk := upload.file.read(64 * 1024):
                written += len(chunk)
                if written > max_bytes:
                    raise APIHTTPException(
                        HTTP_413_CONTENT_TOO_LARGE,
                        f"Resume file exceeds the {max_bytes // (1024 * 1024)} MB limit.",
                        code="PAYLOAD_TOO_LARGE",
                    )
                tmp.write(chunk)
        return tmp.name
    except BaseException:
        try:
            os.unlink(tmp.name)
        except OSError:
            pass
        raise


def _validate_step_common(job_description: str, resume_text: str,
                          resume_file: UploadFile | None) -> tuple[str, str | None]:
    """Validate common multipart inputs for Step 1 and Step 2 (HTTP 400s / 413s)."""
    if not job_description or not job_description.strip():
        raise APIHTTPException(
            HTTP_400_BAD_REQUEST,
            "Please provide a Job Description (text or URL).",
            code="MISSING_JOB_DESCRIPTION",
        )
    # Item 8: HTTP-edge size caps - the pipeline already caps job_description
    # (runners._capped_job_description); cap the edge so oversized input is
    # rejected with 413 before any work starts.
    if len(job_description) > agent_config.MAX_JOB_CHARS:
        raise APIHTTPException(
            HTTP_413_CONTENT_TOO_LARGE,
            f"Job description exceeds the {agent_config.MAX_JOB_CHARS} "
            "character limit.",
            code="PAYLOAD_TOO_LARGE",
        )
    resume_path = _save_upload(resume_file) if resume_file else None
    if resume_path is None and not (resume_text or "").strip():
        raise APIHTTPException(
            HTTP_400_BAD_REQUEST,
            "Please upload a resume PDF or paste your resume text.",
            code="MISSING_RESUME",
        )
    if resume_path is None and len(resume_text) > agent_config.MAX_RESUME_CHARS:
        raise APIHTTPException(
            HTTP_413_CONTENT_TOO_LARGE,
            f"Resume text exceeds the {agent_config.MAX_RESUME_CHARS} "
            "character limit.",
            code="PAYLOAD_TOO_LARGE",
        )
    return job_description, resume_path


def _safeguard_session(session: str | None) -> str | None:
    """Session ids are UUIDs; anything else is a client bug -> clean 400."""
    if session is None or session == "":
        return None
    try:
        return str(UUID(session))
    except ValueError as exc:
        raise APIHTTPException(
            HTTP_400_BAD_REQUEST,
            "Invalid session id.",
            code="INVALID_SESSION_ID",
        ) from exc


_MAX_SQLITE_INT = (1 << 63) - 1


def _parse_triage_prefs(raw: str) -> dict | None:
    """Validate optional JSON ``triage_prefs`` on Step 1; return None for defaults."""
    if not isinstance(raw, str) or not raw.strip():
        return None
    if len(raw) > 8192:
        raise APIHTTPException(
            HTTP_413_CONTENT_TOO_LARGE,
            "triage_prefs payload exceeds the 8192 character limit.",
            code="PAYLOAD_TOO_LARGE",
        )
    try:
        parsed = json.loads(raw)
    except ValueError:
        raise APIHTTPException(
            HTTP_422_UNPROCESSABLE_CONTENT,
            "triage_prefs must be valid JSON.",
            code="VALIDATION_ERROR",
        ) from None
    if not isinstance(parsed, dict):
        raise APIHTTPException(
            HTTP_422_UNPROCESSABLE_CONTENT,
            "triage_prefs must be a JSON object.",
            code="VALIDATION_ERROR",
        )
    try:
        validated = TriagePreferencesModel.model_validate(parsed)
    except ValidationError as exc:
        errs = jsonable_encoder(exc.errors())
        first = errs[0] if errs else None
        summary = "Invalid triage_prefs."
        if isinstance(first, dict) and first.get("msg"):
            loc = ".".join(str(part) for part in (first.get("loc") or ()))
            summary = f"triage_prefs.{loc}: {first['msg']}" if loc else f"triage_prefs: {first['msg']}"
        raise APIHTTPException(
            HTTP_422_UNPROCESSABLE_CONTENT,
            summary,
            code="VALIDATION_ERROR",
            details=errs,
        ) from None
    return normalize_triage_prefs(validated.model_dump())


def _parse_vault_item_ids(raw: str) -> list[int]:
    """Parse optional JSON array of positive integer Proof Vault item IDs."""
    if not (raw or "").strip():
        return []
    if len(raw) > 4096:
        raise APIHTTPException(
            HTTP_400_BAD_REQUEST,
            "vault_item_ids payload is too large.",
            code="INVALID_INPUT",
        )
    try:
        parsed = json.loads(raw)
    except (ValueError, TypeError) as exc:
        raise APIHTTPException(
            HTTP_400_BAD_REQUEST,
            "vault_item_ids must be a JSON array of positive integers.",
            code="INVALID_INPUT",
        ) from exc
    if not isinstance(parsed, list):
        raise APIHTTPException(
            HTTP_400_BAD_REQUEST,
            "vault_item_ids must be a JSON array of positive integers.",
            code="INVALID_INPUT",
        )
    if len(parsed) > 50:
        raise APIHTTPException(
            HTTP_400_BAD_REQUEST,
            "vault_item_ids cannot contain more than 50 items.",
            code="INVALID_INPUT",
        )
    for item in parsed:
        if (
            not isinstance(item, int)
            or isinstance(item, bool)
            or item < 1
            or item > _MAX_SQLITE_INT
        ):
            raise APIHTTPException(
                HTTP_400_BAD_REQUEST,
                "vault_item_ids must be a JSON array of positive integers.",
                code="INVALID_INPUT",
            )
    return list(dict.fromkeys(parsed))


def _require_profile_enabled(store) -> None:
    """Reject profile-store writes cleanly with 409 when local persistence is off."""
    if not store._is_profile_enabled():
        raise APIHTTPException(
            HTTP_409_CONFLICT,
            "Local profile storage is disabled.",
            code="CONFLICT",
        )


# ---------------------------------------------------------------------------
# App factory / lifespan (ports app.py's __main__ startup block)
# ---------------------------------------------------------------------------

@asynccontextmanager
async def lifespan(app: FastAPI):
    logging_config.setup_logging()
    # Item 9: startup warning when APP_AUTH_* is unset on a non-local bind
    # (docker-compose.yml publishes on 127.0.0.1 by default and sets
    # APP_BIND_HOST=0.0.0.0 inside the container).
    if AUTH_CREDENTIALS is None and agent_config.is_nonlocal_bind():
        bind_host = agent_config.effective_bind_host()
        profile_enabled = default_workspace_store()._is_profile_enabled()
        allow_shared_profile = (
            os.environ.get("ALLOW_SHARED_LOCAL_PROFILE_DB", "").strip().lower()
            in {"1", "true", "yes", "on"}
        )
        if profile_enabled and not allow_shared_profile:
            raise RuntimeError(
                "Refusing to start unauthenticated on a non-local bind with PROFILE_DB_PATH enabled. "
                "Set PROFILE_DB_PATH=off for stateless hosted mode, configure "
                "APP_AUTH_USERNAME/APP_AUTH_PASSWORD, or set ALLOW_SHARED_LOCAL_PROFILE_DB=1 "
                "only behind localhost port-forwarding."
            )
        print("[Auth] WARNING: APP_AUTH_USERNAME/APP_AUTH_PASSWORD are not "
              "set and the server is bound to a non-local address "
              f"({bind_host}); anyone who can reach the port can spend the "
              "model quota. Set APP_AUTH_* or bind to 127.0.0.1.")
    agent_config.init_output_dirs()
    agent_config.start_background_cleanup()
    # MR3: runs left 'running' by a previous process are dead (their mid-run
    # LLM work stopped at some checkpoint) - mark them failed-with-retry the
    # way Dossier's recoverInterruptedJobs() does, instead of letting a
    # silent band-aid resume stitch half-completed state. 'awaiting_notes'
    # rows survive: the review checkpoint is durable by design.
    recovered = default_workspace_store().recover_interrupted_runs()
    if recovered:
        print(f"[Runs] Marked {recovered} interrupted run(s) as failed - retry from Step 2.")

    # Fail fast at startup with an actionable message instead of letting users
    # hit a confusing provider error deep inside Step 2. One cheap /models
    # call (zero generation tokens).
    health = None
    skip_health = (
        os.environ.get("SKIP_STARTUP_HEALTHCHECK", "").strip().lower() in {"1", "true", "yes", "on"}
        or (agent_config.is_hosted_byok_mode() and not agent_config.server_has_llm_key())
    )
    if not skip_health:
        ok, message = check_provider_health()
        print(f"[Health] Groq: {'OK' if ok else 'PROBLEM'} - {message}")
        if not ok:
            print("[Health] Launching anyway - pipeline runs will fail until this is resolved.")
        health = {"ok": ok, "message": message}
    app.state.health = health
    yield


def create_app() -> FastAPI:
    if AUTH_CREDENTIALS is None:
        print("[Auth] No APP_AUTH_USERNAME/APP_AUTH_PASSWORD set - app is unauthenticated (fine for localhost).")
    # docs/schema routes disabled: FastAPI's built-in docs do NOT inherit
    # app-level auth dependencies, so they would expose the API schema
    # unauthenticated. server/schemas.py owns the typed API contract instead.
    app = FastAPI(title="Canto API",
                  version="2.0.0",
                  docs_url=None,
                  redoc_url=None,
                  openapi_url=None,
                  lifespan=lifespan,
                  dependencies=[Depends(require_auth)])

    app.state.rate_limiter = _SlidingWindowRateLimiter(max_keys=4096)

    # Dev convenience for direct, non-proxy browser calls (Vite dev origin),
    # explicitly allowlisted hosted origins (ALLOWED_ORIGINS), and the
    # browser-extension client (chrome-extension://<32-char id>).
    allow_origins = list(dict.fromkeys([
        "http://localhost:3000",
        "http://127.0.0.1:3000",
        *agent_config.parse_allowed_origins(),
    ]))
    app.add_middleware(
        CORSMiddleware,
        allow_origins=allow_origins,
        allow_origin_regex=os.environ.get(
            "EXTENSION_ORIGINS", r"^chrome-extension://[a-p]{32}$"),
        allow_methods=["*"],
        allow_headers=["*"],
        expose_headers=["Idempotency-Replayed", "Retry-After", "Content-Disposition"],
    )

    @app.exception_handler(HTTPException)
    async def _http_exception_handler(request: Request, exc: HTTPException) -> JSONResponse:
        code = (
            exc.code
            if isinstance(exc, APIHTTPException)
            else _STATUS_DEFAULT_CODES.get(exc.status_code, "INTERNAL_ERROR")
        )
        details = exc.details if isinstance(exc, APIHTTPException) else None
        message = str(exc.detail) if exc.detail is not None else code
        return JSONResponse(
            status_code=exc.status_code,
            content=_error_body(code, message, details=details, detail=exc.detail),
            headers=exc.headers,
        )

    @app.exception_handler(RequestValidationError)
    async def _validation_exception_handler(
        request: Request, exc: RequestValidationError
    ) -> JSONResponse:
        errs = jsonable_encoder(exc.errors())
        first = errs[0] if errs else None
        summary = "Request validation failed."
        if isinstance(first, dict) and first.get("msg"):
            loc = ".".join(str(part) for part in (first.get("loc") or ()))
            summary = f"{loc}: {first['msg']}" if loc else str(first["msg"])
        return JSONResponse(
            status_code=HTTP_422_UNPROCESSABLE_CONTENT,
            content=_error_body("VALIDATION_ERROR", summary, details=errs, detail=errs),
        )

    @app.exception_handler(Exception)
    async def _unhandled_exception_handler(request: Request, exc: Exception) -> JSONResponse:
        traceback.print_exc()
        msg = "An unexpected internal error occurred."
        return JSONResponse(
            status_code=500,
            content=_error_body("INTERNAL_ERROR", msg, detail=msg),
        )

    @app.get("/api/v1/health", response_model=HealthResponse)
    def get_health(request: Request) -> dict:
        _enforce_ip_rate_limit(request, "health", "RATE_LIMIT_HEALTH_PER_MIN", 60)
        # BYOK clients verify THEIR key/provider, not the server's (one cheap
        # /models call, zero generation tokens).
        override = _client_llm_override(request)
        if override is not None:
            if (
                override.api_key
                and not override.provider
                and not override.base_url
                and not override.model
            ):
                ok, message = check_models_status(override.api_key)
            else:
                ok, message = check_provider_health(
                    api_key=override.api_key,
                    provider=override.provider,
                    base_url=override.base_url,
                    model=override.model,
                )
            return _health_with_url_import({"ok": ok, "message": message})
        if agent_config.is_hosted_byok_mode() and not agent_config.server_has_llm_key():
            return _health_with_url_import({
                "ok": None,
                "message": "BYOK server ready. Add your model API key in Settings to run.",
            })
        health = getattr(request.app.state, "health", None)
        if health is None:
            return _health_with_url_import({
                "ok": None,
                "message": "Server ready. Click Test connection with your settings to verify provider access.",
            })
        return _health_with_url_import(health)

    @app.get("/api/v1/license/status", response_model=LicenseStatusResponse)
    def get_license_status(request: Request) -> dict[str, Any]:
        return _build_license_status(request)

    @app.post("/api/v1/license/validate", response_model=LicenseStatusResponse)
    def post_license_validate(
        request: Request, payload: LicenseValidateRequest
    ) -> dict[str, Any]:
        _enforce_ip_rate_limit(request, "license", "RATE_LIMIT_LICENSE_PER_MIN", 20)
        return _build_license_status(
            request,
            license_key_override=payload.license_key,
            force_validate=True,
        )

    @app.post("/api/v1/step1")
    def step1(request: Request,
              job_description: str = Form(...),
              resume_text: str = Form(""),
              resume_file: UploadFile | None = File(None),
              session: str = Form(""),
              triage_prefs: str = Form("")) -> StreamingResponse:
        _enforce_ip_rate_limit(request, "step1", "RATE_LIMIT_STEP1_PER_MIN", 20)
        idem_key = _parse_idempotency_key(request)
        llm_override = _client_llm_override(request)
        parsed_triage_prefs = _parse_triage_prefs(triage_prefs)
        job_description, resume_path = _validate_step_common(
            job_description, resume_text, resume_file)
        temp = [resume_path] if resume_path else []
        idem_claimed = False
        access_rejected = False
        try:
            session = _safeguard_session(session)
            if idem_key:
                step1_fields: dict[str, Any] = {
                    "job_description": job_description,
                    "resume_text": "" if resume_path else resume_text,
                    "session": session or "",
                }
                if parsed_triage_prefs is not None:
                    step1_fields["triage_prefs"] = parsed_triage_prefs
                if llm_override is not None and llm_override.provider:
                    step1_fields["llm_provider"] = llm_override.provider
                if llm_override is not None and llm_override.model:
                    step1_fields["llm_model"] = llm_override.model
                if (
                    llm_override is not None
                    and llm_override.provider in LOCAL_CLIENT_PROVIDERS
                    and llm_override.base_url
                ):
                    step1_fields["llm_base_url"] = llm_override.base_url
                req_hash = _hash_step_request(
                    "step1",
                    step1_fields,
                    resume_path,
                )
                replay = _claim_or_replay_idempotency(
                    idem_key, "step1", req_hash, temp, "done"
                )
                if replay is not None:
                    return replay
                idem_claimed = True
            try:
                _enforce_step1_access(request, llm_override)
            except APIHTTPException:
                access_rejected = True
                raise
            step1_params = inspect.signature(runners.stream_step1).parameters
            step1_kwargs: dict[str, Any] = {}
            if "llm_override" in step1_params or any(
                p.kind == inspect.Parameter.VAR_KEYWORD for p in step1_params.values()
            ):
                step1_kwargs["llm_override"] = llm_override
            if "triage_prefs" in step1_params or any(
                p.kind == inspect.Parameter.VAR_KEYWORD for p in step1_params.values()
            ):
                step1_kwargs["triage_prefs"] = parsed_triage_prefs
            gen = runners.stream_step1(
                job_description,
                runners.resolve_resume_source(resume_path, resume_text),
                session,
                groq_api_key=(llm_override.api_key if llm_override else None),
                **step1_kwargs,
            )
        except BaseException:
            if idem_claimed and idem_key:
                if access_rejected:
                    default_workspace_store().release_idempotency_key(idem_key)
                else:
                    default_workspace_store().fail_idempotency_key(
                        idem_key, "Request setup failed."
                    )
            _cleanup_paths(temp)
            raise
        return _pipeline_streaming_response(
            gen, temp, idempotency_key=idem_key, terminal_event="done"
        )

    @app.post("/api/v1/review/classify", response_model=ClassifyNotesResponse)
    def classify_review(request: Request, payload: ClassifyNotesRequest) -> dict:
        _enforce_ip_rate_limit(request, "classify", "RATE_LIMIT_CLASSIFY_PER_MIN", 60)
        if len(payload.free_text or "") > agent_config.MAX_NOTES_CHARS:
            raise APIHTTPException(
                HTTP_413_CONTENT_TOO_LARGE,
                f"Notes exceed the {agent_config.MAX_NOTES_CHARS} character limit.",
                code="PAYLOAD_TOO_LARGE",
            )
        if len(payload.chip_labels) > 200:
            raise APIHTTPException(
                HTTP_400_BAD_REQUEST,
                "chip_labels exceeds the 200 item limit.",
                code="INVALID_INPUT",
            )
        parsed_overrides: dict[int, str] = {}
        for k, v in (payload.overrides or {}).items():
            parsed_overrides[int(k)] = v
        lines = classify_note_lines(
            payload.free_text,
            payload.chip_labels,
            parsed_overrides or None,
        )
        return {"lines": [line.to_dict() for line in lines]}

    @app.post("/api/v1/step2")
    def step2(request: Request,
              job_description: str = Form(...),
              resume_text: str = Form(""),
              resume_file: UploadFile | None = File(None),
              notes: str = Form(""),
              review_decisions: str = Form(""),
              session: str = Form(""),
              resume_theme: str = Form(""),
              paper_size: str = Form(""),
              latex_template: str = Form(""),
              target_pages: int = Form(0, ge=0, le=2),
              include_diff: str = Query(""),
              include_diff_form: str = Form("", alias="include_diff"),
              vault_item_ids: str = Form(""),
              application_id: int | None = Form(None),
              company_values: str = Form(""),
              weak_spot_questions_json: str = Form("")) -> StreamingResponse:
        # BB1 Phase B (PB3): include_diff=original (accepted via query OR form
        # so multipart clients never drift) asks the server to echo the PARSED
        # original resume in the result payload.
        # resume_theme (round 14): the resume look (classic | serif | modern);
        # empty = the RESUME_THEME env knob, else the default.
        _enforce_ip_rate_limit(request, "step2", "RATE_LIMIT_STEP2_PER_MIN", 15)
        idem_key = _parse_idempotency_key(request)
        llm_override = _client_llm_override(request)
        effective_include_diff = (include_diff or include_diff_form or "").strip()
        if effective_include_diff not in ("", "original"):
            raise APIHTTPException(
                HTTP_422_UNPROCESSABLE_CONTENT,
                "include_diff must be 'original' or omitted.",
                code="VALIDATION_ERROR",
            )
        effective_paper_size = (paper_size or "").strip().lower()
        if effective_paper_size not in ("", *PAPER_SIZES):
            raise APIHTTPException(
                HTTP_422_UNPROCESSABLE_CONTENT,
                "paper_size must be 'letter', 'a4', or omitted.",
                code="VALIDATION_ERROR",
            )
        effective_latex_template = (latex_template or "").strip().lower()
        if effective_latex_template not in ("", *LATEX_TEMPLATES):
            raise APIHTTPException(
                HTTP_422_UNPROCESSABLE_CONTENT,
                "latex_template must be 'jake', 'r3sume-modern', 'r3sume-classic', or omitted.",
                code="VALIDATION_ERROR",
            )
        if len(company_values or "") > 1500:
            raise APIHTTPException(
                HTTP_422_UNPROCESSABLE_CONTENT,
                "company_values must be 1500 characters or fewer.",
                code="VALIDATION_ERROR",
            )
        effective_company_values = (company_values or "").strip()
        job_description, resume_path = _validate_step_common(
            job_description, resume_text, resume_file)
        temp = [resume_path] if resume_path else []
        idem_claimed = False
        on_trial_consumed: Callable[[], None] | None = None
        on_trial_released: Callable[[], None] | None = None
        license_rejected = False
        try:
            # Item 8: HTTP-edge cap on the step-2 notes text.
            if len(notes or "") > agent_config.MAX_NOTES_CHARS:
                raise APIHTTPException(
                    HTTP_413_CONTENT_TOO_LARGE,
                    f"Notes exceed the {agent_config.MAX_NOTES_CHARS} character limit.",
                    code="PAYLOAD_TOO_LARGE",
                )
            if len(review_decisions or "") > agent_config.MAX_NOTES_CHARS * 2:
                raise APIHTTPException(
                    HTTP_413_CONTENT_TOO_LARGE,
                    "review_decisions payload exceeds character limit.",
                    code="PAYLOAD_TOO_LARGE",
                )
            try:
                parsed_decisions = (
                    parse_review_decisions(review_decisions)
                    if (review_decisions or "").strip()
                    else None
                )
            except ValueError as exc:
                raise APIHTTPException(
                    HTTP_400_BAD_REQUEST,
                    str(exc),
                    code="INVALID_REVIEW_DECISIONS",
                ) from None
            parsed_vault_ids = _parse_vault_item_ids(vault_item_ids)
            parsed_weak_spots = _parse_weak_spot_questions(weak_spot_questions_json)
            if application_id is not None and (
                application_id < 1 or application_id > _MAX_SQLITE_INT
            ):
                raise APIHTTPException(
                    HTTP_422_UNPROCESSABLE_CONTENT,
                    "application_id must be a positive 64-bit integer.",
                    code="VALIDATION_ERROR",
                )
            session = _safeguard_session(session)
            if idem_key:
                step2_hash_fields: dict[str, Any] = {
                    "job_description": job_description,
                    "resume_text": "" if resume_path else resume_text,
                    "notes": notes,
                    "review_decisions": review_decisions,
                    "session": session or "",
                    "resume_theme": resume_theme,
                    "target_pages": target_pages,
                    "include_diff": effective_include_diff,
                }
                if parsed_vault_ids:
                    step2_hash_fields["vault_item_ids"] = parsed_vault_ids
                if application_id is not None:
                    step2_hash_fields["application_id"] = application_id
                if effective_company_values:
                    step2_hash_fields["company_values"] = effective_company_values
                if parsed_weak_spots:
                    step2_hash_fields["weak_spot_questions"] = parsed_weak_spots
                if effective_paper_size and effective_paper_size != DEFAULT_PAPER_SIZE:
                    step2_hash_fields["paper_size"] = effective_paper_size
                if effective_latex_template and effective_latex_template != DEFAULT_LATEX_TEMPLATE:
                    step2_hash_fields["latex_template"] = effective_latex_template
                if llm_override is not None and llm_override.provider:
                    step2_hash_fields["llm_provider"] = llm_override.provider
                if llm_override is not None and llm_override.model:
                    step2_hash_fields["llm_model"] = llm_override.model
                if (
                    llm_override is not None
                    and llm_override.provider in LOCAL_CLIENT_PROVIDERS
                    and llm_override.base_url
                ):
                    step2_hash_fields["llm_base_url"] = llm_override.base_url
                req_hash = _hash_step_request(
                    "step2",
                    step2_hash_fields,
                    resume_path,
                )
                replay = _claim_or_replay_idempotency(
                    idem_key, "step2", req_hash, temp, "result"
                )
                if replay is not None:
                    return replay
                idem_claimed = True
            try:
                on_trial_consumed, on_trial_released = _enforce_step2_license(request)
            except APIHTTPException:
                license_rejected = True
                raise
            step2_params = inspect.signature(runners.stream_step2).parameters
            accepts_varkw = any(
                p.kind == inspect.Parameter.VAR_KEYWORD for p in step2_params.values()
            )
            stream_kwargs = {}
            if "target_pages" in step2_params or accepts_varkw:
                stream_kwargs["target_pages"] = target_pages
            if "review_decisions" in step2_params or accepts_varkw:
                stream_kwargs["review_decisions"] = parsed_decisions
            if "vault_item_ids" in step2_params or accepts_varkw:
                stream_kwargs["vault_item_ids"] = parsed_vault_ids
            if "application_id" in step2_params or accepts_varkw:
                stream_kwargs["application_id"] = application_id
            if "company_values" in step2_params or accepts_varkw:
                stream_kwargs["company_values"] = effective_company_values
            if "weak_spot_questions" in step2_params or accepts_varkw:
                stream_kwargs["weak_spot_questions"] = parsed_weak_spots
            if "llm_override" in step2_params or accepts_varkw:
                stream_kwargs["llm_override"] = llm_override
            if "paper_size" in step2_params or accepts_varkw:
                stream_kwargs["paper_size"] = effective_paper_size or DEFAULT_PAPER_SIZE
            if "latex_template" in step2_params or accepts_varkw:
                stream_kwargs["latex_template"] = effective_latex_template or DEFAULT_LATEX_TEMPLATE
            gen = runners.stream_step2(
                job_description,
                runners.resolve_resume_source(resume_path, resume_text),
                notes,
                session,
                groq_api_key=(llm_override.api_key if llm_override else None),
                include_original=effective_include_diff == "original",
                resume_theme=resume_theme,
                **stream_kwargs,
            )
        except BaseException:
            if on_trial_released is not None:
                on_trial_released()
            if idem_claimed and idem_key:
                if license_rejected:
                    default_workspace_store().release_idempotency_key(idem_key)
                else:
                    default_workspace_store().fail_idempotency_key(
                        idem_key, "Request setup failed."
                    )
            _cleanup_paths(temp)
            raise
        return _pipeline_streaming_response(
            gen,
            temp,
            idempotency_key=idem_key,
            terminal_event="result",
            on_terminal=on_trial_consumed,
            on_release=on_trial_released,
        )

    @app.get("/api/v1/artifacts/{session}/{kind}")
    def get_artifact(session: str, kind: str, file: str = Query(...)) -> FileResponse:
        try:
            UUID(session)
        except ValueError:
            raise APIHTTPException(
                HTTP_404_NOT_FOUND, "Unknown session.", code="UNKNOWN_SESSION"
            ) from None
        if kind not in ARTIFACT_KIND_STATE_KEYS:
            raise APIHTTPException(
                HTTP_404_NOT_FOUND,
                "Unknown artifact kind.",
                code="UNKNOWN_ARTIFACT_KIND",
            )
        base = (agent_config.OUTPUT_ROOT / session).resolve()
        candidate = (base / Path(file).name).resolve()
        if (not base.is_dir() or candidate.parent != base
                or not candidate.is_file()):
            raise APIHTTPException(
                HTTP_404_NOT_FOUND,
                "Artifact not available.",
                code="ARTIFACT_NOT_AVAILABLE",
            )
        content_type = _ARTIFACT_CONTENT_TYPES.get(
            candidate.suffix.lower(), "application/octet-stream")
        return FileResponse(
            candidate,
            media_type=content_type,
            headers={"Content-Disposition": build_content_disposition(candidate.name)},
        )

    @app.get("/api/v1/runs/{session}", response_model=RunStatusResponse)
    def get_run(session: str) -> dict:
        """MR3 reattach contract: the durable status of a session's latest
        run (status / last step / error / step-1 chips / the full result
        payload for done runs), so the SPA can re-render results after a
        reload or disconnect without re-running anything."""
        try:
            UUID(session)
        except ValueError:
            raise APIHTTPException(
                HTTP_404_NOT_FOUND, "Unknown session.", code="UNKNOWN_SESSION"
            ) from None
        row = default_workspace_store().get_run(session)
        if row is None:
            raise APIHTTPException(
                HTTP_404_NOT_FOUND, "Unknown session.", code="UNKNOWN_SESSION"
            )
        return row

    # BB1 Phase A: the persistent profile store - application history with
    # their optimization attempts (auto-recorded on every completed run).

    @app.get("/api/v1/applications", response_model=ApplicationListResponse)
    def list_applications(
        limit: int = Query(default=50, ge=1, le=200),
        offset: int = Query(default=0, ge=0),
        status: ApplicationStatusFilter | None = Query(default=None),
    ) -> dict:
        """Paginated newest-first application summaries (optional status filter).

        Returns ``applications`` alongside ``pagination`` metadata (``limit``,
        ``offset``, ``total_items``, ``has_more``). Empty when recording is off.
        """
        items, total_items = default_workspace_store().list_applications_page(
            limit=limit, offset=offset, status=status
        )
        return {
            "applications": items,
            "pagination": {
                "limit": limit,
                "offset": offset,
                "total_items": total_items,
                "has_more": (offset + len(items)) < total_items,
            },
        }

    @app.post(
        "/api/v1/applications",
        status_code=HTTP_201_CREATED,
        response_model=ApplicationSummaryResponse,
    )
    def create_application(payload: CreateApplicationRequest) -> JSONResponse:
        """Bookmark a job description as a ``saved`` chapter (deduped by JD)."""
        if len(payload.job_text) > agent_config.MAX_JOB_CHARS:
            raise APIHTTPException(
                HTTP_413_CONTENT_TOO_LARGE,
                f"Job Description exceeds the {agent_config.MAX_JOB_CHARS:,} character limit.",
                code="PAYLOAD_TOO_LARGE",
            )
        store = default_workspace_store()
        _require_profile_enabled(store)
        row, created = store.save_application_bookmark(
            payload.job_text, title=payload.title, note=payload.note
        )
        return JSONResponse(
            status_code=HTTP_201_CREATED if created else 200,
            content=ApplicationSummaryResponse.model_validate(row).model_dump(),
        )

    @app.get("/api/v1/applications/{app_id}", response_model=ApplicationDetailResponse)
    def get_application(app_id: int = FastAPIPath(..., ge=1, le=_MAX_SQLITE_INT)) -> dict:
        """One application: public evidence texts plus every recorded run
        (newest first, result payloads parsed) - omits internal hashes."""
        row = default_workspace_store().get_application(app_id)
        if row is None:
            raise APIHTTPException(
                HTTP_404_NOT_FOUND, "Unknown application.", code="UNKNOWN_APPLICATION"
            )
        return row

    @app.patch("/api/v1/applications/{app_id}", response_model=ApplicationSummaryResponse)
    def update_application(
        payload: UpdateApplicationRequest,
        app_id: int = FastAPIPath(..., ge=1, le=_MAX_SQLITE_INT),
    ) -> dict:
        """Update an application's stage, personal note, and/or company values."""
        store = default_workspace_store()
        _require_profile_enabled(store)
        row = store.update_application(
            app_id,
            status=payload.status,
            note=payload.note,
            company_values=payload.company_values,
        )
        if row is None:
            raise APIHTTPException(
                HTTP_404_NOT_FOUND, "Unknown application.", code="UNKNOWN_APPLICATION"
            )
        return row

    @app.delete("/api/v1/applications/{app_id}", response_model=DeleteApplicationResponse)
    def delete_application(app_id: int = FastAPIPath(..., ge=1, le=_MAX_SQLITE_INT)) -> dict:
        store = default_workspace_store()
        _require_profile_enabled(store)
        if not store.delete_application(app_id):
            raise APIHTTPException(
                HTTP_404_NOT_FOUND, "Unknown application.", code="UNKNOWN_APPLICATION"
            )
        return {"deleted": app_id}

    @app.get("/api/v1/journey/insights", response_model=JourneyInsightsResponse)
    def get_journey_insights() -> dict:
        """Aggregate weekly effort, stage distribution, and recurring field gaps."""
        return default_workspace_store().get_journey_insights()

    @app.get("/api/v1/insights/analytics", response_model=InsightsAnalyticsResponse)
    def get_insights_analytics(
        range: InsightsRange = Query(default="1y"),
        bucket: InsightsBucket = Query(default="month"),
    ) -> dict:
        """Compute time-bucketed career analytics for the Insights tab."""
        return default_workspace_store().get_insights_analytics(
            range_key=range, bucket=bucket
        )

    @app.get("/api/v1/vault", response_model=ProofItemListResponse)
    def list_vault_items(
        q: str = Query(default="", max_length=200),
        skill: str = Query(default="", max_length=120),
    ) -> dict:
        """List Proof Vault stories newest-first, optionally filtered by query or skill."""
        return {"items": default_workspace_store().list_proof_items(q=q, skill=skill)}

    @app.post(
        "/api/v1/vault",
        status_code=HTTP_201_CREATED,
        response_model=ProofItemResponse,
    )
    def create_vault_item(payload: ProofItemCreateRequest) -> dict:
        """Create a Proof Vault story, deduping exact stripped ``(title, story)`` pairs."""
        store = default_workspace_store()
        _require_profile_enabled(store)
        try:
            return store.create_proof_item(
                payload.title,
                payload.story,
                payload.skills,
                story_lens=payload.story_lens,
                happened_at=payload.happened_at,
                project_tag=payload.project_tag,
                evidence_url=payload.evidence_url,
                source_app_id=payload.source_app_id,
            )
        except ValueError as exc:
            raise APIHTTPException(
                HTTP_422_UNPROCESSABLE_CONTENT, str(exc), code="VALIDATION_ERROR"
            ) from None
        except LookupError:
            raise APIHTTPException(
                HTTP_404_NOT_FOUND, "Unknown application.", code="UNKNOWN_APPLICATION"
            ) from None

    @app.post("/api/v1/vault/match", response_model=VaultMatchResponse)
    def match_vault_items(payload: VaultMatchRequest) -> dict:
        """Match Proof Vault stories deterministically against gap labels."""
        return {
            "matches": default_workspace_store().match_proof_items_to_gaps(
                payload.gap_labels
            )
        }

    @app.post("/api/v1/vault/review-packet", response_model=ReviewPacketResponse)
    def compile_vault_review_packet(request: Request, payload: ReviewPacketRequest) -> dict:
        """Compile Proof Vault / Career Log items into a grounded review packet."""
        source_items = (
            [item.model_dump() for item in payload.items]
            if payload.items is not None
            else default_workspace_store().list_proof_items()
        )
        packet = build_review_packet(
            source_items,
            mode=payload.mode,
            date_from=payload.date_from,
            date_to=payload.date_to,
            project_tags=payload.project_tags,
            author_name=payload.author_name,
        )
        if payload.polish and packet["markdown"]:
            override = _client_llm_override(request)
            client_has_key = bool(override and (override.api_key or override.provider in LOCAL_CLIENT_PROVIDERS))
            if not client_has_key and not agent_config.server_has_llm_key():
                raise APIHTTPException(
                    HTTP_400_BAD_REQUEST,
                    "Add your API key in Settings to polish wording, or use the deterministic draft.",
                    code="API_KEY_REQUIRED",
                )
            with provider_override(override):
                packet = polish_review_packet_with_llm(packet, source_items, mode=payload.mode)
        return packet

    @app.post("/api/v1/vault/review-packet/docx")
    def export_vault_review_packet_docx(payload: ReviewPacketRequest) -> Response:
        """Export a review packet as pure-Python DOCX (zero pandoc, stateless-safe)."""
        if payload.markdown and payload.markdown.strip():
            markdown = payload.markdown.strip()
            title = {
                "self_review": "Performance Self-Review",
                "promotion_packet": "Promotion Packet",
                "quarterly_summary": "Quarterly Impact Summary",
            }[payload.mode]
            period_label = ""
        else:
            source_items = (
                [item.model_dump() for item in payload.items]
                if payload.items is not None
                else default_workspace_store().list_proof_items()
            )
            packet = build_review_packet(
                source_items,
                mode=payload.mode,
                date_from=payload.date_from,
                date_to=payload.date_to,
                project_tags=payload.project_tags,
                author_name=payload.author_name,
            )
            markdown = packet["markdown"] or f"# {packet['title']}\n\nNo entries matched this date range."
            title = packet["title"]
            period_label = packet["period_label"]

        raw = render_review_packet_docx_bytes(
            markdown,
            title=title,
            author_name=payload.author_name,
            period_label=period_label,
            paper_size=payload.paper_size,
            latex_template=payload.latex_template,
        )
        filename = build_review_packet_filename(payload.author_name, payload.mode, "docx")
        return Response(
            content=raw,
            media_type="application/vnd.openxmlformats-officedocument.wordprocessingml.document",
            headers={"Content-Disposition": build_content_disposition(filename)},
        )

    @app.patch("/api/v1/vault/{item_id}", response_model=ProofItemResponse)
    def update_vault_item(
        payload: ProofItemUpdateRequest,
        item_id: int = FastAPIPath(..., ge=1, le=_MAX_SQLITE_INT),
    ) -> dict:
        """Partially update an existing Proof Vault story."""
        store = default_workspace_store()
        _require_profile_enabled(store)
        fields_set = payload.model_fields_set
        try:
            row = store.update_proof_item(
                item_id,
                title=payload.title,
                story=payload.story,
                skills=payload.skills,
                story_lens=payload.story_lens,
                happened_at=payload.happened_at if "happened_at" in fields_set else None,
                clear_happened_at=("happened_at" in fields_set and payload.happened_at is None),
                project_tag=payload.project_tag if "project_tag" in fields_set else None,
                evidence_url=payload.evidence_url if "evidence_url" in fields_set else None,
                source_app_id=payload.source_app_id,
            )
        except ValueError as exc:
            raise APIHTTPException(
                HTTP_422_UNPROCESSABLE_CONTENT, str(exc), code="VALIDATION_ERROR"
            ) from None
        except LookupError:
            raise APIHTTPException(
                HTTP_404_NOT_FOUND, "Unknown application.", code="UNKNOWN_APPLICATION"
            ) from None
        if row is None:
            raise APIHTTPException(
                HTTP_404_NOT_FOUND, "Unknown proof item.", code="UNKNOWN_PROOF_ITEM"
            )
        return row

    @app.delete("/api/v1/vault/{item_id}", response_model=DeleteProofItemResponse)
    def delete_vault_item(item_id: int = FastAPIPath(..., ge=1, le=_MAX_SQLITE_INT)) -> dict:
        """Delete one Proof Vault story."""
        store = default_workspace_store()
        _require_profile_enabled(store)
        if not store.delete_proof_item(item_id):
            raise APIHTTPException(
                HTTP_404_NOT_FOUND, "Unknown proof item.", code="UNKNOWN_PROOF_ITEM"
            )
        return {"deleted": item_id}

    @app.get("/api/v1/gap-plans", response_model=GapPlanListResponse)
    def list_gap_plans(skill: str = Query(default="", max_length=80)) -> dict:
        """List saved Close-the-Gap skill plans newest-first, optionally filtered by exact skill."""
        return {"plans": default_workspace_store().list_gap_plans(skill=skill)}

    @app.post(
        "/api/v1/gap-plans",
        status_code=HTTP_201_CREATED,
        response_model=GapPlanResponse,
    )
    def create_gap_plan(payload: GapPlanCreateRequest) -> dict:
        """Create a mini-project gap plan for a target skill."""
        store = default_workspace_store()
        _require_profile_enabled(store)
        try:
            return store.create_gap_plan(
                payload.skill,
                payload.project_title,
                milestones=[m.model_dump() for m in payload.milestones],
                status=payload.status,
                evidence_url=payload.evidence_url,
            )
        except ValueError as exc:
            raise APIHTTPException(
                HTTP_422_UNPROCESSABLE_CONTENT, str(exc), code="VALIDATION_ERROR"
            ) from None

    @app.patch("/api/v1/gap-plans/{plan_id}", response_model=GapPlanResponse)
    def update_gap_plan(
        payload: GapPlanUpdateRequest,
        plan_id: int = FastAPIPath(..., ge=1, le=_MAX_SQLITE_INT),
    ) -> dict:
        """Update a gap plan's title, milestones, status, or evidence link."""
        store = default_workspace_store()
        _require_profile_enabled(store)
        try:
            row = store.update_gap_plan(
                plan_id,
                skill=payload.skill,
                project_title=payload.project_title,
                milestones=[m.model_dump() for m in payload.milestones] if payload.milestones is not None else None,
                status=payload.status,
                evidence_url=payload.evidence_url,
            )
        except ValueError as exc:
            raise APIHTTPException(
                HTTP_422_UNPROCESSABLE_CONTENT, str(exc), code="VALIDATION_ERROR"
            ) from None
        if row is None:
            raise APIHTTPException(
                HTTP_404_NOT_FOUND, "Unknown gap plan.", code="UNKNOWN_GAP_PLAN"
            )
        return row

    @app.delete("/api/v1/gap-plans/{plan_id}", response_model=DeleteGapPlanResponse)
    def delete_gap_plan(plan_id: int = FastAPIPath(..., ge=1, le=_MAX_SQLITE_INT)) -> dict:
        """Delete one gap plan."""
        store = default_workspace_store()
        _require_profile_enabled(store)
        if not store.delete_gap_plan(plan_id):
            raise APIHTTPException(
                HTTP_404_NOT_FOUND, "Unknown gap plan.", code="UNKNOWN_GAP_PLAN"
            )
        return {"deleted": plan_id}

    @app.post(
        "/api/v1/gap-plans/{plan_id}/graduate",
        response_model=GapPlanGraduateResponse,
    )
    def graduate_gap_plan(
        payload: GapPlanGraduateRequest,
        plan_id: int = FastAPIPath(..., ge=1, le=_MAX_SQLITE_INT),
    ) -> dict:
        """Idempotently graduate a completed gap plan into a Proof Vault entry."""
        store = default_workspace_store()
        _require_profile_enabled(store)
        try:
            result = store.graduate_gap_plan(
                plan_id,
                title=payload.title,
                story=payload.story,
                project_tag=payload.project_tag,
                evidence_url=payload.evidence_url,
            )
        except ValueError as exc:
            raise APIHTTPException(
                HTTP_422_UNPROCESSABLE_CONTENT, str(exc), code="VALIDATION_ERROR"
            ) from None
        if result is None:
            raise APIHTTPException(
                HTTP_404_NOT_FOUND, "Unknown gap plan.", code="UNKNOWN_GAP_PLAN"
            )
        return result

    @app.get("/api/v1/profiles", response_model=ResumeProfileListResponse)
    def list_resume_profiles() -> dict:
        """List saved Master Resume profiles ordered by default then most recently updated."""
        return {"profiles": default_workspace_store().list_resume_profiles()}

    @app.post(
        "/api/v1/profiles",
        status_code=HTTP_201_CREATED,
        response_model=ResumeProfileResponse,
    )
    def create_resume_profile(payload: ResumeProfileCreateRequest) -> dict:
        """Create a Master Resume profile and save its initial snapshot."""
        store = default_workspace_store()
        _require_profile_enabled(store)
        try:
            return store.create_resume_profile(
                payload.name,
                payload.resume_text,
                target_role=payload.target_role,
                is_default=payload.is_default,
                snapshot_label=payload.snapshot_label,
            )
        except ValueError as exc:
            raise APIHTTPException(
                HTTP_422_UNPROCESSABLE_CONTENT, str(exc), code="VALIDATION_ERROR"
            ) from None

    @app.patch("/api/v1/profiles/{profile_id}", response_model=ResumeProfileResponse)
    def update_resume_profile(
        payload: ResumeProfileUpdateRequest,
        profile_id: int = FastAPIPath(..., ge=1, le=_MAX_SQLITE_INT),
    ) -> dict:
        """Update a Master Resume profile, optionally recording a new snapshot."""
        store = default_workspace_store()
        _require_profile_enabled(store)
        try:
            row = store.update_resume_profile(
                profile_id,
                name=payload.name,
                target_role=payload.target_role,
                resume_text=payload.resume_text,
                is_default=payload.is_default,
                create_snapshot=payload.create_snapshot,
                snapshot_label=payload.snapshot_label,
            )
        except ValueError as exc:
            raise APIHTTPException(
                HTTP_422_UNPROCESSABLE_CONTENT, str(exc), code="VALIDATION_ERROR"
            ) from None
        if row is None:
            raise APIHTTPException(
                HTTP_404_NOT_FOUND, "Unknown resume profile.", code="UNKNOWN_PROFILE"
            )
        return row

    @app.delete("/api/v1/profiles/{profile_id}", response_model=DeleteResumeProfileResponse)
    def delete_resume_profile(profile_id: int = FastAPIPath(..., ge=1, le=_MAX_SQLITE_INT)) -> dict:
        """Delete a Master Resume profile and cascade its snapshots."""
        store = default_workspace_store()
        _require_profile_enabled(store)
        if not store.delete_resume_profile(profile_id):
            raise APIHTTPException(
                HTTP_404_NOT_FOUND, "Unknown resume profile.", code="UNKNOWN_PROFILE"
            )
        return {"deleted": profile_id}

    @app.get(
        "/api/v1/profiles/{profile_id}/snapshots",
        response_model=ResumeProfileSnapshotListResponse,
    )
    def list_resume_profile_snapshots(
        profile_id: int = FastAPIPath(..., ge=1, le=_MAX_SQLITE_INT),
    ) -> dict:
        """List snapshots for a Master Resume profile newest-first."""
        store = default_workspace_store()
        _require_profile_enabled(store)
        snaps = store.list_resume_profile_snapshots(profile_id)
        if snaps is None:
            raise APIHTTPException(
                HTTP_404_NOT_FOUND, "Unknown resume profile.", code="UNKNOWN_PROFILE"
            )
        return {"snapshots": snaps}

    @app.post(
        "/api/v1/profiles/{profile_id}/snapshots",
        status_code=HTTP_201_CREATED,
        response_model=ResumeProfileSnapshotResponse,
    )
    def create_resume_profile_snapshot(
        payload: ResumeProfileSnapshotCreateRequest,
        profile_id: int = FastAPIPath(..., ge=1, le=_MAX_SQLITE_INT),
    ) -> dict:
        """Save a new snapshot for a Master Resume profile, pruning oldest above 20."""
        store = default_workspace_store()
        _require_profile_enabled(store)
        try:
            row = store.create_resume_profile_snapshot(
                profile_id,
                label=payload.label,
                resume_text=payload.resume_text,
            )
        except ValueError as exc:
            raise APIHTTPException(
                HTTP_422_UNPROCESSABLE_CONTENT, str(exc), code="VALIDATION_ERROR"
            ) from None
        if row is None:
            raise APIHTTPException(
                HTTP_404_NOT_FOUND, "Unknown resume profile.", code="UNKNOWN_PROFILE"
            )
        return row

    @app.get(
        "/api/v1/applications/{app_id}/debriefs",
        response_model=DebriefListResponse,
    )
    def list_application_debriefs(
        app_id: int = FastAPIPath(..., ge=1, le=_MAX_SQLITE_INT),
    ) -> dict:
        """List post-interview debriefs for a chapter newest-first."""
        store = default_workspace_store()
        _require_profile_enabled(store)
        if store.get_application(app_id) is None:
            raise APIHTTPException(
                HTTP_404_NOT_FOUND, "Unknown application.", code="UNKNOWN_APPLICATION"
            )
        return {"debriefs": store.list_debriefs(app_id)}

    @app.post(
        "/api/v1/applications/{app_id}/debriefs",
        status_code=HTTP_201_CREATED,
        response_model=InterviewDebriefResponse,
    )
    def create_application_debrief(
        payload: DebriefCreateRequest,
        app_id: int = FastAPIPath(..., ge=1, le=_MAX_SQLITE_INT),
    ) -> dict:
        """Log a post-interview debrief with questions and raw thoughts."""
        store = default_workspace_store()
        _require_profile_enabled(store)
        try:
            return store.create_debrief(
                app_id,
                round_label=payload.round_label,
                interviewed_at=payload.interviewed_at,
                interviewer_names=payload.interviewer_names,
                raw_thoughts=payload.raw_thoughts,
                questions=[q.model_dump() for q in payload.questions],
                landed_vault_ids=payload.landed_vault_ids,
                flat_vault_ids=payload.flat_vault_ids,
                next_step_note=payload.next_step_note,
            )
        except LookupError:
            raise APIHTTPException(
                HTTP_404_NOT_FOUND, "Unknown application.", code="UNKNOWN_APPLICATION"
            ) from None

    @app.patch(
        "/api/v1/debriefs/{debrief_id}",
        response_model=InterviewDebriefResponse,
    )
    def update_application_debrief(
        payload: DebriefUpdateRequest,
        debrief_id: int = FastAPIPath(..., ge=1, le=_MAX_SQLITE_INT),
    ) -> dict:
        """Partially update an existing post-interview debrief."""
        store = default_workspace_store()
        _require_profile_enabled(store)
        fields_set = payload.model_fields_set
        row = store.update_debrief(
            debrief_id,
            round_label=payload.round_label if "round_label" in fields_set else None,
            interviewed_at=payload.interviewed_at if "interviewed_at" in fields_set else None,
            clear_interviewed_at=("interviewed_at" in fields_set and payload.interviewed_at is None),
            interviewer_names=payload.interviewer_names if "interviewer_names" in fields_set else None,
            raw_thoughts=payload.raw_thoughts if "raw_thoughts" in fields_set else None,
            questions=[q.model_dump() for q in payload.questions] if ("questions" in fields_set and payload.questions is not None) else None,
            landed_vault_ids=payload.landed_vault_ids if "landed_vault_ids" in fields_set else None,
            flat_vault_ids=payload.flat_vault_ids if "flat_vault_ids" in fields_set else None,
            next_step_note=payload.next_step_note if "next_step_note" in fields_set else None,
        )
        if row is None:
            raise APIHTTPException(
                HTTP_404_NOT_FOUND, "Unknown debrief.", code="UNKNOWN_DEBRIEF"
            )
        return row

    @app.delete(
        "/api/v1/debriefs/{debrief_id}",
        response_model=DeleteDebriefResponse,
    )
    def delete_application_debrief(
        debrief_id: int = FastAPIPath(..., ge=1, le=_MAX_SQLITE_INT),
    ) -> dict:
        """Delete one post-interview debrief."""
        store = default_workspace_store()
        _require_profile_enabled(store)
        if not store.delete_debrief(debrief_id):
            raise APIHTTPException(
                HTTP_404_NOT_FOUND, "Unknown debrief.", code="UNKNOWN_DEBRIEF"
            )
        return {"deleted": True}

    @app.get(
        "/api/v1/debriefs/questions",
        response_model=QuestionBankResponse,
    )
    def list_question_bank(
        stumped_only: bool = Query(default=False),
        category: DebriefQuestionCategory | Literal[""] = Query(default=""),
        q: str = Query(default="", max_length=200),
    ) -> dict:
        """Return Personal Question Bank entries across all chapters."""
        store = default_workspace_store()
        _require_profile_enabled(store)
        return {
            "questions": store.list_debrief_questions(
                stumped_only=stumped_only,
                category=category,
                q=q,
            )
        }

    @app.get("/api/v1/backup/export")
    def export_workspace_backup() -> dict:
        """Export local SQLite workspace backup envelope (schema v2)."""
        store = default_workspace_store()
        _require_profile_enabled(store)
        return store.export_workspace_backup()

    @app.post(
        "/api/v1/backup/import",
        response_model=WorkspaceBackupImportSummaryResponse,
    )
    async def import_workspace_backup(request: Request) -> dict:
        """Atomically import a validated Canto backup JSON envelope (max 15 MB)."""
        store = default_workspace_store()
        _require_profile_enabled(store)
        max_bytes = 15 * 1024 * 1024
        declared = request.headers.get("content-length")
        if declared is not None:
            try:
                if int(declared) > max_bytes:
                    raise APIHTTPException(
                        413,
                        "Backup file exceeds the 15 MB limit.",
                        code="PAYLOAD_TOO_LARGE",
                    )
            except ValueError:
                pass
        chunks: list[bytes] = []
        total = 0
        async for chunk in request.stream():
            total += len(chunk)
            if total > max_bytes:
                raise APIHTTPException(
                    413,
                    "Backup file exceeds the 15 MB limit.",
                    code="PAYLOAD_TOO_LARGE",
                )
            chunks.append(chunk)
        raw_body = b"".join(chunks)
        if not raw_body.strip():
            raise APIHTTPException(
                HTTP_400_BAD_REQUEST,
                "Backup file is empty.",
                code="INVALID_INPUT",
            )
        try:
            def _reject_const(val: str) -> None:
                raise ValueError(f"Invalid JSON constant: {val}")
            parsed = json.loads(raw_body.decode("utf-8"), parse_constant=_reject_const)
        except (UnicodeDecodeError, json.JSONDecodeError, ValueError, RecursionError):
            raise APIHTTPException(
                HTTP_400_BAD_REQUEST,
                "Backup file is not valid JSON.",
                code="INVALID_INPUT",
            ) from None
        if not isinstance(parsed, dict):
            raise APIHTTPException(
                HTTP_400_BAD_REQUEST,
                "Unsupported Canto backup format or version.",
                code="INVALID_INPUT",
            )
        try:
            return store.import_workspace_backup(parsed)
        except ValueError as exc:
            raise APIHTTPException(
                HTTP_400_BAD_REQUEST,
                str(exc),
                code="INVALID_INPUT",
            ) from None

    @app.delete("/api/v1/data", response_model=DeleteAllDataResponse)
    def delete_all_data() -> dict:
        """Item 7: 'delete everything' - proof items + applications + runs + idempotency
        cache + checkpointer threads + artifact dirs. Local trace copies (traces/,
        new-traces/, langsmith_export/) are audit exports and stay untouched."""
        store = default_workspace_store()
        _require_profile_enabled(store)
        return store.delete_all_data()

    # BB1 Phase B (PB2): history re-download. Stored run text outlives the
    # 24h artifact sweep, so regenerating from it is the honest "versions /
    # restore" for past runs. Regeneration runs through the CURRENT template
    # (may differ slightly from the original run's files); output lands in a
    # fresh request dir under OUTPUT_ROOT and is left for the regular sweep.
    _REGENERATE_KINDS = {
        "resume-pdf": "resume_pdf_path",
        "resume-docx": "resume_docx_path",
        "resume-tex": "resume_tex_path",
        "cover-pdf": "cover_letter_pdf_path",
        "cover-tex": "cover_letter_tex_path",
    }

    @app.get("/api/v1/applications/{app_id}/runs/{run_id}/artifacts/{kind}")
    def regenerate_run_artifact(
        kind: str,
        app_id: int = FastAPIPath(..., ge=1, le=_MAX_SQLITE_INT),
        run_id: int = FastAPIPath(..., ge=1, le=_MAX_SQLITE_INT),
    ) -> FileResponse:
        export_key = _REGENERATE_KINDS.get(kind)
        if export_key is None:
            raise APIHTTPException(
                HTTP_404_NOT_FOUND,
                "Unknown artifact kind.",
                code="UNKNOWN_ARTIFACT_KIND",
            )
        status, run = default_workspace_store().get_run_for_app(app_id, run_id)
        if status == "missing_app":
            raise APIHTTPException(
                HTTP_404_NOT_FOUND, "Unknown application.", code="UNKNOWN_APPLICATION"
            )
        if status == "missing_run" or run is None:
            raise APIHTTPException(
                HTTP_404_NOT_FOUND, "Unknown run.", code="UNKNOWN_RUN"
            )
        # Item 8: per-app rate guard on regenerate. Ownership above is
        # already validated (app + run); the guard limits repeated
        # regenerate spam to one attempt per app per minute.
        with _REGEN_LIMITS_LOCK:
            last = _REGEN_LIMITS.get(app_id, 0.0)
            elapsed = time.time() - last
            if elapsed < _REGEN_LIMIT_PER_APP_SECONDS:
                retry_after = max(1, math.ceil(_REGEN_LIMIT_PER_APP_SECONDS - elapsed))
                raise APIHTTPException(
                    HTTP_429_TOO_MANY_REQUESTS,
                    "Regenerate rate limit exceeded - try again shortly.",
                    code="REGENERATE_RATE_LIMITED",
                    headers={"Retry-After": str(retry_after)},
                )
            _REGEN_LIMITS[app_id] = time.time()
        result = run.get("result") or {}
        optimized = result.get("optimized_resume") or ""
        cover = result.get("cover_letter") or ""
        # _extract_results' placeholder strings are not exportable text.
        if optimized == RESULT_PLACEHOLDERS["optimized_resume"]:
            optimized = ""
        if cover == RESULT_PLACEHOLDERS["cover_letter"]:
            cover = ""
        needed_text = optimized if kind.startswith("resume-") else cover
        if not needed_text.strip():
            raise APIHTTPException(
                HTTP_404_NOT_FOUND,
                "Stored run text not available for regeneration.",
                code="ARTIFACT_REGEN_UNAVAILABLE",
            )
        app_row = default_workspace_store().get_application(app_id)
        job_text = str((app_row or {}).get("job_text") or "")
        request_dir = agent_config.OUTPUT_ROOT / str(uuid4())
        exported = export_documents(
            optimized,
            cover,
            request_dir,
            theme=str(result.get("resume_theme") or ""),
            job_text=job_text,
            paper_size=str(result.get("paper_size") or ""),
            latex_template=str(result.get("latex_template") or ""),
        )
        path = Path(exported.get(export_key) or "")
        if not path.is_file():
            raise APIHTTPException(
                HTTP_404_NOT_FOUND,
                "Artifact could not be regenerated.",
                code="ARTIFACT_REGEN_UNAVAILABLE",
            )
        content_type = _ARTIFACT_CONTENT_TYPES.get(
            path.suffix.lower(), "application/octet-stream")
        return FileResponse(
            path,
            media_type=content_type,
            headers={"Content-Disposition": build_content_disposition(path.name)},
        )

    frontend_dist = (Path(__file__).resolve().parents[1] / "frontend" / "dist").resolve()
    if frontend_dist.is_dir():
        from fastapi.staticfiles import StaticFiles
        app.mount("/", StaticFiles(directory=str(frontend_dist), html=True), name="frontend")

    return app


app = create_app()


__all__ = ["APIHTTPException", "app", "create_app", "require_auth", "runners"]
