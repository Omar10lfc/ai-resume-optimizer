"""Stateless Polar license key validation and bounded free-trial tracking.

Validates license keys directly against Polar's OpenAPI 2026-10 endpoints
without storing billing records in a local database (so webhooks are not
required for this posture). Uses stdlib + ``httpx`` only.
"""

from __future__ import annotations

from collections import OrderedDict
from dataclasses import dataclass
from datetime import datetime, timezone
import hashlib
import os
import threading
import time
from typing import Any, Callable, Literal
from urllib.parse import urlparse

import httpx

DEFAULT_POLAR_ORGANIZATION_ID = "4912c183-234e-42a6-9ecb-e45379f669b2"
POLAR_API_BASES: dict[str, str] = {
    "production": "https://api.polar.sh",
    "sandbox": "https://sandbox-api.polar.sh",
}
CLIENT_LICENSE_KEY_HEADER = "X-Canto-License-Key"
CLIENT_TRIAL_ID_HEADER = "X-Canto-Client-Id"

_MAX_CACHE_ENTRIES = 2048
_MAX_TRIAL_ENTRIES = 10_000
_REQUEST_TIMEOUT_SECONDS = 8.0
_MAX_KEY_LEN = 256
_MAX_CLIENT_ID_LEN = 128


@dataclass(frozen=True)
class PolarConfig:
    organization_id: str
    environment: Literal["production", "sandbox"]
    benefit_id: str | None
    access_token: str | None
    required: bool
    trial_runs_limit: int
    checkout_url: str | None
    cache_ttl_seconds: int


@dataclass(frozen=True)
class LicenseValidationResult:
    valid: bool
    status: str
    message: str
    display_key: str | None = None
    expires_at: str | None = None
    cached: bool = False


def _parse_bool(raw: str) -> bool:
    return (raw or "").strip().lower() in {"1", "true", "yes", "on"}


def _parse_clamped_int(raw: str, default: int, *, minimum: int, maximum: int) -> int:
    text = (raw or "").strip()
    if not text:
        return default
    try:
        value = int(text)
    except ValueError:
        return default
    return max(minimum, min(maximum, value))


def _sanitize_checkout_url(raw: str) -> str | None:
    candidate = (raw or "").strip()
    if not candidate or len(candidate) > 512:
        return None
    if any(ch.isspace() or ord(ch) < 0x20 or ord(ch) == 0x7F for ch in candidate):
        return None
    try:
        parsed = urlparse(candidate)
    except ValueError:
        return None
    if (
        parsed.scheme.lower() != "https"
        or not parsed.hostname
        or parsed.username is not None
        or parsed.password is not None
    ):
        return None
    return candidate


def load_polar_config() -> PolarConfig:
    """Read current Polar settings from process environment."""
    org_id = (
        os.environ.get("POLAR_ORGANIZATION_ID", "").strip()
        or DEFAULT_POLAR_ORGANIZATION_ID
    )
    raw_env = os.environ.get("POLAR_ENVIRONMENT", "production").strip().lower()
    environment: Literal["production", "sandbox"] = (
        "sandbox" if raw_env == "sandbox" else "production"
    )
    benefit_id = os.environ.get("POLAR_BENEFIT_ID", "").strip() or None
    access_token = os.environ.get("POLAR_ACCESS_TOKEN", "").strip() or None
    required = _parse_bool(os.environ.get("POLAR_LICENSE_REQUIRED", ""))
    trial_runs_limit = _parse_clamped_int(
        os.environ.get("POLAR_FREE_TRIAL_RUNS", ""),
        2,
        minimum=0,
        maximum=100,
    )
    checkout_url = _sanitize_checkout_url(os.environ.get("POLAR_CHECKOUT_URL", ""))
    cache_ttl_seconds = _parse_clamped_int(
        os.environ.get("POLAR_LICENSE_CACHE_TTL_SECONDS", ""),
        300,
        minimum=0,
        maximum=3600,
    )
    return PolarConfig(
        organization_id=org_id,
        environment=environment,
        benefit_id=benefit_id,
        access_token=access_token,
        required=required,
        trial_runs_limit=trial_runs_limit,
        checkout_url=checkout_url,
        cache_ttl_seconds=cache_ttl_seconds,
    )


def _hash_digest(parts: tuple[str, ...]) -> str:
    h = hashlib.sha256()
    for part in parts:
        h.update(part.encode("utf-8"))
        h.update(b"\x00")
    return h.hexdigest()


class _BoundedLicenseCache:
    """Thread-safe bounded TTL cache keyed by SHA-256 digests."""

    def __init__(self, max_entries: int = _MAX_CACHE_ENTRIES) -> None:
        self._max_entries = max(1, max_entries)
        self._lock = threading.Lock()
        self._items: OrderedDict[str, tuple[float, LicenseValidationResult]] = (
            OrderedDict()
        )

    def get(self, key: str) -> LicenseValidationResult | None:
        now = time.monotonic()
        with self._lock:
            entry = self._items.get(key)
            if entry is None:
                return None
            expires_at, result = entry
            if now >= expires_at:
                self._items.pop(key, None)
                return None
            self._items.move_to_end(key)
            return LicenseValidationResult(
                valid=result.valid,
                status=result.status,
                message=result.message,
                display_key=result.display_key,
                expires_at=result.expires_at,
                cached=True,
            )

    def set(self, key: str, value: LicenseValidationResult, ttl_seconds: int) -> None:
        if ttl_seconds <= 0:
            return
        expires_at = time.monotonic() + ttl_seconds
        with self._lock:
            self._items[key] = (expires_at, value)
            self._items.move_to_end(key)
            while len(self._items) > self._max_entries:
                self._items.popitem(last=False)

    def clear(self) -> None:
        with self._lock:
            self._items.clear()


_LICENSE_CACHE = _BoundedLicenseCache()


def clear_license_cache() -> None:
    """Clear the in-memory Polar validation cache."""
    _LICENSE_CACHE.clear()


def _parse_iso_utc(raw: Any) -> datetime | None:
    if not isinstance(raw, str) or not raw.strip():
        return None
    text = raw.strip()
    if text.endswith("Z"):
        text = text[:-1] + "+00:00"
    try:
        dt = datetime.fromisoformat(text)
    except ValueError:
        return None
    if dt.tzinfo is None:
        return dt.replace(tzinfo=timezone.utc)
    return dt.astimezone(timezone.utc)


def _extract_error_message(response: httpx.Response, fallback: str) -> str:
    try:
        data = response.json()
    except ValueError:
        return fallback
    if isinstance(data, dict):
        detail = data.get("detail")
        if isinstance(detail, str) and detail.strip():
            return detail.strip()[:240]
        err = data.get("error")
        if isinstance(err, str) and err.strip():
            return err.strip()[:240]
    return fallback


def validate_polar_license_key(
    license_key: str,
    *,
    config: PolarConfig | None = None,
    http_post: Callable[..., httpx.Response] | None = None,
) -> LicenseValidationResult:
    """Validate a Canto license key against Polar without leaking secrets."""
    cfg = config if config is not None else load_polar_config()
    trimmed = (license_key or "").strip()
    if not trimmed:
        return LicenseValidationResult(
            valid=False,
            status="missing",
            message="Enter a Polar license key to verify it.",
        )
    if len(trimmed) > _MAX_KEY_LEN:
        return LicenseValidationResult(
            valid=False,
            status="invalid",
            message="This license key format is not valid.",
        )

    cache_key = _hash_digest(
        (cfg.environment, cfg.organization_id.lower(), (cfg.benefit_id or "").lower(), trimmed)
    )
    if cfg.cache_ttl_seconds > 0:
        cached = _LICENSE_CACHE.get(cache_key)
        if cached is not None:
            return cached

    base_url = POLAR_API_BASES[cfg.environment]
    headers: dict[str, str] = {
        "Content-Type": "application/json",
        "Polar-Version": "2026-10",
    }
    if cfg.access_token:
        url = f"{base_url}/v1/license-keys/validate"
        headers["Authorization"] = f"Bearer {cfg.access_token}"
    else:
        url = f"{base_url}/v1/customer-portal/license-keys/validate"

    body: dict[str, Any] = {
        "key": trimmed,
        "organization_id": cfg.organization_id,
    }
    if cfg.benefit_id:
        body["benefit_id"] = cfg.benefit_id

    post_fn = http_post or httpx.post
    try:
        response = post_fn(
            url,
            json=body,
            headers=headers,
            timeout=_REQUEST_TIMEOUT_SECONDS,
        )
    except httpx.HTTPError:
        return LicenseValidationResult(
            valid=False,
            status="upstream_error",
            message="Could not reach Polar to verify your license key. Try again shortly.",
        )

    if response.status_code == 404:
        result = LicenseValidationResult(
            valid=False,
            status="invalid",
            message="This license key was not found for Canto.",
        )
        _LICENSE_CACHE.set(cache_key, result, cfg.cache_ttl_seconds)
        return result

    if response.status_code in (400, 422):
        msg = _extract_error_message(
            response,
            "This license key is invalid, expired, or revoked.",
        )
        result = LicenseValidationResult(valid=False, status="invalid", message=msg)
        _LICENSE_CACHE.set(cache_key, result, cfg.cache_ttl_seconds)
        return result

    if response.status_code >= 500 or response.status_code == 429:
        return LicenseValidationResult(
            valid=False,
            status="upstream_error",
            message="Polar license verification is temporarily unavailable. Try again shortly.",
        )

    if response.status_code != 200:
        return LicenseValidationResult(
            valid=False,
            status="upstream_error",
            message="Polar returned an unexpected response while checking the license key.",
        )

    try:
        data = response.json()
    except ValueError:
        return LicenseValidationResult(
            valid=False,
            status="upstream_error",
            message="Polar returned an unreadable response while checking the license key.",
        )

    if not isinstance(data, dict):
        return LicenseValidationResult(
            valid=False,
            status="upstream_error",
            message="Polar returned an invalid response payload.",
        )

    resp_org = str(data.get("organization_id") or "").strip().lower()
    if resp_org != cfg.organization_id.strip().lower():
        result = LicenseValidationResult(
            valid=False,
            status="invalid",
            message="This license key does not belong to Canto.",
        )
        _LICENSE_CACHE.set(cache_key, result, cfg.cache_ttl_seconds)
        return result

    if cfg.benefit_id:
        resp_benefit = str(data.get("benefit_id") or "").strip().lower()
        if resp_benefit != cfg.benefit_id.strip().lower():
            result = LicenseValidationResult(
                valid=False,
                status="invalid",
                message="This license key is not valid for this Canto license benefit.",
            )
            _LICENSE_CACHE.set(cache_key, result, cfg.cache_ttl_seconds)
            return result

    status_value = str(data.get("status") or "").strip().lower()
    if status_value != "granted":
        result = LicenseValidationResult(
            valid=False,
            status=status_value or "invalid",
            message="This license key is not active.",
        )
        _LICENSE_CACHE.set(cache_key, result, cfg.cache_ttl_seconds)
        return result

    raw_expires = data.get("expires_at")
    expires_str = raw_expires if isinstance(raw_expires, str) else None
    expires_dt = _parse_iso_utc(raw_expires)
    if raw_expires is not None and expires_dt is None:
        result = LicenseValidationResult(
            valid=False,
            status="invalid",
            message="This license key expiry could not be verified.",
        )
        _LICENSE_CACHE.set(cache_key, result, cfg.cache_ttl_seconds)
        return result
    now_utc = datetime.now(timezone.utc)
    if expires_dt is not None and expires_dt <= now_utc:
        result = LicenseValidationResult(
            valid=False,
            status="expired",
            message="This license key has expired.",
            expires_at=expires_str,
        )
        _LICENSE_CACHE.set(cache_key, result, cfg.cache_ttl_seconds)
        return result

    usage = data.get("usage")
    limit_usage = data.get("limit_usage")
    if (
        isinstance(limit_usage, int)
        and not isinstance(limit_usage, bool)
        and isinstance(usage, int)
        and not isinstance(usage, bool)
        and limit_usage >= 0
        and usage >= limit_usage
    ):
        result = LicenseValidationResult(
            valid=False,
            status="limit_exceeded",
            message="This license key has reached its usage limit.",
            expires_at=expires_str,
        )
        _LICENSE_CACHE.set(cache_key, result, cfg.cache_ttl_seconds)
        return result

    display_key = (
        data.get("display_key")
        if isinstance(data.get("display_key"), str) and data.get("display_key")
        else None
    )
    result = LicenseValidationResult(
        valid=True,
        status="granted",
        message="Lifetime license is active.",
        display_key=display_key,
        expires_at=expires_str,
    )
    effective_ttl = cfg.cache_ttl_seconds
    if expires_dt is not None and effective_ttl > 0:
        seconds_left = int((expires_dt - now_utc).total_seconds())
        effective_ttl = max(0, min(effective_ttl, seconds_left))
    _LICENSE_CACHE.set(cache_key, result, effective_ttl)
    return result


class TrialUsageTracker:
    """Thread-safe bounded in-memory free-trial counter with atomic reservations."""

    def __init__(self, max_entries: int = _MAX_TRIAL_ENTRIES) -> None:
        self._max_entries = max(1, max_entries)
        self._lock = threading.Lock()
        self._counts: OrderedDict[str, int] = OrderedDict()
        self._inflight: dict[str, int] = {}

    def _key(self, client_id: str) -> str:
        normalized = (client_id or "anonymous").strip()[:_MAX_CLIENT_ID_LEN] or "anonymous"
        return _hash_digest(("canto-trial-v1", normalized))

    def _evict_locked(self) -> None:
        while len(self._counts) > self._max_entries:
            oldest_key, _ = self._counts.popitem(last=False)
            self._inflight.pop(oldest_key, None)

    def get_used(self, client_id: str) -> int:
        key = self._key(client_id)
        with self._lock:
            return self._counts.get(key, 0)

    def remaining(self, client_id: str, limit: int) -> int:
        safe_limit = max(0, limit)
        key = self._key(client_id)
        with self._lock:
            committed = self._counts.get(key, 0)
            reserved = self._inflight.get(key, 0)
            return max(0, safe_limit - (committed + reserved))

    def reserve(self, client_id: str, limit: int) -> bool:
        """Atomically reserve one trial slot if ``used + inflight < limit``."""
        safe_limit = max(0, limit)
        key = self._key(client_id)
        with self._lock:
            committed = self._counts.get(key, 0)
            reserved = self._inflight.get(key, 0)
            if committed + reserved >= safe_limit:
                return False
            if key not in self._counts:
                self._counts[key] = 0
            self._counts.move_to_end(key)
            self._inflight[key] = reserved + 1
            self._evict_locked()
            return True

    def commit_reservation(self, client_id: str) -> int:
        """Promote one in-flight reservation into a completed trial run."""
        key = self._key(client_id)
        with self._lock:
            reserved = self._inflight.get(key, 0)
            if reserved > 1:
                self._inflight[key] = reserved - 1
            elif reserved == 1:
                self._inflight.pop(key, None)
            next_count = self._counts.get(key, 0) + 1
            self._counts[key] = next_count
            self._counts.move_to_end(key)
            self._evict_locked()
            return next_count

    def release_reservation(self, client_id: str) -> None:
        """Release one in-flight reservation without consuming a trial run."""
        key = self._key(client_id)
        with self._lock:
            reserved = self._inflight.get(key, 0)
            if reserved > 1:
                self._inflight[key] = reserved - 1
            else:
                self._inflight.pop(key, None)

    def record_run(self, client_id: str) -> int:
        key = self._key(client_id)
        with self._lock:
            next_count = self._counts.get(key, 0) + 1
            self._counts[key] = next_count
            self._counts.move_to_end(key)
            self._evict_locked()
            return next_count

    def reset(self) -> None:
        with self._lock:
            self._counts.clear()
            self._inflight.clear()


_DEFAULT_TRIAL_TRACKER = TrialUsageTracker()


def default_trial_tracker() -> TrialUsageTracker:
    """Return the process-wide trial usage tracker."""
    return _DEFAULT_TRIAL_TRACKER


def reset_trial_tracker() -> None:
    """Reset the process-wide trial usage tracker."""
    _DEFAULT_TRIAL_TRACKER.reset()
