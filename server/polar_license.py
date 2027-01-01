"""Stateless Polar license key validation and bounded free-trial tracking.

Validates license keys directly against Polar's OpenAPI 2026-10 endpoints
without storing billing records in a local database (so webhooks are not
required for this posture). Uses stdlib + ``httpx`` only.
"""

from __future__ import annotations

from collections import OrderedDict
import contextlib
from dataclasses import dataclass
from datetime import datetime, timezone
import hashlib
import hmac
import ipaddress
import os
from pathlib import Path
import sqlite3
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
    trial_ip_limit: int = 4
    trial_db_path: str | None = None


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


def _parse_trial_db_path(raw: str) -> str | None:
    text = (raw or "").strip()
    if not text or text.lower() in {"off", "none", "memory", ":memory:"}:
        return None
    return text


def _parse_trial_ip_limit(raw: str, default: int) -> int:
    text = (raw or "").strip()
    if not text:
        return default
    try:
        value = int(text)
    except ValueError:
        return default
    if value < 0:
        return default
    return min(500, value)


def _canonicalize_ip(client_ip: str | None) -> str | None:
    normalized = (client_ip or "").strip()[:64]
    if not normalized or normalized.lower() == "unknown":
        return None
    try:
        addr = ipaddress.ip_address(normalized)
        if isinstance(addr, ipaddress.IPv6Address) and addr.ipv4_mapped is not None:
            return str(addr.ipv4_mapped)
        return str(addr)
    except ValueError:
        return normalized.lower()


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
    raw_ip_limit = os.environ.get("POLAR_FREE_TRIAL_IP_RUNS", "").strip()
    default_ip_limit = min(500, trial_runs_limit * 2)
    trial_ip_limit = _parse_trial_ip_limit(raw_ip_limit, default_ip_limit)
    trial_db_path = _parse_trial_db_path(os.environ.get("POLAR_TRIAL_DB_PATH", ""))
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
        trial_ip_limit=trial_ip_limit,
        trial_db_path=trial_db_path,
    )


def _hash_digest(parts: tuple[str, ...]) -> str:
    h = hashlib.sha256()
    for part in parts:
        h.update(part.encode("utf-8"))
        h.update(b"\x00")
    return h.hexdigest()


def _trial_digest(parts: tuple[str, ...]) -> str:
    secret = os.environ.get("POLAR_TRIAL_HASH_SECRET", "").strip()
    if not secret:
        return _hash_digest(parts)
    payload = b"".join(part.encode("utf-8") + b"\x00" for part in parts)
    return hmac.new(secret.encode("utf-8"), payload, hashlib.sha256).hexdigest()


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
    """Thread-safe bounded free-trial counter with optional SQLite persistence
    and secondary per-IP ceiling. Designed for single-process hosts (e.g.
    Cloud Run ``--max-instances=1``); stores SHA-256 / HMAC-SHA256 digests only."""

    def __init__(
        self,
        max_entries: int = _MAX_TRIAL_ENTRIES,
        *,
        db_path: str | Path | None = None,
    ) -> None:
        self._max_entries = max(1, max_entries)
        self._db_path = Path(db_path) if db_path is not None else None
        self._lock = threading.Lock()
        self._counts: OrderedDict[str, int] = OrderedDict()
        self._inflight: dict[str, int] = {}
        if self._db_path is not None:
            self._init_db()

    def _connect(self) -> sqlite3.Connection:
        assert self._db_path is not None
        conn = sqlite3.connect(str(self._db_path), timeout=5.0, isolation_level=None)
        try:
            conn.execute("PRAGMA busy_timeout=5000")
        except Exception:
            conn.close()
            raise
        return conn

    def _init_db(self) -> None:
        assert self._db_path is not None
        self._db_path.parent.mkdir(parents=True, exist_ok=True)
        with contextlib.closing(self._connect()) as conn:
            conn.execute("PRAGMA journal_mode=WAL")
            conn.execute(
                """
                CREATE TABLE IF NOT EXISTS trial_usage (
                    key_hash TEXT PRIMARY KEY,
                    used INTEGER NOT NULL DEFAULT 0,
                    updated_at REAL NOT NULL
                )
                """
            )

    def _key(self, client_id: str) -> str:
        normalized = (client_id or "anonymous").strip()[:_MAX_CLIENT_ID_LEN] or "anonymous"
        return _trial_digest(("canto-trial-v1", normalized))

    def _ip_key(self, client_ip: str | None) -> str | None:
        canonical = _canonicalize_ip(client_ip)
        if canonical is None:
            return None
        return _trial_digest(("canto-trial-ip-v1", canonical))

    def _evict_locked(self) -> None:
        if len(self._counts) <= self._max_entries:
            return
        # Never drop keys with active in-flight reservations, or concurrent calls could overshoot limits.
        for candidate in list(self._counts):
            if len(self._counts) <= self._max_entries:
                break
            if self._inflight.get(candidate, 0) > 0:
                continue
            self._counts.pop(candidate, None)

    def _db_get_used(self, keys: list[str]) -> dict[str, int]:
        if self._db_path is None or not keys:
            return {}
        placeholders = ",".join("?" for _ in keys)
        with contextlib.closing(self._connect()) as conn:
            rows = conn.execute(
                f"SELECT key_hash, used FROM trial_usage WHERE key_hash IN ({placeholders})",
                keys,
            ).fetchall()
        return {str(k): int(v) for k, v in rows}

    def _db_increment(self, keys: list[str]) -> dict[str, int]:
        if self._db_path is None or not keys:
            return {}
        now = time.time()
        with contextlib.closing(self._connect()) as conn:
            conn.execute("BEGIN IMMEDIATE")
            try:
                for k in keys:
                    conn.execute(
                        """
                        INSERT INTO trial_usage (key_hash, used, updated_at)
                        VALUES (?, 1, ?)
                        ON CONFLICT(key_hash) DO UPDATE SET
                            used = used + 1,
                            updated_at = excluded.updated_at
                        """,
                        (k, now),
                    )
                conn.execute(
                    """
                    DELETE FROM trial_usage
                    WHERE key_hash NOT IN (
                        SELECT key_hash FROM trial_usage
                        ORDER BY updated_at DESC, rowid DESC
                        LIMIT ?
                    )
                    """,
                    (self._max_entries,),
                )
                placeholders = ",".join("?" for _ in keys)
                rows = conn.execute(
                    f"SELECT key_hash, used FROM trial_usage WHERE key_hash IN ({placeholders})",
                    keys,
                ).fetchall()
                conn.execute("COMMIT")
            except Exception:
                if conn.in_transaction:
                    with contextlib.suppress(sqlite3.Error):
                        conn.execute("ROLLBACK")
                raise
        return {str(k): int(v) for k, v in rows}

    def _get_committed_locked(self, key: str) -> int:
        if self._db_path is not None:
            return self._db_get_used([key]).get(key, 0)
        return self._counts.get(key, 0)

    def _inc_committed_locked(self, keys: list[str]) -> dict[str, int]:
        if self._db_path is not None:
            updated = self._db_increment(keys)
            for k, v in updated.items():
                self._counts[k] = v
                self._counts.move_to_end(k)
            self._evict_locked()
            return updated
        out: dict[str, int] = {}
        for k in keys:
            next_count = self._counts.get(k, 0) + 1
            self._counts[k] = next_count
            self._counts.move_to_end(k)
            out[k] = next_count
        self._evict_locked()
        return out

    def get_used(self, client_id: str) -> int:
        key = self._key(client_id)
        with self._lock:
            return self._get_committed_locked(key)

    def get_ip_used(self, client_ip: str | None) -> int:
        ip_key = self._ip_key(client_ip)
        if ip_key is None:
            return 0
        with self._lock:
            return self._get_committed_locked(ip_key)

    def status(
        self,
        client_id: str,
        limit: int,
        *,
        client_ip: str | None = None,
        ip_limit: int | None = None,
    ) -> tuple[int, int]:
        """Return ``(client_used, effective_remaining)`` in a single locked read."""
        safe_limit = max(0, limit)
        key = self._key(client_id)
        ip_key = self._ip_key(client_ip) if (ip_limit is not None and ip_limit > 0) else None
        with self._lock:
            if self._db_path is not None:
                lookup = [key] + ([ip_key] if ip_key and ip_key != key else [])
                db_counts = self._db_get_used(lookup)
                client_committed = db_counts.get(key, 0)
                ip_committed = db_counts.get(ip_key, 0) if ip_key else 0
            else:
                client_committed = self._counts.get(key, 0)
                ip_committed = self._counts.get(ip_key, 0) if ip_key else 0
            client_rem = max(0, safe_limit - (client_committed + self._inflight.get(key, 0)))
            if ip_key is None or ip_limit is None:
                return client_committed, client_rem
            ip_rem = max(0, ip_limit - (ip_committed + self._inflight.get(ip_key, 0)))
            return client_committed, min(client_rem, ip_rem)

    def remaining(
        self,
        client_id: str,
        limit: int,
        *,
        client_ip: str | None = None,
        ip_limit: int | None = None,
    ) -> int:
        _used, rem = self.status(client_id, limit, client_ip=client_ip, ip_limit=ip_limit)
        return rem

    def reserve(
        self,
        client_id: str,
        limit: int,
        *,
        client_ip: str | None = None,
        ip_limit: int | None = None,
    ) -> bool:
        """Atomically reserve one trial slot if both client and optional IP budgets allow."""
        safe_limit = max(0, limit)
        key = self._key(client_id)
        ip_key = self._ip_key(client_ip) if (ip_limit is not None and ip_limit > 0) else None
        with self._lock:
            if self._db_path is not None:
                lookup = [key] + ([ip_key] if ip_key and ip_key != key else [])
                db_counts = self._db_get_used(lookup)
                client_committed = db_counts.get(key, 0)
                ip_committed = db_counts.get(ip_key, 0) if ip_key else 0
            else:
                client_committed = self._counts.get(key, 0)
                ip_committed = self._counts.get(ip_key, 0) if ip_key else 0
            client_reserved = self._inflight.get(key, 0)
            if client_committed + client_reserved >= safe_limit:
                return False
            if ip_key is not None and ip_limit is not None:
                ip_reserved = self._inflight.get(ip_key, 0)
                if ip_committed + ip_reserved >= ip_limit:
                    return False
            if key not in self._counts:
                self._counts[key] = client_committed
            self._counts.move_to_end(key)
            self._inflight[key] = client_reserved + 1
            if ip_key is not None and ip_key != key:
                if ip_key not in self._counts:
                    self._counts[ip_key] = ip_committed
                self._counts.move_to_end(ip_key)
                self._inflight[ip_key] = self._inflight.get(ip_key, 0) + 1
            self._evict_locked()
            return True

    def _dec_inflight_locked(self, key: str) -> None:
        reserved = self._inflight.get(key, 0)
        if reserved > 1:
            self._inflight[key] = reserved - 1
        elif reserved == 1:
            self._inflight.pop(key, None)

    def commit_reservation(
        self,
        client_id: str,
        *,
        client_ip: str | None = None,
    ) -> int:
        """Promote one in-flight reservation into a completed trial run."""
        key = self._key(client_id)
        ip_key = self._ip_key(client_ip)
        keys = [key] + ([ip_key] if ip_key and ip_key != key else [])
        with self._lock:
            for k in keys:
                self._dec_inflight_locked(k)
            updated = self._inc_committed_locked(keys)
            return updated.get(key, 0)

    def release_reservation(
        self,
        client_id: str,
        *,
        client_ip: str | None = None,
    ) -> None:
        """Release one in-flight reservation without consuming a trial run."""
        key = self._key(client_id)
        ip_key = self._ip_key(client_ip)
        with self._lock:
            self._dec_inflight_locked(key)
            if ip_key and ip_key != key:
                self._dec_inflight_locked(ip_key)

    def record_run(
        self,
        client_id: str,
        *,
        client_ip: str | None = None,
    ) -> int:
        key = self._key(client_id)
        ip_key = self._ip_key(client_ip)
        keys = [key] + ([ip_key] if ip_key and ip_key != key else [])
        with self._lock:
            updated = self._inc_committed_locked(keys)
            return updated.get(key, 0)

    def reset(self) -> None:
        with self._lock:
            self._counts.clear()
            self._inflight.clear()
            if self._db_path is not None and self._db_path.exists():
                with contextlib.closing(self._connect()) as conn:
                    conn.execute("DELETE FROM trial_usage")


_TRACKER_LOCK = threading.Lock()
_DEFAULT_TRIAL_TRACKER: TrialUsageTracker | None = None
_DEFAULT_TRIAL_DB_PATH: str | None = None


def default_trial_tracker() -> TrialUsageTracker:
    """Return the process-wide trial usage tracker matching ``POLAR_TRIAL_DB_PATH``."""
    global _DEFAULT_TRIAL_TRACKER, _DEFAULT_TRIAL_DB_PATH
    desired_path = _parse_trial_db_path(os.environ.get("POLAR_TRIAL_DB_PATH", ""))
    normalized = str(Path(desired_path).resolve()) if desired_path is not None else None
    with _TRACKER_LOCK:
        if _DEFAULT_TRIAL_TRACKER is None or _DEFAULT_TRIAL_DB_PATH != normalized:
            _DEFAULT_TRIAL_TRACKER = TrialUsageTracker(db_path=desired_path)
            _DEFAULT_TRIAL_DB_PATH = normalized
        return _DEFAULT_TRIAL_TRACKER


def reset_trial_tracker() -> None:
    """Reset the process-wide trial usage tracker."""
    global _DEFAULT_TRIAL_TRACKER, _DEFAULT_TRIAL_DB_PATH
    with _TRACKER_LOCK:
        if _DEFAULT_TRIAL_TRACKER is not None:
            _DEFAULT_TRIAL_TRACKER.reset()
        _DEFAULT_TRIAL_TRACKER = None
        _DEFAULT_TRIAL_DB_PATH = None
