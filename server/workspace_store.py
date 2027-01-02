"""Unified workspace persistence for runs, application history, checkpoints, and artifacts."""

from __future__ import annotations

import hashlib
import json
import math
import re
import shutil
import sqlite3
import threading
import time
from contextlib import contextmanager
from dataclasses import dataclass
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Callable, Iterator, Literal, Protocol, TypeVar

from agent import config as agent_config
from agent.db_utils import checkpoint_wal, ensure_db_migrations

_T = TypeVar("_T")


_MAX_SQLITE_INT = (1 << 63) - 1


_RUNS_SCHEMA = (
    """
    CREATE TABLE IF NOT EXISTS runs (
        session       TEXT PRIMARY KEY,
        status        TEXT NOT NULL,
        step          TEXT NOT NULL DEFAULT '',
        error         TEXT NOT NULL DEFAULT '',
        missing_skills TEXT NOT NULL DEFAULT '',
        result_json   TEXT,
        created_at    REAL NOT NULL,
        updated_at    REAL NOT NULL
    )
    """,
    """
    CREATE TABLE IF NOT EXISTS idempotency_keys (
        key           TEXT PRIMARY KEY,
        endpoint      TEXT NOT NULL,
        request_hash  TEXT NOT NULL,
        state         TEXT NOT NULL,
        response_json TEXT,
        error_message TEXT NOT NULL DEFAULT '',
        created_at    REAL NOT NULL,
        updated_at    REAL NOT NULL,
        expires_at    REAL NOT NULL
    )
    """,
    """
    CREATE INDEX IF NOT EXISTS idx_idempotency_expires
        ON idempotency_keys(expires_at)
    """,
)


@dataclass(frozen=True)
class IdempotencyClaim:
    """Outcome of atomically claiming a client ``Idempotency-Key``."""

    status: Literal[
        "acquired",
        "payload_mismatch",
        "in_progress",
        "succeeded",
        "failed",
        "unknown",
    ]
    response: dict | None = None
    error_message: str = ""

ALLOWED_APPLICATION_STATUSES = frozenset({
    "saved",
    "tailored",
    "applied",
    "interviewing",
    "offer",
    "archived",
    "active",
    "rejected",
})
APPLIED_STAGE_STATUSES = frozenset({"applied", "interviewing", "offer"})
ALLOWED_STORY_LENSES = frozenset({"", "success", "failure", "leadership", "brag"})
ALLOWED_DEBRIEF_CATEGORIES = frozenset({
    "technical",
    "behavioral",
    "system_design",
    "domain",
    "curveball",
})
MAX_DEBRIEF_QUESTIONS = 30
MAX_DEBRIEF_RAW_THOUGHTS = 6000
MAX_DEBRIEF_ROUND_LEN = 80
MAX_DEBRIEF_INTERVIEWERS_LEN = 200
MAX_DEBRIEF_NEXT_STEP_LEN = 600
MAX_PROOF_PROJECT_TAG_LEN = 60
MAX_PROOF_EVIDENCE_URL_LEN = 500


def _validate_evidence_url(raw: object) -> str:
    if raw is None:
        return ""
    trimmed = str(raw).strip()
    if not trimmed:
        return ""
    if len(trimmed) > MAX_PROOF_EVIDENCE_URL_LEN:
        raise ValueError(
            f"evidence_url must be {MAX_PROOF_EVIDENCE_URL_LEN} characters or fewer."
        )
    if "\\" in trimmed or any(ch.isspace() or ord(ch) < 32 or (127 <= ord(ch) <= 159) for ch in trimmed):
        raise ValueError("evidence_url must not contain whitespace, backslashes, or control characters.")
    from urllib.parse import urlsplit
    parts = urlsplit(trimmed)
    if parts.scheme.lower() != "https" or not parts.hostname:
        raise ValueError("evidence_url must be a valid https:// URL.")
    if parts.username is not None or parts.password is not None:
        raise ValueError("evidence_url must not include embedded credentials.")
    try:
        _ = parts.port
    except ValueError:
        raise ValueError("evidence_url contains an invalid port.") from None
    return trimmed


def _sanitize_evidence_url(raw: object) -> str:
    try:
        return _validate_evidence_url(raw)
    except ValueError:
        return ""

_APPLICATION_SUMMARY_SELECT = """
    SELECT a.id, a.title, a.status, a.note, a.company_values, a.applied_at,
           a.created_at, a.updated_at,
           COUNT(r.id)       AS attempts,
           MAX(r.score)      AS best_score,
           MAX(r.created_at) AS last_run_at
    FROM applications a LEFT JOIN runs r
      ON r.application_id = a.id
"""

MAX_RESUME_PROFILES = 10
MAX_SNAPSHOTS_PER_PROFILE = 20
MAX_PROFILE_NAME_LEN = 60
MAX_PROFILE_TARGET_ROLE_LEN = 100
MAX_PROFILE_RESUME_CHARS = 50_000
MAX_SNAPSHOT_LABEL_LEN = 80
MAX_GAP_PLANS = 50
MAX_GAP_SKILL_LEN = 80
MAX_GAP_PROJECT_TITLE_LEN = 120
MAX_GAP_MILESTONES = 12
MAX_GAP_MILESTONE_LABEL_LEN = 160
ALLOWED_GAP_PLAN_STATUSES = frozenset({"planned", "in_progress", "completed"})

_PROFILE_SCHEMA = """
CREATE TABLE IF NOT EXISTS applications (
    id          INTEGER PRIMARY KEY AUTOINCREMENT,
    jd_hash     TEXT NOT NULL,
    resume_hash TEXT NOT NULL,
    title       TEXT NOT NULL DEFAULT '',
    job_text    TEXT NOT NULL DEFAULT '',
    resume_text TEXT NOT NULL DEFAULT '',
    status      TEXT NOT NULL DEFAULT 'tailored',
    note        TEXT NOT NULL DEFAULT '',
    company_values TEXT NOT NULL DEFAULT '',
    applied_at  REAL,
    created_at  REAL NOT NULL,
    updated_at  REAL NOT NULL,
    cover_letter_text TEXT NOT NULL DEFAULT '',
    artifact_paths    TEXT NOT NULL DEFAULT '[]'
);
CREATE UNIQUE INDEX IF NOT EXISTS idx_applications_pair
    ON applications(jd_hash, resume_hash);
CREATE TABLE IF NOT EXISTS runs (
    id             INTEGER PRIMARY KEY AUTOINCREMENT,
    application_id INTEGER NOT NULL REFERENCES applications(id) ON DELETE CASCADE,
    session        TEXT NOT NULL DEFAULT '',
    score          REAL NOT NULL DEFAULT 0,
    ats_percentage REAL NOT NULL DEFAULT 0,
    llm_score      REAL NOT NULL DEFAULT 0,
    review_failed  INTEGER NOT NULL DEFAULT 0,
    result_json    TEXT,
    created_at     REAL NOT NULL,
    updated_at     REAL NOT NULL
);
CREATE INDEX IF NOT EXISTS idx_runs_application
    ON runs(application_id, created_at);
CREATE TABLE IF NOT EXISTS proof_items (
    id            INTEGER PRIMARY KEY AUTOINCREMENT,
    title         TEXT NOT NULL,
    story         TEXT NOT NULL,
    skills_json   TEXT NOT NULL DEFAULT '[]',
    story_lens    TEXT NOT NULL DEFAULT '',
    happened_at   REAL,
    project_tag   TEXT NOT NULL DEFAULT '',
    evidence_url  TEXT NOT NULL DEFAULT '',
    source_app_id INTEGER REFERENCES applications(id) ON DELETE SET NULL,
    created_at    REAL NOT NULL,
    updated_at    REAL NOT NULL
);
CREATE INDEX IF NOT EXISTS idx_proof_items_updated
    ON proof_items(updated_at DESC);
CREATE TABLE IF NOT EXISTS interview_debriefs (
    id                    INTEGER PRIMARY KEY AUTOINCREMENT,
    application_id        INTEGER NOT NULL REFERENCES applications(id) ON DELETE CASCADE,
    round_label           TEXT NOT NULL DEFAULT '',
    interviewed_at        REAL,
    interviewer_names     TEXT NOT NULL DEFAULT '',
    raw_thoughts          TEXT NOT NULL DEFAULT '',
    questions_json        TEXT NOT NULL DEFAULT '[]',
    landed_vault_ids_json TEXT NOT NULL DEFAULT '[]',
    flat_vault_ids_json   TEXT NOT NULL DEFAULT '[]',
    next_step_note        TEXT NOT NULL DEFAULT '',
    created_at            REAL NOT NULL,
    updated_at            REAL NOT NULL
);
CREATE INDEX IF NOT EXISTS idx_debriefs_application
    ON interview_debriefs(application_id, updated_at DESC);
CREATE TABLE IF NOT EXISTS resume_profiles (
    id          INTEGER PRIMARY KEY AUTOINCREMENT,
    name        TEXT NOT NULL,
    target_role TEXT NOT NULL DEFAULT '',
    resume_text TEXT NOT NULL,
    is_default  INTEGER NOT NULL DEFAULT 0,
    created_at  REAL NOT NULL,
    updated_at  REAL NOT NULL
);
CREATE INDEX IF NOT EXISTS idx_resume_profiles_order
    ON resume_profiles(is_default DESC, updated_at DESC, id DESC);
CREATE UNIQUE INDEX IF NOT EXISTS idx_resume_profiles_single_default
    ON resume_profiles(is_default) WHERE is_default = 1;
CREATE TABLE IF NOT EXISTS resume_profile_snapshots (
    id          INTEGER PRIMARY KEY AUTOINCREMENT,
    profile_id  INTEGER NOT NULL REFERENCES resume_profiles(id) ON DELETE CASCADE,
    label       TEXT NOT NULL DEFAULT '',
    resume_text TEXT NOT NULL,
    created_at  REAL NOT NULL
);
CREATE INDEX IF NOT EXISTS idx_profile_snapshots_profile
    ON resume_profile_snapshots(profile_id, created_at DESC, id DESC);
CREATE TABLE IF NOT EXISTS gap_plans (
    id                 INTEGER PRIMARY KEY AUTOINCREMENT,
    skill              TEXT NOT NULL,
    project_title      TEXT NOT NULL,
    milestones_json    TEXT NOT NULL DEFAULT '[]',
    status             TEXT NOT NULL DEFAULT 'planned',
    graduated_proof_id INTEGER REFERENCES proof_items(id) ON DELETE SET NULL,
    evidence_url       TEXT NOT NULL DEFAULT '',
    created_at         REAL NOT NULL,
    updated_at         REAL NOT NULL
);
CREATE INDEX IF NOT EXISTS idx_gap_plans_updated
    ON gap_plans(updated_at DESC, id DESC);
"""


def connect_sqlite(
    path: str | Path,
    schema_statements: tuple[str, ...] | list[str],
    *,
    schema_version: int = 1,
    migrate_fn: Callable[[sqlite3.Connection], None] | None = None,
    foreign_keys: bool = False,
) -> sqlite3.Connection:
    """Open a configured SQLite connection, initializing schema/WAL once per DB."""
    db_path = Path(path)
    db_path.parent.mkdir(mode=0o700, parents=True, exist_ok=True)
    conn = sqlite3.connect(path, timeout=5)
    conn.row_factory = sqlite3.Row
    conn.execute("PRAGMA busy_timeout = 5000")
    if foreign_keys:
        conn.execute("PRAGMA foreign_keys = ON")

    current_version = conn.execute("PRAGMA user_version").fetchone()[0]
    if current_version < schema_version:
        conn.execute("PRAGMA journal_mode = WAL")
        for stmt in schema_statements:
            s = stmt.strip()
            if s:
                conn.execute(s)
        if migrate_fn is not None:
            migrate_fn(conn)
        ensure_db_migrations(conn, schema_version)
        conn.execute(f"PRAGMA user_version = {int(schema_version)}")
        conn.commit()
    return conn


_POSITIVE_RUN_TS_SQL = (
    "(SELECT MAX(COALESCE("
    "CASE WHEN r.updated_at > 0 THEN r.updated_at END,"
    " CASE WHEN r.created_at > 0 THEN r.created_at END"
    ")) FROM runs r WHERE r.application_id = applications.id)"
)
_POSITIVE_HISTORICAL_TS_SQL = (
    "COALESCE(CASE WHEN updated_at > 0 THEN updated_at END,"
    " CASE WHEN created_at > 0 THEN created_at END,"
    f" {_POSITIVE_RUN_TS_SQL})"
)
_EFFECTIVE_APPLIED_AT_SQL = (
    "COALESCE(CASE WHEN applied_at > 0 THEN applied_at END,"
    f" {_POSITIVE_HISTORICAL_TS_SQL})"
)


def _migrate_applications(conn: sqlite3.Connection) -> None:
    """Idempotently add archive, note, company_values, and applied_at columns onto legacy databases."""
    columns = {row[1] for row in conn.execute("PRAGMA table_info(applications)")}
    migrations = (
        ("cover_letter_text", "TEXT NOT NULL DEFAULT ''"),
        ("artifact_paths", "TEXT NOT NULL DEFAULT '[]'"),
        ("note", "TEXT NOT NULL DEFAULT ''"),
        ("company_values", "TEXT NOT NULL DEFAULT ''"),
        ("applied_at", "REAL"),
    )
    for name, col_def in migrations:
        if name in columns:
            continue
        try:
            conn.execute(f"ALTER TABLE applications ADD COLUMN {name} {col_def}")
        except sqlite3.Error:
            pass
    try:
        conn.execute(
            f"UPDATE applications SET applied_at = {_POSITIVE_HISTORICAL_TS_SQL}"
            " WHERE status IN ('applied', 'interviewing', 'offer')"
            "   AND applied_at IS NULL"
            f"  AND {_POSITIVE_HISTORICAL_TS_SQL} IS NOT NULL"
        )
    except sqlite3.OperationalError as exc:
        if "no such column" not in str(exc).lower():
            raise


def _migrate_profile_schema(conn: sqlite3.Connection) -> None:
    """Idempotently upgrade legacy profile databases to schema v7."""
    _migrate_applications(conn)
    proof_columns = {row[1] for row in conn.execute("PRAGMA table_info(proof_items)")}
    for col_name, col_def in (
        ("story_lens", "TEXT NOT NULL DEFAULT ''"),
        ("happened_at", "REAL"),
        ("project_tag", "TEXT NOT NULL DEFAULT ''"),
        ("evidence_url", "TEXT NOT NULL DEFAULT ''"),
    ):
        if col_name not in proof_columns:
            try:
                conn.execute(
                    f"ALTER TABLE proof_items ADD COLUMN {col_name} {col_def}"
                )
            except sqlite3.OperationalError as exc:
                if "duplicate column name" not in str(exc).lower():
                    raise
    conn.execute(
        """
        CREATE TABLE IF NOT EXISTS interview_debriefs (
            id                    INTEGER PRIMARY KEY AUTOINCREMENT,
            application_id        INTEGER NOT NULL REFERENCES applications(id) ON DELETE CASCADE,
            round_label           TEXT NOT NULL DEFAULT '',
            interviewed_at        REAL,
            interviewer_names     TEXT NOT NULL DEFAULT '',
            raw_thoughts          TEXT NOT NULL DEFAULT '',
            questions_json        TEXT NOT NULL DEFAULT '[]',
            landed_vault_ids_json TEXT NOT NULL DEFAULT '[]',
            flat_vault_ids_json   TEXT NOT NULL DEFAULT '[]',
            next_step_note        TEXT NOT NULL DEFAULT '',
            created_at            REAL NOT NULL,
            updated_at            REAL NOT NULL
        )
        """
    )
    conn.execute(
        "CREATE INDEX IF NOT EXISTS idx_debriefs_application"
        " ON interview_debriefs(application_id, updated_at DESC)"
    )
    conn.execute(
        """
        CREATE TABLE IF NOT EXISTS resume_profiles (
            id          INTEGER PRIMARY KEY AUTOINCREMENT,
            name        TEXT NOT NULL,
            target_role TEXT NOT NULL DEFAULT '',
            resume_text TEXT NOT NULL,
            is_default  INTEGER NOT NULL DEFAULT 0,
            created_at  REAL NOT NULL,
            updated_at  REAL NOT NULL
        )
        """
    )
    conn.execute(
        "CREATE INDEX IF NOT EXISTS idx_resume_profiles_order"
        " ON resume_profiles(is_default DESC, updated_at DESC, id DESC)"
    )
    conn.execute(
        "CREATE UNIQUE INDEX IF NOT EXISTS idx_resume_profiles_single_default"
        " ON resume_profiles(is_default) WHERE is_default = 1"
    )
    conn.execute(
        """
        CREATE TABLE IF NOT EXISTS resume_profile_snapshots (
            id          INTEGER PRIMARY KEY AUTOINCREMENT,
            profile_id  INTEGER NOT NULL REFERENCES resume_profiles(id) ON DELETE CASCADE,
            label       TEXT NOT NULL DEFAULT '',
            resume_text TEXT NOT NULL,
            created_at  REAL NOT NULL
        )
        """
    )
    conn.execute(
        "CREATE INDEX IF NOT EXISTS idx_profile_snapshots_profile"
        " ON resume_profile_snapshots(profile_id, created_at DESC, id DESC)"
    )
    conn.execute(
        """
        CREATE TABLE IF NOT EXISTS gap_plans (
            id                 INTEGER PRIMARY KEY AUTOINCREMENT,
            skill              TEXT NOT NULL,
            project_title      TEXT NOT NULL,
            milestones_json    TEXT NOT NULL DEFAULT '[]',
            status             TEXT NOT NULL DEFAULT 'planned',
            graduated_proof_id INTEGER REFERENCES proof_items(id) ON DELETE SET NULL,
            evidence_url       TEXT NOT NULL DEFAULT '',
            created_at         REAL NOT NULL,
            updated_at         REAL NOT NULL
        )
        """
    )
    conn.execute(
        "CREATE INDEX IF NOT EXISTS idx_gap_plans_updated"
        " ON gap_plans(updated_at DESC, id DESC)"
    )


def _status_filter_clause(status: str | None) -> tuple[str, tuple]:
    """Build SQL WHERE clause using alias ``a`` with ``tailored``/``active`` aliasing."""
    if status is None:
        return "", ()
    if status in ("tailored", "active"):
        return "WHERE a.status IN ('tailored', 'active') ", ()
    return "WHERE a.status = ? ", (status,)


def _fetch_application_summary(
    conn: sqlite3.Connection, app_id: int
) -> dict | None:
    """Fetch public summary projection for one application row."""
    row = conn.execute(
        f"{_APPLICATION_SUMMARY_SELECT} WHERE a.id = ? GROUP BY a.id",
        (app_id,),
    ).fetchone()
    return dict(row) if row is not None else None


def _normalize_skills(skills: list[str] | tuple[str, ...] | None) -> list[str]:
    """Trim, drop blanks/non-strings, case-insensitively deduplicate, and cap at 20."""
    seen: set[str] = set()
    cleaned: list[str] = []
    for raw in skills or ():
        if not isinstance(raw, str):
            continue
        item = raw.strip()
        if not item:
            continue
        key = item.lower()
        if key in seen:
            continue
        seen.add(key)
        cleaned.append(item)
        if len(cleaned) >= 20:
            break
    return cleaned


def _parse_skills_json(raw) -> list[str]:
    """Parse ``proof_items.skills_json`` tolerantly."""
    try:
        rows = json.loads(raw or "[]")
    except (TypeError, ValueError):
        return []
    if not isinstance(rows, list):
        return []
    return [item.strip() for item in rows if isinstance(item, str) and item.strip()]


def _proof_row_to_dict(row: sqlite3.Row) -> dict:
    """Project a ``proof_items`` row to its public dict representation."""
    keys = row.keys()
    return {
        "id": int(row["id"]),
        "title": str(row["title"]),
        "story": str(row["story"]),
        "skills": _parse_skills_json(row["skills_json"]),
        "story_lens": str(row["story_lens"] or "") if "story_lens" in keys else "",
        "happened_at": _positive_float(row["happened_at"]) if "happened_at" in keys else None,
        "project_tag": str(row["project_tag"] or "") if "project_tag" in keys else "",
        "evidence_url": _sanitize_evidence_url(row["evidence_url"]) if "evidence_url" in keys else "",
        "source_app_id": row["source_app_id"],
        "created_at": float(row["created_at"]),
        "updated_at": float(row["updated_at"]),
    }


def _normalize_gap_term(term: object) -> str:
    return " ".join(str(term or "").strip().lower().split())


def _extract_app_gap_terms(result: dict) -> set[str]:
    """Collect normalized unique missing terms from one run result payload."""
    terms: set[str] = set()
    req_matches = result.get("requirement_matches")
    if isinstance(req_matches, list) and req_matches:
        for row in req_matches:
            if not isinstance(row, dict):
                continue
            missing_list = row.get("missing")
            if isinstance(missing_list, (list, tuple)):
                for missing in missing_list:
                    norm = _normalize_gap_term(missing)
                    if norm:
                        terms.add(norm)
        return terms
    gap_potentials = result.get("gap_potentials")
    if isinstance(gap_potentials, list):
        for gap in gap_potentials:
            if not isinstance(gap, dict):
                continue
            norm = _normalize_gap_term(gap.get("label"))
            if norm:
                terms.add(norm)
    return terms


FOLLOWUP_NUDGE_DAYS = 7
_MAX_OVERDUE_FOLLOWUPS = 10


def _compute_funnel(stage_counts: dict[str, int]) -> dict:
    """Cumulative stage counts and step-by-step conversion ratios (None when denom is 0)."""
    offer = int(stage_counts.get("offer", 0) or 0)
    interviewing = int(stage_counts.get("interviewing", 0) or 0) + offer
    applied = int(stage_counts.get("applied", 0) or 0) + interviewing
    tailored = int(stage_counts.get("tailored", 0) or 0) + applied

    def _ratio(num: int, den: int) -> float | None:
        return round(num / den, 3) if den > 0 else None

    return {
        "tailored": tailored,
        "applied": applied,
        "interviewing": interviewing,
        "offer": offer,
        "tailored_to_applied": _ratio(applied, tailored),
        "applied_to_interviewing": _ratio(interviewing, applied),
        "interviewing_to_offer": _ratio(offer, interviewing),
    }


def _empty_journey_insights() -> dict:
    stage_counts = {
        "saved": 0,
        "tailored": 0,
        "applied": 0,
        "interviewing": 0,
        "offer": 0,
        "archived": 0,
    }
    funnel = _compute_funnel(stage_counts)
    return {
        "weekly_effort": {
            "crafted_7d": 0,
            "applied_7d": 0,
            "stories_total": 0,
            "active_chapters": 0,
        },
        "stage_counts": stage_counts,
        "field_gaps": [],
        "overdue_followups": [],
        "funnel": funnel,
        "diagnostic": _compute_funnel_diagnostic(
            tailored=funnel["tailored"],
            applied=funnel["applied"],
            interviewing=funnel["interviewing"],
            offer=funnel["offer"],
        ),
    }


def _hash_text(text: str) -> str:
    return hashlib.sha256(" ".join((text or "").split()).encode()).hexdigest()


def _title_from(job_text: str) -> str:
    """First non-empty line of the JD, truncated as a stable handle."""
    for line in (job_text or "").splitlines():
        line = line.strip()
        if line:
            return line[:120]
    return "(untitled posting)"


def _parse_artifact_paths(raw) -> list[dict]:
    """Parse ``applications.artifact_paths`` JSON tolerantly."""
    try:
        rows = json.loads(raw or "[]")
    except (TypeError, ValueError):
        return []
    return [r for r in rows if isinstance(r, dict)] if isinstance(rows, list) else []


def _decode_json(raw: object) -> object:
    if not raw or not isinstance(raw, (str, bytes, bytearray)):
        return None
    try:
        return json.loads(raw)
    except (TypeError, ValueError):
        return None


def _attach_decoded_result(row: sqlite3.Row | dict) -> dict:
    data = dict(row)
    data["result"] = _decode_json(data.pop("result_json", None))
    return data


def _proof_matcher_tuples(items: list[dict]) -> list[tuple[str, list[str]]]:
    return [
        (
            f"{item['title']} {item['story']} {' '.join(item['skills'])}".lower(),
            [s.lower() for s in item["skills"] if s.strip()],
        )
        for item in items
    ]


def _gap_matches_proof(
    label_lower: str,
    blob_lower: str,
    skills_lower: list[str],
    keyword_fn: Callable[[str, str], tuple[bool, object]],
) -> bool:
    return keyword_fn(label_lower, blob_lower)[0] or any(
        keyword_fn(sk, label_lower)[0] for sk in skills_lower
    )


def _default_begin_write(conn: sqlite3.Connection) -> None:
    conn.execute("BEGIN IMMEDIATE")


class CheckpointDeleter(Protocol):
    """Narrow interface isolating workspace cleanup from LangGraph graph internals."""

    def delete_threads(self, sessions: list[str]) -> int: ...

    def delete_all(self) -> int: ...


class GraphCheckpointDeleter:
    """Default deleter delegating lazily to ``agent.graphs`` checkpoint helpers."""

    def delete_threads(self, sessions: list[str]) -> int:
        from agent import graphs
        return graphs.delete_checkpoint_threads(sessions)

    def delete_all(self) -> int:
        from agent import graphs
        return graphs.delete_all_checkpoint_threads()


class NullCheckpointDeleter:
    """No-op checkpoint deleter for isolated SQLite and server endpoint tests."""

    def delete_threads(self, sessions: list[str]) -> int:
        return 0

    def delete_all(self) -> int:
        return 0


class WorkspaceStore:
    """Single deep persistence module owning runs ledger, history, and 4-store deletion."""

    def __init__(
        self,
        *,
        profile_db_path: str | Path | None = None,
        runs_db_path: str | Path | None = None,
        profile_enabled: bool | None = None,
        output_root: str | Path | None = None,
        retention_hours: float | None = None,
        checkpoint_deleter: CheckpointDeleter | None = None,
        begin_write: Callable[[sqlite3.Connection], None] | None = None,
    ) -> None:
        self._profile_db_path_arg = profile_db_path
        self._runs_db_path_arg = runs_db_path
        self._profile_enabled_arg = profile_enabled
        self._output_root_arg = output_root
        self._retention_hours_arg = retention_hours
        self._checkpoint_deleter: CheckpointDeleter = (
            checkpoint_deleter if checkpoint_deleter is not None else GraphCheckpointDeleter()
        )
        self._begin_write = begin_write or _default_begin_write

    def _profile_db_path(self) -> str:
        val = (
            agent_config.PROFILE_DB_PATH
            if self._profile_db_path_arg is None
            else self._profile_db_path_arg
        )
        return str(val)

    def _runs_db_path(self) -> str:
        val = (
            agent_config.RUNS_DB_PATH
            if self._runs_db_path_arg is None
            else self._runs_db_path_arg
        )
        return str(val)

    def _is_profile_enabled(self) -> bool:
        if self._profile_enabled_arg is not None:
            return bool(self._profile_enabled_arg)
        return bool(agent_config.PROFILE_DB_ENABLED)

    def _output_root(self) -> Path:
        val = (
            agent_config.OUTPUT_ROOT
            if self._output_root_arg is None
            else self._output_root_arg
        )
        return Path(val)

    def _retention_hours(self) -> float:
        val = (
            agent_config.OUTPUT_RETENTION_HOURS
            if self._retention_hours_arg is None
            else self._retention_hours_arg
        )
        return float(val)

    # ------------------------------------------------------------------
    # SQLite connection factories
    # ------------------------------------------------------------------

    def connect_runs(self) -> sqlite3.Connection:
        return connect_sqlite(self._runs_db_path(), _RUNS_SCHEMA, schema_version=2)

    def connect_profile(self) -> sqlite3.Connection:
        return connect_sqlite(
            self._profile_db_path(),
            _PROFILE_SCHEMA.split(";"),
            schema_version=7,
            migrate_fn=_migrate_profile_schema,
            foreign_keys=True,
        )

    @contextmanager
    def _profile_write_tx(self) -> Iterator[sqlite3.Connection]:
        conn = self.connect_profile()
        try:
            conn.isolation_level = None
            self._begin_write(conn)
            try:
                yield conn
                conn.commit()
            except BaseException:
                conn.rollback()
                raise
        finally:
            conn.close()

    def _runs_write_tx(
        self,
        fn: Callable[[sqlite3.Connection], _T],
        *,
        label: str,
        fatal: bool = False,
    ) -> _T | None:
        """Run ``fn(conn)`` inside one ``BEGIN IMMEDIATE`` transaction with lock retries."""
        for attempt in range(6):
            try:
                conn = self.connect_runs()
                try:
                    conn.isolation_level = None
                    self._begin_write(conn)
                    try:
                        value = fn(conn)
                        conn.commit()
                        return value
                    except BaseException:
                        conn.rollback()
                        raise
                finally:
                    conn.close()
            except sqlite3.OperationalError as exc:
                if "database is locked" not in str(exc).lower():
                    if fatal:
                        raise
                    print(f"{label} failed (non-fatal): {exc}")
                    return None
                if attempt == 5:
                    if fatal:
                        raise
                    print(f"{label} still locked after retries (non-fatal).")
                    return None
                time.sleep(min(0.05 * (2 ** attempt), 0.5))
            except Exception as exc:
                if fatal:
                    raise
                print(f"{label} failed (non-fatal): {exc}")
                return None
        return None

    # ------------------------------------------------------------------
    # Runs ledger (transient per-session run status & recovery snapshot)
    # ------------------------------------------------------------------

    def write_run(
        self,
        session: str,
        status: str,
        *,
        step: str | None = None,
        error: str | None = None,
        missing_skills: str | None = None,
        result: dict | None = None,
    ) -> None:
        """Upsert one run row safely with bounded lock-retry; non-fatal."""
        def _op(conn: sqlite3.Connection) -> None:
            existing = conn.execute(
                "SELECT missing_skills, result_json FROM runs WHERE session = ?",
                (session,),
            ).fetchone()
            ms = (
                missing_skills
                if missing_skills is not None
                else (existing["missing_skills"] if existing else "")
            )
            rj = (
                json.dumps(result, ensure_ascii=False)
                if result is not None
                else (existing["result_json"] if existing else None)
            )
            now = time.time()
            conn.execute(
                """INSERT INTO runs(session, status, step, error,
                                    missing_skills, result_json,
                                    created_at, updated_at)
                   VALUES(?,?,?,?,?,?,?,?)
                   ON CONFLICT(session) DO UPDATE SET
                       status=excluded.status, step=excluded.step,
                       error=excluded.error,
                       missing_skills=excluded.missing_skills,
                       result_json=excluded.result_json,
                       updated_at=excluded.updated_at""",
                (session, status, step or "", error or "", ms, rj, now, now),
            )

        self._runs_write_tx(_op, label="[Runs] ledger write")

    def start_run(self, session: str, step: str) -> None:
        """Open a run row and purge expired run/idempotency rows."""
        now = time.time()
        cutoff = now - self._retention_hours() * 3600
        try:
            conn = self.connect_runs()
            try:
                with conn:
                    conn.execute("DELETE FROM runs WHERE created_at < ?", (cutoff,))
                    conn.execute("DELETE FROM idempotency_keys WHERE expires_at <= ?", (now,))
            finally:
                conn.close()
        except Exception as exc:
            print(f"[Runs] ledger purge failed (non-fatal): {exc}")
        self.write_run(session, "running", step=step)

    def record_step(self, session: str, node: str) -> None:
        self.write_run(session, "running", step=node)

    def finish_scan(self, session: str, missing_skills: str) -> None:
        self.write_run(session, "awaiting_notes", step="step1", missing_skills=missing_skills)

    def finish_run(self, session: str, result: dict) -> None:
        payload = {k: v for k, v in result.items() if k not in ("type", "session")}
        self.write_run(session, "done", step="done", result=payload)

    def fail_run(self, session: str, error: str) -> None:
        self.write_run(session, "failed", error=error)

    def supersede_run(self, session: str, message: str) -> None:
        self.write_run(session, "superseded", error=message)

    def get_run(self, session: str) -> dict | None:
        """Fetch one ledger row with parsed ``result`` payload, or ``None``."""
        try:
            conn = self.connect_runs()
            try:
                row = conn.execute(
                    "SELECT * FROM runs WHERE session = ?", (session,)
                ).fetchone()
            finally:
                conn.close()
        except Exception as exc:
            print(f"[Runs] ledger read failed (non-fatal): {exc}")
            return None
        if row is None:
            return None
        return _attach_decoded_result(row)

    def recover_interrupted_runs(self) -> int:
        """Mark leftover ``running`` rows failed and in-flight idempotency keys unknown."""
        try:
            now = time.time()
            conn = self.connect_runs()
            try:
                with conn:
                    cur = conn.execute(
                        "UPDATE runs SET status = 'failed',"
                        " error = 'Interrupted by a backend restart - run Step 2 again.',"
                        " updated_at = ? WHERE status = 'running'",
                        (now,),
                    )
                    conn.execute(
                        "UPDATE idempotency_keys SET state = 'unknown',"
                        " error_message = 'Interrupted by a backend restart before completion.',"
                        " updated_at = ? WHERE state = 'in_progress'",
                        (now,),
                    )
                return cur.rowcount if cur.rowcount and cur.rowcount > 0 else 0
            finally:
                conn.close()
        except Exception as exc:
            print(f"[Runs] startup recovery failed (non-fatal): {exc}")
            return 0

    def delete_run_sessions(self, sessions: list[str]) -> int:
        sessions = [s for s in sessions if s]
        if not sessions:
            return 0
        ph = ",".join("?" * len(sessions))
        conn = self.connect_runs()
        try:
            with conn:
                cur = conn.execute(
                    f"DELETE FROM runs WHERE session IN ({ph})",
                    tuple(sessions),
                )
                conn.execute(
                    "DELETE FROM idempotency_keys"
                    " WHERE CASE WHEN json_valid(response_json)"
                    " THEN json_extract(response_json, '$.session') END"
                    f" IN ({ph})",
                    tuple(sessions),
                )
                n = cur.rowcount
            checkpoint_wal(conn)
        finally:
            conn.close()
        return n

    def delete_all_runs(self) -> int:
        conn = self.connect_runs()
        try:
            with conn:
                cur = conn.execute("DELETE FROM runs")
                conn.execute("DELETE FROM idempotency_keys")
                n = cur.rowcount
            checkpoint_wal(conn)
        finally:
            conn.close()
        return n

    # ------------------------------------------------------------------
    # Atomic Idempotency-Key coordination (runs DB v2)
    # ------------------------------------------------------------------

    def _idempotency_ttl_hours(self, ttl_hours: float | None = None) -> float:
        if ttl_hours is not None:
            return float(ttl_hours)
        return float(getattr(agent_config, "IDEMPOTENCY_RETENTION_HOURS", 168.0))

    def claim_idempotency_key(
        self,
        key: str,
        endpoint: str,
        request_hash: str,
        *,
        ttl_hours: float | None = None,
    ) -> IdempotencyClaim:
        """Atomically claim ``key`` or inspect existing state inside one write transaction."""
        ttl = self._idempotency_ttl_hours(ttl_hours)

        def _op(conn: sqlite3.Connection) -> IdempotencyClaim:
            now = time.time()
            expires_at = now + ttl * 3600.0
            conn.execute(
                "DELETE FROM idempotency_keys WHERE key = ? AND expires_at <= ?",
                (key, now),
            )
            try:
                conn.execute(
                    """INSERT INTO idempotency_keys(
                           key, endpoint, request_hash, state,
                           response_json, error_message, created_at,
                           updated_at, expires_at)
                       VALUES(?,?,?,'in_progress',NULL,'',?,?,?)""",
                    (key, endpoint, request_hash, now, now, expires_at),
                )
                return IdempotencyClaim(status="acquired")
            except sqlite3.IntegrityError:
                row = conn.execute(
                    "SELECT endpoint, request_hash, state, response_json,"
                    " error_message FROM idempotency_keys WHERE key = ?",
                    (key,),
                ).fetchone()
                if row is None:
                    raise
                if row["endpoint"] != endpoint or row["request_hash"] != request_hash:
                    return IdempotencyClaim(status="payload_mismatch")
                state = row["state"]
                if state == "in_progress":
                    return IdempotencyClaim(status="in_progress")
                if state == "succeeded":
                    parsed = _decode_json(row["response_json"])
                    if not isinstance(parsed, dict):
                        return IdempotencyClaim(
                            status="unknown",
                            error_message="Stored idempotent response could not be decoded.",
                        )
                    return IdempotencyClaim(status="succeeded", response=parsed)
                if state == "failed":
                    return IdempotencyClaim(
                        status="failed",
                        error_message=row["error_message"] or "Previous request failed.",
                    )
                return IdempotencyClaim(
                    status="unknown",
                    error_message=row["error_message"]
                    or "Previous request outcome is unknown.",
                )

        claim = self._runs_write_tx(_op, label="[Idempotency] claim", fatal=True)
        assert claim is not None
        return claim

    def _update_idempotency_state(
        self,
        key: str,
        state: Literal["succeeded", "failed", "unknown"],
        *,
        response: dict | None = None,
        error_message: str = "",
    ) -> None:
        rj = json.dumps(response, ensure_ascii=False) if response is not None else None

        def _op(conn: sqlite3.Connection) -> None:
            where = (
                "WHERE key = ? AND state = 'in_progress'"
                if state == "unknown"
                else "WHERE key = ?"
            )
            conn.execute(
                "UPDATE idempotency_keys"
                " SET state = ?, response_json = COALESCE(?, response_json),"
                " error_message = ?, updated_at = ?"
                f" {where}",
                (state, rj, error_message, time.time(), key),
            )

        self._runs_write_tx(_op, label="[Idempotency] state update")

    def complete_idempotency_key(self, key: str, response: dict) -> None:
        self._update_idempotency_state(key, "succeeded", response=response)

    def fail_idempotency_key(self, key: str, error_message: str) -> None:
        self._update_idempotency_state(key, "failed", error_message=error_message)

    def mark_idempotency_unknown(self, key: str, error_message: str) -> None:
        self._update_idempotency_state(key, "unknown", error_message=error_message)

    def release_idempotency_key(self, key: str) -> None:
        """Delete an in-progress claim abandoned before pipeline execution started."""

        def _op(conn: sqlite3.Connection) -> None:
            conn.execute(
                "DELETE FROM idempotency_keys WHERE key = ? AND state = 'in_progress'",
                (key,),
            )

        self._runs_write_tx(_op, label="[Idempotency] release", fatal=False)

    # ------------------------------------------------------------------
    # Persistent application history & submitted-materials archive
    # ------------------------------------------------------------------

    def save_application_bookmark(
        self, job_text: str, title: str | None = None, note: str = ""
    ) -> tuple[dict, bool]:
        """Bookmark a job posting as a ``saved`` chapter, deduped by normalized JD."""
        if not self._is_profile_enabled():
            raise RuntimeError("Profile persistence is disabled.")
        job_text = job_text or ""
        jd_hash = _hash_text(job_text)
        clean_title = (title or "").strip()[:120] or _title_from(job_text)
        clean_note = note or ""
        now = time.time()
        with self._profile_write_tx() as conn:
            existing = conn.execute(
                "SELECT id FROM applications"
                " WHERE jd_hash = ? AND resume_hash = '' LIMIT 1",
                (jd_hash,),
            ).fetchone()
            if existing is not None:
                summary = _fetch_application_summary(conn, int(existing["id"]))
                return summary or {}, False
            cur = conn.execute(
                "INSERT INTO applications(jd_hash, resume_hash,"
                " title, job_text, resume_text, status, note, applied_at,"
                " cover_letter_text, artifact_paths, created_at, updated_at)"
                " VALUES(?,?,?,?,?,?,?,?,?,?,?,?)",
                (
                    jd_hash,
                    "",
                    clean_title,
                    job_text,
                    "",
                    "saved",
                    clean_note,
                    None,
                    "",
                    "[]",
                    now,
                    now,
                ),
            )
            summary = _fetch_application_summary(conn, int(cur.lastrowid))
            return summary or {}, True

    def update_application(
        self,
        app_id: int,
        *,
        status: str | None = None,
        note: str | None = None,
        company_values: str | None = None,
    ) -> dict | None:
        """Update an application's stage, personal note, and/or company values."""
        if status is not None and status not in ALLOWED_APPLICATION_STATUSES:
            raise ValueError(f"Unsupported application status: {status}")
        if not self._is_profile_enabled():
            return None
        now = time.time()
        with self._profile_write_tx() as conn:
            row = conn.execute(
                "SELECT id, status, applied_at, updated_at, created_at"
                " FROM applications WHERE id = ?",
                (app_id,),
            ).fetchone()
            if row is None:
                return None
            sets = ["updated_at = ?"]
            params: list = [now]
            stamped_applied_at = False
            if row["applied_at"] is None and row["status"] in APPLIED_STAGE_STATUSES:
                # Freeze legacy applied_at before updating updated_at so edits/archives never reset the clock.
                fallback_ts = next(
                    (v for v in (row["updated_at"], row["created_at"]) if v is not None and v > 0),
                    None,
                )
                if fallback_ts is None:
                    run_row = conn.execute(
                        "SELECT MAX(COALESCE("
                        "CASE WHEN updated_at > 0 THEN updated_at END,"
                        " CASE WHEN created_at > 0 THEN created_at END"
                        ")) FROM runs WHERE application_id = ?",
                        (app_id,),
                    ).fetchone()
                    if run_row is not None and run_row[0] is not None and run_row[0] > 0:
                        fallback_ts = float(run_row[0])
                if fallback_ts is not None:
                    sets.append("applied_at = COALESCE(applied_at, ?)")
                    params.append(fallback_ts)
                stamped_applied_at = True
            if status is not None:
                sets.append("status = ?")
                params.append(status)
                if status in APPLIED_STAGE_STATUSES and not stamped_applied_at:
                    sets.append("applied_at = COALESCE(applied_at, ?)")
                    params.append(now)
            if note is not None:
                sets.append("note = ?")
                params.append(note)
            if company_values is not None:
                sets.append("company_values = ?")
                params.append(company_values)
            params.append(app_id)
            conn.execute(
                f"UPDATE applications SET {', '.join(sets)} WHERE id = ?",
                tuple(params),
            )
            return _fetch_application_summary(conn, app_id)

    def _resolve_application_target(
        self,
        conn: sqlite3.Connection,
        application_id: int | None,
        jd_hash: str,
        resume_hash: str,
    ) -> sqlite3.Row | None:
        """Resolve application row by explicit id, exact pair, or saved JD stub."""
        if application_id is not None:
            row = conn.execute(
                "SELECT id, jd_hash, resume_hash, title, status, note, company_values"
                " FROM applications WHERE id = ?",
                (int(application_id),),
            ).fetchone()
            if row is not None:
                return row
        row = conn.execute(
            "SELECT id, jd_hash, resume_hash, title, status, note, company_values"
            " FROM applications WHERE jd_hash = ? AND resume_hash = ?",
            (jd_hash, resume_hash),
        ).fetchone()
        if row is not None:
            return row
        return conn.execute(
            "SELECT id, jd_hash, resume_hash, title, status, note, company_values"
            " FROM applications"
            " WHERE jd_hash = ? AND resume_hash = '' AND status = 'saved'"
            " ORDER BY updated_at DESC, id DESC LIMIT 1",
            (jd_hash,),
        ).fetchone()

    def record_application_attempt(
        self,
        job_text: str,
        resume_text: str,
        session: str,
        result: dict,
        *,
        application_id: int | None = None,
    ) -> tuple[int | None, int | None]:
        """Record one completed attempt, upgrading saved stubs or merging collisions."""
        if not self._is_profile_enabled():
            return None, None
        try:
            job_text = job_text or ""
            resume_text = resume_text or ""
            jd_hash, resume_hash = _hash_text(job_text), _hash_text(resume_text)
            score = float(result.get("score") or 0)
            ats = float(result.get("ats_percentage") or 0)
            llm = float(result.get("llm_quality_score") or 0)
            failed = 1 if result.get("review_failed") else 0
            payload = {
                k: v
                for k, v in result.items()
                if k not in ("type", "session", "original_resume")
            }
            now = time.time()
            cover_letter_text = str(result.get("cover_letter") or "")
            artifact_paths = json.dumps(
                [
                    {
                        "kind": a.get("kind"),
                        "filename": a.get("filename"),
                        "url": a.get("url"),
                    }
                    for a in (result.get("artifacts") or [])
                    if isinstance(a, dict) and a.get("kind")
                ],
                ensure_ascii=False,
            )
            with self._profile_write_tx() as conn:
                target = self._resolve_application_target(
                    conn, application_id, jd_hash, resume_hash
                )
                if target is None:
                    cur = conn.execute(
                        "INSERT INTO applications(jd_hash, resume_hash,"
                        " title, job_text, resume_text, status, note, applied_at,"
                        " cover_letter_text, artifact_paths,"
                        " created_at, updated_at)"
                        " VALUES(?,?,?,?,?,?,?,?,?,?,?,?)",
                        (
                            jd_hash,
                            resume_hash,
                            _title_from(job_text),
                            job_text,
                            resume_text,
                            "tailored",
                            "",
                            None,
                            cover_letter_text,
                            artifact_paths,
                            now,
                            now,
                        ),
                    )
                    app_id = int(cur.lastrowid)
                else:
                    collision = conn.execute(
                        "SELECT id, note, company_values FROM applications"
                        " WHERE jd_hash = ? AND resume_hash = ? AND id != ?",
                        (jd_hash, resume_hash, target["id"]),
                    ).fetchone()
                    if collision is not None:
                        app_id = int(collision["id"])
                        extra_set = (
                            "note = COALESCE(NULLIF(note, ''), ?),"
                            " company_values = COALESCE(NULLIF(company_values, ''), ?),"
                        )
                        extra_params: tuple = (
                            target["note"] or "",
                            target["company_values"] or "",
                        )
                    else:
                        app_id = int(target["id"])
                        extra_set = "jd_hash = ?, resume_hash = ?, job_text = ?, resume_text = ?,"
                        extra_params = (jd_hash, resume_hash, job_text, resume_text)
                    conn.execute(
                        f"UPDATE applications SET {extra_set}"
                        " applied_at = CASE"
                        " WHEN applied_at IS NULL AND status IN ('applied', 'interviewing', 'offer')"
                        f" THEN {_POSITIVE_HISTORICAL_TS_SQL}"
                        " ELSE applied_at END,"
                        " status = CASE WHEN status = 'saved' THEN 'tailored' ELSE status END,"
                        " updated_at = ?,"
                        " cover_letter_text = COALESCE(NULLIF(?, ''), cover_letter_text),"
                        " artifact_paths = ?"
                        " WHERE id = ?",
                        (*extra_params, now, cover_letter_text, artifact_paths, app_id),
                    )
                    if collision is not None and target["resume_hash"] == "":
                        conn.execute(
                            "UPDATE proof_items SET source_app_id = ? WHERE source_app_id = ?",
                            (app_id, target["id"]),
                        )
                        conn.execute(
                            "UPDATE interview_debriefs SET application_id = ? WHERE application_id = ?",
                            (app_id, target["id"]),
                        )
                        conn.execute(
                            "DELETE FROM applications WHERE id = ?",
                            (target["id"],),
                        )
                cur = conn.execute(
                    "INSERT INTO runs(application_id, session, score,"
                    " ats_percentage, llm_score, review_failed, result_json,"
                    " created_at, updated_at)"
                    " VALUES(?,?,?,?,?,?,?,?,?)",
                    (
                        app_id,
                        session or "",
                        score,
                        ats,
                        llm,
                        failed,
                        json.dumps(payload, ensure_ascii=False),
                        now,
                        now,
                    ),
                )
                run_id = int(cur.lastrowid)
            return app_id, run_id
        except Exception as exc:
            print(f"[Profile] recording failed (non-fatal): {exc}")
            return None, None

    def record_application_run(
        self,
        job_text: str,
        resume_text: str,
        session: str,
        result: dict,
        *,
        application_id: int | None = None,
    ) -> int | None:
        """Record one completed attempt deduped by normalized ``(job_text, resume_text)``."""
        _, run_id = self.record_application_attempt(
            job_text,
            resume_text,
            session,
            result,
            application_id=application_id,
        )
        return run_id

    def list_applications(
        self, limit: int = 50, offset: int = 0, status: str | None = None
    ) -> list[dict]:
        items, _ = self.list_applications_page(limit=limit, offset=offset, status=status)
        return items

    def count_applications(self, status: str | None = None) -> int:
        if not self._is_profile_enabled():
            return 0
        try:
            conn = self.connect_profile()
            try:
                where_sql, params = _status_filter_clause(status)
                row = conn.execute(
                    f"SELECT COUNT(*) FROM applications a {where_sql}",
                    params,
                ).fetchone()
            finally:
                conn.close()
            return int(row[0] or 0) if row else 0
        except Exception as exc:
            print(f"[Profile] count failed (non-fatal): {exc}")
            return 0

    def list_applications_page(
        self, limit: int = 50, offset: int = 0, status: str | None = None
    ) -> tuple[list[dict], int]:
        if not self._is_profile_enabled():
            return [], 0
        try:
            conn = self.connect_profile()
            try:
                where_sql, filter_params = _status_filter_clause(status)
                total_row = conn.execute(
                    f"SELECT COUNT(*) FROM applications a {where_sql}",
                    filter_params,
                ).fetchone()
                total_items = int(total_row[0] or 0) if total_row else 0
                rows = conn.execute(
                    f"""{_APPLICATION_SUMMARY_SELECT}
                        {where_sql}GROUP BY a.id
                        ORDER BY a.updated_at DESC, a.id DESC
                        LIMIT ? OFFSET ?""",
                    (*filter_params, int(limit), max(0, int(offset))),
                ).fetchall()
            finally:
                conn.close()
            return [dict(r) for r in rows], total_items
        except Exception as exc:
            print(f"[Profile] listing failed (non-fatal): {exc}")
            return [], 0

    def get_application(self, app_id: int) -> dict | None:
        if not self._is_profile_enabled():
            return None
        try:
            conn = self.connect_profile()
            try:
                row = conn.execute(
                    "SELECT * FROM applications WHERE id = ?", (app_id,)
                ).fetchone()
                if row is None:
                    return None
                app = dict(row)
                app["artifact_paths"] = _parse_artifact_paths(app.get("artifact_paths"))
                run_rows = conn.execute(
                    "SELECT * FROM runs WHERE application_id = ?"
                    " ORDER BY created_at DESC, id DESC",
                    (app_id,),
                ).fetchall()
            finally:
                conn.close()
            runs = [_attach_decoded_result(r) for r in run_rows]
            return {**app, "runs": runs}
        except Exception as exc:
            print(f"[Profile] read failed (non-fatal): {exc}")
            return None

    def get_run_for_app(self, app_id: int, run_id: int) -> tuple[str, dict | None]:
        if not self._is_profile_enabled():
            return "missing_app", None
        try:
            conn = self.connect_profile()
            try:
                exists = conn.execute(
                    "SELECT 1 FROM applications WHERE id = ?", (app_id,)
                ).fetchone()
                if exists is None:
                    return "missing_app", None
                r = conn.execute(
                    "SELECT id, result_json FROM runs WHERE id = ? AND application_id = ?",
                    (run_id, app_id),
                ).fetchone()
            finally:
                conn.close()
            if r is None:
                return "missing_run", None
            return "ok", _attach_decoded_result(r)
        except Exception as exc:
            print(f"[Profile] run read failed (non-fatal): {exc}")
            return "missing_app", None

    def wipe_applications(self) -> int:
        if not self._is_profile_enabled():
            return 0
        try:
            conn = self.connect_profile()
            try:
                with conn:
                    cur = conn.execute("DELETE FROM applications")
                n = cur.rowcount
                checkpoint_wal(conn)
            finally:
                conn.close()
            return n
        except Exception as exc:
            print(f"[Profile] wipe failed (non-fatal): {exc}")
            return 0

    # ------------------------------------------------------------------
    # Journey insights & Living Proof Vault
    # ------------------------------------------------------------------

    def get_journey_insights(self) -> dict:
        """Aggregate weekly effort, stage distribution, and top recurring field gaps."""
        insights = _empty_journey_insights()
        if not self._is_profile_enabled():
            return insights
        now = time.time()
        cutoff = now - 7 * 86400
        followup_cutoff = now - FOLLOWUP_NUDGE_DAYS * 86400
        try:
            conn = self.connect_profile()
            try:
                crafted_7d = conn.execute(
                    "SELECT COUNT(*) FROM runs WHERE created_at >= ?", (cutoff,)
                ).fetchone()[0]
                applied_7d = conn.execute(
                    "SELECT COUNT(*) FROM applications"
                    " WHERE applied_at IS NOT NULL AND applied_at >= ?",
                    (cutoff,),
                ).fetchone()[0]
                stories_total = conn.execute(
                    "SELECT COUNT(*) FROM proof_items"
                ).fetchone()[0]
                active_chapters = conn.execute(
                    "SELECT COUNT(*) FROM applications"
                    " WHERE status NOT IN ('archived', 'rejected')"
                ).fetchone()[0]

                stage_rows = conn.execute(
                    "SELECT status, COUNT(*) AS cnt FROM applications GROUP BY status"
                ).fetchall()
                for row in stage_rows:
                    bucket = "tailored" if row["status"] == "active" else row["status"]
                    if bucket in insights["stage_counts"]:
                        insights["stage_counts"][bucket] += int(row["cnt"] or 0)

                overdue_rows = conn.execute(
                    f"""SELECT id, title,
                               {_EFFECTIVE_APPLIED_AT_SQL} AS effective_applied_at,
                               note
                        FROM applications
                        WHERE status = 'applied'
                          AND {_EFFECTIVE_APPLIED_AT_SQL} IS NOT NULL
                          AND {_EFFECTIVE_APPLIED_AT_SQL} <= ?
                        ORDER BY effective_applied_at ASC, id ASC
                        LIMIT ?""",
                    (followup_cutoff, _MAX_OVERDUE_FOLLOWUPS),
                ).fetchall()

                latest_runs = conn.execute(
                    """SELECT a.title,
                              CASE WHEN json_valid(r.result_json)
                                   THEN json_extract(r.result_json, '$.requirement_matches')
                              END AS requirement_matches_json,
                              CASE WHEN json_valid(r.result_json)
                                   THEN json_extract(r.result_json, '$.gap_potentials')
                              END AS gap_potentials_json
                       FROM applications a
                       JOIN runs r ON r.id = (
                           SELECT r2.id FROM runs r2
                           WHERE r2.application_id = a.id
                           ORDER BY r2.created_at DESC, r2.id DESC
                           LIMIT 1
                       )
                       WHERE a.status != 'archived'
                       ORDER BY a.updated_at DESC, a.id DESC"""
                ).fetchall()
                proof_rows = conn.execute(
                    "SELECT title, story, skills_json FROM proof_items"
                ).fetchall()
                has_debriefs = (
                    conn.execute(
                        "SELECT 1 FROM sqlite_master WHERE type='table' AND name='interview_debriefs'"
                    ).fetchone()
                    is not None
                )
                debrief_rows = (
                    conn.execute(
                        """SELECT d.application_id, d.round_label, d.questions_json, a.status
                           FROM interview_debriefs d
                           JOIN applications a ON a.id = d.application_id"""
                    ).fetchall()
                    if has_debriefs
                    else []
                )
            finally:
                conn.close()

            insights["weekly_effort"] = {
                "crafted_7d": int(crafted_7d or 0),
                "applied_7d": int(applied_7d or 0),
                "stories_total": int(stories_total or 0),
                "active_chapters": int(active_chapters or 0),
            }
            insights["overdue_followups"] = [
                {
                    "application_id": int(r["id"]),
                    "title": str(r["title"] or "").strip() or "(untitled posting)",
                    "applied_at": float(r["effective_applied_at"]),
                    "days_since_applied": max(
                        FOLLOWUP_NUDGE_DAYS,
                        int((now - float(r["effective_applied_at"])) // 86400),
                    ),
                    "note": str(r["note"] or ""),
                }
                for r in overdue_rows
            ]
            insights["funnel"] = _compute_funnel(insights["stage_counts"])
            offer_app_ids = {
                int(r["application_id"])
                for r in debrief_rows
                if str(r["status"] or "") == "offer"
            }
            screen_apps, advanced_from_screen_apps, stumped_count = _summarize_debrief_rounds(
                [dict(r) for r in debrief_rows],
                offer_app_ids=offer_app_ids,
            )
            insights["diagnostic"] = _compute_funnel_diagnostic(
                tailored=insights["funnel"]["tailored"],
                applied=insights["funnel"]["applied"],
                interviewing=insights["funnel"]["interviewing"],
                offer=insights["funnel"]["offer"],
                screen_apps=screen_apps,
                advanced_from_screen_apps=advanced_from_screen_apps,
                stumped_count=stumped_count,
            )

            gap_counts: dict[str, int] = {}
            gap_roles: dict[str, list[str]] = {}
            for row in latest_runs:
                result = {
                    "requirement_matches": _decode_json(row["requirement_matches_json"]),
                    "gap_potentials": _decode_json(row["gap_potentials_json"]),
                }
                app_title = str(row["title"] or "").strip()
                for skill in _extract_app_gap_terms(result):
                    gap_counts[skill] = gap_counts.get(skill, 0) + 1
                    roles = gap_roles.setdefault(skill, [])
                    if app_title and app_title not in roles and len(roles) < 3:
                        roles.append(app_title)

            if gap_counts:
                proof_matchers = _proof_matcher_tuples(
                    [
                        {
                            "title": str(p["title"]),
                            "story": str(p["story"]),
                            "skills": _parse_skills_json(p["skills_json"]),
                        }
                        for p in proof_rows
                    ]
                )
                from agent.ats import _keyword_found_in_text

                ranked = sorted(
                    gap_counts.items(), key=lambda kv: (-kv[1], kv[0])
                )[:5]
                insights["field_gaps"] = [
                    {
                        "skill": skill,
                        "role_count": count,
                        "example_roles": gap_roles.get(skill, []),
                        "covered_in_vault": any(
                            _gap_matches_proof(
                                skill, blob_lower, skills_lower, _keyword_found_in_text
                            )
                            for blob_lower, skills_lower in proof_matchers
                        ),
                    }
                    for skill, count in ranked
                ]
            return insights
        except Exception as exc:
            print(f"[Profile] journey insights failed (non-fatal): {exc}")
            return _empty_journey_insights()

    def get_insights_analytics(
        self,
        range_key: str = "1y",
        bucket: str = "month",
        *,
        now: float | None = None,
    ) -> dict:
        """Compute time-bucketed career analytics across applications, runs, Vault, and optional debriefs."""
        safe_range = range_key if range_key in _INSIGHTS_RANGE_DAYS else "1y"
        safe_bucket = bucket if bucket in _INSIGHTS_BUCKETS else "month"
        ref_now = float(now) if now is not None else time.time()
        empty = _build_empty_insights_analytics(safe_range, safe_bucket, ref_now)
        if not self._is_profile_enabled():
            return empty
        try:
            conn = self.connect_profile()
            try:
                app_rows = conn.execute(
                    f"""SELECT id, status, created_at, updated_at, applied_at,
                               {_EFFECTIVE_APPLIED_AT_SQL} AS effective_applied_at
                        FROM applications"""
                ).fetchall()
                run_rows = conn.execute(
                    "SELECT application_id, score, ats_percentage, created_at FROM runs"
                ).fetchall()
                proof_cols = {
                    row[1] for row in conn.execute("PRAGMA table_info(proof_items)")
                }
                happened_expr = "happened_at" if "happened_at" in proof_cols else "NULL"
                proof_rows = conn.execute(
                    f"SELECT story_lens, created_at, {happened_expr} AS happened_at FROM proof_items"
                ).fetchall()
                has_debriefs = (
                    conn.execute(
                        "SELECT 1 FROM sqlite_master WHERE type='table' AND name='interview_debriefs'"
                    ).fetchone()
                    is not None
                )
                debrief_rows = (
                    conn.execute(
                        """SELECT d.application_id, d.round_label, d.created_at, d.questions_json
                           FROM interview_debriefs d
                           JOIN applications a ON a.id = d.application_id"""
                    ).fetchall()
                    if has_debriefs
                    else []
                )
            finally:
                conn.close()

            return _compute_insights_analytics(
                apps=[dict(r) for r in app_rows],
                runs=[dict(r) for r in run_rows],
                proof_items=[dict(r) for r in proof_rows],
                debriefs=[dict(r) for r in debrief_rows],
                range_key=safe_range,
                bucket=safe_bucket,
                now=ref_now,
            )
        except Exception as exc:
            print(f"[Profile] insights analytics failed (non-fatal): {exc}")
            return empty

    def list_proof_items(self, q: str = "", skill: str = "") -> list[dict]:
        """List Proof Vault items newest-first, optionally filtered by query or exact skill."""
        if not self._is_profile_enabled():
            return []
        q_norm = (q or "").strip().lower()
        skill_norm = (skill or "").strip().lower()
        try:
            conn = self.connect_profile()
            try:
                rows = conn.execute(
                    "SELECT * FROM proof_items ORDER BY updated_at DESC, id DESC"
                ).fetchall()
            finally:
                conn.close()
            items = [_proof_row_to_dict(r) for r in rows]
            if skill_norm:
                items = [
                    it
                    for it in items
                    if any(s.lower() == skill_norm for s in it["skills"])
                ]
            if q_norm:
                items = [
                    it
                    for it in items
                    if q_norm in it["title"].lower()
                    or q_norm in it["story"].lower()
                    or q_norm in it["project_tag"].lower()
                    or any(q_norm in s.lower() for s in it["skills"])
                ]
            return items
        except Exception as exc:
            print(f"[Profile] vault list failed (non-fatal): {exc}")
            return []

    def get_proof_items_by_ids(self, item_ids: list[int]) -> list[dict]:
        """Fetch Proof Vault items by IDs preserving requested order and skipping missing."""
        if not self._is_profile_enabled() or not item_ids:
            return []
        ordered_ids: list[int] = []
        seen: set[int] = set()
        for raw in item_ids:
            if isinstance(raw, bool):
                continue
            try:
                val = int(raw)
            except (TypeError, ValueError):
                continue
            if val <= 0 or val > _MAX_SQLITE_INT or val in seen:
                continue
            seen.add(val)
            ordered_ids.append(val)
        if not ordered_ids:
            return []
        try:
            conn = self.connect_profile()
            try:
                rows = conn.execute(
                    f"SELECT * FROM proof_items"
                    f" WHERE id IN ({','.join('?' * len(ordered_ids))})",
                    tuple(ordered_ids),
                ).fetchall()
            finally:
                conn.close()
            by_id = {int(r["id"]): _proof_row_to_dict(r) for r in rows}
            return [by_id[item_id] for item_id in ordered_ids if item_id in by_id]
        except Exception as exc:
            print(f"[Profile] vault batch read failed (non-fatal): {exc}")
            return []

    def create_proof_item(
        self,
        title: str,
        story: str,
        skills: list[str],
        *,
        story_lens: str = "",
        happened_at: float | None = None,
        project_tag: str = "",
        evidence_url: str = "",
        source_app_id: int | None = None,
    ) -> dict:
        """Create a Proof Vault item, deduping exact stripped ``(title, story)`` pairs."""
        if not self._is_profile_enabled():
            raise RuntimeError("Profile persistence is disabled.")
        clean_title = (title or "").strip()
        clean_story = (story or "").strip()
        if not clean_title:
            raise ValueError("Proof item title cannot be empty.")
        if not clean_story:
            raise ValueError("Proof item story cannot be empty.")
        clean_lens = (story_lens or "").strip().lower()
        if clean_lens not in ALLOWED_STORY_LENSES:
            raise ValueError(f"Unsupported story_lens: {story_lens}")
        clean_happened = _positive_float(happened_at)
        clean_tag = str(project_tag or "").strip()[:MAX_PROOF_PROJECT_TAG_LEN]
        clean_url = _validate_evidence_url(evidence_url)
        clean_skills = _normalize_skills(skills)
        now = time.time()
        with self._profile_write_tx() as conn:
            if source_app_id is not None and conn.execute(
                "SELECT 1 FROM applications WHERE id = ?", (source_app_id,)
            ).fetchone() is None:
                raise LookupError("Unknown application.")
            existing = conn.execute(
                "SELECT * FROM proof_items"
                " WHERE title = ? AND story = ? ORDER BY id ASC LIMIT 1",
                (clean_title, clean_story),
            ).fetchone()
            if existing is not None:
                return _proof_row_to_dict(existing)
            cur = conn.execute(
                "INSERT INTO proof_items(title, story, skills_json, story_lens,"
                " happened_at, project_tag, evidence_url, source_app_id, created_at, updated_at)"
                " VALUES(?,?,?,?,?,?,?,?,?,?)",
                (
                    clean_title,
                    clean_story,
                    json.dumps(clean_skills, ensure_ascii=False),
                    clean_lens,
                    clean_happened,
                    clean_tag,
                    clean_url,
                    source_app_id,
                    now,
                    now,
                ),
            )
            row = conn.execute(
                "SELECT * FROM proof_items WHERE id = ?", (cur.lastrowid,)
            ).fetchone()
            return _proof_row_to_dict(row)

    def update_proof_item(
        self,
        item_id: int,
        *,
        title: str | None = None,
        story: str | None = None,
        skills: list[str] | None = None,
        story_lens: str | None = None,
        happened_at: float | None = None,
        clear_happened_at: bool = False,
        project_tag: str | None = None,
        evidence_url: str | None = None,
        source_app_id: int | None = None,
    ) -> dict | None:
        """Partially update a Proof Vault item; returns ``None`` if not found."""
        clean_title: str | None = None
        if title is not None:
            clean_title = title.strip()
            if not clean_title:
                raise ValueError("Proof item title cannot be empty.")
        clean_story: str | None = None
        if story is not None:
            clean_story = story.strip()
            if not clean_story:
                raise ValueError("Proof item story cannot be empty.")
        clean_lens: str | None = None
        if story_lens is not None:
            clean_lens = story_lens.strip().lower()
            if clean_lens not in ALLOWED_STORY_LENSES:
                raise ValueError(f"Unsupported story_lens: {story_lens}")
        clean_tag: str | None = (
            str(project_tag).strip()[:MAX_PROOF_PROJECT_TAG_LEN]
            if project_tag is not None
            else None
        )
        clean_url: str | None = (
            _validate_evidence_url(evidence_url) if evidence_url is not None else None
        )
        clean_skills = _normalize_skills(skills) if skills is not None else None
        if not self._is_profile_enabled():
            return None
        now = time.time()
        with self._profile_write_tx() as conn:
            if source_app_id is not None and conn.execute(
                "SELECT 1 FROM applications WHERE id = ?", (source_app_id,)
            ).fetchone() is None:
                raise LookupError("Unknown application.")
            existing = conn.execute(
                "SELECT id FROM proof_items WHERE id = ?", (item_id,)
            ).fetchone()
            if existing is None:
                return None
            sets = ["updated_at = ?"]
            params: list = [now]
            if clean_title is not None:
                sets.append("title = ?")
                params.append(clean_title)
            if clean_story is not None:
                sets.append("story = ?")
                params.append(clean_story)
            if clean_skills is not None:
                sets.append("skills_json = ?")
                params.append(json.dumps(clean_skills, ensure_ascii=False))
            if clean_lens is not None:
                sets.append("story_lens = ?")
                params.append(clean_lens)
            if clear_happened_at:
                sets.append("happened_at = NULL")
            elif happened_at is not None:
                sets.append("happened_at = ?")
                params.append(_positive_float(happened_at))
            if clean_tag is not None:
                sets.append("project_tag = ?")
                params.append(clean_tag)
            if clean_url is not None:
                sets.append("evidence_url = ?")
                params.append(clean_url)
            if source_app_id is not None:
                sets.append("source_app_id = ?")
                params.append(source_app_id)
            params.append(item_id)
            conn.execute(
                f"UPDATE proof_items SET {', '.join(sets)} WHERE id = ?",
                tuple(params),
            )
            row = conn.execute(
                "SELECT * FROM proof_items WHERE id = ?", (item_id,)
            ).fetchone()
            return _proof_row_to_dict(row)

    def delete_proof_item(self, item_id: int) -> bool:
        """Delete one Proof Vault item and checkpoint WAL when deleted."""
        if not self._is_profile_enabled():
            return False
        try:
            conn = self.connect_profile()
            try:
                with conn:
                    cur = conn.execute(
                        "DELETE FROM proof_items WHERE id = ?", (item_id,)
                    )
                deleted = bool(cur.rowcount and cur.rowcount > 0)
                if deleted:
                    checkpoint_wal(conn)
            finally:
                conn.close()
            return deleted
        except Exception as exc:
            print(f"[Profile] vault delete failed (non-fatal): {exc}")
            return False

    def wipe_proof_items(self) -> int:
        """Delete all Proof Vault rows and checkpoint WAL."""
        if not self._is_profile_enabled():
            return 0
        try:
            conn = self.connect_profile()
            try:
                with conn:
                    cur = conn.execute("DELETE FROM proof_items")
                n = cur.rowcount if cur.rowcount and cur.rowcount > 0 else 0
                checkpoint_wal(conn)
            finally:
                conn.close()
            return int(n)
        except Exception as exc:
            print(f"[Profile] vault wipe failed (non-fatal): {exc}")
            return 0

    def match_proof_items_to_gaps(self, gap_labels: list[str]) -> list[dict]:
        """Match Proof Vault stories deterministically against gap labels."""
        if not self._is_profile_enabled() or not gap_labels:
            return []
        cleaned_labels: list[str] = []
        seen_labels: set[str] = set()
        for raw in gap_labels:
            label = str(raw or "").strip()
            if not label:
                continue
            key = label.lower()
            if key in seen_labels:
                continue
            seen_labels.add(key)
            cleaned_labels.append(label)
        if not cleaned_labels:
            return []
        items = self.list_proof_items()
        if not items:
            return []
        from agent.ats import _keyword_found_in_text

        matches: list[dict] = []
        for item, (blob_lower, skills_lower) in zip(items, _proof_matcher_tuples(items)):
            matched_gaps = [
                label
                for label in cleaned_labels
                if _gap_matches_proof(
                    label.lower(), blob_lower, skills_lower, _keyword_found_in_text
                )
            ]
            if matched_gaps:
                matches.append({"item": item, "matched_gaps": matched_gaps})
        matches.sort(key=lambda m: (-len(m["matched_gaps"]), -m["item"]["updated_at"]))
        return matches

    # ------------------------------------------------------------------
    # Post-Interview Debriefs & Personal Question Bank (V2.3-1)
    # ------------------------------------------------------------------

    @staticmethod
    def _normalize_debrief_questions(questions: list[dict] | None) -> list[dict]:
        if not questions:
            return []
        out: list[dict] = []
        for idx, raw in enumerate(questions[:MAX_DEBRIEF_QUESTIONS]):
            if not isinstance(raw, dict):
                continue
            prompt = str(raw.get("prompt") or "").strip()[:500]
            if not prompt:
                continue
            qid = str(raw.get("id") or f"q-{idx + 1}").strip()[:64] or f"q-{idx + 1}"
            cat = str(raw.get("category") or "technical").strip().lower()
            if cat not in ALLOWED_DEBRIEF_CATEGORIES:
                cat = "technical"
            tags_raw = raw.get("tags") if isinstance(raw.get("tags"), list) else []
            tags: list[str] = []
            seen_tags: set[str] = set()
            for t in tags_raw:
                cleaned = str(t or "").strip()[:40]
                if cleaned and cleaned.lower() not in seen_tags:
                    seen_tags.add(cleaned.lower())
                    tags.append(cleaned)
                    if len(tags) >= 8:
                        break
            out.append({
                "id": qid,
                "prompt": prompt,
                "category": cat,
                "stumped_me": bool(raw.get("stumped_me", False)),
                "my_answer": str(raw.get("my_answer") or "").strip()[:2000],
                "better_next_time": str(raw.get("better_next_time") or "").strip()[:2000],
                "tags": tags,
            })
        return out

    @staticmethod
    def _normalize_vault_ids(ids: list[int] | None) -> list[int]:
        if not ids:
            return []
        out: list[int] = []
        seen: set[int] = set()
        for raw in ids:
            if isinstance(raw, bool):
                continue
            try:
                val = int(raw)
            except (TypeError, ValueError):
                continue
            if val > 0 and val not in seen:
                seen.add(val)
                out.append(val)
                if len(out) >= 30:
                    break
        return out

    @staticmethod
    def _row_to_debrief(row: sqlite3.Row) -> dict:
        questions = _decode_json(row["questions_json"])
        landed = _decode_json(row["landed_vault_ids_json"])
        flat = _decode_json(row["flat_vault_ids_json"])
        return {
            "id": int(row["id"]),
            "application_id": int(row["application_id"]),
            "round_label": str(row["round_label"] or ""),
            "interviewed_at": _positive_float(row["interviewed_at"]),
            "interviewer_names": str(row["interviewer_names"] or ""),
            "raw_thoughts": str(row["raw_thoughts"] or ""),
            "questions": questions if isinstance(questions, list) else [],
            "landed_vault_ids": landed if isinstance(landed, list) else [],
            "flat_vault_ids": flat if isinstance(flat, list) else [],
            "next_step_note": str(row["next_step_note"] or ""),
            "created_at": _finite_float(row["created_at"]),
            "updated_at": _finite_float(row["updated_at"]),
        }

    def list_debriefs(self, app_id: int) -> list[dict]:
        if not self._is_profile_enabled():
            return []
        conn = self.connect_profile()
        try:
            rows = conn.execute(
                "SELECT * FROM interview_debriefs WHERE application_id = ?"
                " ORDER BY updated_at DESC, id DESC",
                (int(app_id),),
            ).fetchall()
        finally:
            conn.close()
        return [self._row_to_debrief(r) for r in rows]

    def create_debrief(
        self,
        app_id: int,
        *,
        round_label: str = "",
        interviewed_at: float | None = None,
        interviewer_names: str = "",
        raw_thoughts: str = "",
        questions: list[dict] | None = None,
        landed_vault_ids: list[int] | None = None,
        flat_vault_ids: list[int] | None = None,
        next_step_note: str = "",
    ) -> dict:
        if not self._is_profile_enabled():
            raise RuntimeError("Profile storage is disabled.")
        now = time.time()
        clean_round = str(round_label or "").strip()[:MAX_DEBRIEF_ROUND_LEN]
        clean_interviewed = _positive_float(interviewed_at)
        clean_interviewers = str(interviewer_names or "").strip()[:MAX_DEBRIEF_INTERVIEWERS_LEN]
        clean_thoughts = str(raw_thoughts or "").strip()[:MAX_DEBRIEF_RAW_THOUGHTS]
        clean_questions = self._normalize_debrief_questions(questions)
        clean_landed = self._normalize_vault_ids(landed_vault_ids)
        clean_flat = self._normalize_vault_ids(flat_vault_ids)
        clean_next = str(next_step_note or "").strip()[:MAX_DEBRIEF_NEXT_STEP_LEN]

        with self._profile_write_tx() as conn:
            exists = conn.execute(
                "SELECT 1 FROM applications WHERE id = ?",
                (int(app_id),),
            ).fetchone()
            if exists is None:
                raise LookupError(f"Unknown application {app_id}")
            cur = conn.execute(
                """
                INSERT INTO interview_debriefs (
                    application_id, round_label, interviewed_at, interviewer_names,
                    raw_thoughts, questions_json, landed_vault_ids_json,
                    flat_vault_ids_json, next_step_note, created_at, updated_at
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    int(app_id),
                    clean_round,
                    clean_interviewed,
                    clean_interviewers,
                    clean_thoughts,
                    json.dumps(clean_questions, ensure_ascii=False),
                    json.dumps(clean_landed),
                    json.dumps(clean_flat),
                    clean_next,
                    now,
                    now,
                ),
            )
            new_id = int(cur.lastrowid)
            row = conn.execute(
                "SELECT * FROM interview_debriefs WHERE id = ?",
                (new_id,),
            ).fetchone()
        return self._row_to_debrief(row)

    def update_debrief(
        self,
        debrief_id: int,
        *,
        round_label: str | None = None,
        interviewed_at: float | None = None,
        clear_interviewed_at: bool = False,
        interviewer_names: str | None = None,
        raw_thoughts: str | None = None,
        questions: list[dict] | None = None,
        landed_vault_ids: list[int] | None = None,
        flat_vault_ids: list[int] | None = None,
        next_step_note: str | None = None,
    ) -> dict | None:
        if not self._is_profile_enabled():
            return None
        with self._profile_write_tx() as conn:
            row = conn.execute(
                "SELECT * FROM interview_debriefs WHERE id = ?",
                (int(debrief_id),),
            ).fetchone()
            if row is None:
                return None
            updates: list[str] = ["updated_at = ?"]
            params: list[object] = [time.time()]
            if round_label is not None:
                updates.append("round_label = ?")
                params.append(str(round_label).strip()[:MAX_DEBRIEF_ROUND_LEN])
            if clear_interviewed_at:
                updates.append("interviewed_at = NULL")
            elif interviewed_at is not None:
                updates.append("interviewed_at = ?")
                params.append(_positive_float(interviewed_at))
            if interviewer_names is not None:
                updates.append("interviewer_names = ?")
                params.append(str(interviewer_names).strip()[:MAX_DEBRIEF_INTERVIEWERS_LEN])
            if raw_thoughts is not None:
                updates.append("raw_thoughts = ?")
                params.append(str(raw_thoughts).strip()[:MAX_DEBRIEF_RAW_THOUGHTS])
            if questions is not None:
                updates.append("questions_json = ?")
                params.append(json.dumps(self._normalize_debrief_questions(questions), ensure_ascii=False))
            if landed_vault_ids is not None:
                updates.append("landed_vault_ids_json = ?")
                params.append(json.dumps(self._normalize_vault_ids(landed_vault_ids)))
            if flat_vault_ids is not None:
                updates.append("flat_vault_ids_json = ?")
                params.append(json.dumps(self._normalize_vault_ids(flat_vault_ids)))
            if next_step_note is not None:
                updates.append("next_step_note = ?")
                params.append(str(next_step_note).strip()[:MAX_DEBRIEF_NEXT_STEP_LEN])
            params.append(int(debrief_id))
            conn.execute(
                f"UPDATE interview_debriefs SET {', '.join(updates)} WHERE id = ?",
                params,
            )
            updated = conn.execute(
                "SELECT * FROM interview_debriefs WHERE id = ?",
                (int(debrief_id),),
            ).fetchone()
        return self._row_to_debrief(updated) if updated is not None else None

    def delete_debrief(self, debrief_id: int) -> bool:
        if not self._is_profile_enabled():
            return False
        with self._profile_write_tx() as conn:
            cur = conn.execute(
                "DELETE FROM interview_debriefs WHERE id = ?",
                (int(debrief_id),),
            )
            checkpoint_wal(conn)
        return bool(cur.rowcount and cur.rowcount > 0)

    def wipe_debriefs(self) -> int:
        if not self._is_profile_enabled():
            return 0
        try:
            conn = self.connect_profile()
            try:
                with conn:
                    cur = conn.execute("DELETE FROM interview_debriefs")
                n = cur.rowcount if cur.rowcount and cur.rowcount > 0 else 0
                checkpoint_wal(conn)
            finally:
                conn.close()
            return int(n)
        except Exception as exc:
            print(f"[Profile] debrief wipe failed (non-fatal): {exc}")
            return 0

    def list_debrief_questions(
        self,
        *,
        stumped_only: bool = False,
        category: str = "",
        q: str = "",
    ) -> list[dict]:
        if not self._is_profile_enabled():
            return []
        cat_filter = (category or "").strip().lower()
        query = (q or "").strip().lower()
        conn = self.connect_profile()
        try:
            rows = conn.execute(
                """
                SELECT d.id AS debrief_id, d.application_id, d.round_label,
                       d.interviewed_at, d.updated_at, d.questions_json,
                       a.title AS application_title
                FROM interview_debriefs d
                LEFT JOIN applications a ON a.id = d.application_id
                ORDER BY d.updated_at DESC, d.id DESC
                """
            ).fetchall()
        finally:
            conn.close()

        items: list[dict] = []
        for row in rows:
            questions = _decode_json(row["questions_json"])
            if not isinstance(questions, list):
                continue
            app_title = str(row["application_title"] or "").strip() or "Untitled chapter"
            round_label = str(row["round_label"] or "").strip()
            for q_entry in questions:
                if not isinstance(q_entry, dict):
                    continue
                prompt = str(q_entry.get("prompt") or "").strip()
                if not prompt:
                    continue
                raw_cat = str(q_entry.get("category") or "technical").strip().lower()
                q_cat = raw_cat if raw_cat in ALLOWED_DEBRIEF_CATEGORIES else "technical"
                is_stumped = bool(q_entry.get("stumped_me", False))
                my_answer = str(q_entry.get("my_answer") or "").strip()
                better = str(q_entry.get("better_next_time") or q_entry.get("better_answer") or "").strip()
                tags = q_entry.get("tags") if isinstance(q_entry.get("tags"), list) else []
                if stumped_only and not is_stumped:
                    continue
                if cat_filter and q_cat != cat_filter:
                    continue
                if query:
                    hay = " ".join([
                        prompt,
                        my_answer,
                        better,
                        app_title,
                        round_label,
                        " ".join(str(t) for t in tags),
                    ]).lower()
                    if query not in hay:
                        continue
                items.append({
                    "debrief_id": int(row["debrief_id"]),
                    "application_id": int(row["application_id"]),
                    "application_title": app_title,
                    "round_label": round_label,
                    "interviewed_at": _positive_float(row["interviewed_at"]),
                    "updated_at": _finite_float(row["updated_at"]),
                    "id": str(q_entry.get("id") or ""),
                    "prompt": prompt,
                    "category": q_cat,
                    "stumped_me": is_stumped,
                    "my_answer": my_answer,
                    "better_next_time": better,
                    "tags": [str(t) for t in tags if str(t).strip()],
                })
        return items

    def get_recent_weak_spot_questions(self, limit: int = 5) -> list[str]:
        if not self._is_profile_enabled():
            return []
        cap = max(0, min(5, int(limit)))
        if cap == 0:
            return []
        items = self.list_debrief_questions(stumped_only=True)
        out: list[str] = []
        seen: set[str] = set()
        for item in items:
            prompt = str(item.get("prompt") or "").strip()[:240]
            key = prompt.lower()
            if prompt and key not in seen:
                seen.add(key)
                out.append(prompt)
                if len(out) >= cap:
                    break
        return out

    # ------------------------------------------------------------------
    # Workspace Backup Export / Atomic Import (V2.3-7, schema v2)
    # ------------------------------------------------------------------

    @staticmethod
    def _sanitize_backup_artifacts(raw_artifacts: object) -> list[dict]:
        if not isinstance(raw_artifacts, list):
            return []
        import re
        from urllib.parse import parse_qs, unquote, urlsplit
        from agent.state import ARTIFACT_KIND_STATE_KEYS
        allowed_kinds = frozenset(ARTIFACT_KIND_STATE_KEYS.keys())
        path_re = re.compile(r"^/api/v1/artifacts/([0-9a-fA-F]{8}-[0-9a-fA-F]{4}-[0-9a-fA-F]{4}-[0-9a-fA-F]{4}-[0-9a-fA-F]{12})/([a-z0-9-]+)$")
        out: list[dict] = []
        for entry in raw_artifacts[:20]:
            if not isinstance(entry, dict):
                continue
            url = str(entry.get("url") or "").strip()
            if not url or url.startswith("//") or "\\" in url or ".." in url:
                continue
            parts = urlsplit(url)
            if parts.scheme or parts.netloc or parts.fragment:
                continue
            m = path_re.match(parts.path)
            if not m or m.group(2) not in allowed_kinds:
                continue
            qs = parse_qs(parts.query, keep_blank_values=False)
            if set(qs.keys()) != {"file"} or len(qs["file"]) != 1:
                continue
            file_val = unquote(qs["file"][0])
            if (
                not file_val
                or file_val in (".", "..")
                or ".." in file_val
                or "/" in file_val
                or "\\" in file_val
                or "\x00" in file_val
            ):
                continue
            out.append({
                "kind": str(entry.get("kind") or "")[:40],
                "url": url[:500],
                "filename": str(entry.get("filename") or "")[:120],
            })
        return out

    @classmethod
    def _strip_run_result(cls, raw_result: object) -> dict | None:
        if not isinstance(raw_result, dict):
            return None
        dropped = {"type", "session", "original_resume", "__proto__", "constructor", "prototype"}
        cleaned: dict = {}
        for k, v in raw_result.items():
            if not isinstance(k, str) or k in dropped:
                continue
            if k == "artifacts":
                cleaned["artifacts"] = cls._sanitize_backup_artifacts(v)
            else:
                cleaned[k] = v
        return cleaned

    def export_workspace_backup(self) -> dict:
        if not self._is_profile_enabled():
            return {
                "format": "canto-workspace-backup",
                "schema_version": 2,
                "exported_at": datetime.now(timezone.utc).isoformat().replace("+00:00", "Z"),
                "applications": [],
                "proof_items": [],
                "interview_debriefs": [],
            }
        conn = self.connect_profile()
        try:
            app_rows = conn.execute(
                "SELECT * FROM applications ORDER BY updated_at DESC, id DESC LIMIT 200"
            ).fetchall()
            runs_by_app: dict[int, list[dict]] = {}
            app_ids = [int(r["id"]) for r in app_rows]
            if app_ids:
                placeholders = ",".join("?" for _ in app_ids)
                run_rows = conn.execute(
                    f"SELECT * FROM runs WHERE application_id IN ({placeholders})"
                    " ORDER BY created_at DESC, id DESC",
                    app_ids,
                ).fetchall()
                for rr in run_rows:
                    aid = int(rr["application_id"])
                    bucket = runs_by_app.setdefault(aid, [])
                    if len(bucket) >= 25:
                        continue
                    bucket.append(_attach_decoded_result(rr))
            proof_rows = conn.execute(
                "SELECT * FROM proof_items ORDER BY updated_at DESC, id DESC LIMIT 500"
            ).fetchall()
            debrief_rows = conn.execute(
                "SELECT * FROM interview_debriefs ORDER BY updated_at DESC, id DESC LIMIT 400"
            ).fetchall()
        finally:
            conn.close()

        applications = []
        for row in app_rows:
            aid = int(row["id"])
            applications.append({
                "id": aid,
                "title": str(row["title"] or "")[:120],
                "job_text": str(row["job_text"] or "")[:20000],
                "resume_text": str(row["resume_text"] or "")[:50000],
                "status": str(row["status"] or "saved"),
                "note": str(row["note"] or "")[:1000],
                "company_values": str(row["company_values"] or "")[:1500],
                "applied_at": _positive_float(row["applied_at"]),
                "created_at": _finite_float(row["created_at"]),
                "updated_at": _finite_float(row["updated_at"]),
                "cover_letter_text": str(row["cover_letter_text"] or "")[:20000],
                "artifact_paths": self._sanitize_backup_artifacts(_parse_artifact_paths(row["artifact_paths"])),
                "runs": runs_by_app.get(aid, []),
            })

        proof_items = []
        for row in proof_rows:
            skills_raw = _decode_json(row["skills_json"])
            skills = [str(s).strip()[:120] for s in skills_raw if str(s).strip()][:20] if isinstance(skills_raw, list) else []
            keys = row.keys()
            proof_items.append({
                "id": int(row["id"]),
                "title": str(row["title"] or "")[:120],
                "story": str(row["story"] or "")[:4000],
                "skills": skills,
                "story_lens": str(row["story_lens"] or ""),
                "happened_at": _positive_float(row["happened_at"]) if "happened_at" in keys else None,
                "project_tag": str(row["project_tag"] or "")[:MAX_PROOF_PROJECT_TAG_LEN] if "project_tag" in keys else "",
                "evidence_url": _sanitize_evidence_url(row["evidence_url"]) if "evidence_url" in keys else "",
                "source_app_id": int(row["source_app_id"]) if row["source_app_id"] is not None else None,
                "created_at": _finite_float(row["created_at"]),
                "updated_at": _finite_float(row["updated_at"]),
            })

        debriefs = [self._row_to_debrief(row) for row in debrief_rows]
        return {
            "format": "canto-workspace-backup",
            "schema_version": 2,
            "exported_at": datetime.now(timezone.utc).isoformat().replace("+00:00", "Z"),
            "applications": applications,
            "proof_items": proof_items,
            "interview_debriefs": debriefs,
        }

    def import_workspace_backup(self, payload: dict) -> dict:
        if not isinstance(payload, dict):
            raise ValueError("Unsupported Canto backup format or version.")
        if payload.get("format") != "canto-workspace-backup":
            raise ValueError("Unsupported Canto backup format or version.")
        version = payload.get("schema_version")
        if version not in (1, 2) or isinstance(version, bool):
            raise ValueError("Unsupported Canto backup format or version.")
        raw_apps = payload.get("applications")
        raw_proofs = payload.get("proof_items")
        if not isinstance(raw_apps, list) or not isinstance(raw_proofs, list):
            raise ValueError("Unsupported Canto backup format or version.")
        raw_debriefs = payload.get("interview_debriefs")
        if raw_debriefs is not None and not isinstance(raw_debriefs, list):
            raise ValueError("Invalid interview_debriefs field in backup.")
        debrief_list = raw_debriefs if isinstance(raw_debriefs, list) else []

        now = time.time()
        apps_added = 0
        proofs_added = 0
        debriefs_added = 0

        with self._profile_write_tx() as conn:
            app_id_map: dict[int, int] = {}
            proof_id_map: dict[int, int] = {}

            for raw_app in raw_apps[:200]:
                if not isinstance(raw_app, dict):
                    continue
                job_text = str(raw_app.get("job_text") or "")[:20000]
                if not job_text.strip():
                    continue
                resume_text = str(raw_app.get("resume_text") or "")[:50000]
                jd_hash = _hash_text(job_text)
                resume_hash = _hash_text(resume_text) if resume_text.strip() else ""
                old_app_id = raw_app.get("id")
                existing = conn.execute(
                    "SELECT id FROM applications WHERE jd_hash = ? AND resume_hash = ?",
                    (jd_hash, resume_hash),
                ).fetchone()
                if existing is not None:
                    if isinstance(old_app_id, int) and not isinstance(old_app_id, bool) and old_app_id > 0:
                        app_id_map[old_app_id] = int(existing["id"])
                    continue

                raw_status = str(raw_app.get("status") or "saved")
                status = raw_status if raw_status in ALLOWED_APPLICATION_STATUSES else "saved"
                title = str(raw_app.get("title") or "").strip()[:120] or _title_from(job_text)
                note = str(raw_app.get("note") or "")[:1000]
                company_values = str(raw_app.get("company_values") or "")[:1500]
                applied_at = _positive_float(raw_app.get("applied_at"))
                created_at = _finite_float(raw_app.get("created_at"), now)
                updated_at = _finite_float(raw_app.get("updated_at"), now)
                cover_letter = str(raw_app.get("cover_letter_text") or "")[:20000]
                artifacts = self._sanitize_backup_artifacts(raw_app.get("artifact_paths"))
                cur = conn.execute(
                    "INSERT INTO applications("
                    " jd_hash, resume_hash, title, job_text, resume_text, status,"
                    " note, company_values, applied_at, created_at, updated_at,"
                    " cover_letter_text, artifact_paths"
                    ") VALUES(?,?,?,?,?,?,?,?,?,?,?,?,?)",
                    (
                        jd_hash,
                        resume_hash,
                        title,
                        job_text,
                        resume_text,
                        status,
                        note,
                        company_values,
                        applied_at,
                        created_at,
                        updated_at,
                        cover_letter,
                        json.dumps(artifacts),
                    ),
                )
                new_app_id = int(cur.lastrowid)
                if isinstance(old_app_id, int) and not isinstance(old_app_id, bool) and old_app_id > 0:
                    app_id_map[old_app_id] = new_app_id
                apps_added += 1

                raw_runs = raw_app.get("runs")
                if isinstance(raw_runs, list):
                    for raw_run in raw_runs[:25]:
                        if not isinstance(raw_run, dict):
                            continue
                        score = _finite_float(raw_run.get("score"), 0.0)
                        ats = _finite_float(raw_run.get("ats_percentage"), 0.0)
                        llm = _finite_float(raw_run.get("llm_score"), 0.0)
                        failed = 1 if raw_run.get("review_failed") else 0
                        session = str(raw_run.get("session") or "")[:128]
                        result_obj = self._strip_run_result(raw_run.get("result"))
                        try:
                            result_json = (
                                json.dumps(result_obj, ensure_ascii=False, allow_nan=False)
                                if result_obj is not None
                                else None
                            )
                        except (TypeError, ValueError):
                            result_json = None
                        r_created = _finite_float(raw_run.get("created_at"), now)
                        r_updated = _finite_float(raw_run.get("updated_at"), r_created)
                        conn.execute(
                            "INSERT INTO runs("
                            " application_id, session, score, ats_percentage, llm_score,"
                            " review_failed, result_json, created_at, updated_at"
                            ") VALUES(?,?,?,?,?,?,?,?,?)",
                            (new_app_id, session, score, ats, llm, failed, result_json, r_created, r_updated),
                        )

            for raw_proof in raw_proofs[:500]:
                if not isinstance(raw_proof, dict):
                    continue
                title = str(raw_proof.get("title") or "").strip()[:120]
                story = str(raw_proof.get("story") or "").strip()[:4000]
                if not title or not story:
                    continue
                old_proof_id = raw_proof.get("id")
                existing_p = conn.execute(
                    "SELECT id FROM proof_items WHERE TRIM(title) = ? AND TRIM(story) = ?",
                    (title, story),
                ).fetchone()
                if existing_p is not None:
                    if isinstance(old_proof_id, int) and not isinstance(old_proof_id, bool) and old_proof_id > 0:
                        proof_id_map[old_proof_id] = int(existing_p["id"])
                    continue
                raw_lens = str(raw_proof.get("story_lens") or "")
                lens = raw_lens if raw_lens in ALLOWED_STORY_LENSES else ""
                raw_skills = raw_proof.get("skills")
                skills = (
                    [str(s).strip()[:120] for s in raw_skills if str(s).strip()][:20]
                    if isinstance(raw_skills, list)
                    else []
                )
                old_src = raw_proof.get("source_app_id")
                mapped_src = (
                    app_id_map.get(old_src)
                    if isinstance(old_src, int) and not isinstance(old_src, bool)
                    else None
                )
                p_happened = _positive_float(raw_proof.get("happened_at"))
                p_tag = str(raw_proof.get("project_tag") or "").strip()[:MAX_PROOF_PROJECT_TAG_LEN]
                p_url = _sanitize_evidence_url(raw_proof.get("evidence_url"))
                p_created = _finite_float(raw_proof.get("created_at"), now)
                p_updated = _finite_float(raw_proof.get("updated_at"), p_created)
                cur = conn.execute(
                    "INSERT INTO proof_items("
                    " title, story, skills_json, story_lens, happened_at, project_tag, evidence_url,"
                    " source_app_id, created_at, updated_at"
                    ") VALUES(?,?,?,?,?,?,?,?,?,?)",
                    (title, story, json.dumps(skills), lens, p_happened, p_tag, p_url, mapped_src, p_created, p_updated),
                )
                new_proof_id = int(cur.lastrowid)
                if isinstance(old_proof_id, int) and not isinstance(old_proof_id, bool) and old_proof_id > 0:
                    proof_id_map[old_proof_id] = new_proof_id
                proofs_added += 1

            existing_debrief_keys: set[tuple] = set()
            for drow in conn.execute(
                "SELECT application_id, round_label, interviewed_at, raw_thoughts, questions_json"
                " FROM interview_debriefs"
            ).fetchall():
                existing_debrief_keys.add((
                    int(drow["application_id"]),
                    str(drow["round_label"] or ""),
                    _positive_float(drow["interviewed_at"]),
                    str(drow["raw_thoughts"] or ""),
                    str(drow["questions_json"] or "[]"),
                ))

            for raw_d in debrief_list[:400]:
                if not isinstance(raw_d, dict):
                    continue
                old_app_id = raw_d.get("application_id")
                if not isinstance(old_app_id, int) or isinstance(old_app_id, bool):
                    continue
                mapped_app = app_id_map.get(old_app_id)
                if mapped_app is None:
                    continue
                clean_round = str(raw_d.get("round_label") or "").strip()[:MAX_DEBRIEF_ROUND_LEN]
                clean_interviewed = _positive_float(raw_d.get("interviewed_at"))
                clean_interviewers = str(raw_d.get("interviewer_names") or "").strip()[:MAX_DEBRIEF_INTERVIEWERS_LEN]
                clean_thoughts = str(raw_d.get("raw_thoughts") or "").strip()[:MAX_DEBRIEF_RAW_THOUGHTS]
                raw_qs = raw_d.get("questions") if isinstance(raw_d.get("questions"), list) else []
                clean_qs = self._normalize_debrief_questions(raw_qs)
                questions_json = json.dumps(clean_qs, ensure_ascii=False)
                dedupe_key = (mapped_app, clean_round, clean_interviewed, clean_thoughts, questions_json)
                if dedupe_key in existing_debrief_keys:
                    continue
                existing_debrief_keys.add(dedupe_key)

                def _remap_vault_list(val: object) -> list[int]:
                    out: list[int] = []
                    seen: set[int] = set()
                    for vid in self._normalize_vault_ids(val if isinstance(val, list) else []):
                        mapped = proof_id_map.get(vid)
                        if mapped is not None and mapped not in seen:
                            seen.add(mapped)
                            out.append(mapped)
                    return out

                landed = _remap_vault_list(raw_d.get("landed_vault_ids"))
                flat = _remap_vault_list(raw_d.get("flat_vault_ids"))
                clean_next = str(raw_d.get("next_step_note") or "").strip()[:MAX_DEBRIEF_NEXT_STEP_LEN]
                d_created = _finite_float(raw_d.get("created_at"), now)
                d_updated = _finite_float(raw_d.get("updated_at"), d_created)
                conn.execute(
                    "INSERT INTO interview_debriefs("
                    " application_id, round_label, interviewed_at, interviewer_names,"
                    " raw_thoughts, questions_json, landed_vault_ids_json, flat_vault_ids_json,"
                    " next_step_note, created_at, updated_at"
                    ") VALUES(?,?,?,?,?,?,?,?,?,?,?)",
                    (
                        mapped_app,
                        clean_round,
                        clean_interviewed,
                        clean_interviewers,
                        clean_thoughts,
                        questions_json,
                        json.dumps(landed),
                        json.dumps(flat),
                        clean_next,
                        d_created,
                        d_updated,
                    ),
                )
                debriefs_added += 1

        conn = self.connect_profile()
        try:
            checkpoint_wal(conn)
        finally:
            conn.close()

        return {
            "applications_added": apps_added,
            "proof_items_added": proofs_added,
            "debriefs_added": debriefs_added,
        }

    # ------------------------------------------------------------------
    # Unified 4-store privacy deletion (profile + runs + checkpoints + dirs)
    # ------------------------------------------------------------------

    def _delete_artifact_dirs(
        self, sessions: list[str], artifact_paths: list[dict]
    ) -> int:
        dirs = {s for s in sessions if s}
        for row in artifact_paths:
            url = str(row.get("url") or "")
            parts = url.split("/")
            if "artifacts" in parts:
                idx = parts.index("artifacts")
                if idx + 1 < len(parts):
                    dirs.add(parts[idx + 1])
        root = self._output_root()
        root_resolved = root.resolve()
        upload_dir_resolved = agent_config.OUTPUT_UPLOAD_DIR.resolve()
        removed = 0
        for d in dirs:
            if not d or d in (".", "..") or Path(d).name != d:
                continue
            p = (root / d).resolve()
            if p.parent != root_resolved or p == upload_dir_resolved:
                continue
            if p.is_dir():
                shutil.rmtree(p, ignore_errors=True)
                removed += 1
        return removed

    def _delete_all_output_dirs(self) -> int:
        root = self._output_root()
        if not root.is_dir():
            return 0
        removed = 0
        for entry in root.iterdir():
            if entry.is_dir():
                shutil.rmtree(entry, ignore_errors=True)
                removed += 1
        return removed

    def delete_application(self, app_id: int) -> bool:
        """Delete one application and all linked runs, checkpoints, and artifacts."""
        if not self._is_profile_enabled():
            return False
        try:
            conn = self.connect_profile()
            try:
                row = conn.execute(
                    "SELECT id, artifact_paths FROM applications WHERE id = ?",
                    (app_id,),
                ).fetchone()
                if row is None:
                    return False
                sessions = [
                    r[0]
                    for r in conn.execute(
                        "SELECT session FROM runs WHERE application_id = ?", (app_id,)
                    )
                ]
                artifact_paths = _parse_artifact_paths(row["artifact_paths"])
                with conn:
                    conn.execute("DELETE FROM applications WHERE id = ?", (app_id,))
                checkpoint_wal(conn)
            finally:
                conn.close()
            self.delete_run_sessions(sessions)
            self._checkpoint_deleter.delete_threads(sessions)
            self._delete_artifact_dirs(sessions, artifact_paths)
            return True
        except Exception as exc:
            print(f"[Profile] delete failed (non-fatal): {exc}")
            return False

    @staticmethod
    def _row_to_profile(row: sqlite3.Row, snapshot_count: int = 0) -> dict:
        keys = row.keys()
        cnt = int(row["snapshot_count"]) if "snapshot_count" in keys else int(snapshot_count)
        return {
            "id": int(row["id"]),
            "name": str(row["name"] or ""),
            "target_role": str(row["target_role"] or ""),
            "resume_text": str(row["resume_text"] or ""),
            "is_default": bool(row["is_default"]),
            "snapshot_count": max(0, cnt),
            "created_at": _finite_float(row["created_at"]),
            "updated_at": _finite_float(row["updated_at"]),
        }

    @staticmethod
    def _row_to_snapshot(row: sqlite3.Row) -> dict:
        return {
            "id": int(row["id"]),
            "profile_id": int(row["profile_id"]),
            "label": str(row["label"] or ""),
            "resume_text": str(row["resume_text"] or ""),
            "created_at": _finite_float(row["created_at"]),
        }

    @staticmethod
    def _prune_profile_snapshots(conn: sqlite3.Connection, profile_id: int) -> None:
        conn.execute(
            """DELETE FROM resume_profile_snapshots
               WHERE profile_id = ?
                 AND id NOT IN (
                     SELECT id FROM resume_profile_snapshots
                     WHERE profile_id = ?
                     ORDER BY created_at DESC, id DESC
                     LIMIT ?
                 )""",
            (int(profile_id), int(profile_id), MAX_SNAPSHOTS_PER_PROFILE),
        )

    def list_resume_profiles(self) -> list[dict]:
        if not self._is_profile_enabled():
            return []
        conn = self.connect_profile()
        try:
            rows = conn.execute(
                """SELECT p.*,
                          (SELECT COUNT(*) FROM resume_profile_snapshots s
                           WHERE s.profile_id = p.id) AS snapshot_count
                   FROM resume_profiles p
                   ORDER BY p.is_default DESC, p.updated_at DESC, p.id DESC"""
            ).fetchall()
            return [self._row_to_profile(r) for r in rows]
        finally:
            conn.close()

    def get_resume_profile(self, profile_id: int) -> dict | None:
        if not self._is_profile_enabled():
            return None
        conn = self.connect_profile()
        try:
            row = conn.execute(
                """SELECT p.*,
                          (SELECT COUNT(*) FROM resume_profile_snapshots s
                           WHERE s.profile_id = p.id) AS snapshot_count
                   FROM resume_profiles p
                   WHERE p.id = ?""",
                (int(profile_id),),
            ).fetchone()
            return self._row_to_profile(row) if row is not None else None
        finally:
            conn.close()

    def create_resume_profile(
        self,
        name: str,
        resume_text: str,
        *,
        target_role: str = "",
        is_default: bool | None = None,
        snapshot_label: str = "",
    ) -> dict:
        if not self._is_profile_enabled():
            raise RuntimeError("Profile persistence is disabled.")
        clean_name = str(name or "").strip()
        if not clean_name:
            raise ValueError("Profile name is required.")
        if len(clean_name) > MAX_PROFILE_NAME_LEN:
            raise ValueError(f"Profile name must be {MAX_PROFILE_NAME_LEN} characters or fewer.")
        clean_role = str(target_role or "").strip()
        if len(clean_role) > MAX_PROFILE_TARGET_ROLE_LEN:
            raise ValueError(f"Target role must be {MAX_PROFILE_TARGET_ROLE_LEN} characters or fewer.")
        clean_text = str(resume_text or "").strip()
        if not clean_text:
            raise ValueError("Resume text is required.")
        if len(clean_text) > MAX_PROFILE_RESUME_CHARS:
            raise ValueError(f"Resume text must be {MAX_PROFILE_RESUME_CHARS} characters or fewer.")
        raw_label = str(snapshot_label or "").strip()
        if len(raw_label) > MAX_SNAPSHOT_LABEL_LEN:
            raise ValueError(f"Snapshot label must be {MAX_SNAPSHOT_LABEL_LEN} characters or fewer.")
        clean_label = raw_label or "Initial version"

        now = time.time()
        with self._profile_write_tx() as conn:
            total = int(conn.execute("SELECT COUNT(*) FROM resume_profiles").fetchone()[0])
            if total >= MAX_RESUME_PROFILES:
                raise ValueError(f"You can save up to {MAX_RESUME_PROFILES} Master Resume profiles.")
            make_default = True if total == 0 else bool(is_default)
            if make_default:
                conn.execute("UPDATE resume_profiles SET is_default = 0 WHERE is_default = 1")
            cur = conn.execute(
                """INSERT INTO resume_profiles (name, target_role, resume_text, is_default, created_at, updated_at)
                   VALUES (?, ?, ?, ?, ?, ?)""",
                (clean_name, clean_role, clean_text, 1 if make_default else 0, now, now),
            )
            pid = int(cur.lastrowid)
            conn.execute(
                """INSERT INTO resume_profile_snapshots (profile_id, label, resume_text, created_at)
                   VALUES (?, ?, ?, ?)""",
                (pid, clean_label, clean_text, now),
            )
            row = conn.execute(
                """SELECT p.*,
                          (SELECT COUNT(*) FROM resume_profile_snapshots s
                           WHERE s.profile_id = p.id) AS snapshot_count
                   FROM resume_profiles p
                   WHERE p.id = ?""",
                (pid,),
            ).fetchone()
        return self._row_to_profile(row)

    def update_resume_profile(
        self,
        profile_id: int,
        *,
        name: str | None = None,
        target_role: str | None = None,
        resume_text: str | None = None,
        is_default: bool | None = None,
        create_snapshot: bool = False,
        snapshot_label: str = "",
    ) -> dict | None:
        if not self._is_profile_enabled():
            return None
        now = time.time()
        with self._profile_write_tx() as conn:
            existing = conn.execute(
                "SELECT * FROM resume_profiles WHERE id = ?",
                (int(profile_id),),
            ).fetchone()
            if existing is None:
                return None
            updates: list[str] = ["updated_at = ?"]
            params: list[object] = [now]
            next_text = str(existing["resume_text"] or "")
            if name is not None:
                clean_name = str(name).strip()
                if not clean_name:
                    raise ValueError("Profile name cannot be blank.")
                if len(clean_name) > MAX_PROFILE_NAME_LEN:
                    raise ValueError(f"Profile name must be {MAX_PROFILE_NAME_LEN} characters or fewer.")
                updates.append("name = ?")
                params.append(clean_name)
            if target_role is not None:
                clean_role = str(target_role).strip()
                if len(clean_role) > MAX_PROFILE_TARGET_ROLE_LEN:
                    raise ValueError(f"Target role must be {MAX_PROFILE_TARGET_ROLE_LEN} characters or fewer.")
                updates.append("target_role = ?")
                params.append(clean_role)
            if resume_text is not None:
                clean_text = str(resume_text).strip()
                if not clean_text:
                    raise ValueError("Resume text cannot be blank.")
                if len(clean_text) > MAX_PROFILE_RESUME_CHARS:
                    raise ValueError(f"Resume text must be {MAX_PROFILE_RESUME_CHARS} characters or fewer.")
                updates.append("resume_text = ?")
                params.append(clean_text)
                next_text = clean_text
            if is_default is True:
                conn.execute("UPDATE resume_profiles SET is_default = 0 WHERE is_default = 1 AND id != ?", (int(profile_id),))
                updates.append("is_default = 1")
            elif is_default is False and bool(existing["is_default"]):
                other = conn.execute(
                    "SELECT id FROM resume_profiles WHERE id != ? ORDER BY updated_at DESC, id DESC LIMIT 1",
                    (int(profile_id),),
                ).fetchone()
                if other is not None:
                    conn.execute("UPDATE resume_profiles SET is_default = 0 WHERE id = ?", (int(profile_id),))
                    conn.execute(
                        "UPDATE resume_profiles SET is_default = 1 WHERE id = ?",
                        (int(other["id"]),),
                    )
            params.append(int(profile_id))
            conn.execute(
                f"UPDATE resume_profiles SET {', '.join(updates)} WHERE id = ?",
                params,
            )
            if create_snapshot:
                raw_label = str(snapshot_label or "").strip()
                if len(raw_label) > MAX_SNAPSHOT_LABEL_LEN:
                    raise ValueError(f"Snapshot label must be {MAX_SNAPSHOT_LABEL_LEN} characters or fewer.")
                clean_label = raw_label or "Saved snapshot"
                conn.execute(
                    """INSERT INTO resume_profile_snapshots (profile_id, label, resume_text, created_at)
                       VALUES (?, ?, ?, ?)""",
                    (int(profile_id), clean_label, next_text, now),
                )
                self._prune_profile_snapshots(conn, int(profile_id))
            updated = conn.execute(
                """SELECT p.*,
                          (SELECT COUNT(*) FROM resume_profile_snapshots s
                           WHERE s.profile_id = p.id) AS snapshot_count
                   FROM resume_profiles p
                   WHERE p.id = ?""",
                (int(profile_id),),
            ).fetchone()
        return self._row_to_profile(updated) if updated is not None else None

    def delete_resume_profile(self, profile_id: int) -> bool:
        if not self._is_profile_enabled():
            return False
        with self._profile_write_tx() as conn:
            existing = conn.execute(
                "SELECT id, is_default FROM resume_profiles WHERE id = ?",
                (int(profile_id),),
            ).fetchone()
            if existing is None:
                return False
            was_default = bool(existing["is_default"])
            conn.execute("DELETE FROM resume_profiles WHERE id = ?", (int(profile_id),))
            if was_default:
                next_row = conn.execute(
                    "SELECT id FROM resume_profiles ORDER BY updated_at DESC, id DESC LIMIT 1"
                ).fetchone()
                if next_row is not None:
                    conn.execute(
                        "UPDATE resume_profiles SET is_default = 1 WHERE id = ?",
                        (int(next_row["id"]),),
                    )
            checkpoint_wal(conn)
        return True

    def list_resume_profile_snapshots(self, profile_id: int) -> list[dict] | None:
        if not self._is_profile_enabled():
            return None
        conn = self.connect_profile()
        try:
            exists = conn.execute(
                "SELECT 1 FROM resume_profiles WHERE id = ?",
                (int(profile_id),),
            ).fetchone()
            if exists is None:
                return None
            rows = conn.execute(
                """SELECT * FROM resume_profile_snapshots
                   WHERE profile_id = ?
                   ORDER BY created_at DESC, id DESC""",
                (int(profile_id),),
            ).fetchall()
            return [self._row_to_snapshot(r) for r in rows]
        finally:
            conn.close()

    def create_resume_profile_snapshot(
        self,
        profile_id: int,
        *,
        label: str = "",
        resume_text: str | None = None,
    ) -> dict | None:
        if not self._is_profile_enabled():
            return None
        now = time.time()
        with self._profile_write_tx() as conn:
            prof = conn.execute(
                "SELECT id, resume_text FROM resume_profiles WHERE id = ?",
                (int(profile_id),),
            ).fetchone()
            if prof is None:
                return None
            if resume_text is not None:
                clean_text = str(resume_text).strip()
                if not clean_text:
                    raise ValueError("Snapshot resume text cannot be blank.")
                if len(clean_text) > MAX_PROFILE_RESUME_CHARS:
                    raise ValueError(f"Resume text must be {MAX_PROFILE_RESUME_CHARS} characters or fewer.")
            else:
                clean_text = str(prof["resume_text"] or "")
            raw_label = str(label or "").strip()
            if len(raw_label) > MAX_SNAPSHOT_LABEL_LEN:
                raise ValueError(f"Snapshot label must be {MAX_SNAPSHOT_LABEL_LEN} characters or fewer.")
            clean_label = raw_label or "Saved snapshot"
            cur = conn.execute(
                """INSERT INTO resume_profile_snapshots (profile_id, label, resume_text, created_at)
                   VALUES (?, ?, ?, ?)""",
                (int(profile_id), clean_label, clean_text, now),
            )
            snap_id = int(cur.lastrowid)
            self._prune_profile_snapshots(conn, int(profile_id))
            row = conn.execute(
                "SELECT * FROM resume_profile_snapshots WHERE id = ?",
                (snap_id,),
            ).fetchone()
        return self._row_to_snapshot(row) if row is not None else None

    def wipe_resume_profiles(self) -> int:
        if not self._is_profile_enabled():
            return 0
        try:
            conn = self.connect_profile()
            try:
                with conn:
                    conn.execute("DELETE FROM resume_profile_snapshots")
                    cur = conn.execute("DELETE FROM resume_profiles")
                n = cur.rowcount if cur.rowcount and cur.rowcount > 0 else 0
                checkpoint_wal(conn)
            finally:
                conn.close()
            return int(n)
        except Exception as exc:
            print(f"[Profile] resume_profiles wipe failed (non-fatal): {exc}")
            return 0

    @staticmethod
    def _normalize_gap_milestones(raw_milestones: object) -> list[dict]:
        if raw_milestones is None:
            return []
        if not isinstance(raw_milestones, list):
            raise ValueError("Milestones must be a list.")
        if len(raw_milestones) > MAX_GAP_MILESTONES:
            raise ValueError(f"You can add up to {MAX_GAP_MILESTONES} milestones per plan.")
        out: list[dict] = []
        seen_ids: set[str] = set()
        for idx, entry in enumerate(raw_milestones):
            if not isinstance(entry, dict):
                raise ValueError("Each milestone must be an object.")
            label = str(entry.get("label") or "").strip()
            if not label:
                raise ValueError("Milestone label is required.")
            if len(label) > MAX_GAP_MILESTONE_LABEL_LEN:
                raise ValueError(f"Milestone label must be {MAX_GAP_MILESTONE_LABEL_LEN} characters or fewer.")
            raw_id = str(entry.get("id") or "").strip()[:64] or f"m-{idx + 1}"
            mid = raw_id
            suffix = 1
            while mid in seen_ids:
                suffix += 1
                mid = f"{raw_id[:58]}-{suffix}"
            seen_ids.add(mid)
            out.append({"id": mid, "label": label, "done": bool(entry.get("done"))})
        return out

    @staticmethod
    def _derive_gap_plan_status(milestones: list[dict]) -> str:
        if milestones and all(bool(m.get("done")) for m in milestones):
            return "completed"
        if any(bool(m.get("done")) for m in milestones):
            return "in_progress"
        return "planned"

    @classmethod
    def _row_to_gap_plan(cls, row: sqlite3.Row) -> dict:
        raw_m = _decode_json(row["milestones_json"])
        milestones = raw_m if isinstance(raw_m, list) else []
        cleaned_m = []
        for idx, m in enumerate(milestones[:MAX_GAP_MILESTONES]):
            if isinstance(m, dict) and str(m.get("label") or "").strip():
                cleaned_m.append({
                    "id": str(m.get("id") or f"m-{idx + 1}")[:64],
                    "label": str(m.get("label") or "").strip()[:MAX_GAP_MILESTONE_LABEL_LEN],
                    "done": bool(m.get("done")),
                })
        raw_status = str(row["status"] or "planned")
        status = raw_status if raw_status in ALLOWED_GAP_PLAN_STATUSES else "planned"
        grad_id = row["graduated_proof_id"]
        return {
            "id": int(row["id"]),
            "skill": str(row["skill"] or ""),
            "project_title": str(row["project_title"] or ""),
            "milestones": cleaned_m,
            "status": status,
            "graduated_proof_id": int(grad_id) if grad_id is not None else None,
            "evidence_url": _sanitize_evidence_url(row["evidence_url"]),
            "created_at": _finite_float(row["created_at"]),
            "updated_at": _finite_float(row["updated_at"]),
        }

    def list_gap_plans(self, skill: str = "") -> list[dict]:
        if not self._is_profile_enabled():
            return []
        skill_norm = (skill or "").strip().lower()
        conn = self.connect_profile()
        try:
            rows = conn.execute(
                "SELECT * FROM gap_plans ORDER BY updated_at DESC, id DESC"
            ).fetchall()
            items = [self._row_to_gap_plan(r) for r in rows]
            if skill_norm:
                items = [p for p in items if p["skill"].strip().lower() == skill_norm]
            return items
        finally:
            conn.close()

    def get_gap_plan(self, plan_id: int) -> dict | None:
        if not self._is_profile_enabled():
            return None
        conn = self.connect_profile()
        try:
            row = conn.execute("SELECT * FROM gap_plans WHERE id = ?", (int(plan_id),)).fetchone()
            return self._row_to_gap_plan(row) if row is not None else None
        finally:
            conn.close()

    def create_gap_plan(
        self,
        skill: str,
        project_title: str,
        *,
        milestones: list[dict] | None = None,
        status: str | None = None,
        evidence_url: str = "",
    ) -> dict:
        if not self._is_profile_enabled():
            raise RuntimeError("Profile persistence is disabled.")
        clean_skill = str(skill or "").strip()
        if not clean_skill:
            raise ValueError("Skill name is required.")
        if len(clean_skill) > MAX_GAP_SKILL_LEN:
            raise ValueError(f"Skill must be {MAX_GAP_SKILL_LEN} characters or fewer.")
        clean_title = str(project_title or "").strip()
        if not clean_title:
            raise ValueError("Project title is required.")
        if len(clean_title) > MAX_GAP_PROJECT_TITLE_LEN:
            raise ValueError(f"Project title must be {MAX_GAP_PROJECT_TITLE_LEN} characters or fewer.")
        clean_milestones = self._normalize_gap_milestones(milestones)
        clean_url = _validate_evidence_url(evidence_url)
        if status is not None:
            if status not in ALLOWED_GAP_PLAN_STATUSES:
                raise ValueError(f"Unsupported status: {status}")
            clean_status = status
        else:
            clean_status = self._derive_gap_plan_status(clean_milestones)

        now = time.time()
        with self._profile_write_tx() as conn:
            total = int(conn.execute("SELECT COUNT(*) FROM gap_plans").fetchone()[0])
            if total >= MAX_GAP_PLANS:
                raise ValueError(f"You can keep up to {MAX_GAP_PLANS} gap plans.")
            cur = conn.execute(
                """INSERT INTO gap_plans (skill, project_title, milestones_json, status, graduated_proof_id, evidence_url, created_at, updated_at)
                   VALUES (?, ?, ?, ?, NULL, ?, ?, ?)""",
                (
                    clean_skill,
                    clean_title,
                    json.dumps(clean_milestones, ensure_ascii=False),
                    clean_status,
                    clean_url,
                    now,
                    now,
                ),
            )
            pid = int(cur.lastrowid)
            row = conn.execute("SELECT * FROM gap_plans WHERE id = ?", (pid,)).fetchone()
        return self._row_to_gap_plan(row)

    def update_gap_plan(
        self,
        plan_id: int,
        *,
        skill: str | None = None,
        project_title: str | None = None,
        milestones: list[dict] | None = None,
        status: str | None = None,
        evidence_url: str | None = None,
    ) -> dict | None:
        if not self._is_profile_enabled():
            return None
        now = time.time()
        with self._profile_write_tx() as conn:
            existing = conn.execute("SELECT * FROM gap_plans WHERE id = ?", (int(plan_id),)).fetchone()
            if existing is None:
                return None
            updates: list[str] = ["updated_at = ?"]
            params: list[object] = [now]
            if skill is not None:
                clean_skill = str(skill).strip()
                if not clean_skill:
                    raise ValueError("Skill name cannot be blank.")
                if len(clean_skill) > MAX_GAP_SKILL_LEN:
                    raise ValueError(f"Skill must be {MAX_GAP_SKILL_LEN} characters or fewer.")
                updates.append("skill = ?")
                params.append(clean_skill)
            if project_title is not None:
                clean_title = str(project_title).strip()
                if not clean_title:
                    raise ValueError("Project title cannot be blank.")
                if len(clean_title) > MAX_GAP_PROJECT_TITLE_LEN:
                    raise ValueError(f"Project title must be {MAX_GAP_PROJECT_TITLE_LEN} characters or fewer.")
                updates.append("project_title = ?")
                params.append(clean_title)
            clean_milestones: list[dict] | None = None
            if milestones is not None:
                clean_milestones = self._normalize_gap_milestones(milestones)
                updates.append("milestones_json = ?")
                params.append(json.dumps(clean_milestones, ensure_ascii=False))
            if evidence_url is not None:
                updates.append("evidence_url = ?")
                params.append(_validate_evidence_url(evidence_url))
            if status is not None:
                if status not in ALLOWED_GAP_PLAN_STATUSES:
                    raise ValueError(f"Unsupported status: {status}")
                updates.append("status = ?")
                params.append(status)
            elif clean_milestones is not None:
                updates.append("status = ?")
                params.append(self._derive_gap_plan_status(clean_milestones))
            params.append(int(plan_id))
            conn.execute(f"UPDATE gap_plans SET {', '.join(updates)} WHERE id = ?", params)
            row = conn.execute("SELECT * FROM gap_plans WHERE id = ?", (int(plan_id),)).fetchone()
        return self._row_to_gap_plan(row) if row is not None else None

    def delete_gap_plan(self, plan_id: int) -> bool:
        if not self._is_profile_enabled():
            return False
        with self._profile_write_tx() as conn:
            cur = conn.execute("DELETE FROM gap_plans WHERE id = ?", (int(plan_id),))
            checkpoint_wal(conn)
        return bool(cur.rowcount and cur.rowcount > 0)

    def graduate_gap_plan(
        self,
        plan_id: int,
        *,
        title: str = "",
        story: str = "",
        project_tag: str = "",
        evidence_url: str | None = None,
    ) -> dict | None:
        if not self._is_profile_enabled():
            return None
        now = time.time()
        with self._profile_write_tx() as conn:
            row = conn.execute("SELECT * FROM gap_plans WHERE id = ?", (int(plan_id),)).fetchone()
            if row is None:
                return None
            plan = self._row_to_gap_plan(row)
            existing_proof_id = plan["graduated_proof_id"]
            if existing_proof_id is not None:
                proof_row = conn.execute(
                    "SELECT * FROM proof_items WHERE id = ?",
                    (int(existing_proof_id),),
                ).fetchone()
                if proof_row is not None:
                    return {
                        "plan": plan,
                        "proof_item": _proof_row_to_dict(proof_row),
                        "created": False,
                    }

            if evidence_url is None:
                clean_url = plan["evidence_url"]
            else:
                clean_url = _validate_evidence_url(evidence_url)
            proof_title = (str(title or "").strip() or plan["project_title"])[:120]
            done_labels = [m["label"] for m in plan["milestones"] if m.get("done")]
            if str(story or "").strip():
                proof_story = str(story).strip()[:4000]
            elif done_labels:
                proof_story = (
                    f"Completed hands-on {plan['skill']} project: {plan['project_title']}. "
                    f"Milestones completed: {'; '.join(done_labels)}."
                )[:4000]
            else:
                proof_story = f"Completed hands-on {plan['skill']} project: {plan['project_title']}."[:4000]
            clean_tag = (str(project_tag or "").strip() or plan["skill"])[:MAX_PROOF_PROJECT_TAG_LEN]
            skills = _normalize_skills([plan["skill"]])
            cur = conn.execute(
                """INSERT INTO proof_items (title, story, skills_json, story_lens, happened_at, project_tag, evidence_url, source_app_id, created_at, updated_at)
                   VALUES (?, ?, ?, 'brag', ?, ?, ?, NULL, ?, ?)""",
                (
                    proof_title,
                    proof_story,
                    json.dumps(skills, ensure_ascii=False),
                    now,
                    clean_tag,
                    clean_url,
                    now,
                    now,
                ),
            )
            new_proof_id = int(cur.lastrowid)
            conn.execute(
                """UPDATE gap_plans
                   SET graduated_proof_id = ?, status = 'completed', evidence_url = ?, updated_at = ?
                   WHERE id = ?""",
                (new_proof_id, clean_url, now, int(plan_id)),
            )
            updated_plan = conn.execute("SELECT * FROM gap_plans WHERE id = ?", (int(plan_id),)).fetchone()
            new_proof = conn.execute("SELECT * FROM proof_items WHERE id = ?", (new_proof_id,)).fetchone()
        return {
            "plan": self._row_to_gap_plan(updated_plan),
            "proof_item": _proof_row_to_dict(new_proof),
            "created": True,
        }

    def wipe_gap_plans(self) -> int:
        if not self._is_profile_enabled():
            return 0
        try:
            conn = self.connect_profile()
            try:
                with conn:
                    cur = conn.execute("DELETE FROM gap_plans")
                n = cur.rowcount if cur.rowcount and cur.rowcount > 0 else 0
                checkpoint_wal(conn)
            finally:
                conn.close()
            return int(n)
        except Exception as exc:
            print(f"[Profile] gap_plans wipe failed (non-fatal): {exc}")
            return 0

    def delete_all_data(self) -> dict[str, int]:
        """Delete all debriefs, gap plans, proof items, resume profiles, applications, ledger rows, checkpoint threads, and artifact dirs."""
        self.wipe_debriefs()
        self.wipe_gap_plans()
        self.wipe_resume_profiles()
        proof_items = self.wipe_proof_items()
        apps = self.wipe_applications()
        ledger = self.delete_all_runs()
        threads = self._checkpoint_deleter.delete_all()
        dirs = self._delete_all_output_dirs()
        return {
            "applications": apps,
            "proof_items": proof_items,
            "ledger_rows": ledger,
            "checkpoint_threads": threads,
            "artifact_dirs": dirs,
        }


_STORE_LOCK = threading.Lock()
_DEFAULT_STORE: WorkspaceStore | None = None

_MONTH_ABBR = (
    "Jan", "Feb", "Mar", "Apr", "May", "Jun",
    "Jul", "Aug", "Sep", "Oct", "Nov", "Dec",
)
_INSIGHTS_RANGE_DAYS: dict[str, int | None] = {
    "30d": 30,
    "90d": 90,
    "6m": 182,
    "1y": 365,
    "all": None,
}
_INSIGHTS_BUCKETS = frozenset({"week", "month", "quarter", "year"})
_MAX_INSIGHTS_BUCKETS = 60
_QUESTION_CATEGORY_LABELS: dict[str, str] = {
    "technical": "Technical",
    "behavioral": "Behavioral",
    "system_design": "System design",
    "domain": "Domain & product",
    "curveball": "Curveball",
    "product": "Product & strategy",
    "culture": "Culture & values",
    "other": "Other",
}


def _utc_dt(ts: float) -> datetime:
    return datetime.fromtimestamp(ts, tz=timezone.utc)


def _utc_bucket_start(dt: datetime, bucket: str) -> datetime:
    base = datetime(dt.year, dt.month, dt.day, tzinfo=timezone.utc)
    if bucket == "week":
        return base - timedelta(days=base.weekday())
    if bucket == "month":
        return datetime(base.year, base.month, 1, tzinfo=timezone.utc)
    if bucket == "quarter":
        q_month = ((base.month - 1) // 3) * 3 + 1
        return datetime(base.year, q_month, 1, tzinfo=timezone.utc)
    return datetime(base.year, 1, 1, tzinfo=timezone.utc)


def _next_utc_bucket(dt: datetime, bucket: str) -> datetime:
    if bucket == "week":
        return dt + timedelta(days=7)
    if bucket == "month":
        if dt.month == 12:
            return datetime(dt.year + 1, 1, 1, tzinfo=timezone.utc)
        return datetime(dt.year, dt.month + 1, 1, tzinfo=timezone.utc)
    if bucket == "quarter":
        if dt.month >= 10:
            return datetime(dt.year + 1, 1, 1, tzinfo=timezone.utc)
        return datetime(dt.year, dt.month + 3, 1, tzinfo=timezone.utc)
    return datetime(dt.year + 1, 1, 1, tzinfo=timezone.utc)


def _bucket_key_and_label(dt: datetime, bucket: str, *, multi_year: bool) -> tuple[str, str]:
    yy = f"'{dt.year % 100:02d}"
    if bucket == "week":
        key = f"{dt.year:04d}-{dt.month:02d}-{dt.day:02d}"
        label = f"{_MONTH_ABBR[dt.month - 1]} {dt.day}"
        if multi_year:
            label = f"{label} {yy}"
        return key, label
    if bucket == "month":
        return f"{dt.year:04d}-{dt.month:02d}", f"{_MONTH_ABBR[dt.month - 1]} {yy}"
    if bucket == "quarter":
        q = (dt.month - 1) // 3 + 1
        return f"{dt.year:04d}-Q{q}", f"Q{q} {yy}"
    return f"{dt.year:04d}", f"{dt.year:04d}"


def _build_buckets(
    start_ts: float,
    end_ts: float,
    bucket: str,
) -> list[tuple[str, str]]:
    start_dt = _utc_bucket_start(_utc_dt(start_ts), bucket)
    end_dt = _utc_bucket_start(_utc_dt(end_ts), bucket)
    raw: list[datetime] = []
    cur = start_dt
    guard = 0
    while cur <= end_dt and guard < 2000:
        raw.append(cur)
        cur = _next_utc_bucket(cur, bucket)
        guard += 1
    if len(raw) > _MAX_INSIGHTS_BUCKETS:
        raw = raw[-_MAX_INSIGHTS_BUCKETS:]
    if not raw:
        raw = [end_dt]
    multi_year = raw[0].year != raw[-1].year
    return [_bucket_key_and_label(dt, bucket, multi_year=multi_year) for dt in raw]


def _median_or_none(values: list[float]) -> float | None:
    if not values:
        return None
    s = sorted(values)
    n = len(s)
    mid = n // 2
    if n % 2 == 1:
        return round(s[mid], 1)
    return round((s[mid - 1] + s[mid]) / 2.0, 1)


def _metric_delta(
    current: float | None,
    previous: float | None,
    *,
    is_all: bool,
) -> dict[str, float | None]:
    if is_all or current is None or previous is None:
        return {"diff": None, "pct": None}
    diff = round(float(current) - float(previous), 1)
    if previous == 0:
        return {"diff": diff, "pct": None}
    pct = round(((float(current) - float(previous)) / abs(float(previous))) * 100.0, 1)
    return {"diff": diff, "pct": pct}


_RECRUITER_SCREEN_OVERRIDE_RE = re.compile(
    r"\b(?:recruiter\s+tech(?:nical)?\s+screen|tech(?:nical)?\s+recruiter(?:\s+phone)?\s+screen|"
    r"non-technical\s+screen|final\s+recruiter\s+call|product\s+design\s+recruiter\s+intro)\b",
    re.IGNORECASE,
)
_ONSITE_ROUND_RE = re.compile(
    r"\b(?:technical|tech|onsite|on-site|system\s+design|design|coding|live|pair|"
    r"case|panel|final|loop|architecture|take-home|take\s+home|bar\s+raiser|executive)\b",
    re.IGNORECASE,
)
_SCREEN_ROUND_RE = re.compile(
    r"\b(?:screen|recruiter|phone|intro|hiring\s+manager|hm)\b",
    re.IGNORECASE,
)


def _is_onsite_round(label: str) -> bool:
    text = label or ""
    if _RECRUITER_SCREEN_OVERRIDE_RE.search(text):
        return False
    return bool(_ONSITE_ROUND_RE.search(text))


def _is_screen_round(label: str) -> bool:
    text = label or ""
    if _RECRUITER_SCREEN_OVERRIDE_RE.search(text):
        return True
    return bool(_SCREEN_ROUND_RE.search(text)) and not _is_onsite_round(text)


def _clamp_non_neg_int(value: object) -> int:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        return 0
    if not math.isfinite(value):
        return 0
    return max(0, int(value))


def _summarize_debrief_rounds(
    debriefs: list[dict],
    offer_app_ids: set[int] | None = None,
) -> tuple[int, int, int]:
    """Return ``(screen_apps, advanced_from_screen_apps, stumped_count)``."""
    offers = offer_app_ids or set()
    screen_app_ids: set[int] = set()
    onsite_app_ids: set[int] = set()
    stumped_count = 0
    for d in debriefs:
        app_id = d.get("application_id")
        round_label = str(d.get("round_label") or "")
        if isinstance(app_id, int) and not isinstance(app_id, bool) and app_id > 0:
            if _is_onsite_round(round_label):
                onsite_app_ids.add(app_id)
            elif _is_screen_round(round_label):
                screen_app_ids.add(app_id)
        raw_questions = d.get("questions_json")
        questions = raw_questions if isinstance(raw_questions, list) else _decode_json(raw_questions)
        if isinstance(questions, list):
            for q in questions:
                if isinstance(q, dict) and q.get("stumped_me"):
                    stumped_count += 1
    advanced = len(screen_app_ids & (onsite_app_ids | offers))
    return len(screen_app_ids), advanced, stumped_count


def _compute_funnel_diagnostic(
    *,
    tailored: int,
    applied: int,
    interviewing: int,
    offer: int,
    screen_apps: int = 0,
    advanced_from_screen_apps: int = 0,
    stumped_count: int = 0,
) -> dict[str, str]:
    tailored = _clamp_non_neg_int(tailored)
    applied = _clamp_non_neg_int(applied)
    interviewing = _clamp_non_neg_int(interviewing)
    offer = _clamp_non_neg_int(offer)
    screen_apps = _clamp_non_neg_int(screen_apps)
    advanced_from_screen_apps = min(screen_apps, _clamp_non_neg_int(advanced_from_screen_apps))
    stumped_count = _clamp_non_neg_int(stumped_count)

    if applied < 5:
        return {
            "stage": "insufficient_data",
            "headline": "Gathering signal",
            "explanation": "Log at least 5 applied chapters to see reliable conversion bottlenecks and tailored next steps.",
            "next_action_label": "Tailor a chapter",
            "next_action_target": "craft",
        }
    if max(interviewing, screen_apps) * 100 < applied * 12:
        return {
            "stage": "targeting_or_resume",
            "headline": "Applications are stalling before screens",
            "explanation": "Fewer than 12% of applied chapters reached interviews. Tighten role targeting, review gap triage, and tailor bullet impact closely to each posting.",
            "next_action_label": "Refine next resume in Craft",
            "next_action_target": "craft",
        }
    if screen_apps >= 3 and advanced_from_screen_apps * 100 < screen_apps * 35:
        if stumped_count > 0:
            noun = "question" if stumped_count == 1 else "questions"
            return {
                "stage": "screen_to_onsite",
                "headline": "Screens are stalling before later rounds",
                "explanation": f"Fewer than 35% of logged screens moved to a technical or onsite round. Sharpen your 60-second pitch, check knockout criteria or comp mismatch, and review {stumped_count} stumped {noun}.",
                "next_action_label": "Review weak spots in Question Bank",
                "next_action_target": "question_bank",
            }
        return {
            "stage": "screen_to_onsite",
            "headline": "Screens are stalling before later rounds",
            "explanation": "Fewer than 35% of logged screens moved to a technical or onsite round. Sharpen your 60-second pitch and check for knockout criteria or comp mismatch.",
            "next_action_label": "Review triage preferences",
            "next_action_target": "triage",
        }
    if interviewing >= 4 and offer * 100 < interviewing * 20:
        if stumped_count > 0:
            noun = "question" if stumped_count == 1 else "questions"
            return {
                "stage": "onsite_to_offer",
                "headline": "Interviews are stalling before offers",
                "explanation": f"Under 20% of interviewing chapters converted to offers. Strengthen quantified story depth and revisit {stumped_count} stumped {noun} from your debriefs.",
                "next_action_label": "Practice weak spots in Question Bank",
                "next_action_target": "question_bank",
            }
        return {
            "stage": "onsite_to_offer",
            "headline": "Interviews are stalling before offers",
            "explanation": "Under 20% of interviewing chapters converted to offers. Strengthen quantified story depth and capture weak spots right after each interview.",
            "next_action_label": "Strengthen stories in Vault",
            "next_action_target": "vault",
        }
    return {
        "stage": "healthy",
        "headline": "Conversion looks healthy",
        "explanation": "Your application-to-interview and interview progression rates are tracking well. Keep capturing fresh wins and tailoring high-fit roles.",
        "next_action_label": "Review chapters in Journey",
        "next_action_target": "journey",
    }


def _positive_float(val: object) -> float | None:
    if (
        isinstance(val, (int, float))
        and not isinstance(val, bool)
        and math.isfinite(val)
        and val > 0
    ):
        return float(val)
    return None


def _finite_float(val: object, default: float = 0.0) -> float:
    if isinstance(val, (int, float)) and not isinstance(val, bool) and math.isfinite(val):
        return float(val)
    return default


def _compute_insights_analytics(
    *,
    apps: list[dict],
    runs: list[dict],
    proof_items: list[dict],
    debriefs: list[dict],
    range_key: str,
    bucket: str,
    now: float,
) -> dict:
    days = _INSIGHTS_RANGE_DAYS.get(range_key, 365)
    is_all = days is None
    if is_all:
        candidates: list[float] = []
        for r in runs:
            t = _positive_float(r.get("created_at"))
            if t is not None:
                candidates.append(t)
        for a in apps:
            for k in ("effective_applied_at", "created_at", "updated_at"):
                t = _positive_float(a.get(k))
                if t is not None:
                    candidates.append(t)
        for p in proof_items:
            t = _positive_float(p.get("happened_at")) or _positive_float(p.get("created_at"))
            if t is not None:
                candidates.append(t)
        for d in debriefs:
            t = _positive_float(d.get("created_at"))
            if t is not None:
                candidates.append(t)
        start_ts = min(candidates) if candidates else (now - 90 * 86400)
        prev_start_ts: float | None = None
    else:
        span = float(days) * 86400.0
        start_ts = now - span
        prev_start_ts = start_ts - span

    buckets = _build_buckets(start_ts, now, bucket)
    bucket_keys = [k for k, _ in buckets]
    activity_map: dict[str, dict] = {
        k: {"key": k, "label": lbl, "tailored": 0, "applied": 0, "interviewing": 0, "brag_entries": 0}
        for k, lbl in buckets
    }
    score_accum: dict[str, list[tuple[float, float]]] = {k: [] for k in bucket_keys}

    def in_cur(ts: float | None) -> bool:
        return ts is not None and start_ts <= ts <= now

    def in_prev(ts: float | None) -> bool:
        return prev_start_ts is not None and ts is not None and prev_start_ts <= ts < start_ts

    def key_for(ts: float) -> str:
        k, _ = _bucket_key_and_label(_utc_bucket_start(_utc_dt(ts), bucket), bucket, multi_year=False)
        return k

    cur_tailored = prev_tailored = 0
    cur_applied = prev_applied = 0
    cur_interviewing = prev_interviewing = 0
    cur_offers = prev_offers = 0
    cur_brags = prev_brags = 0
    cur_ats_vals: list[float] = []
    prev_ats_vals: list[float] = []

    for r in runs:
        ts = _positive_float(r.get("created_at"))
        ats = _finite_float(r.get("ats_percentage"))
        score = _finite_float(r.get("score"))
        if in_cur(ts):
            assert ts is not None
            cur_tailored += 1
            if ats > 0:
                cur_ats_vals.append(ats)
            k = key_for(ts)
            if k in activity_map:
                activity_map[k]["tailored"] += 1
                score_accum[k].append((ats, score))
        elif in_prev(ts):
            prev_tailored += 1
            if ats > 0:
                prev_ats_vals.append(ats)

    # Funnel counts reflect active chapters (excluding archived/rejected) inside selected window
    stage_counts = {"saved": 0, "tailored": 0, "applied": 0, "interviewing": 0, "offer": 0, "archived": 0}
    for a in apps:
        status = str(a.get("status") or "tailored")
        eff_applied = _positive_float(a.get("effective_applied_at"))
        created_ts = _positive_float(a.get("created_at"))
        updated_ts = _positive_float(a.get("updated_at"))
        activity_ts = eff_applied or updated_ts or created_ts

        if status in ("applied", "interviewing", "offer"):
            if in_cur(eff_applied):
                assert eff_applied is not None
                cur_applied += 1
                k = key_for(eff_applied)
                if k in activity_map:
                    activity_map[k]["applied"] += 1
                if status in ("interviewing", "offer"):
                    cur_interviewing += 1
                    if k in activity_map:
                        activity_map[k]["interviewing"] += 1
                if status == "offer":
                    cur_offers += 1
            elif in_prev(eff_applied):
                prev_applied += 1
                if status in ("interviewing", "offer"):
                    prev_interviewing += 1
                if status == "offer":
                    prev_offers += 1

        if in_cur(activity_ts) or is_all:
            if status in ("archived", "rejected"):
                stage_counts["archived"] += 1
            elif status == "active":
                stage_counts["tailored"] += 1
            elif status in stage_counts:
                stage_counts[status] += 1

    vault_by_lens = {"brag": 0, "success": 0, "failure": 0, "leadership": 0, "general": 0}
    for p in proof_items:
        ts = _positive_float(p.get("happened_at")) or _positive_float(p.get("created_at"))
        lens = str(p.get("story_lens") or "").strip().lower()
        lens_key = lens if lens in ("brag", "success", "failure", "leadership") else "general"
        if in_cur(ts):
            assert ts is not None
            cur_brags += 1
            vault_by_lens[lens_key] += 1
            k = key_for(ts)
            if k in activity_map:
                activity_map[k]["brag_entries"] += 1
        elif in_prev(ts):
            prev_brags += 1

    cur_debriefs = 0
    in_range_debriefs: list[dict] = []
    cat_stats: dict[str, dict[str, int]] = {}
    for d in debriefs:
        ts = _positive_float(d.get("created_at"))
        if not in_cur(ts):
            continue
        cur_debriefs += 1
        in_range_debriefs.append(d)
        questions = _decode_json(d.get("questions_json"))
        if isinstance(questions, list):
            for q in questions:
                if not isinstance(q, dict):
                    continue
                cat = str(q.get("category") or "other").strip().lower()
                if cat not in _QUESTION_CATEGORY_LABELS:
                    cat = "other"
                entry = cat_stats.setdefault(cat, {"total": 0, "stumped": 0, "recovered": 0})
                entry["total"] += 1
                if q.get("stumped_me"):
                    entry["stumped"] += 1
                if str(q.get("better_next_time") or q.get("better_answer") or "").strip():
                    entry["recovered"] += 1

    question_breakdown = [
        {
            "category": cat,
            "label": _QUESTION_CATEGORY_LABELS[cat],
            "total": stats["total"],
            "stumped_count": stats["stumped"],
            "recovered_count": stats["recovered"],
        }
        for cat, stats in sorted(cat_stats.items(), key=lambda kv: (-kv[1]["total"], kv[0]))
    ]

    funnel = _compute_funnel(stage_counts)
    funnel_steps = [
        {"stage": "tailored", "label": "Tailored", "count": funnel["tailored"], "conversion_from_prev": None},
        {"stage": "applied", "label": "Applied", "count": funnel["applied"], "conversion_from_prev": funnel["tailored_to_applied"]},
        {"stage": "interviewing", "label": "Interviewing", "count": funnel["interviewing"], "conversion_from_prev": funnel["applied_to_interviewing"]},
        {"stage": "offer", "label": "Offer", "count": funnel["offer"], "conversion_from_prev": funnel["interviewing_to_offer"]},
    ]

    score_trend: list[dict] = []
    for k, lbl in buckets:
        pairs = score_accum[k]
        if pairs:
            avg_ats = round(sum(a for a, _ in pairs) / len(pairs), 1)
            avg_score = round(sum(s for _, s in pairs) / len(pairs), 1)
        else:
            avg_ats = None
            avg_score = None
        score_trend.append({
            "key": k,
            "label": lbl,
            "avg_ats": avg_ats,
            "avg_score": avg_score,
            "run_count": len(pairs),
        })

    cur_median_ats = _median_or_none(cur_ats_vals)
    prev_median_ats = _median_or_none(prev_ats_vals)

    offer_app_ids = {
        int(a["id"])
        for a in apps
        if str(a.get("status") or "") == "offer" and isinstance(a.get("id"), int)
    }
    screen_apps, advanced_from_screen_apps, stumped_count = _summarize_debrief_rounds(
        in_range_debriefs,
        offer_app_ids=offer_app_ids,
    )

    return {
        "range": range_key,
        "bucket": bucket,
        "period_labels": [lbl for _, lbl in buckets],
        "totals": {
            "tailored": cur_tailored,
            "applied": cur_applied,
            "interviewing": cur_interviewing,
            "offers": cur_offers,
            "debriefs_logged": cur_debriefs,
            "brag_entries": cur_brags,
            "median_ats_score": cur_median_ats,
            "deltas": {
                "tailored": _metric_delta(cur_tailored, prev_tailored, is_all=is_all),
                "applied": _metric_delta(cur_applied, prev_applied, is_all=is_all),
                "interviewing": _metric_delta(cur_interviewing, prev_interviewing, is_all=is_all),
                "offers": _metric_delta(cur_offers, prev_offers, is_all=is_all),
                "brag_entries": _metric_delta(cur_brags, prev_brags, is_all=is_all),
                "median_ats_score": _metric_delta(cur_median_ats, prev_median_ats, is_all=is_all),
            },
        },
        "activity_series": [activity_map[k] for k in bucket_keys],
        "score_trend": score_trend,
        "funnel_steps": funnel_steps,
        "diagnostic": _compute_funnel_diagnostic(
            tailored=funnel["tailored"],
            applied=funnel["applied"],
            interviewing=funnel["interviewing"],
            offer=funnel["offer"],
            screen_apps=screen_apps,
            advanced_from_screen_apps=advanced_from_screen_apps,
            stumped_count=stumped_count,
        ),
        "question_breakdown": question_breakdown,
        "vault_by_lens": vault_by_lens,
    }


def _build_empty_insights_analytics(range_key: str, bucket: str, now: float) -> dict:
    return _compute_insights_analytics(
        apps=[],
        runs=[],
        proof_items=[],
        debriefs=[],
        range_key=range_key,
        bucket=bucket,
        now=now,
    )


def default_workspace_store() -> WorkspaceStore:
    """Return the active process ``WorkspaceStore`` (lazily created)."""
    global _DEFAULT_STORE
    with _STORE_LOCK:
        if _DEFAULT_STORE is None:
            _DEFAULT_STORE = WorkspaceStore()
        return _DEFAULT_STORE


@contextmanager
def use_workspace_store(store: WorkspaceStore) -> Iterator[WorkspaceStore]:
    """Swap the active process ``WorkspaceStore`` safely for isolated tests."""
    global _DEFAULT_STORE
    with _STORE_LOCK:
        prev = _DEFAULT_STORE
        _DEFAULT_STORE = store
    try:
        yield store
    finally:
        with _STORE_LOCK:
            _DEFAULT_STORE = prev


__all__ = [
    "ALLOWED_APPLICATION_STATUSES",
    "APPLIED_STAGE_STATUSES",
    "CheckpointDeleter",
    "GraphCheckpointDeleter",
    "IdempotencyClaim",
    "NullCheckpointDeleter",
    "WorkspaceStore",
    "connect_sqlite",
    "default_workspace_store",
    "use_workspace_store",
]
