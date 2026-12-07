"""Unified workspace persistence for runs, application history, checkpoints, and artifacts."""

from __future__ import annotations

import hashlib
import json
import shutil
import sqlite3
import threading
import time
from contextlib import contextmanager
from pathlib import Path
from typing import Callable, Iterator, Protocol

from agent import config as agent_config
from agent.db_utils import ensure_db_migrations, remove_wal_residue


_RUNS_SCHEMA = """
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
"""

_PROFILE_SCHEMA = """
CREATE TABLE IF NOT EXISTS applications (
    id          INTEGER PRIMARY KEY AUTOINCREMENT,
    jd_hash     TEXT NOT NULL,
    resume_hash TEXT NOT NULL,
    title       TEXT NOT NULL DEFAULT '',
    job_text    TEXT NOT NULL DEFAULT '',
    resume_text TEXT NOT NULL DEFAULT '',
    status      TEXT NOT NULL DEFAULT 'active',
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


def _migrate_applications(conn: sqlite3.Connection) -> None:
    """Add submitted-materials archive columns onto pre-archive databases."""
    columns = {row[1] for row in conn.execute("PRAGMA table_info(applications)")}
    defaults = {"cover_letter_text": "''", "artifact_paths": "'[]'"}
    for name in ("cover_letter_text", "artifact_paths"):
        if name in columns:
            continue
        try:
            conn.execute(
                f"ALTER TABLE applications ADD COLUMN {name}"
                f" TEXT NOT NULL DEFAULT {defaults[name]}"
            )
        except sqlite3.Error:
            pass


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
        return connect_sqlite(self._runs_db_path(), (_RUNS_SCHEMA,), schema_version=1)

    def connect_profile(self) -> sqlite3.Connection:
        return connect_sqlite(
            self._profile_db_path(),
            _PROFILE_SCHEMA.split(";"),
            schema_version=1,
            migrate_fn=_migrate_applications,
            foreign_keys=True,
        )

    # ------------------------------------------------------------------
    # Runs ledger (transient per-session run status & recovery snapshot)
    # ------------------------------------------------------------------

    def _write_run_once(
        self,
        session: str,
        status: str,
        *,
        step: str | None,
        error: str | None,
        missing_skills: str | None,
        result: dict | None,
    ) -> None:
        conn = self.connect_runs()
        try:
            conn.isolation_level = None
            self._begin_write(conn)
            try:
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
                conn.commit()
            except BaseException:
                conn.rollback()
                raise
        finally:
            conn.close()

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
        for attempt in range(6):
            try:
                self._write_run_once(
                    session,
                    status,
                    step=step,
                    error=error,
                    missing_skills=missing_skills,
                    result=result,
                )
                return
            except sqlite3.OperationalError as exc:
                if "database is locked" not in str(exc).lower():
                    print(f"[Runs] ledger write failed (non-fatal): {exc}")
                    return
                time.sleep(min(0.05 * (2 ** attempt), 0.5))
            except Exception as exc:
                print(f"[Runs] ledger write failed (non-fatal): {exc}")
                return
        print("[Runs] ledger write still locked after retries (non-fatal).")

    def start_run(self, session: str, step: str) -> None:
        """Open a run row and purge expired rows older than the retention window."""
        cutoff = time.time() - self._retention_hours() * 3600
        try:
            conn = self.connect_runs()
            try:
                with conn:
                    conn.execute("DELETE FROM runs WHERE created_at < ?", (cutoff,))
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
        data = dict(row)
        try:
            data["result"] = (
                json.loads(data.pop("result_json")) if data.get("result_json") else None
            )
        except (TypeError, ValueError):
            data["result"] = None
        return data

    def recover_interrupted_runs(self) -> int:
        """Mark leftover ``running`` rows failed on startup while preserving ``awaiting_notes``."""
        try:
            conn = self.connect_runs()
            try:
                with conn:
                    cur = conn.execute(
                        "UPDATE runs SET status = 'failed',"
                        " error = 'Interrupted by a backend restart - run Step 2 again.',"
                        " updated_at = ? WHERE status = 'running'",
                        (time.time(),),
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
        conn = self.connect_runs()
        try:
            with conn:
                cur = conn.execute(
                    f"DELETE FROM runs WHERE session IN ({','.join('?' * len(sessions))})",
                    tuple(sessions),
                )
                n = cur.rowcount
        finally:
            conn.close()
        remove_wal_residue(self._runs_db_path())
        return n

    def delete_all_runs(self) -> int:
        conn = self.connect_runs()
        try:
            with conn:
                cur = conn.execute("DELETE FROM runs")
                n = cur.rowcount
        finally:
            conn.close()
        remove_wal_residue(self._runs_db_path())
        return n

    # ------------------------------------------------------------------
    # Persistent application history & submitted-materials archive
    # ------------------------------------------------------------------

    def record_application_run(
        self, job_text: str, resume_text: str, session: str, result: dict
    ) -> int | None:
        """Record one completed attempt deduped by normalized ``(job_text, resume_text)``."""
        if not self._is_profile_enabled():
            return None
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
            conn = self.connect_profile()
            try:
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
                conn.isolation_level = None
                conn.execute("BEGIN IMMEDIATE")
                try:
                    row = conn.execute(
                        "SELECT id, title FROM applications"
                        " WHERE jd_hash = ? AND resume_hash = ?",
                        (jd_hash, resume_hash),
                    ).fetchone()
                    if row is None:
                        title = _title_from(job_text)
                        cur = conn.execute(
                            "INSERT INTO applications(jd_hash, resume_hash,"
                            " title, job_text, resume_text, status,"
                            " cover_letter_text, artifact_paths,"
                            " created_at, updated_at)"
                            " VALUES(?,?,?,?,?,?,?,?,?,?)",
                            (
                                jd_hash,
                                resume_hash,
                                title,
                                job_text,
                                resume_text,
                                "active",
                                cover_letter_text,
                                artifact_paths,
                                now,
                                now,
                            ),
                        )
                        app_id = cur.lastrowid
                    else:
                        app_id = row["id"]
                        conn.execute(
                            "UPDATE applications SET updated_at = ?"
                            " , cover_letter_text = COALESCE(NULLIF(?, ''),"
                            " cover_letter_text)"
                            " , artifact_paths = COALESCE(NULLIF(?, ''),"
                            " artifact_paths)"
                            " WHERE id = ?",
                            (now, cover_letter_text, artifact_paths, app_id),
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
                    run_id = cur.lastrowid
                    conn.commit()
                except BaseException:
                    conn.rollback()
                    raise
            finally:
                conn.close()
            return run_id
        except Exception as exc:
            print(f"[Profile] recording failed (non-fatal): {exc}")
            return None

    def list_applications(self, limit: int = 50) -> list[dict]:
        if not self._is_profile_enabled():
            return []
        try:
            conn = self.connect_profile()
            try:
                rows = conn.execute(
                    """SELECT a.id, a.title, a.status, a.created_at, a.updated_at,
                              COUNT(r.id)              AS attempts,
                              MAX(r.score)             AS best_score,
                              MAX(r.created_at)        AS last_run_at
                       FROM applications a LEFT JOIN runs r
                         ON r.application_id = a.id
                       GROUP BY a.id
                       ORDER BY a.updated_at DESC
                       LIMIT ?""",
                    (int(limit),),
                ).fetchall()
            finally:
                conn.close()
            return [dict(r) for r in rows]
        except Exception as exc:
            print(f"[Profile] listing failed (non-fatal): {exc}")
            return []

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
            runs = []
            for r in run_rows:
                data = dict(r)
                try:
                    data["result"] = (
                        json.loads(data.pop("result_json")) if data.get("result_json") else None
                    )
                except (TypeError, ValueError):
                    data["result"] = None
                runs.append(data)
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
            data = dict(r)
            try:
                data["result"] = (
                    json.loads(data.pop("result_json")) if data.get("result_json") else None
                )
            except (TypeError, ValueError):
                data["result"] = None
            return "ok", data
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
            finally:
                conn.close()
            remove_wal_residue(self._profile_db_path())
            return n
        except Exception as exc:
            print(f"[Profile] wipe failed (non-fatal): {exc}")
            return 0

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
                dirs.add(parts[parts.index("artifacts") + 1])
        root = self._output_root()
        removed = 0
        for d in dirs:
            p = root / d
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
            finally:
                conn.close()
            remove_wal_residue(self._profile_db_path())
            self.delete_run_sessions(sessions)
            self._checkpoint_deleter.delete_threads(sessions)
            self._delete_artifact_dirs(sessions, artifact_paths)
            return True
        except Exception as exc:
            print(f"[Profile] delete failed (non-fatal): {exc}")
            return False

    def delete_all_data(self) -> dict[str, int]:
        """Delete all applications, ledger rows, checkpoint threads, and artifact dirs."""
        apps = self.wipe_applications()
        ledger = self.delete_all_runs()
        threads = self._checkpoint_deleter.delete_all()
        dirs = self._delete_all_output_dirs()
        return {
            "applications": apps,
            "ledger_rows": ledger,
            "checkpoint_threads": threads,
            "artifact_dirs": dirs,
        }


_STORE_LOCK = threading.Lock()
_DEFAULT_STORE: WorkspaceStore | None = None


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
    "CheckpointDeleter",
    "GraphCheckpointDeleter",
    "NullCheckpointDeleter",
    "WorkspaceStore",
    "connect_sqlite",
    "default_workspace_store",
    "use_workspace_store",
]
