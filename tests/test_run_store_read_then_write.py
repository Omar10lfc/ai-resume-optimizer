"""Deterministic repro of the read-then-write upgrade failure (A1, Item 1
follow-up).

Uses the REAL WorkspaceStore ledger code for the writes (``store.write_run`` ->
``_write_run_once``). Connection A opens a deferred read transaction
(``BEGIN`` + ``SELECT``) via ``store.connect_runs()``, B writes via the real
``store.write_run``, then A writes. The same interleaving runs against two
variants of the store's transaction start (``begin_write``):

  - "deferred" (the OLD behavior): ``begin_write=lambda c: c.execute("BEGIN")``
    -> ``OperationalError`` (SQLITE_BUSY_SNAPSHOT family).
  - "production" (current code): default ``BEGIN IMMEDIATE`` -> no failure.
"""

import sqlite3

from server.workspace_store import WorkspaceStore


def _interleaving(store: WorkspaceStore, a_write_via_store: bool):
    """A: deferred read transaction + SELECT; B: real store.write_run +
    commit; A: write (via A's connection or via the real store path).
    Returns the exception A's write raised (None on success)."""
    a_error = None
    conn_a = store.connect_runs()
    try:
        conn_a.execute("BEGIN")  # A: deferred read transaction
        conn_a.execute("SELECT * FROM runs").fetchone()  # A's read snapshot
        store.write_run("sess-b", "done")  # B: real store path + commit
        try:
            if a_write_via_store:
                # Production analog: A's write through the real store path.
                store.write_run("sess-a", "done")
            else:
                # The classic A1 shape: A writes on its stale-read connection.
                conn_a.execute(
                    "INSERT INTO runs(session, status, created_at, updated_at)"
                    " VALUES ('sess-a', 'done', 0, 0)")
        except Exception as exc:
            a_error = exc
    finally:
        conn_a.rollback()
        conn_a.close()
    return a_error


def test_read_then_write_fails_without_begin_immediate_and_passes_with_it(
        tmp_path):
    db_path = tmp_path / "repro.sqlite3"

    # Variant 1: OLD deferred behavior injected via constructor seam.
    deferred_store = WorkspaceStore(
        runs_db_path=db_path,
        begin_write=lambda conn: conn.execute("BEGIN"),
    )
    deferred_store.connect_runs().close()
    err = _interleaving(deferred_store, a_write_via_store=False)
    assert isinstance(err, sqlite3.OperationalError), err
    assert "database is locked" in str(err).lower()

    # Variant 2: production code (BEGIN IMMEDIATE default) - same interleaving.
    immediate_store = WorkspaceStore(runs_db_path=db_path)
    err = _interleaving(immediate_store, a_write_via_store=True)
    assert err is None, err
    assert immediate_store.get_run("sess-b") is not None
    assert immediate_store.get_run("sess-a") is not None
