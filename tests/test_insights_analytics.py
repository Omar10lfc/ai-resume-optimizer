"""TDD tests for Task V2.3-8: Career Insights & Analytics endpoint and engine."""

from __future__ import annotations

import os
import sys
from datetime import datetime, timezone
from pathlib import Path

os.environ["LANGCHAIN_TRACING_V2"] = "false"
os.environ.setdefault("GROQ_API_KEY", "gsk_test_dummy_key_for_tests")

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from fastapi.testclient import TestClient  # noqa: E402

import server.app as server_app  # noqa: E402
from agent.prose_guard import scan_prohibited_terms  # noqa: E402
from server.workspace_store import (  # noqa: E402
    NullCheckpointDeleter,
    WorkspaceStore,
    use_workspace_store,
)


def _ts(year: int, month: int, day: int, hour: int = 12) -> float:
    return datetime(year, month, day, hour, 0, 0, tzinfo=timezone.utc).timestamp()


def _make_store(tmp_path: Path, *, profile_enabled: bool = True) -> WorkspaceStore:
    return WorkspaceStore(
        profile_db_path=tmp_path / "profile.sqlite3",
        runs_db_path=tmp_path / "runs.sqlite3",
        profile_enabled=profile_enabled,
        output_root=tmp_path / "artifacts",
        checkpoint_deleter=NullCheckpointDeleter(),
    )


def _assert_clean_copy(text: str, label: str) -> None:
    assert "\u2014" not in text, f"{label} contains em dash"
    assert " \u2013 " not in text, f"{label} contains spaced en dash"
    assert scan_prohibited_terms(text) == [], f"{label} hit prose_guard"


def test_empty_workspace_returns_zeroed_analytics_and_insufficient_data(tmp_path: Path):
    store = _make_store(tmp_path)
    now = _ts(2026, 6, 15)
    data = store.get_insights_analytics(range_key="90d", bucket="month", now=now)

    assert data["range"] == "90d"
    assert data["bucket"] == "month"
    assert len(data["period_labels"]) >= 3
    assert data["totals"]["tailored"] == 0
    assert data["totals"]["applied"] == 0
    assert data["totals"]["interviewing"] == 0
    assert data["totals"]["offers"] == 0
    assert data["totals"]["debriefs_logged"] == 0
    assert data["totals"]["brag_entries"] == 0
    assert data["totals"]["median_ats_score"] is None
    assert data["totals"]["deltas"]["tailored"] == {"diff": 0.0, "pct": None}
    assert data["diagnostic"]["stage"] == "insufficient_data"
    assert data["question_breakdown"] == []
    assert data["vault_by_lens"] == {
        "brag": 0,
        "success": 0,
        "failure": 0,
        "leadership": 0,
        "general": 0,
    }
    _assert_clean_copy(data["diagnostic"]["headline"], "headline")
    _assert_clean_copy(data["diagnostic"]["explanation"], "explanation")


def test_utc_bucket_boundaries_leap_year_and_year_rollover(tmp_path: Path):
    store = _make_store(tmp_path)
    # Seed records at leap day 2024-02-29 and year rollover 2025-12-31 -> 2026-01-01
    app1, _ = store.record_application_attempt(
        "Leap Day Role\nBuild APIs",
        "Resume 1",
        "sess-leap",
        {"score": 80, "ats_percentage": 76, "llm_quality_score": 86},
    )
    app2, _ = store.record_application_attempt(
        "Year End Role\nBuild Data",
        "Resume 2",
        "sess-yend",
        {"score": 86, "ats_percentage": 84, "llm_quality_score": 89},
    )
    app3, _ = store.record_application_attempt(
        "New Year Role\nBuild Cloud",
        "Resume 3",
        "sess-nyear",
        {"score": 92, "ats_percentage": 90, "llm_quality_score": 95},
    )
    assert app1 and app2 and app3

    conn = store.connect_profile()
    try:
        with conn:
            conn.execute("UPDATE runs SET created_at = ? WHERE application_id = ?", (_ts(2024, 2, 29, 23), app1))
            conn.execute("UPDATE runs SET created_at = ? WHERE application_id = ?", (_ts(2025, 12, 31, 23), app2))
            conn.execute("UPDATE runs SET created_at = ? WHERE application_id = ?", (_ts(2026, 1, 1, 1), app3))
            conn.execute("UPDATE applications SET status = 'applied', applied_at = ? WHERE id = ?", (_ts(2026, 1, 1, 2), app3))
    finally:
        conn.close()

    by_month = store.get_insights_analytics(range_key="all", bucket="month", now=_ts(2026, 1, 10))
    by_month_map = {p["key"]: p for p in by_month["activity_series"]}
    assert by_month_map["2024-02"]["tailored"] == 1
    assert by_month_map["2025-12"]["tailored"] == 1
    assert by_month_map["2026-01"]["tailored"] == 1
    assert by_month_map["2026-01"]["applied"] == 1
    assert by_month["totals"]["deltas"]["tailored"] == {"diff": None, "pct": None}
    assert by_month["totals"]["median_ats_score"] == 84.0

    by_quarter = store.get_insights_analytics(range_key="all", bucket="quarter", now=_ts(2026, 1, 10))
    q_map = {p["key"]: p for p in by_quarter["activity_series"]}
    assert q_map["2024-Q1"]["tailored"] == 1
    assert q_map["2025-Q4"]["tailored"] == 1
    assert q_map["2026-Q1"]["tailored"] == 1

    by_year = store.get_insights_analytics(range_key="all", bucket="year", now=_ts(2026, 1, 10))
    y_map = {p["key"]: p for p in by_year["activity_series"]}
    assert y_map["2024"]["tailored"] == 1
    assert y_map["2025"]["tailored"] == 1
    assert y_map["2026"]["tailored"] == 1

    # Cap at 60 contiguous buckets on all + week
    by_week = store.get_insights_analytics(range_key="all", bucket="week", now=_ts(2026, 1, 10))
    assert len(by_week["activity_series"]) == 60
    assert len(by_week["period_labels"]) == 60
    # 2025-12-31 (Wed) and 2026-01-01 (Thu) both belong to Monday 2025-12-29 UTC week
    w_map = {p["key"]: p for p in by_week["activity_series"]}
    assert w_map["2025-12-29"]["tailored"] == 2


def test_deltas_handle_zero_denominator_and_score_trend_skips_empty_buckets(tmp_path: Path):
    store = _make_store(tmp_path)
    now = _ts(2026, 6, 15)
    # 2 runs in current 30d window, 1 run in prior 30d window
    for idx, (ts_val, ats, score) in enumerate([
        (_ts(2026, 5, 1), 70, 72),
        (_ts(2026, 6, 1), 80, 82),
        (_ts(2026, 6, 10), 90, 88),
    ]):
        app_id, _ = store.record_application_attempt(
            f"Role {idx}\nJD {idx}",
            f"RES {idx}",
            f"sess-d-{idx}",
            {"score": score, "ats_percentage": ats, "llm_quality_score": score},
        )
        conn = store.connect_profile()
        try:
            with conn:
                conn.execute("UPDATE runs SET created_at = ? WHERE application_id = ?", (ts_val, app_id))
        finally:
            conn.close()

    # Add proof item with lens counts
    p1 = store.create_proof_item("Win 1", "Cut latency 40%", ["Redis"], story_lens="success")
    p2 = store.create_proof_item("Win 2", "Led migration", ["K8s"], story_lens="leadership")
    p3 = store.create_proof_item("Win 3", "General project", ["Python"], story_lens="")
    conn = store.connect_profile()
    try:
        with conn:
            conn.execute("UPDATE proof_items SET created_at = ? WHERE id IN (?, ?, ?)", (_ts(2026, 6, 5), p1["id"], p2["id"], p3["id"]))
    finally:
        conn.close()

    data = store.get_insights_analytics(range_key="30d", bucket="week", now=now)
    assert data["totals"]["tailored"] == 2
    assert data["totals"]["deltas"]["tailored"] == {"diff": 1.0, "pct": 100.0}
    assert data["totals"]["brag_entries"] == 3
    assert data["totals"]["deltas"]["brag_entries"] == {"diff": 3.0, "pct": None}
    assert data["totals"]["median_ats_score"] == 85.0
    assert data["totals"]["deltas"]["median_ats_score"] == {"diff": 15.0, "pct": 21.4}
    assert data["vault_by_lens"] == {
        "brag": 0,
        "success": 1,
        "failure": 0,
        "leadership": 1,
        "general": 1,
    }
    assert any(pt["run_count"] == 0 and pt["avg_ats"] is None for pt in data["score_trend"])


def test_funnel_bottleneck_thresholds(tmp_path: Path):
    store = _make_store(tmp_path)
    # 10 applied, 0 interviewing -> targeting_or_resume
    for i in range(10):
        aid, _ = store.record_application_attempt(
            f"App {i}\nJD {i}",
            f"RES {i}",
            f"sess-f-{i}",
            {"score": 75, "ats_percentage": 72},
        )
        store.update_application(aid, status="applied")

    d1 = store.get_insights_analytics(range_key="1y", bucket="month")
    assert d1["diagnostic"]["stage"] == "targeting_or_resume"
    assert d1["diagnostic"]["next_action_target"] == "craft"
    _assert_clean_copy(d1["diagnostic"]["headline"], "targeting headline")
    _assert_clean_copy(d1["diagnostic"]["explanation"], "targeting explanation")

    # Move 4 to interviewing, 0 offers -> onsite_to_offer
    apps = store.list_applications(limit=4)
    for app in apps:
        store.update_application(app["id"], status="interviewing")
    d2 = store.get_insights_analytics(range_key="1y", bucket="month")
    assert d2["diagnostic"]["stage"] == "onsite_to_offer"
    assert d2["diagnostic"]["next_action_target"] == "vault"

    # Move 1 to offer (25% offer rate) -> healthy
    store.update_application(apps[0]["id"], status="offer")
    d3 = store.get_insights_analytics(range_key="1y", bucket="month")
    assert d3["diagnostic"]["stage"] == "healthy"


def test_insights_analytics_endpoint_and_validation(tmp_path: Path):
    store = _make_store(tmp_path)
    with use_workspace_store(store):
        client = TestClient(server_app.app)
        resp = client.get("/api/v1/insights/analytics?range=90d&bucket=month")
        assert resp.status_code == 200
        body = resp.json()
        assert body["range"] == "90d"
        assert body["bucket"] == "month"
        assert set(body.keys()) == {
            "range",
            "bucket",
            "period_labels",
            "totals",
            "activity_series",
            "score_trend",
            "funnel_steps",
            "diagnostic",
            "question_breakdown",
            "vault_by_lens",
        }
        bad_range = client.get("/api/v1/insights/analytics?range=5y&bucket=month")
        assert bad_range.status_code == 422
        bad_bucket = client.get("/api/v1/insights/analytics?range=1y&bucket=decade")
        assert bad_bucket.status_code == 422

        # Verify story_lens="brag" parity on /api/v1/vault
        brag_resp = client.post(
            "/api/v1/vault",
            json={
                "title": "Shipped Insights tab",
                "story": "Built accessible SVG analytics charts with zero chart library bloat.",
                "skills": ["React", "SVG"],
                "story_lens": "brag",
            },
        )
        assert brag_resp.status_code == 201
        assert brag_resp.json()["story_lens"] == "brag"
        analytics_after = client.get("/api/v1/insights/analytics?range=30d&bucket=week")
        assert analytics_after.status_code == 200
        assert analytics_after.json()["vault_by_lens"]["brag"] == 1
