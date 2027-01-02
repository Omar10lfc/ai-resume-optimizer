from __future__ import annotations

import json
import re
from pathlib import Path

from fastapi.testclient import TestClient

from agent.prose_guard import scan_prohibited_terms
from server import app as server_app
from server.workspace_store import (
    NullCheckpointDeleter,
    WorkspaceStore,
    _compute_funnel_diagnostic,
    _summarize_debrief_rounds,
    use_workspace_store,
)


def _make_store(tmp_path: Path) -> WorkspaceStore:
    return WorkspaceStore(
        profile_db_path=tmp_path / "profile.sqlite3",
        runs_db_path=tmp_path / "runs.sqlite3",
        profile_enabled=True,
        output_root=tmp_path / "artifacts",
        checkpoint_deleter=NullCheckpointDeleter(),
    )


def _assert_clean_copy(diag: dict) -> None:
    for key in ("headline", "explanation", "next_action_label"):
        text = diag[key]
        assert scan_prohibited_terms(text) == [], f"Prohibited term in {key}: {text!r}"
        assert "\u2014" not in text, f"Em dash in {key}: {text!r}"
        assert " \u2013 " not in text, f"Spaced en dash in {key}: {text!r}"
        assert not re.search(r"\bslop\b", text, re.IGNORECASE), f"Forbidden wording in {key}: {text!r}"


def test_minimum_sample_guard_returns_gathering_signal():
    for applied in (0, 4):
        diag = _compute_funnel_diagnostic(
            tailored=6, applied=applied, interviewing=0, offer=0
        )
        assert diag["stage"] == "insufficient_data"
        assert diag["headline"] == "Gathering signal"
        assert diag["next_action_target"] == "craft"
        _assert_clean_copy(diag)


def test_targeting_or_resume_exact_integer_boundary():
    low = _compute_funnel_diagnostic(tailored=12, applied=10, interviewing=1, offer=0)
    assert low["stage"] == "targeting_or_resume"
    assert low["next_action_target"] == "craft"
    _assert_clean_copy(low)

    # 3/25 = exactly 12% -> must NOT trigger targeting_or_resume
    at_boundary = _compute_funnel_diagnostic(tailored=25, applied=25, interviewing=3, offer=0)
    assert at_boundary["stage"] != "targeting_or_resume"
    _assert_clean_copy(at_boundary)


def test_debrief_aware_screen_to_onsite_thresholds_and_routing():
    # Fewer than 3 screened apps -> must NOT trigger screen_to_onsite
    too_few = _compute_funnel_diagnostic(
        tailored=10, applied=10, interviewing=2, offer=0,
        screen_apps=2, advanced_from_screen_apps=0, stumped_count=0,
    )
    assert too_few["stage"] != "screen_to_onsite"

    # 1/3 = 33.3% < 35%, no stumped questions -> route to triage
    stalled_triage = _compute_funnel_diagnostic(
        tailored=10, applied=10, interviewing=3, offer=0,
        screen_apps=3, advanced_from_screen_apps=1, stumped_count=0,
    )
    assert stalled_triage["stage"] == "screen_to_onsite"
    assert stalled_triage["next_action_target"] == "triage"
    assert "60-second pitch" in stalled_triage["explanation"]
    _assert_clean_copy(stalled_triage)

    # 1/3 = 33.3% < 35%, stumped questions logged -> route to question_bank
    stalled_qb = _compute_funnel_diagnostic(
        tailored=10, applied=10, interviewing=3, offer=0,
        screen_apps=3, advanced_from_screen_apps=1, stumped_count=2,
    )
    assert stalled_qb["stage"] == "screen_to_onsite"
    assert stalled_qb["next_action_target"] == "question_bank"
    assert "2" in stalled_qb["explanation"]
    _assert_clean_copy(stalled_qb)

    # Round classification helper: offer counts as advancement; onsite+screen not double-counted as screen-only
    debriefs = [
        {"application_id": 1, "round_label": "Recruiter screen", "questions_json": json.dumps([{"stumped_me": True}])},
        {"application_id": 1, "round_label": "Technical interview", "questions_json": json.dumps([{"stumped_me": False}])},
        {"application_id": 2, "round_label": "Hiring manager", "questions_json": "[]"},
        {"application_id": 3, "round_label": "Phone intro", "questions_json": json.dumps([{"stumped_me": True}])},
        {"application_id": 4, "round_label": "System design", "questions_json": "[]"},
    ]
    screen_apps, advanced, stumped = _summarize_debrief_rounds(debriefs, offer_app_ids={2})
    assert screen_apps == 3
    assert advanced == 2  # app 1 via Technical, app 2 via offer
    assert stumped == 2


def test_onsite_to_offer_boundary_and_stumped_routing():
    # 0/4 < 20%, no stumped -> vault
    no_stumped = _compute_funnel_diagnostic(
        tailored=12, applied=10, interviewing=4, offer=0, stumped_count=0
    )
    assert no_stumped["stage"] == "onsite_to_offer"
    assert no_stumped["next_action_target"] == "vault"
    _assert_clean_copy(no_stumped)

    # 0/4 < 20%, stumped > 0 -> question_bank
    with_stumped = _compute_funnel_diagnostic(
        tailored=12, applied=10, interviewing=4, offer=0, stumped_count=3
    )
    assert with_stumped["stage"] == "onsite_to_offer"
    assert with_stumped["next_action_target"] == "question_bank"
    assert "3" in with_stumped["explanation"]
    _assert_clean_copy(with_stumped)

    # 1/5 = exactly 20% -> healthy
    healthy = _compute_funnel_diagnostic(
        tailored=12, applied=10, interviewing=5, offer=1, stumped_count=1
    )
    assert healthy["stage"] == "healthy"
    assert healthy["next_action_target"] == "journey"
    _assert_clean_copy(healthy)


def test_journey_insights_endpoint_includes_debrief_aware_diagnostic(tmp_path: Path):
    store = _make_store(tmp_path)
    app_ids: list[int] = []
    for i in range(6):
        aid, _ = store.record_application_attempt(
            f"Engineer {i}\nJD {i}",
            "Resume",
            f"sess-fd-{i}",
            {"score": 80, "ats_percentage": 75},
        )
        store.update_application(aid, status="interviewing" if i < 3 else "applied")
        app_ids.append(aid)

    # Log 3 recruiter screens, only 1 advances to system design, 1 stumped question
    for i in range(3):
        store.create_debrief(
            app_ids[i],
            round_label="Recruiter tech screen" if i == 2 else "Recruiter screen",
            questions=[{"prompt": "Tell me about comp", "category": "behavioral", "stumped_me": i == 0}],
        )
    store.create_debrief(app_ids[0], round_label="System design")

    # Verify NaN / negative app_id safety
    assert _compute_funnel_diagnostic(
        tailored=float("nan"), applied=10, interviewing=4, offer=0  # type: ignore[arg-type]
    )["stage"] == "onsite_to_offer"
    s_apps, adv, st = _summarize_debrief_rounds([
        {"application_id": -1, "round_label": "Recruiter screen", "questions_json": "[]"},
    ])
    assert (s_apps, adv, st) == (0, 0, 0)

    with use_workspace_store(store):
        client = TestClient(server_app.create_app())
        resp = client.get("/api/v1/journey/insights")
        assert resp.status_code == 200
        body = resp.json()
        assert body["diagnostic"]["stage"] == "screen_to_onsite"
        assert body["diagnostic"]["next_action_target"] == "question_bank"
        _assert_clean_copy(body["diagnostic"])

        # Insights analytics endpoint must also see debrief-aware screen_to_onsite
        analytics = client.get("/api/v1/insights/analytics?range=1y&bucket=month")
        assert analytics.status_code == 200
        a_diag = analytics.json()["diagnostic"]
        assert a_diag["stage"] == "screen_to_onsite"
        assert a_diag["next_action_target"] == "question_bank"
        _assert_clean_copy(a_diag)


def test_rejected_and_archived_screens_count_in_screen_to_onsite_diagnostic(tmp_path: Path):
    store = _make_store(tmp_path)
    # 5 applied active chapters + 3 rejected/archived chapters with recruiter screens only
    for i in range(5):
        aid, _ = store.record_application_attempt(
            f"Active Applied {i}\nJD {i}",
            "Resume",
            f"sess-act-{i}",
            {"score": 80, "ats_percentage": 75},
        )
        store.update_application(aid, status="applied")

    for i, terminal_status in enumerate(("rejected", "rejected", "archived")):
        aid, _ = store.record_application_attempt(
            f"Closed Screen {i}\nJD {i}",
            "Resume",
            f"sess-closed-{i}",
            {"score": 78, "ats_percentage": 72},
        )
        store.create_debrief(aid, round_label="Recruiter screen")
        store.update_application(aid, status=terminal_status)

    with use_workspace_store(store):
        client = TestClient(server_app.create_app())
        j_body = client.get("/api/v1/journey/insights").json()
        # Funnel stays active-only while diagnostic counts rejected/archived screens
        assert j_body["funnel"]["interviewing"] == 0
        assert j_body["diagnostic"]["stage"] == "screen_to_onsite"
        assert j_body["diagnostic"]["next_action_target"] == "triage"
        _assert_clean_copy(j_body["diagnostic"])

        a_body = client.get("/api/v1/insights/analytics?range=1y&bucket=month").json()
        assert a_body["diagnostic"]["stage"] == "screen_to_onsite"
        assert a_body["diagnostic"]["next_action_target"] == "triage"
        _assert_clean_copy(a_body["diagnostic"])

    # 30 applied + 3 rejected screens (3/30 = 10% < 12%) still flags targeting_or_resume
    low_rate = _compute_funnel_diagnostic(
        tailored=30,
        applied=30,
        interviewing=0,
        offer=0,
        screen_apps=3,
        advanced_from_screen_apps=0,
    )
    assert low_rate["stage"] == "targeting_or_resume"
    _assert_clean_copy(low_rate)
