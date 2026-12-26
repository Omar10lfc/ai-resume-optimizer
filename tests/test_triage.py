"""Tests for Task V2.2-1: pre-craft triage flags and two-pass JD-first importance."""
from __future__ import annotations

import json
import os
import sys
from pathlib import Path

import pytest
from fastapi.testclient import TestClient
from langchain_core.messages import AIMessage

os.environ["LANGCHAIN_TRACING_V2"] = "false"
os.environ.setdefault("GROQ_API_KEY", "gsk_test_dummy_key_for_tests")

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT))

import agent  # noqa: E402
import agent.config  # noqa: E402
import agent.tracing  # noqa: E402
from agent.ats_assessment import _effective_gap_triage  # noqa: E402
from agent.llm_gateway import FakeProviderAdapter, LLMGateway, use_gateway  # noqa: E402
from agent.nodes.scanner import SCANNER_PROMPT_VERSION, scanner_node  # noqa: E402
from agent.triage import (  # noqa: E402
    analyze_jd_importance,
    cap_inferred_importance,
    enrich_gap_triage,
    evaluate_triage_flags,
    normalize_triage_prefs,
    parse_scanner_output,
)
import server.app as server_app  # noqa: E402
from server.workspace_store import (  # noqa: E402
    NullCheckpointDeleter,
    WorkspaceStore,
    use_workspace_store,
)


def test_normalize_triage_prefs_returns_none_for_defaults():
    assert normalize_triage_prefs(None) is None
    assert normalize_triage_prefs({}) is None
    assert normalize_triage_prefs({
        "authorized_countries": ["", "  "],
        "needs_sponsorship": False,
        "remote_preference": "any",
        "company_blacklist": [],
    }) is None
    norm = normalize_triage_prefs({
        "authorized_countries": ["US", "us", "Germany"],
        "needs_sponsorship": True,
        "remote_preference": "remote_only",
        "company_blacklist": ["Acme Corp", "acme corp"],
    })
    assert norm == {
        "authorized_countries": ["US", "Germany"],
        "needs_sponsorship": True,
        "remote_preference": "remote_only",
        "company_blacklist": ["Acme Corp"],
    }


def test_evaluate_triage_flags_no_sponsorship_verbatim_and_false_positives():
    jd_no_sponsor = (
        "Senior Backend Engineer\n"
        "We are unable to sponsor work visas at this time.\n"
        "Must be authorized to work in the US without requiring sponsorship.\n"
    )
    assert evaluate_triage_flags(jd_no_sponsor, None) == []
    assert evaluate_triage_flags(jd_no_sponsor, {"needs_sponsorship": False}) == []

    flags = evaluate_triage_flags(jd_no_sponsor, {"needs_sponsorship": True})
    assert len(flags) == 1
    assert flags[0]["kind"] == "no_sponsorship"
    assert flags[0]["label"] == "No sponsorship"
    assert flags[0]["quote"] == "We are unable to sponsor work visas at this time."

    # Positive sponsorship and bare company name "Visa Inc." must not flag.
    jd_positive = "Staff Engineer at Visa Inc.\nVisa sponsorship available for qualified candidates."
    assert evaluate_triage_flags(jd_positive, {"needs_sponsorship": True}) == []


def test_evaluate_triage_flags_geo_country_and_remote_preference():
    jd_us_only = (
        "ML Engineer\n"
        "Must reside in the United States\n"
        "Build distributed Python services."
    )
    de_flags = evaluate_triage_flags(jd_us_only, {"authorized_countries": ["Germany"]})
    assert any(f["kind"] == "geo_mismatch" and f["quote"] == "Must reside in the United States" for f in de_flags)
    # Alias normalization: "US" satisfies "United States".
    assert evaluate_triage_flags(jd_us_only, {"authorized_countries": ["US"]}) == []

    jd_global = "ML Engineer\nRemote (Worldwide)\nWork from anywhere."
    assert evaluate_triage_flags(jd_global, {"authorized_countries": ["Egypt"]}) == []

    jd_onsite = "Platform Engineer\nThis is an on-site role in Austin, TX (5 days in office)."
    remote_flags = evaluate_triage_flags(jd_onsite, {"remote_preference": "remote_only"})
    assert len(remote_flags) == 1
    assert remote_flags[0]["kind"] == "geo_mismatch"
    assert remote_flags[0]["label"] == "Geo-mismatch"
    assert remote_flags[0]["quote"] == "This is an on-site role in Austin, TX (5 days in office)."
    assert evaluate_triage_flags(jd_onsite, {"remote_preference": "any"}) == []
    assert evaluate_triage_flags(jd_onsite, {"remote_preference": "onsite_ok"}) == []

    jd_hybrid = "Platform Engineer\nHybrid: 3 days per week in London office"
    assert len(evaluate_triage_flags(jd_hybrid, {"remote_preference": "remote_only"})) == 1
    assert evaluate_triage_flags(jd_hybrid, {"remote_preference": "hybrid_ok"}) == []


def test_evaluate_triage_flags_blacklist_word_boundary_safe():
    jd_acme = "Senior ML Engineer at Acme Corp\nBuild ranking systems."
    flags = evaluate_triage_flags(jd_acme, {"company_blacklist": ["Acme Corp"]})
    assert len(flags) == 1
    assert flags[0]["kind"] == "blacklist_match"
    assert flags[0]["label"] == "Blacklist match"
    assert flags[0]["quote"] == "Senior ML Engineer at Acme Corp"

    jd_meta_word = "Data Engineer\nDesign metadata pipelines and catalog schemas."
    assert evaluate_triage_flags(jd_meta_word, {"company_blacklist": ["Meta"]}) == []


def test_two_pass_jd_importance_and_hard_inferred_cap():
    jd = (
        "Senior Backend Engineer\n\n"
        "Required Qualifications:\n"
        "- Production Kubernetes and Docker experience.\n"
        "- Strong Python and SQL background.\n\n"
        "Responsibilities:\n"
        "- Maintain observability dashboards and incident runbooks.\n\n"
        "Preferred Qualifications:\n"
        "- Terraform experience is a plus.\n"
    )
    profile = analyze_jd_importance(jd)
    assert profile["sections"]["required"]
    assert profile["sections"]["preferred"]
    assert profile["sections"]["responsibilities"]

    # Hard inferred cap helper.
    assert cap_inferred_importance("critical", "inferred") == ("meaningful", "inferred")
    assert cap_inferred_importance("high", "inferred") == ("meaningful", "inferred")
    assert cap_inferred_importance("preferred", "inferred") == ("preferred", "inferred")
    assert cap_inferred_importance("critical", "stated") == ("critical", "stated")

    clean_md, llm_tags = parse_scanner_output(
        "- Terraform [preferred|stated]\n"
        "- Quantum Computing [critical|inferred]\n"
        "- Blockchain [high|stated]\n"
        "- Kubernetes [critical|stated]\n"
    )
    assert clean_md == "- Terraform\n- Quantum Computing\n- Blockchain\n- Kubernetes"
    assert llm_tags["kubernetes"] == ("critical", "stated")

    raw_triage = [
        {"skill": "Terraform", "status": "needs_user_input", "reason": "missing"},
        {"skill": "Quantum Computing", "status": "needs_user_input", "reason": "missing"},
        {"skill": "Blockchain", "status": "needs_user_input", "reason": "missing"},
        {"skill": "Kubernetes", "status": "needs_user_input", "reason": "missing"},
    ]
    enriched = enrich_gap_triage(raw_triage, jd, llm_tags=llm_tags)
    by_skill = {r["skill"]: r for r in enriched}
    assert by_skill["Kubernetes"]["importance"] == "critical"
    assert by_skill["Kubernetes"]["evidence_tier"] == "stated"
    # Even when LLM wrote [high|stated], absent-from-JD "Blockchain" is forced to inferred & capped.
    assert by_skill["Blockchain"]["evidence_tier"] == "inferred"
    assert by_skill["Blockchain"]["importance"] == "meaningful"
    assert by_skill["Quantum Computing"]["evidence_tier"] == "inferred"
    assert by_skill["Quantum Computing"]["importance"] == "meaningful"
    assert by_skill["Terraform"]["importance"] == "preferred"
    # Sorted by importance: critical -> meaningful -> preferred
    assert [r["skill"] for r in enriched][0] == "Kubernetes"
    assert [r["skill"] for r in enriched][-1] == "Terraform"

    # Backward-compatible plain bullets (no LLM tags) still get Pass 1 JD importance.
    plain_md, plain_tags = parse_scanner_output("- Kubernetes\n- Terraform\n- Observability dashboards")
    assert plain_md == "- Kubernetes\n- Terraform\n- Observability dashboards"
    assert plain_tags == {}
    plain_enriched = enrich_gap_triage(
        [
            {"skill": "Kubernetes", "status": "needs_user_input", "reason": "missing"},
            {"skill": "Terraform", "status": "needs_user_input", "reason": "missing"},
            {"skill": "Observability dashboards", "status": "needs_user_input", "reason": "missing"},
        ],
        jd,
    )
    plain_by = {r["skill"]: r for r in plain_enriched}
    assert plain_by["Kubernetes"]["evidence_tier"] == "stated"
    assert plain_by["Kubernetes"]["importance"] in ("critical", "high")
    assert plain_by["Terraform"]["importance"] == "preferred"
    assert plain_by["Observability dashboards"]["evidence_tier"] == "structural"


def test_scanner_node_v2_single_call_and_effective_gap_triage_preserves_tiers():
    calls = []

    class _MockStrict:
        def invoke(self, messages):
            calls.append(messages)
            return AIMessage(content="- Kubernetes [critical|stated]\n- GraphQL [high|inferred]")

    adapter = FakeProviderAdapter(strict=_MockStrict())
    jd = (
        "Backend Engineer\n"
        "Unable to sponsor work visas.\n"
        "Required:\n- Kubernetes\n"
    )
    with use_gateway(LLMGateway(adapter=adapter)):
        out = scanner_node({
            "job_text": jd,
            "resume_text": "Jane Roe\nPython developer.",
            "triage_prefs": {"needs_sponsorship": True},
        })
    assert SCANNER_PROMPT_VERSION == "scanner@2"
    assert len(calls) == 1
    assert out["prompt_versions"] == {"scanner": "scanner@2"}
    assert out["missing_skills"] == "- Kubernetes\n- GraphQL"
    assert len(out["triage_flags"]) == 1
    assert out["triage_flags"][0]["kind"] == "no_sponsorship"
    by_skill = {r["skill"]: r for r in out["gap_triage"]}
    assert by_skill["Kubernetes"]["importance"] == "critical"
    assert by_skill["GraphQL"]["evidence_tier"] == "inferred"
    assert by_skill["GraphQL"]["importance"] == "meaningful"

    # _effective_gap_triage preserves importance & evidence_tier across Step 2 re-evaluation.
    reeval = _effective_gap_triage({
        "gap_triage": out["gap_triage"],
        "resume_text": "Jane Roe\nPython and Kubernetes.",
        "human_notes": "",
    })
    reeval_by = {r["skill"]: r for r in reeval}
    assert reeval_by["Kubernetes"]["status"] == "rephrasable"
    assert reeval_by["Kubernetes"]["importance"] == "critical"
    assert reeval_by["Kubernetes"]["evidence_tier"] == "stated"
    assert reeval_by["GraphQL"]["evidence_tier"] == "inferred"
    assert reeval_by["GraphQL"]["importance"] == "meaningful"


# ---------------------------------------------------------------------------
# FastAPI boundary & idempotency tests for Step 1 triage_prefs
# ---------------------------------------------------------------------------


class _Step1StrictLLM:
    def invoke(self, messages):
        return AIMessage(content="- Kubernetes [critical|stated]\n- Terraform [preferred|stated]")


@pytest.fixture
def step1_env(monkeypatch, tmp_path):
    monkeypatch.setattr(agent.tracing, "_KNOWN_NAMES", [])
    monkeypatch.setattr(agent.tracing, "_NAME_MASKS", None)
    monkeypatch.setattr(agent.config, "OUTPUT_ROOT", tmp_path / "artifacts")
    monkeypatch.setattr(agent.config, "OUTPUT_UPLOAD_DIR", tmp_path / "uploads")
    import agent.nodes.loader as loader_mod
    monkeypatch.setattr(loader_mod, "OUTPUT_ROOT", tmp_path / "artifacts")
    store = WorkspaceStore(
        profile_db_path=tmp_path / "profile.sqlite3",
        runs_db_path=tmp_path / "runs.sqlite3",
        profile_enabled=True,
        output_root=tmp_path / "artifacts",
        checkpoint_deleter=NullCheckpointDeleter(),
    )
    adapter = FakeProviderAdapter(strict=_Step1StrictLLM())
    with use_workspace_store(store), use_gateway(LLMGateway(adapter=adapter)):
        yield TestClient(server_app.app)


def _parse_sse(text: str) -> list[tuple[str, dict]]:
    events = []
    for block in text.split("\n\n"):
        block = block.strip("\r\n")
        if not block:
            continue
        event, data = None, None
        for line in block.splitlines():
            if line.startswith("event: "):
                event = line[len("event: "):].strip()
            elif line.startswith("data: "):
                data = json.loads(line[len("data: "):])
        if event and data is not None:
            events.append((event, data))
    return events


def test_step1_triage_prefs_validation_flags_and_idempotency(step1_env):
    client = step1_env
    jd = (
        "Platform Engineer at Acme Corp\n"
        "We are unable to sponsor work visas at this time.\n"
        "Required:\n- Kubernetes\nPreferred:\n- Terraform\n"
    )
    resume = "Alex Rivera\nPython developer."

    bad_json = client.post(
        "/api/v1/step1",
        data={"job_description": jd, "resume_text": resume, "triage_prefs": "{bad"},
    )
    assert bad_json.status_code == 422
    assert bad_json.json()["error"]["code"] == "VALIDATION_ERROR"

    bad_remote = client.post(
        "/api/v1/step1",
        data={
            "job_description": jd,
            "resume_text": resume,
            "triage_prefs": json.dumps({"remote_preference": "moon"}),
        },
    )
    assert bad_remote.status_code == 422
    assert bad_remote.json()["error"]["code"] == "VALIDATION_ERROR"

    too_big = client.post(
        "/api/v1/step1",
        data={"job_description": jd, "resume_text": resume, "triage_prefs": "x" * 8193},
    )
    assert too_big.status_code == 413
    assert too_big.json()["error"]["code"] == "PAYLOAD_TOO_LARGE"

    # Error message stays concise without leaking Pydantic internals, and details holds errors.
    bad_err = bad_remote.json()["error"]
    assert "pydantic.dev" not in bad_err["message"]
    assert "TriagePreferencesModel" not in bad_err["message"]
    assert "input_value" not in bad_err["message"]
    assert isinstance(bad_err.get("details"), list) and len(bad_err["details"]) >= 1

    # Valid payload around ~5000 chars (within 30x60 countries / 50x80 blacklist) succeeds.
    big_valid = {
        "authorized_countries": [f"Country {i:02d} " + ("x" * 40) for i in range(25)],
        "company_blacklist": [f"Company {i:02d} " + ("x" * 60) for i in range(50)],
    }
    raw_big_valid = json.dumps(big_valid)
    assert 4096 < len(raw_big_valid) <= 8192
    r_big_valid = client.post(
        "/api/v1/step1",
        data={"job_description": jd, "resume_text": resume, "triage_prefs": raw_big_valid},
    )
    assert r_big_valid.status_code == 200

    # Legacy omitted triage_prefs and explicit defaults share the same idempotency hash.
    r1 = client.post(
        "/api/v1/step1",
        data={"job_description": jd, "resume_text": resume},
        headers={"Idempotency-Key": "triage-idem-1"},
    )
    assert r1.status_code == 200
    done1 = _parse_sse(r1.text)[-1][1]
    assert done1["triage_flags"] == []
    assert done1["gap_triage"][0]["importance"] == "critical"
    assert done1["gap_triage"][0]["evidence_tier"] == "stated"

    r_replay = client.post(
        "/api/v1/step1",
        data={
            "job_description": jd,
            "resume_text": resume,
            "triage_prefs": json.dumps({
                "authorized_countries": [],
                "needs_sponsorship": False,
                "remote_preference": "any",
                "company_blacklist": [],
            }),
        },
        headers={"Idempotency-Key": "triage-idem-1"},
    )
    assert r_replay.status_code == 200
    assert r_replay.headers.get("Idempotency-Replayed") == "true"

    r_mismatch = client.post(
        "/api/v1/step1",
        data={
            "job_description": jd,
            "resume_text": resume,
            "triage_prefs": json.dumps({"needs_sponsorship": True}),
        },
        headers={"Idempotency-Key": "triage-idem-1"},
    )
    assert r_mismatch.status_code == 422
    assert r_mismatch.json()["error"]["code"] == "IDEMPOTENCY_KEY_REUSED"

    # Active preferences return advisory flags without blocking Step 1.
    r_flagged = client.post(
        "/api/v1/step1",
        data={
            "job_description": jd,
            "resume_text": resume,
            "triage_prefs": json.dumps({
                "needs_sponsorship": True,
                "company_blacklist": ["Acme Corp"],
            }),
        },
    )
    assert r_flagged.status_code == 200
    done_flagged = _parse_sse(r_flagged.text)[-1][1]
    kinds = {f["kind"] for f in done_flagged["triage_flags"]}
    assert kinds == {"no_sponsorship", "blacklist_match"}

    # Re-running Step 1 on the SAME session after clearing triage_prefs clears stale flags.
    same_session = done_flagged["session"]
    r_cleared = client.post(
        "/api/v1/step1",
        data={"job_description": jd, "resume_text": resume, "session": same_session},
    )
    assert r_cleared.status_code == 200
    done_cleared = _parse_sse(r_cleared.text)[-1][1]
    assert done_cleared["triage_flags"] == []


def test_triage_avoids_ambiguous_two_letter_false_positives():
    us_prefs = {"authorized_countries": ["US"]}
    assert evaluate_triage_flags("Location: San Francisco, CA", us_prefs) == []
    assert evaluate_triage_flags("Location: Wilmington, DE", us_prefs) == []

    de_prefs = {"authorized_countries": ["Germany"]}
    assert evaluate_triage_flags("Location: Berlin - join us", de_prefs) == []
    assert evaluate_triage_flags(
        "Location: Remote - IT Support\nMust be authorized to work in Germany where it operates.",
        de_prefs,
    ) == []

    ca_flags = evaluate_triage_flags("Must reside in Canada", us_prefs)
    assert [f["kind"] for f in ca_flags] == ["geo_mismatch"]
    us_flags = evaluate_triage_flags("Must reside in the US\nLocation: Remote (US)", de_prefs)
    assert [f["kind"] for f in us_flags] == ["geo_mismatch"]


def test_triage_supports_all_eu_countries_and_unknown_names():
    assert evaluate_triage_flags(
        "Must reside in Portugal",
        {"authorized_countries": ["Portugal"]},
    ) == []
    assert evaluate_triage_flags(
        "Must reside in Portugal",
        {"authorized_countries": ["EU"]},
    ) == []
    pt_de = evaluate_triage_flags(
        "Must reside in Germany",
        {"authorized_countries": ["Portugal"]},
    )
    assert [f["kind"] for f in pt_de] == ["geo_mismatch"]
    nz_us = evaluate_triage_flags(
        "Must reside in the United States",
        {"authorized_countries": ["New Zealand"]},
    )
    assert [f["kind"] for f in nz_us] == ["geo_mismatch"]


def test_triage_clip_quote_preserves_match_on_long_paragraphs():
    long_line = (
        ("Introductory background about our distributed systems platform and hiring process. " * 4)
        + "We are unable to sponsor work visas at this time."
    )
    assert len(long_line) > 240
    flags = evaluate_triage_flags(long_line, {"needs_sponsorship": True})
    assert len(flags) == 1
    assert len(flags[0]["quote"]) <= 240
    assert "unable to sponsor work visas" in flags[0]["quote"]


def test_triage_emits_both_country_and_remote_flags_on_same_line():
    flags = evaluate_triage_flags(
        "Location: Austin, United States (on-site role)",
        {"authorized_countries": ["Germany"], "remote_preference": "remote_only"},
    )
    assert len(flags) == 2
    assert {f["kind"] for f in flags} == {"geo_mismatch"}
    details = " ".join(f["detail"] for f in flags).lower()
    assert "authorized countries" in details
    assert "remote-only" in details
