"""Tests for Follow-up Item 6:
- Treat any tool_use_failed as a refusal: retry once on primary, then fall back to llm_fast
- Compute composite score from ATS alone with a label when review_failed is True
- Exclude failed reviews from best-of comparisons
- Add review_failed + score_label to result payload and SSE warnings
- Render 'Review unavailable' instead of 0% in ScoreGauge
"""
from pathlib import Path
from langchain_core.messages import AIMessage


def _generic_tool_use_failed_exc():
    """Groq tool_use_failed error on 08_sparse_bullets x jd_mid_mlops_agent:
    code='tool_use_failed' WITHOUT 'Tool choice is required' and empty failed_generation."""
    err = {
        "message": "Failed to call a function. Please adjust your prompt. See 'failed_generation' for more details.",
        "type": "invalid_request_error",
        "code": "tool_use_failed",
        "failed_generation": "",
    }

    class _GroqBadRequest(Exception):
        pass

    exc = _GroqBadRequest(f"Error code: 400 - {{'error': {err!r}}}")
    exc.body = {"error": err}
    return exc


def test_any_tool_use_failed_treated_as_refusal_retries_once_then_falls_back_to_llm_fast(monkeypatch):
    import sys
    repo = Path(__file__).resolve().parents[1]
    sys.path.insert(0, str(repo / "scripts"))
    from corpus_data import SYNTHETIC_RESUMES, TECH_JDS
    from agent.llm_gateway import FakeProviderAdapter, LLMGateway, _is_schema_refused, use_gateway
    from agent.nodes.reviewer import reviewer_node

    exc = _generic_tool_use_failed_exc()
    assert _is_schema_refused(exc) is True

    events: list[str] = []

    class Primary120B:
        model_name = "openai/gpt-oss-120b"

        def with_structured_output(self, schema):
            class _S:
                def invoke(self, _msgs):
                    events.append("primary_tool")
                    raise _generic_tool_use_failed_exc()
            return _S()

        def invoke(self, _msgs):
            events.append("primary_prompt_retry")
            raise _generic_tool_use_failed_exc()

    class Fast20B:
        model_name = "openai/gpt-oss-20b"

        def invoke(self, _msgs):
            events.append("fast_fallback")
            return AIMessage(
                content='{"score": 42, "feedback": "Add quantified outcomes to the two sparse bullets.", "sections": ["Experience"]}'
            )

    with use_gateway(LLMGateway(adapter=FakeProviderAdapter(reviewer=Primary120B(), fast=Fast20B()))):
        out = reviewer_node({
            "resume_text": SYNTHETIC_RESUMES["08_sparse_bullets"],
            "optimized_resume": SYNTHETIC_RESUMES["08_sparse_bullets"],
            "job_text": TECH_JDS["jd_mid_mlops_agent"],
            "human_notes": "",
            "declined_requests": [],
            "guardrail_warnings": [],
            "scrub_removals": [],
        })
    assert events == ["primary_tool", "primary_prompt_retry", "fast_fallback"]
    assert out["review_failed"] is False
    assert out["reviewer_model"] == "openai/gpt-oss-20b"
    assert out["reviewer_method"] == "json_schema_fallback"
    assert out["reviewer_fallback_used"] is True
    assert out["llm_quality_score"] == 42


def test_review_failed_ats_only_composite_score_label_payload_and_sse_warning(monkeypatch):
    from agent.nodes import ats_check as ats_mod
    from server import runners

    monkeypatch.setattr(ats_mod, "_semantic_verify_missing", lambda *_a, **_kw: set())

    state = {
        "job_text": "Requirements:\n- Python, SQL, Docker, Kubernetes\n",
        "resume_text": "# Hannah Kim\n## Skills\nPython, SQL\n",
        "optimized_resume": "# Hannah Kim\n## Skills\nPython, SQL\n",
        "human_notes": "",
        "llm_quality_score": 0,
        "review_failed": True,
        "iteration": 1,
    }
    ats_out = ats_mod.ats_check_node(state)
    # Composite must be ATS% alone (50), NOT 0.6 * 50 + 0.4 * 0 = 30
    assert ats_out["score"] == round(ats_out["ats_percentage"])
    assert ats_out["score"] > round(0.6 * ats_out["ats_percentage"])
    assert "ATS-only" in ats_out["score_label"]

    merged_state = {**state, **ats_out}
    payload = runners._extract_results(merged_state)
    assert payload["review_failed"] is True
    assert "ATS-only" in payload["score_label"]

    warnings = runners._collect_step2_warnings(merged_state)
    assert any("Review unavailable" in w["message"] for w in warnings), f"Got {warnings}"


def test_review_failed_excluded_from_best_of_comparisons(monkeypatch):
    from agent.nodes import ats_check as ats_mod

    monkeypatch.setattr(ats_mod, "_semantic_verify_missing", lambda *_a, **_kw: set())

    jd = "Requirements:\n- Python, SQL, Docker, Kubernetes\n"
    draft1 = "# Hannah Kim\n## Skills\nPython, SQL\n"
    draft2 = "# Hannah Kim\n## Skills\nPython, SQL, Docker\n"

    # Pass 1: reviewed Draft #1 (ATS 50%, quality 80 -> composite 62)
    s1 = {
        "job_text": jd,
        "resume_text": draft2,
        "optimized_resume": draft1,
        "human_notes": "",
        "llm_quality_score": 80,
        "review_failed": False,
        "reviewer_model": "openai/gpt-oss-120b",
        "reviewer_method": "direct",
        "reviewer_fallback_used": False,
        "iteration": 1,
    }
    out1 = ats_mod.ats_check_node(s1)
    assert out1["review_failed"] is False

    # Pass 2: Draft #2 has higher ATS (75%), BUT review_failed=True -> must be excluded from best-of!
    s2 = {
        **s1,
        **out1,
        "optimized_resume": draft2,
        "llm_quality_score": 0,
        "review_failed": True,
        "reviewer_model": "",
        "reviewer_method": "failed",
        "iteration": 2,
    }
    out2 = ats_mod.ats_check_node(s2)
    assert out2["optimized_resume"] == draft1
    assert out2["review_failed"] is False
    assert out2["score"] == out1["score"]
    assert out2["llm_quality_score"] == 80
    assert "review_failed" in out2["best_of_decision"] or "unreviewed" in out2["best_of_decision"]

    # Reverse case: Draft #1 had review_failed=True, Draft #2 has a valid review -> Draft #2 wins
    s1_failed = {**s1, "llm_quality_score": 0, "review_failed": True}
    out1_failed = ats_mod.ats_check_node(s1_failed)
    assert out1_failed["review_failed"] is True

    s2_ok = {
        **s1_failed,
        **out1_failed,
        "optimized_resume": draft1,
        "llm_quality_score": 65,
        "review_failed": False,
        "reviewer_model": "openai/gpt-oss-120b",
        "reviewer_method": "direct",
        "iteration": 2,
    }
    out2_ok = ats_mod.ats_check_node(s2_ok)
    assert out2_ok["review_failed"] is False
    assert out2_ok["llm_quality_score"] == 65
    assert out2_ok["score_label"] == ""


def test_score_gauge_renders_review_unavailable_instead_of_zero_percent():
    repo = Path(__file__).resolve().parents[1]
    gauge_src = (repo / "frontend" / "src" / "components" / "ScoreGauge.tsx").read_text(encoding="utf-8")
    dash_src = (repo / "frontend" / "src" / "components" / "ResultsDashboard.tsx").read_text(encoding="utf-8")
    assert "Review unavailable" in gauge_src
    assert "reviewFailed" in gauge_src
    assert "review_failed" in dash_src
