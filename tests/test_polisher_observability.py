"""Tests for Issue 4: polisher ThreadPoolExecutor must propagate contextvars
(so LangSmith spans & TokenUsageTracker callbacks record tokens/children) and
POLISHER_REASONING_EFFORT defaults to 'low' to prevent 60s+ reasoning stalls.
"""
import contextvars
import importlib

from langchain_core.language_models.chat_models import BaseChatModel
from langchain_core.messages import AIMessage
from langchain_core.outputs import ChatGeneration, ChatResult
from langchain_core.runnables import RunnableLambda

import agent.config as cfg
from agent.llm_gateway import (
    FakeProviderAdapter,
    LLMGateway,
    LiveProviderAdapter,
    TokenUsageTracker,
    use_gateway,
)
from agent.nodes import polisher as polisher_mod


_PARENT_SPAN_VAR: contextvars.ContextVar[str | None] = contextvars.ContextVar(
    "test_parent_span_var", default=None
)


class _RecordingChatModel(BaseChatModel):
    """Minimal BaseChatModel capturing parent ContextVars across worker threads."""

    seen_spans: list[str | None] = []

    @property
    def _llm_type(self) -> str:
        return "recording-fake"

    def _generate(self, messages, stop=None, run_manager=None, **kwargs):
        self.seen_spans.append(_PARENT_SPAN_VAR.get())
        prompt_text = str(messages[-1].content)
        if "## Experience" in prompt_text.splitlines():
            content = "## Experience\n**Engineer** | Acme | 2024 -- Present\n- Built faster ETL."
        else:
            content = "## Professional Summary\nSenior Python engineer building reliable pipelines."
        msg = AIMessage(
            content=content,
            usage_metadata={"input_tokens": 100, "output_tokens": 40, "total_tokens": 140},
        )
        return ChatResult(generations=[ChatGeneration(message=msg)])


def test_polisher_threadpool_propagates_contextvars_and_tokens():
    """Multi-section polisher ThreadPoolExecutor must copy contextvars into
    each worker so LangSmith parent spans and TokenUsageTracker propagate."""
    fake = _RecordingChatModel()
    tracker = TokenUsageTracker()
    state = {
        "resume_text": (
            "# Alex Chen\nalex@example.com\n\n"
            "## Professional Summary\nPython engineer.\n\n"
            "## Experience\n**Engineer** | Acme | 2024 -- Present\n- Built ETL.\n"
        ),
        "optimized_resume": (
            "# Alex Chen\nalex@example.com\n\n"
            "## Professional Summary\nPython engineer.\n\n"
            "## Experience\n**Engineer** | Acme | 2024 -- Present\n- Built ETL.\n"
        ),
        "job_text": "## Requirements\n- Python pipelines\n",
        "human_notes": "",
        "missing_skills": "",
        "feedback": "Sharpen summary and quantify ETL throughput.",
        "feedback_sections": ["Professional Summary", "Experience"],
        "iteration": 1,
    }

    with use_gateway(LLMGateway(adapter=FakeProviderAdapter(creative=fake))):
        token = _PARENT_SPAN_VAR.set("parent-trace-xyz")
        try:
            RunnableLambda(polisher_mod.polisher_node).invoke(
                state,
                config={
                    "callbacks": [tracker],
                    "metadata": {"langgraph_node": "polisher"},
                },
            )
        finally:
            _PARENT_SPAN_VAR.reset(token)

    assert len(fake.seen_spans) == 2
    assert fake.seen_spans == ["parent-trace-xyz", "parent-trace-xyz"]
    totals = tracker.totals()
    assert totals["llm_calls"] == 2
    assert totals["total_tokens"] == 280
    tasks = tracker.task_totals()
    assert tasks["polisher"]["llm_calls"] == 2
    assert tasks["polisher"]["total_tokens"] == 280


def test_polisher_reasoning_effort_defaults_to_empty_and_is_env_overridable(monkeypatch):
    """Default POLISHER_REASONING_EFFORT stays '' (A/B showed no gain from 'low')
    and remains env-overridable."""
    monkeypatch.delenv("POLISHER_REASONING_EFFORT", raising=False)
    reloaded = importlib.reload(cfg)
    try:
        assert reloaded.POLISHER_REASONING_EFFORT == ""
        monkeypatch.setenv("POLISHER_REASONING_EFFORT", "low")
        reloaded2 = importlib.reload(cfg)
        assert reloaded2.POLISHER_REASONING_EFFORT == "low"
    finally:
        monkeypatch.delenv("POLISHER_REASONING_EFFORT", raising=False)
        importlib.reload(cfg)


def test_polisher_logs_per_section_timing_to_trace_metadata(monkeypatch):
    """Issue 4B: polisher records per-section elapsed timings in state and active trace metadata."""
    fake = _RecordingChatModel()

    captured_meta: list[dict] = []

    class _FakeRunTree:
        def add_metadata(self, meta: dict) -> None:
            captured_meta.append(dict(meta))

    import langsmith.run_helpers as ls_rh
    monkeypatch.setattr(ls_rh, "get_current_run_tree", lambda: _FakeRunTree())

    state = {
        "resume_text": (
            "# Alex Chen\nalex@example.com\n\n"
            "## Professional Summary\nPython engineer.\n\n"
            "## Experience\n**Engineer** | Acme | 2024 -- Present\n- Built ETL.\n"
        ),
        "optimized_resume": (
            "# Alex Chen\nalex@example.com\n\n"
            "## Professional Summary\nPython engineer.\n\n"
            "## Experience\n**Engineer** | Acme | 2024 -- Present\n- Built ETL.\n"
        ),
        "job_text": "## Requirements\n- Python pipelines\n",
        "human_notes": "",
        "missing_skills": "",
        "feedback": "Sharpen summary and quantify ETL throughput.",
        "feedback_sections": ["Professional Summary", "Experience"],
        "iteration": 1,
    }
    with use_gateway(LLMGateway(adapter=FakeProviderAdapter(creative=fake))):
        out = polisher_mod.polisher_node(state)
    timings = out.get("polisher_timings")
    assert isinstance(timings, dict)
    assert set(timings.keys()) == {"Professional Summary", "Experience"}
    assert all(isinstance(v, float) and v >= 0.0 for v in timings.values())
    assert any("polisher_section_timings_s" in m for m in captured_meta)
    logged = next(m["polisher_section_timings_s"] for m in captured_meta if "polisher_section_timings_s" in m)
    assert set(logged.keys()) == {"Professional Summary", "Experience"}


def test_reviewer_timeout_and_fast_fallback(monkeypatch):
    """Issue 4C: reviewer_model configures shorter timeout; on timeout reviewer_node falls back to llm_fast."""
    from agent.nodes.reviewer import reviewer_node
    from agent.state import ReviewOutput

    monkeypatch.delenv("REVIEWER_TIMEOUT_SECONDS", raising=False)
    default_reloaded = importlib.reload(cfg)
    assert default_reloaded.REVIEWER_TIMEOUT_SECONDS == 60.0

    monkeypatch.setenv("REVIEWER_TIMEOUT_SECONDS", "18")
    reloaded = importlib.reload(cfg)
    try:
        assert reloaded.REVIEWER_TIMEOUT_SECONDS == 18.0
    finally:
        monkeypatch.delenv("REVIEWER_TIMEOUT_SECONDS", raising=False)
        importlib.reload(cfg)
    assert cfg.REVIEWER_TIMEOUT_SECONDS < cfg.LLM_TIMEOUT_SECONDS
    rev_chain = LiveProviderAdapter().get_model("reviewer")
    assert getattr(rev_chain.runnable, "request_timeout", None) == cfg.REVIEWER_TIMEOUT_SECONDS

    strict_calls = []
    fast_calls = []

    class TimedOutStrict:
        def with_structured_output(self, schema):
            class _S:
                def invoke(self, messages):
                    strict_calls.append(len(messages))
                    raise TimeoutError("reviewer primary request timed out after 30s")
            return _S()

    class FastFallback:
        def with_structured_output(self, schema):
            class _S:
                def invoke(self, messages):
                    fast_calls.append(len(messages))
                    return ReviewOutput(
                        score=84,
                        feedback="Tighten quantified outcomes in experience bullets.",
                        sections=["Experience"],
                    )
            return _S()

    with use_gateway(LLMGateway(adapter=FakeProviderAdapter(strict=TimedOutStrict(), fast=FastFallback()))):
        out = reviewer_node({
            "resume_text": "# Alex Chen\n## Experience\n- Built Python APIs.\n",
            "optimized_resume": "# Alex Chen\n## Experience\n- Built Python APIs.\n",
            "job_text": "## Requirements\n- Python APIs\n",
            "human_notes": "",
            "declined_requests": [],
            "guardrail_warnings": [],
            "scrub_removals": [],
        })
    assert len(strict_calls) == 1
    assert len(fast_calls) == 1
    assert out["review_failed"] is False
    assert out["llm_quality_score"] == 84
    assert out["feedback_sections"] == ["Experience"]


def test_reviewer_records_model_in_trace_metadata_and_result_payload(monkeypatch):
    """Item 2: record which model & method produced the reviewer score in trace metadata and payload."""
    from agent.nodes.reviewer import reviewer_node
    from agent.state import ReviewOutput
    import server.runners as runners

    captured_meta: list[dict] = []

    class _FakeRunTree:
        def add_metadata(self, meta: dict) -> None:
            captured_meta.append(dict(meta))

    import langsmith.run_helpers as ls_rh
    monkeypatch.setattr(ls_rh, "get_current_run_tree", lambda: _FakeRunTree())

    class _NamedStrict:
        model_name = "strict-primary-model"

        def with_structured_output(self, schema):
            class _S:
                def invoke(self, messages):
                    raise TimeoutError("timed out after 30s")
            return _S()

    class _NamedFast:
        model_name = "fast-fallback-model"

        def with_structured_output(self, schema):
            class _S:
                def invoke(self, messages):
                    return ReviewOutput(score=81, feedback="Tighten bullets.", sections=["Experience"])
            return _S()

    with use_gateway(LLMGateway(adapter=FakeProviderAdapter(strict=_NamedStrict(), fast=_NamedFast()))):
        out = reviewer_node({
            "resume_text": "# Alex\n## Experience\n- Built APIs.\n",
            "optimized_resume": "# Alex\n## Experience\n- Built APIs.\n",
            "job_text": "## Requirements\n- APIs\n",
            "human_notes": "",
            "declined_requests": [],
            "guardrail_warnings": [],
            "scrub_removals": [],
        })
    assert out["reviewer_model"] == "fast-fallback-model"
    assert out["reviewer_method"] == "fast_fallback"
    assert out["reviewer_fallback_used"] is True
    assert any(m.get("reviewer_model") == "fast-fallback-model" for m in captured_meta)
    assert any(m.get("reviewer_fallback_used") is True for m in captured_meta)

    payload = runners._extract_results({
        "optimized_resume": "# Alex\nPython",
        "score": 81,
        "ats_percentage": 80.0,
        **out,
    })
    assert payload["reviewer_model"] == "fast-fallback-model"
    assert payload["reviewer_method"] == "fast_fallback"
    assert payload["reviewer_fallback_used"] is True


def test_polish_skipped_when_every_remaining_gap_is_needs_user_input():
    """Issue 4D: skip polish when presentation quality passes and every remaining gap requires user input."""
    from agent.ats_assessment import evaluate_polish_gate

    state = {
        "review_failed": False,
        "iteration": 1,
        "feedback": "Highlight workflow orchestration tooling.",
        "ats_percentage": 68.0,
        "llm_quality_score": 82,
        "score": 74,
        "resume_text": "# Alex Chen\n## Experience\n- Built Python FastAPI pipelines.\n",
        "optimized_resume": "# Alex Chen\n## Experience\n- Built Python FastAPI pipelines.\n",
        "human_notes": "",
        "declined_requests": ["n8n", "MCP"],
        "gap_triage": [
            {"skill": "n8n workflow automation", "status": "needs_user_input", "reason": "missing"},
            {"skill": "MCP servers", "status": "needs_user_input", "reason": "missing"},
        ],
        "requirement_matches": [
            {"requirement": "Build internal n8n workflows", "status": "gap", "evidence": [], "missing": ["n8n"]},
            {"requirement": "Develop MCP integrations", "status": "gap", "evidence": [], "missing": ["MCP"]},
        ],
    }
    should_polish, reason = evaluate_polish_gate(state)
    assert should_polish is False
    assert reason.startswith("skipped:")
    assert "needs_user_input" in reason or "require user input" in reason

    # If user confirmed evidence for one gap in human_notes, that gap is now rephrasable -> polish runs.
    state_with_note = {
        **state,
        "human_notes": "Built MCP servers in Python.",
        "declined_requests": ["n8n"],
    }
    should_polish_note, _ = evaluate_polish_gate(state_with_note)
    assert should_polish_note is True

    # If resume presentation quality is below threshold (< 80), polish still runs to improve wording.
    state_low_q = {**state, "llm_quality_score": 72}
    should_polish_low_q, _ = evaluate_polish_gate(state_low_q)
    assert should_polish_low_q is True


def test_reviewer_tool_refusal_retries_primary_120b_before_fast_fallback():
    """Item 6: on Groq tool_use_failed refusal, retry once on the same 120b
    primary model (prompt-schema) before falling back to llm_fast."""
    from langchain_core.messages import AIMessage
    from agent.nodes.reviewer import reviewer_node

    primary_plain_calls = []
    fast_calls = []

    class RefusingPrimary120B:
        model_name = "openai/gpt-oss-120b"

        def with_structured_output(self, schema):
            class _S:
                def invoke(self, messages):
                    raise RuntimeError("Error code: 400 - Tool choice is required, but model did not call a tool")
            return _S()

        def invoke(self, messages):
            primary_plain_calls.append(messages)
            return AIMessage(content='{"score": 86, "feedback": "Tighten verbs.", "sections": ["Experience"]}')

    class NeverCalledFast:
        model_name = "openai/gpt-oss-20b"

        def invoke(self, messages):
            fast_calls.append(messages)
            return AIMessage(content='{"score": 70, "feedback": "Fallback.", "sections": []}')

    adapter = FakeProviderAdapter(strict=RefusingPrimary120B(), fast=NeverCalledFast())
    with use_gateway(LLMGateway(adapter=adapter)):
        out = reviewer_node({
            "resume_text": "# Alex\n## Experience\n- Built Python APIs.\n",
            "optimized_resume": "# Alex\n## Experience\n- Built Python APIs.\n",
            "job_text": "## Requirements\n- Python APIs\n",
            "human_notes": "",
            "declined_requests": [],
            "guardrail_warnings": [],
            "scrub_removals": [],
        })
    assert len(primary_plain_calls) == 1
    assert len(fast_calls) == 0
    assert out["reviewer_model"] == "openai/gpt-oss-120b"
    assert out["reviewer_method"] == "json_schema"
    assert out["reviewer_fallback_used"] is False
    assert out["llm_quality_score"] == 86


def test_reviewer_tool_refusal_falls_back_to_llm_fast_after_primary_retry_fails():
    """If the same-model prompt-schema retry on 120b fails, THEN fall back to llm_fast."""
    from langchain_core.messages import AIMessage
    from agent.nodes.reviewer import reviewer_node

    order = []

    class DoubleFailingPrimary120B:
        model_name = "openai/gpt-oss-120b"

        def with_structured_output(self, schema):
            class _S:
                def invoke(self, messages):
                    order.append("120b_tool")
                    raise RuntimeError("Tool choice is required, but model did not call a tool")
            return _S()

        def invoke(self, messages):
            order.append("120b_plain")
            return AIMessage(content="not valid json and no fraction score")

    class WorkingFast20B:
        model_name = "openai/gpt-oss-20b"

        def invoke(self, messages):
            order.append("20b_plain")
            return AIMessage(content='{"score": 78, "feedback": "Add metrics.", "sections": ["Experience"]}')

    adapter = FakeProviderAdapter(strict=DoubleFailingPrimary120B(), fast=WorkingFast20B())
    with use_gateway(LLMGateway(adapter=adapter)):
        out = reviewer_node({
            "resume_text": "# Alex\n## Experience\n- Built Python APIs.\n",
            "optimized_resume": "# Alex\n## Experience\n- Built Python APIs.\n",
            "job_text": "## Requirements\n- Python APIs\n",
            "human_notes": "",
            "declined_requests": [],
            "guardrail_warnings": [],
            "scrub_removals": [],
        })
    assert order == ["120b_tool", "120b_plain", "20b_plain"]
    assert out["reviewer_model"] == "openai/gpt-oss-20b"
    assert out["reviewer_method"] == "json_schema_fallback"
    assert out["reviewer_fallback_used"] is True
    assert out["llm_quality_score"] == 78

