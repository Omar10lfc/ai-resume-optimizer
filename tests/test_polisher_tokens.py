"""Tests for per-call polisher prompt, completion, and reasoning token logging
(Follow-up Item 4)."""
import logging
from langchain_core.messages import AIMessage


def test_polisher_logs_prompt_completion_and_reasoning_tokens_per_call(monkeypatch, caplog):
    """Polisher extracts prompt_tokens, completion_tokens, and reasoning_tokens
    per section call, prints them, returns polisher_token_usage in state, and
    stamps polisher_section_tokens into LangSmith run metadata."""
    from agent import llms as agent_llms
    from agent.nodes import polisher as polisher_mod

    captured_meta: dict = {}

    class DummyRunTree:
        def add_metadata(self, d: dict) -> None:
            captured_meta.update(d)

    import langsmith.run_helpers as ls_helpers
    monkeypatch.setattr(ls_helpers, "get_current_run_tree", lambda: DummyRunTree())

    calls = {"n": 0}

    class FakePolisherLLM:
        def invoke(self, _msgs):
            calls["n"] += 1
            if calls["n"] == 1:
                return AIMessage(
                    content="## Professional Summary\nSharp Python & PyTorch engineer cutting latency by 47%.",
                    response_metadata={
                        "token_usage": {
                            "prompt_tokens": 612,
                            "completion_tokens": 418,
                            "completion_tokens_details": {"reasoning_tokens": 370},
                        }
                    },
                )
            return AIMessage(
                content="## Experience\n**ML Engineer** | Lab | 2024 - 2025\n- Built Python services cutting latency by 47%.",
                usage_metadata={
                    "input_tokens": 740,
                    "output_tokens": 195,
                    "total_tokens": 935,
                    "output_token_details": {"reasoning": 120},
                },
            )

    monkeypatch.setattr(agent_llms, "polisher_model", lambda: FakePolisherLLM())

    draft = (
        "# Jane Doe\n"
        "jane@example.com\n\n"
        "## Professional Summary\n"
        "Python engineer.\n\n"
        "## Experience\n"
        "**ML Engineer** | Lab | 2024 - 2025\n"
        "- Built Python services cutting latency by 47%.\n"
    )
    with caplog.at_level(logging.INFO):
        out = polisher_mod.polisher_node({
            "resume_text": draft,
            "optimized_resume": draft,
            "job_text": "Python PyTorch engineer",
            "human_notes": "",
            "missing_skills": "",
            "feedback": "Sharpen summary and experience verbs.",
            "feedback_sections": ["Professional Summary", "Experience"],
            "iteration": 1,
        })

    assert "polisher_token_usage" in out
    assert out["polisher_token_usage"] == {
        "Professional Summary": {
            "prompt_tokens": 612,
            "completion_tokens": 418,
            "reasoning_tokens": 370,
        },
        "Experience": {
            "prompt_tokens": 740,
            "completion_tokens": 195,
            "reasoning_tokens": 120,
        },
    }
    assert captured_meta.get("polisher_section_tokens") == out["polisher_token_usage"]
    printed = caplog.text
    assert "prompt=612" in printed
    assert "completion=418" in printed
    assert "reasoning=370" in printed
