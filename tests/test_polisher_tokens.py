"""Tests for per-call polisher prompt, completion, and reasoning token logging
(Follow-up Item 4)."""
import logging
import threading
from langchain_core.messages import AIMessage


def test_polisher_logs_prompt_completion_and_reasoning_tokens_per_call(monkeypatch, caplog):
    """Polisher extracts prompt_tokens, completion_tokens, and reasoning_tokens
    per section call, prints them, returns polisher_token_usage in state, and
    stamps polisher_section_tokens into LangSmith run metadata."""
    from agent.llm_gateway import FakeProviderAdapter, LLMGateway, use_gateway
    from agent.nodes import polisher as polisher_mod

    captured_meta: dict = {}

    class DummyRunTree:
        def add_metadata(self, d: dict) -> None:
            captured_meta.update(d)

    import langsmith.run_helpers as ls_helpers
    monkeypatch.setattr(ls_helpers, "get_current_run_tree", lambda: DummyRunTree())

    experience_started = threading.Event()
    summary_saw_experience = {"ok": False}

    class FakePolisherLLM:
        def invoke(self, msgs):
            prompt = str(msgs[-1].content)
            if 'Return ONLY "## Professional Summary"' in prompt:
                summary_saw_experience["ok"] = experience_started.wait(timeout=5.0)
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
            if 'Return ONLY "## Experience"' in prompt:
                experience_started.set()
                return AIMessage(
                    content="## Experience\n**ML Engineer** | Lab | 2024 - 2025\n- Built Python services cutting latency by 47%.",
                    usage_metadata={
                        "input_tokens": 740,
                        "output_tokens": 195,
                        "total_tokens": 935,
                        "output_token_details": {"reasoning": 120},
                    },
                )
            raise AssertionError(f"Unexpected polisher target prompt: {prompt[-200:]!r}")

    with use_gateway(LLMGateway(adapter=FakeProviderAdapter(polisher=FakePolisherLLM()))):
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

    assert summary_saw_experience["ok"]
    assert out["polish_sections_targeted"] == ["Professional Summary", "Experience"]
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


def test_polisher_prompt_sends_only_target_section_and_compact_context():
    """Follow-up Item 2: _build_section_prompt sends only the targeted section
    plus compact needed context (matching source section + brief outline of
    other draft sections) rather than dumping both full rest_of_draft and the
    entire 6,000-char original resume."""
    from agent.nodes.polisher import _build_section_prompt

    unrelated_exp_bullet = (
        "- Architected distributed event-streaming pipelines processing 42,000 msgs/sec "
        "across 18 regional clusters with deterministic replay guarantees."
    )
    experience_block = "## Experience\n**Backend Engineer** | Acme Corp | 2022 - 2025\n" + (
        (unrelated_exp_bullet + "\n") * 25
    )
    projects_block = (
        "## Projects\n"
        "**QueryOptimizer** | [GitHub](https://github.com/jane/qo) | 2024\n"
        "- Reduced SQL p99 latency by 63% across 120 endpoints using index-aware plans.\n"
        + ("- Implemented deterministic query AST rewriting passes for Postgres.\n" * 15)
    )
    skills_block = "## Technical Skills\n- **Languages:** Python, Go, SQL\n- **Infra:** Docker, Linux\n"
    full_resume = (
        "# Jane Doe\njane@example.com\n\n"
        "## Professional Summary\nBackend engineer building low-latency Python and SQL systems.\n\n"
        f"{experience_block}\n{projects_block}\n{skills_block}"
    )
    assert len(full_resume) > 4500

    rest_of_draft = f"## Professional Summary\nBackend engineer.\n\n{experience_block}\n{skills_block}"
    prompt = _build_section_prompt(
        state={"resume_text": full_resume, "human_notes": "Used Postgres 16 in production."},
        header_line="## Projects",
        section_body=projects_block.split("\n", 1)[1],
        rest_of_draft=rest_of_draft,
        feedback="Tighten the QueryOptimizer bullets and foreground the 63% latency cut.",
        matched_keywords=["python", "sql", "postgres"],
    )

    # Required safety & parser markers must stay intact
    assert "SURGICAL REVISION" in prompt
    assert "REVISION TARGET (return the full replacement" in prompt
    assert "## Projects" in prompt
    assert "55 words" in prompt
    assert "NEVER transfer or merge one project's metrics" in prompt
    assert "Used Postgres 16 in production." in prompt
    assert "63%" in prompt

    # Non-targeted section prose must NOT be echoed 20+40 times into the prompt
    assert prompt.count(unrelated_exp_bullet) == 0
    assert len(prompt) < 4200, f"Polisher prompt still bloated: {len(prompt)} chars"

