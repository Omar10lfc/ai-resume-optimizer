"""Deterministic unevidenced-tool guard - reviewer half (run 4afa44cb)."""
import copy

import agent
from agent.tool_claims import (build_denied_tools, matching_tools,
                               remove_sentences_naming_tools,
                               sanitize_feedback)

JD = ("We're hiring an AI Automation Intern. You'll work with the FortyGuard "
      "Temperature MCP, build demos using Claude Code, Cursor, and Codex, and "
      "use n8n-style automations and REST APIs.")
RESUME = ("Alex Candidate\nAI/ML Engineer | alex@example.com\n\n"
          "## Experience\n- Built Python and FastAPI services\n"
          "- Deployed multi-agent workflows on AWS\n")
DECLINED = ["Experience with n8n",
            "Hands-on work using Claude Code, Cursor, or Codex",
            "Direct experience with MCP servers"]


def test_case_insensitive_word_boundary_variants():
    assert matching_tools("n8n-style, n8n like, n8n's automation") == {"n8n"}
    assert matching_tools("N8N workflows") == {"n8n"}
    assert matching_tools("temperature-MCP automation") == {"MCP"}
    assert matching_tools("model context protocol servers") == {"MCP"}
    # A tool name must not match inside a longer word.
    assert matching_tools("n8nish toolset") == set()


def test_multiword_names_are_units():
    found = matching_tools("Claude-Code, Cursor and Codex-based demos")
    assert found == {"Claude Code", "Cursor", "Codex"}
    assert matching_tools("langchain and langgraph agents") == {
        "LangChain", "LangGraph"}


def test_ambiguous_words_need_non_initial_capital_or_explicit_form():
    assert matching_tools("make a plan for the team") == set()
    assert matching_tools("database cursor implementation") == set()
    assert matching_tools("Make a plan.") == set()
    assert matching_tools("We integrated Make.com and a Cursor-based workflow") == {
        "Make", "Cursor"}


def test_evidenced_tool_is_never_denied():
    denied = build_denied_tools(
        "Experience with n8n and Claude Code.",
        declined_requests=DECLINED, job_text=JD)
    assert "n8n" not in denied
    assert "Claude Code" not in denied
    assert "MCP" in denied  # named by the posting, absent from the evidence


def test_denied_terms_come_from_declined_posting_and_vocabulary():
    denied = build_denied_tools(RESUME, declined_requests=DECLINED,
                                job_text=JD)
    assert {"n8n", "Claude Code", "Cursor", "Codex", "MCP"} <= denied
    assert "Python" not in denied  # not a tool in the maintained vocabulary


def test_sentence_removal_keeps_other_sentences_and_paragraphs():
    text = ("Use strong action verbs throughout.\n\n"
            "Link automation work to n8n-like platforms and Claude Code demos. "
            "Keep every true metric in the bullets.")
    cleaned, removals = remove_sentences_naming_tools(
        text, {"n8n", "Claude Code"}, stage="reviewer feedback")
    assert cleaned == ("Use strong action verbs throughout.\n\n"
                       "Keep every true metric in the bullets.")
    assert len(removals) == 1
    assert set(removals[0].terms) == {"Claude Code", "n8n"}
    assert "reviewer feedback" in removals[0].warning
    assert "n8n" in removals[0].warning


def test_sanitize_feedback_never_repeats_denied_term():
    cleaned, removals = sanitize_feedback(
        "Link your existing automation work to workflow orchestration "
        "and n8n-like platforms.", {"n8n"}, stage="reviewer feedback")
    assert "n8n" not in cleaned.lower()
    assert len(removals) == 1
    assert "n8n" in removals[0].warning  # logged, never fed back to the polisher


BAD_FEEDBACK = (
    "Strengthen the summary and project descriptions by explicitly linking "
    "your existing automation work to workflow orchestration and n8n-like "
    "platforms, using the same action-verb style as your quantified bullets.")


def test_reviewer_node_sanitizes_feedback_and_logs_warning(monkeypatch):
    class CapturingReviewer:
        def with_structured_output(self, schema):
            class Structured:
                def invoke(self, messages):
                    return agent.ReviewOutput(
                        score=85, feedback=BAD_FEEDBACK,
                        sections=["Professional Summary", "Projects"])
            return Structured()

    from agent.llm_gateway import FakeProviderAdapter, LLMGateway, use_gateway
    from agent.nodes.reviewer import reviewer_node

    state = {
        "optimized_resume": "# Alex Candidate\n## Projects\n- Built agents\n",
        "resume_text": RESUME,
        "job_text": JD,
        "declined_requests": list(DECLINED),
        "human_notes": "",
    }
    snapshot = copy.deepcopy(state)
    with use_gateway(LLMGateway(adapter=FakeProviderAdapter(strict=CapturingReviewer()))):
        out = reviewer_node(state)
        assert reviewer_node(state)["feedback"] == out["feedback"]
    assert state == snapshot  # no mutation
    assert "n8n" not in out["feedback"].lower()
    assert "n8n-like" not in out["feedback"].lower()
    assert out["llm_quality_score"] == 85
    assert any("reviewer feedback" in w and "n8n" in w
               for w in out["guardrail_warnings"])
    assert any("n8n" in w for w in out["scrub_removals"])


def test_reviewer_keeps_feedback_when_tool_is_evidenced():
    class CapturingReviewer:
        def with_structured_output(self, schema):
            class Structured:
                def invoke(self, messages):
                    return agent.ReviewOutput(score=80, feedback=BAD_FEEDBACK,
                                              sections=[])
            return Structured()

    from agent.llm_gateway import FakeProviderAdapter, LLMGateway, use_gateway
    from agent.nodes.reviewer import reviewer_node
    state = {
        "optimized_resume": "# Alex Candidate\n## Projects\n- Built agents\n",
        "resume_text": RESUME + "\n- Used n8n for internal automations\n",
        "job_text": JD,
        "declined_requests": DECLINED,
        "human_notes": "",
    }
    with use_gateway(LLMGateway(adapter=FakeProviderAdapter(strict=CapturingReviewer()))):
        out = reviewer_node(state)
    assert out["feedback"] == BAD_FEEDBACK
    assert out["guardrail_warnings"] == []


# ---------------------------------------------------------------------------
# Cover-letter half (commit 2): the same deny set removes whole sentences
# from the generated letter before it ships.
# ---------------------------------------------------------------------------

LETTER = (
    "Dear Hiring Manager,\n\n"
    "Your team builds temperature data agents. I cut support time by 32% and "
    "deployed multi-agent workflows on AWS. This work showcases exactly the "
    "kind of n8n-style automation that will streamline internal processes at "
    "FortyGuard. In my Fil-RAG-Goal project I improved retrieval from 0.64 to "
    "0.86. These are core requirements for creating Claude-Code, Cursor, and "
    "Codex-based demos that interact with your temperature APIs.\n\n"
    "I also built a CP-SAT solver. This aligns directly with the "
    "temperature-MCP automation you are developing. I look forward to "
    "discussing how my background can accelerate the development of your "
    "MCP demos.\n\n"
    "Sincerely,\nAlex"
)


def _fake_letter_gw(text):
    from langchain_core.messages import AIMessage
    from agent.llm_gateway import FakeProviderAdapter, LLMGateway, use_gateway

    class FakeFast:
        def invoke(self, messages):
            return AIMessage(content=text)

    return use_gateway(LLMGateway(adapter=FakeProviderAdapter(fast=FakeFast())))


def test_cover_letter_removes_tool_sentences_and_keeps_paragraphs():
    from agent.nodes.cover_letter import cover_letter_node

    state = {
        "optimized_resume": "# Alex Candidate\n## Experience\n- Built agents\n",
        "resume_text": RESUME + "\n- Cut support time by 32%\n",
        "human_notes": "",
        "job_text": JD,
        "declined_requests": list(DECLINED),
        "guardrail_warnings": [],
    }
    snapshot = __import__("copy").deepcopy(state)
    with _fake_letter_gw(LETTER):
        out = cover_letter_node(state)
        assert cover_letter_node(state)["cover_letter"] == out["cover_letter"]
    assert state == snapshot
    letter = out["cover_letter"]
    assert "n8n" not in letter.lower()
    assert "Claude" not in letter and "Cursor" not in letter
    assert "Codex" not in letter and "MCP" not in letter
    assert "cut support time by 32%" in letter  # evidenced content stays
    assert "Dear Hiring Manager," in letter and "Sincerely," in letter
    assert len([p for p in letter.split("\n\n") if p.strip()]) == 4
    assert "  " not in letter
    removed = out["cover_letter_unevidenced_tools"]
    assert {"n8n", "Claude Code", "Cursor", "Codex", "MCP"} <= set(removed)
    assert all(any(t in w for t in removed)
               for w in out["guardrail_warnings"])
    assert all("cover letter" in w for w in out["guardrail_warnings"])
    assert out["prompt_versions"]["cover-letter"].startswith("cover-letter@")


def test_cover_letter_keeps_evidenced_tool_claim():
    from agent.nodes.cover_letter import cover_letter_node

    state = {
        "optimized_resume": "# Alex Candidate\n## Experience\n- Built agents\n",
        "resume_text": RESUME + "\n- Used n8n for internal automations\n",
        "human_notes": "",
        "job_text": JD,
        "declined_requests": DECLINED,
        "guardrail_warnings": [],
    }
    with _fake_letter_gw(LETTER):
        out = cover_letter_node(state)
    assert "n8n-style automation" in out["cover_letter"]
    assert "n8n" not in out["cover_letter_unevidenced_tools"]
    assert "Cursor" in out["cover_letter_unevidenced_tools"]


def test_cleaned_cover_letter_stays_one_page(tmp_path):
    from agent.fallback_pdf import _html_to_pdf
    from agent.nodes.cover_letter import cover_letter_node
    from pypdf import PdfReader

    with _fake_letter_gw(LETTER):
        letter = cover_letter_node({
            "optimized_resume": "# Alex Candidate\n## Experience\n- Built agents\n",
            "resume_text": RESUME, "human_notes": "", "job_text": JD,
            "declined_requests": DECLINED, "guardrail_warnings": [],
        })["cover_letter"]
    path = _html_to_pdf(letter, "Cover_Letter.pdf", "Cover Letter", tmp_path)
    assert path
    assert len(PdfReader(path).pages) == 1


def test_gap_triage_conservative_defaults_needs_user_input():
    """Step 5 conservative gap triage: rephrasable ONLY when concrete evidence exists."""
    from agent.tool_claims import classify_gap_triage

    gaps = "- Kubernetes\n- Python async web services\n- n8n workflow automation\n"
    resume = "Built Python async web services and FastAPI endpoints."
    triage = classify_gap_triage(gaps, resume, human_notes="")
    by_skill = {g["skill"]: g for g in triage}
    assert by_skill["Kubernetes"]["status"] == "needs_user_input"
    assert by_skill["n8n workflow automation"]["status"] == "needs_user_input"
    assert by_skill["Python async web services"]["status"] == "rephrasable"

    # Once user adds explicit human_notes for Kubernetes, it flips to rephrasable.
    triage_with_note = classify_gap_triage(gaps, resume, human_notes="Deployed services on Kubernetes.")
    assert {g["skill"]: g for g in triage_with_note}["Kubernetes"]["status"] == "rephrasable"


def test_bare_zero_percent_filtered_in_metric_checks():
    """Bare '0%' never fires a false-positive dropped or unevidenced metric warning."""
    from agent.resume_integrity import find_dropped_source_metrics, find_unevidenced_metric_claims

    src = "- Implemented Redis streams reducing dropped tasks to 0%."
    rewritten = "- Implemented Redis streams eliminating dropped tasks."
    assert find_dropped_source_metrics(rewritten, src) == []
    assert find_unevidenced_metric_claims("Achieved 0% unplanned downtime.", "Zero unplanned downtime.") == []


def test_cover_letter_upfront_denied_prompt_and_paragraph_repair():
    """Cover letter prompt injects denied tools upfront; leaks trigger repair & telemetry."""
    from langchain_core.messages import AIMessage
    from agent.llm_gateway import FakeProviderAdapter, LLMGateway, use_gateway
    from agent.nodes.cover_letter import cover_letter_node

    prompts_seen = []

    class CapturingFast:
        def invoke(self, messages):
            p = messages[-1].content
            prompts_seen.append(p)
            if len(prompts_seen) == 1:
                return AIMessage(
                    content=(
                        "Dear Hiring Manager,\n\n"
                        "Built internal automation tooling. "
                        "Used Cursor workflows for internal tooling. "
                        "Also built n8n orchestrators everywhere.\n\n"
                        "Cut support time by 32% in Python production services.\n\n"
                        "Sincerely,\nAlex"
                    )
                )
            return AIMessage(
                content="Engineered Python internal tooling automation that streamlines operations and improves engineering velocity."
            )

    with use_gateway(LLMGateway(adapter=FakeProviderAdapter(fast=CapturingFast()))):
        out = cover_letter_node({
            "optimized_resume": "# Alex\n## Experience\n- Python automation\n",
            "resume_text": RESUME + "\n- Cut support time by 32%\n",
            "human_notes": "",
            "job_text": JD,
            "declined_requests": ["Cursor", "n8n"],
            "guardrail_warnings": [],
        })
    assert "FORBIDDEN / UNEVIDENCED TOOLS" in prompts_seen[0]
    assert "Cursor" in prompts_seen[0]
    assert out["prompt_prevention_failures"][0]["stage"] == "cover_letter"
    assert "Cursor" not in out["cover_letter"]
    assert "n8n" not in out["cover_letter"].lower()
    assert "Engineered Python internal tooling automation" in out["cover_letter"]


def test_cover_letter_normalizes_u202f_and_u2011(tmp_path):
    """Issue 5b: U+202F and U+2011 in generated cover letter text are normalized in text & PDF."""
    import pdfplumber
    from agent.fallback_pdf import _html_to_pdf
    from agent.nodes.cover_letter import cover_letter_node

    letter_with_exotic = (
        "Dear Hiring Manager,\n\n"
        "Delivered hands\u2011on FastAPI pipelines across 12\u202fservices for real\u2011time scoring.\n\n"
        "Sincerely,\nAlex"
    )
    with _fake_letter_gw(letter_with_exotic):
        out = cover_letter_node({
            "optimized_resume": "# Alex\n## Experience\n- Built FastAPI pipelines\n",
            "resume_text": RESUME,
            "human_notes": "",
            "job_text": JD,
            "declined_requests": [],
            "guardrail_warnings": [],
        })
    assert "\u202f" not in out["cover_letter"]
    assert "\u2011" not in out["cover_letter"]
    assert "hands-on" in out["cover_letter"]
    assert "12 services" in out["cover_letter"]
    assert "real-time" in out["cover_letter"]

    # Also verify direct _html_to_pdf defense-in-depth strips U+202F and U+2011.
    pdf_path = _html_to_pdf(letter_with_exotic, "Cover_Letter.pdf", "Cover Letter", tmp_path)
    with pdfplumber.open(pdf_path) as pdf:
        pdf_text = "\n".join(page.extract_text() or "" for page in pdf.pages)
    assert "\u202f" not in pdf_text
    assert "\u2011" not in pdf_text
    assert "hands-on" in pdf_text
    assert "real-time" in pdf_text
