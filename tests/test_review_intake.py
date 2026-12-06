"""Tests for the Candidate 2 deep review-intake module and structured seam."""

import json
import os
import subprocess
import sys
from pathlib import Path

import pytest

os.environ["LANGCHAIN_TRACING_V2"] = "false"
os.environ.setdefault("GROQ_API_KEY", "gsk_test_dummy_key_for_tests")

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from fastapi.testclient import TestClient  # noqa: E402
from langchain_core.messages import AIMessage  # noqa: E402

import agent  # noqa: E402
import agent.ats_assessment  # noqa: E402
import agent.config  # noqa: E402
from agent.llm_gateway import FakeProviderAdapter, LLMGateway, use_gateway  # noqa: E402
import agent.review_intake as review_intake  # noqa: E402
import agent.tool_claims as tool_claims  # noqa: E402
import agent.tracing  # noqa: E402
import server.app as server_app  # noqa: E402

JD = "Python engineer with Docker, n8n, MCP servers, and distributed systems experience."
RESUME_TEXT = "Jane Roe\nPython developer with cloud exposure."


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


class _FakeStrictLLM:
    def invoke(self, messages):
        return AIMessage(
            content=(
                "- Experience with n8n\n"
                "- Direct experience working with MCP servers\n"
                "- Docker\n"
                "- Distributed systems"
            )
        )

    def with_structured_output(self, schema):
        class Structured:
            def invoke(self, messages):
                return agent.ReviewOutput(score=85, feedback="Add metrics to bullets.")

        return Structured()


class _FakeCreativeLLM:
    def invoke(self, messages):
        return AIMessage(content="## Skills\nPython, Docker\n## Experience\nBuilt ML pipelines.")

    def with_structured_output(self, schema):
        outer = self

        class Structured:
            def invoke(self, messages):
                prompt = messages[-1].content
                markdown = outer.invoke(messages).content
                return agent.improver_output_from_markdown(
                    markdown, whole_document='[id="Resume"]' in prompt
                )

        return Structured()


class _FakeFastLLM:
    def invoke(self, messages):
        prompt = messages[-1].content
        if "Cover Letter" in prompt:
            content = "Dear Hiring Team,\nI am excited to apply.\nSincerely, Candidate"
        else:
            content = "1. Sample question?\n\n## Preparation Tips\n- Tip one\n- Tip two"
        return AIMessage(content=content)

    def with_structured_output(self, schema):
        class Structured:
            def invoke(self, messages):
                return agent.SemanticReview(verdicts=[])

        return Structured()


@pytest.fixture
def fake_llms(monkeypatch):
    monkeypatch.setattr(agent.tracing, "_KNOWN_NAMES", [])
    monkeypatch.setattr(agent.tracing, "_NAME_MASKS", None)
    adapter = FakeProviderAdapter(
        strict=_FakeStrictLLM(),
        creative=_FakeCreativeLLM(),
        fast=_FakeFastLLM(),
    )
    with use_gateway(LLMGateway(adapter=adapter)):
        yield adapter


@pytest.fixture
def client():
    return TestClient(server_app.app)


def test_review_intake_loads_without_heavy_or_server_imports():
    """In-process isolation: importing agent.review_intake loads no server or LLM stack."""
    proc = subprocess.run(
        [
            sys.executable,
            "-c",
            (
                "import sys, agent.review_intake; "
                "heavy = [m for m in ('server', 'langgraph', 'langchain', "
                "'langchain_core', 'langchain_groq', 'agent.config') if m in sys.modules]; "
                "assert not heavy, f'Unexpected heavy imports: {heavy}'"
            ),
        ],
        cwd=str(Path(__file__).resolve().parents[1]),
        capture_output=True,
        text=True,
        check=True,
    )
    assert proc.returncode == 0


def test_single_source_tool_vocabulary_and_chip_openers():
    """Tool vocabulary derives from tool_claims without drift; CHIP_OPENERS has 1 copy."""
    canonical_lower = {term.lower() for term in tool_claims.ALL_CANONICAL}
    vocab = set(review_intake.CANONICAL_TOOL_VOCAB)
    # Ambiguous bare 'make' is represented explicitly by 'make.com' to avoid false positives.
    expected = (canonical_lower - {"make"}) | {"make.com"}
    missing = expected - vocab
    assert not missing, f"Canonical terms missing from review_intake.CANONICAL_TOOL_VOCAB: {missing}"
    for key_term in ("notion", "n8n", "mcp", "claude code", "cursor", "codex", "cpa", "pmp", "rn license"):
        assert key_term in vocab

    assert agent.ats_assessment.CHIP_OPENERS is review_intake.CHIP_OPENERS


def test_parse_gap_items_grouping_and_cleanup():
    raw = (
        "Missing Skills:\n"
        "- Experience with n8n\n"
        "• Direct\u202fexperience working with MCP servers (FortyGuard)\n"
        "1. Hands\u2011on work with Claude Code\n"
        "- CPA license\n"
        "- PMP certification\n"
        "- Docker\n"
        "- docker\n"
        "- Distributed systems\n"
        "- Client presentations\n"
        "x\n"
    )
    items = review_intake.parse_gap_items(raw)
    by_label = {item["label"]: item["group"] for item in items}

    assert "Missing Skills:" not in by_label
    assert "x" not in by_label
    assert len(items) == 8  # case-insensitive duplicate '- docker' dropped
    assert by_label["Experience with n8n"] == "tool"
    assert by_label["Direct experience working with MCP servers (FortyGuard)"] == "tool"
    assert by_label["Hands-on work with Claude Code"] == "tool"
    assert by_label["CPA license"] == "tool"
    assert by_label["PMP certification"] == "tool"
    assert by_label["Docker"] == "tool"
    assert by_label["Distributed systems"] == "concept"
    assert by_label["Client presentations"] == "general"


def test_classify_note_lines_rules_overrides_and_camelcase_serialization():
    chip_labels = [
        "Experience with n8n (or similar workflow automation platform)",
        "Docker",
        "Direct experience working with MCP servers",
    ]
    free_text = "\n".join([
        "Docker",                                          # 0: bare name -> gap
        "Python",                                          # 1: 1 word -> gap
        "Kubernetes basics",                               # 2: 2 words -> gap
        "- 2 years of Docker",                             # 3: non-first-person gap tool -> gap
        "Déployé des conteneurs Docker en production",     # 4: FR non-first-person naming gap tool -> gap
        "خبرة سنتين في أتمتة n8n",                         # 5: AR non-first-person naming gap tool -> gap
        "I explored MCP servers in a sandbox",             # 6: EN first-person + gap tool -> experience (confirm)
        "J'ai déployé des conteneurs Docker en production",  # 7: FR first-person + gap tool -> experience (confirm)
        "استخدمت n8n في أتمتة سير العمل بالشركة",          # 8: AR first-person + gap tool -> experience (confirm)
        "- 2 years of AWS",                                # 9: noun phrase non-gap -> experience (no confirm)
        "- Déployé des API Python sur AWS",                # 10: FR non-gap -> experience (no confirm)
        "خبرة سنتين في بناء واجهات البرمجة",               # 11: AR non-gap -> experience (no confirm)
    ])

    lines = review_intake.classify_note_lines(free_text, chip_labels)
    assert [line.effective_class for line in lines] == [
        "gap", "gap", "gap", "gap", "gap", "gap",
        "experience", "experience", "experience",
        "experience", "experience", "experience",
    ]
    assert all(lines[i].requires_truth_confirmation for i in (6, 7, 8))
    assert "mcp" in lines[6].matched_gap_tools
    assert "docker" in lines[7].matched_gap_tools
    assert "n8n" in lines[8].matched_gap_tools
    assert all(not lines[i].requires_truth_confirmation for i in (9, 10, 11))

    # Override index 3 ('- 2 years of Docker') -> experience flips requiresTruthConfirmation=True
    overridden = review_intake.classify_note_lines(
        free_text, chip_labels, overrides={3: "experience", 9: "gap"}
    )
    assert overridden[3].effective_class == "experience"
    assert overridden[3].overridden is True
    assert overridden[3].requires_truth_confirmation is True
    assert overridden[9].effective_class == "gap"
    assert overridden[9].overridden is True

    serialized = overridden[3].to_dict()
    assert set(serialized.keys()) == {
        "index",
        "raw",
        "defaultClass",
        "effectiveClass",
        "overridden",
        "matchedGapTools",
        "requiresTruthConfirmation",
    }


def test_resolve_review_intake_fixes_post_run_gap_confirmation_misrouting():
    """Structured ReviewDecisions routes post-run confirmed gap evidence to human_notes."""
    pristine = "- Direct experience working with MCP servers\n- Docker\n"
    decisions = review_intake.ReviewDecisions(
        confirmed_evidence=("Direct experience working with MCP servers: I built an MCP server at work",),
        kept_gaps=("- Direct experience working with MCP servers", "- Docker"),
        declined_gaps=("Terraform", "Airflow"),
    )
    gaps, evidence = review_intake.resolve_review_intake(
        decisions=decisions,
        notes="",
        pristine_missing=pristine,
    )

    assert "Direct experience working with MCP servers: I built an MCP server at work" in evidence
    assert "MCP servers" not in gaps
    assert "- Docker" in gaps
    assert "Do NOT feature: Terraform, Airflow." in gaps


def test_resolve_review_intake_legacy_fallback_and_parse_validation():
    assert review_intake.parse_review_decisions(None) is None
    assert review_intake.parse_review_decisions("   ") is None

    parsed = review_intake.parse_review_decisions(
        json.dumps({
            "confirmedEvidence": ["Built MCP server"],
            "keptGaps": ["- Docker"],
            "declinedGaps": ["Terraform"],
            "rawNotes": "- 2 years of AWS",
        })
    )
    assert parsed is not None
    assert parsed.confirmed_evidence == ("Built MCP server",)
    assert parsed.kept_gaps == ("- Docker",)
    assert parsed.declined_gaps == ("Terraform",)
    assert parsed.raw_notes == "- 2 years of AWS"

    with pytest.raises(ValueError):
        review_intake.parse_review_decisions("{not json")
    with pytest.raises(ValueError):
        review_intake.parse_review_decisions("[1, 2, 3]")

    gaps, evidence = review_intake.resolve_review_intake(
        decisions=None,
        notes="Built FastAPI services.\n- Docker\n",
        pristine_missing="- Docker\n",
    )
    assert gaps == "- Docker"
    assert evidence == "Built FastAPI services."


def test_http_review_classify_endpoint_contract_and_limits(client, monkeypatch):
    resp = client.post(
        "/api/v1/review/classify",
        json={
            "free_text": "Docker\nI used MCP servers in production\n- 2 years of AWS",
            "chip_labels": ["Docker", "Direct experience working with MCP servers"],
            "overrides": {"0": "experience"},
        },
    )
    assert resp.status_code == 200
    data = resp.json()
    assert len(data["lines"]) == 3
    assert data["lines"][0]["defaultClass"] == "gap"
    assert data["lines"][0]["effectiveClass"] == "experience"
    assert data["lines"][0]["overridden"] is True
    assert data["lines"][0]["requiresTruthConfirmation"] is True
    assert data["lines"][1]["requiresTruthConfirmation"] is True
    assert data["lines"][2]["requiresTruthConfirmation"] is False

    # Oversized free_text returns 413
    monkeypatch.setattr(agent.config, "MAX_NOTES_CHARS", 20)
    resp_413 = client.post(
        "/api/v1/review/classify",
        json={"free_text": "x" * 25, "chip_labels": ["Docker"]},
    )
    assert resp_413.status_code == 413

    # Oversized chip_labels returns 400
    resp_400 = client.post(
        "/api/v1/review/classify",
        json={"free_text": "Docker", "chip_labels": [f"skill-{i}" for i in range(201)]},
    )
    assert resp_400.status_code == 400


def test_http_step1_emits_gap_items_and_step2_accepts_review_decisions(client, fake_llms):
    r1 = client.post("/api/v1/step1", data={"job_description": JD, "resume_text": RESUME_TEXT})
    assert r1.status_code == 200
    done_ev = [payload for kind, payload in _parse_sse(r1.text) if kind == "done"][-1]
    session = done_ev["session"]
    assert "gap_items" in done_ev
    labels_to_groups = {item["label"]: item["group"] for item in done_ev["gap_items"]}
    assert labels_to_groups["Experience with n8n"] == "tool"
    assert labels_to_groups["Direct experience working with MCP servers"] == "tool"
    assert labels_to_groups["Docker"] == "tool"
    assert labels_to_groups["Distributed systems"] == "concept"

    # Malformed review_decisions JSON -> 400
    bad_json = client.post(
        "/api/v1/step2",
        data={"job_description": JD, "resume_text": RESUME_TEXT, "session": session, "review_decisions": "{bad"},
    )
    assert bad_json.status_code == 400

    # Oversized review_decisions -> 413
    too_big = client.post(
        "/api/v1/step2",
        data={
            "job_description": JD,
            "resume_text": RESUME_TEXT,
            "session": session,
            "review_decisions": json.dumps({"confirmed_evidence": ["x" * (agent.config.MAX_NOTES_CHARS * 2 + 50)]}),
        },
    )
    assert too_big.status_code == 413

    # Valid structured review_decisions writes confirmed evidence directly to state.human_notes
    confirmed_note = "Direct experience working with MCP servers: Built FortyGuard MCP bridge at work"
    decisions_payload = {
        "confirmed_evidence": [confirmed_note],
        "kept_gaps": ["- Docker"],
        "declined_gaps": ["Experience with n8n"],
    }
    r2 = client.post(
        "/api/v1/step2",
        data={
            "job_description": JD,
            "resume_text": RESUME_TEXT,
            "session": session,
            "notes": f"[confirmed] {confirmed_note}\n- Docker",
            "review_decisions": json.dumps(decisions_payload),
        },
    )
    assert r2.status_code == 200
    events = _parse_sse(r2.text)
    assert events[-1][0] == "result"

    state = agent.agent_app.get_state({"configurable": {"thread_id": session}})
    vals = state.values or {}
    assert confirmed_note in (vals.get("human_notes") or "")
    assert "MCP servers" not in (vals.get("missing_skills") or "")
    assert "- Docker" in (vals.get("missing_skills") or "")
    assert "Do NOT feature: Experience with n8n." in (vals.get("missing_skills") or "")
