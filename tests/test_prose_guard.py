"""Tests for prohibited-term prose guard scanner and one-shot node retries."""

from langchain_core.messages import AIMessage

from agent.llm_gateway import FakeProviderAdapter, LLMGateway, use_gateway
from agent.nodes.cover_letter import COVER_LETTER_PROMPT_VERSION, cover_letter_node
from agent.nodes.improver import IMPROVER_PROMPT_VERSION, improver_node
from agent.prose_guard import (
    EM_DASH_LABEL,
    PROHIBITED_TERMS,
    SPACED_EN_DASH_LABEL,
    build_prose_retry_instruction,
    scan_prohibited_terms,
)
from agent.resume_units import ImproverOutput, ImproverSection
from agent.state import _accumulate_list, merge_step2_snapshot, project_result_fields

BASE_RESUME = (
    "# Alex Candidate\n"
    "alex@example.com | github.com/alex\n\n"
    "## Professional Summary\n"
    "Backend engineer building Python services and data pipelines.\n\n"
    "## Experience\n"
    "**Software Engineer** | Acme Corp | 2022-2025\n"
    "- Built FastAPI services cutting p95 latency by 25%.\n"
)

BASE_JOB = (
    "Senior Backend Engineer\n"
    "Build Python and PostgreSQL services with clean REST APIs.\n"
)


def _improver_state(**overrides) -> dict:
    state = {
        "resume_text": BASE_RESUME,
        "optimized_resume": "",
        "job_text": BASE_JOB,
        "missing_skills": "",
        "human_notes": "",
        "feedback": "",
        "iteration": 0,
    }
    state.update(overrides)
    return state


def _cover_state(**overrides) -> dict:
    state = {
        "optimized_resume": BASE_RESUME,
        "resume_text": BASE_RESUME,
        "human_notes": "",
        "job_text": BASE_JOB,
        "declined_requests": [],
        "guardrail_warnings": [],
    }
    state.update(overrides)
    return state


def test_clean_prose_returns_empty_hits():
    clean_resume = (
        "# Alex Candidate\n"
        "## Experience\n"
        "- Built end-to-end Python services across 2024-2026 and 2024\u20132026.\n"
        "- Scaled dynamically routed workers with strong robustness and unleveraged debt cleared.\n"
    )
    clean_letter = (
        "Dear Hiring Manager,\n\n"
        "I built end-to-end FastAPI pipelines between 2024-2026 and cut latency by 25%.\n\n"
        "Sincerely,\nAlex\n"
    )
    assert scan_prohibited_terms(clean_resume) == []
    assert scan_prohibited_terms(clean_letter) == []
    assert scan_prohibited_terms("") == []
    assert scan_prohibited_terms(None) == []


def test_catches_every_prohibited_term_and_dashes():
    assert len(PROHIBITED_TERMS) == 24

    for idx, term in enumerate(PROHIBITED_TERMS):
        variant = term.upper() if idx % 2 == 0 else term.title()
        hits = scan_prohibited_terms(f"Shipped {variant} work in Python.")
        assert hits == [term], f"Failed to catch {term!r} via {variant!r}: {hits}"

    assert scan_prohibited_terms("Built\u2014shipped fast APIs.") == [EM_DASH_LABEL]
    assert scan_prohibited_terms("Built \u2013 shipped fast APIs.") == [SPACED_EN_DASH_LABEL]

    # Left-to-right discovery order with deduplication and whole-word boundary enforcement.
    mixed = (
        "We dynamically improved robustness using unleveraged tools.\n"
        "Then we utilized dynamic tooling \u2014 utilized again, "
        "plus cutting-edge \u2013 and dynamic work, AI-POWERED and leveraged.\n"
    )
    assert scan_prohibited_terms(mixed) == [
        "utilized",
        "dynamic",
        EM_DASH_LABEL,
        "cutting-edge",
        SPACED_EN_DASH_LABEL,
        "AI-powered",
        "leveraged",
    ]


def test_exempts_lines_copied_verbatim_from_user_resume_or_job_text():
    user_resume = (
        "# Alex Candidate\n"
        "- Maintained robust Python services for internal billing\n"
        "- Built an AI-powered search index\n"
    )
    job_text = (
        "Requirements: dynamic SQL optimization and AI-powered tooling\n"
        "Work closely with backend teams.\n"
    )

    output = (
        "- Maintained robust Python services for internal billing\n"
        "Requirements: dynamic SQL optimization and AI-powered tooling\n"
        "- Built a robust workflow engine\n"
        "- Leveraged Redis caching for faster reads\n"
    )
    assert scan_prohibited_terms(output, exempt_texts=[user_resume, job_text]) == [
        "robust",
        "leveraged",
    ]

    # When every offending line matches source verbatim, scanner returns [].
    verbatim_only = (
        "- Maintained robust Python services for internal billing\n"
        "Requirements: dynamic SQL optimization and AI-powered tooling\n"
    )
    assert scan_prohibited_terms(verbatim_only, exempt_texts=[user_resume, job_text, "", None]) == []


def test_improver_and_cover_letter_retry_once_and_keep_better_result():
    # --- Improver: call #1 has banned terms -> call #2 is clean ---
    improver_prompts: list[str] = []
    improver_labels: list[str] = []

    class ScriptedCreative:
        def with_structured_output(self, schema):
            class Structured:
                def invoke(self, messages):
                    improver_prompts.append(str(messages[-1].content))
                    if len(improver_prompts) == 1:
                        return ImproverOutput(
                            sections=[
                                ImproverSection(
                                    id="Experience",
                                    body=(
                                        "**Software Engineer** | Acme Corp | 2022-2025\n"
                                        "- Spearheaded and leveraged FastAPI services cutting p95 latency by 25%."
                                    ),
                                )
                            ]
                        )
                    return ImproverOutput(
                        sections=[
                            ImproverSection(
                                id="Experience",
                                body=(
                                    "**Software Engineer** | Acme Corp | 2022-2025\n"
                                    "- Shipped FastAPI services cutting p95 latency by 25%."
                                ),
                            )
                        ]
                    )

            return Structured()

    gw_imp = LLMGateway(adapter=FakeProviderAdapter(creative=ScriptedCreative()))
    orig_struct = gw_imp.invoke_structured

    def _spy_struct(*args, **kwargs):
        improver_labels.append(kwargs.get("label", ""))
        return orig_struct(*args, **kwargs)

    gw_imp.invoke_structured = _spy_struct  # type: ignore[method-assign]

    with use_gateway(gw_imp):
        imp_out = improver_node(_improver_state())

    assert len(improver_prompts) == 2
    assert improver_labels == ["improver", "improver-prose-retry"]
    assert "spearheaded" in improver_prompts[1].lower()
    assert "leveraged" in improver_prompts[1].lower()
    assert "Shipped FastAPI services" in imp_out["optimized_resume"]
    assert "spearheaded" not in imp_out["optimized_resume"].lower()
    assert "leveraged" not in imp_out["optimized_resume"].lower()
    assert not imp_out.get("prose_guard_hits")
    assert project_result_fields(imp_out)["prose_guard_hits"] == []
    assert imp_out["prompt_versions"]["improver"] == IMPROVER_PROMPT_VERSION

    # --- Cover letter: call #1 has banned terms -> call #2 is clean ---
    cover_prompts: list[str] = []
    cover_labels: list[str] = []

    class ScriptedFast:
        def invoke(self, messages):
            cover_prompts.append(str(messages[-1].content))
            if len(cover_prompts) == 1:
                return AIMessage(
                    content=(
                        "Dear Hiring Manager,\n\n"
                        "I spearheaded and leveraged Python services cutting p95 latency by 25%.\n\n"
                        "Sincerely,\nAlex"
                    )
                )
            return AIMessage(
                content=(
                    "Dear Hiring Manager,\n\n"
                    "I built FastAPI services at Acme Corp that cut p95 latency by 25%.\n\n"
                    "Sincerely,\nAlex"
                )
            )

    gw_cov = LLMGateway(adapter=FakeProviderAdapter(fast=ScriptedFast()))
    orig_text = gw_cov.invoke_text

    def _spy_text(*args, **kwargs):
        cover_labels.append(kwargs.get("label", ""))
        return orig_text(*args, **kwargs)

    gw_cov.invoke_text = _spy_text  # type: ignore[method-assign]

    with use_gateway(gw_cov):
        cov_out = cover_letter_node(_cover_state())

    assert len(cover_prompts) == 2
    assert cover_labels == ["cover-letter", "cover-letter-prose-retry"]
    assert "spearheaded" in cover_prompts[1].lower()
    assert "leveraged" in cover_prompts[1].lower()
    assert "I built FastAPI services" in cov_out["cover_letter"]
    assert "spearheaded" not in cov_out["cover_letter"].lower()
    assert "leveraged" not in cov_out["cover_letter"].lower()
    assert not cov_out.get("prose_guard_hits")
    assert project_result_fields(cov_out)["prose_guard_hits"] == []
    assert cov_out["prompt_versions"]["cover-letter"] == COVER_LETTER_PROMPT_VERSION


def _run_improver_script(responses):
    prompts: list[str] = []
    labels: list[str] = []
    idx = {"n": 0}

    class ScriptedCreative:
        def with_structured_output(self, schema):
            class Structured:
                def invoke(self, messages):
                    prompts.append(str(messages[-1].content))
                    pos = idx["n"]
                    idx["n"] += 1
                    item = responses[min(pos, len(responses) - 1)]
                    if isinstance(item, BaseException):
                        raise item
                    return item

            return Structured()

    gw = LLMGateway(adapter=FakeProviderAdapter(creative=ScriptedCreative()))
    orig_struct = gw.invoke_structured

    def _spy_struct(*args, **kwargs):
        labels.append(kwargs.get("label", ""))
        return orig_struct(*args, **kwargs)

    gw.invoke_structured = _spy_struct  # type: ignore[method-assign]

    with use_gateway(gw):
        out = improver_node(_improver_state())
    return out, prompts, labels


def _run_cover_script(responses):
    prompts: list[str] = []
    labels: list[str] = []
    idx = {"n": 0}

    class ScriptedFast:
        def invoke(self, messages):
            prompts.append(str(messages[-1].content))
            pos = idx["n"]
            idx["n"] += 1
            item = responses[min(pos, len(responses) - 1)]
            if isinstance(item, BaseException):
                raise item
            return AIMessage(content=item)

    gw = LLMGateway(adapter=FakeProviderAdapter(fast=ScriptedFast()))
    orig_text = gw.invoke_text

    def _spy_text(*args, **kwargs):
        labels.append(kwargs.get("label", ""))
        return orig_text(*args, **kwargs)

    gw.invoke_text = _spy_text  # type: ignore[method-assign]

    with use_gateway(gw):
        out = cover_letter_node(_cover_state())
    return out, prompts, labels


def test_second_failure_keeps_better_output_and_records_prose_guard_hits_without_failing():
    # 1) Retry improves (3 hits -> 1 hit): retry wins, max 2 calls, surviving 1 hit recorded
    imp_better, _, imp_labels_better = _run_improver_script([
        ImproverOutput(sections=[ImproverSection(
            id="Experience",
            body="**Software Engineer** | Acme Corp | 2022-2025\n- Spearheaded leveraged synergistic APIs cutting latency by 25%.",
        )]),
        ImproverOutput(sections=[ImproverSection(
            id="Experience",
            body="**Software Engineer** | Acme Corp | 2022-2025\n- Built robust FastAPI services cutting latency by 25%.",
        )]),
    ])
    assert imp_labels_better == ["improver", "improver-prose-retry"]
    assert "Built robust FastAPI services" in imp_better["optimized_resume"]
    assert imp_better["prose_guard_hits"] == [{"stage": "improver", "terms": ["robust"]}]

    cov_better, _, cov_labels_better = _run_cover_script([
        "Dear Hiring Manager,\n\nI spearheaded leveraged and synergistic FastAPI services cutting latency by 25%.\n\nSincerely,\nAlex",
        "Dear Hiring Manager,\n\nI am thrilled to apply with my FastAPI experience cutting latency by 25%.\n\nSincerely,\nAlex",
    ])
    assert cov_labels_better == ["cover-letter", "cover-letter-prose-retry"]
    assert "thrilled" in cov_better["cover_letter"].lower()
    assert cov_better["prose_guard_hits"] == [{"stage": "cover_letter", "terms": ["thrilled"]}]

    # 2) Retry worsens (1 hit -> 3 hits): initial draft wins, max 2 calls, surviving 1 hit recorded
    imp_worse, _, imp_labels_worse = _run_improver_script([
        ImproverOutput(sections=[ImproverSection(
            id="Experience",
            body="**Software Engineer** | Acme Corp | 2022-2025\n- Built dynamic FastAPI services cutting latency by 25%.",
        )]),
        ImproverOutput(sections=[ImproverSection(
            id="Experience",
            body="**Software Engineer** | Acme Corp | 2022-2025\n- Spearheaded leveraged seamless APIs cutting latency by 25%.",
        )]),
    ])
    assert imp_labels_worse == ["improver", "improver-prose-retry"]
    assert "Built dynamic FastAPI services" in imp_worse["optimized_resume"]
    assert "spearheaded" not in imp_worse["optimized_resume"].lower()
    assert imp_worse["prose_guard_hits"] == [{"stage": "improver", "terms": ["dynamic"]}]

    cov_worse, _, cov_labels_worse = _run_cover_script([
        "Dear Hiring Manager,\n\nI built dynamic FastAPI services cutting latency by 25%.\n\nSincerely,\nAlex",
        "Dear Hiring Manager,\n\nI spearheaded leveraged seamless services cutting latency by 25%.\n\nSincerely,\nAlex",
    ])
    assert cov_labels_worse == ["cover-letter", "cover-letter-prose-retry"]
    assert "built dynamic FastAPI services" in cov_worse["cover_letter"]
    assert "spearheaded" not in cov_worse["cover_letter"].lower()
    assert cov_worse["prose_guard_hits"] == [{"stage": "cover_letter", "terms": ["dynamic"]}]

    # 2b) Blank retry output keeps initial draft cleanly
    cov_blank, _, cov_labels_blank = _run_cover_script([
        "Dear Hiring Manager,\n\nI built robust FastAPI services cutting latency by 25%.\n\nSincerely,\nAlex",
        "   \n  ",
    ])
    assert cov_labels_blank == ["cover-letter", "cover-letter-prose-retry"]
    assert "built robust FastAPI services" in cov_blank["cover_letter"]
    assert cov_blank["prose_guard_hits"] == [{"stage": "cover_letter", "terms": ["robust"]}]

    # 3) Retry raises RuntimeError: initial draft survives without failing, hits recorded
    imp_err, _, imp_labels_err = _run_improver_script([
        ImproverOutput(sections=[ImproverSection(
            id="Experience",
            body="**Software Engineer** | Acme Corp | 2022-2025\n- Spearheaded FastAPI services cutting latency by 25%.",
        )]),
        RuntimeError("transient error"),
    ])
    assert imp_labels_err == ["improver", "improver-prose-retry"]
    assert "Spearheaded FastAPI services" in imp_err["optimized_resume"]
    assert imp_err["prose_guard_hits"] == [{"stage": "improver", "terms": ["spearheaded"]}]

    cov_err, _, cov_labels_err = _run_cover_script([
        "Dear Hiring Manager,\n\nI leveraged FastAPI services cutting latency by 25%.\n\nSincerely,\nAlex",
        RuntimeError("transient error"),
    ])
    assert cov_labels_err == ["cover-letter", "cover-letter-prose-retry"]
    assert "leveraged FastAPI services" in cov_err["cover_letter"]
    assert cov_err["prose_guard_hits"] == [{"stage": "cover_letter", "terms": ["leveraged"]}]

    # 3b) Initial improver writer failure (allow_weave=False) skips prose retry & hits
    source_with_banned = BASE_RESUME.replace(
        "- Built FastAPI services", "- Spearheaded FastAPI services"
    )
    init_err_labels: list[str] = []

    class FailingCreative:
        def with_structured_output(self, schema):
            class Structured:
                def invoke(self, messages):
                    raise RuntimeError("writer offline")

            return Structured()

    gw_fail = LLMGateway(adapter=FakeProviderAdapter(creative=FailingCreative()))
    orig_fail_struct = gw_fail.invoke_structured

    def _spy_fail_struct(*args, **kwargs):
        init_err_labels.append(kwargs.get("label", ""))
        return orig_fail_struct(*args, **kwargs)

    gw_fail.invoke_structured = _spy_fail_struct  # type: ignore[method-assign]
    with use_gateway(gw_fail):
        init_err_out = improver_node(_improver_state(resume_text=source_with_banned))
    assert init_err_labels == ["improver"]
    assert "Spearheaded FastAPI services" in init_err_out["optimized_resume"]
    assert not init_err_out.get("prose_guard_hits")

    # 4) Retry instruction itself stays free of banned terms and dashes
    instr = build_prose_retry_instruction(["spearheaded", EM_DASH_LABEL])
    assert "spearheaded" in instr and EM_DASH_LABEL in instr
    assert "\u2014" not in instr and " \u2013 " not in instr

    # 5) State reducer (_accumulate_list), snapshot merge, and project_result_fields preserve merged entries
    accumulated = _accumulate_list(imp_better["prose_guard_hits"], cov_better["prose_guard_hits"])
    assert accumulated == [
        {"stage": "improver", "terms": ["robust"]},
        {"stage": "cover_letter", "terms": ["thrilled"]},
    ]
    merged = merge_step2_snapshot(
        {"optimized_resume": imp_better["optimized_resume"], "prose_guard_hits": imp_better["prose_guard_hits"]},
        {"prose_guard_hits": accumulated, "cover_letter": cov_better["cover_letter"]},
    )
    projected = project_result_fields(merged)
    assert projected["prose_guard_hits"] == accumulated


def test_cover_letter_scans_raw_dashes_before_taming_and_preserves_surviving_hits():
    # 1) Em dash triggers retry; clean retry wins with no hits.
    cov_em, cov_em_prompts, cov_em_labels = _run_cover_script([
        "Dear Hiring Manager,\n\nI built FastAPI services\u2014cutting latency by 25%.\n\nSincerely,\nAlex",
        "Dear Hiring Manager,\n\nI built FastAPI services and cut latency by 25%.\n\nSincerely,\nAlex",
    ])
    assert cov_em_labels == ["cover-letter", "cover-letter-prose-retry"]
    assert EM_DASH_LABEL in cov_em_prompts[1]
    assert not cov_em.get("prose_guard_hits")

    # 2) Spaced en dash triggers retry; un-cleared raw dash survives in telemetry after taming.
    cov_en, cov_en_prompts, cov_en_labels = _run_cover_script([
        "Dear Hiring Manager,\n\nI built FastAPI services \u2013 cutting latency by 25%.\n\nSincerely,\nAlex",
        "Dear Hiring Manager,\n\nI shipped FastAPI services \u2013 cutting latency by 25%.\n\nSincerely,\nAlex",
    ])
    assert cov_en_labels == ["cover-letter", "cover-letter-prose-retry"]
    assert SPACED_EN_DASH_LABEL in cov_en_prompts[1]
    assert cov_en["prose_guard_hits"] == [{"stage": "cover_letter", "terms": [SPACED_EN_DASH_LABEL]}]

    # 3) Untouched Unicode source line with em dash does not false-flag post-taming.
    unicode_resume = BASE_RESUME + "- Maintained robust billing\u2014ops jobs.\n"
    unicode_line = "- Maintained robust billing\u2014ops jobs."
    class StaticFast:
        def invoke(self, messages):
            return AIMessage(content=f"Dear Hiring Manager,\n\n{unicode_line}\n\nSincerely,\nAlex")
    labels: list[str] = []
    gw = LLMGateway(adapter=FakeProviderAdapter(fast=StaticFast()))
    orig = gw.invoke_text
    gw.invoke_text = lambda *a, **kw: (labels.append(kw.get("label", "")), orig(*a, **kw))[1]  # type: ignore[method-assign]
    with use_gateway(gw):
        out = cover_letter_node(_cover_state(resume_text=unicode_resume))
    assert labels == ["cover-letter"]
    assert not out.get("prose_guard_hits")


def test_improver_rejects_empty_verbatim_or_warning_heavy_retry_and_exempts_tamed_unicode():
    # 1) Empty sections retry falls back to verbatim source (0 hits) -> must be rejected.
    imp_empty, _, imp_empty_labels = _run_improver_script([
        ImproverOutput(sections=[ImproverSection(
            id="Experience",
            body="**Software Engineer** | Acme Corp | 2022-2025\n- Spearheaded FastAPI services cutting p95 latency by 25%.",
        )]),
        ImproverOutput(sections=[]),
    ])
    assert imp_empty_labels == ["improver", "improver-prose-retry"]
    assert "Spearheaded FastAPI services" in imp_empty["optimized_resume"]
    assert imp_empty["prose_guard_hits"] == [{"stage": "improver", "terms": ["spearheaded"]}]

    # 2) Whole-document retry returning base_content verbatim (0 hits via exempt_texts) -> must be rejected.
    whole_doc_source = (
        "Alex Candidate\n"
        "Backend engineer. Maintained robust FastAPI services cutting p95 latency by 25%."
    )
    whole_calls = {"n": 0}
    whole_labels: list[str] = []

    class WholeDocCreative:
        def with_structured_output(self, schema):
            class Structured:
                def invoke(self, messages):
                    whole_calls["n"] += 1
                    if whole_calls["n"] == 1:
                        return ImproverOutput(sections=[ImproverSection(
                            id="Resume",
                            body=(
                                "Alex Candidate\n"
                                "Backend engineer. Leveraged FastAPI services cutting p95 latency by 25%."
                            ),
                        )])
                    return ImproverOutput(sections=[ImproverSection(
                        id="Resume",
                        body=whole_doc_source,
                    )])
            return Structured()

    gw_whole = LLMGateway(adapter=FakeProviderAdapter(creative=WholeDocCreative()))
    orig_whole = gw_whole.invoke_structured
    gw_whole.invoke_structured = lambda *a, **kw: (whole_labels.append(kw.get("label", "")), orig_whole(*a, **kw))[1]  # type: ignore[method-assign]
    with use_gateway(gw_whole):
        imp_verb = improver_node(_improver_state(resume_text=whole_doc_source))
    assert whole_labels == ["improver", "improver-prose-retry"]
    assert "Leveraged FastAPI services" in imp_verb["optimized_resume"]
    assert imp_verb["prose_guard_hits"] == [{"stage": "improver", "terms": ["leveraged"]}]

    # 3) Retry introducing extra assembly warnings (unknown unit id) -> must be rejected.
    imp_warn, _, imp_warn_labels = _run_improver_script([
        ImproverOutput(sections=[ImproverSection(
            id="Experience",
            body="**Software Engineer** | Acme Corp | 2022-2025\n- Dynamic FastAPI services cutting p95 latency by 25%.",
        )]),
        ImproverOutput(sections=[
            ImproverSection(
                id="Experience",
                body="**Software Engineer** | Acme Corp | 2022-2025\n- Shipped FastAPI services cutting p95 latency by 25%.",
            ),
            ImproverSection(id="FabricatedSection", body="- Extra text"),
        ]),
    ])
    assert imp_warn_labels == ["improver", "improver-prose-retry"]
    assert "Dynamic FastAPI services" in imp_warn["optimized_resume"]
    assert imp_warn["prose_guard_hits"] == [{"stage": "improver", "terms": ["dynamic"]}]

    # 4) Untouched Unicode source line containing a banned word does not false-flag post-_postprocess_draft.
    unicode_source = BASE_RESUME + "- Maintained robust billing\u2014ops jobs.\n"
    gw_out = None
    labels: list[str] = []

    class UnicodeCreative:
        def with_structured_output(self, schema):
            class Structured:
                def invoke(self, messages):
                    return ImproverOutput(sections=[ImproverSection(
                        id="Professional Summary",
                        body="Backend engineer building reliable Python services.",
                    )])
            return Structured()

    gw = LLMGateway(adapter=FakeProviderAdapter(creative=UnicodeCreative()))
    orig = gw.invoke_structured
    gw.invoke_structured = lambda *a, **kw: (labels.append(kw.get("label", "")), orig(*a, **kw))[1]  # type: ignore[method-assign]
    with use_gateway(gw):
        gw_out = improver_node(_improver_state(resume_text=unicode_source))
    assert labels == ["improver"]
    assert not gw_out.get("prose_guard_hits")


def test_improver_rejects_by_section_verbatim_retry_ignoring_whitespace():
    out, _, labels = _run_improver_script([
        ImproverOutput(sections=[ImproverSection(
            id="Experience",
            body=(
                "**Software Engineer** | Acme Corp | 2022-2025\n"
                "- Spearheaded FastAPI services cutting p95 latency by 25%."
            ),
        )]),
        ImproverOutput(sections=[
            ImproverSection(
                id="Professional Summary",
                body="Backend engineer building Python services and data pipelines.",
            ),
            ImproverSection(
                id="Experience",
                body=(
                    "**Software Engineer** | Acme Corp | 2022-2025\n"
                    "- Built FastAPI services cutting p95 latency by 25%."
                ),
            ),
        ]),
    ])
    assert labels == ["improver", "improver-prose-retry"]
    assert "Spearheaded FastAPI services" in out["optimized_resume"]
    assert out["prose_guard_hits"] == [{"stage": "improver", "terms": ["spearheaded"]}]


def test_cover_letter_tracks_dashes_across_tool_removal_and_repair():
    k8s_job = BASE_JOB + "Experience with Kubernetes required.\n"

    # (a) Em dash exclusively inside a removed unevidenced-tool sentence is not reported.
    removed_responses = [
        (
            "Dear Hiring Manager,\n\n"
            "I built FastAPI services at Acme Corp cutting p95 latency by 25%.\n\n"
            "I also deployed Kubernetes\u2014scaling clusters daily.\n\n"
            "Sincerely,\nAlex"
        ),
    ]
    idx_a = {"n": 0}

    class RemovedDashFast:
        def invoke(self, messages):
            item = removed_responses[min(idx_a["n"], len(removed_responses) - 1)]
            idx_a["n"] += 1
            return AIMessage(content=item)

    with use_gateway(LLMGateway(adapter=FakeProviderAdapter(fast=RemovedDashFast()))):
        out_a = cover_letter_node(_cover_state(job_text=k8s_job))
    assert out_a["cover_letter_unevidenced_tools"] == ["Kubernetes"]
    assert not out_a.get("prose_guard_hits")

    # (b) Em dash introduced by _repair_cover_paragraphs is reported.
    repair_calls: list[str] = []

    class RepairDashFast:
        def invoke(self, messages):
            repair_calls.append(str(messages[-1].content))
            if len(repair_calls) == 1:
                return AIMessage(
                    content=(
                        "Dear Hiring Manager,\n\n"
                        "I deployed Kubernetes clusters in production every day. I built FastAPI services.\n\n"
                        "Sincerely,\nAlex"
                    )
                )
            return AIMessage(
                content=(
                    "I built FastAPI services at Acme Corp\u2014cutting p95 latency by 25% "
                    "for production teams."
                )
            )

    with use_gateway(LLMGateway(adapter=FakeProviderAdapter(fast=RepairDashFast()))):
        out_b = cover_letter_node(_cover_state(job_text=k8s_job))
    assert len(repair_calls) == 2
    assert out_b["cover_letter_unevidenced_tools"] == ["Kubernetes"]
    assert out_b["prose_guard_hits"] == [{"stage": "cover_letter", "terms": [EM_DASH_LABEL]}]


def test_cover_letter_flags_surviving_dash_in_partially_trimmed_paragraph():
    k8s_job = BASE_JOB + "Experience with Kubernetes required.\n"
    surviving = (
        "I built FastAPI services at Acme Corp\u2014cutting p95 latency by 25% "
        "across Python pipelines, REST endpoints, and internal reporting tools."
    )
    assert len(surviving) >= 120
    draft = (
        "Dear Hiring Manager,\n\n"
        f"I deployed Kubernetes \u2013 scaling clusters daily. {surviving}\n\n"
        "Sincerely,\nAlex"
    )
    labels: list[str] = []

    class StaticDraftFast:
        def invoke(self, messages):
            return AIMessage(content=draft)

    gw = LLMGateway(adapter=FakeProviderAdapter(fast=StaticDraftFast()))
    orig_text = gw.invoke_text
    gw.invoke_text = lambda *a, **kw: (labels.append(kw.get("label", "")), orig_text(*a, **kw))[1]  # type: ignore[method-assign]
    with use_gateway(gw):
        out = cover_letter_node(_cover_state(job_text=k8s_job))
    assert labels == ["cover-letter", "cover-letter-prose-retry"]
    assert out["cover_letter_unevidenced_tools"] == ["Kubernetes"]
    assert out["prose_guard_hits"] == [{"stage": "cover_letter", "terms": [EM_DASH_LABEL]}]
    assert "Kubernetes" not in out["cover_letter"]
