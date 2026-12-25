"""NODE 1: Scanner - analyzes gaps between resume and job."""
from ..state import AgentState, SYSTEM_GUARDRAIL, _untrusted
from ..llm_gateway import default_gateway
from ..helpers import _safe_print, _safe_truncate, _tame_unicode_bullets
from ..tool_claims import classify_gap_triage
from ..triage import enrich_gap_triage, evaluate_triage_flags, parse_scanner_output
from langchain_core.messages import HumanMessage, SystemMessage

# Bump when the gap-scan prompt changes materially (QW1 fingerprints every
# LLM call's prompt in the result payload).
SCANNER_PROMPT_VERSION = "scanner@2"


def scanner_node(state: AgentState):
    _safe_print(f"\n--- NODE 1: SCANNING FOR GAPS ---")

    job_text = state.get("job_text") or ""
    resume_text = state.get("resume_text") or ""
    triage_flags = evaluate_triage_flags(job_text, state.get("triage_prefs"))

    prompt = f"""
    Follow two passes:
    1. Read ONLY the Job Description first and anchor on its core requirements.
       Classify each requirement's importance (critical, high, meaningful, or
       preferred) and evidence tier (stated in requirements/preferred, structural
       in responsibilities, or inferred). Cap inferred items below high.
    2. Compare those priorities to the Resume and identify the 3 biggest
       MISSING SKILLS or Keywords.

    {_untrusted('JOB DESCRIPTION', _safe_truncate(job_text, 3000, 'Job text (scanner)'))}

    {_untrusted('RESUME', _safe_truncate(resume_text, 3000, 'Resume text (scanner)'))}

    Return ONLY a bulleted list formatted as:
    - Skill Name [importance|evidence_tier]
    """
    response = default_gateway().invoke_text(
        "strict",
        [
            SystemMessage(content=SYSTEM_GUARDRAIL),
            HumanMessage(content=prompt),
        ],
        label="scanner",
    )
    # Tame web-sourced Unicode before the text reaches any consumer: gap
    # chips, ATS text spans, and notes all assume plain ASCII separators.
    # Live-run evidence (Nov 6 2026): "Claude\u202fCode" / "Hands\u2011on".
    raw_missing = _tame_unicode_bullets(response.text)
    missing, llm_tags = parse_scanner_output(raw_missing)
    gap_triage = classify_gap_triage(
        missing,
        resume_text,
        state.get("human_notes") or "",
        declined_requests=state.get("declined_requests") or [],
    )
    gap_triage = enrich_gap_triage(gap_triage, job_text, llm_tags=llm_tags)
    _safe_print(f"   Identified {len(missing)} gap(s)")  # Item 10: no gap text logged
    return {
        "missing_skills": missing,
        "gap_triage": gap_triage,
        "triage_flags": triage_flags,
        "iteration": 0,
        "prompt_versions": {"scanner": SCANNER_PROMPT_VERSION},
    }
