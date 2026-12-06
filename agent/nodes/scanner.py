"""NODE 1: Scanner - analyzes gaps between resume and job."""
from ..state import AgentState, SYSTEM_GUARDRAIL, _untrusted
from ..llm_gateway import default_gateway
from ..helpers import _safe_print, _safe_truncate, _tame_unicode_bullets
from ..tool_claims import classify_gap_triage
from langchain_core.messages import HumanMessage, SystemMessage

# Bump when the gap-scan prompt changes materially (QW1 fingerprints every
# LLM call's prompt in the result payload).
SCANNER_PROMPT_VERSION = "scanner@1"


def scanner_node(state: AgentState):
    _safe_print(f"\n--- NODE 1: SCANNING FOR GAPS ---")

    prompt = f"""
    Compare the Resume to the Job Description.
    Identify the 3 biggest MISSING SKILLS or Keywords.

    {_untrusted('JOB DESCRIPTION', _safe_truncate(state['job_text'], 3000, 'Job text (scanner)'))}

    {_untrusted('RESUME', _safe_truncate(state['resume_text'], 3000, 'Resume text (scanner)'))}

    Return ONLY a bulleted list of the missing skills.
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
    missing = _tame_unicode_bullets(response.text)
    gap_triage = classify_gap_triage(
        missing,
        state.get("resume_text") or "",
        state.get("human_notes") or "",
        declined_requests=state.get("declined_requests") or [],
    )
    _safe_print(f"   Identified {len(missing)} gap(s)")  # Item 10: no gap text logged
    return {"missing_skills": missing, "gap_triage": gap_triage, "iteration": 0,
            "prompt_versions": {"scanner": SCANNER_PROMPT_VERSION}}
