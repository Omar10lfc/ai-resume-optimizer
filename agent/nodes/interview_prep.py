"""NODE 6: Interview Prep - generates targeted interview questions."""
import re

from ..state import AgentState, SYSTEM_GUARDRAIL, _untrusted
from ..llm_gateway import default_gateway
from ..ats import _job_brief
from ..helpers import _safe_print, _strip_code_fences
from ..prose_guard import build_prose_retry_instruction, scan_prohibited_terms
from langchain_core.messages import HumanMessage, SystemMessage

# Bump when the interview-prep prompt changes materially.
# @2: adds Section 6 Bullet Talking Points and spoken human voice rules.
# @3: adds Vault story & company values inputs, R-STAR-L Reflection/Link back,
#     Section 7 "Why This Company & Role?" answers, and one-shot prose retry.
# @4: adds bounded untrusted past-interview weak-spot questions from debriefs.
INTERVIEW_PREP_PROMPT_VERSION = "interview-prep@4"

_TALKING_POINTS_HEADING_RE = re.compile(
    r"^\s*#{2,3}\s+Bullet Talking Points\b.*$",
    re.IGNORECASE | re.MULTILINE,
)
_NEXT_SECTION_RE = re.compile(r"^\s*#{1,3}\s+", re.MULTILINE)
_COLON_INSIDE_BOLD_RE = re.compile(r"^\s*[-*]\s+\*\*((?:(?!\*\*).)+?):\*\*\s*(.+)$")
_OUTSIDE_DELIM_RE = re.compile(
    r"^\s*[-*]\s+\*\*((?:(?!\*\*).)+?)\*\*\s*(?::|\u2014|\u2013|--?)\s*(.+)$"
)
_MAX_TALKING_POINTS = 10


def parse_bullet_talking_points(markdown: str | None) -> list[dict[str, str]]:
    """Extract Section 6 bullet talking points from interview prep Markdown.

    Accepts ':', '-', en dash, or em dash delimiters defensively, caps at 10
    entries, and returns [] safely when Section 6 is missing or malformed.
    """
    if not isinstance(markdown, str) or not markdown.strip():
        return []
    heading = _TALKING_POINTS_HEADING_RE.search(markdown)
    if not heading:
        return []
    body = markdown[heading.end():]
    next_heading = _NEXT_SECTION_RE.search(body)
    if next_heading:
        body = body[:next_heading.start()]

    items: list[dict[str, str]] = []
    for raw_line in body.splitlines():
        line = raw_line.strip()
        if not line:
            continue
        match = _COLON_INSIDE_BOLD_RE.match(line) or _OUTSIDE_DELIM_RE.match(line)
        if not match:
            continue
        excerpt = match.group(1).strip()
        answer = match.group(2).strip()
        if not excerpt or not answer:
            continue
        items.append({"bullet_excerpt": excerpt, "talking_point": answer})
        if len(items) >= _MAX_TALKING_POINTS:
            break
    return items


def _build_interview_prep_prompt(state: AgentState) -> str:
    """Builds the interview prep prompt covering Sections 1-7 in Markdown."""
    human_notes = str(state.get("human_notes") or "").strip()[:3500]
    company_values = str(state.get("company_values") or "").strip()[:1500]
    context_block = (
        f"\n    {_untrusted('USER CONTEXT & PROOF VAULT STORIES', human_notes)}\n"
        if human_notes else ""
    )
    values_block = (
        f"\n    {_untrusted('COMPANY VALUES & CULTURE PRINCIPLES (user-provided)', company_values)}\n"
        if company_values else ""
    )
    raw_weak_spots = state.get("weak_spot_questions") or []
    cleaned_weak_spots: list[str] = []
    if isinstance(raw_weak_spots, list):
        for item in raw_weak_spots:
            collapsed = " ".join(str(item or "").split())
            neutralized = collapsed.replace("---", "- - -").strip()[:240]
            if neutralized:
                cleaned_weak_spots.append(neutralized)
            if len(cleaned_weak_spots) >= 5:
                break
    weak_spots_block = (
        "\n    "
        + _untrusted(
            "PAST INTERVIEW WEAK-SPOT QUESTIONS (user-logged from debriefs)",
            "\n".join(f"- {q}" for q in cleaned_weak_spots),
        )
        + "\n    Work at least one of these real weak-spot areas into Section 1 or Section 3 using ONLY verified resume or user-note facts; never fabricate tools, metrics, or stories.\n"
        if cleaned_weak_spots else ""
    )
    return f"""
    You are a senior hiring manager preparing interview prep for this candidate.

    {_untrusted('ROLE BRIEF (from job description)', _job_brief(state['job_text']))}

    {_untrusted('CANDIDATE RESUME', state['optimized_resume'])}{context_block}{values_block}{weak_spots_block}
    Skills that were identified as gaps: {state.get('missing_skills', 'None identified')}

    SECTION 1 - ## Top 7 Likely Interview Questions (numbered list, exactly 7).
    The questions should:
    1. Target the specific GAPS between the resume and job requirements
    2. Test whether the candidate truly has the experience they claim
    3. Balance "How" questions (how the candidate approaches work, resolves
       disagreements, makes trade-offs, explains technical work) with "Why"
       questions (why this role/team, career transitions, fit with team priorities)
    4. For each question, add a brief hint in parentheses about what the interviewer
       is really looking for

    SECTION 2 - ## Preparation Tips with exactly 3 bullet points covering live
    room habits: rephrasing each question aloud before answering, citing one
    real number in every result, and linking naturally to one company value or
    team need per answer (never listing several at once).

    SECTION 3 - ## STAR Story Bank: build 3 rich stories from the strongest
    resume bullets and USER CONTEXT & PROOF VAULT STORIES (when provided, keep
    real details about hurdles, disagreements, decisions, and trade-offs). Aim
    for a success, a setback or hard trade-off, and teamwork or leadership
    where evidence exists. Format each strictly as:
    **Story: <short name>** - Use for: <competencies it proves>
    - S: [one-sentence situation flowing from real evidence]
    - T: [the candidate's specific responsibility]
    - A: [2-3 concrete actions the evidence actually shows]
    - R: [the real quantified result - NEVER invent metrics]
    - Reflection: [one grounded sentence on what was learned or what to adjust next time]
    - Link back: [one natural closing sentence tying this result to ONE explicit value from COMPANY VALUES if provided, or ONE explicit problem or working-style cue in ROLE BRIEF - NEVER invent unstated company values]
    Keep each story to ~90 seconds of speaking time. Every fact must come from
    the resume or the user's own notes - never fabricate.

    SECTION 4 - ## "Tell Me About Yourself" Pitch: a 60-90 second first-person
    pitch tailored to THIS role: current professional identity + the 2
    highest-relevance achievements (with their real metrics) + why this role
    is the right next step. Reuse only resume and user-note facts.

    SECTION 5 - ## Questions to Ask the Interviewer: 3 thoughtful questions
    (e.g. success expectations at 30/60/90 days, the team's biggest current
    challenge, how the role's work is measured). NEVER salary/benefits questions
    or anything trivially searchable.

    SECTION 6 - ## Bullet Talking Points: pick up to the 5 strongest rewritten
    or newly added bullets from the candidate resume and write one
    ready-to-speak interview answer for each, formatted strictly as:
    - **<short bullet excerpt>**: <20-second conversational first-person spoken answer using only real facts from the resume>

    SECTION 7 - ## "Why This Company & Role?" Answers: 2 concise spoken answers
    focused on what the candidate brings this team (not generic praise). Ground
    each strictly in resume facts, USER CONTEXT, and explicit ROLE BRIEF or
    provided COMPANY VALUES (never invent unstated company values), formatted
    strictly as:
    - **Why this company & role?**: <30-45 second core anchored in real work plus a natural Link back to what you bring this team>
    - **Why should we hire you for this team?**: <30-45 second answer connecting your strongest verified evidence to the team's top stated need>

    SPOKEN HUMAN VOICE: write natural spoken first-person language the
    candidate would say aloud in an interview. Use short direct sentences and
    concrete details with exact numbers, tools, titles, and dates from the
    resume or user notes. Avoid AI buzzwords ("spearheaded", "leveraged",
    "synergistic", "delve", "tapestry", "passionate", "resonates deeply",
    "testament to", "thrilled", "uniquely positioned"), em-dash chains,
    staged "not just X, but Y" framing, and moralizing closers. Never
    fabricate tools, company values, or numbers.

    Format all sections in MARKDOWN. Do NOT wrap your output in code fences
    (no ``` blocks).
    """


def interview_prep_node(state: AgentState):
    _safe_print(f"\n--- NODE 6: GENERATING INTERVIEW PREP QUESTIONS ---")

    prompt = _build_interview_prep_prompt(state)

    response = default_gateway().invoke_text(
        "interview_prep",
        [
            SystemMessage(content=SYSTEM_GUARDRAIL),
            HumanMessage(content=prompt),
        ],
        label="interview-prep",
    )
    text = _strip_code_fences(response.text)
    exempt_texts = [
        str(state.get("resume_text") or ""),
        str(state.get("job_text") or ""),
        str(state.get("human_notes") or ""),
        str(state.get("company_values") or ""),
    ]
    first_hits = scan_prohibited_terms(text, exempt_texts=exempt_texts)
    remaining_hits = first_hits
    if first_hits:
        retry_prompt = f"{prompt}\n\n{build_prose_retry_instruction(first_hits)}"
        try:
            retry_resp = default_gateway().invoke_text(
                "interview_prep",
                [
                    SystemMessage(content=SYSTEM_GUARDRAIL),
                    HumanMessage(content=retry_prompt),
                ],
                label="interview-prep-prose-retry",
            )
            retry_text = _strip_code_fences(retry_resp.text)
            retry_hits = scan_prohibited_terms(retry_text, exempt_texts=exempt_texts)
            if bool(retry_text.strip()) and len(retry_hits) < len(first_hits):
                text = retry_text
                remaining_hits = retry_hits
        except Exception as exc:
            _safe_print(
                f"   [interview-prep] prose guard retry unavailable ({exc}) - "
                "keeping initial draft")
    _safe_print(f"   Generated interview prep content")

    out = {"interview_questions": text,
           "prompt_versions": {"interview-prep": INTERVIEW_PREP_PROMPT_VERSION}}
    if remaining_hits:
        out["prose_guard_hits"] = [{"stage": "interview_prep", "terms": remaining_hits}]
    return out
