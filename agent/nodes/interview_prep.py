"""NODE 6: Interview Prep - generates targeted interview questions."""
import re

from ..state import AgentState, SYSTEM_GUARDRAIL, _untrusted
from ..llm_gateway import default_gateway
from ..ats import _job_brief
from ..helpers import _safe_print, _strip_code_fences
from langchain_core.messages import HumanMessage, SystemMessage

# Bump when the interview-prep prompt changes materially.
# @2: adds Section 6 Bullet Talking Points and spoken human voice rules.
INTERVIEW_PREP_PROMPT_VERSION = "interview-prep@2"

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
    """Builds the interview prep prompt covering Sections 1-6 in Markdown."""
    return f"""
    You are a senior hiring manager preparing interview prep for this candidate.

    {_untrusted('ROLE BRIEF (from job description)', _job_brief(state['job_text']))}

    {_untrusted('CANDIDATE RESUME', state['optimized_resume'])}
    Skills that were identified as gaps: {state.get('missing_skills', 'None identified')}

    SECTION 1 - ## Top 7 Likely Interview Questions (numbered list, exactly 7).
    The questions should:
    1. Target the specific GAPS between the resume and job requirements
    2. Test whether the candidate truly has the experience they claim
    3. Include a mix of:
       - Technical questions (about tools/skills listed)
       - Behavioral questions ("Tell me about a time when...")
       - Situational questions ("How would you handle...")
    4. For each question, add a brief hint in parentheses about what the interviewer
       is really looking for

    SECTION 2 - ## Preparation Tips with exactly 3 bullet points.

    SECTION 3 - ## STAR Story Bank: convert the 3 strongest resume bullets into
    3 STAR stories, each formatted as:
    **Story: <short name>** - Use for: <competencies it proves>
    - S: [one-sentence situation flowing from that bullet's real context]
    - T: [the candidate's specific responsibility]
    - A: [2-3 concrete actions the resume actually shows]
    - R: [the real quantified result from the resume - NEVER invent metrics]
    Keep each story to ~90 seconds of speaking time. Every fact must come from
    the resume or the user's own notes - never fabricate.

    SECTION 4 - ## "Tell Me About Yourself" Pitch: a 60-90 second first-person
    pitch tailored to THIS role: current professional identity + the 2
    highest-relevance achievements (with their real metrics) + why this role
    is the right next step. Reuse only resume facts.

    SECTION 5 - ## Questions to Ask the Interviewer: 3 thoughtful questions
    (e.g. success expectations at 30/60/90 days, the team's biggest current
    challenge, how the role's work is measured). NEVER salary/benefits questions
    or anything trivially searchable.

    SECTION 6 - ## Bullet Talking Points: pick up to the 5 strongest rewritten
    or newly added bullets from the candidate resume and write one
    ready-to-speak interview answer for each, formatted strictly as:
    - **<short bullet excerpt>**: <20-second conversational first-person spoken answer using only real facts from the resume>

    SPOKEN HUMAN VOICE: write natural spoken first-person language the
    candidate would say aloud in an interview. Use short direct sentences and
    concrete details with exact numbers, tools, titles, and dates from the
    resume. Avoid AI buzzwords ("spearheaded", "leveraged", "synergistic",
    "delve", "tapestry"), em-dash chains, staged "not just X, but Y" framing,
    and moralizing closers. Never fabricate tools or numbers.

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
    _safe_print(f"   Generated interview prep content")

    return {"interview_questions": _strip_code_fences(response.text),
            "prompt_versions": {"interview-prep": INTERVIEW_PREP_PROMPT_VERSION}}
