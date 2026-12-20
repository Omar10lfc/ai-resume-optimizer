"""NODE 5: Cover Letter - generates tailored cover letter."""
from collections.abc import Sequence

from ..state import AgentState, SYSTEM_GUARDRAIL, _untrusted
from ..llm_gateway import default_gateway
from ..ats import _job_brief
from ..helpers import (_safe_print, _safe_truncate, _strip_code_fences,
                       _tame_unicode_bullets)
from ..prose_guard import (EM_DASH_LABEL, SPACED_EN_DASH_LABEL,
                           build_prose_retry_instruction, scan_prohibited_terms)
from ..resume_integrity import find_unevidenced_metric_claims
from ..tool_claims import _SENTENCE_SPLIT, build_denied_tools, remove_sentences_naming_tools
from langchain_core.messages import HumanMessage, SystemMessage

# Bump when the cover-letter prompt changes materially.
# @2 (Nov 11 2026, live run 22e943c6): the letter fabricated "70%"/"45%"
# metrics absent from every input and claimed production use of tools it
# only knew from the JD chips. Adds the truthfulness gate; the generated
# letter is additionally scanned by the resume path's unevidenced-metric
# tripwire below (findings -> cover_letter_metrics, user-visible).
# @3: tightens length to 180-300 words (3 crisp paragraphs), adds Canto
# anti-AI-slop voice + humanizer structural bans, and extracts
# _build_cover_letter_prompt for direct testing.
COVER_LETTER_PROMPT_VERSION = "cover-letter@3"


def _repair_cover_paragraphs(
    original_letter: str,
    cleaned_letter: str,
    denied: set[str],
    evidence: str,
    exempt_texts: Sequence[str] = (),
) -> tuple[str, list[str]]:
    """Smooths body paragraphs shrunk or left single-sentence by sentence removal,
    ensuring repaired prose never reintroduces denied tools or whole-letter echoes."""
    orig_paras = [p.strip() for p in (original_letter or "").split("\n\n") if p.strip()]
    clean_paras = [p.strip() for p in (cleaned_letter or "").split("\n\n") if p.strip()]
    if not clean_paras:
        return cleaned_letter, []
    denied_str = ", ".join(sorted(denied)[:30]) if denied else "(none)"
    repaired_out: list[str] = []
    repair_dash_hits: list[str] = []
    for idx, para in enumerate(clean_paras):
        low = para.lower()
        # Leave greeting and sign-off untouched
        if low.startswith(("dear ", "sincerely", "best regards", "regards,")):
            repaired_out.append(para)
            continue
        orig_len = len(orig_paras[idx]) if idx < len(orig_paras) else len(para)
        was_trimmed = len(para) + 25 < orig_len or idx >= len(orig_paras)
        # Only repair body paragraphs significantly truncated into a short choppy fragment
        if was_trimmed and len(para) < 120:
            repair_prompt = f"""
            Rewrite ONLY this single cover-letter body paragraph so it flows naturally
            and persuasively without choppy gaps, using ONLY the factual content already
            in the paragraph below and the factual evidence.

            FORBIDDEN / UNEVIDENCED TOOLS (NEVER mention or imply these): {denied_str}

            CURRENT PARAGRAPH:
            {para}

            CANDIDATE EVIDENCE (facts/numbers allowed):
            {_safe_truncate(evidence, 3000, 'Cover repair evidence')}

            Use plain English with concrete verbs; never use AI buzzwords
            ("spearheaded", "leveraged", "seamless", "robust", "delve") or
            em-dash chains.

            Return ONLY 2-3 cohesive prose sentences for this single paragraph (no greeting,
            no closing sign-off, no bullet points, no markdown).
            """
            try:
                ans = default_gateway().invoke_text(
                    "fast",
                    [
                        SystemMessage(content=SYSTEM_GUARDRAIL),
                        HumanMessage(content=repair_prompt),
                    ],
                    label="cover-letter-repair",
                )
                raw_cand = _strip_code_fences(ans.text).strip()
                cand = _tame_unicode_bullets(raw_cand).strip()
                cand_low = cand.lower()
                if (
                    cand
                    and "\n\n" not in cand
                    and not cand_low.startswith("dear ")
                    and "sincerely," not in cand_low
                ):
                    cand_clean, cand_rem = remove_sentences_naming_tools(
                        cand, denied, stage="cover letter repair")
                    if cand_clean.strip() and not cand_rem and not find_unevidenced_metric_claims(cand_clean, evidence):
                        for hit in scan_prohibited_terms(raw_cand, exempt_texts=exempt_texts):
                            if hit in (EM_DASH_LABEL, SPACED_EN_DASH_LABEL) and hit not in repair_dash_hits:
                                repair_dash_hits.append(hit)
                        repaired_out.append(cand_clean.strip())
                        continue
            except Exception:
                pass
        repaired_out.append(para)
    return "\n\n".join(repaired_out), repair_dash_hits


def _surviving_raw_sentences(raw_p: str, final_p: str) -> list[str]:
    return [
        sent for sent in _SENTENCE_SPLIT.split(raw_p)
        if (tamed_sent := _tame_unicode_bullets(sent).strip()) and tamed_sent in final_p
    ]


def _raw_dash_hits_from_surviving(
    raw_unnormalized: str,
    raw_letter: str,
    final_letter: str,
    exempt_texts: Sequence[str],
) -> list[str]:
    """Scan untouched paragraphs and surviving sentences of trimmed paragraphs for em/spaced en dashes."""
    raw_paras = [p.strip() for p in raw_unnormalized.split("\n\n") if p.strip()]
    tamed_paras = [p.strip() for p in raw_letter.split("\n\n") if p.strip()]
    final_paras = [p.strip() for p in final_letter.split("\n\n") if p.strip()]
    if len(raw_paras) != len(tamed_paras):
        return []
    pairs = list(zip(tamed_paras, raw_paras))
    surviving_raw: list[str] = []
    if len(final_paras) == len(pairs):
        for final_p, (tamed_p, raw_p) in zip(final_paras, pairs):
            if final_p == tamed_p:
                surviving_raw.append(raw_p)
            else:
                surviving_raw.extend(_surviving_raw_sentences(raw_p, final_p))
    else:
        cursor = 0
        for final_p in final_paras:
            matched = False
            for idx in range(cursor, len(pairs)):
                if final_p == pairs[idx][0]:
                    surviving_raw.append(pairs[idx][1])
                    cursor = idx + 1
                    matched = True
                    break
            if matched:
                continue
            for idx in range(cursor, len(pairs)):
                sents = _surviving_raw_sentences(pairs[idx][1], final_p)
                if sents:
                    surviving_raw.extend(sents)
                    cursor = idx + 1
                    break
    hits: list[str] = []
    for raw_chunk in surviving_raw:
        for hit in scan_prohibited_terms(raw_chunk, exempt_texts=exempt_texts):
            if hit in (EM_DASH_LABEL, SPACED_EN_DASH_LABEL) and hit not in hits:
                hits.append(hit)
    return hits


def _build_cover_letter_prompt(state: AgentState, denied_block: str = "") -> str:
    """Builds the Cover Letter writer prompt with strict truthfulness and human-voice rules."""
    return f"""
    Write a professional Cover Letter based on the Candidate's Resume for this role.

    {_untrusted('ROLE BRIEF (from job description)', _job_brief(state['job_text']))}

    {_untrusted('CANDIDATE RESUME', state['optimized_resume'])}

    STRICT FORMAT RULES:
    - Write in standard PROSE paragraphs only (Dear ..., body paragraphs, Sincerely)
    - Do NOT use tables, bullet lists, or any tabular formatting
    - Do NOT use markdown tables (no | pipes)
    - Do NOT wrap output in code fences (no ``` blocks)
    - 180-300 words in total, 3 crisp paragraphs maximum (readable in 20 seconds)
    - Direct, warm, honest tone: never stiff, never salesy, never apologetic

    QUALITY RULES (professional cover-letter standards):
    1. OPENING HOOK: never open with a formality. Start with a real
       achievement from the resume, a problem in the posting the candidate can
       solve, or specific interest in the team's work.
       NEVER open with "I am writing to apply for", "I saw your job posting",
       or "To Whom It May Concern", and avoid opening sentences that start
       with "I".
    2. BODY (DIRECT MATCH): connect the candidate's strongest TRUE experience
       to the role's top requirement: [their need] + [candidate's specific
       experience] + [quantified result]. Reference real projects, tools,
       employers, and metrics from the resume; every claim must exist in
       the resume, and every role or metric must stay with the exact
       employer or project shown (never turn a track/course label like
       "(IBM Data Science Track)" at DEPI into employment at IBM).
    3. BODY (VALUE AND GAPS): add one more relevant strength. If the resume has
       an obvious gap for this role, address it briefly with a related
       strength or transferable skill without apologizing or fabricating.
    4. CLOSING (CALL TO ACTION): end with specific interest in the role and a
       calm invitation to discuss next steps. NEVER close with "I look forward
       to hearing from you" or "Please find my resume attached".
    5. TRUTHFULNESS GATE (live run 22e943c6: the letter coined "reduced
       manual processing time by 70%" and "increased user engagement by 45%"
       - numbers that appear in NO input - and claimed production use of
       tools the JD merely lists as requirements): the candidate's evidence
       is the CANDIDATE RESUME above only. Never state a number, percentage,
       multiplier, or duration the resume does not contain; JD requirements
       are NOT experience; if a point is stronger quantified but the evidence
       does not show a number, make the point qualitatively instead of
       inventing one.
    6. AUTHENTIC HUMAN VOICE: write direct, honest first-person prose that
       reads like an engineer or candidate talking to a peer: a specific
       problem solved, a real artifact built, and real numbers, titles,
       dates, and tools copied faithfully from the resume only.
       - Banned AI phrases and buzzwords: never write "I am thrilled",
         "uniquely positioned", "resonates deeply", "testament to", "delve",
         "seamless", "tapestry", "leverage", "leveraged", "spearheaded",
         "passionate about", "excited to bring", "synergistic", "robust",
         "transformative", or "cutting-edge".
       - Banned structural tells: never use "not just X, but Y" rhetorical
         framing, staged run-ups ("Here's the thing", "Let's dive in"),
         forced three-part filler lists ("A, B, and C" added only for rhythm),
         shallow "-ing" endings ("highlighting...", "underscoring...",
         "showcasing..."), moralizing closing summaries ("Overall",
         "Ultimately"), empty "boasts" or "serves as" inflation, flattery,
         or em-dash chains.

    Return ONLY the cover letter text as plain prose, starting with the
    greeting line ("Dear Hiring Manager," unless a real contact name is known).{denied_block}
    """


def cover_letter_node(state: AgentState):
    _safe_print(f"\n--- NODE 5: GENERATING COVER LETTER ---")
    evidence = "\n".join(str(state.get(k) or "") for k in
                         ("resume_text", "human_notes", "profile",
                          "profile_text", "candidate_profile"))
    denied = build_denied_tools(
        evidence,
        declined_requests=state.get("declined_requests") or [],
        job_text=state.get("job_text") or "",
    )
    denied_block = (
        f"\n    FORBIDDEN / UNEVIDENCED TOOLS (do NOT name, claim, or allude to any "
        f"of these tools anywhere in the cover letter): {', '.join(sorted(denied)[:30])}\n"
        if denied else ""
    )

    prompt = _build_cover_letter_prompt(state, denied_block=denied_block)
    response = default_gateway().invoke_text(
        "fast",
        [
            SystemMessage(content=SYSTEM_GUARDRAIL),
            HumanMessage(content=prompt),
        ],
        label="cover-letter",
    )
    raw_unnormalized = _strip_code_fences(response.text)
    exempt_texts = [state.get("resume_text") or "", state.get("job_text") or ""]
    # Scan raw output before taming so em/en dashes trigger retries instead of turning into " - ".
    first_hits = scan_prohibited_terms(raw_unnormalized, exempt_texts=exempt_texts)
    raw_hits = first_hits
    if first_hits:
        retry_prompt = f"{prompt}\n\n{build_prose_retry_instruction(first_hits)}"
        try:
            retry_resp = default_gateway().invoke_text(
                "fast",
                [
                    SystemMessage(content=SYSTEM_GUARDRAIL),
                    HumanMessage(content=retry_prompt),
                ],
                label="cover-letter-prose-retry",
            )
            retry_unnormalized = _strip_code_fences(retry_resp.text)
            retry_hits = scan_prohibited_terms(
                retry_unnormalized, exempt_texts=exempt_texts)
            if bool(retry_unnormalized.strip()) and len(retry_hits) < len(first_hits):
                raw_unnormalized = retry_unnormalized
                raw_hits = retry_hits
        except Exception as exc:
            _safe_print(
                f"   [cover-letter] prose guard retry unavailable ({exc}) - "
                "keeping initial draft")
    raw_letter = _tame_unicode_bullets(raw_unnormalized)
    post_exempt_texts = [
        *exempt_texts,
        *(_tame_unicode_bullets(t) for t in exempt_texts if t),
    ]
    letter, removals = remove_sentences_naming_tools(
        raw_letter, denied, stage="cover letter")
    removed_tools = sorted({t for r in removals for t in r.terms})
    prevention_failures = []
    if removals:
        prevention_failures.append({"stage": "cover_letter", "terms": removed_tools})
        _safe_print(f"   [Integrity] prompt_prevention_failure (cover_letter): "
                    f"removed {len(removals)} sentence(s)")
        letter, repair_dash_hits = _repair_cover_paragraphs(
            raw_letter, letter, denied, evidence, exempt_texts=exempt_texts)
        dash_hits = _raw_dash_hits_from_surviving(
            raw_unnormalized, raw_letter, letter, exempt_texts)
        for hit in repair_dash_hits:
            if hit not in dash_hits:
                dash_hits.append(hit)
    else:
        dash_hits = [h for h in raw_hits if h in (EM_DASH_LABEL, SPACED_EN_DASH_LABEL)]
    letter_metrics = find_unevidenced_metric_claims(letter, evidence)
    if letter_metrics:
        _safe_print(f"   [Integrity] Unevidenced metric claims in cover "
                    f"letter: {len(letter_metrics)}")  # Item 10

    warnings = list(state.get("guardrail_warnings") or [])
    warnings.extend(r.warning for r in removals)
    out = {"cover_letter": letter,
           "cover_letter_metrics": letter_metrics,
           "cover_letter_unevidenced_tools": removed_tools,
           "guardrail_warnings": warnings,
           "prompt_versions": {"cover-letter": COVER_LETTER_PROMPT_VERSION}}
    if prevention_failures:
        out["prompt_prevention_failures"] = prevention_failures
    remaining = scan_prohibited_terms(letter, exempt_texts=post_exempt_texts)
    for hit in dash_hits:
        if hit not in remaining:
            remaining.append(hit)
    if remaining:
        out["prose_guard_hits"] = [{"stage": "cover_letter", "terms": remaining}]
    return out
