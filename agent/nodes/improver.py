"""NODE 2: Improver - rewrites resume using human notes.

Also hosts the pieces the POLISHER node shares with it: the structured
full-rewrite path (BB1 Phase B: typed section units keyed by source ids,
code-assembled delivery - agent/resume_units.py) and the deterministic
post-processing tail. The polisher (agent/nodes/polisher.py) reuses this
module's full-rewrite path as its fallback mode and runs its own
section-targeted mode on top.
"""
from typing import Optional

from ..state import AgentState, SYSTEM_GUARDRAIL, _untrusted
from ..llm_gateway import default_gateway, extract_failed_generation
from ..helpers import _safe_print, _tame_unicode_bullets, accumulate_unique
from ..prose_guard import build_prose_retry_instruction, scan_prohibited_terms
from ..resume_integrity import apply_resume_integrity
from ..resume_normalization import normalize_markdown_links
from ..resume_units import (ImproverOutput, RESUME_UNIT_ID,
                            assemble_resume_units,
                            improver_output_from_markdown,
                            parse_resume_units, STANDARD_SECTION_NAMES)
from langchain_core.messages import HumanMessage, SystemMessage

# Bump when the rewrite prompt changes materially. Runners stamp this into
# every artifact so "which prompt produced this draft" is a one-lookup
# answer instead of a trace-scavenging exercise. improver@4 (BB1 Phase B,
# Nov 13 2026): the writer no longer delivers a whole markdown document -
# it returns typed section replacements keyed by source-unit ids (the
# Dossier study's resumeUnits() "trusting nothing" pattern) and the delivery
# code assembles the resume: the identity header is pinned from the source,
# skipped units ship verbatim, unknown ids are dropped with a visible
# integrity note, and a total writer failure falls back to the source
# verbatim instead of killing the run.
# improver@5: adds Canto authentic human voice and humanizer structural
# anti-AI-slop rules plus 2-sentence grounded Professional Summary guidance.
# improver@6: adds the concise bullet Swap Test rule.
IMPROVER_PROMPT_VERSION = "improver@6"

# Round 11 (Nov 13 2026): the deterministic context weave-in. When the
# post-processing tail finds notes-sourced terms the final draft dropped,
# ONE extra structured pass offers to re-weave them; adoption is decided in
# code (the woven draft re-enters the same patch stack and is kept only if
# the unused-term count strictly decreases). Stamped on attempt, whether or
# not the weave is adopted.
CONTEXT_WEAVE_PROMPT_VERSION = "weave@1"


def _build_improver_prompt(state: AgentState, units) -> str:
    """The structured full-rewrite prompt (iteration 1 and the polisher
    fallback). The source is presented as typed units; the writer returns
    replacements by id and never assembles the document itself."""
    feedback = state.get('feedback') or ""

    if units.whole_document:
        units_block = (
            f'[id="{RESUME_UNIT_ID}"] (the ENTIRE source resume, shown in full):\n'
            f"{units.sections[0].body}")
        delivery = (
            "HOW DELIVERY WORKS - whole-document mode: the entire source is one"
            "\nunit. Return a replacement for it whose body is your complete"
            "\nrewritten resume, starting with \"# <Full Name>\" then the contact"
            "\nline (bare URLs - no [label](url) markdown in the header line),"
            "\nthen the sections in the standard template order. Returning an"
            "\nEMPTY sections list keeps the source verbatim. Do not return any"
            "\nother section id in this mode.")
    else:
        listed = "\n\n".join(
            f'[id="{u.id}"] (source heading: "{u.heading_line}")\n{u.body}'
            for u in units.sections)
        units_block = (
            "IDENTITY HEADER (pinned verbatim by the delivery code - it is NEVER"
            "\nyours to write, and no section body may contain it):\n"
            f"{units.header_block}\n\n"
            "SOURCE RESUME UNITS (return replacements by id; any unit you do not"
            "\nreturn ships VERBATIM from the source):\n"
            f"{listed}")
        delivery = (
            "HOW DELIVERY WORKS - by-section mode: every returned section"
            "\nreplaces ONLY its unit's body (the source heading is kept by the"
            "\ndelivery code); units you skip ship byte-identical from the"
            "\nsource. Returned ids the source does not offer are DROPPED with"
            "\na visible integrity note - only use the ids listed above. You may"
            "\nalso ADD one of the standard sections the source lacks: "
            + ", ".join(STANDARD_SECTION_NAMES)
            + " - use exactly that name as the id.")

    return f"""
    You are an expert Resume Writer.

    TASK: Rewrite the resume to match the Job Description. Return a
    STRUCTURED answer through the ImproverOutput tool - the delivery code
    assembles the final resume document deterministically from what you
    return, trusting nothing.

    {delivery}

    BODY FORMAT (the delivery code wraps every returned body in its '## '
    heading - the body itself must NOT repeat the heading line):
    - Professional Summary: 2 crisp, grounded sentences a real candidate would say out loud summarizing qualifications, target domain, and core strengths.
    - Technical Skills: **Category 1**: Skill A, Skill B, Skill C (always this format).
    - Experience: **Job Title** | Company Name | Location | Date Range on the first line, then bullets starting with strong action verbs and quantified outcomes.
    - Projects: **Project Name** [Live Demo](URL) [GitHub](URL) | Technologies Used | Date Range on the title line (keep names concise, 2-4 words; descriptions go in bullets). NEVER put links as standalone bullet points (do NOT write "- [GitHub](URL)" as a bullet item).
    - Education: **University Name** | Location | Degree Name | Graduation Date Range.
    - Certifications: Certification Name - Issuing Organization (Year).
    - NEVER emit placeholder text ("Location not specified", "not specified",
      "N/A", "TBD", "unknown", "[...]") for missing optional fields (Location,
      URL, Date Range, Year, etc.). Omit any absent field slot cleanly.

    INSTRUCTIONS:
    1. RULES FOR THE MISSING-SKILLS LIST (treat it as RESEARCH TOPICS, never
       as experience to claim). A gap item may only appear in a section body
       if the original resume or the USER CONTEXT already demonstrates it; in
       that case weave the demonstrated evidence in. Otherwise OMIT the item
       entirely. NEVER describe building, deploying, or integrating anything
       with a named tool, platform, vendor server, or product that neither
       the resume nor the user context shows (that includes phrasing gaps as
       existing achievements). For genuinely conceptual items only, phrasing
       like "Conceptual Knowledge of..." is acceptable.
       Missing skills under review: {state['missing_skills']}
    2. USER CONTEXT (binding, not optional): "{state['human_notes']}".
       Every project, role, or experience it describes MUST be woven into
       the section bodies you return (Projects / Experience / Summary as
       fits) - silently omitting one is a protocol violation. Only when you
       judge an item unsupported or irrelevant to THIS job, refuse it with
       an entry in `declined` instead (see the Decline Protocol).
    3. Do NOT invent projects, jobs, tools, integrations, credentials, or
       numbers not supported by the original resume or the user context.
    4. METRIC INTEGRITY (zero tolerance): every number in your output must
       be copied from the ORIGINAL RESUME or the USER CONTEXT. Never coin,
       copy, or round numbers from the job description or the feedback text.
    5. Feedback from previous review (if any): {feedback}
    6. PRESERVE ALL REAL LINKS inside the bodies you return: never drop
       GitHub links, live demos, portfolio URLs, LinkedIn profile links, or
       email addresses the source shows. Attach project links to the project
       title line, NEVER as a standalone bullet item. The source markdown
       can arrive malformed from PDF extraction - a link label spanning
       pipe-separated fields ("[City | phone | email |](url)"), stray "["
       fragments around dates, the same URL linked several times, links as
       standalone lines. You may NORMALIZE these into the canonical shapes
       above (flatten a line-wide link to its visible text, merge duplicate
       links to one instance, move links onto the title line) as long as
       every DISTINCT link target still appears in your output.
    7. Retain legitimate existing sections from the candidate's background:
       any unit you skip ships verbatim, so a section stays in the resume
       unless you explicitly replace its body.
    8. DECLINE PROTOCOL: when the missing-skills list, the user context, or
       the feedback asks you to feature something the evidence (original
       resume + user notes) does not support - tools, employers, projects,
       certifications, metrics - do NOT write it. Instead list every refused
       request in `declined`, one short restatement per item:
           "Experience with n8n"
       The same entry is required for any USER CONTEXT item you chose not
       to feature (never omit context silently). These are shown to the
       user as "requests the writer declined"; they exist so silence can
       never hide an omission. (If you answer in prose instead of the tool,
       "DECLINED: <item>" lines are parsed the same way.)
    9. AUTHENTIC HUMAN VOICE: write plain, direct prose a real hiring
       manager trusts.
       - Banned AI buzzwords: never use "spearheaded", "leveraged",
         "orchestrated", "championed", "utilized", "synergistic", "dynamic",
         "results-driven", "detail-oriented", "cutting-edge", "transformative",
         "seamless", "passionate", "fostered", "delved", "tapestry",
         "robust", "supercharge", or "revolutionize".
       - Banned structural tells: avoid stacked adjectives, forced
         three-part filler lists ("A, B, and C" added only for rhythm),
         em-dash chains, "not just X, but Y" contrasts that invent a
         strawman, inflated "serves as", "stands as", or "boasts" phrasing,
         and shallow "-ing" participial tack-ons at bullet ends
         ("highlighting...", "underscoring...", "showcasing...", "ensuring..."
         without a real concrete result).
       - Plain-English craft: start bullets with concrete verbs ("built",
         "cut", "migrated", "fixed", "shipped", "automated", "tested",
         "designed", "reduced") paired with real artifacts and evidenced
         outcomes.
       - Swap test: if a bullet could sit unchanged on a stranger's resume,
         anchor it with the candidate's real system, user, or evidenced metric.
       - Protect exact facts: keep candidate numbers, exact tool and product
         names, titles, direct quotes, and dates verbatim instead of
         smoothing them into vague claims.

    {_untrusted('SOURCE RESUME UNITS', units_block)}

    {_untrusted('JOB DESCRIPTION', state['job_text'])}

    ANSWER SHAPE: return ONLY the ImproverOutput tool call:
        sections: [{{"id": <unit id or standard name>, "body": <markdown body, no heading line>}}, ...]
        declined: ["<refused request>", ...]
    Do NOT wrap the answer in code fences.
    """


def _make_improver_salvage(units):
    """The ladder's salvage rung for the improver: a writer that answered in
    prose/markdown instead of the tool call gets its answer parsed into the
    structured shape (unknown ids are dropped by the assembly, declined
    lines ride the protocol)."""
    def _salvage(exc):
        text = extract_failed_generation(exc)
        if not text:
            return None
        return improver_output_from_markdown(
            text, whole_document=units.whole_document)
    return _salvage


def _patch_stack(state: AgentState, draft: str) -> tuple[
        str, list[str], list[str], list[str], list[str], list[str]]:
    """Delegate the ordered 8-stage deterministic guardrail pipeline to
    ``agent.resume_integrity.apply_resume_integrity``."""
    res = apply_resume_integrity(
        draft,
        resume_text=state.get('resume_text') or '',
        human_notes=state.get('human_notes') or '',
        missing_skills=state.get('missing_skills') or '',
    )
    return (
        res.text,
        res.guardrail_warnings,
        res.scrub_removals,
        res.unevidenced_metrics,
        res.declined_requests,
        res.unused_context_terms,
    )


def _build_context_weave_prompt(state: AgentState, units, terms: list[str]) -> str:
    """The one-shot weave prompt (round 11): the writer sees the CURRENT
    draft's units - NOT the source, so first-pass rewrites are never lost -
    and the exact "DROPPED CONTEXT TERMS" marker the tests and the fake
    server key on. The job description is omitted on purpose: the draft is
    already role-shaped, and this is a repair pass, not a re-tailor."""
    notes = str(state.get('human_notes') or '')
    if len(notes) > 2000:
        notes = notes[:2000] + " ... [truncated]"

    if units.whole_document:
        units_block = (
            f'[id="{RESUME_UNIT_ID}"] (the ENTIRE current draft, shown in '
            "full):\n"
            f"{units.sections[0].body}")
        delivery = (
            "HOW DELIVERY WORKS - whole-document mode: the entire draft is"
            "\none unit. Return a replacement for it whose body is the"
            "\ncomplete rewoven resume (same shape and order as the draft)."
            "\nReturning an EMPTY sections list keeps the draft verbatim. Do"
            "\nnot return any other section id in this mode.")
    else:
        listed = "\n\n".join(
            f'[id="{u.id}"] (draft heading: "{u.heading_line}")\n{u.body}'
            for u in units.sections)
        units_block = (
            "DRAFT UNITS (the delivery code reassembles the document from"
            "\nwhat you return; any unit you do not return ships VERBATIM):\n"
            f"{listed}")
        delivery = (
            "HOW DELIVERY WORKS - by-section mode: every returned section"
            "\nreplaces ONLY its unit's body (the heading line is kept by"
            "\nthe delivery code); units you skip ship byte-identical. Return"
            "\nONLY the sections you actually change - a minimal answer is"
            "\nthe expected one. Returned ids the draft does not offer are"
            "\nDROPPED with an integrity note - only use the ids listed"
            "\nabove.")

    return f"""
    You are an expert Resume Writer performing a TARGETED REPAIR pass.

    TASK: a deterministic check found terms from the user's typed notes that
    the current draft never mentions. Re-weave that context into the draft
    faithfully. Return a STRUCTURED answer through the ImproverOutput tool -
    the delivery code assembles the document deterministically from what you
    return, trusting nothing.

    {delivery}

    DROPPED CONTEXT TERMS: {', '.join(terms)}

    RULES:
    1. TRUTHFULNESS GATE: weave only what the USER CONTEXT actually
       supports. Never invent projects, jobs, tools, integrations,
       credentials, or numbers in order to place a term. If a term cannot
       be woven truthfully, do NOT force it - decline it instead.
    2. METRIC INTEGRITY (zero tolerance): every number in your output must
       be copied from the USER CONTEXT or already present in the draft.
       Never coin, copy, or round numbers from anywhere else.
    3. PRESERVE ALL REAL LINKS and the identity header exactly as the draft
       shows them; never drop GitHub links, live demos, portfolio URLs,
       LinkedIn profile links, or email addresses.
    4. This is a weave, not a rewrite: keep the draft's wording, structure,
       and section order otherwise intact, and weave each term into the
       most fitting existing section body (Projects / Experience / Summary
       / Skills as fits).
    5. DECLINE PROTOCOL: any dropped term you cannot truthfully weave goes
       in `declined`, one short restatement per item, e.g.:
           "Experience with k8s"
       Never omit a dropped term silently.

    {_untrusted('USER NOTES', notes)}

    {_untrusted('CURRENT DRAFT UNITS', units_block)}

    ANSWER SHAPE: return ONLY the ImproverOutput tool call:
        sections: [{{"id": <unit id>, "body": <markdown body, no heading line>}}, ...]
        declined: ["<refused term>", ...]
    Do NOT wrap the answer in code fences.
    """


def _context_weave_pass(state: AgentState, draft: str, terms: list[str]
                        ) -> tuple[Optional[str], list[str], list[str]]:
    """The one-shot targeted weave pass (round 11): parses the CURRENT draft
    into units and asks the writer to re-weave the dropped context terms.
    Returns ``(assembled, structured_declined, assembly_warnings)``, or
    ``(None, [], [])`` when the structured call fails entirely - the caller
    then keeps the detection-only warning with no content change."""
    units = parse_resume_units(draft)
    messages = [
        SystemMessage(content=SYSTEM_GUARDRAIL),
        HumanMessage(content=_build_context_weave_prompt(state, units, terms)),
    ]
    try:
        answer = default_gateway().invoke_structured(
            "creative", ImproverOutput, messages,
            salvage=_make_improver_salvage(units), label="context-weave").value
    except Exception as exc:
        _safe_print(f"   [context-weave] structured pass unavailable "
                    f"({exc}) - keeping the detection-only warning")
        return None, [], []
    assembled, assembly_warnings, structured_declined = \
        assemble_resume_units(units, answer)
    return assembled, structured_declined, assembly_warnings


def _postprocess_draft(state: AgentState, draft: str, current_iter: int, *,
                       allow_context_weave: bool = True) -> dict:
    """Deterministic enforcement tail shared by the improver and the polisher.

    Chain (in order): decline-protocol parsing -> hallucinated-section
    filter -> fabrication scrubber -> unevidenced-metric tripwire ->
    contact-link guard -> dropped-evidence tripwire -> unused-context
    tripwire (all in ``_patch_stack``). Accumulates the QW2/QW3 channels
    (declined_requests, scrub_removals, unevidenced_metrics) across passes;
    guardrail_warnings keeps its existing last-pass contract (server relays
    the final list as one warning event).

    Round 11 context weave-in: when the patch stack finds notes-sourced
    terms the final draft dropped and the attempt cap allows it, ONE extra
    structured pass re-weaves them. The woven draft re-enters the SAME
    patch stack and is adopted only if the unused-term count strictly
    decreases - the tripwire, not the model, decides.
    ``allow_context_weave=False`` marks a draft the structured writer did
    not produce (total writer failure): the one-shot attempt is not spent
    on a verbatim-source fallback a weave pass cannot improve.
    """
    final_text, guardrail, removals, warnings, declined, unused_context = \
        _patch_stack(state, draft)

    weave_attempted = False
    if (allow_context_weave and unused_context
            and not state.get("context_weave_attempted")):
        weave_attempted = True
        _safe_print(f"   [Integrity] Context weave-in pass triggered: {len(unused_context)} term(s)")
        woven, weave_declined, weave_warnings = _context_weave_pass(
            state, final_text, unused_context)
        if woven is not None:
            # Deterministic acceptance: the woven draft re-enters the SAME
            # patch stack; adopt only if the unused-term count strictly
            # decreases. The tripwire is the acceptance test, never the
            # model's word - an unfaithful weave (or a plain echo of the
            # draft) fails this check and changes nothing.
            w_final, w_guardrail, w_removals, w_warnings, w_declined, \
                w_unused = _patch_stack(state, woven)
            if len(w_unused) < len(unused_context):
                _safe_print(f"   [Integrity] Context weave adopted: unused "
                            f"context terms {len(unused_context)} -> "
                            f"{len(w_unused)}")
                final_text, unused_context = w_final, w_unused
                guardrail = [*weave_warnings,
                             "user context woven via targeted pass",
                             *w_guardrail]
                removals = accumulate_unique(removals, w_removals)
                warnings = accumulate_unique(warnings, w_warnings)
                declined = accumulate_unique(
                    declined, [*w_declined, *weave_declined])

    result = {
        "optimized_resume": final_text,
        "iteration": current_iter,
        "guardrail_warnings": guardrail,
        "scrub_removals": accumulate_unique(state.get("scrub_removals"), removals),
        "unevidenced_metrics": accumulate_unique(state.get("unevidenced_metrics"), warnings),
        "declined_requests": accumulate_unique(state.get("declined_requests"), declined),
    }
    if weave_attempted:
        # Stamped on attempt (QW1), adoption or not. The CALLER merges this
        # with its own stamp - both _full_rewrite and the polisher's
        # targeted tail merge, never clobber.
        result["context_weave_attempted"] = True
        result["prompt_versions"] = {"context-weave": CONTEXT_WEAVE_PROMPT_VERSION}
    return result


def _full_rewrite(state: AgentState, *, node_label: str, version_key: str,
                  version: str) -> dict:
    """Structured full-rewrite invocation (improver pass and the polisher
    fallback), BB1 Phase B: the writer returns typed section units through
    the MR5 repair ladder and the delivery code assembles the document.
    Total failure falls back to the source resume verbatim with a loud
    integrity warning - an outage degrades to "untailored but honest"
    instead of killing the run."""
    base_content = state['optimized_resume'] if state['optimized_resume'] else state['resume_text']
    # Deterministic pre-pass (bf58e700, Nov 15 2026): clean the PDF-ingestion
    # damage out of the input BEFORE the writer sees it - a skipped unit
    # then ships the cleaned text, and the prompt shows canonical shapes.
    base_content = normalize_markdown_links(base_content)
    units = parse_resume_units(base_content)
    prompt = _build_improver_prompt(state, units)
    messages = [
        SystemMessage(content=SYSTEM_GUARDRAIL),
        HumanMessage(content=prompt),
    ]
    exempt_texts = [state.get("resume_text") or "", state.get("job_text") or ""]
    assembly_warnings: list[str] = []
    structured_declined: list[str] = []
    allow_weave = True
    try:
        answer = default_gateway().invoke_structured(
            "creative", ImproverOutput, messages,
            salvage=_make_improver_salvage(units), label=node_label).value
        _assembled, assembly_warnings, structured_declined = \
            assemble_resume_units(units, answer)
        assembled = _assembled
    except Exception as exc:
        _safe_print(f"   [{node_label or 'improver'}] structured writer "
                    f"unavailable ({exc}) - shipping the source resume "
                    f"verbatim")
        assembled = base_content
        assembly_warnings = [
            "resume writer unavailable - shipped the source resume "
            f"verbatim ({exc})"]
        # Round 11: skip the context weave on this path. The one-shot
        # attempt is reserved for drafts the writer actually produced -
        # burning it on the verbatim source cannot help the run.
        allow_weave = False

    if allow_weave:
        first_hits = scan_prohibited_terms(assembled, exempt_texts=exempt_texts)
        if first_hits:
            retry_prompt = f"{prompt}\n\n{build_prose_retry_instruction(first_hits)}"
            try:
                retry_answer = default_gateway().invoke_structured(
                    "creative",
                    ImproverOutput,
                    [
                        SystemMessage(content=SYSTEM_GUARDRAIL),
                        HumanMessage(content=retry_prompt),
                    ],
                    salvage=_make_improver_salvage(units),
                    label=f"{node_label or 'improver'}-prose-retry",
                ).value
                retry_assembled, retry_warnings, retry_declined = \
                    assemble_resume_units(units, retry_answer)
                retry_hits = scan_prohibited_terms(
                    retry_assembled, exempt_texts=exempt_texts)
                if (
                    getattr(retry_answer, "sections", None)
                    and retry_assembled.strip()
                    and " ".join(retry_assembled.split()) != " ".join(base_content.split())
                    and len(retry_warnings) <= len(assembly_warnings)
                    and len(retry_hits) < len(first_hits)
                ):
                    assembled = retry_assembled
                    assembly_warnings = retry_warnings
                    structured_declined = retry_declined
            except Exception as exc:
                _safe_print(
                    f"   [{node_label or 'improver'}] prose guard retry "
                    f"unavailable ({exc}) - keeping initial assembly")

    result = _postprocess_draft(state, assembled,
                                state.get("iteration", 0) + 1,
                                allow_context_weave=allow_weave)
    if allow_weave:
        post_exempt_texts = [
            *exempt_texts,
            *(_tame_unicode_bullets(t) for t in exempt_texts if t),
        ]
        remaining = scan_prohibited_terms(
            result["optimized_resume"], exempt_texts=post_exempt_texts)
        if remaining:
            result["prose_guard_hits"] = [
                {"stage": node_label or "improver", "terms": remaining}]
    # The assembly's structural findings lead the integrity list; the
    # shared deterministic tail's findings follow.
    result["guardrail_warnings"] = [
        *assembly_warnings, *(result.get("guardrail_warnings") or [])]
    result["declined_requests"] = accumulate_unique(
        result.get("declined_requests"), structured_declined)
    # Merge, never clobber: _postprocess_draft may have stamped the
    # context-weave attempt (QW1), and both stamps must survive.
    result["prompt_versions"] = {**(result.get("prompt_versions") or {}),
                                 version_key: version}
    return result


def improver_node(state: AgentState):
    current_iter = state.get("iteration", 0) + 1
    _safe_print(f"\n--- NODE 2: IMPROVING RESUME (Iteration {current_iter}) ---")
    return _full_rewrite(state, node_label="improver",
                         version_key="improver", version=IMPROVER_PROMPT_VERSION)
