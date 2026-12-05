"""NODE 2b: Polisher - the second (and final) rewriter pass.

Two modes:

- Section-targeted (default): the reviewer's structured ``sections`` answer
  names the drafts' own sections the feedback addresses; each of those gets
  ONE small rewrite call, and the results are merged back into the draft
  deterministically (agent/helpers.py ``merge_rewritten_sections``) - code
  builds the document, the model only rewrites a section. Typical feedback
  touches 1-2 sections, so a pass drops from a ~40 s whole-document rewrite
  to a few seconds, and whole-document drift (Nov 8 run 539f7c1d: the
  polisher edition dropped the Aegis header while keeping fabricated lines)
  becomes structurally impossible: untouched sections are byte-identical.

- Full-rewrite (fallback): the improver's structured units path (BB1
  Phase B: typed section replacements, code-assembled delivery) is reused
  verbatim whenever the feedback has no surgically addressable section
  (empty ``sections``, cross-cutting targets like "formatting", or a draft
  whose headers do not match the vocabulary). Best-of guard in ats_check
  still caps regressions.
"""
import contextvars
import time
from concurrent.futures import ThreadPoolExecutor

from ..ats import compute_ats_match
from ..state import AgentState, SYSTEM_GUARDRAIL, _untrusted
from .. import llms as _llms
from ..helpers import (_safe_print, _strip_code_fences, _safe_truncate,
                       split_markdown_sections, canonical_feedback_section,
                       merge_rewritten_sections, markdown_link_targets)
from .improver import _full_rewrite, _postprocess_draft
from langchain_core.messages import HumanMessage, SystemMessage

# Full mode rides the improver's structured units path (improver@4, BB1
# Phase B); the version below marks the polisher's own decision (which mode
# shipped) for the prompt_versions stamp.
# polisher-target@2 (round 7, Nov 12 2026): section rewrites must keep
# claims the USER CONTEXT supports - a targeted rewrite of the section
# holding the pasted context's bullets could otherwise drop them silently.
POLISHER_FULL_VERSION = "polisher-full@1"
POLISHER_TARGET_VERSION = "polisher-target@2"

# Hard cap keeps the worst-case pass bound: a reviewer that lists five
# sections on one pass costs five small calls, capped here.
_MAX_TARGETS_PER_PASS = 3

def _extract_call_token_usage(answer) -> dict[str, int]:
    """Extract prompt, completion, and reasoning token counts from an AIMessage."""
    resp_meta = getattr(answer, "response_metadata", None) or {}
    tu = resp_meta.get("token_usage") if isinstance(resp_meta, dict) else None
    usage_meta = getattr(answer, "usage_metadata", None) or {}

    prompt_tok = 0
    comp_tok = 0
    reas_tok = 0

    if isinstance(tu, dict):
        prompt_tok = int(tu.get("prompt_tokens", 0) or 0)
        comp_tok = int(tu.get("completion_tokens", 0) or 0)
        details = tu.get("completion_tokens_details")
        if isinstance(details, dict):
            reas_tok = int(details.get("reasoning_tokens", 0) or 0)

    if isinstance(usage_meta, dict):
        if not prompt_tok:
            prompt_tok = int(usage_meta.get("input_tokens", 0) or 0)
        if not comp_tok:
            comp_tok = int(usage_meta.get("output_tokens", 0) or 0)
        if not reas_tok:
            out_details = usage_meta.get("output_token_details")
            if isinstance(out_details, dict):
                reas_tok = int(
                    out_details.get("reasoning", out_details.get("reasoning_tokens", 0)) or 0
                )

    return {
        "prompt_tokens": prompt_tok,
        "completion_tokens": comp_tok,
        "reasoning_tokens": reas_tok,
    }


def _record_polisher_trace_metadata(
    timings: dict[str, float],
    tokens: dict[str, dict[str, int]] | None = None,
) -> None:
    """Attach per-section polisher timings and token breakdowns to active LangSmith metadata."""
    payload: dict = {"polisher_section_timings_s": dict(timings)}
    if tokens is not None:
        payload["polisher_section_tokens"] = {k: dict(v) for k, v in tokens.items()}
    try:
        from langsmith.run_helpers import get_current_run_tree
        rt = get_current_run_tree()
        if rt is not None:
            rt.add_metadata(payload)
    except Exception:
        pass


def _rewrite_kept_links(old_body: str, new_body: str) -> bool:
    """Deterministic gate: a section rewrite must not drop markdown link
    TARGETS (project/demo/GitHub URLs) the original body carried - the
    improver's "preserve all real links" contract is enforced in code, not
    trusted to the model. Distinct targets, not instance counts: a broken
    source can link the same URL several times (run bf58e700), and a
    canonical rewrite that merges duplicates loses nothing."""
    return (markdown_link_targets(old_body or "")
            <= markdown_link_targets(new_body or ""))


def _build_section_prompt(state: AgentState, header_line: str, section_body: str,
                          rest_of_draft: str, feedback: str,
                          matched_keywords: list[str] | None = None) -> str:
    kw_hint = (", ".join(matched_keywords[:12]) if matched_keywords else "(none)")
    return f"""
    You are an expert Resume Writer making a SURGICAL REVISION.

    TASK: Rewrite ONLY ONE section of an already-strong resume so it
    addresses the reviewer feedback. Everything else in the resume stays
    exactly as it is.

    REVISION TARGET (return the full replacement of this section only):
    {header_line}

    {_untrusted('CURRENT SECTION TEXT', section_body or '(empty)')}

    REVIEWER FEEDBACK TO ADDRESS:
    "{feedback}"

    MATCHED ATS KEYWORDS TO PRESERVE IN THIS SECTION:
    {kw_hint}

    RULES:
    1. Change as little as possible: keep every TRUE claim, tool, employer,
       project link, and metric the current section shows - including any
       claim the USER CONTEXT below supports. Rephrase,
       re-order, or sharpen only what the feedback asks about.
    2. CONTEXT-AWARE BREVITY & ONE-PAGE BUDGET: the rest of the resume is
       below; do not repeat what other sections already state. If rewriting
       Professional Summary, keep it strictly concise (2-3 sentences, max
       ~55 words) - never expand it into a catalog of project bullets.
    3. TRUTHFULNESS & ATTRIBUTION GATE: the candidate's evidence is the
       ORIGINAL RESUME plus the USER CONTEXT below only. Never add a tool,
       employer, project, credential, or number that evidence does not show,
       and NEVER transfer or merge one project's metrics onto a different
       project or role - keep every achievement paired strictly with the
       specific project/role that produced it. If an improvement would need
       invented or conflated content, skip it and keep the original wording.
    4. Keep the draft's markdown conventions (bullets start with "- ",
       links live inline in the text, no code fences, no new sections).
    5. NEVER emit placeholder text ("Location not specified", "not specified",
       "N/A", "TBD", "unknown", "[...]") for missing optional fields like Location
       or Date Range; omit any absent field slot cleanly.

    REST OF THE RESUME (context only - never rewrite or echo it):
    {rest_of_draft}

    {_untrusted('ORIGINAL RESUME', _safe_truncate(state.get('resume_text') or '', 6000, 'Original resume (polisher)'))}

    USER CONTEXT: {state.get('human_notes') or '(none)'}

    ANSWER SHAPE: return ONLY the replacement for the target section,
    starting with its original header line verbatim, then the rewritten
    body. No code fences, no commentary, no other sections.
    """


def _extract_section_body(response_text: str, header_line: str) -> str | None:
    """Parses a targeted-section rewrite out of the model answer: the body
    after its '## ' header. Returns None when nothing usable came back
    (the caller then refuses the whole merge and falls back)."""
    text = _strip_code_fences(str(response_text)).strip()
    if not text:
        return None
    blocks = split_markdown_sections(text)
    target = canonical_feedback_section(
        header_line[3:] if header_line.startswith("## ") else header_line)
    for _canon, _line, body in blocks:
        if _canon is not None and _canon == target:
            return body
    # A single-body answer without a header still counts: the model was
    # told to start with the header, but code decides from what arrived.
    if "##" not in text and len(blocks) == 0:
        return text
    return None


def polisher_node(state: AgentState):
    current_iter = state.get("iteration", 0) + 1
    feedback = (state.get("feedback") or "").strip()

    draft = state.get("optimized_resume") or ""
    wanted: list[str] = []
    for raw in (state.get("feedback_sections") or []):
        canon = canonical_feedback_section(raw)
        if canon and canon not in wanted:
            wanted.append(canon)
    if len(wanted) > _MAX_TARGETS_PER_PASS:
        _safe_print(f"   [Polish] {len(wanted)} sections requested - keeping first "
                    f"{_MAX_TARGETS_PER_PASS}.")
        wanted = wanted[:_MAX_TARGETS_PER_PASS]

    # Intersect with the draft's actual headers; unknown/cross-cutting names
    # cannot be merged surgically and simply do not count as targets.
    blocks = split_markdown_sections(draft)
    by_canon: dict[str, tuple[str, str]] = {}
    for canon, header_line, body in blocks:
        if canon is not None and canon not in by_canon:
            by_canon[canon] = (header_line, body)
    targets = [(c, *by_canon[c]) for c in wanted if c in by_canon]

    if not feedback or not targets:
        reason = ("reviewer feedback is empty" if not feedback
                  else "no feedback section matches the draft headers")
        _safe_print(f"   [Polish] Full-rewrite pass ({reason}).")
        return _full_rewrite(state, node_label="polisher",
                             version_key="polisher",
                             version=POLISHER_FULL_VERSION)

    _safe_print(f"--- NODE 2b: POLISHING (targeted: {len(targets)} section(s)) "
                f"(Iteration {current_iter}) ---")  # Item 10: section names not logged

    # Context of everything that must NOT be rewritten (given to the model so
    # it avoids repeating what other sections already state - the sections
    # themselves are off-limits by construction: only targeted bodies merge).
    rest = "\n\n".join(f"{h}\n{b}" for c, h, b in blocks
                       if c not in {t[0] for t in targets})

    job_text = state.get("job_text") or ""

    def _rewrite_one(target: tuple[str, str, str]) -> tuple[str, str, str, str, float, dict[str, int]]:
        canon, header_line, section_body = target
        t0 = time.perf_counter()
        matched_kws: list[str] = []
        if job_text.strip():
            sec_match = compute_ats_match(job_text, f"{header_line}\n{section_body}")
            matched_kws = [
                r["keyword"] for r in (sec_match.get("keywords") or [])
                if r.get("found")
            ]
        model = _llms.polisher_model() if hasattr(_llms, "polisher_model") else _llms.llm_creative
        answer = model.invoke([
            SystemMessage(content=SYSTEM_GUARDRAIL),
            HumanMessage(content=_build_section_prompt(
                state, header_line, section_body, rest, feedback,
                matched_keywords=matched_kws)),
        ])
        elapsed_s = round(time.perf_counter() - t0, 3)
        tok_usage = _extract_call_token_usage(answer)
        return canon, header_line, section_body, str(answer.content), elapsed_s, tok_usage

    rewrites: dict[str, str] = {}
    if len(targets) == 1:
        raw_results = [_rewrite_one(targets[0])]
    else:
        with ThreadPoolExecutor(max_workers=min(len(targets), _MAX_TARGETS_PER_PASS)) as pool:
            futures = [
                pool.submit(contextvars.copy_context().run, _rewrite_one, target)
                for target in targets
            ]
            raw_results = [future.result() for future in futures]

    section_timings: dict[str, float] = {}
    section_tokens: dict[str, dict[str, int]] = {}
    for canon, header_line, section_body, raw_content, elapsed_s, tok_usage in raw_results:
        section_timings[canon] = elapsed_s
        section_tokens[canon] = tok_usage
        body = _extract_section_body(raw_content, header_line)
        if body is None:
            _safe_print("   [Polish] No usable rewrite returned for this section.")  # Item 10: section name not logged
        elif not _rewrite_kept_links(section_body, body):
            # Link-dropping rewrite is refused deterministically: keep the
            # original section rather than lose a project/demo URL.
            _safe_print("   [Polish] Rewrite dropped links - keeping original.")  # Item 10
        else:
            rewrites[canon] = body

    _record_polisher_trace_metadata(section_timings, section_tokens)
    _safe_print(
        f"   [Polish] Per-section timings ({len(section_timings)}): "
        + ", ".join(f"{sec}={dur:.3f}s" for sec, dur in section_timings.items())
    )
    _safe_print(
        f"   [Polish] Per-section tokens ({len(section_tokens)}): "
        + ", ".join(
            f"{sec}(prompt={u['prompt_tokens']}, completion={u['completion_tokens']}, reasoning={u['reasoning_tokens']})"
            for sec, u in section_tokens.items()
        )
    )

    merged, replaced = merge_rewritten_sections(draft, rewrites)
    if not replaced:
        # Refused merge (unknown shape / duplicate headers / empty answers):
        # fall through to the full-rewrite pass so the iteration is never lost.
        _safe_print("   [Polish] Targeted merge refused - falling back to full rewrite.")
        full_out = _full_rewrite(state, node_label="polisher",
                                 version_key="polisher",
                                 version=POLISHER_FULL_VERSION)
        return {**full_out, "polisher_timings": section_timings,
                "polisher_token_usage": section_tokens}

    _safe_print(f"   [Polish] Merged {len(replaced)} rewritten section(s): "
                f"{', '.join(replaced)}.")
    post = _postprocess_draft(state, merged, current_iter)
    # Merge, never clobber: _postprocess_draft may have stamped the
    # context-weave attempt (QW1), and both stamps must survive.
    return {**post,
            "polish_sections_targeted": replaced,
            "polisher_timings": section_timings,
            "polisher_token_usage": section_tokens,
            "prompt_versions": {**(post.get("prompt_versions") or {}),
                                "polisher": POLISHER_TARGET_VERSION}}
