"""Two-step pipeline runners ported from the legacy Gradio app (app.py).

Framework-agnostic sync generators that drive the interactive LangGraph
graph (``agent_app``) with identical semantics to the Gradio handlers, so
the FastAPI SSE layer and the Next.js frontend share the same flow:

- Step 1 runs loader -> scanner, then the graph INTERRUPTS before the
  Improver (first-class human-in-the-loop checkpoint). The scanner's
  missing-skills output is returned for the review/edit box.
- Step 2 resumes the interrupted thread: if Step 1 was skipped it first
  runs loader -> scanner up to the interrupt, injects the user's edited
  notes via ``update_state`` (probe-calibrated Nov 11: providing the notes
  as graph INPUT re-enters the graph from the entry point - one wasted
  fast-model call, and the re-run scanner clobbers the user's gap lines),
  then resumes with a PINNED root run id so pipeline feedback records
  attach to the exact LangSmith trace. Trace visibility of the injection
  is restored by the ``notes_injection`` side run (MR3) whose input is the
  split notes payload.

MR3 (durable, reattachable runs): both runners are wrapped by
``_recorded`` so every attempt is tracked in the ``run_store`` ledger
(status / per-step progress / step-1 chips / errors / done-run result
payloads). Mid-pipeline leftovers from a crashed attempt are never
resumed where they stopped - they are rewound to the human-review
checkpoint with every per-run channel reset, which fixes the stale-ATS
snapshot (shipped ATS 56.2 while the shipped resume recomputed to
37.5/43.8) and the 7.4s band-aid stitch on live runs 29afd91b /
62725081.
"""

import functools
import inspect
import re
import time
import traceback
from pathlib import Path
from typing import Iterator
from uuid import uuid4

from langchain_core.runnables import RunnableLambda

from agent import TRACE_CALLBACKS, agent_app
from agent import config as agent_config
from agent.helpers import _safe_truncate
from agent.html_render import DEFAULT_THEME, THEMES
from agent.llms import groq_key_override
from agent.posting_guard import summarize_findings
from agent.provider import RateLimitTracker, TokenUsageTracker
from agent.tracing import (
    candidate_name_hint,
    log_pipeline_feedback,
    log_rate_limit_metadata,
    register_known_name,
)
from agent.url_fetch import job_url_preflight_error
from server import profile_store, run_store

# Redacted-tracing callbacks go with every invoke (empty list = tracing off)
_INVOKE_CONFIG_BASE = {"callbacks": TRACE_CALLBACKS}

# Per-node status messages for the streaming pipeline view
NODE_STATUS = {
    "loader": "Loading documents...",
    "scanner": "Scanning for skill gaps...",
    "improver": "Improving resume...",
    "polisher": "Polishing draft with review feedback...",
    "reviewer": "Reviewer is grading the draft...",
    "ats_check": "Computing ATS keyword match...",
    "cover_letter": "Writing cover letter...",
    "interview_prep": "Preparing interview questions...",
    "pdf_exporter": "Exporting documents...",
}

# Artifact kind -> state key (only kinds whose file exists are reported)
_ARTIFACT_KINDS = {
    "resume-pdf": "resume_pdf_path",
    "cover-pdf": "cover_letter_pdf_path",
    "resume-docx": "resume_docx_path",
    "resume-tex": "resume_tex_path",
    # Round 14: the adopted page html persisted by the HTML export path -
    # the print preview IS the shipped PDF's source page.
    "resume-html": "resume_html_path",
}


def _thread_config(thread_id: str, run_id: str | None = None,
                   callbacks: list | None = None) -> dict:
    """RunnableConfig for one graph segment.

    run_id (optional) pins the ROOT run id of the segment's trace: LangGraph
    reads config['run_id'] for the root run, so pipeline feedback records can
    target a known trace root instead of scraping the tracer's run tree.
    callbacks (optional) EXTENDS the trace callbacks with per-run handlers
    (MR5: the TokenUsageTracker); the shared TRACE_CALLBACKS list is never
    mutated - a fresh list is built.
    """
    cfg = dict(_INVOKE_CONFIG_BASE)
    cfg["configurable"] = {"thread_id": thread_id}
    if run_id:
        cfg["run_id"] = run_id
    if callbacks:
        cfg["callbacks"] = [*callbacks, *TRACE_CALLBACKS]
    return cfg


def _recovery_reset() -> dict:
    """Per-run channels cleared for a mid-pipeline recovery (MR3).

    A crashed attempt leaves its scoring snapshot (best_result / score /
    ats_*) in the checkpoint; resuming from there ships the stale numbers
    with whatever the recovery produced. Recovery rewinds to the human
    checkpoint and resets every per-run channel so the redone segment
    recomputes scoring on ITS OWN drafts. Loader outputs (resume_text /
    job_text / output_dir / request_id) are deliberately kept: the
    uploaded temp file is already deleted when recovery runs, so the
    checkpointed parsed text is the only durable copy. prompt_versions is
    not reset - it is reducer-merged (cannot be cleared) and its stamps
    are re-emitted identically by the re-run nodes.
    """
    return {
        "optimized_resume": "", "feedback": "", "score": 0,
        "llm_quality_score": 0, "ats_percentage": 0.0,
        "review_failed": False, "iteration": 0, "ats_result": "",
        "best_result": {}, "cover_letter": "", "interview_questions": "",
        "resume_pdf_path": "", "cover_letter_pdf_path": "",
        "resume_docx_path": "", "resume_tex_path": "",
        "resume_html_path": "",
        "resume_pages": 0, "resume_compacted": False,
        "page_overflow_warning": "", "guardrail_warnings": [],
        "pdf_checks": [], "trim_suggestions": [],
        "render_engine": "",
        "scrub_removals": [], "unevidenced_metrics": [],
        "declined_requests": [], "requirement_matches": [],
        "bullet_impact": [], "bullet_sources": [],
        "feedback_sections": [], "polish_sections_targeted": [],
        "cover_letter_metrics": [],
        "cover_letter_unevidenced_tools": [],
        "human_notes": "", "missing_skills": "",
    }


def _trace_notes_injection(session: str, human_notes: str,
                           missing_skills: str) -> None:
    """MR3: a real traced side run whose INPUT is the injected notes payload.

    ``update_state`` is not a runnable invocation, so the state write never
    reaches LangSmith - which blinded post-run forensics on every resumed
    invoke (runs 29afd91b / 62725081: "what did the user actually ask
    for?" was unanswerable from the trace). This side run closes that gap:
    it carries the split notes (evidence + gap lines) as its input,
    PII-redacted by the tracer's ``hide_inputs`` hook like every other run,
    and is named for project-level filtering. Tracing disabled (tests,
    air-gapped) -> silent no-op; any failure is non-fatal by contract.
    """
    if not TRACE_CALLBACKS:
        return
    try:
        RunnableLambda(lambda _: {"written": True},
                       name="notes_injection").invoke(
            {"session": session,
             "human_notes": human_notes,
             "missing_skills": missing_skills},
            config={"callbacks": list(TRACE_CALLBACKS)},
        )
    except Exception as exc:
        print(f"[Tracing] notes-injection side run failed (non-fatal): {exc}")


def _recorded(runner):
    """MR3: records a runner's lifecycle into the durable runs ledger.

    The session id is normalized here (generated when absent) so the row
    exists from the first event; the runner's fresh-session switch
    (completed-thread reuse) re-points the recording and marks the
    superseded row. Events pass through untouched; errors, crashes, and
    client disconnects are RECORDED, never masked. Ledger failures are
    non-fatal by contract (run_store prints and continues)."""
    @functools.wraps(runner)
    def wrapper(*args, **kwargs):
        bound = inspect.signature(runner).bind(*args, **kwargs)
        bound.apply_defaults()
        session = str(bound.arguments.get("session") or uuid4())
        bound.arguments["session"] = session
        run_store.start(session, "step1" if runner is _stream_step1 else "step2")
        gen = runner(*bound.args, **bound.kwargs)
        try:
            for event in gen:
                etype = event.get("type")
                if etype == "session" and event.get("session"):
                    run_store.supersede(
                        session,
                        "Superseded - a fresh session was started because"
                        " this one already held a completed run.")
                    session = event["session"]
                    run_store.start(session, "step2")
                elif etype == "status" and event.get("node"):
                    run_store.step(session, event["node"])
                elif etype == "done":
                    run_store.finish_scan(
                        session, str(event.get("missing_skills") or ""))
                elif etype == "result":
                    run_store.finish(session, event)
                elif etype == "error":
                    run_store.fail(session, str(event.get("message") or "error"))
                yield event
        except GeneratorExit:
            # Client disconnected mid-stream: the LLM work stops at the next
            # checkpoint and the row must not linger as 'running' (it would
            # only be fixed by the next backend restart).
            run_store.fail(session,
                           "Client disconnected mid-run - run Step 2 again.")
            raise
        except Exception as exc:  # backstop: record, never mask
            run_store.fail(session, f"Pipeline crashed: {exc}")
            raise
    return wrapper


def _capped_job_description(job_input: str) -> str:
    """Input cap (the Dossier study's MAX_POSTING_CHARACTERS pattern): URL
    fetches are already truncated in ``agent.url_fetch``; PASTED job
    descriptions were not. One deterministic cap at the stream entry so both
    steps, the ledgers, and the profile store see the same text."""
    return _safe_truncate(job_input, agent_config.MAX_JOB_CHARS,
                          "Job description")


def _pipeline_timeout_message() -> str:
    """The pipeline-level timeout message: exactly what is enforced and how
    the user is told to retry (Item 8)."""
    return (f"Pipeline timed out after "
            f"{agent_config.MAX_PIPELINE_TIMEOUT_SECONDS}s (total pipeline "
            "limit); retry from Step 1.")


def _check_pipeline_deadline(deadline: float) -> bool:
    """True when the run's total deadline is exceeded (Item 8)."""
    return time.monotonic() > deadline


def _initial_inputs(job_input: str, resume_source: str) -> dict:
    return {
        "job_description": job_input.strip(),
        "original_resume": resume_source,
        "human_notes": "", "missing_skills": "",
        "resume_text": "", "job_text": "", "optimized_resume": "",
        "feedback": "", "score": 0, "iteration": 0,
        "llm_quality_score": 0, "ats_percentage": 0.0, "review_failed": False,
        "cover_letter": "", "interview_questions": "", "ats_result": "",
        "resume_pdf_path": "", "cover_letter_pdf_path": "",
        "resume_docx_path": "", "resume_tex_path": ""
    }


def resolve_resume_source(resume_path: str | None, resume_text: str | None):
    """File takes priority over pasted text (same policy as the Gradio app)."""
    if resume_path:
        return resume_path
    if resume_text and resume_text.strip():
        return resume_text.strip()
    return None


def premask_resume_name(resume_source) -> None:
    """Registers the candidate name parsed from a PASTED resume before any
    graph run is traced, so even the loader run's own input mask is complete.
    (PDF/DOCX uploads pass a file path here - no content, nothing to mask;
    the loader registers their names after parsing.)"""
    try:
        register_known_name(candidate_name_hint(resume_source))
    except Exception as exc:  # masking must never block the pipeline
        print(f"[PII] name pre-registration skipped: {exc}")


def _status(message: str, node: str | None = None) -> dict:
    info = {"type": "status", "message": message}
    if node:
        info["node"] = node
        info["node_state"] = "running"
    return info


def _posting_warning(findings: list) -> str:
    """One banner line for the posting-integrity gate's findings."""
    return ("Job posting integrity: " + summarize_findings(findings)
            + " flagged in the posting. Hidden content and invisible "
              "characters were stripped before analysis; review the posting "
              "before trusting its requirements.")


def _stream_step1(job_description: str, resume_source: str,
                  session: str | None, groq_api_key: str | None = None) -> Iterator[dict]:
    """Step 1: loader -> scanner, interrupt before the improver.

    groq_api_key (optional) honors a client-supplied Groq key (browser
    extension BYOK): every LLM call inside the segment binds to it instead of
    the server's GROQ_API_KEY.

    Yields dict events; the final one is
    ``{"type": "done", "session", "missing_skills"}``.
    """
    if not job_description or not job_description.strip():
        yield {"type": "error", "message": "Please provide a Job Description (text or URL)."}
        return
    if not resume_source:
        yield {"type": "error", "message": "Please upload a resume PDF or paste your resume text."}
        return
    job_description = _capped_job_description(job_description)
    # Item 8: pipeline-level deadline - the total run budget, checked at
    # each stream-event boundary.
    deadline = time.monotonic() + agent_config.MAX_PIPELINE_TIMEOUT_SECONDS

    with groq_key_override(groq_api_key), RateLimitTracker() as rate_limits:
        premask_resume_name(resume_source)
        session = session or str(uuid4())
        usage = TokenUsageTracker()
        step1_run_id = str(uuid4())
        config = _thread_config(session, step1_run_id, callbacks=[usage, rate_limits])

        yield _status("Loading documents...")
        try:
            for update in agent_app.stream(_initial_inputs(job_description, resume_source),
                                           config=config, stream_mode="updates",
                                           subgraphs=False):
                if _check_pipeline_deadline(deadline):
                    yield {"type": "error",
                           "message": _pipeline_timeout_message()}
                    return
                for node, delta in update.items():
                    if node and delta:
                        yield _status(
                            f"{NODE_STATUS.get(node, node + '...')} (step 1 of 2)", node)
            snapshot = agent_app.get_state(config)
            missing = (snapshot.values or {}).get("missing_skills", "")
            posting_findings = (snapshot.values or {}).get(
                "job_posting_findings") or []
            if posting_findings:
                yield {"type": "warning",
                       "message": _posting_warning(posting_findings)}
        except Exception as e:
            traceback.print_exc()
            yield {"type": "error", "message": f"Scan failed: {e}"}
            return

        log_rate_limit_metadata(step1_run_id, rate_limits.totals())
        gap_triage = (snapshot.values or {}).get("gap_triage") or []
        yield {"type": "done", "session": session, "missing_skills": missing,
               "gap_triage": gap_triage,
               "token_usage": usage.totals(),
               "task_usage": usage.task_totals(),
               "rate_limits": rate_limits.totals(),
               "status": "Analysis complete - review & edit the gaps below, then run Step 2."}


def _norm_blocker_key(text: str) -> str:
    """Normalize gap/declined strings so markdown emphasis and spacing dedupe."""
    cleaned = str(text or "").strip()
    cleaned = re.sub(r"^\s*[-*+\u2022]\s+", "", cleaned)
    cleaned = re.sub(r"\*\*([^*]+)\*\*", r"\1", cleaned)
    cleaned = re.sub(r"__([^_]+)__", r"\1", cleaned)
    cleaned = cleaned.replace("**", "").replace("__", "").replace("`", "")
    return re.sub(r"\s+", " ", cleaned).strip().lower()


def _blocker_keys(unfilled_gaps: list[str], declined: list[str]) -> set[str]:
    """Return the deduplicated set of normalized blocker keys."""
    keys: set[str] = set()
    for item in list(unfilled_gaps or []) + list(declined or []):
        norm = _norm_blocker_key(item)
        if norm:
            keys.add(norm)
    return keys


def _compute_ats_ceiling(
    final_state: dict,
    ats_pct: float,
    unfilled_gaps: list[str],
    declined: list[str],
    req_matches: list,
) -> int:
    """Compute realistic ATS ceiling from the weighted ATS keyword point model:
    reachable points = earned points + points of missing keywords with
    evidence in resume_text or human_notes (and not declined) + optional-only
    ("Nice to have") keywords; every other missing keyword counts as blocked.
    """
    from agent.ats import (
        _SYNONYMS,
        _boundary_contains,
        _classify_keyword_tier,
        _flatten_link_targets,
        _is_alnum_tool_token,
        _keyword_found_in_text,
        compute_ats_match,
    )
    from agent.match import (
        _extract_declined_tools,
        extract_optional_only_terms,
        is_optional_requirement,
    )
    from agent.tool_claims import matching_tools

    blocker_keys = _blocker_keys(unfilled_gaps, declined)
    req_gaps = sum(
        1 for r in (req_matches or [])
        if isinstance(r, dict)
        and r.get("status") == "gap"
        and not r.get("optional")
        and not is_optional_requirement(r.get("requirement", ""))
    )

    job_text = final_state.get("job_text") or ""
    ats_keywords = final_state.get("ats_keywords") or []
    if not ats_keywords:
        resume_text = final_state.get("optimized_resume") or ""
        if job_text.strip() and resume_text.strip():
            ats_keywords = compute_ats_match(job_text, resume_text).get("keywords") or []

    total_pts = sum(int(k.get("weight", 1) or 0) for k in ats_keywords if isinstance(k, dict))
    if ats_keywords and total_pts > 0:
        # Exclude missing terms that only appear in optional ("Nice to have")
        # requirement rows unless explicitly declined by the user.
        required_missing_terms: set[str] = set()
        optional_missing_terms: set[str] = set()
        for r in (req_matches or []):
            if not isinstance(r, dict):
                continue
            row_opt = bool(r.get("optional")) or is_optional_requirement(r.get("requirement", ""))
            target = optional_missing_terms if row_opt else required_missing_terms
            for term in (r.get("missing") or []):
                t = str(term or "").strip().lower()
                if t:
                    target.add(t)
        optional_only = (optional_missing_terms - required_missing_terms) | (
            extract_optional_only_terms(job_text) if job_text.strip() else set()
        )

        raw_resume = (final_state.get("resume_text") or "").strip()
        if not raw_resume:
            orig = (final_state.get("original_resume") or "").strip()
            # Guard against original_resume holding only a local path / URL
            if orig and not re.match(r"^(?:https?://|[a-zA-Z]:\\|/)", orig):
                raw_resume = orig
        human_notes = (final_state.get("human_notes") or "").strip()
        evidence_raw = "\n".join(p for p in (raw_resume, human_notes) if p)
        evidence_lower = _flatten_link_targets(
            evidence_raw.replace("\r", " ").replace("\n", " ").replace("\t", " ")
        ).lower()
        canonical_evidence = {t.lower() for t in matching_tools(evidence_lower)}

        declined_blob = "\n".join(_norm_blocker_key(d) for d in declined if d)
        declined_tools = _extract_declined_tools(declined)

        blocked_pts = 0
        for k in ats_keywords:
            if not isinstance(k, dict):
                continue
            kw = str(k.get("keyword") or "").strip().lower()
            if not kw:
                continue
            weight = int(k.get("weight", 1) or 0)
            kw_canon = {t.lower() for t in matching_tools(kw)}
            is_declined = (
                kw in declined_tools
                or bool(kw_canon & declined_tools)
                or (bool(declined_blob) and _keyword_found_in_text(kw, declined_blob)[0])
            )
            if k.get("found"):
                if is_declined:
                    blocked_pts += weight
                continue

            if is_declined:
                blocked_pts += weight
                continue
            if kw in optional_only:
                continue

            if not evidence_lower:
                blocked_pts += weight
                continue

            is_tool = (
                _classify_keyword_tier(kw) == 3
                or _is_alnum_tool_token(kw)
                or bool(kw_canon)
            )
            if is_tool:
                has_evidence = (
                    _boundary_contains(kw, evidence_lower)
                    or any(_boundary_contains(a.lower(), evidence_lower) for a in _SYNONYMS.get(kw, []))
                    or bool(kw_canon & canonical_evidence)
                )
            else:
                has_evidence = _keyword_found_in_text(kw, evidence_lower)[0]

            if not has_evidence:
                blocked_pts += weight

        if blocked_pts <= 0:
            return 100
        raw_ceiling = round(100 * max(0, total_pts - blocked_pts) / total_pts)
        floor_pct = min(99, max(0, round(ats_pct)))
        return min(99, max(floor_pct, raw_ceiling))

    # Minimal unit-test states without ats_keywords or job_text fall back to
    # current ATS% (strictly < 100 while blockers or non-optional req gaps exist).
    if blocker_keys or req_gaps > 0:
        return min(99, max(0, round(ats_pct)))
    return 100


def _compute_ats_potential(
    final_state: dict,
    ats_pct: float,
    unfilled_gaps: list[str],
    declined: list[str],
    req_matches: list[dict],
) -> int:
    """Computes 'potential if you confirm these gaps': earned non-declined
    keyword points plus all non-declined, non-optional missing keyword points,
    divided by total ATS keyword points. Declined tools remain blocked."""
    from agent.ats import _keyword_found_in_text, compute_ats_match
    from agent.match import (
        _extract_declined_tools,
        extract_optional_only_terms,
        is_optional_requirement,
    )
    from agent.tool_claims import matching_tools

    req_gaps = sum(
        1 for r in (req_matches or [])
        if isinstance(r, dict)
        and r.get("status") == "gap"
        and not r.get("optional")
        and not is_optional_requirement(r.get("requirement", ""))
    )

    job_text = final_state.get("job_text") or ""
    ats_keywords = final_state.get("ats_keywords") or []
    if not ats_keywords:
        resume_text = final_state.get("optimized_resume") or ""
        if job_text.strip() and resume_text.strip():
            ats_keywords = compute_ats_match(job_text, resume_text).get("keywords") or []

    total_pts = sum(int(k.get("weight", 1) or 0) for k in ats_keywords if isinstance(k, dict))
    if ats_keywords and total_pts > 0:
        required_missing_terms: set[str] = set()
        optional_missing_terms: set[str] = set()
        for r in (req_matches or []):
            if not isinstance(r, dict):
                continue
            row_opt = bool(r.get("optional")) or is_optional_requirement(r.get("requirement", ""))
            target = optional_missing_terms if row_opt else required_missing_terms
            for term in (r.get("missing") or []):
                t = str(term or "").strip().lower()
                if t:
                    target.add(t)
        optional_only = (optional_missing_terms - required_missing_terms) | (
            extract_optional_only_terms(job_text) if job_text.strip() else set()
        )

        declined_blob = "\n".join(_norm_blocker_key(d) for d in declined if d)
        declined_tools = _extract_declined_tools(declined)

        reachable_pts = 0
        declined_pts = 0
        optional_missing_pts = 0
        for k in ats_keywords:
            if not isinstance(k, dict):
                continue
            kw = str(k.get("keyword") or "").strip().lower()
            if not kw:
                continue
            weight = int(k.get("weight", 1) or 0)
            kw_canon = {t.lower() for t in matching_tools(kw)}
            is_declined = (
                kw in declined_tools
                or bool(kw_canon & declined_tools)
                or (bool(declined_blob) and _keyword_found_in_text(kw, declined_blob)[0])
            )
            if k.get("found"):
                if is_declined:
                    declined_pts += weight
                else:
                    reachable_pts += weight
                continue

            if is_declined:
                declined_pts += weight
            elif kw in optional_only:
                optional_missing_pts += weight
            else:
                reachable_pts += weight

        if declined_pts <= 0 and optional_missing_pts <= 0 and not declined:
            return 100
        raw_potential = round(100 * max(0, reachable_pts) / total_pts)
        if declined_pts > 0 or declined:
            return min(99, max(0, raw_potential))
        floor_pct = min(99, max(0, round(ats_pct)))
        return min(99, max(floor_pct, raw_potential))

    if declined:
        return min(99, max(0, round(ats_pct)))
    if unfilled_gaps or req_gaps > 0:
        return 100
    return 100 if ats_pct >= 100 else max(0, min(100, round(ats_pct)))


_LOW_FIT_ATS_THRESHOLD = 15.0


def _gap_short_label(gap: str, matched_kws: list[str]) -> str:
    """Derive a concise label (e.g. 'MCP', 'n8n', 'Docker') for a gap row."""
    from agent.tool_claims import TOOL_TERMS, _sentence_initial

    cleaned = re.sub(r"^\s*[-*+\u2022]\s+", "", str(gap or "").strip())
    cleaned = re.sub(r"\*\*([^*]+)\*\*", r"\1", cleaned)
    cleaned = re.sub(r"__([^_]+)__", r"\1", cleaned)
    cleaned = cleaned.replace("**", "").replace("__", "").replace("`", "").strip()

    probe = f"gap: {cleaned}"
    tool_hits: list[tuple[int, str]] = []
    seen_canon: set[str] = set()
    for term in TOOL_TERMS:
        if term.canonical in seen_canon:
            continue
        for m in term.pattern.finditer(probe):
            if term.ambiguous and _sentence_initial(probe, m.start()):
                continue
            tool_hits.append((m.start(), term.canonical))
            seen_canon.add(term.canonical)
            break
    if tool_hits:
        tool_hits.sort(key=lambda pair: pair[0])
        return " / ".join(canon for _, canon in tool_hits[:3])

    if matched_kws:
        rendered: list[str] = []
        for kw in matched_kws[:2]:
            m_tok = re.search(rf"(?<![A-Za-z0-9]){re.escape(kw)}(?![A-Za-z0-9])", cleaned, re.IGNORECASE)
            if m_tok:
                tok = m_tok.group(0)
                rendered.append(tok if any(c.isupper() for c in tok) else tok)
            else:
                rendered.append(kw.upper() if len(kw) <= 3 else kw)
        return " / ".join(rendered)

    stripped = re.sub(r"\s*\([^)]*\)\s*$", "", cleaned).strip()
    low = stripped.lower()
    for opener in _CHIP_OPENERS:
        if low.startswith(opener + " "):
            stripped = stripped[len(opener):].strip()
            break
    return stripped[:32].rstrip(" ,;:-") or cleaned[:32]


def _compute_gap_potentials(
    final_state: dict,
    ats_pct: float,
    unfilled_gaps: list[str],
    declined: list[str],
    req_matches: list[dict],
) -> list[dict]:
    """Compute per-gap ATS point values ('MCP: +14') from the ATS point model.

    Declined tools and optional-only ('Nice to have') keywords remain blocked
    (+0 points).
    """
    from agent.ats import _keyword_found_in_text, compute_ats_match
    from agent.match import (
        _extract_declined_tools,
        extract_optional_only_terms,
        is_optional_requirement,
    )
    from agent.tool_claims import matching_tools

    if not unfilled_gaps:
        return []

    job_text = final_state.get("job_text") or ""
    ats_keywords = final_state.get("ats_keywords") or []
    if not ats_keywords:
        resume_text = final_state.get("optimized_resume") or ""
        if job_text.strip() and resume_text.strip():
            ats_keywords = compute_ats_match(job_text, resume_text).get("keywords") or []

    total_pts = sum(int(k.get("weight", 1) or 0) for k in ats_keywords if isinstance(k, dict))
    required_missing_terms: set[str] = set()
    optional_missing_terms: set[str] = set()
    for r in (req_matches or []):
        if not isinstance(r, dict):
            continue
        row_opt = bool(r.get("optional")) or is_optional_requirement(r.get("requirement", ""))
        target = optional_missing_terms if row_opt else required_missing_terms
        for term in (r.get("missing") or []):
            t = str(term or "").strip().lower()
            if t:
                target.add(t)
    optional_only = (optional_missing_terms - required_missing_terms) | (
        extract_optional_only_terms(job_text) if job_text.strip() else set()
    )

    declined_for_gaps: list[str] = []
    missing_raw = str(final_state.get("missing_skills") or "")
    for line in missing_raw.splitlines():
        n_line = _norm_blocker_key(line)
        if n_line.startswith("do not feature") or n_line.startswith("don't feature") or n_line.startswith("dont feature"):
            declined_for_gaps.append(line.strip())

    gap_triage_rows = final_state.get("gap_triage") or []
    unconfirmed_gap_norms: set[str] = set()
    unconfirmed_gap_tools: set[str] = set()
    explicitly_declined_norms: set[str] = set()
    for row in gap_triage_rows:
        if not isinstance(row, dict) or row.get("status") != "needs_user_input":
            continue
        raw_sk = str(row.get("skill") or "")
        norm_sk = _norm_blocker_key(raw_sk)
        if not norm_sk:
            continue
        rsn = str(row.get("reason") or "").strip().lower()
        if "declin" in rsn or "do not feature" in rsn or "removed" in rsn:
            explicitly_declined_norms.add(norm_sk)
        else:
            unconfirmed_gap_norms.add(norm_sk)
            unconfirmed_gap_tools |= {t.lower() for t in matching_tools(f"gap: {raw_sk}")}

    explicit_dnf_tools = _extract_declined_tools(declined_for_gaps + list(explicitly_declined_norms))

    for d in (declined or []):
        nd = _norm_blocker_key(d)
        if not nd:
            continue
        d_tools = {t.lower() for t in matching_tools(f"gap: {d}")}
        is_improver_echo_of_unconfirmed = (
            nd in unconfirmed_gap_norms
            or (bool(d_tools) and d_tools <= (unconfirmed_gap_tools - explicit_dnf_tools))
        )
        if (
            nd.startswith("do not feature")
            or nd.startswith("don't feature")
            or nd.startswith("dont feature")
            or nd in explicitly_declined_norms
            or not is_improver_echo_of_unconfirmed
        ):
            declined_for_gaps.append(d)

    declined_blob = "\n".join(_norm_blocker_key(d) for d in declined_for_gaps if d)
    declined_tools = _extract_declined_tools(declined_for_gaps)

    missing_entries: list[dict] = []
    for k in ats_keywords:
        if not isinstance(k, dict) or k.get("found"):
            continue
        kw = str(k.get("keyword") or "").strip().lower()
        if not kw:
            continue
        weight = int(k.get("weight", 1) or 0)
        kw_canon = {t.lower() for t in matching_tools(f"kw: {kw}")}
        is_declined = (
            kw in declined_tools
            or bool(kw_canon & declined_tools)
            or (bool(declined_blob) and _keyword_found_in_text(kw, declined_blob)[0])
        )
        missing_entries.append({
            "kw": kw,
            "weight": weight,
            "canon": kw_canon,
            "declined": is_declined,
            "optional": kw in optional_only,
        })

    items: list[dict] = []
    for gap in unfilled_gaps:
        gap_norm = _norm_blocker_key(gap)
        gap_canon = {t.lower() for t in matching_tools(f"gap: {gap}")}
        gap_declined = bool(gap_canon & declined_tools) or (
            bool(declined_blob) and gap_norm in {_norm_blocker_key(d) for d in declined_for_gaps if d}
        )
        unlocked_pts = 0
        matched_kws: list[str] = []
        for entry in missing_entries:
            kw = entry["kw"]
            matches_gap = _keyword_found_in_text(kw, gap_norm)[0] or bool(
                entry["canon"] and (entry["canon"] & gap_canon)
            )
            if not matches_gap:
                continue
            matched_kws.append(kw)
            if not entry["declined"] and not entry["optional"] and not gap_declined:
                unlocked_pts += entry["weight"]

        points = round(100 * unlocked_pts / total_pts) if total_pts > 0 and unlocked_pts > 0 else 0
        label = _gap_short_label(gap, matched_kws)
        items.append({
            "skill": gap,
            "label": label,
            "points": points,
            "display": f"{label}: +{points}",
            "keywords": matched_kws,
        })
    return items


def _extract_results(final_state: dict) -> dict:
    """Maps final graph state into the frontend result payload, mirroring the
    Gradio extraction (safe fallbacks, existence-checked artifact files)."""
    artifacts = []
    for kind, key in _ARTIFACT_KINDS.items():
        path = final_state.get(key) or ""
        if path:
            file_path = Path(path)
            # PDFs/DOCX/TEX live in the per-request dir (loader's request_id,
            # independent of the thread session id): the URL segment is the
            # file's actual parent name, validated as a UUID by the endpoint.
            if file_path.exists():
                artifacts.append({
                    "kind": kind,
                    "filename": file_path.name,
                    "url": f"api/v1/artifacts/{file_path.parent.name}/{kind}"
                           f"?file={file_path.name}",
                })
            else:
                print(f"[Warning] Artifact path does not exist: {path}")

    score_val = final_state.get("score", 0)
    ats_pct = final_state.get("ats_percentage", 0)
    review_failed = bool(final_state.get("review_failed"))
    score_label = final_state.get("score_label") or (
        "ATS-only (review unavailable)" if review_failed else ""
    )
    gap_triage = final_state.get("gap_triage") or []
    unfilled_gaps = [
        g.get("skill", "")
        for g in gap_triage
        if isinstance(g, dict) and g.get("status") == "needs_user_input" and g.get("skill")
    ]
    declined = [str(d).strip() for d in (final_state.get("declined_requests") or []) if str(d).strip()]
    req_matches = final_state.get("requirement_matches") or []
    ceiling = _compute_ats_ceiling(final_state, ats_pct, unfilled_gaps, declined, req_matches)
    potential = _compute_ats_potential(final_state, ats_pct, unfilled_gaps, declined, req_matches)
    gap_potentials = _compute_gap_potentials(final_state, ats_pct, unfilled_gaps, declined, req_matches)
    low_fit_warning = bool(float(ats_pct or 0.0) < _LOW_FIT_ATS_THRESHOLD)
    score_class = ("good" if score_val >= agent_config.SCORE_THRESHOLD
                   else "warn" if score_val >= 60 else "bad")
    return {
        "optimized_resume": final_state.get("optimized_resume") or "No resume generated.",
        "score": score_val,
        "score_class": score_class,
        "feedback": final_state.get("feedback") or "No feedback provided.",
        "cover_letter": final_state.get("cover_letter") or "No cover letter generated.",
        "ats_result": final_state.get("ats_result") or "ATS analysis not available.",
        "interview_questions": final_state.get("interview_questions")
        or "No interview questions generated.",
        "ats_percentage": ats_pct,
        "llm_quality_score": int(final_state.get("llm_quality_score") or 0),
        "review_failed": review_failed,
        "score_label": score_label,
        "reviewer_model": final_state.get("reviewer_model") or "",
        "reviewer_method": final_state.get("reviewer_method") or "",
        "reviewer_fallback_used": bool(final_state.get("reviewer_fallback_used")),
        "polish_decision": final_state.get("polish_decision") or "",
        "best_of_decision": final_state.get("best_of_decision") or "",
        "gap_triage": gap_triage,
        "unfilled_gaps": unfilled_gaps,
        "ats_ceiling": ceiling,
        "ats_potential": potential,
        "gap_potentials": gap_potentials,
        "low_fit_warning": low_fit_warning,
        "prompt_prevention_failures": final_state.get("prompt_prevention_failures") or [],
        "artifacts": artifacts,
        # QW3: the integrity channels the results UI renders as a dedicated
        # view (the SSE "integrity check" warning stays as the live banner);
        # QW1/QW2: forensic prompt stamps + the writer's declined requests.
        "removals": final_state.get("scrub_removals") or [],
        "unevidenced_metrics": final_state.get("unevidenced_metrics") or [],
        "declined_requests": final_state.get("declined_requests") or [],
        # Cover-letter integrity scan (live run 22e943c6): the letter's own
        # unevidenced numbers, rendered by the results Integrity tab.
        "cover_letter_metrics": final_state.get("cover_letter_metrics") or [],
        # Nov 20 2026 (run 4afa44cb): tool names deterministically removed
        # from the letter, rendered beside the metric findings in the
        # results Integrity tab.
        "cover_letter_unevidenced_tools":
            final_state.get("cover_letter_unevidenced_tools") or [],
        "prompt_versions": final_state.get("prompt_versions") or {},
        # BB2: which engine produced the resume PDF (html-chromium@1 /
        # latex@1 / xhtml2pdf@1) - the renderer stamp beside the prompt
        # stamps, one lookup for "which engine produced this run".
        "render_engine": final_state.get("render_engine") or "",
        # Posting integrity gate (loader): hidden HTML / invisible Unicode /
        # instruction-shaped lines removed from the job posting before the
        # pipeline read it. Advisory rows rendered by the Integrity tab.
        "job_posting_findings": final_state.get("job_posting_findings") or [],
        # Page-target auto-detection & user override outcome
        "page_overflow_warning": final_state.get("page_overflow_warning") or "",
        "target_pages": int(final_state.get("target_pages") or 1),
        "input_pages": int(final_state.get("input_pages") or 0),
        "page_target_expanded": bool(final_state.get("page_target_expanded")),
        # PDF text-layer gate (pdf_exporter): what an ATS parser reads back.
        "pdf_checks": final_state.get("pdf_checks") or [],
        # Relevance-weighted trim suggestions (pdf_exporter): the cheapest
        # lines to cut when the one-page contract still fails. Empty otherwise.
        "trim_suggestions": final_state.get("trim_suggestions") or [],
        # MR2: deterministic requirement-level fit table (covered/partial/gap
        # rows with evidence terms and human reasons).
        "requirement_matches": final_state.get("requirement_matches") or [],
        # Round 13 (roadmap 12): the deterministic XYZ bullet-impact audit
        # (high/medium/low grades + human reasons per achievement bullet).
        "bullet_impact": final_state.get("bullet_impact") or [],
        # Round 16: per-bullet typed source rows (provenance: which original
        # bullet each optimized bullet came from + dropped metrics).
        "bullet_sources": final_state.get("bullet_sources") or [],
        # Round 14: the resolved resume look (classic | serif | modern) -
        # the invocation input echoed so the UI's picker and the shipped
        # PDF agree (the LaTeX path ignores it and prints the classic look;
        # render_engine disambiguates).
        "resume_theme": final_state.get("resume_theme") or "",
        "weights": {
            "ats": agent_config.ATS_SCORE_WEIGHT,
            "llm": agent_config.LLM_SCORE_WEIGHT,
        },
        "status": (
            f"Done - ATS-only score {score_val}/100 (ATS {ats_pct:.0f}%; review unavailable)."
            if review_failed
            else f"Done - composite score {score_val}/100 "
                 f"(ATS {ats_pct:.0f}% x {agent_config.ATS_SCORE_WEIGHT:g} "
                 f"+ LLM quality x {agent_config.LLM_SCORE_WEIGHT:g})."
        ),
    }


def _norm_gap_line(s: str) -> str:
    """Normalization for matching a composed notes line against the step-1
    scanner chips: strip bullet markers, exotic whitespace/hyphens, case, and repeated whitespace."""
    t = (s or "").replace("\u00a0", " ").replace("\u2007", " ").replace("\u202f", " ")
    t = re.sub(r"[\u2010-\u2012\u2212]", "-", t).strip().lower()
    t = re.sub(r"^[-*+•]\s*", "", t)
    t = re.sub(r"\s+", " ", t)
    return t


# Gap-chip opener phrasings the scanner's missing-skills list uses (live
# chips: "Experience with n8n (or similar workflow automation platform)",
# "Hands-on work with Claude Code, Cursor, or Codex", "Experience working
# with MCP servers (FortyGuard Temperature MCP)", "Direct experience with
# MCP servers (...)"). Matched against the NORMALIZED line start, so
# bullet markers and case do not matter.
_CHIP_OPENERS = (
    "experience working with", "direct experience", "hands-on",
    "hands on", "experience with", "experience in", "experience of",
    "familiarity with", "familiar with", "working knowledge",
    "knowledge of", "comfortable with", "proficient in", "proficient with",
    "proficiency in", "proficiency with", "exposure to", "understanding of",
    "awareness of",
)


_EVIDENCE_BULLET_FIRST_PERSON_RE = re.compile(
    r"\b(?:i|i['\u2019]m|i['\u2019]ve|ive|i['\u2019]d|we|we['\u2019]ve|we['\u2019]re|my|our)\b"
)
_FRENCH_FIRST_PERSON_RE = re.compile(
    r"(?:^|[\s'\u2019])(?:je\b|j['\u2019]|nous\b|mon\b|ma\b|mes\b|notre\b|nos\b)"
)
_ARABIC_FIRST_PERSON_RE = re.compile(
    r"(?:^|\s)(?:"
    r"أنا|نحن|إنني|إني|أنني|إننا|لدي|عندي"
    r"|استخدمت|بنيت|عملت|قمت|طورت|صممت|نفذت|أدرت|كتبت|شغلت|أنشأت|دمجت|نشرت|اعتمدت|برمجت|هندست|اختبرت|حللت|ربطت"
    r"|استخدمنا|بنينا|عملنا|قمنا|طورنا|صممنا|نفذنا|أدرنا|كتبنا|شغلنا|أنشأنا|دمجنا|نشرنا"
    r"|أستخدم|أبني|أطور|أعمل"
    r")(?=\s|$)"
)


def _is_first_person_sentence(normalized_line: str) -> bool:
    """True when ``normalized_line`` is a full (>= 3 words) first-person sentence
    in English, French, or Arabic."""
    if not normalized_line or _note_word_count(normalized_line) < 3:
        return False
    return bool(
        _EVIDENCE_BULLET_FIRST_PERSON_RE.search(normalized_line)
        or _FRENCH_FIRST_PERSON_RE.search(normalized_line)
        or _ARABIC_FIRST_PERSON_RE.search(normalized_line)
    )
_EVIDENCE_BULLET_ACTION_RE = re.compile(
    r"^(?:built|used|implemented|deployed|engineered|led|managed|created|"
    r"designed|developed|maintained|wrote|migrated|operated|automated|"
    r"integrated|shipped|configured|administered|ran|refactored|architected|"
    r"launched|reduced|improved|optimized|trained|tested|analyzed|handled|worked)\b"
)
_EVIDENCE_BULLET_DURATION_RE = re.compile(
    r"^\d+\+?\s*(?:years?|yrs?|months?|mos?|weeks?|wks?|años|ans|jahre|années)\b"
)
_EVIDENCE_BULLET_METRIC_RE = re.compile(r"\b\d+(?:\.\d+)?\s*%|\$\d+")


_GAP_TOOL_VOCAB = (
    "n8n", "zapier", "make.com", "claude code", "cursor", "codex", "mcp",
    "model context protocol", "llamaindex", "or-tools",
    "docker", "kubernetes", "k8s", "terraform", "ansible", "jenkins", "gitlab",
    "github actions", "github", "git", "jira", "confluence", "excel", "powerpoint",
    "linux", "unix", "bash", "shell", "sql", "postgresql", "postgres",
    "mysql", "mongo", "mongodb", "snowflake", "bigquery", "redshift",
    "spark", "hadoop", "kafka", "airflow", "dbt", "fivetran", "tableau",
    "power bi", "powerbi", "looker", "metabase", "superset",
    "python", "java", "javascript", "typescript", "node", "react", "vue",
    "angular", "next.js", "django", "flask", "fastapi", "spring", "golang",
    "rust", "c++", "c#", ".net", "php", "ruby", "scala", "swift", "kotlin",
    "aws", "azure", "gcp", "lambda", "s3", "ec2", "glue", "athena",
    "langchain", "langgraph", "openai", "groq", "pytorch", "tensorflow",
    "keras", "scikit", "sklearn", "pandas", "numpy", "hugging face",
    "transformers", "ollama", "vllm", "rag", "faiss", "redis",
    "figma", "sketch", "photoshop", "illustrator",
    "salesforce", "hubspot", "google analytics", "ga4", "webflow",
    "cpa", "pmp", "rn license",
)


def _word_bounded_in(term: str, text: str) -> bool:
    pat = r"(?<![a-z0-9])" + re.escape(term) + r"(?![a-z0-9])"
    return bool(re.search(pat, text))


def _extract_gap_list_tools(pristine_missing: str) -> set[str]:
    """Extract literal tool names present in the Step 1 gap list."""
    tools: set[str] = set()
    for line in (pristine_missing or "").splitlines():
        t = _norm_gap_line(line)
        if not t:
            continue
        if t.startswith("do not feature") or t.startswith("don't feature") or t.startswith("dont feature"):
            continue
        for vocab in _GAP_TOOL_VOCAB:
            if _word_bounded_in(vocab, t):
                tools.add(vocab)
        head = re.sub(r"\s*\([^)]*\)\s*$", "", t.split(":", 1)[0]).strip()
        head_words = [w for w in head.split() if w]
        if 1 <= len(head_words) <= 2 and len(head) >= 2 and not any(head.startswith(op) for op in _CHIP_OPENERS):
            tools.add(head)
    return tools


def _note_word_count(normalized_line: str) -> int:
    cleaned = re.sub(r"^(?:\d+[.)]\s*)+", "", normalized_line or "").strip()
    return len([w for w in cleaned.split() if w])


def _looks_like_confirmed_evidence_bullet(normalized_line: str) -> bool:
    """True when an ASCII-bullet line reads as user-typed experience rather
    than a scanner/extension gap chip (first-person claim, completed action,
    duration/quantified noun phrase, or non-English statement)."""
    if not normalized_line or _note_word_count(normalized_line) <= 2:
        return False
    if any(ord(ch) > 127 and ch.isalpha() for ch in normalized_line):
        return True
    if _EVIDENCE_BULLET_DURATION_RE.match(normalized_line) or _EVIDENCE_BULLET_METRIC_RE.search(normalized_line):
        return True
    return bool(
        _EVIDENCE_BULLET_FIRST_PERSON_RE.search(normalized_line)
        or _EVIDENCE_BULLET_ACTION_RE.match(normalized_line)
    )


def _split_composed_notes(notes: str, pristine_missing: str) -> tuple[str, str]:
    """Splits the composed step-2 notes into (missing_skills, human_notes).

    The frontend composes ONE string (frontend/src/lib/gaps.ts): typed free
    text first, then kept chip lines ("- Label" / "- Label: note"), then a
    final "Do NOT feature: X, Y" line. A line belongs to the GAP channel
    when it matches a line of the step-1 scanner snapshot (kept-chip
    matching tolerates a trailing ": user note" annotation), or when it is
    the "Do NOT feature" directive. Everything else is the user's typed
    evidence and goes to human_notes (live run 868e406d: the chips were
    stamped into the evidence channel under the pasted project text, which
    made the model emit them as user-confirmed Aegis bullets).

    Stale-chip hardening (live request 539f7c1d, Nov 8 2026): the composed
    string can carry chip lines from a PREVIOUS session whose stale wording
    no longer matches the current scanner snapshot. They then fell into
    evidence_lines unchanged - the writer read those GAP descriptions
    ("Experience with n8n", "MCP servers") as user-confirmed evidence and
    shipped them verbatim into Summary + Technical Skills; the scrubber
    (which treats user context as evidence) found nothing to remove, ATS
    matched the JD's own vocabulary at 100%, and the reviewer capped
    quality at ~38 - the run-868e406d laundering mechanism re-armed by
    stale data. Any line the extension serialized as an ASCII bullet
    therefore stays a GAP line ("research topic, never claim") when it
    does not match the snapshot either: misclassifying a genuine typed
    note as a gap topic is the safe failure direction (the writer merely
    omits it), while classifying a gap chip as evidence is fabrication
    laundering. Real typed evidence in this app uses "•" bullets or prose
    paragraphs - the pasted Aegis block of the same run proves the
    distinction.

    Chip-opener hardening (round 7, runs 25ff4ae5 / 1a8125f0, Nov 12
    2026): the pasted context carried the scanner's MCP gap phrasings
    BARE (no "- " bullet). Each run's snapshot matched one variant
    ("Experience working with MCP ..." / "Direct experience with MCP ..."
    - the scanner words chips slightly differently per run), so that one
    went to the gap channel and was declined on-record, while the OTHER
    variant missed the snapshot, carried no ASCII bullet, and fell into
    the evidence channel as "user-confirmed experience" - the 868e406d
    laundering shape, dash-free edition. A line OPENING with the scanner's
    gap phrasing (_CHIP_OPENERS) is a gap topic whatever the snapshot
    says, same safe-failure direction as the ASCII rule.
    """
    chip_keys: set[str] = set()
    for line in (pristine_missing or "").splitlines():
        t = _norm_gap_line(line)
        if not t:
            continue
        chip_keys.add(t)
        # chips the user annotated ("- Docker: ran containers in coursework"):
        # also accept the label-only match before the first colon
        label = t.split(":", 1)[0].strip()
        if label and len(label) >= 3:
            chip_keys.add(label)
    gap_tools = _extract_gap_list_tools(pristine_missing)

    gap_lines: list[str] = []
    evidence_lines: list[str] = []
    for line in (notes or "").splitlines():
        s = line.strip()
        if not s:
            continue
        low_s = s.lower()
        if low_s.startswith("[confirmed]"):
            inner = s[len("[confirmed]"):].strip()
            if inner:
                evidence_lines.append(inner)
            continue
        if low_s.startswith("[gap]"):
            inner = s[len("[gap]"):].strip()
            if inner:
                gap_lines.append(inner)
            continue
        n = _norm_gap_line(s)
        if (n.startswith("do not feature") or n.startswith("don't feature")
                or n.startswith("dont feature")):
            gap_lines.append(s)
            continue
        if n in chip_keys or n.split(":", 1)[0].strip() in chip_keys:
            gap_lines.append(s)
            continue
        if any(n.startswith(op) for op in _CHIP_OPENERS):
            # Bare or bulleted chip-shaped lines: the scanner's gap phrasing
            # without a snapshot match. Gap topic, never evidence.
            gap_lines.append(s)
            continue
        if _note_word_count(n) <= 2:
            gap_lines.append(s)
            continue
        if gap_tools and any(_word_bounded_in(tool, n) for tool in gap_tools):
            if _is_first_person_sentence(n):
                evidence_lines.append(s)
            else:
                gap_lines.append(s)
            continue
        if s.startswith("- ") or s.startswith("* "):
            # Preserve confirmed user-written bullets ("- I used k8s at work",
            # "- Built RAG pipelines...") while keeping stale bare/topic chips
            # ("- Docker", "- Kubernetes basics") on the gap channel.
            if _looks_like_confirmed_evidence_bullet(n):
                evidence_lines.append(s)
            else:
                gap_lines.append(s)
            continue
        evidence_lines.append(s)

    # Exact-normalized dedupe of the gap channel (live run 22e943c6, Nov 11
    # 2026: a retry after a mid-pipeline crash re-carried chip lines the
    # crashed attempt had already injected into the checkpoint, doubling the
    # gap channel the improver reads as research topics). First occurrence
    # wins; only IDENTICAL lines (after _norm_gap_line) collapse - wording
    # variants are composed client-side (frontend/src/lib/gaps.ts serializes
    # fresh per submit) and are unknowable server-side.
    seen: set[str] = set()
    deduped: list[str] = []
    for line in gap_lines:
        key = _norm_gap_line(line)
        if key in seen:
            continue
        seen.add(key)
        deduped.append(line)
    return "\n".join(deduped), "\n".join(evidence_lines)


def _resolve_theme(resume_theme: str) -> str:
    """Round 14: resolve the look ONCE (validated against the THEMES
    vocabulary) - per-request value wins; empty falls back to the
    ``RESUME_THEME`` env knob; anything unknown falls back to the default.
    The exporter re-validates defensively, but the value written into
    state is always canonical."""
    if resume_theme in THEMES:
        return resume_theme
    if agent_config.RESUME_THEME in THEMES:
        return agent_config.RESUME_THEME
    return DEFAULT_THEME


def _stream_step2(job_description: str, resume_source: str, notes: str,
                  session: str | None, groq_api_key: str | None = None,
                  include_original: bool = False,
                  resume_theme: str = "",
                  target_pages: int = 0) -> Iterator[dict]:
    """Step 2: resumes the interrupted session (or starts fresh).

    groq_api_key (optional) honors a client-supplied Groq key - see stream_step1.
    include_original (BB1 Phase B / PB3): echoes the PARSED original resume
    text in the final result payload so the SPA's before/after diff works
    for uploads too (default off - paste mode already holds the text).
    resume_theme (round 14): the resume look (classic | serif | modern).
    An invocation INPUT, not derived state: the per-request form value
    wins, empty falls back to the ``RESUME_THEME`` env knob, and anything
    unknown falls back to the default - so it survives crash-rewind with
    no reset entry. The LaTeX path ignores it (prints the classic look).

    Session-entry semantics (MR3):
    - ``next == ("improver",)`` - the durable human-review checkpoint: the
      normal path.
    - empty next + values - the thread already completed: a FRESH session
      is started (surfaced as a ``session`` event).
    - anything else - mid-pipeline leftovers of a crashed attempt: never
      resumed where they stopped; rewound to the human checkpoint with
      per-run channels reset (``_recovery_reset``), then the model segment
      is redone from the improver. A crashed SCANNER is re-run first (one
      fast-model call) so the fresh chips are available to the notes split.

    Final event: ``{"type": "result", **payload}``.
    """
    if not job_description or not job_description.strip():
        yield {"type": "error", "message": "Please provide a Job Description (text or URL)."}
        return
    if not resume_source:
        yield {"type": "error", "message": "Please upload a resume PDF or paste your resume text."}
        return
    job_description = _capped_job_description(job_description)
    # Item 8: pipeline-level deadline - the total run budget, checked at
    # each stream-event boundary.
    deadline = time.monotonic() + agent_config.MAX_PIPELINE_TIMEOUT_SECONDS

    # Round 14: resolve the look ONCE (validated against the THEMES
    # vocabulary); the exporter re-validates defensively, but the value
    # written into state here is always canonical.
    theme = _resolve_theme(resume_theme)

    with groq_key_override(groq_api_key), RateLimitTracker() as rate_limits:
        premask_resume_name(resume_source)

        if not notes or not notes.strip():
            yield {"type": "warning",
                   "message": "No missing skills / context provided. Running with auto-detected gaps only."}

        session = session or str(uuid4())
        # MR5: one usage tracker for the WHOLE step-2 attempt (any recovery
        # re-runs + the resume segment all count toward this task).
        usage = TokenUsageTracker()
        config = _thread_config(session, callbacks=[usage, rate_limits])

        yield _status("Starting pipeline...")
        final_state: dict = {}
        rewound = False
        try:
            state = agent_app.get_state(config)
            next_nodes = tuple(state.next or ())
            if next_nodes and next_nodes != ("improver",):
                # MR3 recovery: mid-pipeline leftovers of a crashed attempt.
                # The 7.4s score-59 band-aid run and the stale-ATS snapshot
                # (shipped 56.2, shipped-resume recompute 37.5/43.8 on live
                # runs 29afd91b / 62725081) both came from resuming such a
                # checkpoint where it stopped. Rewind to the human-review
                # checkpoint and redo the model segment from the improver.
                yield {"type": "warning",
                       "message": "Recovered an interrupted run - restarting the optimization from your review checkpoint."}
                if next_nodes == ("scanner",):
                    # The loader finished but the scanner never did: re-run
                    # it (one fast-model call) so fresh chips are available
                    # to the notes split below.
                    for _ in agent_app.stream(None, config=config,
                                              stream_mode="updates"):
                        pass
                    state = agent_app.get_state(config)
                    next_nodes = tuple(state.next or ())
                if next_nodes and next_nodes != ("improver",):
                    # The reset itself is DEFERRED to the notes injection
                    # below: reset + notes must land as ONE update_state
                    # anchored with as_node="scanner" (live run 22e943c6 -
                    # see the injection site for the mechanism).
                    rewound = True
            elif not next_nodes:
                if state.values:
                    # previous run completed in this session -> start a fresh one
                    session = str(uuid4())
                    config = _thread_config(session, callbacks=[usage, rate_limits])
                    yield {"type": "session", "session": session}
                    yield _status("Starting a fresh run...")
                # Step 1 was skipped: run loader -> scanner up to the interrupt
                for update in agent_app.stream(_initial_inputs(job_description, resume_source),
                                               config=config, stream_mode="updates"):
                    if _check_pipeline_deadline(deadline):
                        yield {"type": "error",
                               "message": _pipeline_timeout_message()}
                        return
                    for node, delta in update.items():
                        if node and delta:
                            yield _status(f"{NODE_STATUS.get(node, node + '...')} (1/2)", node)
                # refresh the snapshot so the pristine scanner chips below
                # come from THIS run, not a previous thread's state
                state = agent_app.get_state(config)
                next_nodes = tuple(state.next or ())

            # Pristine scanner chips for the notes split: the checkpoint's
            # own copy - EXCEPT on the rewind path, where that copy holds
            # the crashed attempt's injected gap lines; the ledger's step-1
            # snapshot is the durable pristine source there.
            if rewound:
                row = run_store.get(session)
                pristine_missing = str((row or {}).get("missing_skills") or "")
            else:
                pristine_missing = str((state.values or {}).get("missing_skills") or "")

            # Inject the user's edited gaps/context at the human-review
            # checkpoint. SPLIT (live runs a32f30fc / 868e406d, Nov 6 2026):
            # stamping the whole composed notes string into BOTH fields
            # caused the model to fold the kept chips (which sit directly
            # under the user's pasted project text in the composed string)
            # into fake "user-confirmed" bullets ("Gained experience with
            # n8n (or similar ...)"). missing_skills receives ONLY the gap
            # lines - chips it can treat as research topics and "Do NOT
            # feature" directives - while human_notes receives the typed
            # evidence the improver is allowed to cite.
            gap_lines, evidence_lines = _split_composed_notes(
                notes or "", pristine_missing)
            # MR3: the write is ``update_state`` - probe-calibrated Nov 11:
            # providing the notes as graph INPUT re-enters the graph from the
            # entry point (the apply-run re-ran loader+scanner: one extra
            # fast-model call per step-2, and the fresh scanner chips CLOBBER
            # the user's edited gap lines - caught by the MR4 wire tests).
            # Trace visibility of the injected notes - lost because
            # ``update_state`` is not a runnable invocation - is restored by
            # the ``notes_injection`` side run below, whose INPUT is the
            # split notes payload (PII-redacted by the tracer's hide_inputs
            # hook like every other run; live runs 29afd91b / 62725081).
            #
            # Rewound path (live run 22e943c6, Nov 11 2026): reset + notes
            # MUST land as ONE update_state anchored with as_node="scanner".
            # An UNANCHORED second write lets LangGraph's as_node inference
            # (no as_node -> the node with the highest versions_seen in the
            # checkpoint, pregel/main.py _infer_as_node) attribute it to the
            # INTERRUPTED polisher task - it had consumed the newest channel
            # versions before crashing - so the notes write advanced `next`
            # past the improver to the fan-out: the "recovered" segment only
            # re-ran cover_letter / interview_prep / pdf_exporter and the
            # run shipped score 0 with "No resume generated." An explicit
            # as_node is immune to the inference; the notes keys come AFTER
            # the spread so they win over the reset's empty strings.
            page_override = {"target_pages": int(target_pages)} if target_pages in (1, 2) else {}
            if rewound:
                agent_app.update_state(config, {
                    **_recovery_reset(),
                    "human_notes": evidence_lines,
                    "missing_skills": gap_lines,
                    # Round 14: the look rides the SAME checkpoint advance -
                    # deliberately NOT in _recovery_reset (an invocation
                    # input, so a rewind keeps the user's choice).
                    "resume_theme": theme,
                    **page_override,
                }, as_node="scanner")
            else:
                agent_app.update_state(config, {
                    "human_notes": evidence_lines,
                    "missing_skills": gap_lines,
                    "resume_theme": theme,
                    **page_override,
                })
            _trace_notes_injection(session, evidence_lines, gap_lines)

            # Resume: improver <-> reviewer -> ats_check -> fan-out -> pdf_exporter.
            # A pinned root run id lets the post-run feedback records attach to
            # the exact LangSmith trace (threshold/root of THIS segment).
            resume_run_id = str(uuid4())
            for update in agent_app.stream(
                    None,
                    config=_thread_config(session, resume_run_id,
                                          callbacks=[usage, rate_limits]),
                    stream_mode="updates"):
                if _check_pipeline_deadline(deadline):
                    yield {"type": "error",
                           "message": _pipeline_timeout_message()}
                    return
                for node, delta in update.items():
                    if node and delta:
                        final_state.update(delta)
                        yield _status(f"{NODE_STATUS.get(node, node + '...')} (2/2)", node)
        except Exception as e:
            traceback.print_exc()
            yield {"type": "error", "message": f"Optimization failed: {e}"}
            return

        # Reducer channels (prompt_versions, prompt_prevention_failures, ...) and
        # Step 1 outputs (gap_triage, missing_skills, input_pages, target_pages,
        # job_posting_findings) must be pulled from the authoritative snapshot so
        # Step 1 state and concurrent fan-out reducers reach _extract_results.
        snapshot = agent_app.get_state(config)
        snapshot_vals = snapshot.values or {}
        for snap_key in (
            "prompt_versions",
            "prompt_prevention_failures",
            "gap_triage",
            "missing_skills",
            "declined_requests",
            "ats_keywords",
            "resume_text",
            "human_notes",
            "job_text",
            "input_pages",
            "target_pages",
            "scrub_removals",
            "unevidenced_metrics",
            "guardrail_warnings",
            "review_failed",
            "score_label",
        ):
            snap_val = snapshot_vals.get(snap_key)
            if snap_val is not None and (
                snap_key not in final_state
                or snap_key in (
                    "prompt_versions",
                    "prompt_prevention_failures",
                    "gap_triage",
                    "scrub_removals",
                    "unevidenced_metrics",
                    "guardrail_warnings",
                )
            ):
                final_state[snap_key] = snap_val

        # Posting findings are a LOADER output (step 1), never a delta of this
        # segment, so on the step1 -> step2 resume path they exist only in the
        # authoritative snapshot. Seed the payload from there and warn once
        # more for runs that skipped step 1 entirely.
        posting_findings = snapshot_vals.get("job_posting_findings") or []
        if posting_findings:
            final_state["job_posting_findings"] = posting_findings
            yield {"type": "warning",
                   "message": _posting_warning(posting_findings)}

        if not final_state:
            final_state = snapshot_vals

        log_pipeline_feedback(final_state, resume_run_id)
        log_rate_limit_metadata(resume_run_id, rate_limits.totals())
        for warning_event in _collect_step2_warnings(final_state):
            yield warning_event

        # Round 14: resume_theme is a run INPUT written via update_state
        # (never a node delta), so final_state does not accumulate it on the
        # step1->step2 resume path - seed the resolved value for the echo
        # BEFORE the payload build.
        final_state["resume_theme"] = theme
        results_payload = _extract_results(final_state)
        if include_original:
            results_payload["original_resume"] = str(
                (snapshot.values or {}).get("resume_text") or "")
        yield {"type": "result", "session": session,
               "token_usage": usage.totals(),
               "task_usage": usage.task_totals(),
               "rate_limits": rate_limits.totals(),
               **results_payload}

        _record_step2_profile(
            snapshot.values or {}, job_description, session, results_payload)


def _collect_step2_warnings(final_state: dict) -> list[dict]:
    """Collect post-run integrity and PDF-verification warning events."""
    warnings: list[dict] = []
    if final_state.get("review_failed"):
        warnings.append({
            "type": "warning",
            "message": (
                "Review unavailable: LLM quality review could not be completed; "
                "composite score is computed from ATS keyword match alone."
            ),
        })
    integrity = final_state.get("guardrail_warnings") or []
    if integrity:
        warnings.append({
            "type": "warning",
            "message": "Integrity check: " + "; ".join(integrity)
                       + ". Verify the resume before applying.",
        })
    letter_metrics = final_state.get("cover_letter_metrics") or []
    if letter_metrics:
        warnings.append({
            "type": "warning",
            "message": "Integrity check (cover letter): unevidenced "
                       "number(s) " + ", ".join(letter_metrics)
                       + ". Verify the cover letter before sending.",
        })
    letter_tools = final_state.get("cover_letter_unevidenced_tools") or []
    if letter_tools:
        warnings.append({
            "type": "warning",
            "message": "Integrity check (cover letter): removed "
                       "unevidenced tool name(s) "
                       + ", ".join(letter_tools)
                       + ". Verify the cover letter before sending.",
        })
    failed_pdf = [c for c in (final_state.get("pdf_checks") or [])
                  if not c.get("ok")]
    if failed_pdf:
        warnings.append({
            "type": "warning",
            "message": "PDF verification: " + "; ".join(
                f"{c.get('target', 'file')} {c.get('name', 'check')}"
                f" - {c.get('detail', '')}" for c in failed_pdf[:4])
                + ". Re-check the download before submitting.",
        })
    return warnings


def _record_step2_profile(snapshot_values: dict, job_description: str,
                          session: str, results_payload: dict) -> None:
    """Persist completed run metadata to the profile store (non-fatal)."""
    try:
        profile_store.record_run(
            str(snapshot_values.get("job_text") or job_description or ""),
            str(snapshot_values.get("resume_text") or ""),
            session, results_payload)
    except Exception as exc:  # belt & braces: record_run never raises
        print(f"[Profile] recording skipped (non-fatal): {exc}")


# MR3 + URL preflight: the module-level public names are the RECORDING
# wrappers fronted by the static URL check (the SSE layer, tests, and
# monkeypatchers target these); the raw generators keep underscore names.
def _preflight_url_import(runner):
    """Reject static URL-import errors before ``_recorded`` starts a run.

    A URL that is disabled or off the allowlist is a configuration answer,
    not a pipeline failure: the client gets one clean SSE error, no
    traceback, and no failed row in the runs ledger. Fetch-time failures
    (DNS, size, content type) still flow through the loader and are
    recorded normally.
    """
    @functools.wraps(runner)
    def wrapper(job_description, *args, **kwargs):
        error = job_url_preflight_error(job_description)
        if error:
            yield {"type": "error", "message": error}
            return
        yield from runner(job_description, *args, **kwargs)
    return wrapper


stream_step1 = _preflight_url_import(_recorded(_stream_step1))
stream_step2 = _preflight_url_import(_recorded(_stream_step2))
