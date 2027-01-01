"""Two-step pipeline runners driving the interactive LangGraph workflow.

Framework-agnostic sync generators over ``agent_app`` shared by the FastAPI
SSE layer and the React frontend:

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

import contextvars
import functools
import inspect
import time
import traceback
from pathlib import Path
from typing import Iterator
from uuid import uuid4

from langchain_core.runnables import RunnableLambda

from agent import TRACE_CALLBACKS, agent_app
from agent import config as agent_config
from agent.ats_assessment import project_ats_metrics
from agent.document_export import (
    DEFAULT_LATEX_TEMPLATE,
    DEFAULT_PAPER_SIZE,
    resolve_latex_template,
    resolve_paper_size,
)
from agent.helpers import _safe_truncate
from agent.html_render import DEFAULT_THEME, THEMES
from agent.llm_gateway import (
    ProviderOverride,
    RateLimitTracker,
    TokenUsageTracker,
    provider_override,
)
from agent.nodes.interview_prep import parse_bullet_talking_points
from agent.posting_guard import build_posting_integrity, summarize_findings
from agent.review_intake import (
    parse_gap_items,
    parse_review_decisions,
    resolve_review_intake,
)
from agent.state import (
    ARTIFACT_KIND_STATE_KEYS,
    initial_state,
    merge_step2_snapshot,
    project_result_fields,
    recovery_reset_state,
)
from agent.tracing import (
    candidate_name_hint,
    log_pipeline_feedback,
    log_rate_limit_metadata,
    register_known_name,
)
from agent.url_fetch import job_url_preflight_error
from server.workspace_store import default_workspace_store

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

# Artifact kind -> state key lives in agent.state.ARTIFACT_KIND_STATE_KEYS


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
    non-fatal by contract (workspace_store prints and continues)."""
    @functools.wraps(runner)
    def wrapper(*args, **kwargs):
        bound = inspect.signature(runner).bind(*args, **kwargs)
        bound.apply_defaults()
        session = str(bound.arguments.get("session") or uuid4())
        bound.arguments["session"] = session
        store = default_workspace_store()
        store.start_run(session, "step1" if runner is _stream_step1 else "step2")
        gen = runner(*bound.args, **bound.kwargs)
        try:
            for event in gen:
                etype = event.get("type")
                if etype == "session" and event.get("session"):
                    store.supersede_run(
                        session,
                        "Superseded - a fresh session was started because"
                        " this one already held a completed run.")
                    session = event["session"]
                    store.start_run(session, "step2")
                elif etype == "status" and event.get("node"):
                    store.record_step(session, event["node"])
                elif etype == "done":
                    store.finish_scan(
                        session, str(event.get("missing_skills") or ""))
                elif etype == "result":
                    store.finish_run(session, event)
                elif etype == "error":
                    store.fail_run(session, str(event.get("message") or "error"))
                yield event
        except GeneratorExit:
            # Client disconnected mid-stream: the LLM work stops at the next
            # checkpoint and the row must not linger as 'running' (it would
            # only be fixed by the next backend restart).
            store.fail_run(session,
                           "Client disconnected mid-run - run Step 2 again.")
            raise
        except Exception as exc:  # backstop: record, never mask
            store.fail_run(session, f"Pipeline crashed: {exc}")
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


def resolve_resume_source(resume_path: str | None, resume_text: str | None):
    """Return the uploaded file path when present, else stripped pasted text."""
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
                  session: str | None, groq_api_key: str | None = None,
                  llm_override: ProviderOverride | None = None,
                  triage_prefs: dict | None = None) -> Iterator[dict]:
    """Step 1: loader -> scanner, interrupt before the improver.

    groq_api_key / llm_override (optional) honor client-supplied BYOK
    credentials for the duration of this step.

    Yields dict events; the final one is
    ``{"type": "done", "session", "missing_skills"}``.
    """
    if not job_description or not job_description.strip():
        yield {
            "type": "error",
            "code": "VALIDATION_ERROR",
            "message": "Please provide a Job Description (text or URL).",
        }
        return
    if not resume_source:
        yield {
            "type": "error",
            "code": "VALIDATION_ERROR",
            "message": "Please upload a resume PDF or paste your resume text.",
        }
        return
    job_description = _capped_job_description(job_description)
    # Item 8: pipeline-level deadline - the total run budget, checked at
    # each stream-event boundary.
    deadline = time.monotonic() + agent_config.MAX_PIPELINE_TIMEOUT_SECONDS
    effective_override = (
        llm_override
        if llm_override is not None
        else (ProviderOverride(api_key=groq_api_key) if groq_api_key else None)
    )

    with provider_override(effective_override), RateLimitTracker() as rate_limits:
        premask_resume_name(resume_source)
        session = session or str(uuid4())
        usage = TokenUsageTracker()
        step1_run_id = str(uuid4())
        config = _thread_config(session, step1_run_id, callbacks=[usage, rate_limits])

        yield _status("Loading documents...")
        try:
            init_state = initial_state(job_description, resume_source)
            # Always write triage_prefs (empty dict when cleared) so same-session
            # Step 1 re-runs overwrite stale preferences in the checkpointer.
            init_state["triage_prefs"] = triage_prefs if triage_prefs is not None else {}
            for update in agent_app.stream(init_state,
                                           config=config, stream_mode="updates",
                                           subgraphs=False):
                if _check_pipeline_deadline(deadline):
                    yield {"type": "error",
                           "code": "PIPELINE_TIMEOUT",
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
            yield {
                "type": "error",
                "code": "PIPELINE_ERROR",
                "message": f"Scan failed: {e}",
            }
            return

        log_rate_limit_metadata(step1_run_id, rate_limits.totals())
        gap_triage = (snapshot.values or {}).get("gap_triage") or []
        triage_flags = (snapshot.values or {}).get("triage_flags") or []
        posting_integrity = (
            (snapshot.values or {}).get("posting_integrity")
            or build_posting_integrity(posting_findings)
        )
        yield {"type": "done", "session": session, "missing_skills": missing,
               "gap_items": parse_gap_items(missing),
               "gap_triage": gap_triage,
               "triage_flags": triage_flags,
               "posting_integrity": posting_integrity,
               "token_usage": usage.totals(),
               "task_usage": usage.task_totals(),
               "rate_limits": rate_limits.totals(),
               "status": "Analysis complete - review & edit the gaps below, then run Step 2."}


def _extract_results(final_state: dict) -> dict:
    """Map final graph state into the frontend result payload."""
    artifacts = []
    for kind, key in ARTIFACT_KIND_STATE_KEYS.items():
        path = final_state.get(key) or ""
        if path:
            file_path = Path(path)
            if file_path.exists():
                artifacts.append({
                    "kind": kind,
                    "filename": file_path.name,
                    "url": f"api/v1/artifacts/{file_path.parent.name}/{kind}"
                           f"?file={file_path.name}",
                })
            else:
                print(f"[Warning] Artifact path does not exist: {path}")

    projected = project_result_fields(final_state)
    if not projected.get("posting_integrity"):
        projected["posting_integrity"] = build_posting_integrity(
            projected.get("job_posting_findings")
        )
    score_val = projected["score"]
    ats_pct = projected["ats_percentage"]
    review_failed = projected["review_failed"]
    ats_metrics = project_ats_metrics(final_state)
    score_class = ("good" if score_val >= agent_config.SCORE_THRESHOLD
                   else "warn" if score_val >= 60 else "bad")
    return {
        **projected,
        **ats_metrics,
        "bullet_talking_points": parse_bullet_talking_points(
            projected.get("interview_questions") or ""
        ),
        "artifacts": artifacts,
        "score_class": score_class,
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


def _resolve_company_values(application_id: int | None) -> str:
    """Read optional user-saved company values for an application (non-fatal)."""
    if not application_id:
        return ""
    try:
        app = default_workspace_store().get_application(int(application_id))
    except Exception as exc:
        print(f"[Profile] company values lookup skipped (non-fatal): {exc}")
        return ""
    if not isinstance(app, dict):
        return ""
    return str(app.get("company_values") or "").strip()[:1500]


def _resolve_weak_spot_questions(explicit: list[str] | None = None) -> list[str]:
    """Return up to 5 capped user-logged weak-spot prompts (explicit or store fallback)."""
    if explicit:
        return [str(q).strip()[:240] for q in explicit if str(q).strip()][:5]
    try:
        return default_workspace_store().get_recent_weak_spot_questions(limit=5)
    except Exception as exc:
        print(f"[Profile] weak-spot lookup skipped (non-fatal): {exc}")
        return []


def _resolve_vault_sources(vault_item_ids: list[int] | None) -> list[dict]:
    """Resolve Proof Vault items referenced by Step 2 into lightweight provenance."""
    if not vault_item_ids:
        return []
    try:
        items = default_workspace_store().get_proof_items_by_ids(list(vault_item_ids))
    except Exception as exc:
        print(f"[Profile] vault source resolution skipped (non-fatal): {exc}")
        return []
    return [
        {
            "id": item["id"],
            "title": item["title"],
            "skills": list(item.get("skills") or []),
        }
        for item in items
    ]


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
                  target_pages: int = 0,
                  review_decisions: dict | str | object | None = None,
                  vault_item_ids: list[int] | None = None,
                  application_id: int | None = None,
                  llm_override: ProviderOverride | None = None,
                  paper_size: str = DEFAULT_PAPER_SIZE,
                  latex_template: str = DEFAULT_LATEX_TEMPLATE,
                  company_values: str = "",
                  weak_spot_questions: list[str] | None = None) -> Iterator[dict]:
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
        yield {
            "type": "error",
            "code": "VALIDATION_ERROR",
            "message": "Please provide a Job Description (text or URL).",
        }
        return
    if not resume_source:
        yield {
            "type": "error",
            "code": "VALIDATION_ERROR",
            "message": "Please upload a resume PDF or paste your resume text.",
        }
        return
    job_description = _capped_job_description(job_description)
    # Item 8: pipeline-level deadline - the total run budget, checked at
    # each stream-event boundary.
    deadline = time.monotonic() + agent_config.MAX_PIPELINE_TIMEOUT_SECONDS

    # Round 14: resolve the look ONCE (validated against the THEMES
    # vocabulary); the exporter re-validates defensively, but the value
    # written into state here is always canonical.
    theme = _resolve_theme(resume_theme)
    resolved_paper = resolve_paper_size(paper_size)
    resolved_latex_tpl = resolve_latex_template(latex_template)

    parsed_decisions = parse_review_decisions(review_decisions)
    has_decisions = parsed_decisions is not None and not parsed_decisions.is_empty
    effective_override = (
        llm_override
        if llm_override is not None
        else (ProviderOverride(api_key=groq_api_key) if groq_api_key else None)
    )

    with provider_override(effective_override), RateLimitTracker() as rate_limits:
        premask_resume_name(resume_source)

        if (not notes or not notes.strip()) and not has_decisions:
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
                for update in agent_app.stream(initial_state(job_description, resume_source),
                                               config=config, stream_mode="updates"):
                    if _check_pipeline_deadline(deadline):
                        yield {"type": "error",
                               "code": "PIPELINE_TIMEOUT",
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
                row = default_workspace_store().get_run(session)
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
            gap_lines, evidence_lines = resolve_review_intake(
                decisions=parsed_decisions,
                notes=notes or "",
                pristine_missing=pristine_missing,
            )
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
            chapter_values = (company_values or "").strip()[:1500] or _resolve_company_values(application_id)
            chapter_weak_spots = _resolve_weak_spot_questions(weak_spot_questions)
            if rewound:
                agent_app.update_state(config, {
                    **recovery_reset_state(),
                    "human_notes": evidence_lines,
                    "missing_skills": gap_lines,
                    # Round 14: the look rides the SAME checkpoint advance -
                    # deliberately NOT in recovery reset (an invocation
                    # input, so a rewind keeps the user's choice).
                    "resume_theme": theme,
                    "paper_size": resolved_paper,
                    "latex_template": resolved_latex_tpl,
                    "company_values": chapter_values,
                    "weak_spot_questions": chapter_weak_spots,
                    **page_override,
                }, as_node="scanner")
            else:
                agent_app.update_state(config, {
                    "human_notes": evidence_lines,
                    "missing_skills": gap_lines,
                    "resume_theme": theme,
                    "paper_size": resolved_paper,
                    "latex_template": resolved_latex_tpl,
                    "company_values": chapter_values,
                    "weak_spot_questions": chapter_weak_spots,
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
                           "code": "PIPELINE_TIMEOUT",
                           "message": _pipeline_timeout_message()}
                    return
                for node, delta in update.items():
                    if node and delta:
                        final_state.update(delta)
                        yield _status(f"{NODE_STATUS.get(node, node + '...')} (2/2)", node)
        except Exception as e:
            traceback.print_exc()
            yield {
                "type": "error",
                "code": "PIPELINE_ERROR",
                "message": f"Optimization failed: {e}",
            }
            return

        snapshot = agent_app.get_state(config)
        snapshot_vals = snapshot.values or {}
        final_state = merge_step2_snapshot(
            final_state,
            snapshot_vals,
            resume_theme=theme,
            paper_size=resolved_paper,
            latex_template=resolved_latex_tpl,
        )

        posting_findings = final_state.get("job_posting_findings") or []
        if posting_findings:
            yield {"type": "warning",
                   "message": _posting_warning(posting_findings)}

        log_pipeline_feedback(final_state, resume_run_id)
        log_rate_limit_metadata(resume_run_id, rate_limits.totals())
        for warning_event in _collect_step2_warnings(final_state):
            yield warning_event

        results_payload = _extract_results(final_state)
        if include_original:
            results_payload["original_resume"] = str(
                (snapshot.values or {}).get("resume_text") or "")
        results_payload["vault_sources"] = _resolve_vault_sources(vault_item_ids)
        recorded_app_id = _record_step2_profile(
            snapshot.values or {},
            job_description,
            session,
            results_payload,
            application_id=application_id,
        )
        results_payload["application_id"] = recorded_app_id
        yield {"type": "result", "session": session,
               "token_usage": usage.totals(),
               "task_usage": usage.task_totals(),
               "rate_limits": rate_limits.totals(),
               **results_payload}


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


def _record_step2_profile(
    snapshot_values: dict,
    job_description: str,
    session: str,
    results_payload: dict,
    *,
    application_id: int | None = None,
) -> int | None:
    """Persist completed run metadata to the workspace store (non-fatal)."""
    try:
        app_id, _ = default_workspace_store().record_application_attempt(
            str(snapshot_values.get("job_text") or job_description or ""),
            str(snapshot_values.get("resume_text") or ""),
            session,
            results_payload,
            application_id=application_id,
        )
        return app_id
    except Exception as exc:  # belt & braces: record_application_attempt never raises
        print(f"[Profile] recording skipped (non-fatal): {exc}")
        return None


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
            yield {
                "type": "error",
                "code": "URL_IMPORT_BLOCKED",
                "message": error,
            }
            return
        yield from runner(job_description, *args, **kwargs)
    return wrapper


def _bind_context(runner):
    """Run every step and close() of a sync generator inside one Context.

    Starlette's ``iterate_in_threadpool`` runs each ``next(gen)`` inside a
    fresh ``contextvars.copy_context()``. Binding one ``Context`` keeps
    ``provider_override`` and ``RateLimitTracker`` ContextVars intact across
    every yield and prevents cross-context resets on disconnect.
    """
    @functools.wraps(runner)
    def wrapper(*args, **kwargs):
        ctx = contextvars.copy_context()
        gen = ctx.run(runner, *args, **kwargs)

        def _iter():
            try:
                while True:
                    try:
                        item = ctx.run(next, gen)
                    except StopIteration:
                        return
                    yield item
            finally:
                ctx.run(gen.close)

        return _iter()
    return wrapper


stream_step1 = _bind_context(_preflight_url_import(_recorded(_stream_step1)))
stream_step2 = _bind_context(_preflight_url_import(_recorded(_stream_step2)))
