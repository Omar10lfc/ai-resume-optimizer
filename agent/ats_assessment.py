"""Unified ATS evaluation, ceiling/potential attribution, and polish-gate module.

Deep ``in-process`` module owning:
  - ``assess_ats``: full deterministic assessment combining weighted keyword
    matching, requirement-level fit, ATS ceiling, ATS potential, per-gap point
    values, and low-fit thresholding behind one interface.
  - ``project_ats_metrics``: fast projection of UI/run ATS metrics from an
    existing pipeline state (reusing precomputed results when available).
  - ``evaluate_polish_gate``: deterministic post-review routing policy deciding
    whether another polish iteration should run.

Imports only stdlib and sibling ATS/matching modules (never ``agent.config``,
``langgraph``, or ``server`` at import time).
"""
from __future__ import annotations

import re
from dataclasses import dataclass
from typing import Any

from .ats import (
    _SYNONYMS,
    _boundary_contains,
    _classify_keyword_tier,
    _flatten_link_targets,
    _is_alnum_tool_token,
    _keyword_found_in_text,
    apply_semantic_matches,
    compute_ats_match,
)
from .match import (
    _extract_declined_tools,
    compute_requirement_match_table,
    extract_optional_only_terms,
    is_optional_requirement,
)
from .tool_claims import (
    TOOL_TERMS,
    _sentence_initial,
    classify_gap_triage,
    matching_tools,
)
from .review_intake import CHIP_OPENERS

LOW_FIT_ATS_THRESHOLD: float = 15.0

_LOCAL_PATH_OR_URL_RE = re.compile(r"^(?:https?://|[a-zA-Z]:\\|/)")


@dataclass(frozen=True)
class AtsAssessment:
    """Complete deterministic ATS & requirement-fit assessment for a draft."""

    ats_percentage: float
    ats_match_count: int
    ats_total: int
    ats_formatted: str
    ats_keywords: list[dict]
    deal_breakers: list[dict]
    requirement_matches: list[dict]
    unfilled_gaps: list[str]
    ats_ceiling: int
    ats_potential: int
    gap_potentials: list[dict]
    low_fit_warning: bool
    matched_keywords: list[str]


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


def _extract_unfilled_gaps(gap_triage: list[dict] | None) -> list[str]:
    return [
        g.get("skill", "")
        for g in (gap_triage or [])
        if isinstance(g, dict) and g.get("status") == "needs_user_input" and g.get("skill")
    ]


def _gap_short_label(gap: str, matched_kws: list[str]) -> str:
    """Derive a concise label (e.g. 'MCP', 'n8n', 'Docker') for a gap row."""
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
            m_tok = re.search(
                rf"(?<![A-Za-z0-9]){re.escape(kw)}(?![A-Za-z0-9])",
                cleaned,
                re.IGNORECASE,
            )
            if m_tok:
                rendered.append(m_tok.group(0))
            else:
                rendered.append(kw.upper() if len(kw) <= 3 else kw)
        return " / ".join(rendered)

    stripped = re.sub(r"\s*\([^)]*\)\s*$", "", cleaned).strip()
    low = stripped.lower()
    for opener in CHIP_OPENERS:
        if low.startswith(opener + " "):
            stripped = stripped[len(opener):].strip()
            break
    return stripped[:32].rstrip(" ,;:-") or cleaned[:32]


def _compute_optional_only_terms(job_text: str, req_matches: list[dict]) -> set[str]:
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
    return (optional_missing_terms - required_missing_terms) | (
        extract_optional_only_terms(job_text) if job_text.strip() else set()
    )


def _resolve_user_declines_for_gap_potentials(
    missing_skills: str,
    gap_triage: list[dict] | None,
    declined: list[str],
) -> tuple[str, set[str]]:
    """Filter out Improver Decline-Protocol echoes of unconfirmed Step-1 gaps so
    unlockable per-gap '+N' values only zero out user-declined ('Do NOT feature')
    or explicitly declined gaps."""
    declined_for_gaps: list[str] = []
    for line in str(missing_skills or "").splitlines():
        n_line = _norm_blocker_key(line)
        if (
            n_line.startswith("do not feature")
            or n_line.startswith("don't feature")
            or n_line.startswith("dont feature")
        ):
            declined_for_gaps.append(line.strip())

    unconfirmed_gap_norms: set[str] = set()
    unconfirmed_gap_tools: set[str] = set()
    explicitly_declined_norms: set[str] = set()
    for row in (gap_triage or []):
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

    explicit_dnf_tools = _extract_declined_tools(
        declined_for_gaps + list(explicitly_declined_norms)
    )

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

    gap_declined_blob = "\n".join(_norm_blocker_key(d) for d in declined_for_gaps if d)
    gap_declined_norms = {_norm_blocker_key(d) for d in declined_for_gaps if d}
    gap_declined_tools = _extract_declined_tools(declined_for_gaps)
    return gap_declined_blob, gap_declined_norms, gap_declined_tools


def _compute_point_metrics(
    *,
    job_text: str,
    optimized_resume: str,
    source_resume: str,
    human_notes: str,
    ats_pct: float,
    ats_keywords: list[dict],
    req_matches: list[dict],
    gap_triage: list[dict],
    missing_skills: str,
    declined: list[str],
) -> dict[str, Any]:
    """Single-pass calculation of ceiling, potential, per-gap points, and low-fit flag."""
    unfilled_gaps = _extract_unfilled_gaps(gap_triage)
    low_fit_warning = bool(float(ats_pct or 0.0) < LOW_FIT_ATS_THRESHOLD)
    blocker_keys = _blocker_keys(unfilled_gaps, declined)
    req_gaps = sum(
        1 for r in (req_matches or [])
        if isinstance(r, dict)
        and r.get("status") == "gap"
        and not r.get("optional")
        and not is_optional_requirement(r.get("requirement", ""))
    )

    kw_rows = list(ats_keywords or [])
    if not kw_rows and job_text.strip() and optimized_resume.strip():
        kw_rows = compute_ats_match(job_text, optimized_resume).get("keywords") or []

    total_pts = sum(int(k.get("weight", 1) or 0) for k in kw_rows if isinstance(k, dict))
    if not (kw_rows and total_pts > 0):
        ceiling = min(99, max(0, round(ats_pct))) if (blocker_keys or req_gaps > 0) else 100
        if declined:
            potential = min(99, max(0, round(ats_pct)))
        elif unfilled_gaps or req_gaps > 0:
            potential = 100
        else:
            potential = 100 if ats_pct >= 100 else max(0, min(100, round(ats_pct)))
        gap_potentials = [
            {
                "skill": gap,
                "label": _gap_short_label(gap, []),
                "points": 0,
                "display": f"{_gap_short_label(gap, [])}: +0",
                "keywords": [],
            }
            for gap in unfilled_gaps
        ]
        return {
            "unfilled_gaps": unfilled_gaps,
            "ats_ceiling": ceiling,
            "ats_potential": potential,
            "gap_potentials": gap_potentials,
            "low_fit_warning": low_fit_warning,
        }

    optional_only = _compute_optional_only_terms(job_text, req_matches)

    evidence_raw = "\n".join(p for p in (source_resume.strip(), human_notes.strip()) if p)
    evidence_lower = _flatten_link_targets(
        evidence_raw.replace("\r", " ").replace("\n", " ").replace("\t", " ")
    ).lower()
    canonical_evidence = {t.lower() for t in matching_tools(evidence_lower)}

    declined_blob = "\n".join(_norm_blocker_key(d) for d in declined if d)
    declined_tools = _extract_declined_tools(declined)

    gap_declined_blob, gap_declined_norms, gap_declined_tools = _resolve_user_declines_for_gap_potentials(
        missing_skills, gap_triage, declined
    )

    blocked_pts = 0
    reachable_pts = 0
    declined_pts = 0
    optional_missing_pts = 0
    missing_entries: list[dict] = []

    for k in kw_rows:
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
        is_optional = kw in optional_only

        if k.get("found"):
            if is_declined:
                blocked_pts += weight
                declined_pts += weight
            else:
                reachable_pts += weight
            continue

        # Missing keyword: update potential counters
        if is_declined:
            declined_pts += weight
            blocked_pts += weight
        elif is_optional:
            optional_missing_pts += weight
        else:
            reachable_pts += weight

        # Ceiling evidence check (only for non-declined, non-optional missing)
        if not is_declined and not is_optional:
            if not evidence_lower:
                blocked_pts += weight
            else:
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

        if unfilled_gaps:
            kw_canon_pref = {t.lower() for t in matching_tools(f"kw: {kw}")}
            is_gap_declined = (
                kw in gap_declined_tools
                or bool(kw_canon_pref & gap_declined_tools)
                or (bool(gap_declined_blob) and _keyword_found_in_text(kw, gap_declined_blob)[0])
            )
            missing_entries.append({
                "kw": kw,
                "weight": weight,
                "canon": kw_canon_pref,
                "declined": is_gap_declined,
                "optional": is_optional,
            })

    if blocked_pts <= 0:
        ceiling = 100
    else:
        raw_ceiling = round(100 * max(0, total_pts - blocked_pts) / total_pts)
        floor_pct = min(99, max(0, round(ats_pct)))
        ceiling = min(99, max(floor_pct, raw_ceiling))

    if declined_pts <= 0 and optional_missing_pts <= 0 and not declined:
        potential = 100
    else:
        raw_potential = round(100 * max(0, reachable_pts) / total_pts)
        if declined_pts > 0 or declined:
            potential = min(99, max(0, raw_potential))
        else:
            floor_pct = min(99, max(0, round(ats_pct)))
            potential = min(99, max(floor_pct, raw_potential))

    gap_potentials: list[dict] = []
    for gap in unfilled_gaps:
        gap_norm = _norm_blocker_key(gap)
        gap_canon = {t.lower() for t in matching_tools(f"gap: {gap}")}
        gap_declined = bool(gap_canon & gap_declined_tools) or (
            bool(gap_declined_blob) and gap_norm in gap_declined_norms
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
        gap_potentials.append({
            "skill": gap,
            "label": label,
            "points": points,
            "display": f"{label}: +{points}",
            "keywords": matched_kws,
        })

    return {
        "unfilled_gaps": unfilled_gaps,
        "ats_ceiling": ceiling,
        "ats_potential": potential,
        "gap_potentials": gap_potentials,
        "low_fit_warning": low_fit_warning,
    }


def assess_ats(
    job_text: str,
    optimized_resume: str,
    *,
    source_resume: str = "",
    human_notes: str = "",
    gap_triage: list[dict] | None = None,
    missing_skills: str = "",
    declined_requests: list[str] | None = None,
    semantic_matches: set[str] | None = None,
    precomputed_ats: dict | None = None,
) -> AtsAssessment:
    """Run the full deterministic ATS assessment behind one interface."""
    sem = set(semantic_matches or ())
    if precomputed_ats is not None:
        ats = apply_semantic_matches(precomputed_ats, sem) if sem else precomputed_ats
    else:
        ats = compute_ats_match(job_text, optimized_resume, semantic_matches=sem)

    declined = [str(d).strip() for d in (declined_requests or []) if str(d).strip()]
    req_matches = compute_requirement_match_table(
        job_text,
        optimized_resume,
        sem,
        human_notes=human_notes,
        declined_requests=declined_requests or (),
    )
    kw_rows = list(ats.get("keywords") or [])
    matched_kws = sorted({
        r["keyword"].strip().lower()
        for r in kw_rows
        if r.get("found") and r.get("keyword")
    })
    point_metrics = _compute_point_metrics(
        job_text=job_text or "",
        optimized_resume=optimized_resume or "",
        source_resume=source_resume or "",
        human_notes=human_notes or "",
        ats_pct=float(ats.get("percentage") or 0.0),
        ats_keywords=kw_rows,
        req_matches=req_matches,
        gap_triage=list(gap_triage or []),
        missing_skills=missing_skills or "",
        declined=declined,
    )
    return AtsAssessment(
        ats_percentage=float(ats.get("percentage") or 0.0),
        ats_match_count=int(ats.get("match_count") or 0),
        ats_total=int(ats.get("total") or 0),
        ats_formatted=str(ats.get("formatted") or ""),
        ats_keywords=kw_rows,
        deal_breakers=list(ats.get("deal_breakers") or []),
        requirement_matches=req_matches,
        unfilled_gaps=point_metrics["unfilled_gaps"],
        ats_ceiling=point_metrics["ats_ceiling"],
        ats_potential=point_metrics["ats_potential"],
        gap_potentials=point_metrics["gap_potentials"],
        low_fit_warning=point_metrics["low_fit_warning"],
        matched_keywords=matched_kws,
    )


def project_ats_metrics(state: dict) -> dict[str, Any]:
    """Compute or return precomputed ceiling/potential/gap_potentials/low_fit fields."""
    if state.get("ats_assessment_computed") and all(
        k in state
        for k in ("unfilled_gaps", "ats_ceiling", "ats_potential", "gap_potentials", "low_fit_warning")
    ):
        return {
            "unfilled_gaps": list(state.get("unfilled_gaps") or []),
            "ats_ceiling": int(state["ats_ceiling"]),
            "ats_potential": int(state["ats_potential"]),
            "gap_potentials": list(state.get("gap_potentials") or []),
            "low_fit_warning": bool(state["low_fit_warning"]),
        }

    source_resume = str(state.get("resume_text") or "").strip()
    if not source_resume:
        orig = str(state.get("original_resume") or "").strip()
        if orig and not _LOCAL_PATH_OR_URL_RE.match(orig):
            source_resume = orig

    declined = [str(d).strip() for d in (state.get("declined_requests") or []) if str(d).strip()]
    return _compute_point_metrics(
        job_text=str(state.get("job_text") or ""),
        optimized_resume=str(state.get("optimized_resume") or ""),
        source_resume=source_resume,
        human_notes=str(state.get("human_notes") or ""),
        ats_pct=float(state.get("ats_percentage") or 0.0),
        ats_keywords=list(state.get("ats_keywords") or []),
        req_matches=list(state.get("requirement_matches") or []),
        gap_triage=list(state.get("gap_triage") or []),
        missing_skills=str(state.get("missing_skills") or ""),
        declined=declined,
    )


def _effective_gap_triage(state: dict) -> list[dict]:
    """Re-evaluates Step 1 gap_triage against current evidence/notes/declines."""
    raw_triage = state.get("gap_triage") or []
    prior_meta: dict[str, dict[str, str]] = {}
    skills: list[str] = []
    for item in raw_triage:
        if not isinstance(item, dict):
            continue
        skill = str(item.get("skill") or "").strip()
        if not skill:
            continue
        skills.append(skill)
        meta: dict[str, str] = {}
        if item.get("importance"):
            meta["importance"] = str(item["importance"])
        if item.get("evidence_tier"):
            meta["evidence_tier"] = str(item["evidence_tier"])
        if meta:
            prior_meta[skill.lower()] = meta
    if not skills:
        return []
    recomputed = classify_gap_triage(
        "\n".join(skills),
        str(state.get("resume_text") or ""),
        str(state.get("human_notes") or ""),
        declined_requests=state.get("declined_requests") or [],
    )
    return [
        {**row, **prior_meta[str(row.get("skill") or "").strip().lower()]}
        if str(row.get("skill") or "").strip().lower() in prior_meta
        else row
        for row in recomputed
    ]


def _has_evidenced_req_gap(state: dict) -> bool:
    """True if any requirement gap/partial row is missing a term that already
    appears in the candidate's resume_text or human_notes (and isn't declined)."""
    req_matches = state.get("requirement_matches") or []
    if not isinstance(req_matches, list) or not req_matches:
        return False
    evidence = "\n".join(
        str(state.get(k) or "") for k in ("resume_text", "human_notes")
    ).strip().lower()
    if not evidence:
        return False

    declined = _extract_declined_tools(state.get("declined_requests"))
    for row in req_matches:
        if not isinstance(row, dict) or row.get("status") not in {"gap", "partial"}:
            continue
        for kw in row.get("missing") or []:
            kw_s = str(kw or "").strip().lower()
            if not kw_s or kw_s in declined:
                continue
            kw_tools = {t.lower() for t in matching_tools(kw_s)}
            if kw_tools & declined:
                continue
            if _keyword_found_in_text(kw_s, evidence)[0]:
                return True
    return False


def evaluate_polish_gate(
    state: dict,
    *,
    score_threshold: int | None = None,
    max_iterations: int | None = None,
    polish_skip_ats_threshold: int | None = None,
    polish_skip_quality_threshold: int | None = None,
) -> tuple[bool, str]:
    """Determines whether another polish pass should run and returns an auditable reason.

    Skips polishing ONLY when review failed, MAX_ITERATIONS is reached, sanitized
    feedback is empty, quality >= threshold AND all three quality/coverage
    conditions hold together (`ats_percentage >= threshold`, `0` high-severity
    gaps, `llm_quality_score >= quality_threshold`), OR quality >= threshold and
    every remaining gap in `gap_triage` is `needs_user_input` (none rephrasable).
    """
    from . import config as _cfg

    s_thresh = _cfg.SCORE_THRESHOLD if score_threshold is None else score_threshold
    max_it = _cfg.MAX_ITERATIONS if max_iterations is None else max_iterations
    ats_thresh = (
        _cfg.POLISH_SKIP_ATS_THRESHOLD
        if polish_skip_ats_threshold is None
        else polish_skip_ats_threshold
    )
    q_thresh = (
        _cfg.POLISH_SKIP_QUALITY_THRESHOLD
        if polish_skip_quality_threshold is None
        else polish_skip_quality_threshold
    )

    if state.get("review_failed", False):
        return False, "skipped: reviewer failed - proceeding with current draft"
    if int(state.get("iteration") or 0) >= max_it:
        return False, f"skipped: max iterations ({max_it}) reached"
    feedback = (state.get("feedback") or "").strip()
    if not feedback:
        return False, "skipped: no actionable reviewer feedback remaining"

    ats_pct = float(state.get("ats_percentage") or 0.0)
    llm_q = int(state.get("llm_quality_score") or 0)

    req_matches = state.get("requirement_matches")
    if isinstance(req_matches, list):
        high_gaps = sum(
            1 for r in req_matches
            if isinstance(r, dict)
            and r.get("status") == "gap"
            and not is_optional_requirement(r.get("requirement", ""))
        )
    else:
        high_gaps = 1 if (state.get("missing_skills") or "").strip() else 0

    if ats_pct >= ats_thresh and high_gaps == 0 and llm_q >= q_thresh:
        return (
            False,
            f"skipped: ATS {ats_pct:.0f}% >= {ats_thresh}%, "
            f"0 high-severity gaps, quality {llm_q} >= {q_thresh}",
        )

    effective_triage = _effective_gap_triage(state)
    if (
        llm_q >= q_thresh
        and effective_triage
        and all(item.get("status") == "needs_user_input" for item in effective_triage)
        and not _has_evidenced_req_gap(state)
    ):
        return (
            False,
            f"skipped: all {len(effective_triage)} remaining gap(s) are "
            f"needs_user_input (ATS {ats_pct:.0f}%, quality {llm_q} >= {q_thresh})",
        )

    score = int(state.get("score") or 0)
    if score >= s_thresh:
        return (
            True,
            f"polisher: feedback/gaps remain (ATS {ats_pct:.0f}%, gaps={high_gaps}, quality={llm_q})",
        )
    return (
        True,
        f"polisher: composite {score} < {s_thresh} (ATS {ats_pct:.0f}%, gaps={high_gaps}, quality={llm_q})",
    )
