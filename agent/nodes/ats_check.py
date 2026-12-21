"""NODE 4: ATS Check - deterministic keyword match + semantic verification + composite score."""
from ..state import AgentState, SYSTEM_GUARDRAIL, _untrusted, SemanticReview
from ..config import ATS_SCORE_WEIGHT, BEST_OF_REVIEWER_MARGIN, LLM_SCORE_WEIGHT
from ..ats import compute_ats_match
from ..ats_assessment import assess_ats, evaluate_polish_gate
from ..helpers import _safe_print, _safe_truncate
from ..llm_gateway import default_gateway
from ..resume_normalization import normalize_markdown_links
from ..bullet_impact import compute_bullet_impact
from ..bullet_sources import compute_bullet_sources
from ..resume_lint import lint_resume
from langchain_core.messages import HumanMessage, SystemMessage

# Bump when the semantic-verification prompt or policy changes materially.
ATS_SEMANTIC_PROMPT_VERSION = "ats-semantic@1"


def _semantic_verify_missing(resume_text: str, missing_keywords: list[str],
                             max_keywords: int = 8) -> set[str]:
    """Asks the fast LLM which 'missing' keywords the resume actually expresses
    in different words. Returns keywords to reclassify as semantic matches."""
    keywords = [k for k in missing_keywords if k][:max_keywords]
    if not keywords:
        return set()

    prompt = f"""
    For each keyword below, decide whether the resume ALREADY expresses that
    concept using different wording. Be strict: only mark genuinely_missing=false
    if the resume clearly demonstrates the concept, even under a different name
    (e.g. "built Airflow pipelines" expresses "ETL orchestration").

    Keywords: {keywords}

    {_untrusted('RESUME', _safe_truncate(resume_text, 6000, 'Resume (semantic check)'))}

    Return one verdict per keyword.
    """
    try:
        # MR5: the same schema-repair ladder the reviewer uses (the
        # "Tool choice is required" flake class hit the reviewer THEN the
        # ATS semantic check). One repair attempt showing the model its own
        # answer + the schema before degrading to "keep keywords as
        # missing" - the safe failure direction.
        review = default_gateway().invoke_structured(
            "fast",
            SemanticReview,
            [
                SystemMessage(content=SYSTEM_GUARDRAIL),
                HumanMessage(content=prompt),
            ],
            label="ats-semantic",
        ).value
        expressed = {v.keyword.strip().lower() for v in review.verdicts
                     if not v.genuinely_missing}
        _safe_print(f"-> Semantic matches: {len(expressed)} expressed")  # Item 10: keyword text not logged
        return expressed
    except Exception as e:
        _safe_print("   [Warning] Semantic verification failed. Keeping keywords as missing.")  # Item 10: drop {e}
        return set()


def ats_check_node(state: AgentState):
    _safe_print(f"\n--- NODE 4: ATS KEYWORD CHECK ---")

    base_result = compute_ats_match(state['job_text'], state['optimized_resume'])

    missing_kws = [r["keyword"] for r in base_result["keywords"] if not r["found"]]
    semantic = _semantic_verify_missing(state['optimized_resume'], missing_kws)

    raw_source = (state.get('resume_text') or '').strip()
    if not raw_source:
        orig_cand = (state.get('original_resume') or '').strip()
        if orig_cand and not (
            orig_cand.startswith("http://")
            or orig_cand.startswith("https://")
            or orig_cand.startswith("/")
            or (len(orig_cand) > 2 and orig_cand[1:3] == ":\\")
        ):
            raw_source = orig_cand

    assessment = assess_ats(
        state['job_text'],
        state['optimized_resume'],
        source_resume=raw_source,
        human_notes=state.get('human_notes', ''),
        gap_triage=state.get('gap_triage') or [],
        missing_skills=state.get('missing_skills') or '',
        declined_requests=state.get('declined_requests') or [],
        semantic_matches=semantic,
        precomputed_ats=base_result,
    )
    result = {
        "percentage": assessment.ats_percentage,
        "match_count": assessment.ats_match_count,
        "total": assessment.ats_total,
        "formatted": assessment.ats_formatted,
        "keywords": assessment.ats_keywords,
    }
    requirement_table = assessment.requirement_matches

    # Round 13 (roadmap 12): the Google XYZ bullet-impact audit for THIS
    # draft - deterministic, zero LLM calls (the Fit-table precedent).
    # Follows the SAME best-of guard: a regressed polish pass keeps the
    # audit that describes the resume that actually ships.
    bullet_table = compute_bullet_impact(state['optimized_resume'])
    craft_table = lint_resume(
        state['optimized_resume'],
        job_text=state.get('job_text') or '',
        source_resume=raw_source,
        bullet_impact=bullet_table,
        target_pages=int(state.get('target_pages') or 1),
    )

    # Round 16: the per-bullet typed source rows for THIS draft - which
    # original bullet each optimized bullet traces to and which measured
    # outcomes a rewrite dropped (the integrity scan's rounding tolerance
    # applies, so "96.2% -> 96%" is kept). Deterministic, zero LLM calls;
    # rides the SAME best-of guard. For file/URL imports original_resume
    # carries the SOURCE (a path/URL), not text - live trace cab7f3f7
    # (Nov 15): a PDF upload left the provenance empty on a fully
    # bulleted resume. The loader's resume_text IS the original content
    # then, so bind against whichever side has bullets. Both sides go
    # through the pre-pass (run d946bb5f, Nov 16): the raw upload's
    # hyphen-split words and wrapped fragments never bind against the
    # cleaned optimized text otherwise.
    raw_original = state.get('original_resume') or ''
    original_text = normalize_markdown_links(raw_original)
    source_table = compute_bullet_sources(original_text,
                                          state['optimized_resume'])
    if not source_table:
        loaded = (state.get('resume_text') or '').strip()
        if loaded and loaded != raw_original.strip():
            source_table = compute_bullet_sources(
                normalize_markdown_links(loaded), state['optimized_resume'])

    curr_review_failed = bool(state.get("review_failed"))
    llm_quality = state.get('llm_quality_score', 0)
    if curr_review_failed:
        composite = round(result["percentage"])
        score_label = "ATS-only (review unavailable)"
        _safe_print(f"-> ATS Match: {result['percentage']}% ({result['match_count']}/{result['total']})")
        _safe_print(f"-> Composite score: {composite}/100 ({score_label})")
    else:
        composite = round(
            ATS_SCORE_WEIGHT * result['percentage'] + LLM_SCORE_WEIGHT * llm_quality
        )
        score_label = ""
        _safe_print(f"-> ATS Match: {result['percentage']}% ({result['match_count']}/{result['total']})")
        _safe_print(f"-> Composite score: {composite}/100 (ATS {result['percentage']:.0f}% x 0.6 + LLM quality {llm_quality} x 0.4)")

    # Deterministic-first Best-of Guard:
    # 1. Exclude failed reviews from best-of comparisons against reviewed drafts.
    # 2. Reject Draft #2 immediately if any previously matched ATS keyword is lost
    #    or if ats_percentage drops (regardless of subjective reviewer noise).
    # 3. If deterministic signals strictly improve (ATS% up, 0 matched keywords lost),
    #    adopt unless reviewer score suffered a catastrophic regression.
    # 4. If deterministic signals tie (ATS% equal, 0 matched keywords lost),
    #    require a minimum reviewer margin (+BEST_OF_REVIEWER_MARGIN, default 5)
    #    to win on reviewer score alone.
    curr_matched = assessment.matched_keywords
    best = dict(state.get("best_result") or {})
    best_score = int(best.get("score", -1))
    adopt_current = best_score < 0
    decision_reason = (
        f"initial Draft #1 (ATS {result['percentage']:.0f}%, review unavailable -> ATS-only {composite})"
        if curr_review_failed
        else f"initial Draft #1 (ATS {result['percentage']:.0f}%, quality {llm_quality}, composite {composite})"
    )

    if best_score >= 0:
        best_ats = float(best.get("ats_percentage", 0.0))
        curr_ats = float(result["percentage"])
        best_llm = int(best.get("llm_quality_score", 0))
        best_review_failed = bool(best.get("review_failed"))
        best_matched = set(best.get("matched_keywords") or [])
        lost_keywords = sorted(best_matched - set(curr_matched))
        ats_delta = curr_ats - best_ats
        llm_delta = llm_quality - best_llm

        if curr_review_failed and not best_review_failed:
            adopt_current = False
            decision_reason = (
                f"rejected Draft #{state.get('iteration', 2)}: review_failed "
                f"(excluded from best-of comparison; keeping reviewed Draft #1)"
            )
        elif lost_keywords:
            adopt_current = False
            decision_reason = (
                f"rejected Draft #{state.get('iteration', 2)}: lost matched keyword(s) "
                + ", ".join(lost_keywords[:5])
            )
        elif ats_delta < -1e-6:
            adopt_current = False
            decision_reason = (
                f"rejected Draft #{state.get('iteration', 2)}: ATS dropped "
                f"{best_ats:.1f}% -> {curr_ats:.1f}%"
            )
        elif best_review_failed and not curr_review_failed:
            adopt_current = True
            decision_reason = (
                f"adopted Draft #{state.get('iteration', 2)}: valid review replaced unreviewed Draft #1 "
                f"(ATS {curr_ats:.1f}%, quality {llm_quality})"
            )
        elif curr_review_failed and best_review_failed:
            if ats_delta > 1e-6:
                adopt_current = True
                decision_reason = (
                    f"adopted Draft #{state.get('iteration', 2)}: ATS improved "
                    f"{best_ats:.1f}% -> {curr_ats:.1f}% (both drafts unreviewed)"
                )
            else:
                adopt_current = False
                decision_reason = (
                    f"kept Draft #1: ATS tied ({curr_ats:.1f}%, both drafts unreviewed)"
                )
        elif ats_delta > 1e-6:
            if llm_delta < -15 and composite < best_score:
                adopt_current = False
                decision_reason = (
                    f"rejected Draft #{state.get('iteration', 2)}: severe quality drop "
                    f"({best_llm} -> {llm_quality}) outweighed ATS gain"
                )
            else:
                adopt_current = True
                decision_reason = (
                    f"adopted Draft #{state.get('iteration', 2)}: ATS improved "
                    f"{best_ats:.1f}% -> {curr_ats:.1f}% (0 lost keywords)"
                )
        else:
            if llm_delta >= BEST_OF_REVIEWER_MARGIN:
                adopt_current = True
                decision_reason = (
                    f"adopted Draft #{state.get('iteration', 2)}: ATS tied ({curr_ats:.1f}%), "
                    f"reviewer improved {best_llm} -> {llm_quality} (+{llm_delta} >= +{BEST_OF_REVIEWER_MARGIN})"
                )
            else:
                adopt_current = False
                decision_reason = (
                    f"kept Draft #1: ATS tied ({curr_ats:.1f}%), reviewer delta {llm_delta:+d} "
                    f"< +{BEST_OF_REVIEWER_MARGIN} tiebreak margin"
                )

    if adopt_current:
        best = {
            "score": composite,
            "score_label": score_label,
            "review_failed": curr_review_failed,
            "optimized_resume": state["optimized_resume"],
            "ats_result": result["formatted"],
            "ats_percentage": result["percentage"],
            "llm_quality_score": llm_quality,
            "reviewer_model": state.get("reviewer_model") or "",
            "reviewer_method": state.get("reviewer_method") or "",
            "reviewer_fallback_used": bool(state.get("reviewer_fallback_used")),
            "matched_keywords": curr_matched,
            "ats_keywords": list(assessment.ats_keywords),
            "requirement_matches": requirement_table,
            "unfilled_gaps": list(assessment.unfilled_gaps),
            "ats_ceiling": assessment.ats_ceiling,
            "ats_potential": assessment.ats_potential,
            "gap_potentials": list(assessment.gap_potentials),
            "low_fit_warning": assessment.low_fit_warning,
            "ats_assessment_computed": True,
            "bullet_impact": bullet_table,
            "bullet_sources": source_table,
            "craft_hints": craft_table,
        }
        _safe_print(f"-> Best-of Guard: {decision_reason}")
        out = {
            "ats_result": assessment.ats_formatted,
            "ats_percentage": assessment.ats_percentage,
            "ats_keywords": list(assessment.ats_keywords),
            "score": composite,
            "score_label": score_label,
            "review_failed": curr_review_failed,
            "llm_quality_score": llm_quality,
            "unfilled_gaps": list(assessment.unfilled_gaps),
            "ats_ceiling": assessment.ats_ceiling,
            "ats_potential": assessment.ats_potential,
            "gap_potentials": list(assessment.gap_potentials),
            "low_fit_warning": assessment.low_fit_warning,
            "ats_assessment_computed": True,
            "best_result": best,
            "best_of_decision": decision_reason,
            "requirement_matches": requirement_table,
            "bullet_impact": bullet_table,
            "bullet_sources": source_table,
            "craft_hints": craft_table,
            "prompt_versions": {"ats-semantic": ATS_SEMANTIC_PROMPT_VERSION},
        }
        _, out["polish_decision"] = evaluate_polish_gate({**state, **out})
        return out

    _safe_print(f"-> Best-of Guard: {decision_reason}")
    out = {
        "ats_result": best["ats_result"],
        "ats_percentage": best["ats_percentage"],
        "ats_keywords": list(best.get("ats_keywords") or result.get("keywords") or []),
        "score": best["score"],
        "score_label": best.get("score_label") or "",
        "review_failed": bool(best.get("review_failed", False)),
        "optimized_resume": best["optimized_resume"],
        "llm_quality_score": best["llm_quality_score"],
        "unfilled_gaps": list(best.get("unfilled_gaps") or assessment.unfilled_gaps),
        "ats_ceiling": best.get("ats_ceiling", assessment.ats_ceiling),
        "ats_potential": best.get("ats_potential", assessment.ats_potential),
        "gap_potentials": list(best.get("gap_potentials") or assessment.gap_potentials),
        "low_fit_warning": bool(best.get("low_fit_warning", assessment.low_fit_warning)),
        "ats_assessment_computed": bool(best.get("ats_assessment_computed", False)),
        "reviewer_model": best.get("reviewer_model") or state.get("reviewer_model") or "",
        "reviewer_method": best.get("reviewer_method") or state.get("reviewer_method") or "",
        "reviewer_fallback_used": bool(best.get("reviewer_fallback_used", state.get("reviewer_fallback_used"))),
        "best_result": best,
        "best_of_decision": decision_reason,
        "requirement_matches": list(best.get("requirement_matches") or []),
        "bullet_impact": list(best.get("bullet_impact") or []),
        "bullet_sources": list(best.get("bullet_sources") or []),
        "craft_hints": list(best.get("craft_hints") or []),
        "prompt_versions": {"ats-semantic": ATS_SEMANTIC_PROMPT_VERSION},
    }
    _, out["polish_decision"] = evaluate_polish_gate({**state, **out})
    return out
