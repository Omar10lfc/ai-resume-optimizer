"""MR2: deterministic requirement-level match record (explainable fit table).

Dossier-study pattern (AienTech/dossier `match-requirements.ts`), re-implemented
from scratch in this repo's own matcher machinery (AGPL-safe: patterns only).
The philosophy carries over: segmentation, classification, and reasons ALL run
in code - no model decides what "covered" means - while reusing the ATS
semantic verifier's reclassification set (passed in by ats_check) so "the
resume expresses it in different words" counts as coverage consistently in
both views. No extra LLM call is made here.

The ATS percentage is untouched (it is calibrated and honest); the table
answers a different question: WHICH requirements are covered. A front-page
"ATS 100%" produced by echoing JD vocabulary with zero requirement coverage is
exposed instantly as gap rows (the analytical failure class keyword matching
alone cannot see).

Rows are recomputed per ATS pass and follow the best-of guard (ats_check keeps
the winner's table), so the payload always describes the resume that ships -
the polisher can never leave the table describing a regressed draft.
"""

import re

from .ats import (
    _boundary_contains,
    _classify_keyword_tier,
    _extract_keywords,
    _flatten_link_targets,
    _keyword_found_in_text,
    _strip_boilerplate_sections,
)

# Cap keeps the payload light and the table readable; requirement-dense JDs
# truncate by first appearance (top-of-posting requirements lead any JD).
_MAX_REQUIREMENTS = 12

# Bare fragments ("Requirements", "You have:") never make rows; real
# requirement lines carry at least an amount of verbage.
_MIN_CANDIDATE_WORDS = 4

_BULLET_RE = re.compile(r"^\s*(?:[-*\u2022\u25aa\u25cf]|\d{1,2}[.)])\s+")
_MD_HEADING_RE = re.compile(r"^#{1,6}\s+")
_URL_RE = re.compile(r"https?://\S+|www\.\S+")
_SENTENCE_SPLIT_RE = re.compile(r"(?<=[.!?])\s+")

_OPTIONAL_HEADING_RE = re.compile(
    r"^\s*(?:#+\s*)?(?:\*\*)?\s*"
    r"(?:nice[- ]to[- ]have|good[- ]to[- ]have|"
    r"preferred(?:\s+(?:qualifications|skills|experience|background))?|"
    r"bonus(?:\s+(?:skills|points|qualifications))?|"
    r"optional(?:\s+(?:skills|qualifications))?)\s*:?\s*(?:\*\*)?\s*$",
    re.IGNORECASE,
)
_REQUIRED_HEADING_RE = re.compile(
    r"^\s*(?:#+\s*)?(?:\*\*)?\s*"
    r"(?:requirements|qualifications|required(?:\s+(?:qualifications|skills|experience))?|"
    r"responsibilities|duties|what\s+you.?ll\s+do|who\s+you\s+are|"
    r"skills|must[- ]haves?|your\s+(?:skills|experience|responsibilities)|"
    r"you\s+have)\s*:?\s*(?:\*\*)?\s*$",
    re.IGNORECASE,
)
_OPTIONAL_LINE_PREFIX_RE = re.compile(
    r"^(?:nice[- ]to[- ]have|good[- ]to[- ]have|preferred|bonus|optional)\s*:\s*|"
    r"^it\s+would\s+be\s+nice\s+if\b",
    re.IGNORECASE,
)
_OPTIONAL_LINE_PHRASE_RE = re.compile(
    r"\b(?:is\s+a\s+plus|would\s+be\s+a\s+plus|is\s+a\s+bonus|nice\s+to\s+have)\b|"
    r"\((?:optional|preferred|nice[- ]to[- ]have|bonus)\)",
    re.IGNORECASE,
)
_JOB_TITLE_PREFIX_RE = re.compile(
    r"^(?:job\s+title|title|role|position)\s*:\s*",
    re.IGNORECASE,
)
_HIRING_BANNER_RE = re.compile(
    r"^(?:we(?:'re|\s+are)\s+hiring|join\s+us\s+as|hiring(?:\s+for)?)\b",
    re.IGNORECASE,
)
_REQ_CLAUSE_WORDS_RE = re.compile(
    r"\b(?:with|using|experience|years?|proficiency|expertise|skills?|knowledge|"
    r"degree|certification|certifications|license|credential|hands-on|ability|"
    r"understanding|familiarity|track\s+record|building|developing|managing)\b",
    re.IGNORECASE,
)
_ROLE_NOUN_RE = re.compile(
    r"\b(?:engineer|developer|architect|lead|manager|director|intern|"
    r"scientist|analyst|specialist|consultant|administrator|coordinator|"
    r"designer|officer|researcher|nurse|accountant|vp)\b",
    re.IGNORECASE,
)
_SMALL_TITLE_CONNECTORS = frozenset({"of", "and", "in", "for", "at", "to", "on", "the", "a", "an"})
_VAGUE_OR_RE = re.compile(
    r"\b(?:similar|comparable|equivalent|other|related|such\s+as|etc)\b",
    re.IGNORECASE,
)
_OR_LEFT_INTRO_RE = re.compile(
    r"^.*?\b(?:using|with|such\s+as|like|including|active|current|hold|valid|in|on)\s+",
    re.IGNORECASE,
)
_OR_RIGHT_TAIL_RE = re.compile(
    r"\s+(?:with|for|required|across|handling|to|that|who|building|and\s+(?:have|build|scale|design|manage|lead))\b.*$",
    re.IGNORECASE,
)

# Terms that describe the ROLE or the generic context of a posting, not
# requirements a resume can carry evidence for. Probe evidence (Nov 10,
# golden JD + run JDs): they dominated match/gap reasons with noise and would
# tell users to "add" engineer/developer/infrastructure - role filler filtered
# from the table's evidence/missing lists (statuses and ATS score unaffected).
# "apache/event/streaming" are prose around real skills ("Apache Kafka for
# event streaming"); the skill itself is the evidence.
_NON_EVIDENCE_TERMS = {
    "engineer", "engineers", "developer", "development",
    "infrastructure", "provisioning", "version control",
    "workflows", "automation", "data", "agent", "agents",
    "apache", "event", "streaming", "integrations",
}


def _normalize_jd_text(job_text: str) -> str:
    """Normalizes literal-escape payloads into real line structure.

    The golden-fixture bug class (runs before Sep 2026: literal "\n" escape
    sequences reached the engine and glued words together) never reaches the
    segmenter: "\\n" becomes a genuine line break here, so bullet parsing sees
    the payload a human read.
    """
    text = (job_text or "").replace("\\r", "\n").replace("\\n", "\n")
    text = text.replace("\\t", " ").replace("\t", " ").replace("\r", "\n")
    return text


def _clean_candidate(candidate: str) -> str:
    text = _URL_RE.sub("", candidate)
    return re.sub(r"\s+", " ", text).strip().rstrip(" -:;")


def is_optional_requirement(line: str, in_optional_section: bool = False) -> bool:
    """True when a requirement line or its heading marks it as nice-to-have/optional."""
    if in_optional_section:
        return True
    cleaned = (line or "").strip()
    return bool(_OPTIONAL_LINE_PREFIX_RE.search(cleaned) or _OPTIONAL_LINE_PHRASE_RE.search(cleaned))


def _is_job_title_line(line: str, is_structured: bool) -> bool:
    """True for posting job-title/banner lines that name the role, not a requirement."""
    if is_structured:
        return False
    cleaned = (line or "").strip()
    if not cleaned:
        return False
    if _JOB_TITLE_PREFIX_RE.match(cleaned) or _HIRING_BANNER_RE.match(cleaned):
        return True
    if cleaned.endswith(".") or _REQ_CLAUSE_WORDS_RE.search(cleaned):
        return False
    words = cleaned.split()
    if len(words) > 12 or not _ROLE_NOUN_RE.search(cleaned):
        return False
    alpha_tokens = re.findall(r"[A-Za-z][A-Za-z&/+-]*", cleaned)
    if not alpha_tokens:
        return False
    cap_or_conn = sum(
        1 for tok in alpha_tokens
        if tok[0].isupper() or tok.lower() in _SMALL_TITLE_CONNECTORS
    )
    return cap_or_conn / len(alpha_tokens) >= 0.75


def _split_requirement_candidates(job_text: str) -> list[tuple[str, bool, bool]]:
    """Segments the JD into (candidate, is_structured, is_optional) requirement lines.

    One candidate per non-empty source line: bullets/numbered items keep their
    content (is_structured=True), a heading is a marker only (a bare
    "Requirements" line is not a requirement) and toggles optional-section tracking
    for nice-to-have / preferred headings, and a prose line carrying several
    sentences splits at the sentence enders (is_structured=False).
    """
    text = _strip_boilerplate_sections(_normalize_jd_text(job_text))
    candidates: list[tuple[str, bool, bool]] = []
    in_optional_section = False
    for raw in text.split("\n"):
        line = raw.strip()
        if not line:
            continue
        if _OPTIONAL_HEADING_RE.match(line):
            in_optional_section = True
            continue
        if _REQUIRED_HEADING_RE.match(line) or _MD_HEADING_RE.match(line):
            in_optional_section = False
            continue
        bullet = _BULLET_RE.match(line)
        if bullet:
            content = line[bullet.end():].strip()
            if content:
                candidates.append((content, True, is_optional_requirement(content, in_optional_section)))
            continue
        for sentence in _SENTENCE_SPLIT_RE.split(line):
            sentence = sentence.strip()
            if sentence:
                candidates.append((sentence, False, is_optional_requirement(sentence, in_optional_section)))
    return candidates


_DECLINED_FRAMING_WORDS = frozenset({
    "do", "not", "feature", "never", "use", "using", "mention", "include",
    "avoid", "exclude", "declined", "decline", "add", "or", "and", "the",
    "with", "for", "from", "to", "in", "on", "of", "no", "tool", "tools",
    "skill", "skills", "experience", "request", "requested",
})


def _extract_declined_tools(declined_requests) -> set[str]:
    """Normalize declined tool/skill names from declined_requests entries."""
    from .ats import _STOPWORDS
    from .tool_claims import matching_tools

    declined: set[str] = set()
    for item in (declined_requests or ()):
        text = str(item or "").strip()
        if not text:
            continue
        declined |= {t.lower() for t in matching_tools(text)}
        for tok in re.findall(r"[a-zA-Z0-9#+/.:-]{2,}", text.lower()):
            cleaned = tok.strip(".-/:")
            if (
                cleaned
                and cleaned not in _DECLINED_FRAMING_WORDS
                and cleaned not in _STOPWORDS
                and any(c.isalpha() for c in cleaned)
            ):
                declined.add(cleaned)
    return declined


def _extract_req_named_tools(requirement: str) -> list[str]:
    """Extract specific named tools (canonical, alphanumeric, Tier-1, short-tech)
    mentioned directly inside a single requirement line.
    """
    from .ats import _SHORT_TECH_TERMS, _is_alnum_tool_token
    from .tool_claims import matching_tools

    found: list[str] = []
    seen: set[str] = set()

    def _add(term: str) -> None:
        t = (term or "").strip(".-/:").lower()
        if t and t not in seen:
            seen.add(t)
            found.append(t)

    # Maintain stable appearance order from requirement tokens first, then canonical.
    for raw in re.findall(r"[a-zA-Z0-9#+/.:-]{2,}", requirement.lower()):
        tok = raw.strip(".-/:")
        if not tok or not any(c.isalpha() for c in tok):
            continue
        if (
            _is_alnum_tool_token(tok)
            or tok in _SHORT_TECH_TERMS
            or _classify_keyword_tier(tok) == 3
            or "#" in tok
            or "+" in tok
        ):
            _add(tok)

    for canon in sorted(matching_tools(requirement)):
        _add(canon)

    return found


def _extract_or_groups(requirement: str, evidence: list[str]) -> list[list[list[str]]]:
    """Return disjunctive ('A, B, or C' / 'A or B') term groups in requirement.

    Each group is a list of alternatives, where each alternative is a list of
    evidence terms belonging exclusively to that alternative. Vague catch-alls
    like 'n8n or a similar automation platform' are rejected so named tools
    stay conjunctive and unmasked.
    """
    if not requirement or " or " not in requirement.lower() or not evidence:
        return []

    req_l = requirement.lower()
    clauses = re.split(r"[;()\n]+", requirement)
    raw_groups: list[tuple[list[str], str]] = []
    for clause in clauses:
        if " or " not in clause.lower():
            continue
        for m in re.finditer(r"\s*,?\s+\bor\b\s+", clause, re.IGNORECASE):
            left_raw = clause[:m.start()].strip()
            right_raw = clause[m.end():].strip()
            right_clause = re.split(r"[,.;]", right_raw, maxsplit=1)[0]
            right_clause = _OR_RIGHT_TAIL_RE.sub("", right_clause).strip()
            if not right_clause or not left_raw:
                continue

            if "," in left_raw:
                parts = [p.strip() for p in left_raw.split(",") if p.strip()]
                collected: list[str] = []
                for idx in range(len(parts) - 1, -1, -1):
                    part = parts[idx]
                    stripped = _OR_LEFT_INTRO_RE.sub("", part).strip()
                    collected.append(stripped or part)
                    if stripped != part:
                        break
                left_items = list(reversed(collected))
            else:
                stripped_left = _OR_LEFT_INTRO_RE.sub("", left_raw).strip()
                left_items = [stripped_left or left_raw]

            alts = [a.strip(" -:;") for a in (*left_items, right_clause) if a.strip(" -:;") ]
            if len(alts) < 2:
                continue
            if any(_VAGUE_OR_RE.search(a) for a in alts):
                continue
            # Full phrase span covered by this OR-list so conjunctive context outside
            # (e.g. 'LLM and RAG systems') stays required.
            first_alt = alts[0].lower()
            last_alt = alts[-1].lower()
            clause_l = clause.lower()
            s_idx = clause_l.find(first_alt)
            e_idx = clause_l.find(last_alt, max(0, s_idx))
            span = clause_l[s_idx:e_idx + len(last_alt)] if s_idx >= 0 and e_idx >= 0 else ""
            raw_groups.append((alts, span))

    if not raw_groups:
        return []

    outside_l = req_l
    for _, span in raw_groups:
        if span:
            outside_l = outside_l.replace(span, " ")

    groups: list[list[list[str]]] = []
    for alts, _span in raw_groups:
        alt_term_lists: list[list[str]] = []
        for alt in alts:
            alt_l = alt.lower()
            terms = [
                kw for kw in evidence
                if (
                    _boundary_contains(kw.lower(), alt_l)
                    or _keyword_found_in_text(kw, alt_l)[0]
                )
                and not (
                    _boundary_contains(kw.lower(), outside_l)
                    or _keyword_found_in_text(kw, outside_l)[0]
                )
            ]
            if terms:
                alt_term_lists.append(terms)
        distinct_sets = {tuple(sorted(t.lower() for t in lst)) for lst in alt_term_lists}
        if len(alt_term_lists) >= 2 and len(distinct_sets) >= 2:
            groups.append(alt_term_lists)
    return groups


def _classify_row(requirement: str, evidence: list[str], resume_lower: str,
                  semantic_keys: set[str], *,
                  declined_tools: set[str] = frozenset(),
                  named_tools: set[str] = frozenset(),
                  canonical_evidence: set[str] = frozenset(),
                  is_optional: bool = False) -> dict:
    """Classifies one requirement against the resume with human reasons.

    found/missing are the requirement's OWN key terms (the JD-vocabulary
    members the line names plus any specific named tools in the line), not a
    model's opinion: named tools require exact or alias presence in the
    resume/notes (never generic neighbor words or stem guessing) and declined
    tools can never be marked covered.
    """
    from .ats import _SYNONYMS, _boundary_contains, _is_alnum_tool_token
    from .tool_claims import matching_tools

    keyword_hit: dict[str, bool] = {}
    keyword_strict_hit: dict[str, bool] = {}
    for keyword in evidence:
        kw_l = keyword.lower()
        kw_canon = {t.lower() for t in matching_tools(keyword)}
        if kw_l in declined_tools or (kw_canon & declined_tools):
            keyword_hit[kw_l] = False
            keyword_strict_hit[kw_l] = False
            continue

        is_tool = (
            kw_l in named_tools
            or bool(kw_canon)
            or _classify_keyword_tier(keyword) == 3
            or _is_alnum_tool_token(kw_l)
        )
        if is_tool:
            exact_hit = _boundary_contains(kw_l, resume_lower)
            alias_hit = any(
                _boundary_contains(alias.lower(), resume_lower)
                for alias in _SYNONYMS.get(kw_l, [])
            )
            canon_hit = bool(kw_canon & canonical_evidence)
            strict = exact_hit or alias_hit or canon_hit
        else:
            strict, _method = _keyword_found_in_text(keyword, resume_lower)

        keyword_strict_hit[kw_l] = strict
        keyword_hit[kw_l] = strict or (kw_l in semantic_keys)

    or_satisfied_terms: set[str] = set()
    for alt_group in _extract_or_groups(requirement, evidence):
        satisfied = any(
            all(keyword_strict_hit.get(t.lower(), False) for t in alt_terms)
            for alt_terms in alt_group
        )
        if satisfied:
            for alt_terms in alt_group:
                for t in alt_terms:
                    t_l = t.lower()
                    if not keyword_hit.get(t_l, False):
                        or_satisfied_terms.add(t_l)

    found: list[str] = []
    missing: list[str] = []
    for keyword in evidence:
        kw_l = keyword.lower()
        if keyword_hit.get(kw_l, False):
            found.append(keyword)
        elif kw_l in or_satisfied_terms:
            continue
        else:
            missing.append(keyword)

    prefix = "Optional (nice to have): " if (is_optional and missing) else ""
    if not missing:
        return {"requirement": requirement, "status": "covered",
                "evidence": found, "missing": [],
                "reason": f"Covers all key terms ({', '.join(found)})."}
    if not found:
        return {"requirement": requirement, "status": "gap",
                "evidence": [], "missing": missing,
                "reason": f"{prefix}Missing from the resume: {', '.join(missing)}."}
    return {"requirement": requirement, "status": "partial",
            "evidence": found, "missing": missing,
            "reason": f"{prefix}Covers {', '.join(found)}; missing {', '.join(missing)}."}


def extract_optional_only_terms(job_text: str) -> set[str]:
    """Return lowercased skills/terms mentioned ONLY in nice-to-have/optional lines."""
    vocabulary = _extract_keywords(job_text or "", top_n=40)
    required_terms: set[str] = set()
    optional_terms: set[str] = set()
    for candidate, is_structured, is_optional in _split_requirement_candidates(job_text or ""):
        cleaned = _clean_candidate(candidate)
        if _is_job_title_line(cleaned, is_structured):
            continue
        req_l = cleaned.lower()
        target = optional_terms if is_optional else required_terms
        for kw in vocabulary:
            if _keyword_found_in_text(kw, req_l)[0]:
                target.add(kw.lower())
        for tool in _extract_req_named_tools(cleaned):
            target.add(tool.lower())
    return optional_terms - required_terms


def compute_requirement_match_table(job_text: str, resume_text: str,
                                    semantic_matches=None,
                                    human_notes: str = "",
                                    declined_requests=None) -> list[dict]:
    """Deterministic per-requirement fit rows for one JD against one resume.

    Returns a list of ``{"requirement", "status", "evidence", "missing",
    "reason"}`` dicts in JD order (capped at the first _MAX_REQUIREMENTS
    qualifying lines), where ``status`` is "covered" / "partial" / "gap".
    """
    from .ats import _boundary_contains
    from .tool_claims import matching_tools

    vocabulary = _extract_keywords(job_text or "", top_n=20)
    semantic_keys = {(key or "").lower() for key in (semantic_matches or []) if key}
    declined_tools = _extract_declined_tools(declined_requests)

    combined_parts = [resume_text or ""]
    if human_notes and str(human_notes).strip():
        combined_parts.append(str(human_notes))
    combined_raw = "\n".join(combined_parts)
    evidence_clean = _flatten_link_targets(
        combined_raw.replace('\r', ' ').replace('\n', ' ')
        .replace('\t', ' ').replace('\\r', ' ').replace('\\n', ' ')
        .replace('\\t', ' '))
    resume_lower = evidence_clean.lower()
    canonical_evidence = {t.lower() for t in matching_tools(evidence_clean)}

    candidates = _split_requirement_candidates(job_text)
    # Put required lines ahead of optional (nice-to-have) lines while preserving order.
    ordered_candidates = sorted(
        enumerate(candidates),
        key=lambda item: (1 if item[1][2] else 0, item[0]),
    )

    rows: list[dict] = []
    seen: set[str] = set()
    for _, (candidate, is_structured, is_optional) in ordered_candidates:
        if len(rows) >= _MAX_REQUIREMENTS:
            break
        requirement = _clean_candidate(candidate)
        if _is_job_title_line(requirement, is_structured):
            continue
        if len(requirement.split()) < _MIN_CANDIDATE_WORDS:
            continue
        key = re.sub(r"[^a-z0-9]+", "", requirement.lower())
        if not key or key in seen:
            continue

        req_lower = requirement.lower()
        hits = [
            keyword
            for keyword in vocabulary
            if _keyword_found_in_text(keyword, req_lower)[0]
        ]
        # Augment hits with specific named tools in this requirement so top_n
        # truncation or short/alphanumeric names never let generic neighbor
        # words mark an absent or declined tool as 'covered'.
        req_named = _extract_req_named_tools(requirement)
        for decl in sorted(declined_tools):
            if _boundary_contains(decl, req_lower) and decl not in req_named:
                req_named.append(decl)

        named_set = set(req_named)
        existing_canon = set()
        for kw in hits:
            existing_canon.add(kw.lower())
            existing_canon |= {t.lower() for t in matching_tools(kw)}

        for tool in req_named:
            tool_canon = {t.lower() for t in matching_tools(tool)}
            already_covered = (
                tool in existing_canon
                or bool(tool_canon & existing_canon)
                or any(_boundary_contains(tool, kw.lower()) for kw in hits)
            )
            if not already_covered:
                # Replace generic single-word fragments subsumed by a multi-word
                # named tool/credential (e.g. 'license' inside 'rn license') so
                # a generic match ('driver's license') never masks the missing
                # credential.
                if " " in tool:
                    hits = [
                        kw for kw in hits
                        if not (
                            " " not in kw
                            and _classify_keyword_tier(kw) == 1
                            and _boundary_contains(kw.lower(), tool)
                        )
                    ]
                hits.append(tool)
                existing_canon.add(tool)
                existing_canon |= tool_canon

        # Role-filler terms never carry evidence: they describe the ROLE a
        # posting hires for, not something a resume carries proof of (probe
        # evidence, Nov 10: they otherwise dominate reasons as noise).
        evidence = [kw for kw in hits if kw.lower() not in _NON_EVIDENCE_TERMS]
        # Qualification: structured lines (bullets/numbered items) qualify
        # with any real evidence; prose sentences must keep at least one
        # Tool/Concept term (tier >= 2) or specific named tool after filtering.
        if is_structured:
            qualifies = bool(evidence)
        else:
            qualifies = any(
                _classify_keyword_tier(kw) >= 2 or kw.lower() in named_set
                for kw in evidence
            )
        if not qualifies:
            continue
        seen.add(key)
        rows.append(_classify_row(
            requirement,
            evidence,
            resume_lower,
            semantic_keys,
            declined_tools=declined_tools,
            named_tools=named_set,
            canonical_evidence=canonical_evidence,
            is_optional=is_optional,
        ))
    return rows
