"""Deep ``in-process`` module owning resume guardrail & integrity enforcement.

Encapsulates the ordered 8-stage post-rewrite guardrail pipeline behind one
entry point (``apply_resume_integrity``) plus clean public metric, residue,
placeholder, hallucination, and contact-link interfaces:
  1. ``extract_declined_requests`` (Decline Protocol extraction)
  2. ``_tame_unicode_bullets`` (typography & bullet normalization)
  3. ``filter_hallucinated_sections`` (ungrounded section suppression)
  4. ``scrub_unsupported_content`` (gap-chip & unevidenced-metric scrubbing)
  5. ``find_unevidenced_metric_claims`` (residual metric tripwire)
  6. ``preserve_contact_links`` + ``strip_placeholder_text`` (identity & placeholder guards)
  7. ``find_dropped_source_metrics`` (source metric retention check)
  8. ``find_unused_context_terms`` (user-notes retention check)

Imports only stdlib and slim leaf sibling modules (``helpers``,
``resume_normalization``) — never ``agent.config``, ``langgraph``, or ``server``.
"""
from __future__ import annotations

import math
import re
from dataclasses import dataclass
from typing import Optional

from .helpers import _safe_print, _tame_unicode_bullets
from .resume_normalization import CONTACT_SPAN_LINK_RE, normalize_link_token


def filter_hallucinated_sections(optimized: str, original: str) -> str:
    """Remove sections from optimized resume that don't exist in original."""
    suspect_sections = [
        'professional affiliations', 'affiliations', 'certifications',
        'awards', 'honors', 'publications', 'memberships',
        'professional memberships', 'awards and honors',
        'certifications and licenses', 'licenses',
    ]
    original_lower = original.lower()
    original_has = set()
    for section in suspect_sections:
        if (f'## {section}' in original_lower or
            f'# {section}' in original_lower or
            f'**{section}' in original_lower or
            f'{section}:' in original_lower or
            f'{section}\n' in original_lower):
            original_has.add(section)

    lines = optimized.split('\n')
    filtered_lines = []
    skip_until_next_header = False
    skipped_section = None

    for line in lines:
        line_lower = line.lower().strip()
        is_suspect_header = False
        for section in suspect_sections:
            if (line_lower.startswith(f'## {section}') or
                line_lower.startswith(f'# {section}') or
                line_lower.startswith(f'### {section}') or
                line_lower == f'**{section}**' or
                line_lower == f'{section}:'):
                if section not in original_has:
                    is_suspect_header = True
                    skipped_section = section
                    break
        if is_suspect_header:
            skip_until_next_header = True
            _safe_print(f"   [Hallucination Filter] Removed fabricated section: '{skipped_section}'")
            continue
        if skip_until_next_header:
            if line_lower.startswith('#') or (line_lower.startswith('**') and line_lower.endswith('**')):
                skip_until_next_header = False
                filtered_lines.append(line)
            continue
        filtered_lines.append(line)
    return '\n'.join(filtered_lines)


_filter_hallucinated_sections = filter_hallucinated_sections


# Metric-shaped numerals: percentages, X-factors ("3x"), millisecond/mm rates,
# and benchmark/test/pass/case/check pass-rate fractions.
METRIC_TOKEN_RE = re.compile(
    r"(?<![\w.])(\d+(?:[.,]\d+)?(?:\s?(?:%|x(?![a-zA-Z])|ms\b|mm\b))"
    r"|\d+(?:[.,]\d+)?\s*/\s*\d+(?:[.,]\d+)?(?=\s*(?:benchmark|test|pass|"
    r"case|check)s?\b))"
)
_METRIC_TOKEN_RE = METRIC_TOKEN_RE

_METRIC_VALUE_RE = re.compile(r"^(\d+(?:[.,]\d+)?)\s*(%|x|ms|mm)$")


def _metric_value(token: str):
    """(value, unit, decimals) of a metric token, or None."""
    m = _METRIC_VALUE_RE.match((token or "").strip().lower())
    if not m:
        return None
    raw = m.group(1)
    decimals = len(raw.split(".")[1]) if "." in raw else (
        len(raw.split(",")[1]) if "," in raw else 0)
    return float(raw.replace(",", ".")), m.group(2), decimals


def _round_half_up(x: float, decimals: int) -> float:
    """Human-convention half-up rounding at ``decimals`` precision."""
    scale = 10 ** decimals
    return math.floor(x * scale + 0.5) / scale


def _claim_rounds_to(token: str, evidence_values: list) -> bool:
    """True when the claim token is a legitimate rounded/truncated form of an evidence metric."""
    parsed = _metric_value(token)
    if not parsed:
        return False
    claim_val, claim_unit, claim_dec = parsed
    for ev_val, ev_unit, _ev_dec in evidence_values:
        if ev_unit != claim_unit:
            continue
        rounded = _round_half_up(ev_val, claim_dec)
        truncated = math.floor(ev_val * (10 ** claim_dec)) / (10 ** claim_dec)
        if rounded == claim_val or truncated == claim_val:
            return True
    return False


def _evidence_metric_values(evidence_text: str) -> list:
    out = []
    for m in METRIC_TOKEN_RE.finditer(evidence_text or ""):
        parsed = _metric_value(m.group(1))
        if parsed:
            out.append(parsed)
    return out


def _compact_all(s: str) -> str:
    """Lowercase and strip every whitespace class (including U+202F/NBSP)."""
    return re.sub(r"\s+", "", (s or "").lower())


def metric_matches_evidence(
    source_token: str,
    target_text: str,
    target_metrics: list[str],
) -> bool:
    """True when a source metric survives in target text (compact match or rounding)."""
    if _compact_all(source_token) in _compact_all(target_text):
        return True
    evidence = _evidence_metric_values(source_token)
    return any(_claim_rounds_to(token, evidence) for token in target_metrics)


def _is_bare_zero_metric(token: str) -> bool:
    """True for '0%' / '0.0%' etc. which naturally paraphrase away."""
    parsed = _metric_value(token)
    return parsed is not None and parsed[0] == 0.0 and parsed[1] == "%"


_CHIP_STOPWORDS = frozenset("""
a an and any are as at based build building by demo demos direct experience
for from gained hands hands-on having in into knowledge of on or practical
similar server servers such the this that to tool tools work working with
skill skills technology technologies concepts
workflow automation platform workflows
including include includes involved involving
""".split())

_WORD_SPLIT_RE = re.compile(r"[^0-9a-zA-Z+#._-]+")
_SEGMENT_SPLIT_RE = re.compile(r"[,;:.()|]+")
_GENERIC_SHORT = frozenset("ai ml api apis sdk".split())
_BULLET_MARKER_RE = re.compile(r"^[-*•]\s+")
_OR_SIMILAR_PAREN_RE = re.compile(
    r"\s*\([^()]*\bor\s+similar\b[^()]*\)", re.IGNORECASE)
_SKILL_ROW_RE = re.compile(
    r"^\s*\*{0,2}[^:*#@<>]{1,42}\*{0,2}:\s*\S")


def find_unevidenced_metric_claims(optimized_text: str, evidence_text: str,
                                   max_claims: int = 6) -> list[str]:
    """Returns metric-shaped tokens in optimized text absent from evidence."""
    if not optimized_text:
        return []
    src = re.sub(r"\s+", " ", (evidence_text or "").lower())
    src_lines_compact = [
        re.sub(r"\s+", "", (line or "").lower())
        for line in (evidence_text or "").splitlines()
    ]
    evidence_values = _evidence_metric_values(evidence_text)
    claims: list[str] = []
    seen: set[str] = set()
    for match in METRIC_TOKEN_RE.finditer(optimized_text):
        token = match.group(1)
        if _is_bare_zero_metric(token):
            continue
        key = token.lower()
        compact = re.sub(r"\s+", "", key)
        if key in seen:
            continue
        if key in src or compact in src \
                or any(compact in lc for lc in src_lines_compact):
            seen.add(key)
            continue
        seen.add(key)
        if _claim_rounds_to(token, evidence_values):
            continue
        claims.append(token)
        if len(claims) >= max_claims:
            break
    return claims


def find_dropped_source_metrics(final_text: str, source_resume: str,
                                max_findings: int = 6) -> list[str]:
    """Returns findings for source-bullet metrics missing from the final draft."""
    if not final_text or not source_resume:
        return []
    final_compact = re.sub(r"\s+", "", (final_text or "").lower())
    findings: list[str] = []
    for raw in source_resume.splitlines():
        line = raw.strip()
        if not _BULLET_MARKER_RE.match(line):
            continue
        metrics = [m.group(1) for m in METRIC_TOKEN_RE.finditer(line)
                   if not _is_bare_zero_metric(m.group(1))]
        if not metrics:
            continue
        missing = sorted({m for m in metrics
                          if re.sub(r"\s+", "", m.lower()) not in
                          final_compact})
        if not missing:
            continue
        quote = line
        if len(quote) > 60:
            quote = quote[:57].rstrip() + "..."
        findings.append(
            f"source evidence metric(s) {', '.join(missing)} no longer in "
            f"the resume (from: '{quote}')")
        if len(findings) >= max_findings:
            break
    return findings


def find_unused_context_terms(human_notes: str, final_text: str,
                              source_resume: str, max_findings: int = 6
                              ) -> list[str]:
    """Returns distinctive user-note terms absent from both source and final resume."""
    if not (human_notes or "").strip():
        return []
    final_l = (final_text or "").lower()
    source_l = (source_resume or "").lower()
    extra_stop = frozenset(
        "ran run runs running home lab "
        "deploy deployed deploys deploying deployment deployments".split())
    seen: set[str] = set()
    findings: list[str] = []
    for raw in _WORD_SPLIT_RE.split(human_notes):
        tok = raw.strip("-").rstrip(".").lower()
        if len(tok) < 3 or tok in seen:
            continue
        if (tok in _CHIP_STOPWORDS or tok in _GENERIC_SHORT
                or tok in extra_stop):
            continue
        if tok[0].isdigit() or re.fullmatch(r"[0-9.]+", tok):
            continue
        seen.add(tok)
        if tok in final_l or tok in source_l:
            continue
        spaced = tok.replace("-", " ")
        if spaced in final_l or spaced in source_l:
            continue
        findings.append(raw.strip("-").rstrip("."))
    findings.sort(key=lambda f: (f[:1].isupper(), len(f)), reverse=True)
    return findings[:max_findings]


def _significant_terms(text: str) -> list[str]:
    terms: list[str] = []

    def flush(run: list[str]) -> None:
        if not run:
            return
        term = " ".join(run) if len(run) >= 2 else run[0]
        if term not in terms:
            terms.append(term)

    for segment in _SEGMENT_SPLIT_RE.split(text or ""):
        run: list[str] = []
        for token in _WORD_SPLIT_RE.split(segment):
            lw = token.lower()
            if lw in _CHIP_STOPWORDS or lw in _GENERIC_SHORT or len(lw) < 2:
                flush(run)
                run = []
                continue
            if any(ch.isupper() for ch in token) \
                    or any(ch.isdigit() for ch in token):
                run.append(lw)
            else:
                flush(run)
                run = []
        flush(run)
    return terms


def _term_in_text(term: str, text: str) -> bool:
    if not term or not text:
        return False
    t = " ".join((term or "").strip().lower().split())
    parts = [re.escape(p) for p in t.split(" ")]
    pattern = re.compile(
        r"(?<![a-z0-9+#._])" + r"\s+".join(parts) + r"(?![a-z0-9+#])",
        re.IGNORECASE)
    return bool(pattern.search(text))


def parse_gap_chips(missing_skills_text: str) -> tuple[list[str], list[str]]:
    """Splits ``missing_skills`` into kept chips and ``Do NOT feature`` labels."""
    kept: list[str] = []
    removed_labels: list[str] = []
    for line in (missing_skills_text or "").splitlines():
        s = (line or "").strip()
        if not s:
            continue
        s = re.sub(r"^[-*+•]\s+", "", s)
        lc = s.lower()
        for marker in ("do not feature", "don't feature", "dont feature"):
            if lc.startswith(marker):
                body = s[len(marker):].lstrip(": ").rstrip(". ")
                removed_labels.extend(
                    p.strip() for p in body.split(",") if p.strip())
                break
        else:
            kept.append(s)
    return kept, removed_labels


def tidy_removal_residue(line: str) -> str:
    """Clean punctuation/spacing residue left behind by deterministic sentence/phrase removal."""
    t = re.sub(r"\(\s*\)", " ", line)
    t = re.sub(r"[ \t]{2,}", " ", t)
    t = re.sub(r"\s+,", ",", t)
    t = re.sub(r",\s*,", ",", t)
    t = re.sub(r"\(\s*,\s*", "(", t)
    t = re.sub(r",\s*\)", ")", t)
    t = re.sub(r"\s*,\s*(?=[;.)])", "", t)
    t = re.sub(r"\s*,\s*$", "", t)
    t = t.replace(" .", ".").replace(" ;", ";")
    t = re.sub(r"^[,\s;]+", "", t)
    return t.strip()


_tidy_removal_residue = tidy_removal_residue


def _unevidenced_metric_tokens(line: str, ev_lines: list[str]) -> list[str]:
    evidence_values: list = []
    for ln in ev_lines:
        for m in METRIC_TOKEN_RE.finditer(ln):
            parsed = _metric_value(m.group(1))
            if parsed:
                evidence_values.append(parsed)
    out: list[str] = []
    for match in METRIC_TOKEN_RE.finditer(line):
        compact = _compact_all(match.group(1))
        if not compact or compact in out:
            continue
        if any(compact in cl for cl in ev_lines):
            continue
        if _claim_rounds_to(match.group(1), evidence_values):
            continue
        out.append(compact)
    return out


def _drop_smallest_span(line: str, token_compact: str) -> Optional[str]:
    for pm in re.finditer(r"\([^()]*\)", line):
        g = _compact_all(pm.group(0))
        if g and token_compact in g:
            return line[:pm.start()] + " " + line[pm.end():]
    parts = re.split(r"(?<=[,;])\s*", line)
    if len(parts) > 1:
        kept = [p for p in parts if token_compact not in _compact_all(p)]
        if kept and len(kept) < len(parts):
            return " ".join(kept)
    return None


def _scrub_metric_claims(line: str, ev_lines: list[str]) -> Optional[str]:
    tokens = _unevidenced_metric_tokens(line, ev_lines)
    if not tokens:
        return line
    work = line
    for tok in tokens:
        if tok not in _compact_all(work):
            continue
        work = _drop_smallest_span(work, tok)
        if work is None or tok in _compact_all(work):
            return None
    return tidy_removal_residue(work)


def _suppressed_terms(kept_chips: list[str], removed_labels: list[str],
                      ev_lines: list[str]) -> list[str]:
    suppressed: list[str] = []

    def add(ts: list[str]) -> None:
        for t in ts:
            if t not in suppressed:
                suppressed.append(t)

    for label in removed_labels:
        add(_significant_terms(label))
    for chip in kept_chips:
        add([t for t in _significant_terms(chip)
             if not any(_term_in_text(t, cl) for cl in ev_lines)])
    return suppressed


def _scrub_skill_row_line(stripped: str, suppressed: list[str],
                          removals: list[str]) -> Optional[str]:
    m = re.match(r"^\s*([^:]{1,45}):(\s*.*)$", stripped)
    label, value = m.group(1), m.group(2)
    value, hedges = _OR_SIMILAR_PAREN_RE.subn("", value)

    items = [item.strip() for item in value.split(",") if item.strip()]
    kept_items: list[str] = []
    for item in items:
        if any(_term_in_text(t, item) for t in suppressed):
            removals.append("skills item removed: " + item.strip()[:44])
            continue
        kept_items.append(item)
    if not kept_items:
        return None
    if len(kept_items) == len(items) and not hedges:
        return stripped
    return tidy_removal_residue(label + ": " + ", ".join(kept_items))


def scrub_unsupported_content(optimized_text: str, resume_text: str,
                              human_notes: str, missing_skills_text: str,
                              ) -> tuple[str, list[str]]:
    """Deterministically remove fabricated gap-echo claims and unevidenced metrics."""
    if not optimized_text:
        return optimized_text, []

    notes_evidence = "\n".join(
        ln for ln in (human_notes or "").splitlines()
        if not ln.strip().startswith(("- ", "* ")))
    ev_text = f"{resume_text or ''}\n{notes_evidence}"
    ev_lines = [_compact_all(ln) for ln in ev_text.splitlines() if ln.strip()]
    kept_chips, removed_labels = parse_gap_chips(missing_skills_text)
    suppressed = _suppressed_terms(kept_chips, removed_labels,
                                   [ln for ln in ev_text.splitlines()
                                    if ln.strip()])
    removals: list[str] = []

    out_lines: list[str] = []
    for line in optimized_text.splitlines():
        stripped = line.strip()
        if not stripped or stripped.startswith("#"):
            out_lines.append(line)
            continue
        hits = [t for t in suppressed if _term_in_text(t, stripped)]

        if _BULLET_MARKER_RE.match(re.sub(r"\*+", "", stripped)):
            if hits:
                removals.append("gap-echo bullet removed ("
                                + ", ".join(sorted(set(hits))) + ")")
                out_lines.append("")
                continue
            scrubbed = _scrub_metric_claims(stripped, ev_lines)
            if scrubbed is None:
                tokens = _unevidenced_metric_tokens(stripped, ev_lines)
                removals.append("bullet removed (unevidenced number: "
                                + ", ".join(tokens) + ")")
                out_lines.append("")
            else:
                out_lines.append(scrubbed if scrubbed != stripped else line)
            continue

        if _SKILL_ROW_RE.match(stripped):
            rebuilt = _scrub_skill_row_line(stripped, suppressed, removals)
            if rebuilt is None:
                removals.append("skills row removed: " + stripped[:40])
                out_lines.append("")
            else:
                out_lines.append(rebuilt)
            continue

        if " | " not in line:
            sentences = re.split(r"(?<=[.!?;])\s+", stripped)
            kept_sentences: list[str] = []
            for s in sentences:
                if any(_term_in_text(t, s) for t in suppressed):
                    hit_terms = sorted({t for t in suppressed
                                        if _term_in_text(t, s)})
                    removals.append(
                        "unevidenced chip claim removed from prose ("
                        + ", ".join(hit_terms) + ")")
                    continue
                s2 = _scrub_metric_claims(s, ev_lines)
                if s2 is None:
                    tokens = _unevidenced_metric_tokens(s, ev_lines)
                    removals.append(
                        "sentence removed (unevidenced number: "
                        + ", ".join(tokens) + ")")
                    continue
                kept_sentences.append(s2)
            rebuilt_prose = " ".join(kept_sentences)
            if rebuilt_prose.strip():
                out_lines.append(tidy_removal_residue(rebuilt_prose))
            else:
                out_lines.append("")
            continue

        out_lines.append(line)

    text = re.sub(r"\n\s*\n(?:\s*\n)+", "\n\n", "\n".join(out_lines))
    if len(removals) > 10:
        removals = removals[:10] + [f"...and {len(removals) - 10} more removals"]
    return _tame_unicode_bullets(text), removals


_DECLINED_LINE_RE = re.compile(r"[ \t]*DECLINED:[ \t]*(.+?)[ \t]*$", re.IGNORECASE)


def extract_declined_requests(text: str) -> tuple[str, list[str]]:
    """Remove ``DECLINED:`` lines from a draft and return ``(clean_text, declined)``."""
    declined: list[str] = []
    if not text or "DECLINED:" not in text:
        return text, []
    kept_lines: list[str] = []
    for line in text.splitlines():
        m = _DECLINED_LINE_RE.match(line)
        if not m:
            kept_lines.append(line)
            continue
        item = m.group(1).strip().rstrip("*_")
        if item and item not in declined:
            declined.append(item)
    if not declined:
        return text, []
    return "\n".join(kept_lines), declined


_LINK_TOKEN_RE = re.compile(
    r"(?:https?://|www\.)[^\s|\)\]}>,]+"
    r"|(?:[\w-]+\.)+(?:com|net|org|io|ai|co|dev|me|app|tech|site|space)"
    r"(?:/[^\s|\)\]}>,]+)?"
)
_SECTION_MARK_RE = re.compile(r"^#{1,6}\s+\S|^[A-Z][A-Z0-9 &/'\-]{3,}$")


def _header_region_lines(text: str, limit: int = 8) -> list[str]:
    out: list[str] = []
    for line in text.splitlines():
        stripped = line.strip()
        if not stripped:
            if out:
                break
            continue
        if _SECTION_MARK_RE.match(stripped):
            break
        out.append(stripped)
        if len(out) >= limit:
            break
    return out


def _contact_placeholder_tokens() -> list[str]:
    return [
        "n/a", "na", "n.a.", "tbd", "tba", "none", "null",
        "not specified", "unspecified", "location not specified",
        "city not specified", "not available", "not applicable",
        "not provided", "none provided", "to be determined", "to be decided",
        "unknown", "unknown location", "location unknown", "[...]", "...",
    ]


_URL_PROTECT_RE = re.compile(r"(\[[^\]]*\]\([^)]*\)|https?://\S+)", re.IGNORECASE)

_PLACEHOLDER_UNAMBIGUOUS_CORE = (
    r"(?:(?:location|city|address|state|country|date|dates|year|company|"
    r"employer|organization|institution|university|degree|role|title|url|link)"
    r"\s*(?::\s*)?(?:not\s+specified|unknown|n\s*/\s*a|n\.a\.)"
    r"|location\s+not\s+specified"
    r"|unknown\s+location"
    r"|not\s+specified"
    r"|unspecified"
    r"|not\s+available"
    r"|not\s+applicable"
    r"|not\s+provided"
    r"|none\s+provided"
    r"|to\s+be\s+determined"
    r"|to\s+be\s+decided"
    r"|tbd|tba)"
)

_PLACEHOLDER_CORE_PATTERN = (
    rf"(?:{_PLACEHOLDER_UNAMBIGUOUS_CORE}"
    r"|(?<![a-z0-9/])n\s*/\s*a(?![a-z0-9/])"
    r"|n\.a\."
    r"|unknown)"
)

_PIPE_SEGMENT_PLACEHOLDER_RE = re.compile(
    rf"^(?:{_PLACEHOLDER_CORE_PATTERN}|na|none|null|\[\s*(?:\.\.\.|…)\s*\]|\.\.\.|…)$",
    re.IGNORECASE,
)
_BRACKET_PLACEHOLDER_RE = re.compile(
    rf"(?:\[\s*(?:{_PLACEHOLDER_CORE_PATTERN}|na|none|null)\s*\](?!\()"
    rf"|(?<![A-Za-z0-9,;\"'“‘]\s)\[\s*(?:\.\.\.|…)\s*\](?!\()(?!\s+[A-Za-z0-9]))",
    re.IGNORECASE,
)
_PAREN_PLACEHOLDER_RE = re.compile(
    rf"\(\s*(?:{_PLACEHOLDER_CORE_PATTERN}|na|none|null|\[\s*(?:\.\.\.|…)\s*\]|\.\.\.|…)\s*\)",
    re.IGNORECASE,
)
_INLINE_PLACEHOLDER_RE = re.compile(
    rf"(?<!\w)(?:{_PLACEHOLDER_UNAMBIGUOUS_CORE})(?!\w)",
    re.IGNORECASE,
)
_PIPE_INLINE_PLACEHOLDER_RE = re.compile(
    rf"(?<!\w)(?:{_PLACEHOLDER_CORE_PATTERN})(?!\w)",
    re.IGNORECASE,
)


def _is_placeholder_segment(seg: str) -> bool:
    plain = re.sub(r"[*_`~]", "", (seg or "")).strip()
    return bool(plain) and bool(_PIPE_SEGMENT_PLACEHOLDER_RE.fullmatch(plain))


def strip_placeholder_text(text: str) -> tuple[str, list[str]]:
    """Strip placeholder tokens across resume lines while preserving links and prose."""
    if not text:
        return text, []

    removed: list[str] = []
    out_lines: list[str] = []

    def _clean_segment_preserving_links(raw_text: str, *, pipe_mode: bool = False) -> str:
        protected: list[str] = []

        def _stash(m: re.Match) -> str:
            protected.append(m.group(0))
            return f"\x00URL{len(protected) - 1}\x00"

        work = _URL_PROTECT_RE.sub(_stash, raw_text)

        def _record(m: re.Match) -> str:
            tok = m.group(0).strip()
            if tok:
                removed.append(tok)
            return ""

        work = _BRACKET_PLACEHOLDER_RE.sub(_record, work)
        work = _PAREN_PLACEHOLDER_RE.sub(_record, work)
        inline_re = _PIPE_INLINE_PLACEHOLDER_RE if pipe_mode else _INLINE_PLACEHOLDER_RE
        work = inline_re.sub(_record, work)

        work = re.sub(r"\*{2}\s*\*{2}|(?<!\w)_\s*_(?!\w)", "", work)
        work = re.sub(r"\s{2,}", " ", work)
        if not pipe_mode:
            work = re.sub(r"\s+([,.;:])", r"\1", work)
            work = re.sub(r"([,;:])(?:\s*[,;:])+", r"\1", work)
            work = re.sub(r"(?:\s*[-–—:,]\s*)+$", "", work.strip()) if work != raw_text else work
        else:
            work = work.strip()

        def _unstash(m: re.Match) -> str:
            return protected[int(m.group(1))]

        return re.sub(r"\x00URL(\d+)\x00", _unstash, work)

    for line in text.split("\n"):
        if "|" in line:
            parts = [p.strip() for p in line.split("|")]
            kept_parts: list[str] = []
            line_changed = False
            for part in parts:
                if not part:
                    line_changed = True
                    continue
                if _is_placeholder_segment(part):
                    removed.append(re.sub(r"[*_`~]", "", part).strip())
                    line_changed = True
                    continue
                cleaned_part = _clean_segment_preserving_links(part, pipe_mode=True)
                if cleaned_part != part:
                    line_changed = True
                if cleaned_part and not _is_placeholder_segment(cleaned_part):
                    kept_parts.append(cleaned_part)
                elif part:
                    line_changed = True
            if line_changed:
                if kept_parts:
                    out_lines.append(" | ".join(kept_parts))
                continue
            out_lines.append(line)
            continue

        m_prefix = re.match(r"^(\s*(?:[-*•]\s+|#{1,6}\s+))(.*)$", line)
        prefix, body = (m_prefix.group(1), m_prefix.group(2)) if m_prefix else ("", line)
        before_count = len(removed)
        cleaned_body = _clean_segment_preserving_links(body, pipe_mode=False).strip()
        if len(removed) > before_count:
            if not cleaned_body:
                continue
            out_lines.append(f"{prefix}{cleaned_body}" if prefix else cleaned_body)
        else:
            out_lines.append(line)

    cleaned_text = re.sub(r"\n\s*\n(?:\s*\n)+", "\n\n", "\n".join(out_lines))
    return cleaned_text, removed


_CONTACT_MD_LINK_RE = re.compile(r"\[([^\]]+)\]\(([^)]+)\)")


def _unwrap_contact_link(part: str, normalized: list[str]) -> str:
    m = _CONTACT_MD_LINK_RE.fullmatch(part)
    if not m:
        return part
    url = m.group(2).strip().split()[0].strip().lstrip("<").rstrip(")")
    if url.lower().startswith("mailto:"):
        url = url[len("mailto:"):]
    if not url:
        return part
    display = re.sub(r"^(?:https?://|www\.)", "", url,
                     flags=re.IGNORECASE).rstrip("/")
    normalized.append(display or url)
    return url


def preserve_contact_links(
        draft: str,
        source_resume: str) -> tuple[str, list[str], list[str], list[str]]:
    """Restore dropped source-header contact links and normalize header placeholders/links."""
    if not draft or not source_resume:
        return draft, [], [], []

    lines = draft.split("\n")
    region_idx: list[int] = []
    for i, line in enumerate(lines):
        stripped = line.strip()
        if not stripped:
            if region_idx:
                break
            continue
        if stripped.startswith("#"):
            if region_idx:
                break
            continue
        if _SECTION_MARK_RE.match(stripped):
            break
        region_idx.append(i)
        if len(region_idx) >= 6:
            break
    if not region_idx:
        return draft, [], [], []

    removed: list[str] = []
    normalized: list[str] = []
    changed = False

    for i in region_idx:
        if not CONTACT_SPAN_LINK_RE.search(lines[i]):
            continue
        flat = CONTACT_SPAN_LINK_RE.sub(lambda m: m.group(1), lines[i])
        flat = re.sub(r"\s*\|\s*$", "", flat.rstrip())
        if flat != lines[i]:
            lines[i] = flat
            changed = True
            head = flat.split("|")[0].strip()[:48]
            normalized.append(f"flattened header link construct to its "
                              f"visible text ({head})")
            _safe_print("   [Contact] Flattened a span-label header link "
                        "to its visible text")

    contact_idx = None
    for i in region_idx:
        if ("|" in lines[i] or "http" in lines[i].lower() or "@" in lines[i]):
            contact_idx = i
    if contact_idx is None:
        contact_idx = region_idx[-1]
    placeholders = set(_contact_placeholder_tokens())
    parts = [p.strip() for p in lines[contact_idx].split("|")]
    unwrapped = [_unwrap_contact_link(p, normalized) for p in parts]
    kept = [p for p in unwrapped if p and p.lower() not in placeholders]
    if kept != parts and len(kept) >= 2:
        removed = [p for p in unwrapped if p and p.lower() in placeholders]
        lines[contact_idx] = " | ".join(kept)
        changed = True
        if removed:
            _safe_print(f"   [Contact] Removed {len(removed)} placeholder "
                        "token(s) from the contact line")
        if normalized:
            _safe_print(f"   [Contact] Normalized {len(normalized)} contact "
                        "link label(s) to the bare URL")

    src_tokens: dict[str, str] = {}
    for line in _header_region_lines(source_resume):
        for m in _LINK_TOKEN_RE.finditer(line):
            tok = m.group(0)
            norm = normalize_link_token(tok)
            schemeless_bare_host = (
                "/" not in norm
                and not tok.lower().startswith(("http://", "https://", "www.")))
            if schemeless_bare_host:
                continue
            src_tokens.setdefault(norm, tok)

    present = {normalize_link_token(m.group(0))
               for i in region_idx
               for m in _LINK_TOKEN_RE.finditer(lines[i])}
    missing = [tok for norm, tok in src_tokens.items() if norm not in present]

    restored: list[str] = []
    if missing:
        add: list[str] = []
        for tok in missing:
            add.append(tok if tok.lower().startswith(("http://", "https://"))
                       else "https://" + tok)
            restored.append(re.sub(r"^(?:https?://|www\.)", "", tok,
                                   flags=re.IGNORECASE).rstrip("/"))
        contact = re.sub(r"\s*\|\s*$", "", lines[contact_idx].rstrip())
        lines[contact_idx] = contact + " | " + " | ".join(add)
        changed = True
        if restored:
            _safe_print(f"   [Contact] Restored {len(restored)} dropped "
                        "contact link(s)")
    if not changed:
        return draft, [], [], []
    return "\n".join(lines), restored, removed, normalized


@dataclass(frozen=True)
class ResumeIntegrityResult:
    """Output of the ordered 8-stage resume guardrail pipeline."""

    text: str
    guardrail_warnings: list[str]
    scrub_removals: list[str]
    unevidenced_metrics: list[str]
    declined_requests: list[str]
    unused_context_terms: list[str]


def apply_resume_integrity(
    draft: str,
    *,
    resume_text: str,
    human_notes: str = "",
    missing_skills: str = "",
) -> ResumeIntegrityResult:
    """Run the ordered 8-stage deterministic integrity pipeline over a rewritten draft."""
    source = resume_text or ""
    notes = human_notes or ""

    # 1. Decline-protocol extraction
    working, declined = extract_declined_requests(draft)

    # 2. Typography & unicode bullet normalization
    working = _tame_unicode_bullets(working)

    # 3. Hallucinated-section filter
    working = filter_hallucinated_sections(working, source)

    # 4. Deterministic fabrication scrubber (gap-echo claims & unevidenced metrics)
    scrubbed, removals = scrub_unsupported_content(
        working, source, notes, missing_skills or "")
    guardrail: list[str] = []
    final_text = working
    if scrubbed.strip() and scrubbed != working:
        _safe_print(f"   [Scrub] Removed {len(removals)} unsupported "
                    "region(s) deterministically")
        final_text = scrubbed
        guardrail.extend(removals)
    elif removals:
        guardrail.append("integrity scrub kept draft (all removals would "
                         "empty it); review flagged items below")

    # 5. Unevidenced-metric residual tripwire
    evidence = f"{source}\n{notes}"
    warnings = find_unevidenced_metric_claims(final_text, evidence)
    if warnings:
        _safe_print(f"   [Integrity] Unevidenced metric claims in draft: {len(warnings)}")
    guardrail += [f"unevidenced number left in draft: {w}" for w in warnings]

    # 6. Contact-link preservation + placeholder text sanitation
    final_text, restored_links, removed_placeholders, normalized_links = \
        preserve_contact_links(final_text, source)
    final_text, stripped_placeholders = strip_placeholder_text(final_text)
    if stripped_placeholders:
        _safe_print(f"   [Placeholder] Stripped {len(stripped_placeholders)} placeholder token(s)")
    guardrail += [f"restored dropped contact link: {t}"
                  for t in restored_links]
    guardrail += [f"removed placeholder token from the contact line: {t}"
                  for t in removed_placeholders]
    guardrail += [f"removed placeholder text: {t}"
                  for t in stripped_placeholders]
    guardrail += [f"normalized contact-line link label to the URL: {t}"
                  for t in normalized_links]

    # 7. Dropped-source-metric tripwire
    dropped_evidence = find_dropped_source_metrics(final_text, source)
    if dropped_evidence:
        _safe_print(f"   [Integrity] Source evidence metric(s) no longer "
                    f"in the resume: {len(dropped_evidence)} finding(s)")
    guardrail += dropped_evidence

    # 8. Unused user-context tripwire
    unused_context = find_unused_context_terms(notes, final_text, source)
    if unused_context:
        _safe_print(f"   [Integrity] User-context term(s) not in the resume: {len(unused_context)}")
    guardrail += [f"user-context term not in the final resume: {t}"
                  for t in unused_context]

    return ResumeIntegrityResult(
        text=final_text,
        guardrail_warnings=guardrail,
        scrub_removals=removals,
        unevidenced_metrics=warnings,
        declined_requests=declined,
        unused_context_terms=unused_context,
    )
