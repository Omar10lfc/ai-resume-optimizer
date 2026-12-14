"""Deterministic prohibited-term and dash scanner for generated career prose."""
from __future__ import annotations

from collections.abc import Iterable, Sequence
import re

PROHIBITED_TERMS: tuple[str, ...] = (
    "spearheaded",
    "orchestrated",
    "championed",
    "leveraged",
    "utilized",
    "synergistic",
    "transformative",
    "cutting-edge",
    "dynamic",
    "robust",
    "seamless",
    "passionate",
    "results-driven",
    "detail-oriented",
    "uniquely positioned",
    "thrilled",
    "delve",
    "tapestry",
    "testament to",
    "resonates deeply",
    "fostered",
    "AI-powered",
    "supercharge",
    "revolutionize",
)

EM_DASH_LABEL = "em dash"
SPACED_EN_DASH_LABEL = "spaced en dash"


def _build_scan_pattern() -> tuple[re.Pattern[str], dict[str, str]]:
    branches: list[str] = []
    group_map: dict[str, str] = {}
    for idx, term in enumerate(PROHIBITED_TERMS):
        group = f"term_{idx}"
        body = r"\s+".join(re.escape(part) for part in term.split())
        branches.append(rf"(?P<{group}>(?<![A-Za-z0-9]){body}(?![A-Za-z0-9]))")
        group_map[group] = term
    branches.append(r"(?P<em_dash>\u2014)")
    group_map["em_dash"] = EM_DASH_LABEL
    branches.append(r"(?P<spaced_en_dash> \u2013 )")
    group_map["spaced_en_dash"] = SPACED_EN_DASH_LABEL
    return re.compile("|".join(branches), re.IGNORECASE), group_map


_SCAN_RE, _GROUP_TO_CANONICAL = _build_scan_pattern()


def _collect_exempt_lines(exempt_texts: Iterable[str] | None) -> set[str]:
    exempt_lines: set[str] = set()
    if exempt_texts is None:
        return exempt_lines
    for text in exempt_texts:
        if not text or not isinstance(text, str):
            continue
        for line in text.splitlines():
            stripped = line.strip()
            if stripped:
                exempt_lines.add(stripped)
    return exempt_lines


def scan_prohibited_terms(
    text: str | None,
    exempt_texts: Iterable[str] | None = None,
) -> list[str]:
    """Return deduplicated banned terms and dashes in discovery order.

    Lines whose stripped content matches any non-empty stripped line in
    ``exempt_texts`` verbatim are skipped so user-supplied source text passes
    through untouched.
    """
    if not text or not isinstance(text, str):
        return []

    exempt_lines = _collect_exempt_lines(exempt_texts)
    hits: list[str] = []
    seen: set[str] = set()
    for line in text.splitlines():
        stripped = line.strip()
        if not stripped or stripped in exempt_lines:
            continue
        for match in _SCAN_RE.finditer(line):
            group = match.lastgroup
            if group is None:
                continue
            canonical = _GROUP_TO_CANONICAL[group]
            if canonical not in seen:
                seen.add(canonical)
                hits.append(canonical)
    return hits


def build_prose_retry_instruction(hits: Sequence[str]) -> str:
    """Build a plain-English corrective instruction naming offending hits."""
    cleaned = [str(item).strip() for item in hits if str(item).strip()]
    listed = ", ".join(cleaned) if cleaned else "flagged generic terms"
    return (
        "PROSE QUALITY REVISION REQUIRED:\n"
        f"Remove these flagged terms or punctuation from your draft: {listed}.\n"
        "Rewrite those passages in direct, plain English with concrete verbs and "
        "specific artifacts. Do not use any of the listed terms, em dashes, or "
        "spaced en dashes, while keeping every number, employer, tool, title, "
        "URL, and date unchanged."
    )
