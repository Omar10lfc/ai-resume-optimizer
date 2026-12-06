"""Unified review intake, single-source gap/tool classification, and note splitting.

Deep ``in-process`` module owning:
  - ``CANONICAL_TOOL_VOCAB`` & ``CHIP_OPENERS``: single source of truth for
    gap-tool matching and gap-chip grouping (eliminating Python/TS drift and
    multi-copy opener lists).
  - ``parse_gap_items``: parses Step 1 scanner output into deduplicated chips
    classified into ``tool``, ``concept``, or ``general``.
  - ``classify_note_lines``: deterministic EN/FR/AR note-line classifier used
    live by the review UI endpoint (``/api/v1/review/classify``).
  - ``parse_review_decisions`` & ``resolve_review_intake``: structured
    ``review_decisions`` intake at the Step 2 seam, with automatic fallback to
    ``split_composed_notes`` when only legacy flat ``notes`` text is supplied.

Imports only stdlib and ``.tool_claims`` (never ``agent.config``,
``langgraph``, or ``server`` at import time).
"""
from __future__ import annotations

import json
import re
from dataclasses import dataclass
from typing import Any

from .tool_claims import ALL_CANONICAL

CHIP_OPENERS: tuple[str, ...] = (
    "experience working with",
    "direct experience",
    "hands-on",
    "hands on",
    "experience with",
    "experience in",
    "experience of",
    "familiarity with",
    "familiar with",
    "working knowledge",
    "knowledge of",
    "comfortable with",
    "proficient in",
    "proficient with",
    "proficiency in",
    "proficiency with",
    "exposure to",
    "understanding of",
    "awareness of",
)

# Technical / regulated terms combined with ALL_CANONICAL (excluding bare ambiguous
# "make", which is covered safely by "make.com").
_EXTRA_TOOL_TERMS: tuple[str, ...] = (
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
    "figma", "sketch", "adobe", "photoshop", "illustrator", "notion",
    "salesforce", "hubspot", "google analytics", "ga4", "webflow",
    "cpa", "pmp", "rn license",
)


def _build_canonical_tool_vocab() -> tuple[str, ...]:
    ordered: list[str] = []
    seen: set[str] = set()
    canonical_safe = sorted(
        term.lower() for term in ALL_CANONICAL if term.lower() != "make"
    )
    for term in (*_EXTRA_TOOL_TERMS, *canonical_safe):
        if term not in seen:
            seen.add(term)
            ordered.append(term)
    return tuple(ordered)


CANONICAL_TOOL_VOCAB: tuple[str, ...] = _build_canonical_tool_vocab()

CONCEPT_KEYWORDS: tuple[str, ...] = (
    "machine learning", "deep learning", "neural", "reinforcement learning",
    "supervised", "unsupervised", "nlp", "natural language", "computer vision",
    "llm", "agent", "generative", "classification", "regression", "clustering",
    "forecasting", "time series", "statistics", "statistical", "probability",
    "a/b", "ab testing", "experimentation", "hypothesis", "causal",
    "data pipeline", "etl", "elt", "data modeling", "data warehouse", "data lake",
    "mlops", "devops", "ci/cd", "continuous integration", "deployment",
    "monitoring", "observability", "scalability", "performance optimization",
    "agile", "scrum", "kanban", "sprint", "stakeholder", "cross-functional",
    "microservices", "distributed systems", "architecture", "system design",
    "rest", "graphql", "api design", "unit testing", "test automation", "tdd",
    "security", "compliance", "gdpr", "hipaa", "accessibility", "wcag",
    "roadmap", "product strategy", "user research", "wireframe", "prototype",
    "financial modeling", "budget", "risk", "audit", "kpi", "okr", "metric",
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
_LEADING_GAP_BULLET_RE = re.compile(r"^\s*(?:[-•*·]|\d+[.)])\s*")
_GAP_HEADER_RE = re.compile(r"^(?:missing(?:\s+skills?)?|skills?)\s*:?$", re.IGNORECASE)
_DO_NOT_FEATURE_RE = re.compile(r"^(?:do\s*not\s+feature|don't\s+feature|dont\s+feature)\b")

_VALID_CLASSES = frozenset({"experience", "gap"})


@dataclass(frozen=True)
class ClassifiedNoteLine:
    """Classification verdict for one non-empty free-form note line."""

    index: int
    raw: str
    default_class: str
    effective_class: str
    overridden: bool
    matched_gap_tools: tuple[str, ...]
    requires_truth_confirmation: bool

    def to_dict(self) -> dict[str, Any]:
        """Serialize using the camelCase field contract expected by the SPA."""
        return {
            "index": self.index,
            "raw": self.raw,
            "defaultClass": self.default_class,
            "effectiveClass": self.effective_class,
            "overridden": self.overridden,
            "matchedGapTools": list(self.matched_gap_tools),
            "requiresTruthConfirmation": self.requires_truth_confirmation,
        }


@dataclass(frozen=True)
class ReviewDecisions:
    """Explicit Step 1 -> Step 2 human review selections."""

    confirmed_evidence: tuple[str, ...] = ()
    kept_gaps: tuple[str, ...] = ()
    declined_gaps: tuple[str, ...] = ()
    raw_notes: str = ""

    @property
    def is_empty(self) -> bool:
        return not (
            self.confirmed_evidence
            or self.kept_gaps
            or self.declined_gaps
            or self.raw_notes.strip()
        )


def _norm_gap_line(text: str) -> str:
    """Normalize bullets, exotic spaces/hyphens, case, and whitespace."""
    t = (text or "").replace("\u00a0", " ").replace("\u2007", " ").replace("\u202f", " ")
    t = re.sub(r"[\u2010-\u2012\u2212\ufe63]", "-", t).strip().lower()
    t = re.sub(r"^[-*+•]\s*", "", t)
    t = re.sub(r"\s+", " ", t)
    return t


def _word_bounded_in(term: str, text: str) -> bool:
    pat = r"(?<![a-z0-9])" + re.escape(term) + r"(?![a-z0-9])"
    return bool(re.search(pat, text))


def _note_word_count(normalized_line: str) -> int:
    cleaned = re.sub(r"^(?:\d+[.)]\s*)+", "", normalized_line or "").strip()
    return len([w for w in cleaned.split() if w])


def _looks_like_confirmed_evidence_bullet(normalized_line: str) -> bool:
    """True when an ASCII-bullet line reads as user-typed experience."""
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


def _is_first_person_sentence(normalized_line: str) -> bool:
    """True for >=3-word first-person statements in English, French, or Arabic."""
    if not normalized_line or _note_word_count(normalized_line) < 3:
        return False
    return bool(
        _EVIDENCE_BULLET_FIRST_PERSON_RE.search(normalized_line)
        or _FRENCH_FIRST_PERSON_RE.search(normalized_line)
        or _ARABIC_FIRST_PERSON_RE.search(normalized_line)
    )


def _extract_gap_list_tools(chip_lines: list[str] | tuple[str, ...] | str) -> set[str]:
    """Extract literal tool names present in the Step 1 gap list."""
    raw_lines = (
        chip_lines.splitlines()
        if isinstance(chip_lines, str)
        else [str(item or "") for item in (chip_lines or ())]
    )
    tools: set[str] = set()
    for line in raw_lines:
        t = _norm_gap_line(line)
        if not t or _DO_NOT_FEATURE_RE.match(t):
            continue
        for vocab in CANONICAL_TOOL_VOCAB:
            if _word_bounded_in(vocab, t):
                tools.add(vocab)
        head = re.sub(r"\s*\([^)]*\)\s*$", "", t.split(":", 1)[0]).strip()
        head_words = [w for w in head.split() if w]
        if 1 <= len(head_words) <= 2 and len(head) >= 2 and not any(head.startswith(op) for op in CHIP_OPENERS):
            tools.add(head)
    return tools


def _chip_keys_from_labels(chip_lines: list[str] | tuple[str, ...] | str) -> set[str]:
    raw_lines = (
        chip_lines.splitlines()
        if isinstance(chip_lines, str)
        else [str(item or "") for item in (chip_lines or ())]
    )
    chip_keys: set[str] = set()
    for line in raw_lines:
        t = _norm_gap_line(line)
        if not t:
            continue
        chip_keys.add(t)
        label = t.split(":", 1)[0].strip()
        if label and len(label) >= 3:
            chip_keys.add(label)
    return chip_keys


def _classify_gap_group(label: str) -> str:
    lowered = label.lower().strip()
    if any(_word_bounded_in(term, lowered) for term in CANONICAL_TOOL_VOCAB):
        return "tool"
    if any(kw in lowered for kw in CONCEPT_KEYWORDS):
        return "concept"
    return "general"


def parse_gap_items(raw_missing: str) -> list[dict[str, str]]:
    """Parse raw Step 1 scanner output into deduplicated grouped gap items."""
    seen: set[str] = set()
    items: list[dict[str, str]] = []
    for line in (raw_missing or "").splitlines():
        cleaned = _LEADING_GAP_BULLET_RE.sub("", line)
        cleaned = cleaned.replace("\u00a0", " ").replace("\u2007", " ").replace("\u202f", " ")
        cleaned = re.sub(r"[\u2010\u2011\u2012\ufe63]", "-", cleaned).strip()
        if not cleaned or len(cleaned) < 2 or len(cleaned) > 120:
            continue
        if _GAP_HEADER_RE.match(cleaned):
            continue
        key = cleaned.lower()
        if key in seen:
            continue
        seen.add(key)
        items.append({"label": cleaned, "group": _classify_gap_group(cleaned)})
    return items


def classify_note_lines(
    free_text: str,
    chip_labels: list[str] | tuple[str, ...] | str,
    overrides: dict[int, str] | None = None,
) -> list[ClassifiedNoteLine]:
    """Classify each non-empty note line as ``experience`` or ``gap``."""
    chip_keys = _chip_keys_from_labels(chip_labels)
    gap_tools = _extract_gap_list_tools(chip_labels)
    clean_overrides = overrides or {}

    results: list[ClassifiedNoteLine] = []
    for index, raw_line in enumerate((free_text or "").splitlines()):
        s = raw_line.strip()
        if not s:
            continue
        n = _norm_gap_line(s)
        matched = tuple(sorted(tool for tool in gap_tools if _word_bounded_in(tool, n)))
        default_class = "experience"

        if _DO_NOT_FEATURE_RE.match(n):
            default_class = "gap"
        elif n in chip_keys or n.split(":", 1)[0].strip() in chip_keys:
            default_class = "gap"
        elif any(n.startswith(op) for op in CHIP_OPENERS):
            default_class = "gap"
        elif _note_word_count(n) <= 2:
            default_class = "gap"
        elif matched:
            default_class = "experience" if _is_first_person_sentence(n) else "gap"
        elif s.startswith("- ") or s.startswith("* "):
            default_class = "experience" if _looks_like_confirmed_evidence_bullet(n) else "gap"

        raw_override = clean_overrides.get(index)
        override = raw_override if raw_override in _VALID_CLASSES else None
        effective_class = override if override is not None else default_class
        results.append(
            ClassifiedNoteLine(
                index=index,
                raw=s,
                default_class=default_class,
                effective_class=effective_class,
                overridden=(override is not None and override != default_class),
                matched_gap_tools=matched,
                requires_truth_confirmation=(effective_class == "experience" and bool(matched)),
            )
        )
    return results


def _dedupe_gap_lines(gap_lines: list[str]) -> list[str]:
    seen: set[str] = set()
    deduped: list[str] = []
    for line in gap_lines:
        key = _norm_gap_line(line)
        if not key or key in seen:
            continue
        seen.add(key)
        deduped.append(line)
    return deduped


def split_composed_notes(notes: str, pristine_missing: str) -> tuple[str, str]:
    """Split a legacy flat Step 2 notes string into ``(missing_skills, human_notes)``."""
    chip_keys = _chip_keys_from_labels(pristine_missing)
    gap_tools = _extract_gap_list_tools(pristine_missing)

    gap_lines: list[str] = []
    evidence_lines: list[str] = []
    for raw_line in (notes or "").splitlines():
        s = raw_line.strip()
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
        if _DO_NOT_FEATURE_RE.match(n):
            gap_lines.append(s)
            continue
        if n in chip_keys or n.split(":", 1)[0].strip() in chip_keys:
            gap_lines.append(s)
            continue
        if any(n.startswith(op) for op in CHIP_OPENERS):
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
            if _looks_like_confirmed_evidence_bullet(n):
                evidence_lines.append(s)
            else:
                gap_lines.append(s)
            continue
        evidence_lines.append(s)

    return "\n".join(_dedupe_gap_lines(gap_lines)), "\n".join(evidence_lines)


def _coerce_str_tuple(val: Any) -> tuple[str, ...]:
    if val is None:
        return ()
    if not isinstance(val, (list, tuple)):
        raise ValueError("review_decisions string-list fields must be arrays.")
    cleaned: list[str] = []
    for item in val:
        s = str(item or "").strip()
        if s:
            cleaned.append(s)
    return tuple(cleaned)


def parse_review_decisions(
    raw: ReviewDecisions | dict[str, Any] | str | None,
) -> ReviewDecisions | None:
    """Parse structured review decisions from an object, dict, or JSON string."""
    if raw is None:
        return None
    if isinstance(raw, ReviewDecisions):
        return raw
    if isinstance(raw, str):
        stripped = raw.strip()
        if not stripped:
            return None
        try:
            data = json.loads(stripped)
        except json.JSONDecodeError as exc:
            raise ValueError("Invalid review_decisions JSON payload.") from exc
    else:
        data = raw

    if not isinstance(data, dict):
        raise ValueError("review_decisions must be a JSON object.")

    confirmed = _coerce_str_tuple(
        data.get("confirmed_evidence")
        if "confirmed_evidence" in data
        else data.get("confirmedEvidence")
    )
    kept = _coerce_str_tuple(
        data.get("kept_gaps") if "kept_gaps" in data else data.get("keptGaps")
    )
    declined = _coerce_str_tuple(
        data.get("declined_gaps")
        if "declined_gaps" in data
        else data.get("declinedGaps")
    )
    raw_notes_val = (
        data.get("raw_notes") if "raw_notes" in data else data.get("rawNotes", "")
    )
    if raw_notes_val is None:
        raw_notes_str = ""
    elif isinstance(raw_notes_val, str):
        raw_notes_str = raw_notes_val
    else:
        raise ValueError("review_decisions.raw_notes must be a string.")

    return ReviewDecisions(
        confirmed_evidence=confirmed,
        kept_gaps=kept,
        declined_gaps=declined,
        raw_notes=raw_notes_str,
    )


def _strip_tag_prefix(text: str, prefix: str) -> str:
    s = (text or "").strip()
    if s.lower().startswith(prefix):
        return s[len(prefix):].strip()
    return s


def _confirmed_key_set(confirmed_evidence: tuple[str, ...]) -> set[str]:
    keys: set[str] = set()
    for item in confirmed_evidence:
        cleaned = _strip_tag_prefix(item, "[confirmed]")
        n = _norm_gap_line(cleaned)
        if not n:
            continue
        keys.add(n)
        head = n.split(":", 1)[0].strip()
        if len(head) >= 3:
            keys.add(head)
    return keys


def _is_overridden_by_confirmed(line: str, confirmed_keys: set[str]) -> bool:
    n = _norm_gap_line(line)
    if not n:
        return True
    if n in confirmed_keys:
        return True
    head = n.split(":", 1)[0].strip()
    return len(head) >= 3 and head in confirmed_keys


def resolve_review_intake(
    *,
    decisions: ReviewDecisions | dict[str, Any] | str | None = None,
    notes: str = "",
    pristine_missing: str = "",
) -> tuple[str, str]:
    """Resolve Step 2 human intake into ``(missing_skills, human_notes)``.

    Structured ``decisions`` route ``confirmed_evidence`` directly to
    ``human_notes`` without re-running regex heuristics on chip labels, while
    omitting ``decisions`` falls back to ``split_composed_notes`` on ``notes``.
    """
    parsed = parse_review_decisions(decisions)
    if parsed is None:
        return split_composed_notes(notes or "", pristine_missing or "")

    confirmed_evidence_clean = [
        cleaned
        for item in parsed.confirmed_evidence
        if (cleaned := _strip_tag_prefix(item, "[confirmed]"))
    ]
    confirmed_keys = _confirmed_key_set(tuple(confirmed_evidence_clean))

    gap_lines: list[str] = []
    evidence_lines: list[str] = []

    if parsed.raw_notes.strip():
        raw_gaps, raw_evidence = split_composed_notes(parsed.raw_notes, pristine_missing or "")
        for line in raw_gaps.splitlines():
            s = line.strip()
            if s and not _is_overridden_by_confirmed(s, confirmed_keys):
                gap_lines.append(s)
        for line in raw_evidence.splitlines():
            s = line.strip()
            if s:
                evidence_lines.append(s)

    evidence_lines.extend(confirmed_evidence_clean)

    for item in parsed.kept_gaps:
        cleaned = _strip_tag_prefix(item, "[gap]")
        if cleaned and not _is_overridden_by_confirmed(cleaned, confirmed_keys):
            gap_lines.append(cleaned)

    remaining_declined = [
        d for d in parsed.declined_gaps if d and not _is_overridden_by_confirmed(d, confirmed_keys)
    ]
    if remaining_declined:
        gap_lines.append(f"Do NOT feature: {', '.join(remaining_declined)}.")

    return "\n".join(_dedupe_gap_lines(gap_lines)), "\n".join(evidence_lines)
