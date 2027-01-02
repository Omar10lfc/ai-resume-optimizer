"""Deterministic Performance Review, Promotion Packet, and Quarterly Summary compiler.

Compiles verified Proof Vault / Career Log items into grounded Markdown with
zero LLM calls by default. Optional BYOK polish runs strictly behind a
fail-closed ``prose_guard`` + ``find_unevidenced_metric_claims`` gate so banned
phrasing and fabricated numbers can never reach the output.
"""
from __future__ import annotations

from collections import OrderedDict
from collections.abc import Iterable
from datetime import datetime, timezone
import math
import re
from typing import Any, Literal
from urllib.parse import urlsplit

from .prose_guard import build_prose_retry_instruction, scan_prohibited_terms
from .resume_integrity import find_unevidenced_metric_claims

ReviewPacketMode = Literal["self_review", "promotion_packet", "quarterly_summary"]

_MODE_TITLES: dict[str, str] = {
    "self_review": "Performance Self-Review",
    "promotion_packet": "Promotion Packet",
    "quarterly_summary": "Quarterly Impact Summary",
}

_MODE_FILE_SLUGS: dict[str, str] = {
    "self_review": "Review-Packet",
    "promotion_packet": "Promotion-Packet",
    "quarterly_summary": "Quarterly-Summary",
}

_METRIC_RE = re.compile(
    r"(?<!\w)(?:\$\d[\d,.]*(?:\s?[kKmMbB])?\+?|\d+(?:\.\d+)?%|\d+(?:\.\d+)?x\b"
    r"|\d+(?:\.\d+)?\s?(?:ms|s|min|mins|hr|hrs|hours|days)\b"
    r"|\d+(?:\.\d+)?\s?[kKmMbB]\+?\b)",
    re.IGNORECASE,
)

_LEADING_BULLET_RE = re.compile(r"^\s*(?:[-*+\u2022]|\d+[.)])\s+")


def _positive_epoch(value: Any) -> float | None:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        return None
    val = float(value)
    if not math.isfinite(val) or val <= 0:
        return None
    return val


def _effective_ts(item: dict[str, Any]) -> float | None:
    return _positive_epoch(item.get("happened_at")) or _positive_epoch(item.get("created_at"))


def _format_utc_date(ts: float | None) -> str:
    if ts is None:
        return ""
    return datetime.fromtimestamp(ts, tz=timezone.utc).strftime("%b %d, %Y")


def _clean_line(text: Any) -> str:
    cleaned = str(text or "")
    cleaned = cleaned.replace("\u2014", ", ").replace(" \u2013 ", ", ").replace("\u2013", "-")
    return " ".join(cleaned.split()).strip()


def _safe_evidence_url(raw: Any) -> str:
    if not isinstance(raw, str):
        return ""
    trimmed = raw.strip()
    if not trimmed or len(trimmed) > 500:
        return ""
    if "[" in trimmed or "]" in trimmed or "\\" in trimmed:
        return ""
    if any(ch.isspace() or ord(ch) < 32 or 127 <= ord(ch) <= 159 for ch in trimmed):
        return ""
    try:
        parts = urlsplit(trimmed)
        if parts.scheme.lower() != "https" or not parts.hostname:
            return ""
        if parts.username is not None or parts.password is not None:
            return ""
        _ = parts.port
    except ValueError:
        return ""
    return trimmed.replace("(", "%28").replace(")", "%29")


def _extract_metrics(text: str, max_items: int = 8) -> list[str]:
    out: list[str] = []
    seen: set[str] = set()
    for match in _METRIC_RE.finditer(text or ""):
        token = match.group(0).strip()
        if not token:
            continue
        key = token.lower()
        if key in seen:
            continue
        seen.add(key)
        out.append(token)
        if len(out) >= max_items:
            break
    return out


def _period_label(date_from: float | None, date_to: float | None, included: list[dict[str, Any]]) -> str:
    if date_from is not None and date_to is not None:
        return f"{_format_utc_date(date_from)} to {_format_utc_date(date_to)}"
    if date_from is not None:
        return f"Since {_format_utc_date(date_from)}"
    if date_to is not None:
        return f"Through {_format_utc_date(date_to)}"
    timestamps = [ts for item in included if (ts := _effective_ts(item)) is not None]
    if timestamps:
        lo, hi = min(timestamps), max(timestamps)
        if _format_utc_date(lo) == _format_utc_date(hi):
            return _format_utc_date(lo)
        return f"{_format_utc_date(lo)} to {_format_utc_date(hi)}"
    return "All recorded dates"


def build_review_packet_filename(
    author_name: str | None,
    mode: str = "self_review",
    ext: str = "docx",
) -> str:
    """Build a safe ASCII download filename like ``Maya-Lin-Review-Packet.docx``."""
    slug = _MODE_FILE_SLUGS.get(mode, "Review-Packet")
    clean_ext = ext.lstrip(".").lower() or "docx"
    if clean_ext not in ("docx", "md"):
        clean_ext = "docx"
    tokens = [
        tok for tok in re.split(r"[^A-Za-z0-9]+", str(author_name or "").strip())
        if tok
    ]
    if tokens:
        prefix = "-".join(tokens[:4])[:40].strip("-")
        if prefix:
            return f"{prefix}-{slug}.{clean_ext}"
    return f"{slug}.{clean_ext}"


def _format_entry_block(item: dict[str, Any], *, concise: bool = False) -> list[str]:
    title = _clean_line(item.get("title")) or "Untitled entry"
    ts = _effective_ts(item)
    date_str = _format_utc_date(ts)
    header = f"### {title}" + (f" ({date_str})" if date_str else "")
    lines = [header]

    raw_story = str(item.get("story") or "")
    story_lines = [
        _clean_line(_LEADING_BULLET_RE.sub("", ln))
        for ln in raw_story.splitlines()
        if _clean_line(_LEADING_BULLET_RE.sub("", ln))
    ]
    if concise and story_lines:
        lines.append(f"- {story_lines[0]}")
    else:
        for sl in story_lines:
            lines.append(f"- {sl}")

    meta_parts: list[str] = []
    skills = [
        _clean_line(s)
        for s in (item.get("skills") or [])
        if isinstance(s, str) and _clean_line(s)
    ]
    if skills:
        meta_parts.append(f"Skills: {', '.join(skills[:8])}")
    safe_url = _safe_evidence_url(item.get("evidence_url"))
    if safe_url:
        meta_parts.append(f"[Evidence]({safe_url})")
    if meta_parts:
        lines.append(f"- {' | '.join(meta_parts)}")
    return lines


def _group_by_project(
    items: list[dict[str, Any]],
    fallback_label: str,
) -> OrderedDict[str, list[dict[str, Any]]]:
    groups: OrderedDict[str, list[dict[str, Any]]] = OrderedDict()
    for item in items:
        tag = _clean_line(item.get("project_tag")) or fallback_label
        groups.setdefault(tag, []).append(item)
    return groups


def build_review_packet(
    items: Iterable[dict[str, Any]],
    *,
    mode: str = "self_review",
    date_from: float | None = None,
    date_to: float | None = None,
    project_tags: Iterable[str] | None = None,
    author_name: str = "",
) -> dict[str, Any]:
    """Compile Proof Vault items deterministically into a grounded Markdown packet."""
    safe_mode: ReviewPacketMode = (
        mode if mode in _MODE_TITLES else "self_review"  # type: ignore[assignment]
    )
    df = _positive_epoch(date_from)
    dt = _positive_epoch(date_to)
    tag_filter = {
        _clean_line(t).lower()
        for t in (project_tags or [])
        if isinstance(t, str) and _clean_line(t)
    }

    filtered: list[dict[str, Any]] = []
    for raw in items:
        if not isinstance(raw, dict):
            continue
        ts = _effective_ts(raw)
        if df is not None and (ts is None or ts < df):
            continue
        if dt is not None and (ts is None or ts > dt):
            continue
        if tag_filter:
            item_tag = _clean_line(raw.get("project_tag")).lower()
            if item_tag not in tag_filter:
                continue
        filtered.append(raw)

    # Newest first by effective timestamp, tie-breaking by title for determinism.
    filtered.sort(
        key=lambda it: (-(_effective_ts(it) or 0.0), _clean_line(it.get("title")).lower())
    )

    title = _MODE_TITLES[safe_mode]
    clean_author = _clean_line(author_name)[:80]
    period = _period_label(df, dt, filtered)

    if not filtered:
        return {
            "mode": safe_mode,
            "title": title,
            "period_label": period,
            "markdown": "",
            "entry_count": 0,
            "project_count": 0,
            "metrics_found": [],
            "zero_metric_titles": [],
            "prose_hits": [],
            "polished": False,
            "polish_note": "",
        }

    metrics_found: list[str] = []
    seen_metrics: set[str] = set()
    zero_metric_titles: list[str] = []
    projects_seen: set[str] = set()
    skills_seen: list[str] = []
    seen_skills: set[str] = set()

    for it in filtered:
        item_title = _clean_line(it.get("title")) or "Untitled entry"
        blob = f"{it.get('title') or ''}\n{it.get('story') or ''}"
        found = _extract_metrics(blob)
        if found:
            for tok in found:
                k = tok.lower()
                if k not in seen_metrics:
                    seen_metrics.add(k)
                    metrics_found.append(tok)
        else:
            zero_metric_titles.append(item_title)
        tag = _clean_line(it.get("project_tag"))
        if tag:
            projects_seen.add(tag.lower())
        for sk in it.get("skills") or []:
            if isinstance(sk, str):
                cleaned_sk = _clean_line(sk)
                if cleaned_sk and cleaned_sk.lower() not in seen_skills:
                    seen_skills.add(cleaned_sk.lower())
                    skills_seen.append(cleaned_sk)

    lines: list[str] = [f"# {title}"]
    meta_line_parts: list[str] = []
    if clean_author:
        meta_line_parts.append(f"**Prepared by**: {clean_author}")
    meta_line_parts.append(f"**Period**: {period}")
    meta_line_parts.append(f"**Entries**: {len(filtered)}")
    lines.append(" | ".join(meta_line_parts))

    lines.extend(["", "## Summary"])
    summary_parts = [f"Compiled {len(filtered)} verified {'entry' if len(filtered) == 1 else 'entries'}"]
    if projects_seen:
        summary_parts.append(
            f"across {len(projects_seen)} {'project' if len(projects_seen) == 1 else 'projects'}"
        )
    lines.append(f"- {' '.join(summary_parts)}.")
    if metrics_found:
        lines.append(f"- Highlighted verbatim metrics: {', '.join(metrics_found[:10])}.")
    if skills_seen:
        lines.append(f"- Skills demonstrated: {', '.join(skills_seen[:12])}.")

    if safe_mode == "promotion_packet":
        leadership_items = [it for it in filtered if str(it.get("story_lens") or "").lower() == "leadership"]
        lesson_items = [it for it in filtered if str(it.get("story_lens") or "").lower() == "failure"]
        delivery_items = [
            it for it in filtered
            if str(it.get("story_lens") or "").lower() not in ("leadership", "failure")
        ]
        if leadership_items:
            lines.extend(["", "## Leadership & Cross-Team Scope"])
            for it in leadership_items:
                lines.extend(_format_entry_block(it))
                lines.append("")
            if lines[-1] == "":
                lines.pop()
        if delivery_items:
            lines.extend(["", "## Key Impact & Delivery"])
            groups = _group_by_project(delivery_items, "Core Delivery")
            for proj, group in groups.items():
                if len(groups) > 1:
                    lines.extend([f"**{proj}**", ""])
                for it in group:
                    lines.extend(_format_entry_block(it))
                    lines.append("")
            if lines[-1] == "":
                lines.pop()
        if lesson_items:
            lines.extend(["", "## Reliability & Lessons Learned"])
            for it in lesson_items:
                lines.extend(_format_entry_block(it))
                lines.append("")
            if lines[-1] == "":
                lines.pop()
    else:
        fallback_group = "Core Contributions" if safe_mode == "self_review" else "General Impact"
        concise = safe_mode == "quarterly_summary"
        for proj, group in _group_by_project(filtered, fallback_group).items():
            lines.extend(["", f"## {proj}"])
            for it in group:
                lines.extend(_format_entry_block(it, concise=concise))
                lines.append("")
            if lines[-1] == "":
                lines.pop()

    markdown = "\n".join(lines).replace("\n\n\n", "\n\n").strip()
    source_texts = [f"{it.get('title') or ''}\n{it.get('story') or ''}" for it in filtered]
    user_lines: set[str] = set()
    for it in filtered:
        t = _clean_line(it.get("title"))
        if t:
            user_lines.add(t)
        for ln in str(it.get("story") or "").splitlines():
            cl = _clean_line(_LEADING_BULLET_RE.sub("", ln))
            if cl:
                user_lines.add(cl)
    wrapper_lines = []
    for ln in markdown.splitlines():
        stripped = _LEADING_BULLET_RE.sub("", ln).strip()
        without_heading = re.sub(
            r"\s*\([A-Z][a-z]{2}\s+\d{2},\s+\d{4}\)$",
            "",
            re.sub(r"^###\s+", "", stripped),
        ).strip()
        if stripped not in user_lines and without_heading not in user_lines:
            wrapper_lines.append(ln)
    prose_hits = scan_prohibited_terms("\n".join(wrapper_lines), exempt_texts=source_texts)

    return {
        "mode": safe_mode,
        "title": title,
        "period_label": period,
        "markdown": markdown,
        "entry_count": len(filtered),
        "project_count": len(projects_seen),
        "metrics_found": metrics_found[:16],
        "zero_metric_titles": zero_metric_titles,
        "prose_hits": prose_hits,
        "polished": False,
        "polish_note": "",
    }


_ANY_URL_SCHEME_RE = re.compile(
    r"(?:https?|mailto|javascript|data|file|vbscript|blob):[^\s<>()\[\]\"']+",
    re.IGNORECASE,
)
_MD_LINK_TARGET_RE = re.compile(r"\[[^\]]+\]\(([^)]+)\)")


def _find_disallowed_urls(candidate: str, allowed_urls: set[str]) -> list[str]:
    bad: list[str] = []
    seen: set[str] = set()
    for target in _MD_LINK_TARGET_RE.findall(candidate):
        cleaned = target.strip().rstrip(".,;")
        safe = _safe_evidence_url(cleaned)
        if not safe or safe not in allowed_urls:
            if cleaned not in seen:
                seen.add(cleaned)
                bad.append(cleaned)
    for raw in _ANY_URL_SCHEME_RE.findall(candidate):
        cleaned = raw.strip().rstrip(".,;")
        safe = _safe_evidence_url(cleaned)
        if not safe or safe not in allowed_urls:
            if cleaned not in seen:
                seen.add(cleaned)
                bad.append(cleaned)
    return bad


def _find_unverified_extended_metrics(candidate: str, evidence_blob: str) -> list[str]:
    allowed = {tok.lower() for tok in _extract_metrics(evidence_blob, max_items=100)}
    missing: list[str] = []
    seen: set[str] = set()
    for tok in _extract_metrics(candidate, max_items=100):
        k = tok.lower()
        if k not in allowed and k not in seen:
            seen.add(k)
            missing.append(tok)
    return missing


def polish_review_packet_with_llm(
    packet: dict[str, Any],
    items: Iterable[dict[str, Any]],
    *,
    mode: str = "self_review",
) -> dict[str, Any]:
    """Optional BYOK prose polish strictly gated by prose_guard and metric integrity."""
    base_md = str(packet.get("markdown") or "").strip()
    if not base_md:
        return dict(packet)

    from langchain_core.messages import HumanMessage, SystemMessage
    from .llm_gateway import default_gateway

    source_lines: list[str] = []
    source_texts: list[str] = []
    allowed_urls: set[str] = set()
    for it in items:
        if not isinstance(it, dict):
            continue
        t = str(it.get("title") or "").strip()
        s = str(it.get("story") or "").strip()
        u = _safe_evidence_url(it.get("evidence_url"))
        if u:
            allowed_urls.add(u)
        source_texts.append(f"{t}\n{s}")
        source_lines.append(f"- {t}: {s}" + (f" ({u})" if u else ""))
    evidence_blob = "\n".join(source_lines) + "\n" + base_md

    system_msg = SystemMessage(
        content=(
            "You edit career performance review packets in direct, plain English. "
            "Keep every fact, date, URL, project name, and number strictly grounded in the draft. "
            "Never invent metrics, percentages, team sizes, or claims. "
            "Avoid em dashes, spaced en dashes, and generic buzzwords."
        )
    )
    user_content = (
        f"Polish this {mode.replace('_', ' ')} Markdown draft for clarity and concise structure. "
        "Keep Markdown headings and bullet lists intact.\n\n"
        f"{base_md}"
    )

    gateway = default_gateway()
    messages = [system_msg, HumanMessage(content=user_content)]
    try:
        res = gateway.invoke_text("strict", messages, label="review_packet_polish")
        candidate = (res.text or "").strip()
    except Exception:
        return {
            **packet,
            "polished": False,
            "polish_note": "Could not polish wording. Kept the deterministic draft.",
        }

    if not candidate:
        return {
            **packet,
            "polished": False,
            "polish_note": "Polish returned empty output. Kept the deterministic draft.",
        }

    # Check prose hygiene; retry once if flagged.
    hits = scan_prohibited_terms(candidate, exempt_texts=source_texts)
    if hits:
        retry_msg = HumanMessage(
            content=f"{build_prose_retry_instruction(hits)}\n\nDraft to revise:\n{candidate}"
        )
        try:
            retry_res = gateway.invoke_text("strict", [system_msg, retry_msg], label="review_packet_retry")
            candidate = (retry_res.text or "").strip() or candidate
        except Exception:
            pass
        hits = scan_prohibited_terms(candidate, exempt_texts=source_texts)
        if hits:
            return {
                **packet,
                "polished": False,
                "polish_note": f"Polish still contained flagged phrasing ({', '.join(hits[:4])}). Kept the deterministic draft.",
            }

    # Fail closed if any unevidenced metric (%, x, ms, $, K/M/B, durations) appeared.
    unevidenced = list(find_unevidenced_metric_claims(candidate, evidence_blob))
    for tok in _find_unverified_extended_metrics(candidate, evidence_blob):
        if tok not in unevidenced:
            unevidenced.append(tok)
    if unevidenced:
        return {
            **packet,
            "polished": False,
            "polish_note": f"Blocked unverified metric(s) ({', '.join(unevidenced[:4])}). Kept the deterministic draft.",
        }

    # Fail closed if any unverified or unsafe URL appeared.
    bad_urls = _find_disallowed_urls(candidate, allowed_urls)
    if bad_urls:
        return {
            **packet,
            "polished": False,
            "polish_note": "Blocked unverified or unsafe link in polished draft. Kept the deterministic draft.",
        }

    return {
        **packet,
        "markdown": candidate,
        "prose_hits": [],
        "polished": True,
        "polish_note": "Polished in plain English and verified against your source entries.",
    }
