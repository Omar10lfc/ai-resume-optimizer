"""Deterministic pre-craft job triage flags and two-pass JD-first importance.

Imports only stdlib and ``.tool_claims`` (never ``langgraph``, ``langchain``,
``fastapi``, or ``starlette``). All triage flags are strictly advisory and quote
verbatim lines from the cleaned job description; ``inferred`` gap importance is
always capped below ``high``.
"""
from __future__ import annotations

import re
from typing import Any

from .tool_claims import matching_tools

IMPORTANCE_LEVELS: tuple[str, ...] = ("critical", "high", "meaningful", "preferred")
IMPORTANCE_RANK: dict[str, int] = {
    level: idx for idx, level in enumerate(IMPORTANCE_LEVELS)
}
EVIDENCE_TIERS: tuple[str, ...] = ("stated", "structural", "inferred")
REMOTE_PREFERENCES = frozenset({"any", "remote_only", "hybrid_ok", "onsite_ok"})

_MAX_COUNTRIES = 30
_MAX_COUNTRY_LEN = 60
_MAX_BLACKLIST = 50
_MAX_BLACKLIST_LEN = 80
_MAX_QUOTE_LEN = 240

_EU_COUNTRIES = frozenset({
    "AT", "BE", "BG", "HR", "CY", "CZ", "DK", "EE", "FI", "FR", "DE", "GR",
    "HU", "IE", "IT", "LV", "LT", "LU", "MT", "NL", "PL", "PT", "RO", "SK",
    "SI", "ES", "SE",
})

_COUNTRY_ALIASES: dict[str, str] = {
    "us": "US", "usa": "US", "u.s.": "US", "u.s.a.": "US",
    "united states": "US", "united states of america": "US", "america": "US",
    "uk": "UK", "u.k.": "UK", "united kingdom": "UK", "great britain": "UK",
    "britain": "UK", "england": "UK", "scotland": "UK", "wales": "UK",
    "ca": "CA", "canada": "CA", "canadian": "CA",
    "at": "AT", "austria": "AT", "austrian": "AT",
    "be": "BE", "belgium": "BE", "belgian": "BE",
    "bg": "BG", "bulgaria": "BG", "bulgarian": "BG",
    "hr": "HR", "croatia": "HR", "croatian": "HR",
    "cy": "CY", "cyprus": "CY", "cypriot": "CY",
    "cz": "CZ", "czechia": "CZ", "czech republic": "CZ", "czech": "CZ",
    "dk": "DK", "denmark": "DK", "danish": "DK",
    "ee": "EE", "estonia": "EE", "estonian": "EE",
    "fi": "FI", "finland": "FI", "finnish": "FI",
    "de": "DE", "germany": "DE", "deutschland": "DE", "german": "DE",
    "gr": "GR", "greece": "GR", "greek": "GR",
    "hu": "HU", "hungary": "HU", "hungarian": "HU",
    "fr": "FR", "france": "FR", "french": "FR",
    "nl": "NL", "netherlands": "NL", "holland": "NL", "dutch": "NL",
    "es": "ES", "spain": "ES", "spanish": "ES",
    "it": "IT", "italy": "IT", "italian": "IT",
    "lv": "LV", "latvia": "LV", "latvian": "LV",
    "lt": "LT", "lithuania": "LT", "lithuanian": "LT",
    "lu": "LU", "luxembourg": "LU",
    "mt": "MT", "malta": "MT", "maltese": "MT",
    "pl": "PL", "poland": "PL", "polish": "PL",
    "pt": "PT", "portugal": "PT", "portuguese": "PT",
    "ro": "RO", "romania": "RO", "romanian": "RO",
    "sk": "SK", "slovakia": "SK", "slovak": "SK",
    "si": "SI", "slovenia": "SI", "slovenian": "SI",
    "se": "SE", "sweden": "SE", "swedish": "SE",
    "ie": "IE", "ireland": "IE", "irish": "IE",
    "no": "NO", "norway": "NO", "norwegian": "NO",
    "ch": "CH", "switzerland": "CH", "swiss": "CH",
    "ae": "AE", "uae": "AE", "united arab emirates": "AE", "dubai": "AE",
    "sa": "SA", "ksa": "SA", "saudi arabia": "SA",
    "eg": "EG", "egypt": "EG", "cairo": "EG",
    "in": "IN", "india": "IN", "indian": "IN",
    "au": "AU", "australia": "AU", "australian": "AU",
    "nz": "NZ", "new zealand": "NZ",
    "sg": "SG", "singapore": "SG",
    "jp": "JP", "japan": "JP", "japanese": "JP",
    "br": "BR", "brazil": "BR", "brazilian": "BR",
    "mx": "MX", "mexico": "MX", "mexican": "MX",
    "eu": "EU", "europe": "EU", "european union": "EU", "eea": "EU",
}

_US_STATE_AMBIGUOUS_CODES = frozenset({"CA", "DE"})

# Case-insensitive matching is safe only for multi-word names and unambiguous tokens;
# 2-letter ISO codes must be uppercase so "us", "it", "in", "ca", "de" never misfire.
_COUNTRY_SEARCH_PATTERNS: tuple[tuple[str, re.Pattern[str]], ...] = tuple(
    (
        code,
        re.compile(rf"(?<![A-Za-z]){re.escape(alias)}(?![A-Za-z])", re.IGNORECASE),
    )
    for alias, code in sorted(_COUNTRY_ALIASES.items(), key=lambda kv: -len(kv[0]))
    if len(alias) > 2
) + tuple(
    (
        code,
        re.compile(rf"(?<![A-Za-z]){re.escape(code)}(?![A-Za-z])"),
    )
    for code in sorted(set(_COUNTRY_ALIASES.values()))
    if len(code) == 2 and code != "IN"
)

_POSITIVE_SPONSOR_RE = re.compile(
    r"\b(?:"
    r"visa\s+sponsorship\s+(?:is\s+)?(?:available|provided|offered|supported)"
    r"|sponsorship\s+(?:is\s+)?(?:available|provided|offered|supported)"
    r"|we\s+(?:do\s+)?sponsor\s+(?:work\s+)?visas?"
    r"|will\s+sponsor\s+(?:work\s+)?visas?"
    r")\b",
    re.IGNORECASE,
)
_NO_SPONSOR_RE = re.compile(
    r"\b(?:"
    r"unable\s+to\s+sponsor(?:\s+(?:work\s+)?visas?)?"
    r"|cannot\s+sponsor(?:\s+(?:work\s+)?visas?)?"
    r"|will\s+not\s+(?:be\s+able\s+to\s+)?sponsor"
    r"|does\s+not\s+(?:offer|provide|sponsor)\s+(?:visa\s+)?sponsorship"
    r"|do\s+not\s+(?:offer|provide|sponsor)\s+(?:visa\s+)?sponsorship"
    r"|no\s+(?:visa\s+)?sponsorship(?:\s+available|\s+offered|\s+provided)?"
    r"|without\s+(?:requiring\s+|needing\s+)?(?:visa\s+)?sponsorship"
    r"|not\s+able\s+to\s+provide\s+(?:visa\s+)?sponsorship"
    r"|citizens?\s+only"
    r"|citizenship\s+required"
    r"|u\.?s\.?\s+persons?\s+only"
    r")\b",
    re.IGNORECASE,
)
_WORLDWIDE_REMOTE_RE = re.compile(
    r"\b(?:"
    r"remote\s*[\(\-–—:,]?\s*(?:worldwide|anywhere|global|international)"
    r"|work\s+from\s+anywhere"
    r"|fully\s+distributed\s+globally"
    r"|global\s+remote"
    r")\b",
    re.IGNORECASE,
)
_GEO_RESTRICTION_RE = re.compile(
    r"\b(?:"
    r"must\s+(?:be\s+)?(?:legally\s+)?authorized\s+to\s+work\s+in\b"
    r"|must\s+reside\s+in\b"
    r"|must\s+be\s+(?:located|based)\s+in\b"
    r"|residents?\s+only\b"
    r"|citizens?\s+only\b"
    r"|work\s+authorization\s+(?:is\s+)?required\b"
    r"|right\s+to\s+work\s+in\b"
    r"|remote\s*[\(\-–—:]\s*[A-Za-z]"
    r"|location\s*:"
    r")",
    re.IGNORECASE,
)
_REMOTE_OPTION_RE = re.compile(
    r"\b(?:or\s+remote|remote\s+ok|remote\s+option|fully\s+remote\s+available|hybrid\s+or\s+remote)\b",
    re.IGNORECASE,
)
_REMOTE_ONLY_CONFLICT_RE = re.compile(
    r"\b(?:"
    r"on-?site(?:\s+role|\s+position|\s+only)?"
    r"|in-?office(?:\s+role|\s+required)?"
    r"|\d+\s+days?\s+(?:a\s+week\s+|per\s+week\s+)?in(?:\s+the)?\s+office"
    r"|hybrid(?:\s+role|\s*[:\-])?"
    r")\b",
    re.IGNORECASE,
)
_HYBRID_OK_CONFLICT_RE = re.compile(
    r"\b(?:"
    r"on-?site\s+only"
    r"|100%\s*on-?site"
    r"|5\s+days?\s+(?:a\s+week\s+|per\s+week\s+)?in(?:\s+the)?\s+office"
    r"|no\s+remote"
    r")\b",
    re.IGNORECASE,
)

_HEADER_REQUIRED_RE = re.compile(
    r"^(?:required|must[\s\-]have|minimum\s+qualifications?|basic\s+qualifications?"
    r"|what\s+you(?:'ll)?\s+bring|requirements?|essential(?:\s+skills)?|who\s+you\s+are)\b",
    re.IGNORECASE,
)
_HEADER_PREFERRED_RE = re.compile(
    r"^(?:preferred|nice[\s\-]to[\s\-]have|bonus|plus|good\s+to\s+have|desired"
    r"|additional\s+qualifications?)\b",
    re.IGNORECASE,
)
_HEADER_RESP_RE = re.compile(
    r"^(?:responsibilities|what\s+you(?:'ll|\s+will)\s+do|the\s+role|day[\s\-]to[\s\-]day"
    r"|key\s+responsibilities|duties)\b",
    re.IGNORECASE,
)
_INLINE_PREFERRED_RE = re.compile(
    r"\b(?:preferred|nice[\s\-]to[\s\-]have|bonus|is\s+a\s+plus|a\s+plus|optional|desired)\b",
    re.IGNORECASE,
)
_INLINE_REQUIRED_RE = re.compile(
    r"\b(?:must\s+have|required|mandatory|essential|minimum)\b",
    re.IGNORECASE,
)
_TAG_SUFFIX_RE = re.compile(
    r"\s*\[(?P<imp>critical|high|meaningful|preferred)\s*\|\s*(?P<tier>stated|structural|inferred)\]\s*$",
    re.IGNORECASE,
)
_BULLET_PREFIX_RE = re.compile(r"^\s*(?:[-•*·]|\d+[.)])\s*")
_TOKEN_RE = re.compile(r"[a-z0-9][a-z0-9+.#/_-]{1,}")
_SKILL_FILLER_TOKENS = frozenset({
    "experience", "experienced", "with", "using", "knowledge", "skill",
    "skills", "tool", "tools", "strong", "hands", "building", "build",
    "development", "develop", "design", "modern", "production", "familiarity",
    "proficiency", "working", "understanding", "ability", "years", "and",
    "the", "for", "into", "from", "across", "based", "background",
})


def _clip_quote(line: str, match: re.Match[str] | None = None) -> str:
    cleaned = line.strip()
    if len(cleaned) <= _MAX_QUOTE_LEN:
        return cleaned
    if match is None:
        return cleaned[: _MAX_QUOTE_LEN - 3].rstrip() + "..."
    # Center a <= _MAX_QUOTE_LEN window around the matched span on the stripped line.
    leading = len(line) - len(line.lstrip())
    start_idx = max(0, match.start() - leading)
    end_idx = min(len(cleaned), max(start_idx, match.end() - leading))
    if end_idx - start_idx >= _MAX_QUOTE_LEN - 6:
        win = cleaned[start_idx : start_idx + (_MAX_QUOTE_LEN - 6)].rstrip()
        return f"...{win}..."
    budget = _MAX_QUOTE_LEN - 6
    pad = max(0, (budget - (end_idx - start_idx)) // 2)
    win_start = max(0, start_idx - pad)
    win_end = min(len(cleaned), win_start + budget)
    win_start = max(0, win_end - budget)
    if win_start > 0:
        next_space = cleaned.find(" ", win_start, start_idx)
        if next_space != -1 and next_space + 1 <= start_idx:
            win_start = next_space + 1
    if win_end < len(cleaned):
        prev_space = cleaned.rfind(" ", end_idx, win_end)
        if prev_space != -1 and prev_space >= end_idx:
            win_end = prev_space
    prefix = "..." if win_start > 0 else ""
    suffix = "..." if win_end < len(cleaned) else ""
    snippet = cleaned[win_start:win_end].strip()
    return f"{prefix}{snippet}{suffix}"[:_MAX_QUOTE_LEN]


def _clean_string_list(raw: Any, *, max_items: int, max_len: int) -> list[str]:
    if not isinstance(raw, list):
        return []
    out: list[str] = []
    seen: set[str] = set()
    for item in raw:
        if not isinstance(item, str):
            continue
        cleaned = " ".join(item.split()).strip()[:max_len]
        if not cleaned:
            continue
        key = cleaned.lower()
        if key in seen:
            continue
        seen.add(key)
        out.append(cleaned)
        if len(out) >= max_items:
            break
    return out


def normalize_triage_prefs(raw: dict | None) -> dict | None:
    """Validate and normalize local triage preferences; return ``None`` when all defaults."""
    if not isinstance(raw, dict):
        return None
    countries = _clean_string_list(
        raw.get("authorized_countries"),
        max_items=_MAX_COUNTRIES,
        max_len=_MAX_COUNTRY_LEN,
    )
    needs_sponsorship = bool(raw.get("needs_sponsorship", False))
    remote_raw = str(raw.get("remote_preference") or "any").strip().lower()
    remote_pref = remote_raw if remote_raw in REMOTE_PREFERENCES else "any"
    blacklist = _clean_string_list(
        raw.get("company_blacklist"),
        max_items=_MAX_BLACKLIST,
        max_len=_MAX_BLACKLIST_LEN,
    )
    if not countries and not needs_sponsorship and remote_pref == "any" and not blacklist:
        return None
    return {
        "authorized_countries": countries,
        "needs_sponsorship": needs_sponsorship,
        "remote_preference": remote_pref,
        "company_blacklist": blacklist,
    }


def _normalize_country_codes(values: list[str]) -> set[str]:
    codes: set[str] = set()
    for val in values:
        low = " ".join(val.strip().lower().split())
        if not low:
            continue
        if low in _COUNTRY_ALIASES:
            codes.add(_COUNTRY_ALIASES[low])
        elif len(low) == 2 and low.isalpha():
            codes.add(low.upper())
        else:
            codes.add(low)
    return codes


def _country_allowed(mentioned: str, authorized: set[str]) -> bool:
    if mentioned in authorized:
        return True
    if "EU" in authorized and mentioned in _EU_COUNTRIES:
        return True
    if mentioned == "EU" and bool(authorized & _EU_COUNTRIES):
        return True
    return False


def _mentioned_countries(line: str, extra_names: set[str] | None = None) -> set[str]:
    found: set[str] = set()
    for code, pat in _COUNTRY_SEARCH_PATTERNS:
        for m in pat.finditer(line):
            # Ignore US state abbreviations after a comma (e.g. "San Francisco, CA").
            if (
                code in _US_STATE_AMBIGUOUS_CODES
                and m.group(0) == code
                and line[: m.start()].rstrip().endswith(",")
            ):
                continue
            # Ignore "IT" department/role titles (e.g. "IT Support", "IT Operations").
            if (
                code == "IT"
                and m.group(0) == "IT"
                and re.match(r"\s+(?:[A-Z][a-z]+|ops|admin)\b", line[m.end() :])
            ):
                continue
            found.add(code)
            break
    if extra_names:
        for name in extra_names:
            if re.search(rf"(?<![A-Za-z]){re.escape(name)}(?![A-Za-z])", line, re.IGNORECASE):
                found.add(name)
    return found


def evaluate_triage_flags(job_text: str, triage_prefs: dict | None) -> list[dict]:
    """Return advisory triage flags quoting verbatim JD lines."""
    prefs = normalize_triage_prefs(triage_prefs)
    if not job_text or prefs is None:
        return []

    lines = [ln.strip() for ln in str(job_text).splitlines() if ln.strip()]
    if not lines:
        return []

    flags: list[dict] = []
    seen_keys: set[tuple[str, str, str]] = set()
    has_no_sponsor = False
    has_country_flag = False
    has_remote_flag = False
    has_blacklist = False
    worldwide_posting = any(_WORLDWIDE_REMOTE_RE.search(ln) for ln in lines[:12])
    auth_codes = _normalize_country_codes(prefs["authorized_countries"])
    extra_auth_names = {c for c in auth_codes if c == c.lower()}
    blacklist = prefs["company_blacklist"]
    blacklist_pats = [
        (comp, re.compile(rf"(?<![A-Za-z0-9]){re.escape(comp)}(?![A-Za-z0-9])", re.IGNORECASE))
        for comp in blacklist
    ]

    def _add(
        kind: str,
        label: str,
        quote_line: str,
        detail: str,
        match: re.Match[str] | None = None,
    ) -> None:
        quote = _clip_quote(quote_line, match)
        key = (kind, detail, quote)
        if key in seen_keys:
            return
        seen_keys.add(key)
        flags.append({
            "kind": kind,
            "label": label,
            "quote": quote,
            "detail": detail,
        })

    for idx, line in enumerate(lines):
        if prefs["needs_sponsorship"] and not has_no_sponsor:
            sponsor_match = _NO_SPONSOR_RE.search(line)
            if sponsor_match and not _POSITIVE_SPONSOR_RE.search(line):
                _add(
                    "no_sponsorship",
                    "No sponsorship",
                    line,
                    "The posting states it does not offer visa sponsorship.",
                    sponsor_match,
                )
                has_no_sponsor = True

        if auth_codes and not has_country_flag and not worldwide_posting:
            geo_match = _GEO_RESTRICTION_RE.search(line)
            if geo_match and not _WORLDWIDE_REMOTE_RE.search(line):
                mentioned = _mentioned_countries(line, extra_auth_names)
                if mentioned and not any(_country_allowed(c, auth_codes) for c in mentioned):
                    _add(
                        "geo_mismatch",
                        "Geo-mismatch",
                        line,
                        "Location requirement differs from your authorized countries.",
                        geo_match,
                    )
                    has_country_flag = True

        remote_pref = prefs["remote_preference"]
        if not has_remote_flag and remote_pref in {"remote_only", "hybrid_ok"}:
            if not _REMOTE_OPTION_RE.search(line):
                if remote_pref == "remote_only":
                    remote_match = _REMOTE_ONLY_CONFLICT_RE.search(line)
                    if remote_match:
                        _add(
                            "geo_mismatch",
                            "Geo-mismatch",
                            line,
                            "Work arrangement conflicts with your remote-only preference.",
                            remote_match,
                        )
                        has_remote_flag = True
                elif remote_pref == "hybrid_ok":
                    hybrid_match = _HYBRID_OK_CONFLICT_RE.search(line)
                    if hybrid_match:
                        _add(
                            "geo_mismatch",
                            "Geo-mismatch",
                            line,
                            "Work arrangement asks for full on-site attendance.",
                            hybrid_match,
                        )
                        has_remote_flag = True

        if blacklist_pats and not has_blacklist:
            in_header = idx < 15
            company_line = bool(
                re.search(r"(?:^company\s*:|\bat\s+|\babout\s+|\bjoin\s+)", line, re.IGNORECASE)
            )
            if in_header or company_line:
                for comp, pat in blacklist_pats:
                    bl_match = pat.search(line)
                    if bl_match:
                        _add(
                            "blacklist_match",
                            "Blacklist match",
                            line,
                            f"Matches {comp} from your local skip list.",
                            bl_match,
                        )
                        has_blacklist = True
                        break

    return flags


def analyze_jd_importance(job_text: str) -> dict[str, Any]:
    """Pass 1 (JD-first): classify posting lines into requirement buckets."""
    buckets: dict[str, list[str]] = {
        "title": [],
        "required": [],
        "preferred": [],
        "responsibilities": [],
        "other": [],
    }
    current = "other"
    first_seen = False

    for raw_line in str(job_text or "").splitlines():
        line = re.sub(r"^#{1,6}\s+", "", raw_line.strip()).strip()
        if not line:
            continue
        if not first_seen:
            buckets["title"].append(line)
            first_seen = True

        is_short_header = len(line) <= 60 and not _BULLET_PREFIX_RE.match(raw_line)
        clean_header = line.rstrip(":").strip()
        if is_short_header and _HEADER_REQUIRED_RE.match(clean_header):
            current = "required"
            continue
        if is_short_header and _HEADER_PREFERRED_RE.match(clean_header):
            current = "preferred"
            continue
        if is_short_header and _HEADER_RESP_RE.match(clean_header):
            current = "responsibilities"
            continue

        if _INLINE_PREFERRED_RE.search(line) and current != "required":
            buckets["preferred"].append(line)
        elif _INLINE_REQUIRED_RE.search(line) and current == "other":
            buckets["required"].append(line)
        else:
            buckets[current].append(line)

    return {
        "sections": {k: "\n".join(v) for k, v in buckets.items()},
        "tools": {k: matching_tools("\n".join(v)) for k, v in buckets.items()},
    }


def _skill_matches_bucket(skill: str, bucket_text: str, bucket_tools: set[str]) -> bool:
    if not bucket_text:
        return False
    skill_low = skill.strip().lower()
    if not skill_low:
        return False
    if re.search(rf"(?<![A-Za-z0-9]){re.escape(skill_low)}(?![A-Za-z0-9])", bucket_text.lower()):
        return True
    gap_tools = matching_tools(skill)
    if gap_tools and gap_tools <= bucket_tools:
        return True
    tokens = [
        t for t in _TOKEN_RE.findall(skill_low)
        if t not in _SKILL_FILLER_TOKENS and len(t) >= 3
    ]
    if not tokens:
        return False
    low_bucket = bucket_text.lower()
    return all(
        bool(re.search(rf"(?<!\w){re.escape(tok[:-1] if len(tok) > 4 and tok.endswith('s') else tok)}s?(?!\w)", low_bucket))
        for tok in tokens
    )


def score_skill_against_jd(skill: str, jd_profile: dict[str, Any]) -> tuple[str, str]:
    """Return deterministic ``(importance, evidence_tier)`` from Pass 1 JD buckets."""
    sections = jd_profile.get("sections") or {}
    tools = jd_profile.get("tools") or {}
    in_title = _skill_matches_bucket(skill, sections.get("title", ""), tools.get("title", set()))
    in_req = _skill_matches_bucket(skill, sections.get("required", ""), tools.get("required", set()))
    in_pref = _skill_matches_bucket(skill, sections.get("preferred", ""), tools.get("preferred", set()))
    in_resp = _skill_matches_bucket(skill, sections.get("responsibilities", ""), tools.get("responsibilities", set()))
    in_other = _skill_matches_bucket(skill, sections.get("other", ""), tools.get("other", set()))

    if in_req or in_title:
        return "critical", "stated"
    if in_pref:
        return "preferred", "stated"
    hit_count = sum(1 for flag in (in_resp, in_other) if flag)
    if hit_count >= 2:
        return "high", "structural"
    if hit_count == 1:
        return "meaningful", "structural"
    return "meaningful", "inferred"


def cap_inferred_importance(importance: str, evidence_tier: str) -> tuple[str, str]:
    """Enforce the hard cap: ``inferred`` evidence can never be ``high`` or ``critical``."""
    imp = str(importance or "meaningful").strip().lower()
    tier = str(evidence_tier or "inferred").strip().lower()
    if imp not in IMPORTANCE_RANK:
        imp = "meaningful"
    if tier not in EVIDENCE_TIERS:
        tier = "inferred"
    if tier == "inferred" and imp in ("critical", "high"):
        imp = "meaningful"
    return imp, tier


def parse_scanner_output(raw_text: str) -> tuple[str, dict[str, tuple[str, str]]]:
    """Strip optional ``[importance|evidence_tier]`` tags from scanner bullets."""
    clean_lines: list[str] = []
    tags: dict[str, tuple[str, str]] = {}
    for raw_line in str(raw_text or "").splitlines():
        if not raw_line.strip():
            continue
        match = _TAG_SUFFIX_RE.search(raw_line)
        if match:
            imp = match.group("imp").lower()
            tier = match.group("tier").lower()
            stripped = _TAG_SUFFIX_RE.sub("", raw_line).rstrip()
            label = _BULLET_PREFIX_RE.sub("", stripped).strip()
            if label:
                tags[label.lower()] = cap_inferred_importance(imp, tier)
            clean_lines.append(stripped)
        else:
            clean_lines.append(raw_line.rstrip())
    return "\n".join(clean_lines), tags


def enrich_gap_triage(
    gap_triage: list[dict],
    job_text: str,
    llm_tags: dict[str, tuple[str, str]] | None = None,
) -> list[dict]:
    """Attach JD-grounded ``importance`` and ``evidence_tier`` and sort by importance."""
    if not gap_triage:
        return []
    jd_profile = analyze_jd_importance(job_text)
    tags = llm_tags or {}
    enriched: list[dict] = []
    for row in gap_triage:
        if not isinstance(row, dict):
            continue
        skill = str(row.get("skill") or "").strip()
        jd_imp, jd_tier = score_skill_against_jd(skill, jd_profile)
        llm_pair = tags.get(skill.lower())
        if llm_pair is not None:
            llm_imp, llm_tier = llm_pair
            if jd_tier == "inferred":
                # Never allow the model to mark an unmentioned skill as stated.
                final_imp, final_tier = cap_inferred_importance(llm_imp, "inferred")
            else:
                final_imp, final_tier = cap_inferred_importance(llm_imp, llm_tier)
        else:
            final_imp, final_tier = cap_inferred_importance(jd_imp, jd_tier)
        enriched.append({
            **row,
            "importance": final_imp,
            "evidence_tier": final_tier,
        })
    enriched.sort(key=lambda r: IMPORTANCE_RANK.get(str(r.get("importance") or "meaningful"), 2))
    return enriched
