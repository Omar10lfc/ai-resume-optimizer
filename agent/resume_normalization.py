"""Deep ``in-process`` module for resume section parsing/merging and PDF markdown repair.

Owns:
  - ``SECTION_ALIASES``, ``canonical_feedback_section``, ``split_markdown_sections``,
    ``merge_rewritten_sections``: unified section targeting and deterministic merge.
  - ``normalize_link_token``, ``CONTACT_SPAN_LINK_RE``, ``markdown_link_targets``:
    canonical link normalization and distinct-target extraction.
  - ``normalize_markdown_links``: deterministic PDF line-wrap, soft-hyphenation,
    education two-line merge, skill-row wrap join, and entry-title reshape cleanup.

Imports only Python stdlib (``re``, ``typing``) so every downstream consumer
(``resume_parser``, ``resume_integrity``, ``resume_units``, ``polisher``,
``improver``, ``ats_check``) can depend on it with zero cycles or heavy state.
"""
from __future__ import annotations

import re
from typing import Optional

# Reviewer feedback section vocabulary -> canonical draft headers of the
# improver template. Anything outside this map ("formatting", "structure",
# "overall tone") cannot be merged surgically, so the polisher falls back
# to its full-rewrite mode instead.
SECTION_ALIASES: dict[str, str] = {
    "summary": "Professional Summary",
    "professional summary": "Professional Summary",
    "profile": "Professional Summary",
    "skills": "Technical Skills",
    "technical skills": "Technical Skills",
    "experience": "Experience",
    "work experience": "Experience",
    "employment": "Experience",
    "projects": "Projects",
    "project": "Projects",
    "education": "Education",
    "certifications": "Certifications",
    "certificates": "Certifications",
    "licenses": "Certifications",
}


def canonical_feedback_section(name: str) -> Optional[str]:
    """Maps a reviewer's feedback-section name to the canonical draft
    header ('Professional Summary' ... 'Certifications'), or None when the
    target is cross-cutting/unknown and cannot be addressed surgically."""
    key = " ".join(str(name or "").strip().lower().split())
    if not key:
        return None
    return SECTION_ALIASES.get(key)


def split_markdown_sections(md: str) -> list[tuple[Optional[str], str, str]]:
    """Splits a resume draft into (canonical_name, header_line, body) blocks
    in document order. canonical_name is None for headers outside the known
    vocabulary. Content BEFORE the first '## ' header (the candidate identity
    block) is never returned - the section polish leaves it untouched."""
    blocks: list[tuple[Optional[str], str, str]] = []
    header_line: Optional[str] = None
    canonical: Optional[str] = None
    body: list[str] = []
    for line in md.splitlines():
        if line.startswith("## "):
            if header_line is not None:
                blocks.append((canonical, header_line, "\n".join(body).strip("\n")))
            header_line = line.rstrip()
            canonical = canonical_feedback_section(line[3:])
            body = []
        elif header_line is not None:
            body.append(line)
    if header_line is not None:
        blocks.append((canonical, header_line, "\n".join(body).strip("\n")))
    return blocks


def merge_rewritten_sections(md: str, rewrites: dict[str, str]) -> tuple[str, list[str]]:
    """Deterministically merges section rewrites (canonical name -> new body,
    header line EXCLUDED) into the draft: each targeted section keeps its
    ORIGINAL header line (project title/link lines must survive byte-identical)
    and every other byte of the document is preserved exactly.

    Returns (merged_text, replaced_names). When a rewrite does not find
    exactly one matching block (unknown name, duplicate section, ...), the
    merge is refused outright -> (md, []) - the caller falls back to the
    full-rewrite pass rather than shipping a partial merge.
    """
    if not rewrites:
        return md, []
    hits = list(re.finditer(r"(?m)^##[ \t].*$", md))
    if not hits:
        return md, []
    pending = dict(rewrites)
    replaced: list[str] = []
    pieces: list[str] = [md[: hits[0].start()]]
    for i, m in enumerate(hits):
        end = hits[i + 1].start() if i + 1 < len(hits) else len(md)
        raw = md[m.start():end]
        parts = raw.split("\n", 1)
        header_line = parts[0].rstrip()
        canonical = canonical_feedback_section(
            re.sub(r"^##[ \t]+", "", header_line))
        if canonical in pending:
            separator = raw[len(parts[0]) + 1:]
            body_sep = separator[len(separator.rstrip()):]
            pieces.append(header_line + "\n" + pending.pop(canonical).strip() + body_sep)
            replaced.append(canonical)
        else:
            pieces.append(raw)
    if len(replaced) != len(rewrites) or pending:
        return md, []
    return "".join(pieces), replaced


def normalize_link_token(token: str) -> str:
    """Normalize a URL or link token for scheme- and trailing-punctuation-free comparison."""
    t = token.strip().lower()
    t = re.sub(r"^(?:https?://|www\.)", "", t, flags=re.IGNORECASE)
    return t.rstrip("/.,;:!?)\"'")


_norm_link = normalize_link_token

# A link construct whose LABEL spans pipe-separated fields: PDF ingestion
# wraps link-ANNOTATED text as [text](url), and a source PDF's link
# rectangle can cover a whole contact line.
CONTACT_SPAN_LINK_RE = re.compile(r"\[([^\[\]]*\|[^\[\]]*)\]\(([^)]*)\)")

# BB1 Phase B: the markdown-link target counter shared by the polisher's targeted
# merge gate and the improver's per-unit rewrite gate.
_MD_LINK_RE = re.compile(r"\]\([^)]+\)")


def markdown_link_targets(text: str) -> frozenset:
    """The DISTINCT normalized targets of the markdown links in ``text``."""
    return frozenset(normalize_link_token(m.group(0)[2:-1])
                     for m in _MD_LINK_RE.finditer(text or ""))


# A complete [label](url) construct (the span-label regex above is the
# pipe-bearing subset; this is the general form for the cleanup pass).
_MD_LINK_FULL_RE = re.compile(r"\[([^\[\]]*)\]\(([^)]*)\)")
_BULLET_MARKER_RE = re.compile(r"^[-*•]\s+")

_PREPASS_SECTION_WORDS = frozenset({
    "summary", "objective", "profile", "about", "education", "experience",
    "employment", "history", "projects", "skills", "competencies",
    "technologies", "certifications", "certificates", "awards", "honors",
    "publications", "volunteer", "languages", "coursework", "activities",
})
_PREPASS_RESHAPE_SECTIONS = frozenset(
    {"projects", "experience", "employment", "history", "education"})

_PREPASS_HR_RE = re.compile(r"^\s*[-–—_=*]{3,}\s*$")
_PREPASS_BULLET_RE = re.compile(r"^\s*[-*+•]\s+")
_PREPASS_PLUS_LINE_RE = re.compile(r"^\s*\+\s+(.*)$")
_PREPASS_DEGREE_HINT_RE = re.compile(
    r"(?i)\b(?:b\.?\s?sc|m\.?\s?sc|b\.?eng|b\.?s\b|b\.?a\b|m\.?s\b|m\.?eng|"
    r"ph\.?d|bachelor|master|doctorate|diploma|degree)\b")

_COMPOUND_HYPHEN_PREFIXES = frozenset({
    "multi", "cross", "co", "self", "end", "real", "open", "high", "low",
    "big", "deep", "full", "half", "well", "world", "web", "ai", "ml", "cv",
    "llm", "nlp", "ocr", "ui", "ux", "api", "data", "cloud", "edge", "state",
    "time", "user", "client", "server", "test", "type", "domain", "level",
    "side", "chain", "step", "zero", "one", "two", "three",
})
_SOFT_SUFFIX_TAILS = frozenset({
    "s", "es", "ed", "ing", "er", "est", "ly", "ion", "ions", "ment",
    "ness", "able", "ible", "ance", "ence", "ize", "ise", "ify", "ate",
    "ive", "ous", "ful", "less", "ish", "al", "ic", "ity",
})

_PREPASS_DATE_TAIL_RE = re.compile(
    r'(?:'
    r'(?:[A-Za-z]{3,9}\.?\s+)?\d{4}\s*'
    r'(?:[-–—]|\s+(?:to|through|till|until)\s+)\s*'
    r'(?:[A-Za-z]{3,9}\.?\s*,?\s*)?(?:\d{4}|Present|Current|Ongoing)\s*'
    r'|[A-Za-z]{3,9}\.?\s*[-–—]\s*[A-Za-z]{3,9}\.?\s*,?\s*\d{4}\s*'
    r'|[A-Za-z]{3,9}\.?\s+\d{4}\s*'
    r')$', re.IGNORECASE)

_PREPASS_DATE_ANY_RE = re.compile(
    r'(?:[A-Za-z]{3,9}\.?\s+)?\d{4}\s*'
    r'(?:[-–—]|\s+(?:to|through|till|until)\s+)\s*'
    r'(?:[A-Za-z]{3,9}\.?\s*,?\s*)?(?:\d{4}|Present|Current|Ongoing)'
    r'|[A-Za-z]{3,9}\.?\s*[-–—]\s*[A-Za-z]{3,9}\.?\s*,?\s*\d{4}',
    re.IGNORECASE)


def _prepass_section_of(line: str) -> Optional[str]:
    s = line.strip()
    if not s:
        return None
    if s.startswith("#"):
        cand = s.lstrip("#").strip().rstrip(":")
    elif s.isupper() and 2 <= len(s) <= 40:
        cand = s.title()
    else:
        return None
    if not cand:
        return None
    words = re.sub(r"[^a-zA-Z\s]", " ", cand.lower()).split()
    for w in words:
        if w in _PREPASS_SECTION_WORDS:
            return w
    return None


def _is_degree_line(line: str) -> bool:
    s = line.strip()
    if not s or len(s) > 100:
        return False
    if _PREPASS_BULLET_RE.match(s) or s.startswith(("*", "#")):
        return False
    if "|" in s or "[" in s or "**" in s:
        return False
    if _PREPASS_DATE_TAIL_RE.search(s):
        return False
    return bool(_PREPASS_DEGREE_HINT_RE.search(s))


def _split_university_date(line: str) -> Optional[tuple]:
    s = line.strip()
    if not s or _PREPASS_BULLET_RE.match(s) or s.startswith(("*", "#")):
        return None
    if "[" in s or "**" in s or "|" in s:
        return None
    m = _PREPASS_DATE_TAIL_RE.search(s)
    if not m or m.start() == 0:
        return None
    date = s[m.start():].strip()
    head = re.sub(r"[|,\u2013\u2014\-\s]+$", "", s[:m.start()]).strip()
    if not head or len(head) > 90:
        return None
    if "," in head:
        uni, loc = head.rsplit(",", 1)
        return uni.strip(), loc.strip(), date
    return head, "", date


def _education_merged(parts: tuple, degree: str) -> str:
    uni, loc, date = parts
    fields = [f"**{uni.strip()}**"]
    if loc.strip():
        fields.append(loc.strip())
    fields.append(degree.strip())
    fields.append(date)
    return " | ".join(fields)


def _merge_education_lines(lines: list) -> list:
    out = []
    section = None
    i = 0
    while i < len(lines):
        line = lines[i]
        sec = _prepass_section_of(line)
        if sec:
            section = sec
            out.append(line)
            i += 1
            continue
        nxt = lines[i + 1] if i + 1 < len(lines) else None
        merged = None
        if section == "education" and nxt is not None:
            uni_a = _split_university_date(line)
            if uni_a and _is_degree_line(nxt):
                merged = _education_merged(uni_a, nxt)
            else:
                uni_b = _split_university_date(nxt)
                if uni_b and _is_degree_line(line):
                    merged = _education_merged(uni_b, line)
        if merged is not None:
            out.append(merged)
            i += 2
            continue
        out.append(line)
        i += 1
    return out


def _join_dehyphenated(lines: list) -> list:
    out = []
    i = 0
    while i < len(lines):
        line = lines[i]
        stripped = line.rstrip()
        if (stripped.endswith("-") and not stripped.endswith("--")
                and not _PREPASS_HR_RE.match(stripped)
                and i + 1 < len(lines)):
            nxt = lines[i + 1].strip()
            if nxt[:1].islower():
                stem = stripped[:-1]
                part1 = stem.rsplit(" ", 1)[-1].lower()
                tokens = nxt.split()
                part2 = tokens[0].strip(":;,()[]\"'").lower() if tokens else ""
                if (part1 in _COMPOUND_HYPHEN_PREFIXES
                        and part2 not in _SOFT_SUFFIX_TAILS):
                    out.append(stripped + nxt)
                else:
                    out.append(stem + nxt)
                i += 2
                continue
        out.append(line)
        i += 1
    return out


def _join_plus_fragments(lines: list) -> list:
    out = []
    section = None
    for line in lines:
        sec = _prepass_section_of(line)
        if sec:
            section = sec
            out.append(line)
            continue
        m = _PREPASS_PLUS_LINE_RE.match(line)
        if m:
            joined = False
            if out:
                prev = out[-1].rstrip()
                pm = re.match(r"^\s*[-*•]\s+(.*)$", prev)
                if pm:
                    ptext = pm.group(1).rstrip()
                    if ptext and ptext[-1] not in ".!?:":
                        out[-1] = f"{prev} + {m.group(1).strip()}"
                        joined = True
            if not joined:
                out.append(line)
            continue
        s = line.strip()
        if (out and section in _PREPASS_RESHAPE_SECTIONS and s
                and len(s) <= 100
                and not _PREPASS_BULLET_RE.match(s)
                and not s.startswith(("*", "#", "["))
                and "|" not in s and "**" not in s and "[" not in s
                and _first_date_match(s) is None):
            prev = out[-1].rstrip()
            pm = re.match(r"^\s*[-*•]\s+(\S.*)$", prev)
            if (prev and _prepass_section_of(prev) is None
                    and prev[-1] not in ".!?:"):
                if ((pm is not None and pm.group(1).rstrip()[-1]
                        not in ".!?:")
                        or (pm is None and prev[:1].islower())):
                    out[-1] = f"{prev} {s}"
                    continue
        out.append(line)
    return out


def _join_wrapped_skill_rows(lines: list) -> list:
    out = []
    section = None
    for line in lines:
        sec = _prepass_section_of(line)
        if sec:
            section = sec
            out.append(line)
            continue
        s = line.strip()
        if (out and section in {"skills", "competencies", "technologies"}
                and s and len(s) <= 80
                and not _PREPASS_BULLET_RE.match(s)
                and not s.startswith(("*", "#", "["))
                and ":" not in s and "|" not in s and "[" not in s):
            prev = out[-1].rstrip()
            if (prev and _prepass_section_of(prev) is None
                    and ":" in prev and prev.endswith(",")):
                out[-1] = f"{prev} {s}"
                continue
        out.append(line)
    return out


_MD_LINK_LEAD_RE = re.compile(r"^\s*\[([^\[\]]+)\]\(([^)]*)\)\s*(.*)$")
_PURE_LINK_LINE_RE = re.compile(r"^\s*\[([^\[\]]+)\]\(([^)]*)\)\s*$")
_RESHAPED_HEAD_RE = re.compile(
    r"^\*\*[^*]+\*\*(?: \[[^\[\]]+\]\([^)]*\))*")


def _first_date_match(s: str):
    for m in _PREPASS_DATE_ANY_RE.finditer(s):
        if m.start() == 0 or s[m.start() - 1].isspace():
            return (m.start(), m.group(0))
    return None


def _reshape_entry_title(line: str) -> str:
    s = line.strip()
    if not s or _PREPASS_BULLET_RE.match(s) or s.startswith(("*", "#")):
        return line

    m = _MD_LINK_LEAD_RE.match(s)
    if m:
        title, url, rest = (m.group(1).strip(), m.group(2).strip(),
                            m.group(3).strip())
        if (title and url and len(title) <= 90
                and _first_date_match(rest) is not None):
            extra_links: list[str] = []
            date_fields: list[str] = []
            for lbl, tgt in _MD_LINK_FULL_RE.findall(rest):
                lbl = lbl.strip()
                tgt = tgt.strip()
                if not tgt:
                    continue
                link_pieces: list[str] = []
                for p in (pp.strip() for pp in
                          re.split(r"\s*[|·]\s*", lbl) if pp.strip()):
                    if _PREPASS_DATE_ANY_RE.search(p):
                        date_fields.append(p)
                    elif p.lower().strip(" -–—:,.") in ("live demo", "demo"):
                        continue
                    else:
                        link_pieces.append(p)
                if link_pieces:
                    extra_links.append(
                        f" [{' | '.join(link_pieces)}]({tgt})")
            rest_clean = _MD_LINK_FULL_RE.sub("", rest)
            fields = [p.strip() for p in rest_clean.split("|") if p.strip()]
            fields += date_fields
            fields = [p for p in fields
                      if p and p.lower().strip(" -–—") != "live demo"]
            tail = f" | {' | '.join(fields)}" if fields else ""
            return (f"**{title}** [Live Demo]({url})"
                    f"{''.join(extra_links)}{tail}")
        return line

    if s.startswith("[") or "**" in s:
        return line

    cm = _first_date_match(s)
    if cm is not None and "[" not in s:
        before = s[:cm[0]].rstrip()
        if "," in before:
            title, org = before.rsplit(",", 1)
            title, org = title.strip(), org.strip()
            date = s[cm[0]:].strip()
            if title and org and date and 3 <= len(title) <= 90 \
                    and title[-1] not in ".!?:":
                return f"**{title}** | {org} | {date}"

    if "|" in s:
        link_spans = [(m.start(), m.end()) for m in _MD_LINK_FULL_RE.finditer(s)]
        for cm in _PREPASS_DATE_ANY_RE.finditer(s):
            if any(a <= cm.start() < b for a, b in link_spans):
                continue
            if cm.start() and not s[cm.start() - 1].isspace():
                continue
            title = s[:cm.start()].strip()
            fields_after = s[cm.start():].strip()
            if not title or not fields_after or "[" in title:
                continue
            if title[-1] in ".!?:" or not 8 <= len(title) <= 90:
                continue
            date_and_rest = fields_after.split("|")
            date = date_and_rest[0].strip()
            rest = [p.strip() for p in date_and_rest[1:] if p.strip()]
            if date and rest:
                links = []
                plain_fields = []
                for field in rest:
                    found_links = _MD_LINK_FULL_RE.findall(field)
                    remainder = _MD_LINK_FULL_RE.sub("", field).strip(" |-–—")
                    for lbl, tgt in found_links:
                        if lbl.strip() and tgt.strip():
                            links.append(f"[{lbl.strip()}]({tgt.strip()})")
                    if remainder:
                        plain_fields.append(remainder)
                link_part = (" " + " ".join(links)) if links else ""
                tail_part = (" | " + " | ".join(plain_fields)) if plain_fields else ""
                return f"**{title}**{link_part}{tail_part} | {date}"
    return line


def normalize_markdown_links(text: str) -> str:
    """Deterministic cleanup of PDF-ingestion damage before writer passes."""
    text = (text or "").replace("\r\n", "\n")
    lines = text.split("\n")
    lines = _merge_education_lines(lines)
    lines = _join_dehyphenated(lines)
    lines = _join_plus_fragments(lines)
    lines = _join_wrapped_skill_rows(lines)
    out: list[str] = []
    seen: set = set()
    seen_labels: set = set()
    section: Optional[str] = None
    i = 0
    while i < len(lines):
        line = lines[i]
        i += 1
        sec = _prepass_section_of(line)
        if sec:
            section = sec
        line = CONTACT_SPAN_LINK_RE.sub(lambda m: m.group(1), line)
        line = _MD_LINK_FULL_RE.sub(
            lambda m: f"[{_BULLET_MARKER_RE.sub('', m.group(1).strip())}]"
                      f"({m.group(2)})",
            line)
        line = re.sub(r"^(\s*)[-*•]\s+(?=\[)", r"\1", line)

        parts: list[str] = []
        last = 0
        line_targets: set = set()
        line_labels: set = set()
        for m in _MD_LINK_FULL_RE.finditer(line):
            target = normalize_link_token(m.group(2))
            label = m.group(1).strip().lower()
            if target in line_targets and label in line_labels:
                end = m.end()
                if end < len(line) and line[end] == " ":
                    end += 1
                parts.append(line[last:m.start()])
                last = end
                continue
            line_targets.add(target)
            line_labels.add(label)
        parts.append(line[last:])
        line = "".join(parts)

        if line_targets:
            if (not _MD_LINK_FULL_RE.sub("", line).strip()
                    and line_targets <= seen
                    and line_labels <= seen_labels):
                continue
            seen |= line_targets
            seen_labels |= line_labels

        if section in _PREPASS_RESHAPE_SECTIONS:
            reshaped = _reshape_entry_title(line)
            if reshaped != line:
                m_next = (_PURE_LINK_LINE_RE.match(lines[i])
                          if i < len(lines) else None)
                if m_next:
                    link_str = (f" [{m_next.group(1).strip()}]"
                                f"({m_next.group(2).strip()})")
                    hm = _RESHAPED_HEAD_RE.match(reshaped)
                    if hm:
                        reshaped = (f"{reshaped[:hm.end()]}{link_str}"
                                    f"{reshaped[hm.end():]}")
                    else:
                        reshaped = f"{reshaped}{link_str}"
                    i += 1
            line = reshaped
        out.append(line)
    return "\n".join(out)
