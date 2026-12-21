"""Deterministic resume craft checks inspired by r3sume and engineering checklists.

Runs with zero LLM calls and zero network requests, returning calm advisory
hints covering phrasing, skill hygiene, metric coverage, tenure-aware page
length, emoji leakage, offline header link syntax, and basic text hygiene.
"""
from __future__ import annotations

from datetime import datetime
import re

from .bullet_impact import _quant_tokens
from .resume_parser import ResumeData, parse_markdown_resume

_MAX_HINTS = 20
_MAX_EXCERPT_CHARS = 120

_STOPWORDS = frozenset({
    "a", "an", "and", "are", "as", "at", "be", "by", "for", "from", "has",
    "have", "in", "into", "is", "it", "its", "of", "on", "or", "our", "that",
    "the", "their", "this", "to", "via", "we", "will", "with", "you", "your",
})

_CANONICAL_SKILLS: dict[str, str] = {
    "react.js": "React",
    "reactjs": "React",
    "golang": "Go",
    "postgres": "PostgreSQL",
    "nextjs": "Next.js",
    "node": "Node.js",
    "nodejs": "Node.js",
    "vue.js": "Vue",
    "vuejs": "Vue",
    "k8s": "Kubernetes",
    "js": "JavaScript",
    "ts": "TypeScript",
}

_FILLER_SKILLS: frozenset[str] = frozenset({
    "vs code",
    "vscode",
    "visual studio code",
    "jira",
    "ms office",
    "microsoft office",
    "sdlc",
    "oop",
    "agile",
    "scrum",
    "trello",
    "slack",
    "notion",
    "postman",
})

_FILLER_TRAITS: tuple[str, ...] = (
    "quick learner",
    "team player",
    "self-starter",
    "hardworking",
)

_TEMPLATE_SUMMARY_RE = re.compile(
    r"^\s*(?:(?:software|backend|frontend|full[- ]?stack|data|ml|ai|platform)\s+)?engineer\s+who\b",
    re.IGNORECASE,
)

_VAGUE_OUTCOME_RE = re.compile(
    r"\b(?:improved|optimized|enhanced|increased|boosted|reduced|decreased|"
    r"streamlined|accelerated)\s+(?:the\s+)?(?:performance|efficiency|"
    r"productivity|reliability|scalability|latency|throughput|quality|"
    r"workflow|process|speed|system|user experience)\b",
    re.IGNORECASE,
)

_MECHANISM_RE = re.compile(
    r"\b(?:by|via|using|through|with|from|after|reducing|cutting|replacing|"
    r"adding|caching|batching|migrating|indexing|automating|splitting)\b|"
    r"->|\u2192",
    re.IGNORECASE,
)

_EMOJI_RE = re.compile(r"[\U0001F300-\U0001FAFF\U00002600-\U000027BF\uFE0E\uFE0F]")
_WORD_RE = re.compile(r"[A-Za-z0-9][A-Za-z0-9+#.-]*")
_DOUBLED_WORD_RE = re.compile(r"\b([A-Za-z]{2,})\s+\1\b", re.IGNORECASE)
_MD_LINK_RE = re.compile(r"\[([^\]]*)\]\(([^)]*)\)")
_BARE_URL_RE = re.compile(r"https?://\S+", re.IGNORECASE)
_YEAR_RE = re.compile(r"\b(19[9]\d|20[0-3]\d)\b")
_PRESENT_RE = re.compile(r"\b(?:present|current|now)\b", re.IGNORECASE)
_LABEL_LINE_RE = re.compile(r"^\s*(?:\*\*([^*]+?)\*\*|([A-Za-z][A-Za-z &/-]{1,35}))\s*:\s*(.+)$")

_PLACEHOLDER_PATTERNS: tuple[str, ...] = (
    "example.com",
    "example.org",
    "example.net",
    "your-name",
    "yourusername",
    "your-username",
    "your-handle",
    "yourname",
    "placeholder",
)


def _trim_excerpt(text: str, limit: int = _MAX_EXCERPT_CHARS) -> str:
    cleaned = " ".join((text or "").split()).strip()
    if len(cleaned) <= limit:
        return cleaned
    return cleaned[: limit - 3].rstrip() + "..."


def _add_hint(
    hints: list[dict],
    seen: set[tuple[str, str]],
    category: str,
    label: str,
    detail: str,
    excerpt: str,
) -> None:
    if len(hints) >= _MAX_HINTS:
        return
    ex = _trim_excerpt(excerpt)
    key = (category, ex.lower())
    if key in seen:
        return
    seen.add(key)
    hints.append({
        "category": category,
        "label": label,
        "detail": detail,
        "excerpt": ex,
    })


def _norm_words(text: str) -> list[str]:
    out: list[str] = []
    for raw in _WORD_RE.findall((text or "").lower()):
        tok = raw.strip(".-")
        if tok:
            out.append(tok)
    return out


def _content_4grams(text: str) -> dict[tuple[str, ...], str]:
    words = _norm_words(text)
    grams: dict[tuple[str, ...], str] = {}
    for i in range(len(words) - 3):
        quad = tuple(words[i : i + 4])
        if sum(1 for w in quad if w in _STOPWORDS) >= 2:
            continue
        grams.setdefault(quad, " ".join(quad))
    return grams


def _term_in_text(term: str, haystack: str) -> bool:
    if not term or not haystack:
        return False
    escaped = re.escape(term.strip())
    return re.search(rf"(?<![A-Za-z0-9]){escaped}(?![A-Za-z0-9])", haystack, re.IGNORECASE) is not None


def _is_exp(title: str) -> bool:
    low = (title or "").lower()
    return any(k in low for k in ("experience", "employment", "work", "career", "history"))


def _is_project(title: str) -> bool:
    return "project" in (title or "").lower()


def _is_summary(title: str) -> bool:
    low = (title or "").lower()
    return any(k in low for k in ("summary", "profile", "objective", "about"))


def _is_skills(title: str) -> bool:
    low = (title or "").lower()
    return any(k in low for k in ("skill", "technolog", "stack", "competenc"))


def _split_skill_items(raw: str) -> list[str]:
    items: list[str] = []
    depth = 0
    buf: list[str] = []
    for ch in raw:
        if ch == "(":
            depth += 1
            buf.append(ch)
        elif ch == ")":
            depth = max(0, depth - 1)
            buf.append(ch)
        elif ch in ",;" and depth == 0:
            part = "".join(buf).strip().strip(".*`")
            if part:
                items.append(part)
            buf = []
        else:
            buf.append(ch)
    tail = "".join(buf).strip().strip(".*`")
    if tail:
        items.append(tail)
    return items


def _check_emojis(resume_md: str, hints: list[dict], seen: set[tuple[str, str]]) -> None:
    found: list[str] = []
    for match in _EMOJI_RE.finditer(resume_md):
        ch = match.group(0)
        if ch not in ("\ufe0e", "\ufe0f") and ch not in found:
            found.append(ch)
        if len(found) >= 6:
            break
    if found:
        _add_hint(
            hints,
            seen,
            "emoji",
            "Emoji found",
            "Remove emojis and pictographs from resume text so PDF and Word exports stay ATS-safe.",
            " ".join(found),
        )


def _header_lines(resume_md: str) -> list[str]:
    lines: list[str] = []
    for ln in (resume_md or "").splitlines():
        s = ln.strip()
        if s.startswith("## "):
            break
        if s and not s.startswith("# "):
            lines.append(s)
    return lines


def _check_header_links(resume_md: str, hints: list[dict], seen: set[tuple[str, str]]) -> None:
    for line in _header_lines(resume_md):
        parts = [p.strip() for p in re.split(r"\s*[\|\u2022\u00b7;]\s*", line) if p.strip()]
        for part in parts:
            m_md = _MD_LINK_RE.fullmatch(part)
            if m_md:
                label, target = m_md.group(1).strip(), m_md.group(2).strip()
                if not target:
                    _add_hint(
                        hints,
                        seen,
                        "header_link",
                        "Header link",
                        f"Link target is empty for '{label or 'link'}'. Add a working https:// or mailto: URL.",
                        part,
                    )
                    continue
                low_target = target.lower()
                if not low_target.startswith(("https://", "http://", "mailto:")) and "." not in low_target:
                    _add_hint(
                        hints,
                        seen,
                        "header_link",
                        "Header link",
                        "Header link uses an unsupported or incomplete URL format.",
                        part,
                    )
                    continue
                if any(p in low_target for p in _PLACEHOLDER_PATTERNS):
                    _add_hint(
                        hints,
                        seen,
                        "header_link",
                        "Header link",
                        "Replace placeholder contact URL with your real profile link.",
                        part,
                    )
                continue

            low = part.lower()
            if any(p in low for p in _PLACEHOLDER_PATTERNS):
                _add_hint(
                    hints,
                    seen,
                    "header_link",
                    "Header link",
                    "Replace placeholder contact link or domain with your real address.",
                    part,
                )
                continue

            if "@" in part and " " not in part:
                if part.count("@") != 1 or part.startswith("@") or part.endswith("@") or "." not in part.split("@", 1)[1]:
                    _add_hint(
                        hints,
                        seen,
                        "header_link",
                        "Header link",
                        "Email address looks malformed. Check for missing domain or extra '@' symbols.",
                        part,
                    )
                continue

            if low.startswith(("http://", "https://")):
                host = re.sub(r"^https?://", "", low).split("/", 1)[0].split("?", 1)[0]
                if "." not in host or " " in host:
                    _add_hint(
                        hints,
                        seen,
                        "header_link",
                        "Header link",
                        "Header URL looks incomplete. Include a full domain name.",
                        part,
                    )


def _check_page_length(
    data: ResumeData,
    *,
    target_pages: int,
    resume_pages: int,
    hints: list[dict],
    seen: set[tuple[str, str]],
) -> None:
    years: list[int] = []
    now_year = datetime.now().year
    for section in data.sections:
        if not _is_exp(section.title):
            continue
        for entry in section.entries:
            meta = " ".join((entry.header, entry.right, entry.sub, entry.sub_right))
            years.extend(int(y) for y in _YEAR_RE.findall(meta))
            if _PRESENT_RE.search(meta):
                years.append(now_year)
    if not years:
        return
    span = max(years) - min(years)
    if span < 10 and (resume_pages > 1 or target_pages > 1):
        _add_hint(
            hints,
            seen,
            "page_length",
            "Page length",
            f"Estimated Experience span is ~{span} years; aim for 1 page unless the role asks for a full CV.",
            f"{min(years)}-{max(years)} (~{span} years)",
        )
    elif span >= 10 and resume_pages > 1 and target_pages <= 1:
        _add_hint(
            hints,
            seen,
            "page_length",
            "Page length",
            f"Estimated Experience span is ~{span} years; switching target length to 2 pages gives senior roles room.",
            f"{min(years)}-{max(years)} (~{span} years)",
        )


def _check_metric_coverage(
    data: ResumeData,
    bullet_impact: list[dict] | None,
    hints: list[dict],
    seen: set[tuple[str, str]],
) -> None:
    exp_bullets: list[str] = []
    for section in data.sections:
        if _is_exp(section.title):
            for entry in section.entries:
                exp_bullets.extend(b for b in entry.items if b.strip())
    if len(exp_bullets) < 3:
        return

    if bullet_impact:
        exp_rows = [r for r in bullet_impact if _is_exp(str(r.get("section") or ""))]
        if len(exp_rows) >= 3:
            total = len(exp_rows)
            quantified = sum(1 for r in exp_rows if r.get("metrics"))
        else:
            total = len(exp_bullets)
            quantified = sum(1 for b in exp_bullets if _quant_tokens(b))
    else:
        total = len(exp_bullets)
        quantified = sum(1 for b in exp_bullets if _quant_tokens(b))

    pct = round((quantified / total) * 100)
    if quantified / total < 0.60:
        _add_hint(
            hints,
            seen,
            "metric_coverage",
            "Impact metrics",
            (
                f"{quantified}/{total} Experience bullets ({pct}%) include a measurable metric. "
                "Add real figures in Proof Vault or Step 2 notes where you have them."
            ),
            f"{quantified}/{total} bullets with metrics",
        )


def _check_jd_copy(
    data: ResumeData,
    *,
    job_text: str,
    source_resume: str,
    hints: list[dict],
    seen: set[tuple[str, str]],
) -> None:
    if not (job_text or "").strip():
        return
    jd_grams = _content_4grams(job_text)
    if not jd_grams:
        return
    source_grams = set(_content_4grams(source_resume).keys()) if source_resume else set()

    texts: list[str] = []
    for section in data.sections:
        if _is_summary(section.title):
            texts.extend(section.simple_lines)
        elif _is_exp(section.title) or _is_project(section.title):
            for entry in section.entries:
                texts.extend(entry.items)
    for line in texts:
        for quad, phrase in _content_4grams(line).items():
            if quad in jd_grams and quad not in source_grams:
                _add_hint(
                    hints,
                    seen,
                    "jd_copy",
                    "JD wording",
                    "This 4-word phrase matches the job description verbatim. Reword it in your own plain voice.",
                    phrase,
                )


def _check_vague_outcomes(data: ResumeData, hints: list[dict], seen: set[tuple[str, str]]) -> None:
    for section in data.sections:
        if not (_is_exp(section.title) or _is_project(section.title)):
            continue
        for entry in section.entries:
            for bullet in entry.items:
                if _VAGUE_OUTCOME_RE.search(bullet) and not _quant_tokens(bullet) and not _MECHANISM_RE.search(bullet):
                    _add_hint(
                        hints,
                        seen,
                        "vague_outcome",
                        "Vague outcome",
                        "State a real metric or how you achieved this outcome instead of a general claim.",
                        bullet,
                    )


def _check_filler_traits(data: ResumeData, hints: list[dict], seen: set[tuple[str, str]]) -> None:
    for section in data.sections:
        is_sum = _is_summary(section.title)
        lines = list(section.simple_lines)
        for entry in section.entries:
            lines.extend(entry.items)
        for line in lines:
            if is_sum and _TEMPLATE_SUMMARY_RE.match(line):
                _add_hint(
                    hints,
                    seen,
                    "filler_trait",
                    "Generic phrasing",
                    "Open your summary with your concrete specialty, years, or shipped domain instead of 'Engineer who...'.",
                    line,
                )
            for trait in _FILLER_TRAITS:
                if _term_in_text(trait, line):
                    _add_hint(
                        hints,
                        seen,
                        "filler_trait",
                        "Generic phrasing",
                        f"Replace '{trait}' with a concrete example from your work.",
                        trait,
                    )


def _check_skills(
    data: ResumeData,
    *,
    job_text: str,
    hints: list[dict],
    seen: set[tuple[str, str]],
) -> None:
    evidence_parts: list[str] = []
    for section in data.sections:
        if _is_skills(section.title):
            continue
        evidence_parts.extend(section.simple_lines)
        for entry in section.entries:
            evidence_parts.extend((entry.header, entry.right, entry.sub, entry.sub_right))
            evidence_parts.extend(entry.items)
    evidence_text = "\n".join(p for p in evidence_parts if p)

    for section in data.sections:
        if not _is_skills(section.title):
            continue
        raw_lines = list(section.simple_lines)
        for entry in section.entries:
            if entry.header:
                raw_lines.append(entry.header)
            raw_lines.extend(entry.items)
        for line in raw_lines:
            cleaned = line.lstrip("-*+\u2022 ").strip()
            m_lbl = _LABEL_LINE_RE.match(cleaned)
            if m_lbl:
                row_label = (m_lbl.group(1) or m_lbl.group(2) or "").strip()
                row_val = m_lbl.group(3).strip()
            else:
                row_label, row_val = "", cleaned
            low_label = row_label.lower()
            if any(k in low_label for k in ("spoken", "human", "natural")):
                continue
            items = _split_skill_items(row_val)
            if not items:
                continue

            if re.search(r"\blanguages?\b", low_label) and len(items) > 6:
                _add_hint(
                    hints,
                    seen,
                    "language_count",
                    "Language count",
                    (
                        f"You listed {len(items)} programming languages. Trim to your strongest ones "
                        "or group them into Proficient and Experience tiers if helpful."
                    ),
                    ", ".join(items[:8]),
                )

            for item in items:
                norm = item.lower().strip()
                if not norm:
                    continue
                canonical = _CANONICAL_SKILLS.get(norm)
                if canonical and canonical != item:
                    _add_hint(
                        hints,
                        seen,
                        "canonical_skill",
                        "Skill naming",
                        f"Use canonical name '{canonical}' instead of '{item}'.",
                        f"{item} -> {canonical}",
                    )
                    continue
                if norm in _FILLER_SKILLS:
                    if not _term_in_text(item, job_text):
                        _add_hint(
                            hints,
                            seen,
                            "filler_skill",
                            "Filler skill",
                            f"'{item}' is rarely needed on an engineering resume unless the job posting requests it.",
                            item,
                        )
                    continue
                in_evidence = _term_in_text(item, evidence_text) or (
                    bool(canonical) and _term_in_text(canonical, evidence_text)
                )
                in_jd = _term_in_text(item, job_text) or (
                    bool(canonical) and _term_in_text(canonical, job_text)
                )
                if not in_evidence and not in_jd:
                    _add_hint(
                        hints,
                        seen,
                        "unmirrored_skill",
                        "Unlisted in bullets",
                        f"'{item}' does not appear in your bullets or target job description. Remove it or show where you used it.",
                        item,
                    )


def _check_hygiene(resume_md: str, hints: list[dict], seen: set[tuple[str, str]]) -> None:
    past_header = False
    for raw_line in (resume_md or "").splitlines():
        s = raw_line.strip()
        if s.startswith("## "):
            past_header = True
            continue
        if not s or s.startswith("# "):
            continue
        no_md = _MD_LINK_RE.sub(r"\1", s)
        no_urls = _BARE_URL_RE.sub("", no_md)
        m_dup = _DOUBLED_WORD_RE.search(no_urls)
        if m_dup:
            _add_hint(
                hints,
                seen,
                "hygiene",
                "Text hygiene",
                f"Possible doubled word: '{m_dup.group(0)}'.",
                m_dup.group(0),
            )
        if past_header:
            if no_urls.count("(") != no_urls.count(")"):
                _add_hint(
                    hints,
                    seen,
                    "hygiene",
                    "Text hygiene",
                    "Unbalanced parentheses on this line.",
                    s,
                )
            elif no_urls.count("[") != no_urls.count("]"):
                _add_hint(
                    hints,
                    seen,
                    "hygiene",
                    "Text hygiene",
                    "Unbalanced brackets on this line.",
                    s,
                )


def lint_resume(
    resume_md: str,
    *,
    job_text: str = "",
    source_resume: str = "",
    bullet_impact: list[dict] | None = None,
    target_pages: int = 1,
    resume_pages: int = 0,
) -> list[dict]:
    """Audit a markdown resume and return calm, advisory craft hint rows."""
    text = (resume_md or "").strip()
    if not text:
        return []
    data = parse_markdown_resume(text)
    hints: list[dict] = []
    seen: set[tuple[str, str]] = set()

    _check_emojis(text, hints, seen)
    _check_header_links(text, hints, seen)
    _check_page_length(
        data,
        target_pages=int(target_pages or 1),
        resume_pages=int(resume_pages or 0),
        hints=hints,
        seen=seen,
    )
    _check_metric_coverage(data, bullet_impact, hints, seen)
    _check_jd_copy(data, job_text=job_text, source_resume=source_resume, hints=hints, seen=seen)
    _check_vague_outcomes(data, hints, seen)
    _check_filler_traits(data, hints, seen)
    _check_skills(data, job_text=job_text, hints=hints, seen=seen)
    _check_hygiene(text, hints, seen)

    return hints[:_MAX_HINTS]
