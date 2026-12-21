"""Shared leaf utility functions: logging, truncation, code fences, typography, and accumulation."""
import logging
import re
import unicodedata
from typing import Optional

logger = logging.getLogger(__name__)


def _safe_print(msg: str):
    """Log via the standard logger (handles encoding, redirectable to files)."""
    logger.info(msg)


def _safe_truncate(text: str, max_chars: int, label: str = "text") -> str:
    """Truncate text at the nearest word boundary."""
    if len(text) > max_chars:
        truncated = text[:max_chars]
        last_space = truncated.rfind(' ')
        if last_space > max_chars * 0.8:
            truncated = truncated[:last_space]
        _safe_print(f"   [Warning] {label} truncated from {len(text)} to {len(truncated)} characters.")
        return truncated
    return text


def _strip_code_fences(text: str) -> str:
    """Strip wrapping markdown code fences that LLMs often add."""
    s = (text or "").strip()
    while s.startswith("```"):
        first_newline = s.find("\n")
        if first_newline == -1:
            return ""
        s = s[first_newline + 1:]
        if s.endswith("```"):
            last_fence = s.rfind("```")
            s = s[:last_fence].rstrip()
        s = s.strip()
    return s


_MARKDOWN_LINK_RE = re.compile(r'\[([^\]]*)\]\([^)]*\)')
_MARKDOWN_IMAGE_RE = re.compile(r'!\[([^\]]*)\]\([^)]*\)')
_MARKDOWN_HEADING_RE = re.compile(r'^#{1,6}\s*')
_MARKDOWN_BOLD_RE = re.compile(r'\*\*(.+?)\*\*')
_MARKDOWN_ITALIC_RE = re.compile(r'(?<!\*)\*(?!\*)(.+?)(?<!\*)\*(?!\*)')
_MARKDOWN_BULLET_RE = re.compile(r'^[-*+]\s+')


def _strip_markdown_for_review(text: str) -> str:
    """Flatten markdown to the plain text the RENDERED document shows."""
    if not text:
        return ""
    lines_out: list[str] = []
    for line in text.splitlines():
        line = line.strip()
        if not line:
            lines_out.append("")
            continue
        line = _MARKDOWN_IMAGE_RE.sub(r'\1', line)
        line = _MARKDOWN_LINK_RE.sub(r'\1', line)
        heading_m = _MARKDOWN_HEADING_RE.match(line)
        if heading_m:
            is_section_h2 = heading_m.group(0).lstrip().startswith("##")
            line = _MARKDOWN_HEADING_RE.sub('', line).strip()
            line = line.replace('`', '')
            line = _MARKDOWN_BOLD_RE.sub(r'\1', line)
            line = _MARKDOWN_ITALIC_RE.sub(r'\1', line)
            if line:
                lines_out.append(line.upper() if is_section_h2 else line)
            continue
        line = line.replace('`', '')
        line = _MARKDOWN_BOLD_RE.sub(r'\1', line)
        line = _MARKDOWN_ITALIC_RE.sub(r'\1', line)
        line = _MARKDOWN_BULLET_RE.sub('\u2022 ', line)
        lines_out.append(line)
    flat = "\n".join(lines_out)
    flat = re.sub(r'\n{3,}', '\n\n', flat)
    return flat.strip()


# Explicit Unicode-to-ASCII mapping for clean PDF and LaTeX output
_UNICODE_REPLACEMENTS = {
    '\u2705': '[Y]', '\u274c': '[N]', '\U0001f7e2': '[+]', '\U0001f7e1': '[~]', '\U0001f534': '[-]',
    '\U0001f4c4': '', '\U0001f4ca': '', '\U0001f4cb': '', '\U0001f4ce': '', '\U0001f4dd': '',
    '\U0001f4e5': '', '\U0001f3a4': '', '\u2709\ufe0f': '', '\U0001f50d': '', '\U0001f4a1': '',
    '\u23f3': '', '\u2764\ufe0f': '', '\u2764': '',
    '\u2010': '-', '\u2011': '-', '\u2012': '-',
    '\u2013': '-', '\u2014': '--',
    '\u2015': '--', '\u2212': '-',
    '\u2043': '-', '\uFE58': '-', '\uFE63': '-',
    '\uFF0D': '-',
    '\u2192': '->', '\u2190': '<-', '\u2022': '-',
    '\u2023': '>', '\u25B6': '>',
    '\u2794': '->', '\u279C': '->', '\u21D2': '=>', '\u2194': '<->',
    '\u2502': '|', '\u2500': '-',
    '\u25CF': '*', '\u25CB': 'o', '\u25AA': '*',
    '\u2026': '...',
    '\u2018': "'", '\u2019': "'",
    '\u201c': '"', '\u201d': '"',
    '\u00AB': '"', '\u00BB': '"',
    '\u00bf': '->',
    '\u00a1': '!',
    '\u00b1': '+/-',
    '\u00d7': 'x',
    '\u00f7': '/',
    '\u00f9': 'u', '\u00fa': 'u', '\u00fb': 'u', '\u00fc': 'u',
    '\u202f': ' ', '\xa0': ' ', '\u2009': ' ', '\u200a': ' ', '\u2003': ' ',
    '\u200b': '', '\u200c': '', '\u200d': '',
    '\ufeff': '',
    '\ufe0f': '', '\ufe0e': '',
}


def _force_ascii(text: str) -> str:
    """Force text to pure ASCII by applying replacements and NFD decomposition."""
    if not text:
        return ""
    for unicode_char, replacement in _UNICODE_REPLACEMENTS.items():
        text = text.replace(unicode_char, replacement)
    cleaned = []
    for ch in text:
        if ord(ch) < 128:
            cleaned.append(ch)
        else:
            decomposed = unicodedata.normalize('NFD', ch)
            ascii_parts = [c for c in decomposed if ord(c) < 128]
            if ascii_parts:
                cleaned.extend(ascii_parts)
    return ''.join(cleaned)


def _strip_emoji_for_pdf(text: str) -> str:
    """Alias for _force_ascii for backward compatibility."""
    return _force_ascii(text)


def _strip_emoji_from_html(html: str) -> str:
    """Clean non-ASCII from HTML output after markdown conversion."""
    html_entity_map = {
        '&ndash;': '-', '&mdash;': '--', '&lsquo;': "'", '&rsquo;': "'",
        '&ldquo;': '"', '&rdquo;': '"', '&bull;': '-', '&hellip;': '...',
        '&nbsp;': ' ', '&trade;': '(TM)', '&copy;': '(c)', '&reg;': '(R)',
        '&laquo;': '"', '&raquo;': '"', '&minus;': '-',
    }
    for entity, replacement in html_entity_map.items():
        html = html.replace(entity, replacement)
    result = []
    in_tag = False
    for ch in html:
        if ch == '<':
            in_tag = True
            result.append(ch)
        elif ch == '>':
            in_tag = False
            result.append(ch)
        elif in_tag:
            result.append(ch)
        elif ord(ch) < 128:
            result.append(ch)
        else:
            decomposed = unicodedata.normalize('NFD', ch)
            ascii_parts = [c for c in decomposed if ord(c) < 128]
            if ascii_parts:
                result.extend(ascii_parts)
    return ''.join(result)


_NBSP_CLASS = "\u00a0\u2007\u202f"
_HYPHEN_CLASS = "\u2010\u2011\u2012\u2013\u2212\ufe63\uff0d"
_DIGIT_EM_DASH_RE = re.compile(r"(?<=\d)[ \t]*[\u2014\u2015][ \t]*(?=\d)")
_PROSE_EM_DASH_RE = re.compile(r"[ \t]*[\u2014\u2015][ \t]*")
_RESUME_EMOJI_RE = re.compile(r"[\U0001F300-\U0001FAFF\U00002600-\U000027BF\uFE0E\uFE0F]+")


def normalize_resume_typography(text: str) -> str:
    """Normalizes exotic spaces (U+00A0/U+202F), non-breaking hyphens (U+2011),
    en dashes (U+2013), em dashes (U+2014), and strips emojis/pictographs."""
    if not text:
        return text
    t = text.replace("\r\n", "\n").replace("\r", "\n")
    t = _RESUME_EMOJI_RE.sub("", t)
    for ch in _NBSP_CLASS:
        t = t.replace(ch, " ")
    for ch in _HYPHEN_CLASS:
        t = t.replace(ch, "-")
    t = _DIGIT_EM_DASH_RE.sub("-", t)
    t = _PROSE_EM_DASH_RE.sub(" - ", t)
    t = re.sub(r"(?m)^ - ", "- ", t)
    t = re.sub(r"(?m) - $", " -", t)
    t = "\n".join(re.sub(r"(?<=\S)[ \t]{2,}(?=\S)", " ", line) for line in t.split("\n"))
    return t


def _tame_unicode_bullets(text: str) -> str:
    """Normalizes exotic whitespace/hyphens and per-line trailing spaces in
    LLM-produced bullet text so every downstream parser sees plain bytes."""
    if not text:
        return text
    t = normalize_resume_typography(text)
    t = "\n".join(line.rstrip() for line in t.split("\n"))
    t = re.sub(r"(?<=\d)\s+(?=%)", "", t)
    return t


def accumulate_unique(existing: Optional[list], added: Optional[list]) -> list:
    """Order-preserving accumulation of state list values across passes."""
    out = list(existing or [])
    for item in (added or []):
        if item and item not in out:
            out.append(item)
    return out
