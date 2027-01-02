"""Primary pure-Python ATS-safe DOCX resume renderer using python-docx.

Renders structured ``ResumeData`` into a zero-table, zero-text-box Word
document with zero external system dependencies. All ``python-docx`` imports
are deferred inside functions so importing this module or
``agent.document_export`` stays fast and lazy.
"""
from __future__ import annotations

from dataclasses import dataclass
import logging
import re
import shutil
import tempfile
from pathlib import Path
from typing import Optional

from .resume_parser import (
    BOLD_LABEL_RE,
    DATE_RANGE_RE,
    Entry,
    MD_LINK_RE,
    ResumeData,
    Section,
    clean_field,
    display_url_text,
    extract_project_links_and_title,
    strip_inline,
    trim_separators,
)

logger = logging.getLogger(__name__)


@dataclass(frozen=True)
class _DocxStyle:
    font: str
    ink: str
    name_color: str
    accent: str
    link: str
    rule: str
    name_small_caps: bool


_TEMPLATE_STYLES: dict[str, _DocxStyle] = {
    "jake": _DocxStyle(
        font="Cambria",
        ink="111111",
        name_color="111111",
        accent="222222",
        link="1A4B7C",
        rule="222222",
        name_small_caps=True,
    ),
    "r3sume-classic": _DocxStyle(
        font="Georgia",
        ink="111111",
        name_color="111111",
        accent="222222",
        link="1A4B7C",
        rule="222222",
        name_small_caps=False,
    ),
    "r3sume-modern": _DocxStyle(
        font="Calibri",
        ink="1F1F1F",
        name_color="003366",
        accent="003366",
        link="003366",
        rule="003366",
        name_small_caps=False,
    ),
}


def _resolve_style(latex_template: str | None) -> _DocxStyle:
    key = (latex_template or "").strip().lower()
    return _TEMPLATE_STYLES.get(key, _TEMPLATE_STYLES["jake"])


_XML_ILLEGAL_RE = re.compile(r"[\x00-\x08\x0b\x0c\x0e-\x1f\x7f]")
_CTRL_CHAR_RE = re.compile(r"[\x00-\x1f\x7f]")
_CONTACT_SPLIT_RE = re.compile(r"\s*(?:[\|•·;]|\s+-\s+)\s*")
_BARE_URL_RE = re.compile(r"https?://\S+")
_LIST_MARKER_RE = re.compile(r"^\s*[-*•]\s+")
_DOMAIN_RE = re.compile(r"\.(?:io|dev|ai|app|me|tech|com|org|co|net)(?:/|$)", re.I)
_PLAIN_LABEL_RE = re.compile(r"^(.*?):\s*(.*)$")
_EMAIL_RE = re.compile(r"^[^@\s/:]+@[^@\s/:]+\.[^@\s/:]+$")
_HOST_PORT_RE = re.compile(
    r"^(?:localhost|(?:[a-z0-9-]+\.)+[a-z0-9-]+):\d{1,5}(?:/|\?|#|$)", re.I
)
_NON_ALLOWED_SCHEME_RE = re.compile(
    r"^(?:javascript|data|file|vbscript|blob|about|tel|sms):", re.I
)
_INLINE_TOKEN_RE = re.compile(
    r"(?P<link>\[(?P<link_label>[^\]]+)\]\((?P<link_url>(?:[^()]|\([^()]*\))+)\))"
    r"|(?P<bold_italic>\*\*\*(?P<bold_italic_text>.+?)\*\*\*)"
    r"|(?P<bold>\*\*(?P<bold_text>.+?)\*\*)"
    r"|(?P<italic>(?<!\*)\*(?!\*)(?P<italic_text>.+?)(?<!\*)\*(?!\*))"
    r"|(?P<code>`(?P<code_text>[^`]+)`)"
    r"|(?P<url>https?://[^\s<>]+)"
)
_ROLE_KW = (
    "engineer", "developer", "trainee", "intern", "specialist", "manager",
    "lead", "analyst", "scientist", "consultant", "architect", "officer",
    "assistant", "director", "associate", "fellow", "head", "coordinator",
    "researcher", "instructor", "designer", "administrator", "technician",
)


def _xml_safe(text: str) -> str:
    """Strip XML 1.0 illegal control characters before passing text to lxml."""
    return _XML_ILLEGAL_RE.sub("", text or "")


def _strip_url_trail(url: str) -> tuple[str, str]:
    """Split trailing prose punctuation and unbalanced closing parens off a URL."""
    end = len(url)
    while end > 0:
        ch = url[end - 1]
        if ch in ".,;" or (ch == ")" and url[:end].count(")") > url[:end].count("(")):
            end -= 1
            continue
        break
    return url[:end], url[end:]


def _clean_href(raw_url: str) -> Optional[str]:
    """Allow only http(s) and mailto URLs; reject unsafe or non-allowlisted schemes."""
    if not raw_url or _CTRL_CHAR_RE.search(raw_url):
        return None
    url = raw_url.strip().lstrip("<").rstrip(">").strip()
    if not url or " " in url:
        return None
    url, _ = _strip_url_trail(url)
    if not url or url.startswith("//"):
        return None
    low = url.lower()
    if low.startswith(("http://", "https://")):
        rest = url.split("://", 1)[1]
        host = rest.split("/", 1)[0].split("?", 1)[0].split("#", 1)[0]
        return url if host and not host.startswith(".") else None
    if low.startswith("mailto:"):
        return url if _EMAIL_RE.match(url[7:]) else None
    prefix = low.split("/", 1)[0]
    if "://" in low or _NON_ALLOWED_SCHEME_RE.match(prefix):
        return None
    if ":" in prefix and not _HOST_PORT_RE.match(low):
        return None
    if _EMAIL_RE.match(url):
        return f"mailto:{url}"
    return f"https://{url}"


def _style_run(
    run,
    style: _DocxStyle,
    *,
    size_pt: float,
    bold: bool = False,
    italic: bool = False,
    color_hex: Optional[str] = None,
    small_caps: bool = False,
) -> None:
    from docx.shared import Pt, RGBColor

    run.font.name = style.font
    run.font.size = Pt(size_pt)
    run.bold = bold
    run.italic = italic
    run.font.color.rgb = RGBColor.from_string(color_hex or style.ink)
    if small_caps:
        run.font.small_caps = True


def _add_styled_run(
    paragraph,
    text: str,
    style: _DocxStyle,
    *,
    size_pt: float,
    bold: bool = False,
    italic: bool = False,
    color_hex: Optional[str] = None,
    small_caps: bool = False,
) -> None:
    safe = _xml_safe(text)
    if not safe:
        return
    run = paragraph.add_run(safe)
    _style_run(
        run,
        style,
        size_pt=size_pt,
        bold=bold,
        italic=italic,
        color_hex=color_hex,
        small_caps=small_caps,
    )


def _add_hyperlink(
    paragraph,
    text: str,
    url: str,
    style: _DocxStyle,
    *,
    size_pt: float,
    bold: bool = False,
    italic: bool = False,
) -> None:
    """Insert a schema-ordered Word ``<w:hyperlink>`` preserving clickable URLs."""
    from docx.opc.constants import RELATIONSHIP_TYPE as RT
    from docx.oxml import OxmlElement
    from docx.oxml.ns import qn

    clean_url = _clean_href(url)
    display = _xml_safe(text)
    if not display:
        return
    if not clean_url:
        _add_styled_run(paragraph, display, style, size_pt=size_pt, bold=bold, italic=italic)
        return

    r_id = paragraph.part.relate_to(clean_url, RT.HYPERLINK, is_external=True)
    hyperlink = OxmlElement("w:hyperlink")
    hyperlink.set(qn("r:id"), r_id)

    # ECMA-376 CT_RPr order: rFonts -> b -> i -> color -> sz -> szCs -> u.
    r_el = OxmlElement("w:r")
    r_pr = OxmlElement("w:rPr")
    r_fonts = OxmlElement("w:rFonts")
    for attr in ("w:ascii", "w:hAnsi", "w:cs"):
        r_fonts.set(qn(attr), style.font)
    r_pr.append(r_fonts)
    if bold:
        r_pr.append(OxmlElement("w:b"))
    if italic:
        r_pr.append(OxmlElement("w:i"))
    color_el = OxmlElement("w:color")
    color_el.set(qn("w:val"), style.link)
    r_pr.append(color_el)
    half_pts = str(int(round(size_pt * 2)))
    for tag in ("w:sz", "w:szCs"):
        sz_el = OxmlElement(tag)
        sz_el.set(qn("w:val"), half_pts)
        r_pr.append(sz_el)
    u_el = OxmlElement("w:u")
    u_el.set(qn("w:val"), "single")
    r_pr.append(u_el)
    r_el.append(r_pr)

    t_el = OxmlElement("w:t")
    t_el.set(qn("xml:space"), "preserve")
    t_el.text = display
    r_el.append(t_el)
    hyperlink.append(r_el)
    paragraph._p.append(hyperlink)


def _append_inline_runs(
    paragraph,
    text: str,
    style: _DocxStyle,
    *,
    size_pt: float = 9.5,
    bold: bool = False,
    italic: bool = False,
) -> None:
    """Append markdown inline text as real Word runs and clickable hyperlinks."""
    if not text:
        return
    pos = 0
    for match in _INLINE_TOKEN_RE.finditer(text):
        if match.start() > pos:
            _add_styled_run(
                paragraph,
                text[pos:match.start()],
                style,
                size_pt=size_pt,
                bold=bold,
                italic=italic,
            )
        if match.group("link"):
            _add_hyperlink(
                paragraph,
                display_url_text(match.group("link_label")),
                match.group("link_url"),
                style,
                size_pt=size_pt,
                bold=bold,
                italic=italic,
            )
        elif match.group("bold_italic"):
            _append_inline_runs(
                paragraph,
                match.group("bold_italic_text"),
                style,
                size_pt=size_pt,
                bold=True,
                italic=True,
            )
        elif match.group("bold"):
            _append_inline_runs(
                paragraph,
                match.group("bold_text"),
                style,
                size_pt=size_pt,
                bold=True,
                italic=italic,
            )
        elif match.group("italic"):
            _append_inline_runs(
                paragraph,
                match.group("italic_text"),
                style,
                size_pt=size_pt,
                bold=bold,
                italic=True,
            )
        elif match.group("code"):
            _add_styled_run(
                paragraph,
                match.group("code_text"),
                style,
                size_pt=size_pt,
                bold=bold,
                italic=italic,
            )
        elif match.group("url"):
            stripped, trail = _strip_url_trail(match.group("url"))
            _add_hyperlink(
                paragraph,
                display_url_text(stripped),
                stripped,
                style,
                size_pt=size_pt,
                bold=bold,
                italic=italic,
            )
            if trail:
                _add_styled_run(paragraph, trail, style, size_pt=size_pt, bold=bold, italic=italic)
        pos = match.end()
    if pos < len(text):
        _add_styled_run(paragraph, text[pos:], style, size_pt=size_pt, bold=bold, italic=italic)


def _strip_md_and_urls(raw: str) -> str:
    cleaned = MD_LINK_RE.sub("", raw or "")
    cleaned = _BARE_URL_RE.sub("", cleaned)
    return trim_separators(cleaned)


_PPR_PBDR_SUCCESSORS = (
    "w:shd", "w:tabs", "w:suppressAutoHyphens", "w:kinsoku", "w:wordWrap",
    "w:overflowPunct", "w:topLinePunct", "w:autoSpaceDE", "w:autoSpaceDN",
    "w:bidi", "w:adjustRightInd", "w:snapToGrid", "w:spacing", "w:ind",
    "w:contextualSpacing", "w:mirrorIndents", "w:suppressOverlap", "w:jc",
    "w:textDirection", "w:textAlignment", "w:textboxTightWrap", "w:outlineLvl",
    "w:divId", "w:cnfStyle", "w:rPr", "w:sectPr", "w:pPrChange",
)


def _set_bottom_border(paragraph, style: _DocxStyle) -> None:
    from docx.oxml import OxmlElement
    from docx.oxml.ns import qn

    p_pr = paragraph._p.get_or_add_pPr()
    p_bdr = OxmlElement("w:pBdr")
    bottom = OxmlElement("w:bottom")
    bottom.set(qn("w:val"), "single")
    bottom.set(qn("w:sz"), "6")
    bottom.set(qn("w:space"), "2")
    bottom.set(qn("w:color"), style.rule)
    p_bdr.append(bottom)
    p_pr.insert_element_before(p_bdr, *_PPR_PBDR_SUCCESSORS)


def _style_bullet(paragraph) -> None:
    from docx.shared import Inches, Pt

    pf = paragraph.paragraph_format
    pf.left_indent = Inches(0.24)
    pf.first_line_indent = Inches(-0.14)
    pf.space_before = Pt(0)
    pf.space_after = Pt(1.2)
    pf.line_spacing = 1.08


def _new_tab_row(
    doc,
    content_width,
    *,
    has_right: bool,
    space_before: float,
    space_after: float,
    keep_with_next: bool,
):
    from docx.enum.text import WD_TAB_ALIGNMENT
    from docx.shared import Pt

    p = doc.add_paragraph()
    pf = p.paragraph_format
    pf.space_before = Pt(space_before)
    pf.space_after = Pt(space_after)
    pf.line_spacing = 1.08
    pf.keep_with_next = keep_with_next
    if has_right:
        pf.tab_stops.add_tab_stop(content_width, WD_TAB_ALIGNMENT.RIGHT)
    return p


def _render_contact(doc, data: ResumeData, style: _DocxStyle) -> None:
    from docx.enum.text import WD_ALIGN_PARAGRAPH
    from docx.shared import Pt

    name = _xml_safe(data.contact.name).strip()
    details = _xml_safe(data.contact.details).strip()
    if not name and not details:
        name = "Candidate"
    if name:
        p = doc.add_paragraph()
        p.alignment = WD_ALIGN_PARAGRAPH.CENTER
        p.paragraph_format.space_before = Pt(0)
        p.paragraph_format.space_after = Pt(1.5)
        _add_styled_run(
            p,
            name,
            style,
            size_pt=20.0,
            bold=True,
            color_hex=style.name_color,
            small_caps=style.name_small_caps,
        )

    title = _xml_safe(getattr(data.contact, "title", "")).strip()
    if title:
        p = doc.add_paragraph()
        p.alignment = WD_ALIGN_PARAGRAPH.CENTER
        p.paragraph_format.space_before = Pt(0)
        p.paragraph_format.space_after = Pt(1.5)
        _add_styled_run(p, title, style, size_pt=10.5, italic=True)

    if not details:
        return
    parts = [part.strip() for part in _CONTACT_SPLIT_RE.split(details) if part.strip()]
    if not parts:
        return
    p = doc.add_paragraph()
    p.alignment = WD_ALIGN_PARAGRAPH.CENTER
    p.paragraph_format.space_before = Pt(0)
    p.paragraph_format.space_after = Pt(4.0)
    for idx, part in enumerate(parts):
        if idx > 0:
            _add_styled_run(p, " | ", style, size_pt=9.0)
        m_md = MD_LINK_RE.fullmatch(part)
        email_cand = part.lstrip("<").rstrip(">").strip()
        if m_md:
            _add_hyperlink(p, display_url_text(m_md.group(1)), m_md.group(2), style, size_pt=9.0)
        elif _EMAIL_RE.match(email_cand):
            _add_hyperlink(p, email_cand, f"mailto:{email_cand}", style, size_pt=9.0)
        elif (
            "linkedin.com" in part.lower()
            or "github.com" in part.lower()
            or re.match(r"^(?:https?://|www\.)", part, re.I)
            or _DOMAIN_RE.search(part)
        ):
            _add_hyperlink(p, display_url_text(part), part, style, size_pt=9.0)
        else:
            _add_styled_run(p, part, style, size_pt=9.0)


def _render_entry(doc, entry: Entry, title_lower: str, content_width, style: _DocxStyle) -> None:
    is_project = "project" in title_lower
    is_exp = any(k in title_lower for k in ("experience", "employment", "work", "history", "career"))
    is_edu = any(k in title_lower for k in ("education", "academic", "university", "college", "school"))
    cleaned_items = [
        cleaned
        for item in entry.items
        if (cleaned := _LIST_MARKER_RE.sub("", _xml_safe(item)).strip())
    ]
    has_bullets = bool(cleaned_items)

    if is_project:
        if DATE_RANGE_RE.search(entry.right) and not entry.sub_right:
            date_field = entry.right
            tech_raw = entry.sub
        else:
            date_field = entry.sub_right or (
                clean_field(entry.right) if DATE_RANGE_RE.search(entry.right) else ""
            )
            tech_raw = entry.right if not DATE_RANGE_RE.search(entry.right) else entry.sub
        m_glue = re.match(r"^(.*\d{4})\s*\|\s*(\S.*)$", date_field or "")
        if m_glue:
            date_field = m_glue.group(1).strip()
            if not tech_raw:
                tech_raw = m_glue.group(2).strip()
        other_fields = [f for f in (entry.right, entry.sub) if f and f != date_field]
        clean_title, links = extract_project_links_and_title(
            raw_title=entry.header, other_fields=other_fields, bullet_links=entry.links
        )
        clean_tech = _strip_md_and_urls(tech_raw)
        # Keep tech stack on 4-field headers when entry.right held only links.
        if not clean_tech and entry.sub and entry.sub != date_field:
            clean_tech = _strip_md_and_urls(entry.sub)
        date_text = strip_inline(date_field)
        p = _new_tab_row(
            doc, content_width, has_right=bool(date_text),
            space_before=3.5, space_after=1.0, keep_with_next=has_bullets,
        )
        wrote_left = False
        if clean_title:
            _append_inline_runs(p, clean_title, style, size_pt=9.5, bold=True)
            wrote_left = True
        for lbl, url in links:
            if wrote_left:
                _add_styled_run(p, " | ", style, size_pt=9.5)
            _add_hyperlink(p, display_url_text(lbl), url, style, size_pt=9.5)
            wrote_left = True
        if clean_tech:
            if wrote_left:
                _add_styled_run(p, " | ", style, size_pt=9.5)
            _append_inline_runs(p, clean_tech, style, size_pt=9.5, italic=True)
        if date_text:
            _add_styled_run(p, f"\t{date_text}", style, size_pt=9.0)
    elif is_exp:
        role = entry.header
        company = entry.sub or entry.right
        location = entry.right if entry.sub else ""
        date = entry.sub_right
        if (
            entry.sub
            and any(k in entry.sub.lower() for k in _ROLE_KW)
            and not any(k in entry.header.lower() for k in _ROLE_KW)
        ):
            role, company, location = entry.sub, entry.header, entry.right
        loc_text = strip_inline(location)
        date_text = strip_inline(date)
        p = _new_tab_row(
            doc, content_width, has_right=bool(date_text),
            space_before=3.5, space_after=1.0, keep_with_next=has_bullets,
        )
        _append_inline_runs(p, role, style, size_pt=9.5, bold=True)
        if company:
            _add_styled_run(p, " | ", style, size_pt=9.5)
            _append_inline_runs(p, company, style, size_pt=9.5, italic=True)
            if loc_text:
                _add_styled_run(p, f" ({loc_text})", style, size_pt=9.0)
        if date_text:
            _add_styled_run(p, f"\t{date_text}", style, size_pt=9.0)
    else:
        has_row2 = bool(entry.sub or entry.sub_right)
        p1 = _new_tab_row(
            doc, content_width, has_right=bool(entry.right),
            space_before=3.0, space_after=0.5, keep_with_next=(has_row2 or has_bullets),
        )
        _append_inline_runs(p1, entry.header, style, size_pt=9.5, bold=True)
        if entry.right:
            _add_styled_run(p1, f"\t{strip_inline(entry.right)}", style, size_pt=9.0)
        if has_row2:
            p2 = _new_tab_row(
                doc, content_width, has_right=bool(entry.sub_right),
                space_before=0.0, space_after=1.0, keep_with_next=has_bullets,
            )
            _append_inline_runs(p2, entry.sub, style, size_pt=9.5, italic=is_edu)
            if entry.sub_right:
                _add_styled_run(p2, f"\t{strip_inline(entry.sub_right)}", style, size_pt=9.0)

    for item in cleaned_items:
        bp = doc.add_paragraph(style="List Bullet")
        _style_bullet(bp)
        _append_inline_runs(bp, item, style, size_pt=9.5)


def _render_simple_lines(doc, lines: list[str], style: _DocxStyle) -> None:
    from docx.shared import Pt

    for raw in lines:
        ln = _xml_safe(raw).strip()
        if not ln:
            continue
        was_bullet = bool(_LIST_MARKER_RE.match(ln))
        body = _LIST_MARKER_RE.sub("", ln).strip()
        if not body:
            continue
        m = BOLD_LABEL_RE.match(body)
        if not m:
            cm = _PLAIN_LABEL_RE.match(body)
            if (
                cm
                and len(cm.group(1)) <= 35
                and "[" not in cm.group(1)
                and not cm.group(2).startswith("//")
                and not cm.group(1).lower().endswith("mailto")
            ):
                m = cm
        if m:
            p = doc.add_paragraph()
            p.paragraph_format.space_before = Pt(0)
            p.paragraph_format.space_after = Pt(1.5)
            p.paragraph_format.line_spacing = 1.08
            _add_styled_run(p, f"{strip_inline(m.group(1))}: ", style, size_pt=9.5, bold=True)
            _append_inline_runs(p, m.group(2), style, size_pt=9.5)
        elif was_bullet:
            p = doc.add_paragraph(style="List Bullet")
            _style_bullet(p)
            _append_inline_runs(p, body, style, size_pt=9.5)
        else:
            p = doc.add_paragraph()
            p.paragraph_format.space_before = Pt(0)
            p.paragraph_format.space_after = Pt(1.5)
            p.paragraph_format.line_spacing = 1.08
            _append_inline_runs(p, body, style, size_pt=9.5)


def _render_section(doc, section: Section, content_width, style: _DocxStyle) -> None:
    from docx.shared import Pt

    title = _xml_safe(section.title).strip()
    if title:
        hp = doc.add_paragraph()
        hp.paragraph_format.space_before = Pt(8)
        hp.paragraph_format.space_after = Pt(3)
        hp.paragraph_format.keep_with_next = True
        run = hp.add_run(title)
        _style_run(run, style, size_pt=11.0, bold=True, color_hex=style.accent, small_caps=True)
        _set_bottom_border(hp, style)

    populated = [
        e for e in section.entries
        if (e.header or e.right or e.sub or e.sub_right or e.items or e.links)
    ]
    title_lower = title.lower()
    for entry in populated:
        _render_entry(doc, entry, title_lower, content_width, style)
    if section.simple_lines:
        _render_simple_lines(doc, section.simple_lines, style)


def export_resume_docx_python(
    data: ResumeData,
    output_dir: Path,
    filename: str = "Resume.docx",
    *,
    paper_size: str = "letter",
    latex_template: str = "jake",
) -> Optional[str]:
    """Render ``data`` into an ATS-safe DOCX (no tables, no text boxes)."""
    if not filename or Path(filename).name != filename or "/" in filename or "\\" in filename:
        logger.error("DOCX export rejected invalid filename: %r", filename)
        return None

    from docx import Document
    from docx.shared import Inches, Mm

    style = _resolve_style(latex_template)
    doc = Document()
    sec = doc.sections[0]
    if (paper_size or "").strip().lower() == "a4":
        sec.page_width = Mm(210)
        sec.page_height = Mm(297)
    else:
        sec.page_width = Inches(8.5)
        sec.page_height = Inches(11.0)
    sec.top_margin = Inches(0.5)
    sec.bottom_margin = Inches(0.5)
    sec.left_margin = Inches(0.55)
    sec.right_margin = Inches(0.55)
    content_width = sec.page_width - sec.left_margin - sec.right_margin

    _render_contact(doc, data, style)
    for section in data.sections:
        _render_section(doc, section, content_width, style)

    output_dir = Path(output_dir)
    output_dir.mkdir(mode=0o700, parents=True, exist_ok=True)
    dest = (output_dir / filename).resolve()
    if dest.parent != output_dir.resolve():
        logger.error("DOCX export rejected path escaping output_dir: %r", filename)
        return None
    with tempfile.TemporaryDirectory(prefix="resume_docx_") as tmp:
        produced = Path(tmp) / "resume.docx"
        doc.save(str(produced))
        shutil.copyfile(produced, dest)
    return str(dest)


def _append_strict_packet_runs(paragraph, text: str, style: _DocxStyle, *, size_pt: float) -> None:
    """Render inline packet text allowing ONLY strict https:// credential-free links."""
    from .review_packet import _safe_evidence_url

    pos = 0
    for match in _INLINE_TOKEN_RE.finditer(text or ""):
        if match.start() > pos:
            _add_styled_run(paragraph, text[pos:match.start()], style, size_pt=size_pt)
        if match.group("link"):
            label = match.group("link_label")
            safe_url = _safe_evidence_url(match.group("link_url"))
            if safe_url:
                _add_hyperlink(paragraph, display_url_text(label), safe_url, style, size_pt=size_pt)
            else:
                _add_styled_run(paragraph, label, style, size_pt=size_pt)
        elif match.group("bold_italic"):
            _add_styled_run(paragraph, match.group("bold_italic_text"), style, size_pt=size_pt, bold=True, italic=True)
        elif match.group("bold"):
            _add_styled_run(paragraph, match.group("bold_text"), style, size_pt=size_pt, bold=True)
        elif match.group("italic"):
            _add_styled_run(paragraph, match.group("italic_text"), style, size_pt=size_pt, italic=True)
        elif match.group("code"):
            _add_styled_run(paragraph, match.group("code_text"), style, size_pt=size_pt)
        elif match.group("url"):
            raw_url, trail = _strip_url_trail(match.group("url"))
            safe_url = _safe_evidence_url(raw_url)
            if safe_url:
                _add_hyperlink(paragraph, display_url_text(raw_url), safe_url, style, size_pt=size_pt)
            else:
                _add_styled_run(paragraph, raw_url, style, size_pt=size_pt)
            if trail:
                _add_styled_run(paragraph, trail, style, size_pt=size_pt)
        pos = match.end()
    if pos < len(text or ""):
        _add_styled_run(paragraph, (text or "")[pos:], style, size_pt=size_pt)


def _build_review_packet_document(
    markdown: str,
    *,
    title: str = "Performance Review Packet",
    author_name: str = "",
    period_label: str = "",
    paper_size: str = "letter",
    latex_template: str = "jake",
):
    from docx import Document
    from docx.shared import Inches, Mm, Pt

    style = _resolve_style(latex_template)
    doc = Document()
    sec = doc.sections[0]
    if (paper_size or "").strip().lower() == "a4":
        sec.page_width = Mm(210)
        sec.page_height = Mm(297)
    else:
        sec.page_width = Inches(8.5)
        sec.page_height = Inches(11.0)
    sec.top_margin = Inches(0.65)
    sec.bottom_margin = Inches(0.65)
    sec.left_margin = Inches(0.75)
    sec.right_margin = Inches(0.75)

    lines = (markdown or "").splitlines()
    has_h1 = any(raw.strip().startswith("# ") for raw in lines)
    if not has_h1 and title:
        p = doc.add_paragraph()
        p.paragraph_format.space_before = Pt(0)
        p.paragraph_format.space_after = Pt(4)
        _add_styled_run(p, title, style, size_pt=17.0, bold=True, color_hex=style.name_color)
        _set_bottom_border(p, style)
        meta = " | ".join(part for part in (author_name.strip(), period_label.strip()) if part)
        if meta:
            mp = doc.add_paragraph()
            mp.paragraph_format.space_before = Pt(0)
            mp.paragraph_format.space_after = Pt(4)
            _add_styled_run(mp, meta, style, size_pt=9.5, color_hex=style.accent)

    for raw_line in lines:
        stripped = raw_line.strip()
        if not stripped:
            continue
        if stripped.startswith("# "):
            p = doc.add_paragraph()
            p.paragraph_format.space_before = Pt(0)
            p.paragraph_format.space_after = Pt(4)
            _add_styled_run(
                p,
                strip_inline(stripped[2:].strip()),
                style,
                size_pt=17.0,
                bold=True,
                color_hex=style.name_color,
            )
            _set_bottom_border(p, style)
            continue
        if stripped.startswith("## "):
            p = doc.add_paragraph()
            p.paragraph_format.space_before = Pt(11)
            p.paragraph_format.space_after = Pt(3)
            p.paragraph_format.keep_with_next = True
            _add_styled_run(
                p,
                strip_inline(stripped[3:].strip()),
                style,
                size_pt=12.0,
                bold=True,
                color_hex=style.accent,
                small_caps=True,
            )
            _set_bottom_border(p, style)
            continue
        if stripped.startswith("### "):
            p = doc.add_paragraph()
            p.paragraph_format.space_before = Pt(6)
            p.paragraph_format.space_after = Pt(1.5)
            p.paragraph_format.keep_with_next = True
            _add_styled_run(
                p,
                strip_inline(stripped[4:].strip()),
                style,
                size_pt=10.5,
                bold=True,
                color_hex=style.ink,
            )
            continue
        if _LIST_MARKER_RE.match(raw_line):
            body = _LIST_MARKER_RE.sub("", raw_line).strip()
            p = doc.add_paragraph(style="List Bullet")
            _style_bullet(p)
            _append_strict_packet_runs(p, body, style, size_pt=9.75)
            continue
        p = doc.add_paragraph()
        p.paragraph_format.space_before = Pt(0)
        p.paragraph_format.space_after = Pt(2.5)
        p.paragraph_format.line_spacing = 1.12
        _append_strict_packet_runs(p, stripped, style, size_pt=9.75)

    return doc


def render_review_packet_docx_bytes(
    markdown: str,
    *,
    title: str = "Performance Review Packet",
    author_name: str = "",
    period_label: str = "",
    paper_size: str = "letter",
    latex_template: str = "jake",
) -> bytes:
    """Render a review packet Markdown string to in-memory OOXML DOCX bytes."""
    import io

    doc = _build_review_packet_document(
        markdown,
        title=title,
        author_name=author_name,
        period_label=period_label,
        paper_size=paper_size,
        latex_template=latex_template,
    )
    buf = io.BytesIO()
    doc.save(buf)
    return buf.getvalue()


def export_review_packet_docx(
    markdown: str,
    output_dir: Path,
    filename: str = "Review-Packet.docx",
    *,
    title: str = "Performance Review Packet",
    author_name: str = "",
    period_label: str = "",
    paper_size: str = "letter",
    latex_template: str = "jake",
) -> Optional[str]:
    """Write a pure-Python ``python-docx`` review packet into ``output_dir``."""
    if not filename or Path(filename).name != filename or "/" in filename or "\\" in filename:
        logger.error("Review packet DOCX export rejected invalid filename: %r", filename)
        return None
    output_dir = Path(output_dir)
    output_dir.mkdir(mode=0o700, parents=True, exist_ok=True)
    dest = (output_dir / filename).resolve()
    if dest.parent != output_dir.resolve():
        logger.error("Review packet DOCX export rejected escaping path: %r", filename)
        return None
    raw = render_review_packet_docx_bytes(
        markdown,
        title=title,
        author_name=author_name,
        period_label=period_label,
        paper_size=paper_size,
        latex_template=latex_template,
    )
    with tempfile.TemporaryDirectory(prefix="review_packet_docx_") as tmp:
        produced = Path(tmp) / "packet.docx"
        produced.write_bytes(raw)
        shutil.copyfile(produced, dest)
    return str(dest)
