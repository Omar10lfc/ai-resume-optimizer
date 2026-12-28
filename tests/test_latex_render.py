"""Tests for the LaTeX resume renderer.

The markdown→structured and tex-template tests are pure (no external tools).
PDF/DOCX compile tests run only when pdflatex/pandoc are present on PATH, so
they pass on CI machines without a TeX distribution.
"""

import concurrent.futures
import hashlib
import os
import re
import shutil
import sys
import threading
from pathlib import Path

import pytest

os.environ["LANGCHAIN_TRACING_V2"] = "false"
os.environ.setdefault("GROQ_API_KEY", "gsk_test_dummy_key_for_tests")

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from agent.latex_render import (  # noqa: E402
    render_resume_tex,
    render_compact_tiers,
    latex_to_pdf,
    latex_to_docx,
    HAVE_PDFLATEX,
    HAVE_PANDOC,
    _assert_tex_file_access,
    _clean_latex_url,
    _latex_escape,
    _run,
)
from agent.pdf_verify import pdf_last_baseline, pdf_page_count  # noqa: E402
from agent.resume_parser import (  # noqa: E402
    extract_project_links_and_title,
    parse_markdown_resume,
    should_split_on_comma,
    split_header_and_dates,
)


SAMPLE = """# Jake Ryan
123-456-7890 | jake@su.edu | linkedin.com/in/jake | github.com/jake
## Education
Southwestern University, Georgetown, TX
B.S. in Computer Science, May 2021
- Relevant coursework: Data Structures, Algorithms
## Experience
Software Engineer | Acme Corp | June 2020 -- Present
- Developed a REST API using FastAPI and PostgreSQL
## Technical Skills
**Languages**: Python, Java, C
**Frameworks**: React, Node.js, FastAPI"""


# ==========================================
# parse_markdown_resume
# ==========================================

def test_parse_extracts_contact():
    data = parse_markdown_resume(SAMPLE)
    assert data.contact.name == "Jake Ryan"
    assert "@" in data.contact.details
    assert "123-456-7890" in data.contact.details


def test_parse_sections_in_order():
    data = parse_markdown_resume(SAMPLE)
    titles = [s.title for s in data.sections]
    assert titles == ["Education", "Experience", "Technical Skills"]


def test_parse_education_maps_four_columns():
    data = parse_markdown_resume(SAMPLE)
    edu = data.sections[0].entries[0]
    assert edu.header == "Southwestern University"
    assert edu.right == "Georgetown, TX"
    assert edu.sub == "B.S. in Computer Science"
    assert "May 2021" in edu.sub_right


def test_parse_experience_keeps_dates_and_bullets():
    data = parse_markdown_resume(SAMPLE)
    exp = data.sections[1].entries[0]
    assert exp.header == "Software Engineer"
    assert exp.right == "Acme Corp"
    assert "2020" in exp.sub_right
    assert exp.items == ["Developed a REST API using FastAPI and PostgreSQL"]


def test_parse_skills_as_simple_lines():
    data = parse_markdown_resume(SAMPLE)
    skills = data.sections[2]
    assert skills.entries == []
    assert any("Languages" in ln for ln in skills.simple_lines)


def test_parse_empty_input_returns_empty():
    data = parse_markdown_resume("")
    assert data.contact.name == ""
    assert data.sections == []


def test_parse_handles_no_leading_heading():
    data = parse_markdown_resume(
        "## Experience\nEngineer | Co | 2020 -- 2021\n- Did stuff")
    assert data.sections[0].title == "Experience"
    assert data.sections[0].entries[0].header == "Engineer"


def test_parse_bullets_following_entry_stay_with_entry():
    data = parse_markdown_resume(
        "## Experience\nRole | Org\n2020 -- Present\n- One\n- Two\n## Skills\nX")
    exp = data.sections[0].entries[0]
    assert exp.items == ["One", "Two"]


def test_parse_strips_bold_and_italic_spanning_pipes():
    """Markdown emphasis can span across '|' separators (e.g.
    '**Role** | Org | *Date*'). Markers on ALL columns must be stripped."""
    data = parse_markdown_resume(
        "## Experience\n"
        "**Computer Vision Trainee** | NTI | *Aug 2025 - Sep 2025*\n"
        "- Did work")
    e = data.sections[0].entries[0]
    assert e.header == "Computer Vision Trainee"
    assert e.right == "NTI"
    assert e.sub_right == "Aug 2025 - Sep 2025"
    assert "**" not in e.header and "*" not in e.sub_right


def test_parse_skips_horizontal_rules():
    """Markdown --- dividers must be ignored, not turned into empty entries."""
    data = parse_markdown_resume(
        "## Experience\n"
        "Role A | Co | 2020 -- 2021\n- One\n\n---\n\n"
        "Role B | Co2 | 2022 -- 2023\n- Two")
    entries = data.sections[0].entries
    assert [e.header for e in entries] == ["Role A", "Role B"]


def test_render_omits_empty_entries():
    """An entry with no header/right/sub/sub_right must not render as filler."""
    from agent.latex_render import Entry, Section, ResumeData, Contact
    data = ResumeData(contact=Contact())
    data.sections.append(Section(title="Experience", entries=[Entry()]))
    tex = render_resume_tex(data)
    body = tex.split("\\begin{document}")[1]
    # no subheading rows or empty entry lists for the all-empty section
    assert "\\resumeSubheading" not in body
    assert "\\resumeSubHeadingListStart" not in body
    assert "\\resumeSubHeadingListEnd" not in body


def test_parse_strips_parens_wrapping_dates():
    """LLM often wraps a date in parens split across lines, e.g.
    '**Title** (\n*Sep 2025 - Jun 2026)*'. The '(' and ')' must not leak into
    the neighbouring header / date fields."""
    data = parse_markdown_resume(
        "## Projects\n"
        "**Alexandria Port Digital Twin - Live AIS-Fed Optimization System** (\n"
        "*Sep 2025 - Jun 2026)*\n"
        "- Built a solver")
    e = data.sections[0].entries[0]
    assert e.header == "Alexandria Port Digital Twin - Live AIS-Fed Optimization System"
    assert not e.header.endswith("(")
    assert e.sub_right == "Sep 2025 - Jun 2026"
    assert not e.sub_right.endswith(")") and not e.sub_right.startswith("(")


def test_parse_keeps_long_summary_as_simple_line():
    """A long Summary paragraph must not be split into a subheading entry."""
    data = parse_markdown_resume(
        "## Summary\n"
        "AI Engineer with a strong foundation in Python, LLM/RAG systems, and "
        "multi-agent orchestration. Proven ability to design, implement, and "
        "deploy end-to-end AI solutions for Arabic NLP and generative applications.")
    sec = data.sections[0]
    assert sec.entries == []
    assert len(sec.simple_lines) == 1
    assert "AI Engineer with a strong foundation" in sec.simple_lines[0]


def test_parse_plain_label_line_stays_simple():
    """A non-bold 'label: value' skill row must not be split into an entry."""
    data = parse_markdown_resume(
        "## Skills\n"
        "Machine Learning & Deep Learning: PyTorch, Hugging Face Transformers, "
        "Scikit-learn, model fine-tuning\n"
        "**Languages**: Python, SQL")
    sec = data.sections[0]
    assert sec.entries == []
    assert any("Machine Learning & Deep Learning" in ln for ln in sec.simple_lines)


def test_parse_summary_section_forces_simple_lines():
    """Under a prose section (Summary), even short/comma-heavy lines must stay
    simple lines and never become structured entries."""
    data = parse_markdown_resume(
        "## Summary\n"
        "AI Engineer experienced in Python, LLM/RAG, and multi-agent systems.\n"
        "- Focused on Arabic NLP and generative applications.")
    sec = data.sections[0]
    assert sec.entries == []
    assert len(sec.simple_lines) == 2
    assert any("AI Engineer experienced" in ln for ln in sec.simple_lines)
    assert any("Focused on Arabic NLP" in ln for ln in sec.simple_lines)


def test_parse_objective_profile_about_also_prose():
    for title in ("Objective", "Profile", "About Me"):
        data = parse_markdown_resume(
            f"## {title}\nResults-driven engineer, Python, scalable systems.")
        sec = data.sections[0]
        assert sec.entries == []
        assert len(sec.simple_lines) == 1


def test_contact_splits_on_bullet_separator():
    """Contact details joined by '•' (or ' - ') must be split so URLs/emails
    get \\href wrapping, matching the '|' behavior."""
    from agent.latex_render import Contact
    tex_body = __render_contact_fixture(Contact(name="Jane",
                                                details="jane@x.com \u2022 github.com/jane \u2022 123-456-7890"))
    assert "\\href{mailto:jane@x.com}" in tex_body
    assert "github" in tex_body
    assert "\\href" in tex_body


def test_parse_extracts_title_under_name():
    """The conventional header shape (name / title / contact row) puts the
    professional title on its own line under the name (Nov 16 2026, user
    ask) - it must not glue into the contact details row."""
    data = parse_markdown_resume(
        "Omar Mashaly\n"
        "AI/ML Engineer\n"
        "Alexandria, Egypt | omar@example.com\n"
        "## Technical Skills\n"
        "Python, PyTorch\n")
    assert data.contact.name == "Omar Mashaly"
    assert data.contact.title == "AI/ML Engineer"
    assert "AI/ML Engineer" not in data.contact.details
    assert "omar@example.com" in data.contact.details


def test_parse_no_title_when_first_header_line_is_contact():
    """A header whose FIRST line is already contact info keeps the old
    single-row layout - separator-free recognition only."""
    data = parse_markdown_resume(
        "# Jane Doe\n"
        "jane@x.com | github.com/jane\n"
        "## Technical Skills\n"
        "Python\n")
    assert data.contact.name == "Jane Doe"
    assert data.contact.title == ""
    assert "jane@x.com" in data.contact.details


def test_parse_no_title_under_contact_heading():
    """Under a '## Contact' heading every line is contact info - the first
    short line never becomes a professional title."""
    data = parse_markdown_resume(
        "## Contact\n"
        "Jane Doe\n"
        "+20 100 170 1821\n"
        "## Technical Skills\n"
        "Python\n")
    assert data.contact.name == "Jane Doe"
    assert data.contact.title == ""
    assert "170 1821" in data.contact.details


def test_render_contact_title_on_own_line_under_name():
    from agent.latex_render import Contact, _render_contact
    c = Contact(name="Omar Mashaly", title="AI/ML Engineer",
                details="Alexandria, Egypt | omar@example.com")
    tex = _render_contact(c)
    # name line, then the title line, then the contact row
    assert r"\textbf{" in tex
    assert r"\small AI/ML Engineer \\ \vspace{1pt}" in tex
    assert tex.count(r"\\ \vspace{1pt}") == 2
    name_pos = tex.find(r"\textbf{")
    title_pos = tex.find(r"\small AI/ML Engineer")
    details_pos = tex.find(r"omar@example.com")
    assert name_pos < title_pos < details_pos


def test_render_contact_no_title_leaves_single_row():
    from agent.latex_render import Contact, _render_contact
    c = Contact(name="Jane Doe", details="jane@example.com")
    tex = _render_contact(c)
    assert tex.count(r"\\ \vspace{1pt}") == 1


def test_render_contact_huggingface_co_linked():
    """Run d946bb5f: huggingface.co shipped as PLAIN text in the header
    while linkedin/github linked - the TLD set must include .co."""
    from agent.latex_render import Contact, _render_contact
    c = Contact(name="Jane Doe",
                details="huggingface.co/janedoe | github.com/janedoe")
    tex = _render_contact(c)
    assert (r"\href{https://huggingface.co/janedoe}"
            r"{\underline{huggingface.co/janedoe}}" in tex)
    assert (r"\href{https://github.com/janedoe}"
            r"{\underline{github.com/janedoe}}" in tex)


def __render_contact_fixture(contact):
    from agent.latex_render import _render_contact
    return _render_contact(contact)



# ==========================================
# _latex_escape
# ==========================================

def test_latex_escape_specials():
    assert _latex_escape("a&b%c#_d") == r"a\&b\%c\#\_d"
    assert _latex_escape("$5{0}") == r"\$5\{0\}"


def test_latex_escape_plain_text_unchanged():
    assert _latex_escape("Hello World 123") == "Hello World 123"


# ==========================================
# render_resume_tex
# ==========================================

def test_render_produces_document():
    tex = render_resume_tex(parse_markdown_resume(SAMPLE))
    assert "\\documentclass" in tex
    assert "\\begin{document}" in tex
    assert "\\end{document}" in tex


def test_render_contains_contact_and_sections():
    tex = render_resume_tex(parse_markdown_resume(SAMPLE))
    assert "Jake Ryan" in tex
    assert "Southwestern University" in tex
    assert "Software Engineer" in tex
    assert "Languages" in tex


def test_render_uses_template_macros():
    tex = render_resume_tex(parse_markdown_resume(SAMPLE))
    assert "\\resumeSubheading" in tex
    assert "\\resumeItem" in tex
    assert "\\section{Education}" in tex


def test_render_escapes_special_chars_in_bullets():
    data = parse_markdown_resume(
        "## Skills\n- Python & Shell (100%)\n- C# and C++")
    tex = render_resume_tex(data)
    assert r"\&" in tex
    assert r"\%" in tex
    assert r"\#" in tex


def test_render_empty_has_placeholder_note():
    tex = render_resume_tex(parse_markdown_resume(""))
    assert "No structured content" in tex


def test_render_skips_empty_sections():
    """A bare section heading (no entries, no bullets) must not emit an
    executed itemize with zero \\item (pdflatex: 'missing \\item').
    """
    tex = render_resume_tex(
        parse_markdown_resume("## Skills\n**Languages**: Python\n## References"))
    body = tex.split("\\end{document}")[0]
    # the one populated section renders an itemize with an \\item
    assert "\\begin{itemize}" in body
    assert "\\item" in body
    # the empty "References" section is dropped entirely
    assert "References" not in body


@pytest.mark.skipif(not HAVE_PDFLATEX, reason="pdflatex not installed")
@pytest.mark.pdf_render
def test_latex_to_pdf_compiles_with_empty_section(tmp_path):
    """Regression: a section with no entries and no bullets used to emit an
    empty \\begin{itemize}, making pdflatex fail with 'missing \\item'. Now the
    empty section is skipped and the PDF still compiles."""
    tex = render_resume_tex(
        parse_markdown_resume(
            "# Jane\njane@x.com\n## Skills\n**Languages**: Python\n"
            "## Certifications\n## Awards"))
    pdf = latex_to_pdf(tex, tmp_path, "out.pdf")
    assert pdf
    assert Path(pdf).exists() and Path(pdf).stat().st_size > 0


def test_latex_escape_strips_non_ascii_for_pdflatex():
    """pdflatex errors on non-ASCII glyphs like U+202F narrow NBSP, •, and
    en-dashes. _latex_escape must map them to ASCII before escaping."""
    escaped = _latex_escape("a\u202fb\u2022c\u2013d\xa0e")
    assert escaped == r"a b-c-d e"
    # every char in the result must be ASCII
    assert all(ord(c) < 128 for c in escaped)


def test_latex_escape_maps_arrow_mojibake_to_ascii():
    """'→' must map to '->' and the '¿' mojibake artifact must not leak."""
    escaped = _latex_escape("ROUGE-L 13.48 \u2192 29.56")
    assert escaped == r"ROUGE-L 13.48 -> 29.56"
    assert _latex_escape("raising ROUGE-L from 13.48 \u00bf 29.56") == \
        r"raising ROUGE-L from 13.48 -> 29.56"
    assert all(ord(c) < 128 for c in escaped)


@pytest.mark.skipif(not HAVE_PDFLATEX, reason="pdflatex not installed")
@pytest.mark.pdf_render
def test_latex_to_pdf_compiles_with_unicode_glyphs(tmp_path):
    """Regression: a resume containing U+202F narrow no-break space and •
    separators (common in scraped/LLM contact lines) used to make pdflatex
    fail with 'Unicode character ... not set up'. It must now compile."""
    from pypdf import PdfReader
    tex = render_resume_tex(parse_markdown_resume(
        "# Omar\nOmar10lfc\u2022 huggingface.co/Omar10lfc | \u202fx@y.com | 123\n"
        "## Experience\nEngineer | Acme | 2020 -- Present\n"
        "- Built a REST API using FastAPI\u202fand PostgreSQL\n"
        "## Skills\n**Languages**: Python, C#\n"))
    # no residual non-ASCII in the rendered body
    body = tex.split("\\end{document}")[0]
    assert all(ord(c) < 128 for c in body)
    pdf = latex_to_pdf(tex, tmp_path, "out.pdf")
    assert pdf
    assert Path(pdf).exists() and Path(pdf).stat().st_size > 0
    text = "".join(p.extract_text() or "" for p in PdfReader(pdf).pages)
    assert "Omar" in text


@pytest.mark.skipif(not HAVE_PDFLATEX, reason="pdflatex not installed")
@pytest.mark.pdf_render
def test_full_resume_compiles(tmp_path):
    """A realistic multi-section resume (matching how the LLM formats output)
    must compile via pdflatex with all sections present and no stray markdown
    markers or parenthetical leaks in the rendered text."""
    from pypdf import PdfReader
    realistic = """# Omar Mashaly
Alexandria, Egypt | +20 100 170 1821 | omarmashaly86@gmail.com
linkedin.com/in/omar-mashaly • github.com/Omar10lfc

## Professional Summary
AI Engineer with a strong foundation in Python, LLM/RAG systems, and multi-agent
orchestration. Proven ability to design and deploy end-to-end AI solutions.

## Skills
**Programming & Scripting**: Python, SQL, Bash, Git version control
Machine Learning & Deep Learning: PyTorch, Hugging Face Transformers, scikit-learn
**Languages**: Arabic (native), English (fluent)

## Experience
**Computer Vision & Deep Learning Trainee** | NTI | *Aug 2025 - Sep 2025*
- Built and evaluated five CV models across medical, agricultural domains
- Applied automated testing and CI pipelines for reproducibility

**Data Science Intern** | DEPI | *Apr 2024 - Oct 2024*
- Led end-to-end development of a clinical diagnosis system

## Projects
**Alexandria Port Digital Twin - Live AIS-Fed Optimization System** (
*Sep 2025 - Jun 2026)*
- Developed a CP-SAT berth-allocation solver with OR-Tools
---

**Fil-RAG-Goal: Arabic Football Q&A** | 2025
- Combined BM25 and dense retrieval (RRF), improving MRR by 7 %
- Built a two-tier Groq cascade with rate-limit fallback

## Education
**B.Sc. in Computer Science, AI & Data Science** | E-JUST
*Oct 2022 - Jun 2026*

## Certifications
AWS Future AI Engineer Nanodegree - Udacity (Nov 2025)
Natural Language Processing in Python - Maven Analytics (Oct 2025)
"""
    data = parse_markdown_resume(realistic)
    tex = render_resume_tex(data)
    body = tex.split("\\end{document}")[0]
    # no stray markdown markers in rendered text
    assert "**" not in body
    # no parenthetical leak in any rendered subheading header
    for m in re.findall(r"\\resumeSubheading\{([^}]*)\}", body):
        assert not m.endswith("("), f"trailing '(' leaked into: {m!r}"
        assert not m.endswith(")"), f"trailing ')' leaked into: {m!r}"
    pdf = latex_to_pdf(tex, tmp_path, "out.pdf")
    assert pdf
    assert Path(pdf).exists() and Path(pdf).stat().st_size > 0
    text = "".join(p.extract_text() or "" for p in PdfReader(pdf).pages)
    for token in ("Omar", "Professional Summary", "Skills", "Experience",
                  "Projects", "Education", "Certifications", "NTI"):
        assert token in text, f"missing '{token}' in compiled PDF"

@pytest.mark.skipif(not HAVE_PDFLATEX, reason="pdflatex not installed")
@pytest.mark.pdf_render
def test_latex_to_pdf_compiles(tmp_path):
    tex = render_resume_tex(parse_markdown_resume(SAMPLE))
    pdf = latex_to_pdf(tex, tmp_path, "out.pdf")
    assert pdf
    assert Path(pdf).exists() and Path(pdf).stat().st_size > 0


@pytest.mark.skipif(not HAVE_PDFLATEX, reason="pdflatex not installed")
def test_latex_to_pdf_disables_shell_escape(tmp_path, monkeypatch):
    """The compile argv explicitly passes ``-no-shell-escape`` even though
    pdflatex defaults to it; capture the argv and assert the switch."""
    import agent.latex_render as lr

    captured = {}
    def fake_run(cmd, cwd, timeout, env=None):
        captured["cmd"] = list(cmd)
        return 0, ""
    monkeypatch.setattr(lr, "_run", fake_run)
    tex = (r"\documentclass{article}\input{glyphtounicode}"
           r"\begin{document}Hi\end{document}")
    latex_to_pdf(tex, tmp_path, "out.pdf")
    assert "-no-shell-escape" in captured["cmd"]


def test_run_returns_minus_two_on_timeout(tmp_path, monkeypatch):
    """TimeoutExpired in ``_run`` propagates the historical -2 sentinel that
    ``latex_to_pdf`` maps to a None result."""
    import agent.latex_render as lr
    import subprocess

    def raise_timeout(*args, **kwargs):
        raise subprocess.TimeoutExpired(cmd="pdflatex", timeout=1)
    monkeypatch.setattr(lr.subprocess, "run", raise_timeout)
    assert _run(["pdflatex"], tmp_path, timeout=1)[0] == -2


def test_latex_to_pdf_timeout_returns_none(tmp_path, monkeypatch):
    """``_run``'s -2 timeout sentinel is a compile failure: PDF export None."""
    import agent.latex_render as lr
    monkeypatch.setattr(lr, "_run",
                        lambda cmd, cwd, timeout, env=None: (-2, "Compilation timed out"))
    assert latex_to_pdf(SAMPLE, tmp_path, "out.pdf") is None


def test_assert_tex_file_access_allows_bare_filenames_and_rejects_paths(tmp_path):
    root = tmp_path
    secret = root / "outside_secret.txt"
    secret.write_text("TOPSECRET_OUTSIDE_MARKER", encoding="utf-8")
    work = root / "work"; work.mkdir()
    _assert_tex_file_access(r"\input{glyphtounicode}", work)
    for target in (str(secret), "../outside_secret.txt", r".\outside_secret.txt",
                   "/etc/passwd", "C:\\Windows\\system32\\drivers\\etc\\hosts"):
        with pytest.raises(ValueError):
            _assert_tex_file_access(rf"\input{{{target}}}", work)


@pytest.mark.skipif(not HAVE_PDFLATEX, reason="pdflatex not installed")
def test_latex_to_pdf_refuses_input_outside_compile_dir(tmp_path):
    root = tmp_path
    secret = root / "outside_secret.txt"
    secret.write_text("TOPSECRET_OUTSIDE_MARKER", encoding="utf-8")
    out_dir = root / "out"; out_dir.mkdir()
    tex = (r"\documentclass{article}\begin{document}\input{" + str(secret)
           + r"}\end{document}")
    pdf = latex_to_pdf(tex, out_dir, "out.pdf")
    assert pdf is None
    assert not (out_dir / "out.pdf").exists()
    assert all("TOPSECRET_OUTSIDE_MARKER" not in p.read_bytes()
               for p in out_dir.glob("*.pdf"))


def test_assert_tex_file_access_covers_unbraced_and_new_macros(tmp_path):
    """Item 2: the guard covers unbraced \\input, \\include, \\openin,
    \\read, \\InputIfFileExists, \\usepackage with a path and
    \\verbatiminput - each refused when it names something outside the
    compile dir (bare package-style names stay allowed)."""
    work = tmp_path
    secret = str(work / "outside_secret.txt")
    # Allowed: bare package-style names (no path separators).
    _assert_tex_file_access(r"\input{glyphtounicode}", work)
    _assert_tex_file_access(r"\include{glyphtounicode}", work)
    _assert_tex_file_access(r"\InputIfFileExists{glyphtounicode}{}{}", work)
    _assert_tex_file_access(r"\usepackage{helvet}", work)
    # Refused: one case per new macro form.
    for bad in (
        rf"\input {secret}",                    # unbraced \input
        rf"\include {secret}",                  # unbraced \include
        rf"\openin1={secret}",                  # \openin<n>=<path>
        r"\read1 to \foo",                      # \read
        rf"\InputIfFileExists {secret}",        # \InputIfFileExists<path>
        rf"\usepackage {secret}",               # \usepackage<path> (space form)
        r"\usepackage" + secret,                # \usepackage<path> (no space)
        r"\usepackage" + secret + r".sty",
        rf"\usepackage{{{secret}}}",            # \usepackage{{path}}
        r"\usepackage{../outside_secret.sty}",
        r"\verbatiminput{glyphtounicode}",       # \verbatiminput
        rf"\verbatiminput {secret}",
    ):
        with pytest.raises(ValueError):
            _assert_tex_file_access(bad, work)


@pytest.mark.skipif(not HAVE_PDFLATEX, reason="pdflatex not installed")
def test_latex_to_pdf_refuses_unbraced_input_outside_compile_dir(tmp_path):
    root = tmp_path
    secret = root / "outside_secret.txt"
    secret.write_text("TOPSECRET_OUTSIDE_MARKER", encoding="utf-8")
    out_dir = root / "out"; out_dir.mkdir()
    tex = (r"\documentclass{article}\begin{document}\input " + str(secret)
           + r"\end{document}")
    pdf = latex_to_pdf(tex, out_dir, "out.pdf")
    assert pdf is None
    assert not (out_dir / "out.pdf").exists()
    assert all("TOPSECRET_OUTSIDE_MARKER" not in p.read_bytes()
               for p in out_dir.glob("*.pdf"))


def test_pdflatex_env_carries_paranoid_file_access():
    """A2: the compile subprocess runs with openin_any=p / openout_any=p on
    TeX Live (kpathsea ignores those on MiKTeX, so the app-level guard is
    the engine-independent backstop)."""
    from agent.latex_render import _tex_env
    env = _tex_env()
    assert env["openin_any"] == "p"
    assert env["openout_any"] == "p"


def test_pdflatex_invoked_with_paranoid_env(monkeypatch, tmp_path):
    import agent.latex_render as lr
    captured = {}

    def fake_run(cmd, cwd, timeout=120, env=None):
        captured["env"] = env
        return 0, "no pdf"

    monkeypatch.setattr(lr, "_run", fake_run)
    monkeypatch.setattr(lr, "HAVE_PDFLATEX", True)
    lr.latex_to_pdf(r"\documentclass{article}\begin{document}x\end{document}",
                    tmp_path, "out.pdf")
    env = captured["env"]
    assert env["openin_any"] == "p"
    assert env["openout_any"] == "p"


@pytest.mark.skipif(not HAVE_PDFLATEX, reason="pdflatex not installed")
@pytest.mark.pdf_render
def test_latex_write18_is_disabled(tmp_path):
    from pypdf import PdfReader
    tex = (r"\documentclass{article}\begin{document}"
           r"\immediate\write18{echo PWNED18}Hello from PDF\end{document}")
    pdf = latex_to_pdf(tex, tmp_path, "write18.pdf")
    assert pdf and Path(pdf).exists() and Path(pdf).stat().st_size > 0
    text = "".join(p.extract_text() or "" for p in PdfReader(pdf).pages)
    assert "PWNED18" not in text


@pytest.mark.skipif(not HAVE_PDFLATEX, reason="pdflatex not installed")
@pytest.mark.pdf_render
def test_parallel_latex_renders_are_sentinel_isolated(tmp_path):
    """Four real pdflatex compiles run in parallel with unique sentinels; each
    extracted PDF contains only its own sentinel."""
    from pypdf import PdfReader
    sentinels = [f"LATEX-SENTINEL-{i:03d}" for i in range(4)]

    def render(i):
        tex = (r"\documentclass{article}\begin{document}" + sentinels[i]
               + r"\end{document}")
        return latex_to_pdf(tex, tmp_path, f"parallel_{i}.pdf")

    with concurrent.futures.ThreadPoolExecutor(max_workers=4) as pool:
        paths = list(pool.map(render, range(4)))
    assert all(paths)
    for i, pdf in enumerate(paths):
        text = "".join(p.extract_text() or "" for p in PdfReader(pdf).pages)
        assert sentinels[i] in text
        assert all(other not in text for j, other in enumerate(sentinels)
                   if j != i)


@pytest.mark.skipif(not HAVE_PDFLATEX, reason="pdflatex not installed")
@pytest.mark.pdf_render
def test_latex_to_pdf_pdf_is_parsable(tmp_path):
    from pypdf import PdfReader
    tex = render_resume_tex(parse_markdown_resume(SAMPLE))
    pdf = latex_to_pdf(tex, tmp_path, "out.pdf")
    reader = PdfReader(pdf)
    text = "".join(p.extract_text() or "" for p in reader.pages)
    assert "Jake Ryan" in text
    assert "Software Engineer" in text


# ==========================================
# latex_to_docx (only if pandoc present)
# ==========================================

@pytest.mark.skipif(not HAVE_PANDOC, reason="pandoc not installed")
@pytest.mark.pdf_render
def test_latex_to_docx_compiles(tmp_path):
    from zipfile import ZipFile
    tex = render_resume_tex(parse_markdown_resume(SAMPLE))
    docx = latex_to_docx(tex, tmp_path, "out.docx")
    assert docx
    assert Path(docx).exists() and Path(docx).stat().st_size > 0
    xml = ZipFile(docx).read("word/document.xml").decode("utf-8")
    assert "Jake Ryan" in xml
    assert "Software Engineer" in xml


def test_latex_to_docx_returns_none_without_pandoc(monkeypatch, tmp_path):
    if not HAVE_PANDOC:
        pytest.skip("pandoc not installed")
    import agent.latex_render as lr
    monkeypatch.setattr(lr, "HAVE_PANDOC", False)
    assert latex_to_docx("dummy tex", tmp_path) is None


# ==========================================
# New robustness tests
# ==========================================

def test_contact_extracted_from_h2_name():
    """Candidate name given as ## Name must be recognized as contact, not as a section."""
    data = parse_markdown_resume(
        "## Omar Mashaly\n"
        "Alexandria, Egypt | +20 100 170 1821 | omarmashaly86@gmail.com\n"
        "linkedin.com/in/omar-mashaly • github.com/Omar10lfc\n"
        "## Experience\n"
        "Engineer | Acme | 2024 -- Present\n- Built systems"
    )
    assert data.contact.name == "Omar Mashaly"
    assert "omarmashaly86@gmail.com" in data.contact.details
    assert "Omar Mashaly" not in [s.title for s in data.sections]
    assert len(data.sections) == 1
    assert data.sections[0].title == "Experience"


def test_contact_extracted_from_contact_heading():
    """Contact under ## Contact heading must populate contact without a Contact section."""
    data = parse_markdown_resume(
        "## Contact\n"
        "Omar Mashaly\n"
        "Alexandria, Egypt | +20 100 170 1821 | omarmashaly86@gmail.com\n"
        "## Skills\n"
        "**Languages**: Python, C++"
    )
    assert data.contact.name == "Omar Mashaly"
    assert "omarmashaly86@gmail.com" in data.contact.details
    assert "Contact" not in [s.title for s in data.sections]
    assert len(data.sections) == 1
    assert data.sections[0].title == "Skills"


def test_resume_project_heading_used_for_projects():
    """Projects section must use \\resumeProjectHeading instead of \\resumeSubheading."""
    data = parse_markdown_resume(
        "## Projects\n"
        "**Gitlytics** | Python, Flask, React | June 2020 -- Present\n"
        "- Built full-stack app\n"
        "**Simple Paintball** | May 2018 -- May 2020\n"
        "- Developed plugin"
    )
    tex = render_resume_tex(data)
    assert "\\resumeProjectHeading" in tex
    assert "Gitlytics" in tex
    assert "Simple Paintball" in tex


def test_comma_separated_prose_not_split():
    """Prose sentence with commas must not be split into header and right columns."""
    sentence = "Across all projects and roles, consistently applied infrastructure-as-code (AWS CloudFormation/Terraform) and automated testing."
    assert not should_split_on_comma(sentence)
    h, s, r, sr = split_header_and_dates(sentence)
    assert r == ""
    assert "consistently applied" in h


def test_skills_rows_render_as_per_row_items():
    """Skills section simple lines render as ONE \\item PER ROW with
    itemsep=0pt (layout spec A, Nov 11 2026): as separate paragraphs each
    row gets its own \\looseness pass, so a stranded row tail ('Neural
    Networks') can be shaved when the width allows - the old \\\\-joined
    single item made every row a forced break inside one paragraph and
    \\looseness could never act on it. Text and row order unchanged."""
    data = parse_markdown_resume(
        "## Technical Skills\n"
        "**Languages**: Java, Python, C/C++\n"
        "**Frameworks**: React, Node.js, FastAPI\n"
        "**Developer Tools**: Git, Docker"
    )
    tex = render_resume_tex(data)
    body = tex.split("\\begin{document}")[1]
    # One \item per row (3 rows), not a \\-joined single item
    assert body.count(r"\item{\looseness=-1 ") == 3
    assert r"\begin{itemize}[leftmargin=0.15in, label={}, itemsep=0pt, parsep=0pt]" in body
    assert "\\\\" not in body
    # Compact pass adds the calibrated list-start glue on the rows block
    compact_body = render_resume_tex(data, compact=True).split("\\begin{document}")[1]
    assert r"before=\vspace{-1.5pt}" in compact_body


def test_parse_education_four_columns_university_location_degree_dates():
    """Education in 'University | Location | Degree | Dates' format must map:
    header = University (Row 1 left), right = Location (Row 1 right),
    sub = Degree (Row 2 left), sub_right = Dates (Row 2 right) to prevent collision."""
    md = (
        "## Education\n"
        "**Egypt-Japan University of Science and Technology (E-JUST)** | Alexandria | "
        "B.Sc. in Computer Science, AI & Data Science | Oct 2022 - Jun 2026\n"
    )
    data = parse_markdown_resume(md)
    edu = data.sections[0].entries[0]
    assert edu.header == "Egypt-Japan University of Science and Technology (E-JUST)"
    assert edu.right == "Alexandria"
    assert edu.sub == "B.Sc. in Computer Science, AI & Data Science"
    assert edu.sub_right == "Oct 2022 - Jun 2026"


def test_parse_orphan_bullet_fragment_never_swallowed_nor_dateless():
    """Run bf0f7941 (Nov 12 2026): the writer emitted a bullet FRAGMENT
    without its '- ' marker ('doubled summarization ROUGE-L ... with
    AraBART.') right under an entry header. It used to be gathered as a
    second header line, which took the never-rendered sub slot AND dropped
    the entry's date column - the PDF silently lost both the fragment and
    'Mar 2026 - May 2026'. The fragment must render as entry content and
    the date must survive."""
    md = (
        "## Projects\n"
        "**Smart Lecture Assistant** | Python, Whisper | Mar 2026 - May 2026\n"
        "doubled summarization ROUGE-L (13.48 to 29.56) with AraBART.\n"
        "- Increased semantic search precision by 34 points\n"
    )
    entry = parse_markdown_resume(md).sections[0].entries[0]
    assert entry.header == "Smart Lecture Assistant"
    assert entry.right == "Python, Whisper"
    assert entry.sub == ""
    assert entry.sub_right == "Mar 2026 - May 2026"
    assert len(entry.items) == 2
    assert entry.items[0] == ("doubled summarization ROUGE-L (13.48 to 29.56) "
                              "with AraBART.")
    assert entry.items[1] == "Increased semantic search precision by 34 points"


def test_parse_hardwrapped_bullet_tail_joins_its_bullet():
    """A hard-wrapped bullet continuation (the source resume wraps mid-
    sentence) must rejoin its bullet instead of becoming a header field or
    a separate paragraph."""
    md = (
        "## Projects\n"
        "**Smart Lecture Assistant** | Whisper | Mar 2026 - May 2026\n"
        "- Cut transcription error rate 51.7% fine-tuning Whisper, and more\n"
        "than doubled summarization quality (ROUGE-L 13.48 to 29.56)\n"
        "- Boosted semantic search precision\n"
    )
    entry = parse_markdown_resume(md).sections[0].entries[0]
    assert entry.sub_right == "Mar 2026 - May 2026"
    assert len(entry.items) == 2
    assert entry.items[0] == ("Cut transcription error rate 51.7% "
                              "fine-tuning Whisper, and more than doubled "
                              "summarization quality (ROUGE-L 13.48 to "
                              "29.56)")


def test_parse_multi_header_line_keeps_trailing_date_column():
    """Any >=2-header-line entry whose first line carries a trailing date
    column ('Title | stack | dates') must keep the date - the ad-hoc
    p[0]/p[1] extraction used to drop it."""
    md = (
        "## Projects\n"
        "**Port Digital Twin** | OR-Tools, FastAPI | Sep 2025 - Jun 2026\n"
        "Live Demo\n"
        "- Engineered a CP-SAT berth-allocation solver\n"
    )
    entry = parse_markdown_resume(md).sections[0].entries[0]
    assert entry.header == "Port Digital Twin"
    assert entry.right == "OR-Tools, FastAPI"
    assert entry.sub_right == "Sep 2025 - Jun 2026"
    assert entry.sub == "Live Demo"


def test_long_project_heading_uses_two_line_subheading_no_collision():
    """Long project titles (> 70 chars with stack + date) must use \resumeSubheading
    to place tech stack on Row 2, preventing column overflow and date collision.
    Row 1's title is bold like the single-row branch (unified Nov 16 2026)."""
    md = (
        "## Projects\n"
        "**Alexandria Port Digital Twin - Live AIS-Fed Optimization System** | "
        "Python, OR-Tools, AWS, FastAPI | Sep 2025 - Jun 2026\n"
        "- Engineered solver\n"
    )
    data = parse_markdown_resume(md)
    tex = render_resume_tex(data)
    assert ("\\resumeSubheading{\\textbf{Alexandria Port Digital Twin - Live "
            "AIS-Fed Optimization System}}{Sep 2025 - Jun 2026}"
            "{Python, OR-Tools, AWS, FastAPI}{}" in tex)


def test_url_with_hash_percent_ampersand_compiles():
    """URLs containing #, %, and & must not break hyperref or tabular columns."""
    md = (
        "## Projects\n"
        "**Port Optimizer** [GitHub](https://github.com/user/repo#readme?tab=code&ref=main%20branch) | Python | 2025\n"
        "- Bullet\n"
    )
    data = parse_markdown_resume(md)
    tex = render_resume_tex(data)
    assert r"\href{https://github.com/user/repo\#readme?tab=code\&ref=main\%20branch}" in tex


def test_clean_latex_url_encodes_latex_special_characters():
    """Braces, backslash, dollar, underscore, tilde, caret, and spaces break
    ``\\href{...}`` or can start TeX control sequences; percent-encode them."""
    raw = r"https://example.test/\{a\}b c$_~^d%e#f&g "
    clean = _clean_latex_url(raw)
    assert "%5C" in clean
    assert "%7B" in clean and "%7D" in clean
    assert "%24" in clean
    assert "%5F" in clean
    assert "%7E" in clean and "%5E" in clean
    assert "%20" in clean
    # #, %, and & keep the hyperref-safe escaped forms.
    assert r"\#" in clean and r"\%" in clean and r"\&" in clean


def test_clean_latex_url_does_not_introduce_latex_controls():
    raw = r"https://example.test/\write18{echo PWNED}\input{resume.tex}\end{document}"
    clean = _clean_latex_url(raw)
    # \write18 stays as text but its leading backslash is percent-encoded, so
    # it is a literal URL token rather than a live TeX control sequence.
    assert "%5Cwrite18" in clean
    assert "%5Cinput" in clean
    assert "%5Cend" in clean
    assert "PWNED" in clean


def test_name_heading_size_is_reduced_not_huge():
    r"""Name heading must be rendered with \LARGE (or \Large for long names), never oversized \Huge."""
    from agent.latex_render import Contact, _render_contact
    c = Contact(name="Omar Mashaly", details="Alexandria, Egypt | omarmashaly86@gmail.com")
    tex = _render_contact(c)
    assert r"\LARGE" in tex or r"\Large" in tex
    assert r"\Huge" not in tex


def test_contact_hyperlinks_linkedin_github_clickable():
    r"""Contact header must turn LinkedIn, GitHub, and email into working \href hyperlinks."""
    from agent.latex_render import Contact, _render_contact
    c = Contact(name="Jane Doe", details="jane@example.com | linkedin.com/in/janedoe | github.com/janedoe")
    tex = _render_contact(c)
    assert r"\href{mailto:jane@example.com}{\underline{jane@example.com}}" in tex
    assert r"\href{https://linkedin.com/in/janedoe}{\underline{linkedin.com/in/janedoe}}" in tex
    assert r"\href{https://github.com/janedoe}{\underline{github.com/janedoe}}" in tex


def test_project_links_preserved_in_rendered_tex():
    r"""Project markdown links [GitHub](url) must be converted into clickable \href hyperlinks."""
    md = (
        "## Projects\n"
        "**Alexandria Port Digital Twin** [GitHub](https://github.com/user/port) | Python, FastAPI | 2025\n"
        "- Built API with [FastAPI Docs](https://fastapi.tiangolo.com)\n"
    )
    data = parse_markdown_resume(md)
    tex = render_resume_tex(data)
    assert r"\href{https://github.com/user/port}{\underline{GitHub}}" in tex
    assert r"\href{https://fastapi.tiangolo.com}{\underline{FastAPI Docs}}" in tex


def test_project_same_url_distinct_labels_all_render():
    """Run d946bb5f: the source links the SAME featured URL from the title
    ('Live Demo'), a '(Graduation Project)' badge and a 'GitHub' row - the
    old URL-only dedupe dropped the later labels entirely. All three must
    render on the single row when the width allows it."""
    md = (
        "## Projects\n"
        "**Port Optimizer** [Live Demo](https://a.io/demo) "
        "[(Graduation Project)](https://a.io/demo) [GitHub](https://a.io/demo)"
        " | Sep 2025 - Jun 2026\n"
        "- Engineered a CP-SAT solver.\n"
    )
    tex = render_resume_tex(parse_markdown_resume(md))
    line = next(ln for ln in tex.splitlines()
                if "Port Optimizer" in ln and "Live Demo" in ln)
    assert r"\underline{Live Demo}" in line
    assert r"\underline{(Graduation Project)}" in line
    assert r"\underline{GitHub}" in line


def test_project_link_heavy_title_moves_surplus_links_to_row2():
    """Run d946bb5f follow-up: with no tech text but a too-wide title+link
    list (~124 chars), the old gate shipped one row that pushed the
    right-aligned date off the sheet. Surplus links move to row 2 (the
    user's original layout: GitHub under the project)."""
    md = (
        "## Projects\n"
        "**Alexandria Port Digital Twin: Live AIS-Fed Optimization System** "
        "[Live Demo](https://a.io/demo) [(Graduation Project)](https://a.io/demo)"
        " [GitHub](https://a.io/demo) | Sep 2025 - Jun 2026\n"
        "- Engineered a CP-SAT solver.\n"
    )
    tex = render_resume_tex(parse_markdown_resume(md))
    line = next(ln for ln in tex.splitlines()
                if "Alexandria Port Digital Twin" in ln and "Live Demo" in ln)
    assert r"\resumeSubheading{" in line
    i_title = line.index(r"\textbf{Alexandria Port Digital Twin")
    i_demo = line.index(r"\underline{Live Demo}")
    i_date = line.index("Sep 2025 - Jun 2026")
    i_grad = line.index(r"\underline{(Graduation Project)}")
    i_gh = line.index(r"\underline{GitHub}")
    # row 1 = title + first link, date column, row 2 = the surplus links
    assert i_title < i_demo < i_date < i_grad < i_gh


def test_project_link_row2_surplus_still_keeps_tech_rows_intact():
    """With tech text present, the multi-row shape is title+links row 1 and
    the tech stack row 2 exactly as before (no surplus split fires)."""
    md = (
        "## Projects\n"
        "**Alexandria Port Digital Twin: Live AIS-Fed Optimization System** "
        "[Live Demo](https://a.io/demo) [GitHub](https://a.io/demo)"
        " | OR-Tools CP-SAT | Sep 2025 - Jun 2026\n"
        "- Engineered a CP-SAT solver.\n"
    )
    tex = render_resume_tex(parse_markdown_resume(md))
    line = next(ln for ln in tex.splitlines()
                if "Alexandria Port Digital Twin" in ln and "Live Demo" in ln)
    assert r"\resumeSubheading{" in line
    i_demo = line.index(r"\underline{Live Demo}")
    i_date = line.index("Sep 2025 - Jun 2026")
    i_tech = line.index("OR-Tools CP-SAT")
    assert i_demo < i_date < i_tech


def test_long_project_title_moves_all_links_to_row2_including_single_link():
    """80-char bold title + date leaves no room on Row 1 even for one link:
    all links move to Row 2 so the date never overflows past the sheet edge."""
    for link_md in (
        "[Live Demo](https://lnkd.in/eQAfqSap) [GitHub](https://lnkd.in/eqBtncfp)",
        "[Live Demo](https://lnkd.in/eQAfqSap)",
    ):
        md = (
            "## Projects\n"
            "**Alexandria Port Digital Twin: Live AIS-Fed Optimization System (Graduation Project)** "
            f"{link_md} | Sep 2025 - Jun 2026\n"
            "- Engineered a CP-SAT solver.\n"
        )
        tex = render_resume_tex(parse_markdown_resume(md))
        line = next(ln for ln in tex.splitlines() if "Alexandria Port Digital Twin" in ln)
        assert r"\resumeSubheading{" in line
        i_date = line.index("Sep 2025 - Jun 2026")
        i_demo = line.index(r"\underline{Live Demo}")
        assert i_date < i_demo, f"link stayed on row 1 ahead of date: {line}"


def test_experience_rendering_company_beside_position():
    """Experience entries must place Role and Company side-by-side using \\resumeProjectHeading."""
    md = (
        "## Experience\n"
        "**Computer Vision & Deep Learning Trainee** | NTI | Aug 2025 - Sep 2025\n"
        "- Built 5 CV models\n"
    )
    data = parse_markdown_resume(md)
    tex = render_resume_tex(data)
    assert r"\resumeProjectHeading{\textbf{Computer Vision \& Deep Learning Trainee} $|$ \emph{NTI}}{Aug 2025 - Sep 2025}" in tex


@pytest.fixture
def cached_pdf_compile(request, monkeypatch):
    """Cache compiled PDFs by exact .tex SHA-256 for slow multi-tier tests."""
    import agent.latex_render as lr

    cache_dir = request.config.cache.mkdir("latex_pdfs")
    real_latex_to_pdf = lr.latex_to_pdf

    def _cached(tex_content: str, output_dir: Path, filename: str = "Resume.pdf",
                timeout: int = 300):
        key = hashlib.sha256(tex_content.encode("utf-8")).hexdigest()
        cached_path = cache_dir / f"{key}.pdf"
        dest_dir = Path(output_dir)
        dest_dir.mkdir(mode=0o700, parents=True, exist_ok=True)
        dest = dest_dir / filename
        if cached_path.exists() and cached_path.stat().st_size > 0:
            shutil.copyfile(cached_path, dest)
            return str(dest)
        out = real_latex_to_pdf(tex_content, dest_dir, filename, timeout=timeout)
        if out and Path(out).exists():
            tmp_cache = cache_dir / f".{key}.{os.getpid()}.{threading.get_ident()}.pdf"
            shutil.copyfile(out, tmp_cache)
            try:
                os.replace(tmp_cache, cached_path)
            except OSError:
                tmp_cache.unlink(missing_ok=True)
        return out

    monkeypatch.setattr(lr, "latex_to_pdf", _cached)
    monkeypatch.setitem(globals(), "latex_to_pdf", _cached)
    return _cached


@pytest.mark.skipif(not HAVE_PDFLATEX, reason="pdflatex not installed")
@pytest.mark.pdf_render
def test_realistic_dense_resume_ships_one_page(tmp_path, cached_pdf_compile):
    """A realistic dense technical resume (4 projects, 2 jobs, full education, 9 skills,
    summary, and all 4 certifications) must SHIP to exactly 1 page with no cutoff,
    mirroring pdf_exporter_node: plain render first, auto-compact pass when it
    overflows. (Boundary repair, request 539f7c1d Nov 8 2026: the base spacer no
    longer crams this resume onto one page by printing descenders through bold
    titles - the compact pass ships the 1-page PDF instead.)"""
    from pypdf import PdfReader
    dense_md = """# Omar Mashaly
Alexandria, Egypt | +20 100 170 1821 | omarmashaly86@gmail.com | linkedin.com/in/omar-mashaly | github.com/Omar10lfc

## Summary
AI Engineer with a strong foundation in Python, LLM/RAG systems, and multi-agent orchestration. Proven ability to design and deploy end-to-end AI solutions.

## Skills
**Programming & Scripting**: Python, SQL, Bash, Git version control
**Machine Learning & Deep Learning**: PyTorch, Hugging Face Transformers, Scikit-learn, Model fine-tuning, Neural networks
**Optimization & OR**: OR-Tools CP-SAT, combinatorial optimization, IsolationForest, anomaly detection
**LLM & Generative AI**: Retrieval-Augmented Generation (RAG), multi-agent systems, LLM orchestration, prompt engineering
**NLP & Speech**: Arabic NLP, speech recognition, text summarization, vector search, cross-encoder reranking
**AI Coding Assistants**: Hands-on use of GitHub Copilot and Claude Code to improve code quality and development speed
**Agentic AI Frameworks**: Practical experience with LangGraph (or comparable orchestration tools) for building agentic workflows
**Cloud & MLOps**: AWS, Infrastructure as Code (IaC), REST API development, model deployment, test automation, CI/CD pipeline design, DevSecOps fundamentals
**Languages**: Arabic (native), English (fluent)

## Projects
**Alexandria Port Digital Twin - Live AIS-Fed Optimization System** [GitHub](https://github.com/Omar10lfc/port-optimization) | Python, OR-Tools, AWS, FastAPI | Sep 2025 - Jun 2026
- Engineered a CP-SAT berth-allocation solver that cut average vessel wait time by 47 % versus a FCFS baseline, delivering optimal schedules within a 5 s budget for 1,533 live instances.
- Developed an IsolationForest-based disruption-detection pipeline that auto-classifies 31 disruption events across 528 days, eliminating manual retraining overhead.

**Fil-RAG-Goal: Arabic Football Q&A (Hybrid RAG)** [GitHub](https://github.com/Omar10lfc/Fil-RAG-Goal) | Python, Hugging Face, FAISS, LangGraph | Feb 2026 - Jun 2026
- Integrated BM25 and dense retrieval via weighted RRF, boosting MRR by 7 % and raising intent-classification accuracy from 70 % to 97.2 %.
- Reduced LLM inference cost by ~70 % using a two-tier Groq cascade and hardened the system with prompt-injection defenses validated by a 66-test CI pipeline.
- Utilized LangGraph to orchestrate retrieval, ranking, and answer generation agents, enabling dynamic workflow adjustments.

**Smart Lecture Assistant - Arabic Audio Understanding and Retrieval** [GitHub](https://github.com/Omar10lfc/Smart-Lecture-Assistant) | Python, Whisper, AraBART, FAISS, Gradio | Mar 2026 - May 2026
- Fine-tuned Whisper-small, decreasing Arabic transcription WER from 42.69 % to 20.61 %; doubled summarization ROUGE-L from 13.48 to 29.56 with AraBART.
- Added a cross-encoder reranker to a CAMeL-BERT + FAISS stack, raising P@1 from 0.64 to 0.86. Deployed as a Gradio Space and FastAPI service with automated testing.

**AI Resume Optimizer Agent - Multi-Agent LLM System** [GitHub](https://github.com/Omar10lfc/ai-resume-optimizer) | Python, LangGraph, Hugging Face Spaces | Dec 2025 - Jan 2026
- Designed a self-correcting multi-agent workflow that iteratively removes hallucinated skills before human sign-off, delivering polished PDFs via automated CSS styling.
- Employed LangGraph for agent orchestration, enabling seamless task routing and state management across critique, generation, and formatting modules.

## Experience
**Computer Vision & Deep Learning Trainee** | NTI | Aug 2025 - Sep 2025
- Built and evaluated five CV models across medical, agricultural, and automotive domains, achieving up to 98.6 % pixel accuracy on lane segmentation.
- Utilized GitHub Copilot to accelerate model prototyping and debugging.

**Data Science Intern (IBM Data Science Track)** | DEPI | Apr 2024 - Oct 2024
- Led end-to-end development of a clinical diagnosis system on 100K patient records; shipped an XGBoost model (96.2 % accuracy, F1 0.961).
- Implemented CI/CD pipelines with automated testing and containerized deployment, following DevSecOps best practices.

## Education
**Egypt-Japan University of Science and Technology (E-JUST)** | Alexandria | B.Sc. in Computer Science, AI & Data Science | Oct 2022 - Jun 2026

## Certifications
AWS Future AI Engineer Nanodegree - Udacity (Nov 2025)
Natural Language Processing in Python - Maven Analytics (Oct 2025)
Generative AI Summer Code Camp - ITI & NVIDIA DLI (Sep 2025)
McKinsey Forward Program (Dec 2024)
"""
    data = parse_markdown_resume(dense_md)
    base_pdf = latex_to_pdf(render_resume_tex(data), tmp_path, "dense_resume.pdf")
    assert base_pdf is not None and Path(base_pdf).exists()
    base_pages = pdf_page_count(base_pdf)
    assert base_pages and base_pages >= 1

    if base_pages == 1:
        shipped_pdf = base_pdf
    else:
        # exporter fallback: the spacing-only compact pass reclaims the overflow
        shipped_pdf = latex_to_pdf(render_resume_tex(data, compact=True),
                                   tmp_path, "dense_resume_compact.pdf")
        assert shipped_pdf is not None and Path(shipped_pdf).exists()

    reader = PdfReader(shipped_pdf)
    assert len(reader.pages) == 1
    page_text = reader.pages[0].extract_text()
    assert "AWS Future AI Engineer" in page_text
    assert "Natural Language Processing" in page_text
    assert "Generative AI Summer Code Camp" in page_text
    assert "McKinsey Forward Program" in page_text

    # and the shipped page keeps the entry-boundary floor (>=10pt): no
    # bold project title is printed through by the preceding wrapped line
    dense_title_rx = re.compile(
        r"Alexandria Port Digital Twin|Fil-RAG-Goal|Smart Lecture Assistant|AI Resume Optimizer Agent")
    bounds = [g for g, _above, line, _p in _baseline_gaps(shipped_pdf)
              if dense_title_rx.search(line)]
    assert len(bounds) >= 4, "expected all four project titles in the shipped PDF"
    assert min(bounds) >= 10.0, (
        f"shipped-page entry boundary collapsed to {min(bounds):.1f}pt")


def test_bold_label_lines_with_nested_bold_not_parsed_as_sections():
    """Verify that skill lines with multiple bold phrases (like '**Category**: text **Note**')
    are never misidentified as section headings."""
    sample = """# Jane Doe
test@example.com | 123-456-7890

## Technical Skills
**Machine Learning & Deep Learning**: Python, PyTorch, Scikit-learn
**LLM & Generative AI**: RAG, Multi-Agent Systems, **Conceptual Knowledge of LangGraph**
**Cloud & MLOps**: AWS, Docker, **Hands-on CI/CD pipeline automation**
**Languages**: Arabic (Native), English (Fluent)

## Experience
**Software Engineer** | Tech Corp | 2023 - Present
- Built scalable data pipelines
"""
    data = parse_markdown_resume(sample)
    section_titles = [s.title for s in data.sections]
    assert section_titles == ["Technical Skills", "Experience"]
    skills_sec = data.sections[0]
    assert len(skills_sec.simple_lines) == 4
    assert any("LLM & Generative AI" in ln for ln in skills_sec.simple_lines)
    assert any("Cloud & MLOps" in ln for ln in skills_sec.simple_lines)


@pytest.mark.skipif(not HAVE_PDFLATEX, reason="pdflatex not installed")
def test_universal_project_links_for_arbitrary_candidates(tmp_path):
    r"""Verify that any candidate with project links (on title line or in bullets)
    has their links formatted as clickable LaTeX \href items beside the title,
    never as bullets, and without any hardcoded names."""
    candidate_md = """# Alice Smith
alice@example.com | github.com/alicesmith | linkedin.com/in/alicesmith

## Projects
**Distributed Stream Processor** [Live Demo](https://stream.alicesmith.dev) [GitHub](https://github.com/alicesmith/stream-processor) | Go, Kafka, Docker | 2025
- Architected high-throughput event processing engine handling 100K events/sec
- Implemented fault tolerance with raft consensus

**Neural Code Search** | Python, Transformers | 2024
- [Demo](https://huggingface.co/spaces/alicesmith/code-search)
- [GitHub](https://github.com/alicesmith/neural-search)
- Built vector search engine with bi-encoder architecture

**Static Site Generator** | Rust | 2023
- Designed fast markdown parser
"""
    data = parse_markdown_resume(candidate_md)
    tex = render_resume_tex(data)

    # 1. Links from project 1 must be rendered on the header line
    assert r"\href{https://stream.alicesmith.dev}{\underline{Live Demo}}" in tex
    assert r"\href{https://github.com/alicesmith/stream-processor}{\underline{GitHub}}" in tex

    # 2. Links from project 2 (which were bullets) must be moved to header line and NOT remain as bullets
    assert r"\href{https://huggingface.co/spaces/alicesmith/code-search}{\underline{Demo}}" in tex
    assert r"\href{https://github.com/alicesmith/neural-search}{\underline{GitHub}}" in tex
    assert r"\resumeItem{Demo}" not in tex
    assert r"\resumeItem{[Demo]" not in tex

    # 3. Project 2 should only have 1 bullet item (the achievement bullet)
    proj_sec = next(s for s in data.sections if "project" in s.title.lower())
    assert len(proj_sec.entries[1].items) == 1
    assert "Built vector search engine" in proj_sec.entries[1].items[0]

    # 4. Zero references to other candidates
    assert "Omar" not in tex


def test_no_fabricated_links_for_bare_link_labels():
    r"""ANTI-FABRICATION (audit P0): a project whose bullets or title mention
    link LABELS without URLs (e.g. bare '- GitHub', 'Live Demo', 'GitHub |
    Repo') must render zero \href commands. Guessed urls.github.com/<handle>/
    <title-slug> repos are dead 404s on a recruiter's screen - worse than an
    honest absence - and violate the truthful-output contract."""
    # Bare label bullets: no URL anywhere in the source
    title, links = extract_project_links_and_title(
        raw_title="**Distributed Event Streamer** | Kafka | 2025",
        other_fields=["Kafka", "2025"],
        bullet_links=["GitHub", "Live Demo", "Repo | Code"],
    )
    assert links == [], f"fabricated links: {links}"

    # Even with a candidate contact handle available, the fallback must NOT
    # synthesize github.com/<handle>/<title-slug> (a repo that usually
    # does not exist - e.g. 'distributed-event-streamer').
    title, links = extract_project_links_and_title(
        raw_title="**AI Resume Optimizer Agent**",
        other_fields=[],
        bullet_links=["GitHub"],
    )
    assert links == [], f"fabricated links: {links}"
    assert "github.com" not in " ".join(u for _, u in links)

    # Real links still extract (control)
    title, links = extract_project_links_and_title(
        raw_title="**Real Project** [GitHub](https://github.com/real/real-project) | Python | 2025",
        other_fields=["Python", "2025"],
        bullet_links=["- Live Demo: https://real.dev/demo"],
    )
    assert ("GitHub", "https://github.com/real/real-project") in links
    assert ("Live Demo", "https://real.dev/demo") in links


def test_no_fabricated_links_in_full_render(tmp_path):
    r"""End-to-end anti-fabrication: a resume whose projects have NO links
    must compile with zero \href project links (contact-line links are the
    candidate's own and unrelated)."""
    if not HAVE_PDFLATEX:
        pytest.skip("pdflatex not installed")
    candidate_md = """# Bob Jones
bob@example.com | github.com/bobjones

## Projects
**Distributed Event Streamer** | Go, Kafka, Docker | 2025
- Architected high-throughput event processing engine handling 100K events/sec

**Neural Code Search** | Python, Transformers | 2024
- GitHub
- Live Demo
- Built vector search engine with bi-encoder architecture
"""
    data = parse_markdown_resume(candidate_md)
    tex = render_resume_tex(data)

    # Only the contact line may carry a href (github.com/bobjones);
    # project sections must carry none.
    body_start = tex.index("Projects")
    project_tex = tex[body_start:]
    assert r"\href" not in project_tex, project_tex
    assert "github.com/bobjones/distributed-event-streamer" not in tex


def test_compact_mode_injects_spacing_overrides_only_when_asked():
    """The COMPACT_BLOCK token must never leak into a compiled document:
    plain render removes it entirely; compact render swaps it for the
    spacing-only override block. Content-neutral by construction."""
    base_md = """# Jane Doe
jane@example.com | github.com/janedoe | linkedin.com/in/janedoe

## Skills
Python, Docker, Kubernetes
"""
    data = parse_markdown_resume(base_md)
    plain = render_resume_tex(data)
    compact = render_resume_tex(data, compact=True)

    assert "<!--COMPACT_BLOCK-->" not in plain
    assert "<!--COMPACT_BLOCK-->" not in compact
    assert "AUTO-COMPACT PASS" not in plain
    assert "AUTO-COMPACT PASS" in compact
    # Overrides touch spacing only - both documents carry the same body
    assert "Jane Doe" in compact and "Docker" in compact
    assert r"\renewcommand{\resumeSubheading}" in compact
    assert r"\renewcommand{\resumeSubheading}" not in plain


def test_compact_bullet_lists_get_itemsep_breathing_room():
    """Nov 16 2026 user ask: with the compact global \\setlist itemsep=0pt,
    consecutive \\resumeItem bullets sat at the bare interline gap. The
    compact block now renews \\resumeItemListStart with itemsep=1.5pt -
    scoped to the BULLET lists only; entry-title lists keep their own
    calibrated rows."""
    data = parse_markdown_resume(
        "# Jane Doe\njane@example.com\n\n## Skills\nPython, Docker\n")
    plain = render_resume_tex(data)
    compact = render_resume_tex(data, compact=True)
    itemsep_line = (r"\renewcommand{\resumeItemListStart}"
                    r"{\begin{itemize}[itemsep=1.5pt]}")
    assert itemsep_line in compact
    assert itemsep_line not in plain
    # the compact global pass stays (it is what the bullet override scopes)
    assert r"\setlist[itemize]{itemsep=0pt" in compact


def _overflow_resume_markdown() -> str:
    """Moderately-overflowing fixture: reliably exceeds one page in plain
    spacing, and the compact pass reclaims it back to a single page with
    the SAFE entry-boundary spacers (two bullets per project - the 3-bullet
    variant became a 2-page compact render after the boundary repair of
    request 539f7c1d, i.e. it is no longer moderate overflow)."""
    projects = []
    for i in range(1, 7):
        projects.append(
            f"**Project {i} - Data Processing Platform {i}** [GitHub](https://github.com/user/project-{i}) | Python, Kafka, Docker, AWS | Jan 2025 - Mar 2025\n"
            f"- Architected event-driven pipeline processing {i}0K events per second with sub-second latency\n"
            f"- Implemented fault-tolerant checkpointing reducing data loss from {i}% to 0 incidents\n\n")
    return (
        "# Jane Doe\n"
        "jane@example.com | github.com/janedoe | linkedin.com/in/janedoe\n\n"
        "## Experience\n"
        "**Senior Software Engineer** | Tech Corp | Jan 2024 - Present\n"
        "- Led migration of monolith services to domain-driven microservices serving 5M users\n"
        "- Cut p99 latency by 40 percent through cache redesign and connection pooling\n"
        "- Mentored 4 engineers through quarterly promotion-focused growth plans\n"
        "- Drove incident postmortem culture lowering repeat incidents from 8 to 1 per quarter\n\n"
        "**Software Engineer** | Startup Co | Jun 2021 - Dec 2023\n"
        "- Built multi-tenant billing system handling 50K daily transactions without errors\n"
        "- Automated release process shrinking deploy window from 3 hours to 12 minutes\n"
        "- Introduced contract testing preventing 15+ regressions across service boundaries\n"
        "- Owned on-call rotation reliability reducing pager noise by 60 percent\n\n"
        "## Skills\n"
        "- Python\n- Go\n- Java\n- Kafka\n- Docker\n- Kubernetes\n- AWS\n- GCP\n- Terraform\n"
        "- PostgreSQL\n- Redis\n- Elasticsearch\n- React\n- TypeScript\n- GraphQL\n- gRPC\n"
        "- CI/CD\n- GitOps\n- Helm\n- ArgoCD\n\n"
        + "".join(projects)
        + "## Education\n"
        "**M.S. Computer Science** | State University | 2019 - 2021\n"
        "- GPA 3.9/4.0; thesis on distributed consensus under partial network failure\n\n"
        "**B.S. Computer Science** | City College | 2015 - 2019\n"
        "- Graduated summa cum laude; teaching assistant for data structures\n\n"
        "## Certifications\n"
        "- AWS Certified Solutions Architect - Professional (2024)\n"
        "- HashiCorp Certified Terraform Associate (2024)\n"
        "- CKAD Certified Kubernetes Application Developer (2023)\n"
        "- Google Professional Cloud Architect (2023)\n"
    )


@pytest.mark.skipif(not HAVE_PDFLATEX, reason="pdflatex not installed")
@pytest.mark.pdf_render
def test_pdf_page_count_reads_compiled_pdf(tmp_path):
    base_md = ("# Jane Doe\njane@example.com | github.com/janedoe\n\n"
               "## Skills\n- Python\n- Docker\n- Kubernetes\n")
    tex = render_resume_tex(parse_markdown_resume(base_md))
    pdf = latex_to_pdf(tex, tmp_path, "single.pdf")
    assert pdf and pdf_page_count(pdf) == 1

    # Deterministic 2-pager: real content after an explicit \newpage
    two_page_tex = latex_to_pdf(
        tex.replace(
            r"\end{document}",
            "\\newpage\n\\section{Overflow Section}\n- This line lives on page two\n\\end{document}"),
        tmp_path, "double.pdf")
    assert two_page_tex and pdf_page_count(two_page_tex) == 2


_OVERFLOW_TITLE_RX = re.compile(r"Project \d+ - Data Processing Platform \d+")


def _baseline_gaps(pdf):
    """(gap, line_above, line, page) for consecutive text baselines on every
    page - the same pypdf visitor_text measurement used for the live-run
    PDF forensics (request 539f7c1d)."""
    from pypdf import PdfReader
    out = []
    for pno, page in enumerate(PdfReader(str(pdf)).pages):
        merged = {}

        def visit(text, cm, tm, fd, fs, _m=merged):
            t = (text or "").strip()
            if t:
                y = round(tm[5], 1)
                _m[y] = (_m.get(y, "") + " " + t).strip()

        page.extract_text(visitor_text=visit)
        ys = sorted(merged, reverse=True)
        for i in range(1, len(ys)):
            out.append((ys[i - 1] - ys[i], merged[ys[i - 1]], merged[ys[i]], pno))
    return out


@pytest.mark.skipif(not HAVE_PDFLATEX, reason="pdflatex not installed")
@pytest.mark.pdf_render
def test_compact_render_pulls_overflow_back_to_one_page(tmp_path, cached_pdf_compile):
    """Enforced 1-page containment (audit): the exporter must not ship an
    overflowing resume silently - the spacing-only compact pass reclaims
    moderate overflow. Content of both renders is identical."""
    md = _overflow_resume_markdown()
    data = parse_markdown_resume(md)

    base_pdf = latex_to_pdf(render_resume_tex(data), tmp_path, "base.pdf")
    base_pages = pdf_page_count(base_pdf) if base_pdf else None
    assert base_pages and base_pages >= 2, "overflow fixture must exceed one page in plain spacing"

    compact_pdf = latex_to_pdf(render_resume_tex(data, compact=True), tmp_path, "compact.pdf")
    assert compact_pdf and pdf_page_count(compact_pdf) == 1

    # Entry-boundary repair (request 539f7c1d, Nov 8 2026): with the -4pt
    # end-of-list spacer, the last wrapped bullet line printed straight
    # through the NEXT entry's bold title - measured baseline distance 7.0pt
    # vs 12.0-12.2pt for wrapped lines (visible descender overprint). Every
    # into-title boundary must stay >= 10pt in BOTH render modes.
    for pdf_name, mode in (("base.pdf", "base"), ("compact.pdf", "compact")):
        boundary_gaps = [g for g, _above, line, _p in _baseline_gaps(tmp_path / pdf_name)
                         if _OVERFLOW_TITLE_RX.search(line)]
        assert boundary_gaps, f"{mode}: fixture project titles not found in PDF extraction"
        worst = min(boundary_gaps)
        assert worst >= 10.0, (
            f"{mode}: entry boundary collapsed to {worst:.1f}pt "
            "(<10pt means descender overprint onto the bold title)")


def test_contact_block_does_not_swallow_custom_section_headings():
    """Regression: the contact header collection loop absorbed custom short
    markdown headings entirely ('## Tech Stack'), deleting that section and
    turning its content into contact details. Any markdown heading other
    than a contact-family heading now ends the header block."""
    md = ("# Jane Doe\n"
          "jane@example.com | github.com/janedoe\n\n"
          "## Tech Stack\n"
          "Go, Redis, Postgres\n")
    data = parse_markdown_resume(md)
    titles = [s.title.lower() for s in data.sections]
    assert any("stack" in t for t in titles), titles
    assert data.contact.name == "Jane Doe"
    assert "jane@example.com" in data.contact.details
    assert "Tech Stack" not in data.contact.details
    # Contact-family headings still feed the details line
    md2 = ("# Jane Doe\n"
           "## Contact\n"
           "jane@example.com | +1 123 456\n\n"
           "## Skills\n"
           "- Python\n")
    data2 = parse_markdown_resume(md2)
    assert data2.contact.name == "Jane Doe"
    assert "jane@example.com" in data2.contact.details and "+1 123 456" in data2.contact.details
    assert any("skill" in s.title.lower() for s in data2.sections)


def test_skills_section_comma_lines_stay_simple_lines():
    """Plain comma-list lines inside Skills-family sections must be simple
    lines, not comma-split header/right subheading columns. Regression:
    '## Skills\nPython, Docker, Kubernetes' parsed as an entry with
    header 'Python' and right 'Docker', lopping the tail of the list."""
    md = """# Jane Doe
jane@example.com | github.com/janedoe

## Skills
Python, Docker, Kubernetes, Kafka, Terraform
"""
    data = parse_markdown_resume(md)
    skills_sec = next(s for s in data.sections if "skill" in s.title.lower())
    assert skills_sec.simple_lines == ["Python, Docker, Kubernetes, Kafka, Terraform"]
    assert skills_sec.entries == []

    tex = render_resume_tex(data)
    assert "Kubernetes, Kafka, Terraform" in tex
    assert r"resumeProjectHeading{\textbf{Python}}{Docker" not in tex

    # Tech-stack style titles equally protected
    data2 = parse_markdown_resume("# Jane Doe\njane@example.com | github.com/janedoe\n\n## Tech Stack\nGo, Redis, Postgres\n")
    stack = next(s for s in data2.sections if "stack" in s.title.lower())
    assert stack.simple_lines == ["Go, Redis, Postgres"]


@pytest.mark.skipif(not HAVE_PDFLATEX, reason="pdflatex not installed")
@pytest.mark.pdf_render
def test_latex_arrow_encoding_never_renders_inverted_question_mark(tmp_path):
    """Arrows like '21 -> 0' or 'A --> B' must compile cleanly and never render as '¿'."""
    from pypdf import PdfReader
    md = """# Bob Developer
bob@example.com

## Experience
**Systems Engineer** | Cloud Inc | 2023 - Present
- Reduced latency from 21 -> 0 ms using in-memory cache (A -> B)
- Migrated legacy services (v1 --> v2) with zero downtime
"""
    data = parse_markdown_resume(md)
    tex = render_resume_tex(data)
    pdf = latex_to_pdf(tex, tmp_path, "arrow_test.pdf")
    assert pdf is not None
    reader = PdfReader(pdf)
    text = reader.pages[0].extract_text()
    assert "¿" not in text
    assert "21" in text


# ==========================================
# Run 868e406d regressions: dates, labels, compact spacing
# ==========================================
# Live run Nov 6 2026 (request 868e406d): the auto-compact pass collapsed
# header->bullet baselines to ~2.8pt (glyph overprint in the shipped PDF),
# a month-to-month date ('Aug - Sep 2026') was silently dropped from
# 4-field project headers, and bare link labels ('Live Demo') glued onto
# project titles.

def test_month_range_date_without_leading_year_is_recovered():
    """_DATE_RANGE_RE needs a year BEFORE the dash, so 'Aug - Sep 2026'
    ranges were dropped. They must land in the date column."""
    data = parse_markdown_resume(
        "## Projects\n"
        "**Aegis: Heat-Risk Operations Agent** | FastAPI, LangGraph | Aug - Sep 2026\n"
        "- Built the service")
    e = data.sections[0].entries[0]
    assert "Aug - Sep 2026" in e.sub_right
    assert "Aug" not in e.header and "Sep" not in e.header


def test_whole_segment_date_pops_from_four_field_headers():
    """'**Title** | Links-label | Stack | Month-to-Month 2026' headers must
    map the LAST whole-segment-is-a-date segment into sub_right, not treat
    a 4th segment as if a date segment never existed."""
    data = parse_markdown_resume(
        "## Projects\n"
        "**Fil-RAG: Football Q&A System** | Live Demo | LangChain, FAISS, BM25 | Sep 2026 - Nov 2026\n"
        "- Built it")
    e = data.sections[0].entries[0]
    assert "Sep 2026" in e.sub_right and "Nov 2026" in e.sub_right
    for field in (e.header, e.right, e.sub):
        assert "Sep 2026" not in field


def test_bare_link_labels_never_glue_onto_project_titles():
    """'**Title** Live Demo | GitHub | Stack' (labels WITHOUT URLs, live run
    868e406d) must render neither a fabricated \\href nor a glued label on
    the title - links unknown = links absent."""
    title, links = extract_project_links_and_title(
        "**Aegis: Heat-Risk Operations Agent** Live Demo",
        ["GitHub", "FastAPI, LangGraph"],
        bullet_links=["Live Demo | GitHub"])
    assert links == []
    assert "Live Demo" not in title
    assert "GitHub" not in title
    assert "Aegis: Heat-Risk Operations Agent" in title


@pytest.mark.skipif(not HAVE_PDFLATEX, reason="pdflatex not installed")
@pytest.mark.pdf_render
def test_compact_pass_renders_one_page_without_baseline_collision(tmp_path, cached_pdf_compile):
    """Run 868e406d shipped a compact PDF whose header rows printed ONTO the
    bullet lines (measured baseline gap 2.5-2.9pt). After rescaling the
    compact spacers the render must stay 1 page while keeping every pair of
    adjacent text rows at least ~6.5pt apart (10pt 'small' glyph height)."""
    from pypdf import PdfReader

    md = _overflow_resume_markdown()
    plain = latex_to_pdf(render_resume_tex(parse_markdown_resume(md)), tmp_path, "plain.pdf")
    assert plain and pdf_page_count(plain) >= 2, "collision fixture must overflow plain spacing"

    compact = latex_to_pdf(
        render_resume_tex(parse_markdown_resume(md), compact=True), tmp_path, "compact.pdf")
    assert compact and pdf_page_count(compact) == 1

    reader = PdfReader(str(compact))
    chunks = []

    def visit(text, cm, tm, font_dict, font_size):
        # pypdf reports empty separator fragments ('| |') at the page origin
        # (y=0) - not glyphs, and they'd fake a collision.
        stripped = (text or "").strip()
        if not stripped or not set(stripped) - {"|", " "}:
            return
        # pypdf 7 (Nov 15 2026 dep refresh) emits the itemize bullet glyph
        # U+2022 as its own fragment sitting ~1pt above its own line's
        # baseline; pypdf 6 folded it into the line text (verified on the
        # same compact PDF: 64 rows on 6.4.2, 74 on 7.1.0, the 10 extras
        # all lone-U+2022 markers). Not a text row - it would fake a
        # collision with its own line.
        if set(stripped) == {"\u2022"}:
            return
        chunks.append(tm[5])

    for page in reader.pages:
        page.extract_text(visitor_text=visit)

    rows = sorted({round(y, 1) for y in chunks}, reverse=True)
    min_gap = min(a - b for a, b in zip(rows, rows[1:]))
    assert min_gap >= 6.5, f"baseline collision: min gap {min_gap}pt"


# ==========================================
# Layout spec B acceptance (Nov 11 2026, pdfplumber-measured)
# ==========================================

try:
    import pdfplumber
    HAVE_PDFPLUMBER = True
except ImportError:
    HAVE_PDFPLUMBER = False


def _pdf_lines(pdf):
    """Per-page visual line ledger via pdfplumber.

    Lines cluster words whose glyph tops sit within 2.0pt (the same
    convention as the calibration scripts); baseline = top + first-word
    font size (the user-spec baseline definition). Returns one dict per
    page: the line ledger, the rightmost long section rule x1, and the
    right-half year-bearing words (candidate right-column dates).
    """
    pages = []
    with pdfplumber.open(str(pdf)) as doc:
        for page in doc.pages:
            words = page.extract_words(extra_attrs=["size"], keep_blank_chars=False)
            lines = []
            for w in sorted(words, key=lambda x: (round(x["top"], 1), x["x0"])):
                if not w["text"].strip():
                    continue
                for ln in lines:
                    if abs(ln["top"] - w["top"]) <= 2.0:
                        ln["text"] += " " + w["text"]
                        ln["x1"] = max(ln["x1"], w["x1"])
                        break
                else:
                    lines.append({"top": w["top"], "x0": w["x0"], "x1": w["x1"],
                                  "size": round(w["size"], 1), "text": w["text"]})
            for ln in lines:
                ln["baseline"] = ln["top"] + ln["size"]
            lines.sort(key=lambda l: (l["top"], l["x0"]))
            rules = [r for r in page.lines if (r["x1"] - r["x0"]) > 300]
            date_words = [w for w in words
                          if w["x0"] > 430 and re.search(r"\d{4}", w["text"])]
            pages.append({
                "lines": lines,
                "rule_x1": max((r["x1"] for r in rules), default=None),
                "date_words": date_words,
            })
    return pages


def _is_marker_line(ln):
    return ln["text"].strip() in {"•", "-", "◦", "*"}


def _layout_spec_b_markdown() -> str:
    """Fixture exercising EVERY section-tail class (rows x3, list, sub, ph):
    Professional Summary + Technical Skills + Certifications end on rows
    blocks; Experience (2 entries) ends on a bullet list; Education ends on
    a two-row header tabular; Projects ends on a bare header-only
    \\resumeProjectHeading. Contact carries linkedin+github (scheme-strip),
    bullets carry ASCII '->' arrows."""
    return (
        "# Test Candidate\n"
        "tc@example.com | +1 555 010 0100 | linkedin.com/in/testcandidate | "
        "github.com/testcandidate\n\n"
        "## Professional Summary\n"
        "ML engineer with a strong track record building end-to-end LLM/RAG "
        "pipelines, AI agents and workflow automations, and optimization "
        "solutions that cut latency and costs.\n\n"
        "## Technical Skills\n"
        "**Machine Learning & Deep Learning**: Python, SQL, PyTorch, Hugging "
        "Face Transformers, Scikit-learn, Model Fine-Tuning, Neural Networks\n"
        "**Optimization & Operations Research**: OR-Tools CP-SAT, "
        "Combinatorial Optimization, IsolationForest, Anomaly Detection\n"
        "**LLM & Generative AI**: Retrieval-Augmented Generation (RAG), "
        "Multi-Agent Systems, LLM Orchestration, Prompt Engineering\n\n"
        "## Experience\n"
        "**Computer Vision Engineer** | Tech Corp | Jan 2024 - Present\n"
        "- Built and evaluated computer-vision models across medical and "
        "automotive datasets -> shipped to production on edge devices\n"
        "- Fine-tuned detectors for real-time inference -> latency cut from "
        "60 s to under 0.5 s per image\n\n"
        "**Data Science Intern** | Data Inc | Apr 2023 - Oct 2023\n"
        "- Led development of a clinical diagnosis system -> validated on a "
        "2,195-instance held-out set with radiologists\n\n"
        "## Projects\n"
        "**Aegis: Heat-Risk Operations Agent** "
        "[Live](https://aegis.example.com) | FastAPI, LangGraph | "
        "Aug 2025 - Sep 2026\n"
        "- Engineered a FastAPI service around a 4-node LangGraph agent with "
        "bounded LLM timeouts and Pydantic safeguards\n\n"
        "**Port Digital Twin: AIS-Fed Optimization** "
        "[Code](https://port.example.com) | OR-Tools CP-SAT | "
        "Sep 2024 - Jun 2025\n"
        "- Engineered a CP-SAT berth-allocation solver cutting average "
        "vessel wait time by 47% vs the FCFS baseline\n\n"
        "**Probe Header-Only Project | Jan 2026 - Feb 2026**\n\n"
        "## Education\n"
        "**Test University of Science and Technology** | Testville\n"
        "B.Sc. in Computer Science, AI & Data Science | Oct 2022 - Jun 2026\n\n"
        "## Certifications\n"
        "**AWS Future AI Engineer**: Udacity (Nov 2025) - Certificate\n"
        "**Natural Language Processing in Python**: Maven Analytics "
        "(Oct 2025) - Certificate\n"
    )


@pytest.mark.skipif(not (HAVE_PDFLATEX and HAVE_PDFPLUMBER),
                    reason="pdflatex/pdfplumber not installed")
@pytest.mark.pdf_render
def test_layout_spec_b_acceptance(tmp_path):
    """Scripted acceptance for the layout-spec B round (Nov 11 2026).

    Every check is pdfplumber-measured on both render modes of a fixture
    that exercises all four section-tail classes (rows/list/sub/ph):

    - into-heading gap >= 9.0pt for every section heading in BOTH modes
      (the shipped defect: Certifications printed 4.6pt under the last
      Languages row);
    - compact into-heading uniformity: spread <= 1.5pt across all six
      headings regardless of how each section ends;
    - entry-title boundary gap >= 5.0pt (>= 2.5x the wrapped-line gap),
      both modes - the 539f7c1d collision floor;
    - stack/title-row -> first-bullet gap >= 0.5pt, both modes;
    - no adjacent-line collision anywhere else (gap >= 0.5pt), ignoring
      the 10pt-bullet-marker clustering artifact;
    - name top offset >= 14pt, both modes;
    - right-column dates flush with the section rules (<= 1.5pt);
    - compact render fits ONE page with the last baseline at or above the
      763.2pt bottom-margin stop;
    - displayed link text keeps no scheme while \\href keeps the full URL;
    - ASCII '->' arrows survive render and extraction;
    - bullets and rows carry \\looseness=-1 (line-shave pass only).
    """
    md = _layout_spec_b_markdown()
    data = parse_markdown_resume(md)

    base_pdf = latex_to_pdf(render_resume_tex(data), tmp_path, "lsb_base.pdf")
    comp_pdf = latex_to_pdf(render_resume_tex(data, compact=True), tmp_path,
                            "lsb_compact.pdf")
    assert base_pdf, "base render failed to compile"
    assert comp_pdf and pdf_page_count(comp_pdf) == 1, (
        "compact render must reclaim the overflow to one page")

    geoms = {"base": _pdf_lines(base_pdf), "compact": _pdf_lines(comp_pdf)}
    HEADINGS = {"professional summary", "technical skills", "experience",
                "projects", "education", "certifications"}
    # Entry-title lead-ins: bold titles (10pt) + \\small project titles (9pt)
    TITLES = ("Computer Vision Engineer", "Data Science Intern",
              "Aegis: Heat-Risk", "Port Digital Twin",
              "Probe Header-Only Project",
              "Test University of Science and Technology")
    STACKS = ("Tech Corp", "Data Inc", "FastAPI, LangGraph", "OR-Tools CP-SAT")

    for mode, pages in geoms.items():
        lines = [ln for pg in pages for ln in pg["lines"]]
        marker_tops = [ln["baseline"] for ln in lines if _is_marker_line(ln)]

        def near_marker(ln):
            return any(abs(ln["baseline"] - m) <= 4.0 for m in marker_tops)

        # -- into-heading gaps (uniform 9.3pt family, the original complaint) --
        head_gaps = []
        for i, ln in enumerate(lines):
            if (ln["text"].strip().lower() in HEADINGS
                    and ln["size"] >= 10.5 and i > 0):
                head_gaps.append(ln["baseline"] - lines[i - 1]["baseline"] - 12.0)
        assert len(head_gaps) == 6, f"{mode}: headings found = {len(head_gaps)}"
        assert min(head_gaps) >= 9.0, (
            f"{mode}: tightest heading gap {min(head_gaps):.1f}pt < 9.0")
        if mode == "compact":
            assert max(head_gaps) - min(head_gaps) <= 1.5, (
                f"{mode}: heading gaps not uniform: "
                f"{[round(g, 1) for g in head_gaps]}")

        # -- entry-title boundaries (>= 5pt, never counting the heading->first
        #    entry pair, which is the rule-to-content air) --
        for i, ln in enumerate(lines):
            if i == 0 or not any(ln["text"].startswith(t) for t in TITLES):
                continue
            prev = lines[i - 1]
            if prev["text"].strip().lower() in HEADINGS:
                continue
            gap = ln["baseline"] - prev["baseline"] - ln["size"]
            assert gap >= 5.0, (
                f"{mode}: entry boundary {gap:.1f}pt < 5.0 at "
                f"[{prev['text'][-28:]}] -> [{ln['text'][:28]}]")

        # -- stack/title-row -> first bullet (>= 0.5pt) --
        for i, ln in enumerate(lines):
            if not any(ln["text"].startswith(s) for s in STACKS):
                continue
            if i + 1 >= len(lines):
                continue
            nxt = lines[i + 1]
            if _is_marker_line(nxt) and i + 2 < len(lines):
                nxt = lines[i + 2]  # 10pt marker clustered separately
            gap = nxt["baseline"] - ln["baseline"] - nxt["size"]
            assert gap >= 0.5, (
                f"{mode}: stack boundary {gap:.1f}pt < 0.5 after "
                f"[{ln['text'][:28]}]")

        # -- no other adjacent-line collision (marker clusters excluded) --
        bad = []
        for a, b in zip(lines, lines[1:]):
            if (_is_marker_line(a) or _is_marker_line(b)
                    or near_marker(a) or near_marker(b)):
                continue
            g = b["baseline"] - a["baseline"] - b["size"]
            if g < 0.5:
                bad.append((round(g, 1), a["text"][-26:], b["text"][:26]))
        assert not bad, f"{mode}: adjacent-line collisions {bad[:4]}"

        # -- name top offset >= 14pt --
        first = pages[0]["lines"][0]
        assert first["top"] >= 14.0, f"{mode}: name top offset {first['top']:.1f}pt"

        # -- right-column dates flush with the rules (<= 1.5pt) --
        for pg in pages:
            if pg["rule_x1"] is None:
                continue
            flushed = [w for w in pg["date_words"]
                       if w["x1"] >= pg["rule_x1"] - 3.0]
            assert flushed, f"{mode}: no right-column dates on a ruled page"
            worst = max(abs(w["x1"] - pg["rule_x1"]) for w in flushed)
            assert worst <= 1.5, (
                f"{mode}: date flush off by {worst:.1f}pt "
                f"(rule x1 {pg['rule_x1']:.1f})")

    # -- compact page budget: last baseline at/above the 763.2pt stop --
    comp_last = geoms["compact"][0]["lines"][-1]
    assert comp_last["baseline"] <= 763.2, (
        f"compact last baseline {comp_last['baseline']:.1f}pt crosses the "
        "763.2pt bottom-margin stop")

    # -- link text scheme-strip (href keeps the full URL) --
    comp_tex = render_resume_tex(data, compact=True)
    assert not re.search(r"\\href\{[^}]*\}\{https?://", comp_tex), (
        "displayed link text must not carry the scheme; \\href must")
    assert "\\href{https://" in comp_tex

    # -- ASCII arrows survive render and text extraction --
    assert "->" in comp_tex
    extracted = " ".join(ln["text"] for pg in geoms["compact"] for ln in pg["lines"])
    assert "->" in extracted, "ASCII arrow lost in extraction (mojibake risk)"

    # -- line-shave pass present on bullets and rows (text untouched) --
    assert comp_tex.count(r"\looseness=-1") >= 5


@pytest.mark.skipif(not (HAVE_PDFLATEX and HAVE_PDFPLUMBER),
                    reason="pdflatex/pdfplumber not installed")
@pytest.mark.pdf_render
def test_label_rows_hang_wrapped_tails(tmp_path):
    """Scripted acceptance for the hanging-indent spacing fix (live runs
    ca102fa5 / 71f879ae, Nov 11 2026): label-row wrap tails broke
    flush-left and measured IDENTICAL to the row-to-row gap (uniform
    10.96pt dy), so "Fine-Tuning, Neural Networks" was indistinguishable
    from the next skill row. Label rows now REPLACE the list's one-entry
    \\parshape (the shape LaTeX's \\@trivlist sets - a nonempty \\parshape
    makes TeX ignore \\hangindent) with a two-entry shape: line 1 keeps
    the shipped geometry, every continuation line indents 1em.

    Every check is pdfplumber-measured on BOTH modes of the spec-B
    fixture, inside the rows blocks (Summary/Skills/Certifications) only:

    - every adjacent 9pt line pair in the same block (dy <= 11.5pt)
      indents either flush (< 1pt) or by the 1em band ([7, 13]pt) - the
      label line and prose rows stay byte-identical, no partial indents;
    - at least one true wrap exists (fixture-stale guard): a 1em-indented
      line whose previous line sits at the margin.
    """
    md = _layout_spec_b_markdown()
    data = parse_markdown_resume(md)
    ROWS_HEADINGS = {"professional summary", "technical skills",
                     "certifications"}
    for mode, compact in (("base", False), ("compact", True)):
        pdf = latex_to_pdf(render_resume_tex(data, compact=compact), tmp_path,
                           f"hang_{mode}.pdf")
        assert pdf, f"{mode}: compile failed"
        all_lines = [ln for pg in _pdf_lines(pdf) for ln in pg["lines"]]
        all_lines.sort(key=lambda l: l["top"])
        small = [ln for ln in all_lines
                 if ln["size"] <= 9.5 and not _is_marker_line(ln)]
        margin = min(ln["x0"] for ln in small)
        # walk every line; pair-scan only 9pt lines inside rows blocks
        # (after a 12pt rows heading, before the next heading)
        block = None
        prev_in_block = None
        wraps = 0
        for ln in all_lines:
            if ln["size"] >= 10.5:
                t = ln["text"].strip().lower()
                block = t if t in ROWS_HEADINGS else None
                prev_in_block = None
                continue
            if ln["size"] > 9.5 or _is_marker_line(ln):
                continue  # 10pt entry titles / bullet markers
            if block is None:
                continue
            if (prev_in_block is not None
                    and ln["top"] - prev_in_block["top"] <= 11.5):
                d = ln["x0"] - margin
                assert d < 1.0 or 7.0 <= d <= 13.0, (
                    f"{mode}: line after {prev_in_block['text'][:40]!r} "
                    f"indents {d:.2f}pt (flush or 1em only)")
                if 7.0 <= d <= 13.0:
                    assert prev_in_block["x0"] - margin < 1.0, (
                        f"{mode}: wrap after non-flush line "
                        f"{prev_in_block['text'][:40]!r}")
                    wraps += 1
            prev_in_block = ln
        assert wraps >= 1, (
            f"{mode}: no wrapped label row found - stale fixture")


# ==========================================
# Compact tiers + project date/stack glue
# (live run 28e2e56f, Nov 12 2026)
# ==========================================

def _rule_content_air(pdf):
    """Per long section rule: (baseline-dist, top-gap) of the FIRST content
    line under it, in the _pdf_lines measuring convention (baseline = glyph
    top + font size). Section headings (>= 10.5pt) are excluded; 10pt body
    lines (entry titles, right-column dates) count as content.
    """
    import pdfplumber
    out = []
    with pdfplumber.open(str(pdf)) as doc:
        page = doc.pages[0]
        rules = sorted(
            (r for r in page.lines + page.rects
             if abs(r["top"] - r["bottom"]) < 1.5 and (r["x1"] - r["x0"]) > 300),
            key=lambda r: r["top"])
        words = page.extract_words(extra_attrs=["size"])
        lines = []
        for w in sorted(words, key=lambda x: (round(x["top"], 1), x["x0"])):
            for ln in lines:
                if abs(ln["top"] - w["top"]) <= 2.0:
                    ln["words"].append(w)
                    break
            else:
                lines.append({"top": w["top"], "words": [w]})
        lines.sort(key=lambda l: (l["top"], min(x["x0"] for x in l["words"])))
        for r in rules:
            cands = [ln for ln in lines
                     if -12 < ln["top"] - r["top"] < 16
                     and max(x["size"] for x in ln["words"]) < 10.5]
            if not cands:
                continue
            ln = min(cands, key=lambda l: l["top"])
            base = max(x["top"] + x["size"] for x in ln["words"])
            out.append((round(base - r["top"], 2), round(ln["top"] - r["top"], 2)))
    return out


def test_project_stack_after_date_never_glues_into_the_date_column():
    """Live run 28e2e56f (Nov 12 2026): '**Title** | Mar 2026 - May 2026 |
    Whisper, ...' one-liners glued the tech stack INTO the date column -
    _DATE_RANGE_RE's (.+?)$ tail swallows the post-date fields - which then
    printed the whole string right-aligned 123pt past the physical page
    edge (x1=735 on a 612pt sheet, date glued to the title, stack clipped).
    The parser must route the stack to the tech column and the date to the
    date column, in both parse fields and emitted TeX."""
    md = (
        "# Candidate\n\n"
        "## Projects\n"
        "**Smart Lecture Assistant: Arabic Audio Understanding and "
        "Retrieval** | Mar 2026 - May 2026 | Whisper, AraBART, CAMeL-BERT, "
        "FAISS, Gradio, FastAPI\n"
        "- Reduced Arabic transcription error rate with fine-tuned Whisper\n\n"
        "**Port Digital Twin: Live AIS-Fed Optimization** "
        "[Live](https://x.example) | OR-Tools CP-SAT | Sep 2025 - Jun 2026\n"
        "- Engineered a CP-SAT berth-allocation solver\n\n"
        "**Fil-RAG-Goal: Arabic Football Q&A (Hybrid RAG)** "
        "| Feb 2026 - Jun 2026 | BM25, Dense Retrieval, Groq, CI Pipeline\n"
        "- Boosted retrieval relevance with weighted RRF\n"
    )
    data = parse_markdown_resume(md)
    projects = {e.header.split(":")[0]: e for e in data.sections[0].entries}

    sl = projects["Smart Lecture Assistant"]
    assert sl.right == "Whisper, AraBART, CAMeL-BERT, FAISS, Gradio, FastAPI"
    assert sl.sub_right == "Mar 2026 - May 2026"
    fr = projects["Fil-RAG-Goal"]
    assert fr.right == "BM25, Dense Retrieval, Groq, CI Pipeline"
    assert fr.sub_right == "Feb 2026 - Jun 2026"
    # control: the stack-before-date shape keeps its (already-working) routing
    port = projects["Port Digital Twin"]
    assert port.right == "OR-Tools CP-SAT"
    assert port.sub_right == "Sep 2025 - Jun 2026"

    tex = render_resume_tex(data)
    assert (r"\resumeSubheading{\textbf{Smart Lecture Assistant: Arabic Audio "
            r"Understanding and Retrieval}}{Mar 2026 - May 2026}"
            r"{Whisper, AraBART, CAMeL-BERT, FAISS, Gradio, FastAPI}{}") in tex
    assert (r"\resumeSubheading{\textbf{Fil-RAG-Goal: Arabic Football Q\&A "
            r"(Hybrid RAG)}}{Feb 2026 - Jun 2026}{BM25, Dense Retrieval, Groq, CI "
            r"Pipeline}{}") in tex
    glued = re.findall(r"\}\{[^{}]*\d{4}[^{}]*\|[^{}]*\}", tex)
    assert not glued, f"date argument still carries glued fields: {glued[:2]}"

    # Last line of defense: a sub_right that still carries "| fields" (the
    # 3-header-line path) is split at emission - clean date argument, stack
    # into the heading line - so nothing prints off the page.
    glue_md = (
        "# Candidate\n\n"
        "## Projects\n"
        "**Glue Probe: Title Only**\n"
        "Somewhere\n"
        "Mar 2026 - May 2026 | Redis, FastAPI\n"
        "- Did a thing\n"
    )
    gtex = render_resume_tex(parse_markdown_resume(glue_md))
    assert (r"\resumeProjectHeading{\textbf{Glue Probe: Title Only} $|$ "
            r"\emph{Redis, FastAPI}}{Mar 2026 - May 2026}") in gtex


@pytest.mark.skipif(not (HAVE_PDFLATEX and HAVE_PDFPLUMBER),
                    reason="pdflatex/pdfplumber not installed")
@pytest.mark.pdf_render
def test_compact_tier1_airy_restores_rule_air_inside_the_page_budget(tmp_path):
    """Run 28e2e56f (Nov 12 2026): the tight tier-2 values left ~2.2pt of
    visible ink under EVERY section rule, with first content lines' glyph
    boxes printed up INTO the rule band (top gaps of -0.4 to -0.95pt).
    Tier 1 'airy' restores ~3pt per section (list-start glue -1.0pt,
    after-rule -4.0pt paired with the tier-dependent -2pt rule pull-up,
    Nov 16 2026; formerly -6.0pt) and render_compact_tiers adopts it
    whenever the render stays one page and the last baseline stops above
    the 763.2pt bottom-margin line. The spec-B fixture has that slack, so
    the airy tier must win and lift every rule-to-content distance."""
    data = parse_markdown_resume(_layout_spec_b_markdown())
    tiered = render_compact_tiers(data, tmp_path, "Optimized_Resume.pdf")
    assert tiered and tiered["tier"] == 1, (
        f"expected the airy tier on a slack-rich fixture, got {tiered}")
    assert pdf_page_count(tiered["pdf_path"]) == 1
    last = pdf_last_baseline(tiered["pdf_path"])
    assert last is not None and last <= 763.2, (
        f"airy tier adopted past the bottom-margin stop: {last:.1f}pt")
    air = _rule_content_air(tiered["pdf_path"])
    assert len(air) == 6, f"section rules found: {len(air)}"
    assert min(d for d, _ in air) >= 12.0, f"rule air still tight: {air}"
    assert min(g for _, g in air) >= 1.0, (
        f"first content line still overlaps the rule band: {air}")
    # adoption contract: winner copied onto the shipped name, probes gone
    assert (tmp_path / "Optimized_Resume.pdf").exists()
    assert not list(tmp_path.glob("__compact_tier*"))


def test_compact_probe_names_are_unique(tmp_path):
    """The compact ladder's probe paths come from ``mkstemp`` - request-scoped
    and collision-free if two renders share an output dir."""
    captured = []

    def fake_latex(tex, output_dir, filename):
        captured.append(filename)
        out = Path(output_dir) / filename
        out.write_bytes(b"%PDF-fake")
        return str(out)

    def fake_pages(path):
        match = re.search(r"__compact_tier(\d+)_", Path(path).name)
        return 2 if match and match.group(1) == "1" else 1

    def fake_baseline(path):
        match = re.search(r"__compact_tier(\d+)_", Path(path).name)
        return 500.0 if match and match.group(1) == "1" else 700.0

    got = render_compact_tiers(
        parse_markdown_resume(SAMPLE),
        tmp_path,
        "out.pdf",
        compile_probe=fake_latex,
        page_counter=fake_pages,
        baseline_measurer=fake_baseline,
    )
    assert got
    assert len(captured) >= 2
    assert all(name.startswith("__compact_tier") for name in captured)
    assert len(captured) == len(set(captured))


@pytest.mark.skipif(not (HAVE_PDFLATEX and HAVE_PDFPLUMBER),
                    reason="pdflatex/pdfplumber not installed")
@pytest.mark.pdf_render
def test_compact_tier_falls_back_to_balanced_when_airy_crosses_the_stop(tmp_path, cached_pdf_compile):
    """The airy tier costs ~+18pt/page; on a page-full resume it would push
    the last baseline past the 763.2pt bottom-margin stop (or onto a second
    page), so the decision must fall back to the balanced tier-2 (run
    03a3ffc1, Nov 12 2026: the old tight floor shipped ~0.2pt of ink under
    every rule - the user's 'no minimal space' defect - while its
    after-rule lever sat a full point past the base template's for no page
    gain on most resumes; since the Nov 16 2026 rule pull-ups the levers
    read after-rule -5.5pt floor / -5.5pt balanced / -4.0pt airy with
    pull-ups -3.0pt / -2.0pt / -2.0pt - the tier steps live in the
    pull-up, the after-rule values position content). The balanced tier
    is adopted whenever it yields one page; the floor tier-3 remains the
    last resort for resumes even the balanced tier cannot hold. The
    balanced tier must also stay bounded: its rule-to-content air must not
    inherit the airy values."""
    data = parse_markdown_resume(_overflow_resume_markdown())
    tiered = render_compact_tiers(data, tmp_path, "Optimized_Resume.pdf")
    assert tiered and tiered["tier"] == 2, (
        f"expected the balanced tier fallback, got {tiered and tiered['tier']}")
    assert pdf_page_count(tiered["pdf_path"]) == 1
    last = pdf_last_baseline(tiered["pdf_path"])
    assert last is not None and last <= 774.0, (
        f"balanced tier regressed past the block bottom: {last:.1f}pt")
    air = _rule_content_air(tiered["pdf_path"])
    assert min(d for d, _ in air) <= 14.0, f"tier-2 unexpectedly airy: {air}"
    assert not list(tmp_path.glob("__compact_tier*"))


def test_compact_floor_tier3_keeps_the_tight_values():
    """The floor tier-3 (the former tight values, run 28e2e56f's fallback)
    must keep the -1.5pt glue and the -3.0pt rule pull-up / -5.5pt
    after-rule pair (sum -8.5pt, the historic content offset, Nov 16
    2026) for resumes even the balanced tier cannot hold on one page -
    checked at the tex level so the floor's contract is pinned without a
    compile."""
    tex = render_resume_tex(parse_markdown_resume("# T\n\n## Skills\n\n- x\n"),
                            compact=True, compact_tier=3)
    assert r"before=\vspace{-1.5pt}" in tex
    assert r"\vspace{-3.0pt}\titlerule \vspace{-5.5pt}" in tex


def _bullet_break_markdown() -> str:
    """Fixture for the ragged-right bullet-break regression (live run
    e9f5c016, Nov 16 2026): both bullets are far longer than one line, so
    under the old global \\raggedright + \\looseness=-1 break pattern the
    first lines printed at 15-40% of the measure ('Built and evaluated'
    alone on line 1)."""
    return (
        "# Test Candidate\n"
        "tc@example.com | +1 555 010 0100\n\n"
        "## Experience\n"
        "**Computer Vision & Deep Learning Trainee** | NTI | Aug - Sep 2025\n"
        "- Built and evaluated 5 computer vision models across medical, "
        "agricultural, and automotive domains in a 90-hour intensive "
        "program: achieved 90% classification accuracy detecting pneumonia "
        "from chest X-rays (CNN), 0.79 Dice score segmenting brain tumors "
        "(U-Net), 94% accuracy classifying crop diseases (CNN + VGG16 "
        "transfer learning), and 98.6% pixel accuracy on multi-class "
        "road-lane segmentation.\n"
        "- Fine-tuned a YOLOv11n model for real-time license-plate "
        "detection, achieving 94.8% mAP@50 and 1.7ms inference latency per "
        "frame across a 2,195-instance validation set with class-imbalance "
        "constraints on the training splits.\n"
    )


@pytest.mark.skipif(not (HAVE_PDFLATEX and HAVE_PDFPLUMBER),
                    reason="pdflatex/pdfplumber not installed")
@pytest.mark.pdf_render
def test_bullet_first_lines_print_full_width_after_raggedright_removal(tmp_path):
    """Run e9f5c016 (Nov 16 2026): the template's inherited global
    \\raggedright made every body line ragged, and combined with
    \\resumeItem's \\looseness=-1 line-shave pass TeX reshaped the break
    pattern into ultra-short first lines - the NTI bullet printed 'Built
    and evaluated' alone on line 1 at 15% of the measure, on all seven
    bullets of the live render. Removing the global ragged-right (body
    justified again; the scoped \\raggedright inside the header/section
    macros stays) makes \\looseness=-1 work as layout spec A intended:
    every multi-line bullet's first line must print full-width."""
    md = _bullet_break_markdown()
    tex = render_resume_tex(parse_markdown_resume(md), compact=True,
                            compact_tier=3)
    # the fix lives in the base template: no standalone ragged-right line
    # may remain (the scoped header/section occurrences must survive).
    assert not re.search(r"^\\raggedright\s*$", tex, re.MULTILINE), (
        "a standalone \\raggedright line is back in the rendered tex")
    assert r"\scshape\raggedright\large" in tex

    pdf = latex_to_pdf(tex, tmp_path, "bullets.pdf")
    assert pdf is not None and pdf_page_count(pdf) == 1
    pages = _pdf_lines(pdf)
    margin = pages[0]["rule_x1"]
    assert margin, "no section rule found - stale fixture"
    BULLETS = ("Built and evaluated 5 computer vision",
               "Fine-tuned a YOLOv11n model")
    checked = 0
    for ln in pages[0]["lines"]:
        stripped = ln["text"].replace(" ", "")
        for prefix in BULLETS:
            if stripped.startswith(prefix.replace(" ", "")):
                # justification must fill the line to the measure (space
                # compression may merge words in extraction, hence the
                # space-stripped match)
                assert ln["x1"] >= margin - 2.5, (
                    f"bullet first line ends at x1={ln['x1']:.1f} of a "
                    f"{margin:.1f}pt margin - the ragged break is back: "
                    f"[{ln['text'][:40]}]")
                checked += 1
    assert checked == len(BULLETS), (
        f"expected {len(BULLETS)} wrapped bullet first lines, matched {checked}")


@pytest.mark.skipif(not (HAVE_PDFLATEX and HAVE_PDFPLUMBER),
                    reason="pdflatex/pdfplumber not installed")
@pytest.mark.pdf_render
def test_section_rule_pullup_opens_rule_to_content_air_at_zero_page_cost(tmp_path):
    """Run e9f5c016 (Nov 16 2026): content sat 0.0-1.7pt under every
    section rule (the user's 'text glued to the header' report) while
    ~16pt of air sat between each heading and its rule. The fix lifts the
    rule up inside the heading block with every tier's after-rule value
    compensating (pull-up + after-rule = the historic content offset, so
    content keeps its position) at ZERO page-height cost. Second pass
    same day (live run af7f9480, tier 2): the first -4pt lift left only
    ~3.5-4.1pt of ink between heading and rule - the user's 'the space
    between the section header and the ruler need to be separated a
    bit' - so the pull-up is tier-dependent (-2pt airy tiers, -3pt this
    floor): heading ink air rises to ~4.6-5.3pt here while the
    rule-to-content air stays >= 2pt."""
    import pdfplumber

    data = parse_markdown_resume(_overflow_resume_markdown())
    pdf = latex_to_pdf(render_resume_tex(data, compact=True, compact_tier=3),
                       tmp_path, "floor.pdf")
    assert pdf is not None and pdf_page_count(pdf) == 1
    air = _rule_content_air(pdf)
    assert len(air) >= 4, f"section rules found: {len(air)}"
    assert min(g for _, g in air) >= 2.0, (
        f"content still glued to a rule (top-gap < 2.0pt): {air}")
    # the pull-up must be visible: heading top -> rule distance well under
    # the pre-change ~16pt band
    with pdfplumber.open(str(pdf)) as doc:
        page = doc.pages[0]
        rules = sorted(r["top"] for r in page.lines + page.rects
                       if abs(r["top"] - r["bottom"]) < 1.5
                       and (r["x1"] - r["x0"]) > 300)
        words = page.extract_words(extra_attrs=["size"])
        head_tops = [w["top"] for w in words if w["size"] >= 10.5]
        dists = []
        for rt in rules:
            above = [t for t in head_tops if t < rt - 0.15]
            if above:
                dists.append(rt - max(above))
        assert len(dists) >= 4, f"heading->rule pairs found: {len(dists)}"
        assert max(dists) <= 16.0, (
            f"rule not pulled up into the heading air (max dist "
            f"{max(dists):.1f}pt, pre-change ~16pt): {dists}")


@pytest.mark.skipif(not (HAVE_PDFLATEX and HAVE_PDFPLUMBER),
                    reason="pdflatex/pdfplumber not installed")
@pytest.mark.pdf_render
def test_full_pages_never_print_below_the_sheet_edge(tmp_path):
    """Run 124f40cb (Nov 12 2026): the template's +1.8in textheight with the
    -0.75in topmargin put the text block bottom at 798.6pt - 6.6pt PAST the
    792pt letter sheet edge (\the\textheight-probed). A page-full base
    render printed its last line half off the paper (the 4th certification
    row's glyph tops were the only visible part, last baseline 798.75)
    while the page count still said '1 page', so the compact containment
    never engaged - TeX had room, the paper did not. After the sheet-edge
    cap (block bottom 776pt in both modes) every glyph of every render
    must end well inside the physical edge."""
    import pdfplumber

    data = parse_markdown_resume(_overflow_resume_markdown())
    renders = [("base", {}), ("compact_balanced", {"compact": True,
                                                   "compact_tier": 2}),
               ("compact_floor", {"compact": True, "compact_tier": 3})]
    for label, kwargs in renders:
        pdf = latex_to_pdf(render_resume_tex(data, **kwargs),
                           tmp_path, f"{label}.pdf")
        assert pdf is not None and Path(pdf).exists()
        with pdfplumber.open(pdf) as doc:
            for page in doc.pages:
                bots = [w["bottom"] for w in page.extract_words()]
                assert bots, f"{label}: page without text"
                worst = max(bots)
                assert worst <= 786.0, (
                    f"{label}: glyphs print to {worst:.1f}pt on a "
                    f"{page.height:.0f}pt sheet - "
                    f"{worst - 786.0:.1f}pt into the clip zone")


@pytest.mark.skipif(not (HAVE_PDFLATEX and HAVE_PDFPLUMBER),
                    reason="pdflatex/pdfplumber not installed")
@pytest.mark.pdf_render
def test_long_project_heading_stays_within_page_margin(tmp_path):
    """Live run regression: 80-char project title + Live Demo + GitHub + date
    previously pushed 'Jun 2026' to x1=627.4 on a 612pt page."""
    import pdfplumber

    md = (
        "# Candidate Name\n"
        "candidate@example.com\n\n"
        "## Projects\n"
        "**Alexandria Port Digital Twin: Live AIS-Fed Optimization System (Graduation Project)** "
        "[Live Demo](https://lnkd.in/eQAfqSap) [GitHub](https://lnkd.in/eqBtncfp) | Sep 2025 - Jun 2026\n"
        "- Engineered a CP-SAT berth-allocation solver.\n\n"
        "## Projects Extra\n"
        "**Extremely Long Enterprise Multi-Tenant Distributed Observability and Real-Time Telemetry Platform v2** "
        "[Live Demo](https://a.io/d) | Sep 2025 - Jun 2026\n"
        "- Built distributed tracing pipeline.\n"
    )
    pdf = latex_to_pdf(render_resume_tex(parse_markdown_resume(md), compact=True, compact_tier=2),
                       tmp_path, "overflow_check.pdf")
    assert pdf is not None
    with pdfplumber.open(pdf) as doc:
        p = doc.pages[0]
        rules = [r for r in p.lines if (r["x1"] - r["x0"]) > 300]
        margin = max(r["x1"] for r in rules) if rules else p.width - 28.0
        for w in p.extract_words():
            assert w["x1"] <= margin + 1.5, f"word overflowed right margin ({margin:.1f}): {w}"


def test_pdflatex_subprocess_is_serialized_across_concurrent_calls(monkeypatch, tmp_path):
    """Item 7: serialize only the pdflatex subprocess call so xdist/concurrent callers
    never corrupt MiKTeX state while running other steps in parallel."""
    import concurrent.futures
    import threading
    import time
    import agent.latex_render as lr

    active = 0
    max_active = 0
    counter_lock = threading.Lock()

    def fake_run(cmd, cwd, timeout=120, env=None):
        nonlocal active, max_active
        with counter_lock:
            active += 1
            max_active = max(max_active, active)
        try:
            time.sleep(0.05)
            (cwd / "resume.pdf").write_bytes(b"%PDF-1.4\n%%EOF\n")
            return 0, "ok"
        finally:
            with counter_lock:
                active -= 1

    monkeypatch.setattr(lr, "HAVE_PDFLATEX", True)
    monkeypatch.setattr(lr, "PDFLATEX_PATH", "pdflatex")
    monkeypatch.setattr(lr, "_run", fake_run)

    with concurrent.futures.ThreadPoolExecutor(max_workers=4) as pool:
        futs = [
            pool.submit(latex_to_pdf, "\\documentclass{article}\\begin{document}x\\end{document}", tmp_path / str(i), f"out_{i}.pdf")
            for i in range(4)
        ]
        results = [f.result() for f in futs]

    assert all(r is not None for r in results)
    assert max_active == 1, f"Expected serialized pdflatex calls, observed max_active={max_active}"


def test_pdflatex_cross_process_lock_skipped_on_posix_unless_forced(monkeypatch):
    """Linux TeX Live needs no cross-process file lock unless PDFLATEX_SERIALIZE_LOCK=1."""
    import agent.latex_render as lr

    monkeypatch.setattr(lr.os, "name", "posix")
    monkeypatch.delenv("PDFLATEX_SERIALIZE_LOCK", raising=False)
    opened = []
    monkeypatch.setattr("builtins.open", lambda *a, **kw: opened.append(a))
    with lr._pdflatex_lock():
        pass
    assert opened == []


@pytest.mark.parametrize("header_line", [
    "RAG Engine | Python, FastAPI, FAISS | [GitHub](https://github.com/janedoe/rag) | Jan 2024 - Mar 2024",
    "RAG Engine | [GitHub](https://github.com/janedoe/rag) | Python, FastAPI, FAISS | Jan 2024 - Mar 2024",
])
def test_project_four_field_headers_preserve_tech_link_and_date(header_line):
    """Both 4-field project orderings (tech before link and link before tech)
    must keep the tech stack, hyperlink, and date in render_resume_tex."""
    md = (
        "# Jane Doe\njane@example.com\n\n"
        "## Projects\n"
        f"{header_line}\n"
        "- Built hybrid retrieval over 500k docs.\n"
    )
    tex = render_resume_tex(parse_markdown_resume(md))
    assert "Python, FastAPI, FAISS" in tex
    assert r"\href{https://github.com/janedoe/rag}{\underline{GitHub}}" in tex
    assert "Jan 2024 - Mar 2024" in tex





