"""BB2 (Nov 14 2026): the HTML/CSS renderer printed by headless Chromium.

Layers:
- PURE-STRING structure tests (always run, no browser): section/entry
  rendering for every section class the LaTeX path renders, XSS escaping,
  the strict network isolation (no external fetchable URL by construction
  + the CSP meta), the contact-link classification, the per-kind semantic
  corrections ported from the LaTeX renderer (project date/tech/links +
  glue defense, experience role/company swap, education rows), the
  density CSS ladder, and the anti-fabrication link rule.
- THEME tests (round 14, always run): themes are pure CSS-variable sets
  over fonts/colors/heading decoration - never sizes (the density ladder
  stays the size authority) - classic reproducing the round-12 look,
  unknown values falling back to it, and the ADOPTED page html persisted
  as the Optimized_Resume.html preview artifact (empty for LaTeX runs).
- MEASURED-LOOP logic tests (fake measurer, always run): the density-tier
  ladder's contract mirrors the LaTeX tier pass - winner copied onto the
  shipped filename, losing probes unlinked, the bottom-stop gate on tier
  1, None when no tier fits one page.
- ENGINE-SELECTION tests (faked engines, always run): export_documents
  routes by config.RESUME_RENDERER (auto/html/latex) with graceful
  fallbacks; the render_engine stamp rides the return dict in every case.
- SCRIPTED ACCEPTANCE (skipif no browser/pdfplumber): the SAME fixture
  family the LaTeX acceptance test uses, pdfplumber-measured - one page,
  the name/heading/boundary floors, the bottom stop, ATS-safe text
  extraction (keywords, '->' arrows, scheme-stripped link text), and the
  density ladder reclaiming a long fixture to one page.
"""
import concurrent.futures
import re
from pathlib import Path

import pytest

import agent
from agent.document_export import (
    ChromiumRenderEngine,
    LatexRenderEngine,
    PdfGeometryError,
    Xhtml2PdfFallbackEngine,
    export_documents,
)
from agent.html_render import (
    HTML_RENDERER_VERSION,
    _DENSITY_VARS,
    _entry_head_rows,
    _inline,
    _simple_rows,
    html_to_pdf,
    render_density_tiers,
    render_resume_html,
)
from agent.latex_render import HAVE_PDFLATEX
from agent.nodes import pdf_exporter as _exporter
from agent.pdf_verify import pdf_page_count
from agent.resume_parser import Entry, parse_markdown_resume

try:
    import pdfplumber
    HAVE_PDFPLUMBER = True
except ImportError:
    HAVE_PDFPLUMBER = False

from agent.html_render import BROWSER_PATH, HAVE_BROWSER  # noqa: E402


SPEC_B_MD = (
    "# Test Candidate\n"
    "tc@example.com | +1 555 010 0100 | linkedin.com/in/testcandidate | "
    "github.com/testcandidate\n\n"
    "## Professional Summary\n"
    "ML engineer with a strong track record building end-to-end LLM/RAG "
    "pipelines, AI agents and workflow automations.\n\n"
    "## Technical Skills\n"
    "**Machine Learning & Deep Learning**: Python, SQL, PyTorch, Hugging "
    "Face Transformers, Scikit-learn, Model Fine-Tuning, Neural Networks\n"
    "**LLM & Generative AI**: RAG, Multi-Agent Systems, LLM Orchestration, "
    "Prompt Engineering\n\n"
    "## Experience\n"
    "**Computer Vision Engineer** | Tech Corp | Jan 2024 - Present\n"
    "- Built and evaluated computer-vision models across medical and "
    "automotive datasets -> shipped to production on edge devices\n\n"
    "**Data Science Intern** | Data Inc | Apr 2023 - Oct 2023\n"
    "- Led development of a clinical diagnosis system -> validated on a "
    "2,195-instance held-out set with radiologists\n\n"
    "## Projects\n"
    "**Aegis: Heat-Risk Operations Agent** "
    "[Live](https://aegis.example.com) | FastAPI, LangGraph | "
    "Aug 2025 - Sep 2026\n"
    "- Engineered a FastAPI service around a 4-node LangGraph agent with "
    "bounded LLM timeouts\n\n"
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


# ---------------------------------------------------------------------------
# Structure (pure string work - no browser needed)
# ---------------------------------------------------------------------------


def _specb_html(density: int = 0) -> str:
    return render_resume_html(parse_markdown_resume(SPEC_B_MD),
                              density=density)


def test_render_resume_html_sections_and_entries():
    page = _specb_html()
    assert page.count("<section>") == 6  # summary, skills, exp, projects, edu, certs
    assert page.count('class="eh"') == 7  # 2 exp + 3 projects + 2 edu rows
    assert page.count("<li>") == 4  # bullets
    assert page.count('class="row"') == 5  # summary prose + 2 skills + 2 certs
    assert "Professional Summary" in page  # uppercased by CSS text-transform
    assert "Test Candidate" in page


def test_render_resume_html_carries_strict_csp_and_no_external_fetchables():
    """Network isolation by construction: system font stacks only, no
    <img>/<link>/src/@import, and the CSP meta fails any leak closed."""
    page = _specb_html()
    assert "Content-Security-Policy" in page and "default-src 'none'" in page
    assert "<script" not in page and "<img" not in page
    assert 'src=' not in page and "@import" not in page and "<link" not in page
    # the ONLY allowed fetch style is inline (<style> / style="")
    assert "<style>" in page


def test_html_escapes_untrusted_content_and_rejects_evil_hrefs():
    md = (
        "# Jane <script>alert(1)</script>Roe\n"
        "a@b.co | <a hrefx=x>[Click](javascript:alert(1))</a>\n\n"
        "## Summary\n"
        "Built <b>things</b> & \"quotes\" [Fake](javascript:alert(2)) end\n"
    )
    page = render_resume_html(parse_markdown_resume(md))
    assert "<script>" not in page
    assert "&lt;script&gt;" in page
    assert "&amp;" in page and "&quot;" in page
    # javascript: targets never become hrefs - the label renders as text
    assert 'href="javascript:' not in page


def test_inline_links_and_bare_urls():
    # markdown link: full URL in href, scheme-stripped display text
    got = _inline("see [Live](https://aegis.example.com/x) now")
    assert '<a href="https://aegis.example.com/x">Live</a>' in got
    # bare URL: href full, display scheme-stripped
    got = _inline("at https://github.com/jane/x projects")
    assert '<a href="https://github.com/jane/x">github.com/jane/x</a>' in got
    # mailto-schemeless email (the CONTACT renderer classifies bare emails;
    # inline body text keeps them plain - LaTeX parity)
    got = _inline("mail jane@doe.dev thanks")
    assert "jane@doe.dev" in got and "mailto" not in got
    # bold/italic/code markers stripped, ASCII arrows kept (ATS extraction)
    got = _inline("**Bold** *em* `code` a -> b")
    assert "<b>" not in got and "**" not in got and "`" not in got
    assert "a -&gt; b" in got


def test_contact_link_classification():
    page = _specb_html()
    # email -> mailto; linkedin/github bare domains -> https hrefs with
    # scheme-stripped display text
    assert '<a href="mailto:tc@example.com">tc@example.com</a>' in page
    assert ('<a href="https://linkedin.com/in/testcandidate">'
            "linkedin.com/in/testcandidate</a>") in page
    assert ('<a href="https://github.com/testcandidate">'
            "github.com/testcandidate</a>") in page
    assert "+1 555 010 0100" in page  # plain text (phone)


def test_contact_huggingface_co_linked():
    """Run d946bb5f: huggingface.co shipped as plain text while
    linkedin/github linked - the TLD set must include .co (parity with
    the LaTeX contact renderer)."""
    md = ("Jane Doe\n"
          "huggingface.co/janedoe | github.com/janedoe\n"
          "## Technical Skills\n"
          "Python\n")
    page = render_resume_html(parse_markdown_resume(md))
    assert '<a href="https://huggingface.co/janedoe">huggingface.co/janedoe</a>' in page


def test_contact_title_line_under_name():
    """Nov 16 2026 user ask: the professional title renders on its own
    line under the name (a .contact div between the h1 and the details
    row) instead of gluing into the contact row."""
    md = ("Omar Mashaly\n"
          "AI/ML Engineer\n"
          "omar@example.com | github.com/omar\n"
          "## Technical Skills\n"
          "Python\n")
    page = render_resume_html(parse_markdown_resume(md))
    i_h1 = page.index("<h1>Omar Mashaly</h1>")
    i_title = page.index('<div class="contact">AI/ML Engineer</div>')
    i_details = page.index("omar@example.com")
    assert i_h1 < i_title < i_details


def test_project_row_semantics():
    """The LaTeX port: date/tech-stack disambiguation, links extracted from
    title/fields/bullets (anti-fabrication: only REAL links render), and
    the pipe-glue defense."""
    data = parse_markdown_resume(SPEC_B_MD)
    projects = next(s for s in data.sections
                    if "project" in s.title.lower())
    rows = _entry_head_rows(projects.entries[0], "projects")
    left, date = rows[0]
    assert "Aegis: Heat-Risk Operations Agent" in left
    assert '<a href="https://aegis.example.com">Live</a>' in left
    assert "FastAPI, LangGraph" in left
    assert date == "Aug 2025 - Sep 2026"
    # header-only project: date parsed from the glued title field
    rows3 = _entry_head_rows(projects.entries[2], "projects")
    left3, date3 = rows3[0]
    assert "Probe Header-Only Project" in left3
    assert date3 == "Jan 2026 - Feb 2026"
    # anti-fabrication: a bare 'GitHub' label with no URL renders no anchor
    md = ("# J\n\n## Projects\n**Solo Tool** Live Demo | GitHub | Jan 2026\n"
          "- Used Python\n")
    page = render_resume_html(parse_markdown_resume(md))
    assert "Solo Tool" in page and "<a" not in page.split("Projects")[1]


def test_project_glue_defense():
    """Run 28e2e56f: a date column carrying '| more fields' once printed
    right-aligned and ran off the sheet - the date splits at the pipe."""
    entry = parse_markdown_resume(
        "# J\n\n## Projects\n**Tool** Jan 2026 - Feb 2026 | Docker\n- x\n"
    ).sections[0].entries[0]
    rows = _entry_head_rows(entry, "projects")
    left, date = rows[0]
    assert date == "Jan 2026 - Feb 2026"
    assert "Docker" in left  # the remainder became the tech stack


def test_experience_role_company_swap():
    """The role keyword decides which line is the role (ported from the
    LaTeX renderer's experience branch). Date cell parity with the LaTeX
    path is parser-owned and pinned by the spec-B acceptance test."""
    entry = parse_markdown_resume(
        "# J\n\n## Experience\n**Acme Corp** | New York\n"
        "Software Engineer | Mar 2024 - Present\n- Did things\n"
    ).sections[0].entries[0]
    rows = _entry_head_rows(entry, "experience")
    left, date = rows[0]
    assert "<b>Software Engineer</b>" in left
    assert "<em>Acme Corp</em>" in left
    assert "(New York)" in left
    assert date == entry.sub_right


def test_education_and_generic_rows():
    data = parse_markdown_resume(SPEC_B_MD)
    edu = next(s for s in data.sections if "education" in s.title.lower())
    rows = _entry_head_rows(edu.entries[0], "education")
    assert rows[0] == ("<b>Test University of Science and Technology</b>",
                       "Testville")
    assert rows[1] == ("B.Sc. in Computer Science, AI &amp; Data Science", "")
    # generic section kinds: single row when no sub fields, two rows with
    # them (hand-built entries - the generic classification of the SHARED
    # parser is the LaTeX path's contract, already pinned there)
    rows = _entry_head_rows(Entry(header="Best Paper", right="2025"),
                            "awards")
    assert rows == [("<b>Best Paper</b>", "2025")]
    rows = _entry_head_rows(
        Entry(header="X", right="R", sub="S", sub_right="SR"), "awards")
    assert rows == [("<b>X</b>", "R"), ("S", "SR")]


def test_simple_rows_label_semantics():
    rows = _simple_rows([
        "**ML & DL**: PyTorch, SQL",
        "Plain skill line without a label",
        "**Cert**: Udacity (Nov 2025) - Certificate",
    ])
    assert rows[0][0] is True
    assert '<span class="lbl">ML &amp; DL:</span>' in rows[0][1]
    assert rows[1][0] is False
    assert rows[1][1] == "Plain skill line without a label"
    assert rows[2][0] is True


def test_density_css_ladder():
    """Tiers tighten monotonically; unknown tier falls back to base."""
    base = _DENSITY_VARS[0]
    for tier in (1, 2, 3):
        v = _DENSITY_VARS[tier]
        assert float(v["fs"].rstrip("pt")) < float(base["fs"].rstrip("pt"))
        assert float(v["secgap"].rstrip("pt")) < float(
            base["secgap"].rstrip("pt"))
    assert "--fs:10pt" in render_resume_html(
        parse_markdown_resume(SPEC_B_MD), density=99)


def test_empty_section_dropped_and_unicode_preserved():
    md = ("# José Muñoz\nj@x.co\n\n## Empty Section\n\n"
          "## Summary\nCut latency by 47% — shipped ✓\n")
    page = render_resume_html(parse_markdown_resume(md))
    assert "Empty Section" not in page
    assert "José Muñoz" in page and "— shipped ✓" in page  # no ASCII folding


# ---------------------------------------------------------------------------
# The measured loop (fake measurer - the tier ladder's contract)
# ---------------------------------------------------------------------------


@pytest.fixture()
def fake_measurer(tmp_path):
    """Scripts compile_probe + page_counter + baseline_measurer so the ladder's
    bookkeeping runs without a browser or monkeypatches. `script` maps density ->
    (page_count, last_baseline)."""
    state = {
        "script": {1: (1, 700.0), 2: (2, 700.0), 3: (2, 700.0)},
        "probes": [],
    }

    def fake_print(page_html, output_dir, filename="Resume.pdf", timeout=90):
        density = 0
        for d in _DENSITY_VARS:
            if f"--fs:{_DENSITY_VARS[d]['fs']};" in page_html:
                density = d
                break
        state["probes"].append((density, filename))
        out = Path(output_dir) / filename
        out.write_bytes(b"%PDF-fake")  # content irrelevant (readers faked)
        return str(out)

    def fake_pages(pdf_path):
        m = re.search(r"__density_tier(\d+)_.+\.pdf$", str(pdf_path))
        if not m:
            return 2
        pages, _ = state["script"].get(int(m.group(1)), (2, 700.0))
        return pages

    def fake_baseline(pdf_path):
        m = re.search(r"__density_tier(\d+)_.+\.pdf$", str(pdf_path))
        if not m:
            return 700.0
        _, baseline = state["script"].get(int(m.group(1)), (2, 700.0))
        return baseline

    state["kwargs"] = {
        "compile_probe": fake_print,
        "page_counter": fake_pages,
        "baseline_measurer": fake_baseline,
    }
    return state


def test_density_tiers_adopt_first_fitting_tier(fake_measurer, tmp_path):
    fake_measurer["script"] = {1: (1, 700.0), 2: (2, 700.0), 3: (2, 700.0)}
    got = render_density_tiers(
        parse_markdown_resume(SPEC_B_MD), tmp_path, "Optimized_Resume.pdf",
        **fake_measurer["kwargs"])
    assert got and got["pages"] == 1 and got["density"] == 1
    assert got["pdf_path"].endswith("Optimized_Resume.pdf")
    # winner copied onto the shipped name; probes unlinked
    assert (tmp_path / "Optimized_Resume.pdf").exists()
    for probe in ("__density_tier1.pdf", "__density_tier2.pdf",
                  "__density_tier3.pdf"):
        assert not (tmp_path / probe).exists(), probe


def test_density_probe_names_are_unique(fake_measurer, tmp_path):
    """Concurrent-safe, request-scoped names: the ladder cannot collide on a
    shared output directory."""
    fake_measurer["script"] = {1: (1, 700.0), 2: (2, 700.0), 3: (2, 700.0)}
    got = render_density_tiers(
        parse_markdown_resume(SPEC_B_MD), tmp_path, "out.pdf",
        **fake_measurer["kwargs"])
    assert got
    names = [name for _, name in fake_measurer["probes"]]
    assert names and all(name.startswith("__density_tier") for name in names)
    assert len(names) == len(set(names))


def test_density_tiers_gate_tier1_on_bottom_stop(fake_measurer, tmp_path):
    """Tier 1 crossing the stop is NOT adopted when tier 2 fits inside it
    (the LaTeX airy-tier gate); a crossing tier-1 is kept only as a
    last-resort fallback."""
    fake_measurer["script"] = {1: (1, 750.0), 2: (1, 700.0), 3: (2, 700.0)}
    got = render_density_tiers(
        parse_markdown_resume(SPEC_B_MD), tmp_path, "out.pdf",
        **fake_measurer["kwargs"])
    assert got and got["density"] == 2, "tier 1 past the stop must fall to tier 2"


def test_density_tiers_last_resort_keeps_crossing_tier1(fake_measurer,
                                                       tmp_path):
    """No tier after tier 1 fits: the one-page tier 1 that crossed the stop
    still beats a two-page resume (the LaTeX fallback contract)."""
    fake_measurer["script"] = {1: (1, 750.0), 2: (2, 700.0), 3: (2, 700.0)}
    got = render_density_tiers(
        parse_markdown_resume(SPEC_B_MD), tmp_path, "out.pdf",
        **fake_measurer["kwargs"])
    assert got and got["density"] == 1


def test_density_tiers_none_when_nothing_fits(fake_measurer, tmp_path):
    fake_measurer["script"] = {1: (2, 700.0), 2: (2, 700.0), 3: (2, 700.0)}
    got = render_density_tiers(
        parse_markdown_resume(SPEC_B_MD), tmp_path, "out.pdf",
        **fake_measurer["kwargs"])
    assert got is None
    for probe in ("__density_tier1.pdf", "__density_tier2.pdf",
                  "__density_tier3.pdf"):
        assert not (tmp_path / probe).exists(), probe


# ---------------------------------------------------------------------------
# Engine selection (injected RenderEngine adapters - zero monkeypatching)
# ---------------------------------------------------------------------------


def _fake_pdf_writer(tmp_path: Path):
    def fake_pdf(_source, output_dir, filename="Resume.pdf"):
        out = Path(output_dir) / filename
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_bytes(b"%PDF-fake")
        return str(out)
    return fake_pdf


@pytest.fixture()
def latex_engine_fake(tmp_path):
    """Hermetic LatexRenderEngine adapter (real .tex string write, fake compile)."""
    return LatexRenderEngine(
        compile_pdf=_fake_pdf_writer(tmp_path),
        page_counter=lambda _p: 1,
        available=True,
    )


def _ok_verify(*_a, **_k):
    return {"pages": 1, "ok": True, "checks": []}


def test_export_documents_latex_mode_stamps_classic_engine(
        tmp_path, latex_engine_fake):
    got = export_documents(
        "# J\n\n## Summary\nDid things.\n",
        "Dear hiring manager,\n",
        tmp_path,
        renderer_mode="latex",
        latex_engine=latex_engine_fake,
        html_engine=ChromiumRenderEngine(available=False),
        verifier=_ok_verify,
        layout_measurer=lambda _p: [],
    )
    assert got["render_engine"] == "latex@1"
    assert got["resume_pdf_path"]
    assert got["resume_pages"] == 1
    assert got["cover_letter_pdf_path"]  # the cover letter path unchanged


def test_export_documents_auto_prints_nonclassic_looks_through_chromium(
        tmp_path, latex_engine_fake):
    """auto honors a serif/modern pick: the CSS looks need Chromium."""
    html_engine = ChromiumRenderEngine(
        compile_pdf=_fake_pdf_writer(tmp_path),
        page_counter=lambda _p: 1,
        available=True,
    )
    got = export_documents(
        "# J\n\n## Summary\nDid things.\n",
        "Dear hiring manager,\n",
        tmp_path,
        theme="modern",
        renderer_mode="auto",
        latex_engine=latex_engine_fake,
        html_engine=html_engine,
        verifier=_ok_verify,
        layout_measurer=lambda _p: [],
    )
    assert got["render_engine"] == HTML_RENDERER_VERSION
    assert got["resume_tex_path"], ".tex source still written (contract)"


def test_export_documents_auto_keeps_the_classic_look_on_latex(
        tmp_path, latex_engine_fake):
    """Nov 15: LaTeX is the default print again - the classic look (both
    the runner's canonical fill and an empty theme) prints through the
    LaTeX template even with a browser present."""
    html_engine = ChromiumRenderEngine(available=True)
    for theme in ("", "classic"):
        got = export_documents(
            "# J\n\n## Summary\nDid things.\n",
            "Dear hiring manager,\n",
            tmp_path,
            theme=theme,
            renderer_mode="auto",
            latex_engine=latex_engine_fake,
            html_engine=html_engine,
            verifier=_ok_verify,
            layout_measurer=lambda _p: [],
        )
        assert got["render_engine"] == "latex@1", theme
        assert got["resume_pdf_path"]


def test_export_documents_auto_nonclassic_without_browser_falls_to_latex(
        tmp_path, latex_engine_fake):
    got = export_documents(
        "# J\n\n## Summary\nDid things.\n",
        "Dear hiring manager,\n",
        tmp_path,
        theme="modern",
        renderer_mode="auto",
        latex_engine=latex_engine_fake,
        html_engine=ChromiumRenderEngine(available=False),
        verifier=_ok_verify,
        layout_measurer=lambda _p: [],
    )
    assert got["render_engine"] == "latex@1"


def test_export_documents_html_failure_falls_to_latex(
        tmp_path, latex_engine_fake):
    got = export_documents(
        "# J\n\n## Summary\nDid things.\n",
        "Dear hiring manager,\n",
        tmp_path,
        renderer_mode="html",
        latex_engine=latex_engine_fake,
        html_engine=ChromiumRenderEngine(
            compile_pdf=lambda *_a, **_k: None,
            available=True,
        ),
        verifier=_ok_verify,
        layout_measurer=lambda _p: [],
    )
    assert got["render_engine"] == "latex@1"
    assert got["resume_pdf_path"]


def test_export_documents_xhtml2pdf_last_resort(tmp_path):
    broken_latex = LatexRenderEngine(
        compile_pdf=lambda *_a, **_k: None,
        available=True,
    )
    fallback_pdf = tmp_path / "fallback.pdf"
    fallback_pdf.write_bytes(b"%PDF-fake")

    got = export_documents(
        "# J\n\n## Summary\nDid things.\n",
        "Dear hiring manager,\n",
        tmp_path,
        renderer_mode="latex",
        latex_engine=broken_latex,
        html_engine=ChromiumRenderEngine(available=False),
        fallback_engine=Xhtml2PdfFallbackEngine(
            render_pdf=lambda *_a, **_k: str(fallback_pdf),
            page_counter=lambda _p: 1,
        ),
        verifier=_ok_verify,
        layout_measurer=lambda _p: [],
    )
    assert got["render_engine"] == "xhtml2pdf@1"
    assert got["resume_pdf_path"].endswith("fallback.pdf")
    assert got["cover_letter_pdf_path"].endswith("fallback.pdf")
    # No HTML engine ran -> no preview artifact, ever.
    assert got["resume_html_path"] == ""


# ---------------------------------------------------------------------------
# Themes (round 14): looks, never sizes
# ---------------------------------------------------------------------------


def _theme_style(theme: str, density: int = 0) -> str:
    page = render_resume_html(parse_markdown_resume(SPEC_B_MD),
                              density=density, theme=theme)
    return page.split("<style>")[1].split("</style>")[0]


def test_theme_vocabulary_and_default():
    from agent.html_render import DEFAULT_THEME, THEMES
    assert THEMES == frozenset({"classic", "serif", "modern"})
    assert DEFAULT_THEME == "classic"


@pytest.mark.parametrize("theme,needle", [
    ("classic", '--font-body:"Latin Modern Roman"'),
    ("serif", "--font-body:Charter, Georgia"),
    ("modern", "--font-body:system-ui"),
])
def test_theme_body_font_applied(theme, needle):
    assert needle in _theme_style(theme)


def test_classic_reproduces_the_round12_look():
    """Classic LaTeX parity: Latin Modern fonts, small-caps rules, black ink."""
    style = _theme_style("classic")
    for needle in ("--ink:#000", "--date:#000", "--muted:#222",
                   "--name-tracking:0.3pt", "--name-color:inherit",
                   "--h2-variant:small-caps", "--h2-tracking:0.3pt",
                   "--h2-rule:0.5pt solid #000", "--h2-color:inherit"):
        assert needle in style, needle


def test_theme_never_touches_sizes():
    """The size authority stays with the density ladder: the theme :root
    line declares no size variable, and the density line is identical
    across themes (the measured tier contract holds for every look)."""
    from agent.html_render import _density_css, _theme_css
    for theme in ("classic", "serif", "modern"):
        theme_line = _theme_css(theme).strip()
        for var in _DENSITY_VARS[2]:
            assert f"--{var}:" not in theme_line, var
        style = _theme_style(theme, density=2)
        assert _density_css(2).strip() in style


def test_unknown_theme_falls_back_to_classic():
    style = _theme_style("hacker-green")
    assert '--font-body:"Latin Modern Roman"' in style
    assert "--h2-rule:0.5pt solid #000" in style


def test_theme_composes_with_density():
    """Both :root lines ride one <style> block: the theme's look with the
    tier's typography (serif body at the tightest density)."""
    style = _theme_style("serif", density=3)
    assert "--font-body:Charter" in style
    assert f"--fs:{_DENSITY_VARS[3]['fs']}" in style


def test_exporter_resolves_theme_defensively(tmp_path, latex_engine_fake):
    """The runner resolves the look, the exporter re-validates: a bogus
    theme never reaches the renderer."""
    seen: dict = {}

    def fake_render(data, density=0, theme="classic"):
        seen["theme"] = theme
        return "<html><body>base</body></html>"

    html_engine = ChromiumRenderEngine(
        render_html=fake_render,
        compile_pdf=_fake_pdf_writer(tmp_path),
        page_counter=lambda _p: 1,
        available=True,
    )
    got = export_documents(
        SPEC_B_MD,
        "Dear hiring manager,\n",
        tmp_path,
        theme="hacker-green",
        renderer_mode="auto",
        latex_engine=latex_engine_fake,
        html_engine=html_engine,
        verifier=_ok_verify,
        layout_measurer=lambda _p: [],
    )
    assert seen["theme"] == "classic"
    assert got["render_engine"] == HTML_RENDERER_VERSION


def test_export_documents_html_persists_adopted_preview(
        tmp_path, latex_engine_fake):
    """Round 14 preview surface: the ADOPTED page html is persisted as
    Optimized_Resume.html (resume_html_path) - the tiered page when the
    density ladder adopts, the base page otherwise."""
    seen: dict = {}

    def fake_render(data, density=0, theme="classic"):
        seen["base"] = f"<html data-base={theme} d{density}></html>"
        return seen["base"]

    def fake_tiers(data, output_dir, filename="Optimized_Resume.pdf",
                   theme="classic", target_pages=1):
        seen["tiers_theme"] = theme
        return {"pdf_path": str(Path(output_dir) / filename),
                "html": f"<html data-adopted={theme} d2></html>",
                "density": 2, "pages": 1}

    html_engine = ChromiumRenderEngine(
        render_html=fake_render,
        compile_pdf=_fake_pdf_writer(tmp_path),
        page_counter=lambda _p: 2,
        tiers_fn=fake_tiers,
        available=True,
    )
    got = export_documents(
        SPEC_B_MD,
        "Dear hiring manager,\n",
        tmp_path,
        theme="serif",
        renderer_mode="auto",
        latex_engine=latex_engine_fake,
        html_engine=html_engine,
        verifier=_ok_verify,
        layout_measurer=lambda _p: [],
    )
    assert seen["tiers_theme"] == "serif"
    assert got["resume_html_path"]
    preview = Path(got["resume_html_path"])
    assert preview.name == f"{Path(got['resume_pdf_path']).stem}.html"
    # the ADOPTED (tiered) page, not the base render
    assert preview.read_text(encoding="utf-8") == "<html data-adopted=serif d2></html>"


def test_export_documents_html_preview_is_base_page_without_overflow(
        tmp_path, latex_engine_fake):
    seen: dict = {}
    tiers_called = []

    def fake_render(data, density=0, theme="classic"):
        seen["base"] = f"<html data-base={theme} d0></html>"
        return seen["base"]

    def fake_tiers(*a, **k):
        tiers_called.append(1)
        return None

    html_engine = ChromiumRenderEngine(
        render_html=fake_render,
        compile_pdf=_fake_pdf_writer(tmp_path),
        page_counter=lambda _p: 1,
        tiers_fn=fake_tiers,
        available=True,
    )
    got = export_documents(
        SPEC_B_MD,
        "Dear hiring manager,\n",
        tmp_path,
        theme="modern",
        renderer_mode="auto",
        latex_engine=latex_engine_fake,
        html_engine=html_engine,
        verifier=_ok_verify,
        layout_measurer=lambda _p: [],
    )
    assert not tiers_called  # one page: the ladder never runs
    preview = Path(got["resume_html_path"])
    assert preview.read_text(encoding="utf-8") == "<html data-base=modern d0></html>"


def test_export_documents_latex_leaves_preview_empty(tmp_path,
                                                     latex_engine_fake):
    got = export_documents(
        "# J\n\n## Summary\nDid things.\n",
        "Dear hiring manager,\n",
        tmp_path,
        renderer_mode="latex",
        latex_engine=latex_engine_fake,
        verifier=_ok_verify,
        layout_measurer=lambda _p: [],
    )
    assert got["render_engine"] == "latex@1"
    assert got["resume_html_path"] == ""


def test_pdf_exporter_node_threads_resume_theme(monkeypatch, tmp_path):
    """The node reads the resume_theme channel into export_documents; an
    absent channel passes empty (the runner owns env/default resolution)."""
    captured: dict = {}

    def fake_export(resume_text, cover_text, request_dir, theme="", job_text="", **_k):
        captured["theme"] = theme
        return {"resume_pdf_path": "", "cover_letter_pdf_path": "",
                "resume_docx_path": "", "resume_tex_path": "",
                "resume_html_path": "", "resume_pages": 0,
                "resume_compacted": False, "page_overflow_warning": "",
                "render_engine": ""}

    monkeypatch.setattr(_exporter, "export_documents", fake_export)
    out = _exporter.pdf_exporter_node({
        "optimized_resume": "## Skills\nPython", "cover_letter": "Dear...",
        "output_dir": str(tmp_path), "resume_theme": "modern"})
    assert captured["theme"] == "modern"
    assert out["resume_html_path"] == ""
    captured.clear()
    _exporter.pdf_exporter_node({
        "optimized_resume": "## Skills\nPython", "cover_letter": "Dear...",
        "output_dir": str(tmp_path)})
    assert captured["theme"] == ""


# ---------------------------------------------------------------------------
# Scripted acceptance (pdfplumber-measured; skips without a browser)
# ---------------------------------------------------------------------------


def _pdf_lines(pdf):
    """The LaTeX acceptance suite's measuring convention."""
    pages = []
    with pdfplumber.open(str(pdf)) as doc:
        for page in doc.pages:
            words = page.extract_words(extra_attrs=["size"],
                                       keep_blank_chars=False)
            lines = []
            for w in sorted(words, key=lambda x: (round(x["top"], 1),
                                                  x["x0"])):
                if not w["text"].strip():
                    continue
                for ln in lines:
                    if abs(ln["top"] - w["top"]) <= 2.0:
                        ln["text"] += " " + w["text"]
                        ln["x1"] = max(ln["x1"], w["x1"])
                        break
                else:
                    lines.append({"top": w["top"], "x0": w["x0"],
                                  "x1": w["x1"], "size": round(w["size"], 1),
                                  "text": w["text"]})
            for ln in lines:
                ln["baseline"] = ln["top"] + ln["size"]
            lines.sort(key=lambda l: (l["top"], l["x0"]))
            pages.append({"lines": lines, "words": words})
    return pages


@pytest.mark.skipif(not (HAVE_BROWSER and HAVE_PDFPLUMBER),
                    reason="no Chromium-family browser / pdfplumber")
def test_html_render_acceptance_spec_b(tmp_path):
    """The spec-B fixture, pdfplumber-measured on the real Chromium print:
    one page, the name/heading/boundary floors, the bottom stop, and
    ATS-safe extraction (keywords, '->' arrows, scheme-stripped links)."""
    data = parse_markdown_resume(SPEC_B_MD)
    pdf = html_to_pdf(render_resume_html(data), tmp_path, "specb.pdf")
    assert pdf and pdf_page_count(pdf) == 1
    led = _pdf_lines(pdf)[0]
    assert led["lines"][0]["top"] >= 14.0  # name floor
    assert led["lines"][-1]["baseline"] <= 743.2 + 1.0  # bottom stop
    HEADS = ("professional summary", "technical skills", "experience",
             "projects", "education", "certifications")
    for i, ln in enumerate(led["lines"]):
        t = ln["text"].strip().lower()
        if any(t.startswith(h.split()[0]) and h in t for h in HEADS):
            if i > 0:
                assert ln["top"] - led["lines"][i - 1]["baseline"] >= 9.0, t
    # entry-title boundary floors (>= 5pt above the wrapped-line rhythm)
    TITLES = ("Computer Vision Engineer", "Data Science Intern",
              "Aegis: Heat-Risk", "Port Digital Twin",
              "Probe Header-Only Project", "Test University")
    for i, ln in enumerate(led["lines"]):
        if any(ln["text"].startswith(t) for t in TITLES):
            if i > 0:
                assert ln["top"] - led["lines"][i - 1]["baseline"] >= 5.0, \
                    ln["text"]
    text = " ".join(l["text"] for l in led["lines"])
    for kw in ("FastAPI", "LangGraph", "OR-Tools", "PyTorch"):
        assert kw in text, kw  # ATS keywords survive extraction
    assert "->" in text  # ASCII arrows survive
    assert "https://" not in text  # displayed link text keeps no scheme


@pytest.mark.skipif(not (HAVE_BROWSER and HAVE_PDFPLUMBER),
                    reason="no Chromium-family browser / pdfplumber")
def test_html_render_density_ladder_reclaims_long_fixture(tmp_path):
    """The containment loop live: a 2+ page fixture renders, the ladder
    probes tighter tiers, and the shipped PDF is ONE page with the
    invariants held."""
    lines = ["# Long Candidate", "long@example.com", "",
             "## Technical Skills"]
    lines += [f"**Skill Area {i}**: Python, SQL, PyTorch, Docker, Kubernetes"
              for i in range(8)]
    lines.append("\n## Experience")
    for j in range(6):
        lines.append(f"**Senior Engineer {j}** | Corp {j} | Jan 2024 - Present")
        for k in range(6):
            lines.append(f"- Owned subsystem {k} of platform {j} -> shipped "
                         f"to production and cut p95 latency by {5 + j + k}% "
                         f"across {10 + j} services")
        lines.append("")
    md = "\n".join(lines)
    data = parse_markdown_resume(md)
    base_pdf = html_to_pdf(render_resume_html(data), tmp_path, "long_base.pdf")
    assert base_pdf and pdf_page_count(base_pdf) > 1, \
        "fixture must overflow at base density"

    got = render_density_tiers(data, tmp_path, "long_shipped.pdf")
    assert got and got["pages"] == 1
    led = _pdf_lines(got["pdf_path"])[0]
    assert len(led["lines"]) > 40
    if got["density"] == 1:
        # the airy-tight gate: inside the bottom stop
        assert led["lines"][-1]["baseline"] <= 743.2 + 1.0
    assert led["lines"][0]["top"] >= 14.0


@pytest.mark.skipif(not (HAVE_BROWSER and HAVE_PDFPLUMBER),
                    reason="no Chromium-family browser / pdfplumber")
def test_html_render_acceptance_themes_are_looks_never_sizes(tmp_path):
    """Round 14, measured on the real print: every theme renders ONE page
    with IDENTICAL geometry - the measured name size matches across all
    three looks (themes swap fonts/colors/decoration, never sizes; the
    density ladder owns them), and ATS-safe extraction survives each font
    stack."""
    data = parse_markdown_resume(SPEC_B_MD)
    name_sizes = {}
    for theme in ("classic", "serif", "modern"):
        pdf = html_to_pdf(render_resume_html(data, theme=theme),
                          tmp_path, f"theme_{theme}.pdf")
        assert pdf and pdf_page_count(pdf) == 1
        led = _pdf_lines(pdf)[0]
        text = " ".join(l["text"] for l in led["lines"])
        for kw in ("FastAPI", "LangGraph", "PyTorch"):
            assert kw in text, (theme, kw)
        # the name is the largest line on the page in every look
        name_sizes[theme] = max(l["size"] for l in led["lines"])
    assert len(set(name_sizes.values())) == 1, name_sizes


@pytest.mark.skipif(not HAVE_BROWSER, reason="no Chromium-family browser")
def test_parallel_html_renders_are_sentinel_isolated(tmp_path):
    """Four real headless prints run in parallel with unique sentinels; each
    extracted PDF contains only its own sentinel."""
    sentinels = [f"HTML_SENTINEL_{i:03d}" for i in range(4)]

    def render(i):
        return html_to_pdf(
            f"<html><body><h1>{sentinels[i]}</h1></body></html>",
            tmp_path, f"parallel_{i}.pdf")

    with concurrent.futures.ThreadPoolExecutor(max_workers=4) as pool:
        paths = list(pool.map(render, range(4)))
    assert all(paths)
    for i, pdf in enumerate(paths):
        with pdfplumber.open(pdf) as doc:
            text = "\n".join(page.extract_text() or "" for page in doc.pages)
        assert sentinels[i] in text
        assert all(other not in text for j, other in enumerate(sentinels)
                   if j != i)


# ==========================================
# The print engine's sandbox-abort retry (Nov 15 2026 CI fix)
# ==========================================


class _FakeProc:
    def __init__(self, returncode, stderr="", stdout=""):
        self.returncode = returncode
        self.stderr = stderr
        self.stdout = stdout


@pytest.fixture
def print_engine_fakes(monkeypatch):
    """Provides an injectable browser_path + print_runner pair without touching globals."""
    from types import SimpleNamespace

    calls = []

    def default_runner(args, output_dir, timeout):
        calls.append(list(args))
        return _FakeProc(returncode=0), ""

    holder = SimpleNamespace(calls=calls, browser_path="fake-chrome", runner=default_runner)
    monkeypatch.delenv("RENDER_NO_SANDBOX", raising=False)
    return holder


def test_html_to_pdf_root_sandbox_failure_is_single_attempt_and_names_opt_in(
        tmp_path, print_engine_fakes, caplog):
    """Root without --no-sandbox exits 1, not rc<0. The engine never retries
    on its own; it logs the explicit opt-in and the non-root alternative."""
    def run_side_effect(args, output_dir, timeout):
        print_engine_fakes.calls.append(list(args))
        stderr = (
            "Running as root without --no-sandbox is not supported. "
            "See https://crbug.com/638180."
        )
        return _FakeProc(returncode=1, stderr=stderr), stderr

    with caplog.at_level("ERROR"):
        result = html_to_pdf(
            "<html></html>", tmp_path, "out.pdf",
            browser_path=print_engine_fakes.browser_path,
            print_runner=run_side_effect,
        )
    assert result is None
    assert len(print_engine_fakes.calls) == 1
    assert "--no-sandbox" not in print_engine_fakes.calls[0]
    assert "RENDER_NO_SANDBOX=1" in caplog.text
    assert "non-root" in caplog.text


def test_html_to_pdf_sandbox_abort_never_retries(
        tmp_path, print_engine_fakes):
    """A namespace-sandbox abort (rc<0) reports None after exactly ONE
    attempt - the old automatic --no-sandbox retry is gone."""
    def run_side_effect(args, output_dir, timeout):
        print_engine_fakes.calls.append(list(args))
        stderr = "Failed to move to new namespace: ... Impl::Initialize() failed."
        return _FakeProc(returncode=-6, stderr=stderr), stderr

    result = html_to_pdf(
        "<html></html>", tmp_path, "out.pdf",
        browser_path=print_engine_fakes.browser_path,
        print_runner=run_side_effect,
    )
    assert result is None
    assert len(print_engine_fakes.calls) == 1
    assert "--no-sandbox" not in print_engine_fakes.calls[0]


def test_html_to_pdf_retry_failure_reports_none_after_one_call(
        tmp_path, print_engine_fakes):
    """Any failed print still reports None after one browser launch; the
    export falls back (html -> latex -> xhtml2pdf)."""
    result = html_to_pdf(
        "<html></html>", tmp_path, "out.pdf",
        browser_path=print_engine_fakes.browser_path,
        print_runner=print_engine_fakes.runner,
    )
    assert result is None
    assert len(print_engine_fakes.calls) == 1


def test_render_no_sandbox_opt_in_adds_flags_and_warns(
        monkeypatch, tmp_path, print_engine_fakes, caplog):
    """RENDER_NO_SANDBOX=1 is the only way --no-sandbox is used, and it says
    so loudly on every render."""
    pdf = tmp_path / "out.pdf"

    def run_side_effect(args, output_dir, timeout):
        print_engine_fakes.calls.append(list(args))
        pdf.write_bytes(b"%PDF-fake-real")
        return _FakeProc(returncode=0), ""

    monkeypatch.setenv("RENDER_NO_SANDBOX", "1")

    with caplog.at_level("WARNING"):
        result = html_to_pdf(
            "<html></html>", tmp_path, "out.pdf",
            browser_path=print_engine_fakes.browser_path,
            print_runner=run_side_effect,
        )
    assert result == str(pdf)
    assert len(print_engine_fakes.calls) == 1
    args = print_engine_fakes.calls[0]
    assert "--no-sandbox" in args
    assert "--disable-dev-shm-usage" in args
    assert "RENDER_NO_SANDBOX" in caplog.text
    assert "sandbox" in caplog.text.lower()


def test_print_argv_and_source_disable_scripts_and_external_network(
        tmp_path, print_engine_fakes):
    """The print is a local file with scripts and network access removed:
    the source carries a strict CSP (script-src 'none', default-src 'none')
    and the argv blackholes DNS. There is no remote URL argument."""
    from urllib.parse import urlparse
    from urllib.request import url2pathname

    pdf = tmp_path / "out.pdf"
    captured = {}

    def fake_print(args, output_dir, timeout):
        captured["args"] = list(args)
        source = Path(url2pathname(urlparse(args[-1]).path))
        captured["source"] = source.read_text(encoding="utf-8")
        pdf.write_bytes(b"%PDF-fake-real")
        return _FakeProc(returncode=0), ""

    assert html_to_pdf(
        "<html></html>", tmp_path, "out.pdf",
        browser_path=print_engine_fakes.browser_path,
        print_runner=fake_print,
    ) == str(pdf)
    args = captured["args"]
    source = captured["source"]
    assert "Content-Security-Policy" in source
    assert "script-src 'none'" in source
    assert "default-src 'none'" in source
    assert "connect-src 'none'" in source
    assert "--blink-settings=scriptEnabled=false" not in args
    assert "--disable-background-networking" in args
    assert "--host-resolver-rules=MAP * ~NOTFOUND" in args
    assert "--disable-remote-fonts" in args
    assert "--no-sandbox" not in args
    assert args[-1].startswith("file://")
    assert not any(a.startswith(("http://", "https://")) for a in args)


def test_lock_down_print_source_preserves_an_existing_csp():
    import agent.html_render as hr

    page = '<html><head><meta http-equiv="Content-Security-Policy" ' \
           'content="default-src \'none\'"></head></html>'
    assert hr._lock_down_print_source(page) == page


def test_lock_down_print_source_inserts_into_head():
    import agent.html_render as hr

    page = '<html><head lang="en"></head><body></body></html>'
    locked = hr._lock_down_print_source(page)
    assert locked.startswith('<html><head lang="en">' + hr._CSP_META)
    assert locked.endswith("</head><body></body></html>")


def test_lock_down_print_source_strips_meta_refresh():
    import agent.html_render as hr

    page = (
        "<html><head></head><body>"
        "<meta http-equiv='refresh' content='0;url=https://example.invalid/redirected'>"
        "<meta content='0;url=https://evil.invalid' HTTP-EQUIV=\"REFRESH\">"
        "<h1>Ok</h1></body></html>"
    )
    locked = hr._lock_down_print_source(page)
    assert "refresh" not in locked.lower()
    assert "example.invalid" not in locked
    assert "evil.invalid" not in locked
    assert "<h1>Ok</h1>" in locked


def test_find_browser_warns_on_missing_override_and_falls_through(
        monkeypatch, tmp_path, caplog):
    import agent.html_render as hr

    missing = tmp_path / "missing-chrome.exe"
    monkeypatch.setenv("RENDER_BROWSER_PATH", str(missing))
    monkeypatch.setattr(hr, "_standard_browser_candidates", lambda: [])
    monkeypatch.setattr(hr, "_playwright_cache_roots", lambda: [])
    monkeypatch.setattr(hr.shutil, "which",
                        lambda name: "/usr/bin/chromium" if name == "chromium" else None)

    with caplog.at_level("WARNING"):
        assert hr._find_browser() == "/usr/bin/chromium"
    assert str(missing) in caplog.text
    assert "does not exist" in caplog.text


def test_find_browser_discovers_linux_playwright_cache(monkeypatch, tmp_path):
    import agent.html_render as hr

    cache = tmp_path / "ms-playwright"
    chrome = cache / "chromium-1234" / "chrome-linux" / "chrome"
    chrome.parent.mkdir(parents=True)
    chrome.write_bytes(b"fake")
    monkeypatch.delenv("RENDER_BROWSER_PATH", raising=False)
    monkeypatch.setattr(hr, "_standard_browser_candidates", lambda: [])
    monkeypatch.setattr(hr, "_playwright_cache_roots", lambda: [cache])
    monkeypatch.setattr(hr.shutil, "which", lambda name: None)

    assert hr._find_browser() == str(chrome)


def test_find_browser_env_override_wins(monkeypatch, tmp_path):
    import agent.html_render as hr

    fake = tmp_path / "chrome"
    fake.write_bytes(b"fake")
    monkeypatch.setenv("RENDER_BROWSER_PATH", str(fake))
    monkeypatch.setattr(hr, "_standard_browser_candidates", lambda: [])
    monkeypatch.setattr(hr, "_playwright_cache_roots", lambda: [])
    monkeypatch.setattr(hr.shutil, "which", lambda name: "/unexpected/chrome")

    assert hr._find_browser() == str(fake)


def test_concurrent_renders_use_distinct_source_and_profile(
        tmp_path, print_engine_fakes):
    """Two concurrent prints never share the print source or browser profile.

    The flaky 2927s suite run launched Chromium from overlapping workers: the
    fixed ``__print_source.html`` cross-contaminated PDFs and the default
    Edge profile made renders 3-8x slower and sometimes hang. Each render now
    writes a unique source file and uses its own ``--user-data-dir``.
    """
    import threading
    from concurrent.futures import ThreadPoolExecutor

    lock = threading.Lock()

    def fake_run(args, output_dir, timeout):
        with lock:
            print_engine_fakes.calls.append(list(args))
        return _FakeProc(returncode=0), ""

    with ThreadPoolExecutor(max_workers=2) as pool:
        list(pool.map(
            lambda name: html_to_pdf(
                "<html></html>", tmp_path, name,
                browser_path=print_engine_fakes.browser_path,
                print_runner=fake_run,
            ),
            ["one.pdf", "two.pdf"],
        ))

    sources = [next(a for a in args if a.startswith("file://"))
               for args in print_engine_fakes.calls]
    profiles = [next(a for a in args if a.startswith("--user-data-dir="))
                for args in print_engine_fakes.calls]
    assert len(print_engine_fakes.calls) == 2
    assert len(set(sources)) == 2
    assert len(set(profiles)) == 2
    assert list(tmp_path.glob("__print_source_*.html")) == []


@pytest.mark.skipif(not HAVE_BROWSER, reason="no browser installed (HAVE_BROWSER)")
def test_print_script_image_meta_refresh_never_take_effect(tmp_path):
    """Item 3 (committed live-render test): a script tag, an external image,
    a stray closing </head> and a meta refresh in the content never take
    effect - the injected CSP (script-src 'none', img-src data:) and the
    argv (no remote URL arguments) are asserted live by the real print.
    Skipped when no browser is installed."""
    html = (
        "<html><head></head><body>"
        "<script>document.title='XSS_LIVE_PROBE';</script>"
        "<img src='https://example.invalid/x.png'>"
        "</head>"  # stray close after head: the HTML parser ignores it
        "<meta http-equiv='refresh' content='0;url=https://example.invalid/redirected'>"
        "<h1>SENTINEL_LIVE_PROBE</h1>"
        "</body></html>"
    )
    out = html_to_pdf(html, tmp_path, "out.pdf", timeout=60)
    pdf = tmp_path / "out.pdf"
    assert out is not None and pdf.exists()
    assert pdf.read_bytes().startswith(b"%PDF")
    from pypdf import PdfReader
    text = "\n".join(p.extract_text() or "" for p in PdfReader(str(pdf)).pages)
    # The page itself rendered through the stray </head>.
    assert "SENTINEL_LIVE_PROBE" in text
    # The script did not run (its marker is absent from the output).
    assert "XSS_LIVE_PROBE" not in text
    # The external image and the meta-refresh target did not take effect:
    # neither URL is anywhere in the output (a loaded image or the
    # navigated print would surface the URLs; DNS is also blackholed by
    # --host-resolver-rules=MAP * ~NOTFOUND).
    assert "example.invalid" not in text


def test_html_timeout_behavior_primary_and_geometry_fallback(
        tmp_path, latex_engine_fake, caplog):
    """Follow-up Item 6: verify app behavior when headless Chromium times out
    (subprocess.TimeoutExpired in html_to_pdf):
    1) Primary HTML mode logs the timeout, cleans up temp files, returns None,
       and export_documents falls back cleanly to latex@1.
    2) HTML geometry-fallback mode (after LaTeX fails geometry bounds) logs the
       timeout, unlinks the invalid PDF, and raises PdfGeometryError."""
    import subprocess

    seen_timeouts: list[int] = []

    def timed_out_run(args, output_dir, timeout):
        seen_timeouts.append(timeout)
        raise subprocess.TimeoutExpired(cmd=args[0], timeout=timeout or 90)

    html_engine = ChromiumRenderEngine(
        browser_path="fake-msedge",
        print_runner=timed_out_run,
        available=True,
    )

    # 1) Primary HTML render (theme="modern" under RESUME_RENDERER="auto") times out -> falls back to latex@1
    with caplog.at_level("WARNING"):
        got = export_documents(
            "# Jane Doe\njane@example.com\n\n## Summary\nBuilt Python APIs.\n",
            "Dear Hiring Manager,\n\nThank you.\n",
            tmp_path,
            theme="modern",
            renderer_mode="auto",
            latex_engine=latex_engine_fake,
            html_engine=html_engine,
            verifier=_ok_verify,
            layout_measurer=lambda _p: [],
        )
    assert seen_timeouts == [90]
    assert "print timed out after 90s" in caplog.text
    assert list(tmp_path.glob("__print_source_*.html")) == []
    assert got["render_engine"] == "latex@1"
    assert got["resume_pdf_path"] and Path(got["resume_pdf_path"]).exists()

    # 2) HTML as geometry fallback (LaTeX fails geometry, compact retry fails, HTML fallback times out)
    sub_dir = tmp_path / "geom_fallback_timeout"
    sub_dir.mkdir()
    failing_latex = LatexRenderEngine(
        compile_pdf=_fake_pdf_writer(sub_dir),
        page_counter=lambda p: 2 if "__compact_tier" in str(p) else 1,
        available=True,
    )

    with pytest.raises(PdfGeometryError, match="failed geometric layout bounds"):
        export_documents(
            "# Jane Doe\njane@example.com\n\n## Summary\nBuilt Python APIs.\n",
            "Dear Hiring Manager,\n\nThank you.\n",
            sub_dir,
            theme="classic",
            renderer_mode="auto",
            latex_engine=failing_latex,
            html_engine=html_engine,
            verifier=lambda *_a, **_k: {
                "pages": 1,
                "ok": False,
                "checks": [{"name": "geometry", "ok": False, "detail": "right-margin overflow"}],
            },
            layout_measurer=lambda _p: [],
        )
    assert len(seen_timeouts) == 2
    assert not (sub_dir / "Jane-Doe.pdf").exists()


def test_edge_pdf_stable_size_treated_as_success_and_kills_process_tree(tmp_path):
    """Follow-up Item 5 (Path A): when Edge/Chromium writes a complete PDF whose
    size stabilizes but the browser process hangs instead of exiting, _run_print
    kills the process tree and html_to_pdf returns the PDF path as success."""
    import agent.html_render as hr

    killed_pids: list[int] = []
    polls = {"n": 0}

    class HangingAfterWritePopen:
        def __init__(self, args, stdout=None, stderr=None, cwd=None, start_new_session=False):
            self.pid = 42424
            self.returncode = None
            self.stderr = None
            pdf_arg = next(a.split("=", 1)[1] for a in args if a.startswith("--print-to-pdf="))
            self._pdf_path = Path(pdf_arg)

        def poll(self):
            polls["n"] += 1
            if polls["n"] == 1:
                self._pdf_path.write_bytes(b"%PDF-1.7\n1 0 obj\n<<>>\nendobj\ntrailer\n<<>>\n%%EOF\n")
            return None  # browser hangs forever after writing PDF

        def wait(self, timeout=None):
            return 0

        def kill(self):
            self.returncode = -9

    out = html_to_pdf(
        "<html><body>Hello</body></html>",
        tmp_path,
        "edge_ok.pdf",
        timeout=2,
        browser_path="fake-msedge",
        print_runner=lambda args, out_dir, t: hr._run_print(
            args,
            out_dir,
            t,
            popen_factory=HangingAfterWritePopen,
            kill_tree=lambda proc: killed_pids.append(proc.pid),
            poll_interval=0.01,
        ),
    )
    assert out == str(tmp_path / "edge_ok.pdf")
    assert (tmp_path / "edge_ok.pdf").exists()
    assert killed_pids == [42424]


def test_edge_pdf_hung_without_stable_pdf_kills_tree_and_keeps_timeout_fallback(
    tmp_path, latex_engine_fake, caplog
):
    """Follow-up Item 5 (Path B): when Edge/Chromium hangs past timeout without
    producing a valid stable PDF, _kill_process_tree is called, html_to_pdf
    returns None, and export_documents falls back cleanly to latex@1."""
    import agent.html_render as hr

    killed_pids: list[int] = []

    class HungNoPdfPopen:
        def __init__(self, args, stdout=None, stderr=None, cwd=None, start_new_session=False):
            self.pid = 53535
            self.returncode = None
            self.stderr = None

        def poll(self):
            return None

        def wait(self, timeout=None):
            return -9

        def kill(self):
            self.returncode = -9

    runner = lambda args, out_dir, t: hr._run_print(
        args,
        out_dir,
        t,
        popen_factory=HungNoPdfPopen,
        kill_tree=lambda proc: killed_pids.append(proc.pid),
        poll_interval=0.01,
    )

    with caplog.at_level("WARNING"):
        out = html_to_pdf(
            "<html><body>Hung</body></html>",
            tmp_path,
            "hung.pdf",
            timeout=0.05,
            browser_path="fake-msedge",
            print_runner=runner,
        )
    assert out is None
    assert killed_pids == [53535]
    assert "print timed out" in caplog.text

    # Verify export_documents still falls back to latex@1 on Popen timeout
    got = export_documents(
        "# Jane Doe\njane@example.com\n\n## Summary\nBuilt Python APIs.\n",
        "Dear Hiring Manager,\n\nThank you.\n",
        tmp_path,
        theme="modern",
        renderer_mode="auto",
        latex_engine=latex_engine_fake,
        html_engine=ChromiumRenderEngine(
            browser_path="fake-msedge",
            print_runner=runner,
            timeout=0.05,
            available=True,
        ),
        verifier=_ok_verify,
        layout_measurer=lambda _p: [],
    )
    assert got["render_engine"] == "latex@1"
    assert len(killed_pids) == 2


@pytest.mark.parametrize("header_line", [
    "RAG Engine | Python, FastAPI, FAISS | [GitHub](https://github.com/janedoe/rag) | Jan 2024 - Mar 2024",
    "RAG Engine | [GitHub](https://github.com/janedoe/rag) | Python, FastAPI, FAISS | Jan 2024 - Mar 2024",
])
def test_project_four_field_headers_preserve_tech_link_and_date(header_line):
    """Both 4-field project orderings (tech before link and link before tech)
    must keep the tech stack, hyperlink, and date in render_resume_html."""
    md = (
        "# Jane Doe\njane@example.com\n\n"
        "## Projects\n"
        f"{header_line}\n"
        "- Built hybrid retrieval over 500k docs.\n"
    )
    page = render_resume_html(parse_markdown_resume(md))
    assert "Python, FastAPI, FAISS" in page
    assert '<a href="https://github.com/janedoe/rag">GitHub</a>' in page
    assert "Jan 2024 - Mar 2024" in page


def test_project_balanced_paren_url_preserved_in_html():
    md = (
        "# Jane Doe\njane@example.com\n\n"
        "## Projects\n"
        "**WikiRanker** | Python, FastAPI | [Wiki](https://en.wikipedia.org/wiki/Python_(programming_language)) | May 2024 - Aug 2024\n"
        "- Ranked technical articles by link centrality.\n"
    )
    page = render_resume_html(parse_markdown_resume(md))
    assert '<a href="https://en.wikipedia.org/wiki/Python_(programming_language)">Wiki</a>' in page
    assert "Python, FastAPI" in page
    assert "May 2024 - Aug 2024" in page
    assert "Wiki</a>)" not in page
    assert "))" not in page


