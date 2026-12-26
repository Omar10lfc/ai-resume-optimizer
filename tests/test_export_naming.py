"""Tests for Task V2.1-3: recruiter-ready export filenames, Letter/A4 paper size,
and r3sume MIT-licensed LaTeX template options.
"""
from __future__ import annotations

import inspect
import json
import os
import re
import shutil
import subprocess
import sys
from pathlib import Path

import pytest
from fastapi.testclient import TestClient
from langchain_core.messages import AIMessage
from pypdf import PdfReader

os.environ["LANGCHAIN_TRACING_V2"] = "false"
os.environ.setdefault("GROQ_API_KEY", "gsk_test_dummy_key_for_tests")

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT))

import agent  # noqa: E402
import agent.config  # noqa: E402
import agent.tracing  # noqa: E402
from agent.document_export import (  # noqa: E402
    RenderEngine,
    Xhtml2PdfFallbackEngine,
    build_content_disposition,
    build_export_filenames,
    export_documents,
    extract_role_and_company,
    sanitize_filename_segment,
)
from agent.fallback_pdf import _html_to_pdf  # noqa: E402
from agent.html_render import _html_bottom_stop, render_resume_html  # noqa: E402
from agent.latex_render import (  # noqa: E402
    HAVE_PDFLATEX,
    _assert_tex_file_access,
    _compact_bottom_stop,
    _r3sume_compact_overrides,
    latex_to_pdf,
    render_cover_letter_tex,
    render_resume_tex,
)
from agent.llm_gateway import FakeProviderAdapter, LLMGateway, use_gateway  # noqa: E402
from agent.pdf_verify import verify_pdf  # noqa: E402
from agent.resume_parser import Contact, parse_markdown_resume  # noqa: E402
import server.app as server_app  # noqa: E402
from server.workspace_store import (  # noqa: E402
    NullCheckpointDeleter,
    WorkspaceStore,
    use_workspace_store,
)


SAMPLE_RESUME_MD = """# Omar Mashaly
AI / ML Engineer
Cairo, Egypt | omar.mashaly@example.com | linkedin.com/in/omar-mashaly | github.com/omar-mashaly

## Summary
Machine learning engineer focused on reliable retrieval and evaluation pipelines.

## Experience
**Machine Learning Engineer** | Northwind AI | Jan 2024 - Present
- Cut retrieval latency by 35% by indexing hybrid dense and sparse vectors.
- Built automated evaluation suites covering 400 production queries.

## Projects
**DocPulse** | Python, FastAPI, Docker | 2025
- Deployed document classification pipelines handling 10k requests per day.

## Skills
- **Languages**: Python, SQL, TypeScript
- **Frameworks**: FastAPI, PyTorch, React

## Education
**B.Sc. Computer Science** | Cairo University | 2020 - 2024
"""

SAMPLE_COVER_TEXT = (
    "Dear Hiring Team,\n\n"
    "Your search for a Senior ML Engineer at Stripe matches my recent work on "
    "hybrid retrieval and production evaluation pipelines.\n\n"
    "At Northwind AI, I cut retrieval latency by 35% and built automated "
    "evaluation checks across 400 queries.\n\n"
    "Best regards,\n"
    "Omar Mashaly"
)


# ---------------------------------------------------------------------------
# Filename sanitization & extraction
# ---------------------------------------------------------------------------


def test_sanitize_filename_segment_strips_unsafe_chars_and_reserved_names():
    assert sanitize_filename_segment("../../etc/passwd") == "etc-passwd"
    assert sanitize_filename_segment("foo\\bar\r\n\x00baz") == "foo-bar-baz"
    assert sanitize_filename_segment('Acme "Global". Corp.') == "Acme-Global-Corp"
    assert sanitize_filename_segment("José Müller") == "Jose-Muller"
    assert sanitize_filename_segment("Łukasz Nowak") == "Lukasz-Nowak"
    assert sanitize_filename_segment("CON") == ""
    assert sanitize_filename_segment("nul") == ""
    assert sanitize_filename_segment("COM1") == ""
    assert sanitize_filename_segment("LPT1") == ""
    long_val = sanitize_filename_segment("Very-Long-Segment-" * 10, max_len=24)
    assert len(long_val) <= 24
    assert not long_val.endswith("-")


def test_extract_role_and_company_handles_common_jd_headers():
    assert extract_role_and_company("Senior ML Engineer at Stripe\nAbout the role...") == (
        "Senior ML Engineer",
        "Stripe",
    )
    assert extract_role_and_company("Staff Backend Engineer @ Acme Corp") == (
        "Staff Backend Engineer",
        "Acme Corp",
    )
    assert extract_role_and_company("Full-Stack Engineer - Linear - Remote") == (
        "Full-Stack Engineer",
        "Linear",
    )
    assert extract_role_and_company("Data Scientist | OpenAI") == (
        "Data Scientist",
        "OpenAI",
    )
    assert extract_role_and_company("Job Title: Platform Engineer\nCompany: Cloudflare") == (
        "Platform Engineer",
        "Cloudflare",
    )
    assert extract_role_and_company("Machine Learning Engineer\nAnthropic\nSan Francisco") == (
        "Machine Learning Engineer",
        "Anthropic",
    )
    assert extract_role_and_company("https://jobs.example.com/12345") == ("", "")
    assert extract_role_and_company(
        "We are looking for a passionate engineer who loves collaborating with cross-functional teams to ship innovative software products every single day across global markets."
    ) == ("", "")


def test_build_export_filenames_and_fallbacks():
    full = build_export_filenames("Omar Mashaly", "Senior ML Engineer at Stripe")
    assert full["resume_pdf"] == "Omar-Mashaly-Senior-ML-Engineer-Stripe.pdf"
    assert full["resume_docx"] == "Omar-Mashaly-Senior-ML-Engineer-Stripe.docx"
    assert full["resume_tex"] == "Omar-Mashaly-Senior-ML-Engineer-Stripe.tex"
    assert full["resume_html"] == "Omar-Mashaly-Senior-ML-Engineer-Stripe.html"
    assert full["cover_pdf"] == "Omar-Mashaly-Senior-ML-Engineer-Stripe-Cover-Letter.pdf"
    assert full["cover_tex"] == "Omar-Mashaly-Senior-ML-Engineer-Stripe-Cover-Letter.tex"

    no_company = build_export_filenames("Omar Mashaly", "Senior ML Engineer")
    assert no_company["resume_pdf"] == "Omar-Mashaly-Senior-ML-Engineer.pdf"
    assert no_company["cover_pdf"] == "Omar-Mashaly-Senior-ML-Engineer-Cover-Letter.pdf"

    name_only = build_export_filenames("Omar Mashaly", "https://example.com/job")
    assert name_only["resume_pdf"] == "Omar-Mashaly.pdf"
    assert name_only["cover_pdf"] == "Omar-Mashaly-Cover-Letter.pdf"

    empty = build_export_filenames("", "")
    assert empty["resume_pdf"] == "Resume.pdf"
    assert empty["resume_docx"] == "Resume.docx"
    assert empty["resume_tex"] == "Resume.tex"
    assert empty["resume_html"] == "Resume.html"
    assert empty["cover_pdf"] == "Cover-Letter.pdf"
    assert empty["cover_tex"] == "Cover-Letter.tex"

    candidate = build_export_filenames("Candidate", "")
    assert candidate["resume_pdf"] == "Resume.pdf"
    assert candidate["cover_pdf"] == "Cover-Letter.pdf"

    huge = build_export_filenames(
        "A" * 80,
        f"Job Title: {'B' * 80}\nCompany: {'C' * 80}",
    )
    for fname in huge.values():
        assert len(fname) <= 120


def test_build_content_disposition_prevents_header_injection():
    assert (
        build_content_disposition("Omar-Mashaly-ML-Engineer-Stripe.pdf")
        == 'attachment; filename="Omar-Mashaly-ML-Engineer-Stripe.pdf"'
    )
    injected = build_content_disposition('evil"\r\nX-Injected: yes; ../bad.pdf')
    assert "\r" not in injected
    assert "\n" not in injected
    assert "X-Injected" not in injected or 'filename="' in injected
    assert ";" not in injected.split('filename="', 1)[1].rstrip('"')
    assert ".." not in injected
    assert "/" not in injected
    assert "\\" not in injected
    assert injected.startswith('attachment; filename="')
    assert injected.endswith('".pdf') is False
    assert injected.endswith('.pdf"')


# ---------------------------------------------------------------------------
# Paper size & r3sume LaTeX template rendering
# ---------------------------------------------------------------------------


def test_paper_size_html_and_fallback_pdf(tmp_path):
    data = parse_markdown_resume(SAMPLE_RESUME_MD)
    html_letter = render_resume_html(data)
    html_a4 = render_resume_html(data, paper_size="a4")
    assert "@page { size: letter;" in html_letter
    assert "@page { size: A4;" in html_a4

    pdf_letter = _html_to_pdf(SAMPLE_COVER_TEXT, "letter.pdf", "Cover Letter", tmp_path)
    pdf_a4 = _html_to_pdf(
        SAMPLE_COVER_TEXT, "a4.pdf", "Cover Letter", tmp_path, paper_size="a4"
    )
    r_letter = PdfReader(pdf_letter).pages[0].mediabox
    r_a4 = PdfReader(pdf_a4).pages[0].mediabox
    assert abs(float(r_letter.width) - 612) <= 3
    assert abs(float(r_letter.height) - 792) <= 3
    assert abs(float(r_a4.width) - 595.28) <= 3
    assert abs(float(r_a4.height) - 841.89) <= 3


def test_latex_templates_font_guardrails_and_ats_safeguards():
    data = parse_markdown_resume(SAMPLE_RESUME_MD)

    jake_letter = render_resume_tex(data)
    assert r"\documentclass[letterpaper,10pt]{article}" in jake_letter
    assert r"\DisableLigatures" not in jake_letter

    jake_a4 = render_resume_tex(data, paper_size="a4")
    assert r"\documentclass[a4paper,10pt]{article}" in jake_a4

    modern_a4 = render_resume_tex(
        data, paper_size="a4", latex_template="r3sume-modern"
    )
    assert "a4paper" in modern_a4
    assert r"\IfFileExists{carlito.sty}{\usepackage[sfdefault,lf]{carlito}}{\usepackage[scaled]{helvet}\renewcommand\familydefault{\sfdefault}}" in modern_a4
    assert r"\DisableLigatures{encoding = *, family = *}" in modern_a4
    assert r"\usepackage{needspace}" in modern_a4
    assert r"\pdfgentounicode=1" in modern_a4
    assert "RGB}{0,51,102}" in modern_a4
    assert "mohamedmaghraby20/r3sume" in modern_a4
    assert "MIT" in modern_a4

    classic_letter = render_resume_tex(
        data, paper_size="letter", latex_template="r3sume-classic"
    )
    assert "letterpaper" in classic_letter
    assert r"\IfFileExists{XCharter.sty}{\usepackage[sups]{XCharter}}{\usepackage{charter}}" in classic_letter
    assert r"\DisableLigatures{encoding = *, family = *}" in classic_letter
    assert r"\usepackage{needspace}" in classic_letter
    assert r"\pdfgentounicode=1" in classic_letter
    assert "mohamedmaghraby20/r3sume" in classic_letter
    assert "MIT" in classic_letter

    cover_modern_a4 = render_cover_letter_tex(
        SAMPLE_COVER_TEXT,
        contact=data.contact,
        paper_size="a4",
        latex_template="r3sume-modern",
    )
    assert "a4paper" in cover_modern_a4
    assert r"\IfFileExists{carlito.sty}" in cover_modern_a4
    assert r"\DisableLigatures{encoding = *, family = *}" in cover_modern_a4
    assert r"\pdfgentounicode=1" in cover_modern_a4
    assert "Omar Mashaly" in cover_modern_a4

    cover_classic_letter = render_cover_letter_tex(
        SAMPLE_COVER_TEXT,
        contact=data.contact,
        paper_size="letter",
        latex_template="r3sume-classic",
    )
    assert "letterpaper" in cover_classic_letter
    assert r"\IfFileExists{XCharter.sty}" in cover_classic_letter


def test_assert_tex_file_access_checks_if_file_exists(tmp_path):
    _assert_tex_file_access(
        r"\IfFileExists{carlito.sty}{\usepackage[sfdefault,lf]{carlito}}{\usepackage[scaled]{helvet}}",
        tmp_path,
    )
    _assert_tex_file_access(
        r"\IfFileExists{XCharter.sty}{\usepackage[sups]{XCharter}}{\usepackage{charter}}",
        tmp_path,
    )
    with pytest.raises(ValueError):
        _assert_tex_file_access(r"\IfFileExists{/etc/passwd}{}{}", tmp_path)
    with pytest.raises(ValueError):
        _assert_tex_file_access(r"\IfFileExists{../secret.sty}{}{}", tmp_path)


@pytest.mark.skipif(not HAVE_PDFLATEX, reason="pdflatex not installed")
def test_pdflatex_compiles_r3sume_templates_and_a4_with_valid_dimensions(tmp_path):
    data = parse_markdown_resume(SAMPLE_RESUME_MD)
    cases = [
        ("modern_a4", render_resume_tex(data, paper_size="a4", latex_template="r3sume-modern"), 595.28, 841.89),
        ("classic_letter", render_resume_tex(data, paper_size="letter", latex_template="r3sume-classic"), 612.0, 792.0),
        ("jake_a4", render_resume_tex(data, paper_size="a4", latex_template="jake"), 595.28, 841.89),
        (
            "cover_a4",
            render_cover_letter_tex(
                SAMPLE_COVER_TEXT,
                contact=data.contact,
                paper_size="a4",
                latex_template="r3sume-modern",
            ),
            595.28,
            841.89,
        ),
    ]
    for label, tex, expected_w, expected_h in cases:
        pdf_path = latex_to_pdf(tex, tmp_path, f"{label}.pdf")
        assert pdf_path is not None, f"pdflatex failed for {label}"
        box = PdfReader(pdf_path).pages[0].mediabox
        assert abs(float(box.width) - expected_w) <= 3, f"{label} width {box.width} != {expected_w}"
        assert abs(float(box.height) - expected_h) <= 3, f"{label} height {box.height} != {expected_h}"
        check = verify_pdf(pdf_path, expected_pages=1)
        assert check["ok"], f"{label} verify_pdf failed: {check}"


def test_cover_letter_header_and_bracket_linebreak_safety(tmp_path):
    tex = render_cover_letter_tex(
        "Line 1\n[Company Name]\n\nBody paragraph.",
        contact=Contact(name="Omar", details=""),
        latex_template="r3sume-modern",
    )
    center_match = re.search(r"\\begin\{center\}(.*?)\\end\{center\}", tex, re.S)
    assert center_match is not None
    assert "\n\n" not in center_match.group(1), "center block must not contain blank par breaks"
    assert r"\\[4pt]" not in center_match.group(1), "omit \\[4pt] when contact details are empty"
    assert r"\\[Company Name]" not in tex, "bare \\\\ before '[' triggers TeX optional skip error"
    assert r"\linkcolor" not in tex, "unused \\linkcolor macro should be removed"

    if HAVE_PDFLATEX:
        pdf_path = latex_to_pdf(tex, tmp_path, "cover_bracket.pdf")
        assert pdf_path is not None, "pdflatex failed on cover letter with [Company Name] line"
        check = verify_pdf(pdf_path, expected_pages=1)
        assert check["ok"], check


def test_r3sume_sep_preserves_contact_pipes_in_pandoc():
    data = parse_markdown_resume(
        "# Omar Mashaly\nCairo, Egypt | omar@example.com | github.com/omar\n\n"
        "## Experience\n### Backend Engineer | Acme | 2022 - 2024\n- Built APIs.\n"
    )
    has_pandoc = shutil.which("pandoc") is not None
    for tpl in ("r3sume-modern", "r3sume-classic"):
        tex = render_resume_tex(data, latex_template=tpl)
        assert "$|$" in tex, f"{tpl} should use math-mode pipe in \\sep for pandoc"
        if has_pandoc:
            proc = subprocess.run(
                ["pandoc", "-f", "latex", "-t", "plain"],
                input=tex,
                capture_output=True,
                text=True,
                encoding="utf-8",
                check=True,
            )
            assert "Egyptomar@example.com" not in proc.stdout, proc.stdout
            assert "|" in proc.stdout, proc.stdout


def test_extract_role_and_company_rejects_prose_labeled_role():
    jd = (
        "Staff Backend Engineer at Stripe\n"
        "Location: Remote\n"
        "Role: You will design and operate distributed payment services across global regions.\n"
        "Company: Stripe is a financial infrastructure platform building programmable money tools for businesses worldwide.\n"
    )
    assert extract_role_and_company(jd) == ("Staff Backend Engineer", "Stripe")


def test_r3sume_compact_overrides_and_a4_bottom_stops():
    t1 = _r3sume_compact_overrides(1, "a4")
    t2 = _r3sume_compact_overrides(2, "a4")
    t3 = _r3sume_compact_overrides(3, "a4")
    assert "a4paper" in t1 and "margin=0.5in" in t1
    assert "a4paper" in t2 and "margin=0.45in" in t2
    assert "a4paper" in t3 and "margin=0.4in" in t3 and "9.5" in t3

    data = parse_markdown_resume(SAMPLE_RESUME_MD)
    compact_tex = render_resume_tex(
        data,
        compact=True,
        compact_tier=2,
        paper_size="a4",
        latex_template="r3sume-modern",
    )
    assert "margin=0.45in" in compact_tex
    assert "a4paper" in compact_tex
    assert _compact_bottom_stop("a4") > _compact_bottom_stop("letter")
    assert _html_bottom_stop("a4") > _html_bottom_stop("letter")


def test_render_engine_protocol_declares_export_options():
    for method in (RenderEngine.render_resume, RenderEngine.compact_resume):
        params = inspect.signature(method).parameters
        assert "paper_size" in params
        assert "latex_template" in params


def test_export_documents_writes_recruiter_ready_filenames_and_cover_tex(tmp_path):
    got = export_documents(
        SAMPLE_RESUME_MD,
        SAMPLE_COVER_TEXT,
        tmp_path,
        job_text="Senior ML Engineer at Stripe\nWe build payments infrastructure.",
        paper_size="a4",
        latex_template="r3sume-modern",
        renderer_mode="latex",
        fallback_engine=Xhtml2PdfFallbackEngine(page_counter=lambda _p: 1),
        verifier=lambda *_a, **_k: {"pages": 1, "ok": True, "checks": []},
        layout_measurer=lambda _p: [],
    )
    stem = "Omar-Mashaly-Senior-ML-Engineer-Stripe"
    assert Path(got["resume_pdf_path"]).name == f"{stem}.pdf"
    assert Path(got["resume_tex_path"]).name == f"{stem}.tex"
    assert Path(got["cover_letter_pdf_path"]).name == f"{stem}-Cover-Letter.pdf"
    assert Path(got["cover_letter_tex_path"]).name == f"{stem}-Cover-Letter.tex"
    assert got["paper_size"] == "a4"
    assert got["latex_template"] == "r3sume-modern"
    assert "a4paper" in Path(got["resume_tex_path"]).read_text(encoding="utf-8")
    assert "mohamedmaghraby20/r3sume" in Path(got["resume_tex_path"]).read_text(encoding="utf-8")
    assert "a4paper" in Path(got["cover_letter_tex_path"]).read_text(encoding="utf-8")


# ---------------------------------------------------------------------------
# FastAPI boundary, idempotency, Content-Disposition & CORS tests
# ---------------------------------------------------------------------------


class _FakeStrictLLM:
    def invoke(self, messages):
        return AIMessage(content="- Kubernetes")

    def with_structured_output(self, schema):
        class Structured:
            def invoke(self, messages):
                return agent.ReviewOutput(score=88, feedback="Strong fit.")

        return Structured()


class _FakeCreativeLLM:
    def invoke(self, messages):
        return AIMessage(content=SAMPLE_RESUME_MD)

    def with_structured_output(self, schema):
        class Structured:
            def invoke(self, messages):
                return agent.improver_output_from_markdown(SAMPLE_RESUME_MD, whole_document=True)

        return Structured()


class _FakeFastLLM:
    def invoke(self, messages):
        prompt = messages[-1].content
        return AIMessage(content=SAMPLE_COVER_TEXT if "Cover Letter" in prompt else "1. Walk me through DocPulse.")

    def with_structured_output(self, schema):
        class Structured:
            def invoke(self, messages):
                return agent.SemanticReview(verdicts=[])

        return Structured()


@pytest.fixture
def api_env(monkeypatch, tmp_path):
    monkeypatch.setattr(agent.tracing, "_KNOWN_NAMES", [])
    monkeypatch.setattr(agent.tracing, "_NAME_MASKS", None)
    monkeypatch.setattr(agent.config, "OUTPUT_ROOT", tmp_path / "artifacts")
    monkeypatch.setattr(agent.config, "OUTPUT_UPLOAD_DIR", tmp_path / "uploads")
    import agent.nodes.loader as loader_mod
    import agent.nodes.pdf_exporter as pdf_exporter_mod
    monkeypatch.setattr(loader_mod, "OUTPUT_ROOT", tmp_path / "artifacts")
    monkeypatch.setattr(pdf_exporter_mod, "OUTPUT_ROOT", tmp_path / "artifacts")
    monkeypatch.setattr(server_app, "_REGEN_LIMIT_PER_APP_SECONDS", 0.0)
    store = WorkspaceStore(
        profile_db_path=tmp_path / "profile.sqlite3",
        runs_db_path=tmp_path / "runs.sqlite3",
        profile_enabled=True,
        output_root=tmp_path / "artifacts",
        checkpoint_deleter=NullCheckpointDeleter(),
    )
    adapter = FakeProviderAdapter(
        strict=_FakeStrictLLM(),
        creative=_FakeCreativeLLM(),
        fast=_FakeFastLLM(),
    )
    with use_workspace_store(store), use_gateway(LLMGateway(adapter=adapter)):
        yield TestClient(server_app.app), store, tmp_path


def _parse_sse(text: str) -> list[tuple[str, dict]]:
    events = []
    for block in text.split("\n\n"):
        block = block.strip("\r\n")
        if not block:
            continue
        event, data = None, None
        for line in block.splitlines():
            if line.startswith("event: "):
                event = line[len("event: "):].strip()
            elif line.startswith("data: "):
                data = json.loads(line[len("data: "):])
        if event and data is not None:
            events.append((event, data))
    return events


def test_step2_validates_export_options_and_preserves_idempotency_compatibility(api_env):
    client, _store, _tmp = api_env
    jd = "Senior ML Engineer at Stripe\nBuild scalable ML systems."

    bad_paper = client.post(
        "/api/v1/step2",
        data={"job_description": jd, "resume_text": SAMPLE_RESUME_MD, "paper_size": "tabloid"},
    )
    assert bad_paper.status_code == 422
    assert bad_paper.json()["error"]["code"] == "VALIDATION_ERROR"

    bad_tpl = client.post(
        "/api/v1/step2",
        data={"job_description": jd, "resume_text": SAMPLE_RESUME_MD, "latex_template": "fancy"},
    )
    assert bad_tpl.status_code == 422
    assert bad_tpl.json()["error"]["code"] == "VALIDATION_ERROR"

    # Legacy omitted fields and explicit defaults must share the same idempotency hash.
    r1 = client.post(
        "/api/v1/step2",
        data={"job_description": jd, "resume_text": SAMPLE_RESUME_MD},
        headers={"Idempotency-Key": "export-idem-1"},
    )
    assert r1.status_code == 200
    events = _parse_sse(r1.text)
    assert events[-1][0] == "result"
    result = events[-1][1]

    r_replay = client.post(
        "/api/v1/step2",
        data={
            "job_description": jd,
            "resume_text": SAMPLE_RESUME_MD,
            "paper_size": "letter",
            "latex_template": "jake",
        },
        headers={"Idempotency-Key": "export-idem-1"},
    )
    assert r_replay.status_code == 200
    assert r_replay.headers.get("Idempotency-Replayed") == "true"

    r_diff_paper = client.post(
        "/api/v1/step2",
        data={
            "job_description": jd,
            "resume_text": SAMPLE_RESUME_MD,
            "paper_size": "a4",
        },
        headers={"Idempotency-Key": "export-idem-1"},
    )
    assert r_diff_paper.status_code == 422
    assert r_diff_paper.json()["error"]["code"] == "IDEMPOTENCY_KEY_REUSED"

    r_diff_tpl = client.post(
        "/api/v1/step2",
        data={
            "job_description": jd,
            "resume_text": SAMPLE_RESUME_MD,
            "latex_template": "r3sume-modern",
        },
        headers={"Idempotency-Key": "export-idem-1"},
    )
    assert r_diff_tpl.status_code == 422
    assert r_diff_tpl.json()["error"]["code"] == "IDEMPOTENCY_KEY_REUSED"

    # Artifact serving & regeneration return recruiter-ready Content-Disposition (incl. cover-tex).
    artifacts_by_kind = {a["kind"]: a for a in result["artifacts"]}
    assert "resume-pdf" in artifacts_by_kind
    assert "cover-tex" in artifacts_by_kind
    resume_art = artifacts_by_kind["resume-pdf"]
    dl = client.get(f"/{resume_art['url'].lstrip('/')}")
    assert dl.status_code == 200
    assert "Omar-Mashaly-Senior-ML-Engineer-Stripe.pdf" in dl.headers["content-disposition"]

    # CORS exposes Content-Disposition.
    preflight = client.options(
        f"/{resume_art['url'].lstrip('/')}",
        headers={
            "Origin": "http://localhost:3000",
            "Access-Control-Request-Method": "GET",
        },
    )
    exposed = preflight.headers.get("access-control-expose-headers", "")
    # FastAPI sends expose-headers on actual CORS requests, not always OPTIONS.
    cors_get = client.get(
        f"/{resume_art['url'].lstrip('/')}",
        headers={"Origin": "http://localhost:3000"},
    )
    assert "content-disposition" in (cors_get.headers.get("access-control-expose-headers", "") or exposed).lower()

    app_id = result["application_id"]
    detail = client.get(f"/api/v1/applications/{app_id}").json()
    run_id = detail["runs"][0]["id"]
    regen_cover_tex = client.get(
        f"/api/v1/applications/{app_id}/runs/{run_id}/artifacts/cover-tex"
    )
    assert regen_cover_tex.status_code == 200
    assert "Cover-Letter.tex" in regen_cover_tex.headers["content-disposition"]
    assert b"documentclass" in regen_cover_tex.content


def test_dockerfile_keeps_slim_texlive_without_fonts_extra():
    dockerfile = (REPO_ROOT / "Dockerfile").read_text(encoding="utf-8")
    assert "texlive-latex-base" in dockerfile
    assert "texlive-latex-extra" in dockerfile
    assert "texlive-fonts-recommended" in dockerfile
    assert "texlive-fonts-extra" not in dockerfile


@pytest.mark.skipif(not HAVE_PDFLATEX, reason="pdflatex not installed")
def test_pdflatex_compiles_slim_container_font_fallbacks(tmp_path):
    """Force the \\IfFileExists FALSE branch so helvet/charter fallbacks are
    compiled for real via pdflatex (matching slim Debian TeX Live containers)."""
    data = parse_markdown_resume(SAMPLE_RESUME_MD)
    cases = [
        (
            "modern_helvet_a4",
            render_resume_tex(data, paper_size="a4", latex_template="r3sume-modern")
            .replace("carlito.sty", "__absent_carlito__.sty"),
            595.28,
            841.89,
            r"\usepackage[scaled]{helvet}\renewcommand\familydefault{\sfdefault}",
        ),
        (
            "classic_charter_letter",
            render_resume_tex(data, paper_size="letter", latex_template="r3sume-classic")
            .replace("XCharter.sty", "__absent_XCharter__.sty"),
            612.0,
            792.0,
            r"\usepackage{charter}",
        ),
        (
            "cover_helvet_a4",
            render_cover_letter_tex(
                SAMPLE_COVER_TEXT,
                contact=data.contact,
                paper_size="a4",
                latex_template="r3sume-modern",
            ).replace("carlito.sty", "__absent_carlito__.sty"),
            595.28,
            841.89,
            r"\usepackage[scaled]{helvet}\renewcommand\familydefault{\sfdefault}",
        ),
        (
            "cover_charter_letter",
            render_cover_letter_tex(
                SAMPLE_COVER_TEXT,
                contact=data.contact,
                paper_size="letter",
                latex_template="r3sume-classic",
            ).replace("XCharter.sty", "__absent_XCharter__.sty"),
            612.0,
            792.0,
            r"\usepackage{charter}",
        ),
    ]
    for label, tex, expected_w, expected_h, expected_fallback in cases:
        assert expected_fallback in tex, f"{label} missing expected fallback token"
        pdf_path = latex_to_pdf(tex, tmp_path, f"{label}.pdf")
        assert pdf_path is not None, f"pdflatex failed for fallback {label}"
        reader = PdfReader(pdf_path)
        box = reader.pages[0].mediabox
        assert abs(float(box.width) - expected_w) <= 3, f"{label} width {box.width} != {expected_w}"
        assert abs(float(box.height) - expected_h) <= 3, f"{label} height {box.height} != {expected_h}"
        text = reader.pages[0].extract_text() or ""
        assert text.strip(), f"{label} produced no extractable text"
        assert "(cid:" not in text and "\ufffd" not in text, f"{label} text layer damaged"
        check = verify_pdf(pdf_path, expected_pages=1)
        assert check["ok"], f"{label} verify_pdf failed: {check}"


def test_cover_letter_header_and_bracket_linebreak_safety(tmp_path):
    tex = render_cover_letter_tex(
        "Line 1\n[Company Name]\n\nBody paragraph.",
        contact=Contact(name="Omar", details=""),
        latex_template="r3sume-modern",
    )
    center_match = re.search(r"\\begin\{center\}(.*?)\\end\{center\}", tex, re.S)
    assert center_match is not None
    assert "\n\n" not in center_match.group(1), "center block must not contain blank par breaks"
    assert r"\\[4pt]" not in center_match.group(1), "omit \\[4pt] when contact details are empty"
    assert r"\\[Company Name]" not in tex, "bare \\\\ before '[' triggers TeX optional skip error"
    assert r"\linkcolor" not in tex, "unused \\linkcolor macro should be removed"

    if HAVE_PDFLATEX:
        pdf_path = latex_to_pdf(tex, tmp_path, "cover_bracket.pdf")
        assert pdf_path is not None, "pdflatex failed on cover letter with [Company Name] line"
        check = verify_pdf(pdf_path, expected_pages=1)
        assert check["ok"], check


def test_r3sume_sep_preserves_contact_pipes_in_pandoc():
    data = parse_markdown_resume(
        "# Omar Mashaly\nCairo, Egypt | omar@example.com | github.com/omar\n\n"
        "## Experience\n### Backend Engineer | Acme | 2022 - 2024\n- Built APIs.\n"
    )
    has_pandoc = shutil.which("pandoc") is not None
    for tpl in ("r3sume-modern", "r3sume-classic"):
        tex = render_resume_tex(data, latex_template=tpl)
        assert "$|$" in tex, f"{tpl} should use math-mode pipe in \\sep for pandoc"
        if has_pandoc:
            proc = subprocess.run(
                ["pandoc", "-f", "latex", "-t", "plain"],
                input=tex,
                capture_output=True,
                text=True,
                encoding="utf-8",
                check=True,
            )
            assert "Egyptomar@example.com" not in proc.stdout, proc.stdout
            assert "|" in proc.stdout, proc.stdout


def test_extract_role_and_company_rejects_prose_labeled_role():
    jd = (
        "Staff Backend Engineer at Stripe\n"
        "Location: Remote\n"
        "Role: You will design and operate distributed payment services across global regions.\n"
        "Company: Stripe is a financial infrastructure platform building programmable money tools for businesses worldwide.\n"
    )
    assert extract_role_and_company(jd) == ("Staff Backend Engineer", "Stripe")


def test_r3sume_compact_overrides_and_a4_bottom_stops():
    t1 = _r3sume_compact_overrides(1, "a4")
    t2 = _r3sume_compact_overrides(2, "a4")
    t3 = _r3sume_compact_overrides(3, "a4")
    assert "a4paper" in t1 and "margin=0.5in" in t1
    assert "a4paper" in t2 and "margin=0.45in" in t2
    assert "a4paper" in t3 and "margin=0.4in" in t3 and "9.5" in t3

    data = parse_markdown_resume(SAMPLE_RESUME_MD)
    compact_tex = render_resume_tex(
        data,
        compact=True,
        compact_tier=2,
        paper_size="a4",
        latex_template="r3sume-modern",
    )
    assert "margin=0.45in" in compact_tex
    assert "a4paper" in compact_tex
    assert _compact_bottom_stop("a4") > _compact_bottom_stop("letter")
    assert _html_bottom_stop("a4") > _html_bottom_stop("letter")


def test_render_engine_protocol_declares_export_options():
    for method in (RenderEngine.render_resume, RenderEngine.compact_resume):
        params = inspect.signature(method).parameters
        assert "paper_size" in params
        assert "latex_template" in params
