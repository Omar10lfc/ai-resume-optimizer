"""Tests for deterministic resume craft checks and emoji stripping."""

from __future__ import annotations

import subprocess
import sys
from pathlib import Path

from agent.helpers import normalize_resume_typography
from agent.prose_guard import scan_prohibited_terms

REPO = Path(__file__).resolve().parents[1]

CLEAN_RESUME = """# Alex Rivera
alex@acme.dev | https://github.com/alexdev | https://linkedin.com/in/alexdev

## Professional Summary
Backend engineer with 4 years building Python and PostgreSQL billing services in production.

## Experience
**Software Engineer** | Acme Payments | Remote | Jan 2022 - Present
- Built FastAPI billing endpoints in Python and TypeScript, cutting p95 latency by 38%.
- Migrated reporting queries to PostgreSQL indexes, saving 14 hours of weekly ops triage.
- Shipped React admin dashboards inside Docker containers serving 12,000 accounts.

## Technical Skills
- **Languages:** Python, TypeScript, SQL
- **Tools:** React, PostgreSQL, Docker
"""

CLEAN_JOB = (
    "We need a backend engineer experienced with Python, TypeScript, React, "
    "PostgreSQL, SQL, and Docker to scale our customer payments platform."
)


def _by_cat(hints: list[dict], category: str) -> list[dict]:
    return [h for h in hints if h.get("category") == category]


def _assert_hints_clean(hints: list[dict]) -> None:
    for h in hints:
        assert set(h.keys()) >= {"category", "label", "detail", "excerpt"}
        for field in ("label", "detail"):
            val = str(h[field])
            assert "\u2014" not in val, f"Em dash found in {field}: {val}"
            assert " \u2013 " not in val, f"Spaced en dash found in {field}: {val}"
            assert scan_prohibited_terms(val) == [], f"Banned term in {field}: {val}"


def test_clean_resume_returns_empty_hints():
    from agent.resume_lint import lint_resume

    hints = lint_resume(
        CLEAN_RESUME,
        job_text=CLEAN_JOB,
        source_resume=CLEAN_RESUME,
        target_pages=1,
        resume_pages=1,
    )
    assert hints == []


def test_jd_copy_4gram_catches_copied_phrase_and_exempts_source():
    from agent.resume_lint import lint_resume

    job = (
        "Looking for an engineer to design resilient distributed event pipelines "
        "and collaborate with the product and design team across regions."
    )
    resume = (
        "# Alex Rivera\nalex@acme.dev\n\n"
        "## Experience\n"
        "**Engineer** | Acme | 2023 - 2026\n"
        "- Helped design resilient distributed event pipelines cutting lag by 40%.\n"
        "- Worked closely with the product and design team across 3 quarters.\n"
    )
    hints = lint_resume(resume, job_text=job, source_resume="# Alex Rivera\nalex@acme.dev\n")
    _assert_hints_clean(hints)
    jd_hints = _by_cat(hints, "jd_copy")
    assert jd_hints
    excerpts = " ".join(h["excerpt"].lower() for h in jd_hints)
    assert "design resilient distributed event" in excerpts or "resilient distributed event pipelines" in excerpts
    # Stopword-heavy filler phrase should not dominate / match when excluded
    assert "with the product and" not in excerpts

    # Exempt when verbatim in source_resume
    exempted = lint_resume(resume, job_text=job, source_resume=resume)
    assert _by_cat(exempted, "jd_copy") == []


def test_vague_outcome_flags_bare_claim_and_allows_metric_or_mechanism():
    from agent.resume_lint import lint_resume

    resume = (
        "# Alex Rivera\nalex@acme.dev\n\n"
        "## Experience\n"
        "**Engineer** | Acme | 2022 - 2026\n"
        "- Improved performance across backend services during peak hours.\n"
        "- Improved performance by 35% using Redis caching.\n"
        "- Optimized performance via batched SQL queries for invoice jobs.\n"
        "- Cut deploy time by 22% across 8 services.\n"
    )
    hints = lint_resume(resume)
    _assert_hints_clean(hints)
    vague = _by_cat(hints, "vague_outcome")
    assert len(vague) == 1
    assert "during peak hours" in vague[0]["excerpt"]


def test_filler_traits_and_template_summary_opener_caught():
    from agent.resume_lint import lint_resume

    resume = (
        "# Alex Rivera\nalex@acme.dev\n\n"
        "## Professional Summary\n"
        "Engineer who builds web apps and acts as a quick learner, team player, and hardworking self-starter.\n\n"
        "## Experience\n"
        "**Engineer** | Acme | 2023 - 2026\n"
        "- Built Python APIs reducing errors by 18%.\n"
    )
    hints = lint_resume(resume)
    _assert_hints_clean(hints)
    filler = _by_cat(hints, "filler_trait")
    joined = " ".join((h["detail"] + " " + h["excerpt"]).lower() for h in filler)
    for phrase in ("quick learner", "team player", "self-starter", "hardworking"):
        assert phrase in joined, f"Missing filler trait hint for {phrase}"
    assert "engineer who" in joined


def test_canonical_skill_names_suggested():
    from agent.resume_lint import lint_resume

    resume = (
        "# Alex Rivera\nalex@acme.dev\n\n"
        "## Experience\n"
        "**Engineer** | Acme | 2023 - 2026\n"
        "- Built web services in React, Go, PostgreSQL, Next.js, and Node.js cutting latency by 20%.\n\n"
        "## Technical Skills\n"
        "- **Stack:** React.js, Golang, Postgres, Nextjs, Node\n"
    )
    hints = lint_resume(resume)
    _assert_hints_clean(hints)
    canon = _by_cat(hints, "canonical_skill")
    joined = " ".join((h["detail"] + " " + h["excerpt"]) for h in canon)
    for old_name, new_name in (
        ("React.js", "React"),
        ("Golang", "Go"),
        ("Postgres", "PostgreSQL"),
        ("Nextjs", "Next.js"),
        ("Node", "Node.js"),
    ):
        assert old_name in joined and new_name in joined, f"Missing canonical suggestion {old_name} -> {new_name}"


def test_filler_skills_flagged_unless_requested_in_jd():
    from agent.resume_lint import lint_resume

    resume = (
        "# Alex Rivera\nalex@acme.dev\n\n"
        "## Experience\n"
        "**Engineer** | Acme | 2023 - 2026\n"
        "- Built Python services cutting bugs by 25%.\n\n"
        "## Technical Skills\n"
        "- **Tools:** Python, VS Code, Jira, MS Office, SDLC, OOP\n"
    )
    hints_no_jd = lint_resume(resume, job_text="Python backend engineer")
    _assert_hints_clean(hints_no_jd)
    filler_no_jd = " ".join(h["excerpt"].lower() for h in _by_cat(hints_no_jd, "filler_skill"))
    for term in ("vs code", "jira", "ms office", "sdlc", "oop"):
        assert term in filler_no_jd, f"Expected filler skill {term} to be flagged"

    hints_with_jira = lint_resume(resume, job_text="Python backend engineer using Jira workflows")
    filler_with_jira = " ".join(h["excerpt"].lower() for h in _by_cat(hints_with_jira, "filler_skill"))
    assert "jira" not in filler_with_jira
    assert "vs code" in filler_with_jira


def test_context_aware_skill_mirroring_for_numpy_pandas():
    from agent.resume_lint import lint_resume

    resume = (
        "# Alex Rivera\nalex@acme.dev\n\n"
        "## Experience\n"
        "**Frontend Engineer** | Acme | 2023 - 2026\n"
        "- Built React dashboards cutting load time by 40%.\n\n"
        "## Technical Skills\n"
        "- **Libraries:** React, NumPy, Pandas\n"
    )
    # Neither JD nor bullets mention NumPy/Pandas -> flag both
    hints_web = lint_resume(resume, job_text="React and TypeScript frontend developer")
    _assert_hints_clean(hints_web)
    unmirrored = " ".join(h["excerpt"].lower() for h in _by_cat(hints_web, "unmirrored_skill"))
    assert "numpy" in unmirrored
    assert "pandas" in unmirrored

    # Mentioned in JD -> do NOT flag
    hints_data_jd = lint_resume(resume, job_text="Data engineer using NumPy and Pandas for analytics")
    assert _by_cat(hints_data_jd, "unmirrored_skill") == []

    # Mentioned in a bullet -> do NOT flag
    resume_used = resume.replace(
        "- Built React dashboards cutting load time by 40%.",
        "- Built React dashboards and NumPy/Pandas analysis notebooks cutting load time by 40%.",
    )
    hints_bullet = lint_resume(resume_used, job_text="React frontend developer")
    assert _by_cat(hints_bullet, "unmirrored_skill") == []


def test_experience_metric_coverage_under_60_percent():
    from agent.resume_lint import lint_resume

    low_metrics = (
        "# Alex Rivera\nalex@acme.dev\n\n"
        "## Experience\n"
        "**Engineer** | Acme | 2022 - 2026\n"
        "- Maintained internal API endpoints for account settings.\n"
        "- Wrote unit tests for billing helper functions.\n"
        "- Collaborated on database schema reviews.\n"
        "- Cut query latency by 25% using indexes.\n"
    )
    hints = lint_resume(low_metrics)
    _assert_hints_clean(hints)
    cov = _by_cat(hints, "metric_coverage")
    assert len(cov) == 1
    assert "1/4" in cov[0]["detail"] or "25%" in cov[0]["detail"]

    high_metrics = (
        "# Alex Rivera\nalex@acme.dev\n\n"
        "## Experience\n"
        "**Engineer** | Acme | 2022 - 2026\n"
        "- Cut query latency by 25% using indexes.\n"
        "- Reduced deploy failures by 40% across 6 services.\n"
        "- Wrote unit tests for billing helper functions.\n"
    )
    assert _by_cat(lint_resume(high_metrics), "metric_coverage") == []


def test_page_length_10_year_experience_rule():
    from agent.resume_lint import lint_resume

    short_career = (
        "# Alex Rivera\nalex@acme.dev\n\n"
        "## Experience\n"
        "**Engineer** | Acme | 2022 - 2026\n"
        "- Cut latency by 30% across 10 endpoints.\n"
    )
    hints_short_2p = lint_resume(short_career, target_pages=2, resume_pages=2)
    _assert_hints_clean(hints_short_2p)
    assert len(_by_cat(hints_short_2p, "page_length")) == 1
    assert "1 page" in _by_cat(hints_short_2p, "page_length")[0]["detail"].lower()

    long_career = (
        "# Alex Rivera\nalex@acme.dev\n\n"
        "## Experience\n"
        "**Staff Engineer** | Acme | 2020 - 2026\n"
        "- Led migration cutting costs by 35%.\n"
        "**Engineer** | Beta | 2014 - 2020\n"
        "- Built billing platform handling 2M requests.\n"
    )
    hints_long_overflow = lint_resume(long_career, target_pages=1, resume_pages=2)
    _assert_hints_clean(hints_long_overflow)
    assert len(_by_cat(hints_long_overflow, "page_length")) == 1
    assert "2 pages" in _by_cat(hints_long_overflow, "page_length")[0]["detail"].lower()

    hints_long_ok = lint_resume(long_career, target_pages=2, resume_pages=2)
    assert _by_cat(hints_long_ok, "page_length") == []


def test_emoji_detection_and_typography_stripping():
    from agent.resume_lint import lint_resume

    resume = (
        "# José García\njose@acme.dev\n\n"
        "## Experience\n"
        "**Engineer** | Acme | 2023 - 2026\n"
        "- Built 🚀 APIs for José -> 2x faster with 🔥 reliability.\n"
    )
    hints = lint_resume(resume)
    _assert_hints_clean(hints)
    assert len(_by_cat(hints, "emoji")) == 1

    # Accented Latin, arrows, and standard bullets must NOT trigger emoji hint
    clean_unicode = resume.replace("🚀 ", "").replace("🔥 ", "")
    assert _by_cat(lint_resume(clean_unicode), "emoji") == []

    cleaned = normalize_resume_typography("Built 🚀 APIs for José -> 2x faster")
    assert "🚀" not in cleaned
    assert "José" in cleaned
    assert "->" in cleaned
    assert "2x faster" in cleaned
    assert "  " not in cleaned


def test_header_links_validation_offline():
    from agent.resume_lint import lint_resume

    bad_header = (
        "# Alex Rivera\n"
        "alex@@acme | linkedin.com/in/your-name | https://example.com | [GitHub]()\n\n"
        "## Experience\n"
        "**Engineer** | Acme | 2023 - 2026\n"
        "- Built APIs cutting latency by 20%.\n"
    )
    hints = lint_resume(bad_header)
    _assert_hints_clean(hints)
    link_hints = _by_cat(hints, "header_link")
    assert len(link_hints) >= 3
    joined = " ".join(h["excerpt"].lower() for h in link_hints)
    assert "your-name" in joined
    assert "example.com" in joined
    assert "github" in joined or "alex@@acme" in joined

    assert _by_cat(lint_resume(CLEAN_RESUME), "header_link") == []


def test_language_count_advisory_skips_spoken_languages():
    from agent.resume_lint import lint_resume

    many_langs = (
        "# Alex Rivera\nalex@acme.dev\n\n"
        "## Experience\n"
        "**Engineer** | Acme | 2023 - 2026\n"
        "- Built Python, Go, Java, Rust, TypeScript, C++, and Ruby services cutting lag by 30%.\n\n"
        "## Technical Skills\n"
        "- **Languages:** Python, Go, Java, Rust, TypeScript, C++, Ruby\n"
        "- **Spoken Languages:** English, Spanish, French, German, Arabic, Italian, Japanese\n"
    )
    hints = lint_resume(many_langs)
    _assert_hints_clean(hints)
    lang_hints = _by_cat(hints, "language_count")
    assert len(lang_hints) == 1
    assert "proficient" in lang_hints[0]["detail"].lower()

    spoken_only = (
        "# Alex Rivera\nalex@acme.dev\n\n"
        "## Experience\n"
        "**Engineer** | Acme | 2023 - 2026\n"
        "- Built Python services cutting lag by 30%.\n\n"
        "## Technical Skills\n"
        "- **Languages:** Python, TypeScript, SQL\n"
        "- **Spoken Languages:** English, Spanish, French, German, Arabic, Italian, Japanese\n"
    )
    assert _by_cat(lint_resume(spoken_only), "language_count") == []


def test_hygiene_catches_doubled_words_and_unbalanced_parens():
    from agent.resume_lint import lint_resume

    resume = (
        "# Alex Rivera\nalex@acme.dev | https://github.com/alex/the-the-repo\n\n"
        "## Experience\n"
        "**Engineer** | Acme | 2023 - 2026\n"
        "- Built the the service handling 50K requests.\n"
        "- Built API (FastAPI cutting latency by 15%.\n"
    )
    hints = lint_resume(resume)
    _assert_hints_clean(hints)
    hygiene = _by_cat(hints, "hygiene")
    assert len(hygiene) >= 2
    joined = " ".join(h["excerpt"].lower() for h in hygiene)
    assert "the the" in joined
    assert "fastapi" in joined


def test_resume_lint_imports_without_heavy_dependencies():
    probe = (
        "import sys; "
        "import agent.resume_lint; "
        "bad = [m for m in ('langgraph', 'langchain', 'fastapi', 'starlette') if m in sys.modules]; "
        "assert bad == [], bad; "
        "print('OK')"
    )
    res = subprocess.run(
        [sys.executable, "-c", probe],
        cwd=REPO,
        capture_output=True,
        text=True,
        check=True,
    )
    assert res.stdout.strip() == "OK"
