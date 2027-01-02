from __future__ import annotations

import json
import subprocess
from pathlib import Path

from agent.prose_guard import scan_prohibited_terms
from agent.resume_lint import lint_resume
from agent.resume_parser import (
    extract_project_links_and_title,
    iter_achievement_bullets,
    parse_markdown_resume,
)

REPO_ROOT = Path(__file__).resolve().parent.parent
BUILDER_TS = REPO_ROOT / "frontend" / "src" / "lib" / "zeroToOneResume.ts"


def _assemble_via_node(draft: dict) -> dict:
    script = (
        f"import {{ assembleZeroToOneResume }} from {json.dumps(BUILDER_TS.as_uri())};"
        "const chunks = [];"
        "for await (const c of process.stdin) chunks.push(c);"
        "const draft = JSON.parse(Buffer.concat(chunks).toString('utf8'));"
        "console.log(JSON.stringify(assembleZeroToOneResume(draft)));"
    )
    proc = subprocess.run(
        ["node", "--experimental-strip-types", "--input-type=module", "-e", script],
        input=json.dumps(draft),
        text=True,
        capture_output=True,
        check=True,
        cwd=str(REPO_ROOT / "frontend"),
    )
    return json.loads(proc.stdout)


def _assert_clean_prose(md: str) -> None:
    assert scan_prohibited_terms(md) == []
    assert "\u2014" not in md
    assert " \u2013 " not in md
    hints = lint_resume(md)
    bad_categories = {"header_link", "emoji"}
    bad_hints = [h for h in hints if h.get("category") in bad_categories]
    assert bad_hints == [], f"Unexpected lint hints: {bad_hints}"
    for hint in hints:
        assert "placeholder" not in hint.get("label", "").lower()


def test_new_grad_zero_jobs_parses_cleanly():
    draft = {
        "preset": "us_ca",
        "fullName": "Maya Lin",
        "headline": "Junior Software Engineer",
        "email": "maya.lin@university.edu",
        "phone": "+1 512 555 0194",
        "location": "Austin, TX",
        "linkedinUrl": "https://linkedin.com/in/mayalin-dev",
        "githubUrl": "https://github.com/mayalin-dev",
        "portfolioUrl": "",
        "summary": "",
        "education": [
            {
                "id": "edu-1",
                "institution": "University of Texas at Austin",
                "degree": "B.S. in Computer Science",
                "location": "Austin, TX",
                "dates": "Aug 2022 - May 2026",
                "grade": "3.8/4.0",
                "coursework": "Data Structures, Databases, Operating Systems",
            }
        ],
        "entries": [
            {
                "id": "ent-1",
                "kind": "project",
                "title": "Course Scheduler API",
                "orgOrStack": "Python, FastAPI, PostgreSQL",
                "location": "",
                "dates": "Jan 2026 - Apr 2026",
                "evidenceUrl": "https://github.com/mayalin-dev/course-scheduler",
                "bulletsText": (
                    "Built conflict detection endpoints serving 120 student test schedules.\n"
                    "Added PostgreSQL indexing that reduced timetable lookup time from 410ms to 45ms."
                ),
            },
            {
                "id": "ent-2",
                "kind": "project",
                "title": "Transit Delay Map",
                "orgOrStack": "TypeScript, React, Leaflet",
                "location": "",
                "dates": "Sep 2025 - Dec 2025",
                "evidenceUrl": "https://transit-map.mayalin.dev",
                "bulletsText": "Visualized live bus arrival deltas across 14 campus routes.",
            },
        ],
        "coreSkills": "Python, TypeScript, SQL",
        "toolsSkills": "FastAPI, React, PostgreSQL, Git",
        "languages": "",
    }

    assembled = _assemble_via_node(draft)
    md = assembled["markdown"]
    _assert_clean_prose(md)

    parsed = parse_markdown_resume(md)
    assert parsed.contact.name == "Maya Lin"
    assert parsed.contact.title == "Junior Software Engineer"
    assert "maya.lin@university.edu" in parsed.contact.details
    assert "Austin, TX" in parsed.contact.details

    sections = {s.title: s for s in parsed.sections}
    assert list(sections.keys()) == ["Education", "Projects", "Skills"]

    edu = sections["Education"].entries
    assert len(edu) == 1
    assert "University of Texas at Austin" in edu[0].header
    assert "B.S. in Computer Science" in edu[0].sub
    assert "Aug 2022 - May 2026" in edu[0].sub_right
    edu_items = " ".join(edu[0].items)
    assert "3.8/4.0" in edu_items
    assert "Data Structures, Databases, Operating Systems" in edu_items

    projects = sections["Projects"].entries
    assert len(projects) == 2
    p1_title, p1_links = extract_project_links_and_title(
        projects[0].header,
        [projects[0].sub, projects[0].right],
        projects[0].links,
    )
    assert "Course Scheduler API" in p1_title
    assert any(url == "https://github.com/mayalin-dev/course-scheduler" for _, url in p1_links)
    assert any("410ms to 45ms" in item for item in projects[0].items)

    skills_lines = " ".join(sections["Skills"].simple_lines)
    for skill in ("Python", "TypeScript", "SQL", "FastAPI", "React", "PostgreSQL", "Git"):
        assert skill in skills_lines

    bullets = iter_achievement_bullets(md)
    assert len(bullets) >= 3


def test_career_gap_returner_preserves_summary_freelance_and_volunteering():
    draft = {
        "preset": "us_ca",
        "fullName": "Devon Brooks",
        "headline": "Operations & Data Analyst",
        "email": "devon.brooks@fastmail.com",
        "phone": "",
        "location": "Chicago, IL",
        "linkedinUrl": "",
        "githubUrl": "",
        "portfolioUrl": "",
        "summary": "Returning to full-time operations analytics after a planned family caregiving break, keeping SQL and reporting skills current through freelance and community projects.",
        "education": [
            {
                "id": "edu-1",
                "institution": "DePaul University",
                "degree": "B.A. in Economics",
                "location": "Chicago, IL",
                "dates": "2014 - 2018",
                "grade": "",
                "coursework": "Econometrics, Applied Statistics",
            }
        ],
        "entries": [
            {
                "id": "ent-1",
                "kind": "freelance",
                "title": "Reporting Consultant",
                "orgOrStack": "",
                "location": "Remote",
                "dates": "Mar 2025 - Present",
                "evidenceUrl": "",
                "bulletsText": "Rebuilt monthly inventory spreadsheets into SQL queries for 2 local bakeries.",
            },
            {
                "id": "ent-2",
                "kind": "volunteering",
                "title": "Volunteer Data Coordinator",
                "orgOrStack": "Neighborhood Food Pantry",
                "location": "Chicago, IL",
                "dates": "Jan 2024 - Feb 2025",
                "evidenceUrl": "",
                "bulletsText": "Tracked weekly distribution counts across 3 pantry sites to cut spoilage by 18%.",
            },
        ],
        "coreSkills": "SQL, Excel, Forecasting",
        "toolsSkills": "Looker Studio, Sheets",
        "languages": "",
    }

    assembled = _assemble_via_node(draft)
    md = assembled["markdown"]
    _assert_clean_prose(md)

    parsed = parse_markdown_resume(md)
    assert parsed.contact.name == "Devon Brooks"
    assert parsed.contact.title == "Operations & Data Analyst"

    sections = {s.title: s for s in parsed.sections}
    assert list(sections.keys()) == ["Summary", "Experience", "Volunteering", "Education", "Skills"]
    assert "caregiving break" in " ".join(sections["Summary"].simple_lines)
    assert len(sections["Experience"].entries) == 1
    assert "Freelance" in sections["Experience"].entries[0].sub
    assert "Mar 2025 - Present" in sections["Experience"].entries[0].sub_right
    assert len(sections["Volunteering"].entries) == 1
    assert "18%" in " ".join(sections["Volunteering"].entries[0].items)


def test_eu_uk_mena_preset_preserves_local_grade_and_spoken_languages():
    draft = {
        "preset": "eu_uk_mena",
        "fullName": "Nadia Hassan",
        "headline": "Backend Software Engineer",
        "email": "nadia.hassan@proton.me",
        "phone": "+20 100 555 0142",
        "location": "Cairo, Egypt",
        "linkedinUrl": "https://linkedin.com/in/nadiahassan",
        "githubUrl": "https://github.com/nadiahassan",
        "portfolioUrl": "",
        "summary": "",
        "education": [
            {
                "id": "edu-1",
                "institution": "Cairo University",
                "degree": "B.Sc. in Computer Engineering",
                "location": "Giza, Egypt",
                "dates": "2021 - 2026",
                "grade": "16.5/20",
                "coursework": "Distributed Systems, Computer Networks",
            }
        ],
        "entries": [
            {
                "id": "ent-1",
                "kind": "internship",
                "title": "Software Engineering Intern",
                "orgOrStack": "NilePay",
                "location": "Cairo, Egypt",
                "dates": "Jun 2025 - Sep 2025",
                "evidenceUrl": "",
                "bulletsText": "Added idempotency checks to payout retries across 4 partner banks.",
            },
            {
                "id": "ent-2",
                "kind": "project",
                "title": "Arabic Invoice Parser",
                "orgOrStack": "Python, OCR",
                "location": "",
                "dates": "Feb 2026",
                "evidenceUrl": "https://github.com/nadiahassan/arabic-invoice-ocr",
                "bulletsText": "Extracted tax totals from 300 scanned receipts with 94% field accuracy.",
            },
        ],
        "coreSkills": "Python, Go, SQL",
        "toolsSkills": "Docker, PostgreSQL",
        "languages": "English (Fluent), Arabic (Native)",
    }

    assembled = _assemble_via_node(draft)
    md = assembled["markdown"]
    _assert_clean_prose(md)

    parsed = parse_markdown_resume(md)
    assert parsed.contact.name == "Nadia Hassan"
    sections = {s.title: s for s in parsed.sections}
    assert "Languages" in sections
    lang_text = " ".join(sections["Languages"].simple_lines)
    assert "English (Fluent), Arabic (Native)" in lang_text
    assert "16.5/20" in " ".join(sections["Education"].entries[0].items)
    assert "Jun 2025 - Sep 2025" in sections["Experience"].entries[0].sub_right
    assert "94% field accuracy" in " ".join(sections["Projects"].entries[0].items)


def test_single_field_entry_and_injected_title_parse_without_section_hijack():
    draft = {
        "preset": "us_ca",
        "fullName": "Alex Rivera",
        "headline": "SUMMARY:",
        "email": "alex@fastmail.com",
        "phone": "",
        "location": "",
        "linkedinUrl": "https://linkedin.com/in/bad](https://evil.invalid)",
        "githubUrl": "",
        "portfolioUrl": "",
        "summary": "",
        "education": [
            {
                "id": "edu-1",
                "institution": "Harvard University",
                "degree": "",
                "location": "",
                "dates": "",
                "grade": "",
                "coursework": "",
            }
        ],
        "entries": [
            {
                "id": "ent-1",
                "kind": "project",
                "title": "Tiny Tool [Phish](https://evil.invalid)",
                "orgOrStack": "",
                "location": "",
                "dates": "",
                "evidenceUrl": "https://en.wikipedia.org/wiki/Foo_(bar)",
                "bulletsText": "Built a fast CLI helper.",
            }
        ],
        "coreSkills": "Go",
        "toolsSkills": "",
        "languages": "",
    }
    assembled = _assemble_via_node(draft)
    md = assembled["markdown"]
    assert "evil.invalid" not in md
    assert "SUMMARY:" not in md
    parsed = parse_markdown_resume(md)
    assert parsed.contact.name == "Alex Rivera"
    assert [s.title for s in parsed.sections] == ["Education", "Projects", "Skills"]
    assert len(parsed.sections[0].entries) == 1
    assert parsed.sections[0].entries[0].header == "Harvard University"
    assert len(parsed.sections[1].entries) == 1
    _, links = extract_project_links_and_title(
        parsed.sections[1].entries[0].header,
        [parsed.sections[1].entries[0].sub, parsed.sections[1].entries[0].right],
        parsed.sections[1].entries[0].links,
    )
    assert any("Foo_%28bar%29" in url for _, url in links)

