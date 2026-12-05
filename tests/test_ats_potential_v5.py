"""Tests for Follow-up Item 1:
- Seniority/title/noise words excluded from ATS keyword list (ats_percentage & potential)
- Per-gap point values ('MCP: +14') in payload with declined tools blocked
- Low-fit warning flag when current ATS < 15%
"""
from agent.ats import _extract_keywords, compute_ats_match
from server import runners


def test_ats_keywords_exclude_seniority_and_title_words():
    jd = (
        "Staff / Senior Principal Mobile Architect & Lead Consumer Engineer\n"
        "Director of Engineering seeking Junior or Mid-level Specialist / Consultant.\n"
        "Requirements:\n"
        "- Expertise building native consumer mobile apps in Swift, SwiftUI, Kotlin, and Figma.\n"
        "- Backend integrations with Python, MCP, and Docker.\n"
    )
    resume = "Jane Doe\nBuilt backend services in Python and Docker."
    kws = _extract_keywords(jd, top_n=25)
    banned = {
        "staff", "senior", "principal", "lead", "director", "architect",
        "engineer", "junior", "specialist", "consultant", "native",
        "consumer", "expertise",
    }
    assert banned.isdisjoint(set(kws)), f"Banned title/seniority words leaked: {banned & set(kws)}"
    for expected in ("swift", "swiftui", "kotlin", "figma", "python", "mcp", "docker"):
        assert expected in kws

    ats = compute_ats_match(jd, resume)
    ats_kw_names = {k["keyword"] for k in ats["keywords"]}
    assert banned.isdisjoint(ats_kw_names)


def test_per_gap_point_values_and_low_fit_warning():
    # Total points = 21:
    #   found: python(3) + fastapi(3) + apis(2) = 8 pts -> 38.1% ATS (>= 15%)
    #   missing reachable: mcp(3) -> 3/21 = +14, n8n(3) -> 3/21 = +14, webhooks(3)
    #   missing declined: docker(3) -> 0 (blocked)
    #   missing optional: redis(1) -> 0 (nice to have)
    ats_keywords = [
        {"keyword": "python", "found": True, "weight": 3},
        {"keyword": "fastapi", "found": True, "weight": 3},
        {"keyword": "apis", "found": True, "weight": 2},
        {"keyword": "mcp", "found": False, "weight": 3},
        {"keyword": "n8n", "found": False, "weight": 3},
        {"keyword": "webhooks", "found": False, "weight": 3},
        {"keyword": "docker", "found": False, "weight": 3},
        {"keyword": "redis", "found": False, "weight": 1},
    ]
    res = runners._extract_results({
        "job_text": (
            "Requirements:\n- Python, FastAPI, APIs, MCP, n8n, webhooks, Docker\n"
            "- Nice to have: Redis\n"
        ),
        "resume_text": "Jane Doe\nPython FastAPI APIs",
        "optimized_resume": "Jane Doe\nPython FastAPI APIs",
        "score": 60,
        "ats_percentage": 38.1,
        "ats_keywords": ats_keywords,
        "gap_triage": [
            {"skill": "Experience working with MCP servers", "status": "needs_user_input", "reason": "missing"},
            {"skill": "Experience with **n8n** workflows", "status": "needs_user_input", "reason": "missing"},
            {"skill": "Docker containerization", "status": "needs_user_input", "reason": "declined"},
        ],
        "declined_requests": ["Do NOT feature Docker"],
    })
    assert res["low_fit_warning"] is False
    by_label = {g["label"]: g for g in res["gap_potentials"]}
    assert by_label["MCP"]["points"] == 14
    assert by_label["MCP"]["display"] == "MCP: +14"
    assert by_label["n8n"]["points"] == 14
    assert by_label["n8n"]["display"] == "n8n: +14"
    assert by_label["Docker"]["points"] == 0

    # Below 15% current ATS -> low_fit_warning is True
    res_low = runners._extract_results({
        "resume_text": "Jane Doe\nExcel analyst",
        "optimized_resume": "Jane Doe\nExcel analyst",
        "score": 15,
        "ats_percentage": 9.5,
        "ats_keywords": [
            {"keyword": "python", "found": False, "weight": 3},
            {"keyword": "mcp", "found": False, "weight": 3},
        ],
        "gap_triage": [
            {"skill": "MCP servers", "status": "needs_user_input", "reason": "missing"},
        ],
    })
    assert res_low["low_fit_warning"] is True


def test_results_dashboard_replaces_single_headline_with_per_gap_and_low_fit_guard():
    from pathlib import Path

    src = (
        Path(__file__).resolve().parents[1]
        / "frontend"
        / "src"
        / "components"
        / "ResultsDashboard.tsx"
    ).read_text(encoding="utf-8")
    assert "Potential if you confirm these gaps" not in src
    assert "only if you have this experience" in src
    assert "gap_potentials" in src
    assert "low_fit_warning" in src


def test_gap_potentials_not_zeroed_by_improver_decline_protocol_echo():
    """On a real run, improver's Decline Protocol echoes every unconfirmed
    needs_user_input gap into declined_requests (even when the user did NOT
    remove the chip via 'Do NOT feature'). Per-gap potentials must still show
    unlockable points ('MCP: +14') while keeping user-removed ('Do NOT feature')
    gaps at +0."""
    # Total = 42 pts (matches real FortyGuard run shape: 6 / 42 = 14% -> 'MCP: +14')
    ats_keywords = [
        {"keyword": "python", "found": True, "weight": 20},
        {"keyword": "mcp", "found": False, "weight": 3},
        {"keyword": "temperature", "found": False, "weight": 3},
        {"keyword": "n8n", "found": False, "weight": 3},
        {"keyword": "docker", "found": False, "weight": 13},
    ]
    res = runners._extract_results({
        "job_text": "Requirements:\n- Python, MCP, Temperature MCP, n8n, Docker\n",
        "resume_text": "Jane Doe\nPython developer",
        "optimized_resume": "Jane Doe\nPython developer",
        "missing_skills": (
            "- Direct experience with MCP servers (FortyGuard Temperature MCP)\n"
            "- Experience with n8n\n"
            "Do NOT feature: Docker."
        ),
        "score": 60,
        "ats_percentage": 47.6,
        "ats_keywords": ats_keywords,
        "gap_triage": [
            {
                "skill": "Direct experience with **MCP servers** (FortyGuard Temperature MCP)",
                "status": "needs_user_input",
                "reason": "No mention of MCP in resume.",
            },
            {
                "skill": "Experience with **n8n**",
                "status": "needs_user_input",
                "reason": "No mention of n8n in resume.",
            },
            {
                "skill": "Docker",
                "status": "needs_user_input",
                "reason": "User removed chip.",
            },
        ],
        # Improver echoed all three omitted items in `declined`, while only Docker
        # was explicitly declined by the user via 'Do NOT feature: Docker.'
        "declined_requests": [
            "Direct experience with MCP servers (FortyGuard Temperature MCP)",
            "Experience with n8n",
            "Docker",
        ],
    })
    by_label = {g["label"]: g for g in res["gap_potentials"]}
    assert by_label["MCP"]["points"] == 14
    assert by_label["MCP"]["display"] == "MCP: +14"
    assert by_label["n8n"]["points"] == 7
    assert by_label["Docker"]["points"] == 0


