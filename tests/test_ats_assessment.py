"""Interface-level tests for the deep `agent.ats_assessment` module (Candidate 1)."""
import subprocess
import sys


def test_assess_ats_computes_full_assessment_in_one_call():
    from agent.ats_assessment import assess_ats

    jd = (
        "Requirements:\n"
        "- Python, FastAPI, APIs, MCP, Temperature MCP, n8n, Docker\n"
        "- Nice to have: Redis\n"
    )
    resume = "Jane Doe\nBuilt backend Python and FastAPI APIs."
    gap_triage = [
        {
            "skill": "Direct experience with **MCP servers** (FortyGuard Temperature MCP)",
            "status": "needs_user_input",
            "reason": "No mention of MCP in resume.",
        },
        {
            "skill": "Experience with **n8n** workflows",
            "status": "needs_user_input",
            "reason": "No mention of n8n in resume.",
        },
        {
            "skill": "Docker containerization",
            "status": "needs_user_input",
            "reason": "User removed chip.",
        },
    ]

    # First call: user declined Docker only -> ceiling <= potential and Docker is +0
    assessment = assess_ats(
        jd,
        resume,
        source_resume=resume,
        human_notes="",
        gap_triage=gap_triage,
        missing_skills=(
            "- Direct experience with MCP servers (FortyGuard Temperature MCP)\n"
            "- Experience with n8n workflows\n"
            "Do NOT feature: Docker."
        ),
        declined_requests=["Do NOT feature Docker"],
    )

    assert assessment.ats_percentage > 15.0
    assert assessment.low_fit_warning is False
    assert assessment.ats_keywords
    assert assessment.requirement_matches
    assert "python" in assessment.matched_keywords
    assert "fastapi" in assessment.matched_keywords
    assert assessment.ats_formatted.startswith("## ATS Keyword Match:")
    assert assessment.ats_ceiling <= assessment.ats_potential
    assert len(assessment.unfilled_gaps) == 3

    by_label = {g["label"]: g for g in assessment.gap_potentials}
    assert by_label["MCP"]["points"] > 0
    assert by_label["MCP"]["display"] == f"MCP: +{by_label['MCP']['points']}"
    assert by_label["n8n"]["points"] > 0
    assert by_label["Docker"]["points"] == 0

    # Second call: when Improver echoes unconfirmed gaps into declined_requests,
    # per-gap potentials still show unlockable points for MCP and n8n while
    # keeping user-removed ('Do NOT feature: Docker.') at +0.
    echoed = assess_ats(
        jd,
        resume,
        source_resume=resume,
        human_notes="",
        gap_triage=gap_triage,
        missing_skills=(
            "- Direct experience with MCP servers (FortyGuard Temperature MCP)\n"
            "- Experience with n8n workflows\n"
            "Do NOT feature: Docker."
        ),
        declined_requests=[
            "Direct experience with MCP servers (FortyGuard Temperature MCP)",
            "Experience with n8n workflows",
            "Docker",
        ],
    )
    echo_by_label = {g["label"]: g for g in echoed.gap_potentials}
    assert echo_by_label["MCP"]["points"] > 0
    assert echo_by_label["n8n"]["points"] > 0
    assert echo_by_label["Docker"]["points"] == 0

    low_fit = assess_ats(
        "Requirements:\n- Swift, SwiftUI, Kotlin, Xcode, CoreData, Figma\n",
        "Jane Doe\nCashier and customer service associate.",
    )
    assert low_fit.ats_percentage < 15.0
    assert low_fit.low_fit_warning is True


def test_assess_ats_supports_semantic_matches_and_evidence_gated_ceiling():
    from agent.ats_assessment import assess_ats

    jd = "Requirements:\n- Python, FastAPI, Docker, Kubernetes\n"
    resume = "Jane Doe\nBuilt web services in Python and containerized apps with Docker."

    no_sem = assess_ats(jd, resume, source_resume=resume)
    assert no_sem.ats_percentage < 100.0
    # Kubernetes is absent from both resume and human_notes -> blocked in ceiling
    assert no_sem.ats_ceiling < 100

    # Adding Kubernetes in human_notes unlocks its points in ats_ceiling
    with_notes = assess_ats(
        jd,
        resume,
        source_resume=resume,
        human_notes="Deployed FastAPI and Kubernetes services in coursework.",
    )
    assert with_notes.ats_ceiling > no_sem.ats_ceiling

    # Precomputed semantic matches reclassify FastAPI across both ATS and requirement fit
    with_sem = assess_ats(
        jd,
        resume,
        source_resume=resume,
        semantic_matches={"fastapi"},
    )
    assert with_sem.ats_percentage > no_sem.ats_percentage
    kw_map = {k["keyword"]: k for k in with_sem.ats_keywords}
    assert kw_map["fastapi"]["found"] is True
    assert kw_map["fastapi"]["method"] == "semantic"


def test_project_ats_metrics_handles_partial_states_and_bold_dedupe():
    from agent.ats_assessment import project_ats_metrics

    # 1. Precomputed state fast-path returns stored assessment fields directly
    cached = project_ats_metrics({
        "ats_assessment_computed": True,
        "unfilled_gaps": ["MCP"],
        "ats_ceiling": 60,
        "ats_potential": 85,
        "gap_potentials": [{"skill": "MCP", "label": "MCP", "points": 14, "display": "MCP: +14", "keywords": ["mcp"]}],
        "low_fit_warning": False,
    })
    assert cached == {
        "unfilled_gaps": ["MCP"],
        "ats_ceiling": 60,
        "ats_potential": 85,
        "gap_potentials": [{"skill": "MCP", "label": "MCP", "points": 14, "display": "MCP: +14", "keywords": ["mcp"]}],
        "low_fit_warning": False,
    }

    # 2. **bold** markers in gap_triage vs plain declined_requests dedupe properly
    projected = project_ats_metrics({
        "optimized_resume": "Jane Roe\nPython",
        "ats_percentage": 30.0,
        "ats_keywords": [
            {"keyword": "python", "found": True, "weight": 3},
            {"keyword": "n8n", "found": False, "weight": 3},
            {"keyword": "mcp", "found": False, "weight": 3},
            {"keyword": "claude", "found": False, "weight": 1},
        ],
        "gap_triage": [
            {"skill": "Experience with **n8n**", "status": "needs_user_input", "reason": "missing"},
            {"skill": "**MCP** servers", "status": "needs_user_input", "reason": "missing"},
            {"skill": "Hands-on work with **Claude Code**", "status": "needs_user_input", "reason": "missing"},
        ],
        "declined_requests": [
            "Experience with n8n",
            "MCP servers",
            "Hands-on work with Claude Code",
        ],
    })
    assert projected["ats_ceiling"] == 30
    assert projected["low_fit_warning"] is False

    # 3. Minimal unit-test state without ats_keywords or job_text
    minimal = project_ats_metrics({
        "optimized_resume": "Jane Roe\nPython",
        "ats_percentage": 96.0,
        "requirement_matches": [
            *({"status": "covered", "requirement": f"Req {i}", "missing": []} for i in range(24)),
            {"status": "partial", "requirement": "Req 24", "missing": ["PMP"]},
        ],
        "gap_triage": [{"skill": "PMP", "status": "needs_user_input", "reason": "missing"}],
    })
    assert minimal["ats_ceiling"] == 96
    assert minimal["ats_potential"] == 100
    assert minimal["low_fit_warning"] is False


def test_evaluate_polish_gate_lives_in_ats_assessment():
    from agent.ats_assessment import evaluate_polish_gate

    base = {
        "review_failed": False,
        "iteration": 1,
        "score": 82,
        "ats_percentage": 55.0,
        "llm_quality_score": 85,
        "feedback": "Tighten wording.",
        "missing_skills": "- n8n\n- MCP servers\n",
        "gap_triage": [
            {"skill": "n8n", "status": "needs_user_input", "reason": "missing"},
            {"skill": "MCP servers", "status": "needs_user_input", "reason": "missing"},
        ],
        "requirement_matches": [
            {"requirement": "Python APIs", "status": "covered", "missing": []},
            {"requirement": "n8n and MCP", "status": "gap", "missing": ["n8n", "mcp"]},
        ],
        "resume_text": "Built Python APIs.",
        "human_notes": "",
        "declined_requests": [],
    }
    should_polish, reason = evaluate_polish_gate(
        base,
        score_threshold=80,
        max_iterations=2,
        polish_skip_ats_threshold=70,
        polish_skip_quality_threshold=80,
    )
    assert should_polish is False
    assert reason.startswith("skipped:")

    with_notes = {
        **base,
        "human_notes": "Built MCP servers in Python.",
        "declined_requests": ["n8n"],
    }
    should_polish_notes, _ = evaluate_polish_gate(
        with_notes,
        score_threshold=80,
        max_iterations=2,
        polish_skip_ats_threshold=70,
        polish_skip_quality_threshold=80,
    )
    assert should_polish_notes is True

    failed_rev = {**base, "review_failed": True}
    ok_rev, rsn_rev = evaluate_polish_gate(failed_rev, score_threshold=80, max_iterations=2)
    assert ok_rev is False and "reviewer failed" in rsn_rev


def test_ats_assessment_has_no_heavy_or_server_imports():
    proc = subprocess.run(
        [
            sys.executable,
            "-c",
            (
                "import sys, agent.ats_assessment; "
                "bad = [m for m in ('server', 'langgraph', 'langchain_groq', 'agent.graphs') if m in sys.modules]; "
                "assert not bad, f'Unexpected heavy imports: {bad}'"
            ),
        ],
        capture_output=True,
        text=True,
        check=True,
    )
    assert proc.returncode == 0
