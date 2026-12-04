"""Tests for Issue 2: named tools must not be marked 'covered' by generic
neighbor words, short/alphanumeric tools must survive keyword extraction, and
declined tools must never be marked covered.
"""
from hypothesis import given, settings, strategies as st

from agent.ats import _extract_keywords, compute_ats_match
from agent.match import compute_requirement_match_table
from agent.nodes import ats_check as ats_check_mod


TOOL_CASES = [
    "n8n",
    "k3s",
    "s3",
    "ec2",
    "d3",
    "v8",
    "k6",
    "jq",
    "dbt",
    "oauth2",
    "vue3",
    "log4j",
    "web3",
    "airflow",
    "terraform",
    "snowflake",
    "kafka",
    "zapier",
    "langchain",
    "pytorch",
    "databricks",
]

NEIGHBOR_WORDS = [
    "automations",
    "workflows",
    "pipelines",
    "orchestration",
    "integrations",
    "analytics",
    "infrastructure",
    "deployments",
    "microservices",
    "messaging",
]


def test_n8n_declined_tool_never_covered_by_automations():
    """Fixed regression: 'n8n automations that help our internal team' must not
    be 'covered' by ['automations'] when n8n is absent or in declined_requests.
    """
    jd = (
        "## Requirements\n"
        "- Experience building n8n automations that help our internal team.\n"
        "- Strong Python backend skills.\n"
    )
    resume = (
        "## Skills\nPython\n"
        "## Experience\n"
        "- Built internal automations and workflows in Python.\n"
    )

    extracted = _extract_keywords(jd, top_n=20)
    assert "n8n" in extracted

    rows = compute_requirement_match_table(
        jd,
        resume,
        human_notes="",
        declined_requests=["Do NOT feature: n8n"],
    )
    n8n_row = next(r for r in rows if "n8n" in r["requirement"].lower())
    assert n8n_row["status"] != "covered"
    assert "n8n" in n8n_row["missing"]

    # Even if a semantic LLM verifier tried to include 'n8n', declined tools stay uncovered.
    rows_with_sem = compute_requirement_match_table(
        jd,
        resume,
        semantic_matches={"n8n", "automations"},
        human_notes="",
        declined_requests=["Do NOT feature: n8n"],
    )
    n8n_sem_row = next(r for r in rows_with_sem if "n8n" in r["requirement"].lower())
    assert n8n_sem_row["status"] != "covered"
    assert "n8n" in n8n_sem_row["missing"]

    # Without declined_requests, 'automations' alone still cannot cover 'n8n'.
    rows_undeclined = compute_requirement_match_table(jd, resume)
    n8n_undec = next(r for r in rows_undeclined if "n8n" in r["requirement"].lower())
    assert n8n_undec["status"] != "covered"
    assert "n8n" in n8n_undec["missing"]

    # Confirmed human_notes naming n8n DOES cover it when not declined.
    rows_with_notes = compute_requirement_match_table(
        jd,
        resume,
        human_notes="Built internal n8n webhooks for alert routing.",
        declined_requests=[],
    )
    n8n_noted = next(r for r in rows_with_notes if "n8n" in r["requirement"].lower())
    assert n8n_noted["status"] == "covered"
    assert "n8n" in n8n_noted["evidence"]


def test_short_alphanumeric_tool_survives_keyword_extraction_even_under_filler():
    """Short alphanumeric tools like n8n, s3, k3s, v8 must survive top_n extraction
    and not be dropped by digitless tokenization or eclipsed by generic chatter."""
    jd = (
        "## Responsibilities\n"
        + "\n".join(
            f"- Collaborate across teams on scalable internal systems, "
            f"microservices, analytics, pipelines, cloud platforms, "
            f"automation, monitoring, testing, governance, documentation, "
            f"security, reliability, performance, scalability, architecture ({i})."
            for i in range(6)
        )
        + "\n## Requirements\n"
        "- Build n8n automations and S3 storage pipelines with k3s.\n"
    )
    kws = _extract_keywords(jd, top_n=20)
    assert "n8n" in kws
    assert "s3" in kws
    assert "k3s" in kws

    ats = compute_ats_match(jd, "## Experience\nBuilt internal automations and storage pipelines.")
    missing = {r["keyword"] for r in ats["keywords"] if not r["found"]}
    assert {"n8n", "s3", "k3s"}.issubset(missing)


@settings(max_examples=60, deadline=None)
@given(
    tool=st.sampled_from(TOOL_CASES),
    neighbor=st.sampled_from(NEIGHBOR_WORDS),
    extra_filler=st.lists(
        st.sampled_from(["team", "internal", "production", "reliable", "scalable"]),
        min_size=0,
        max_size=3,
    ),
)
def test_named_tools_not_covered_by_neighbor_words_hypothesis(tool, neighbor, extra_filler):
    """Any specific named tool in a requirement must never be classified 'covered'
    merely because a generic neighbor word ('automations', 'workflows', ...) is in the resume.
    """
    filler = " ".join(extra_filler)
    jd = f"## Requirements\n- Experience building {tool} {neighbor} for {filler or 'our team'}.\n"
    resume = (
        "## Skills\nPython, SQL\n"
        "## Experience\n"
        f"- Built {neighbor} for enterprise {filler or 'systems'} using Python.\n"
    )
    rows = compute_requirement_match_table(jd, resume)
    assert len(rows) == 1
    row = rows[0]
    assert row["status"] != "covered"
    assert tool in row["missing"]


@settings(max_examples=30, deadline=None)
@given(
    tool=st.sampled_from(TOOL_CASES),
    neighbor=st.sampled_from(NEIGHBOR_WORDS),
)
def test_declined_tool_never_covered_hypothesis(tool, neighbor):
    """A tool listed in declined_requests can never be marked 'covered', even
    if a semantic match set or neighbor words overlap."""
    jd = f"## Requirements\n- Hands-on {tool} {neighbor} experience.\n"
    resume = f"## Experience\n- Built {neighbor} solutions.\n"
    rows = compute_requirement_match_table(
        jd,
        resume,
        semantic_matches={tool, neighbor},
        declined_requests=[f"Do NOT feature: {tool}"],
    )
    assert len(rows) == 1
    assert rows[0]["status"] != "covered"
    assert tool in rows[0]["missing"]


def test_ats_check_node_passes_human_notes_and_declined_requests(monkeypatch):
    """End-to-end node check: declined_requests prevents coverage in requirement_table."""
    monkeypatch.setattr(
        ats_check_mod,
        "_semantic_verify_missing",
        lambda *_a, **_kw: {"n8n", "automations"},
    )
    state = {
        "job_text": (
            "## Requirements\n"
            "- Build n8n automations for internal operations.\n"
            "- Write Python services.\n"
        ),
        "optimized_resume": "## Skills\nPython\n## Experience\nBuilt automations in Python.",
        "resume_text": "## Skills\nPython\n## Experience\nBuilt automations in Python.",
        "human_notes": "",
        "declined_requests": ["Do NOT feature: n8n"],
        "semantic_matches": ["n8n", "automations"],
        "input_pages": 1,
        "target_pages": 1,
    }
    out = ats_check_mod.ats_check_node(state)
    n8n_row = next(
        r for r in out["requirement_matches"] if "n8n" in r["requirement"].lower()
    )
    assert n8n_row["status"] != "covered"
    assert "n8n" in n8n_row["missing"]


def test_nontech_credentials_cpa_rn_license_pmp_guardrails():
    """Item 6: non-tech licenses and credentials (CPA, RN license, PMP) must
    not be marked 'covered' by generic neighbor words, survive top_n filler,
    and participate in tool-claim denial/sanitization/gap-triage guardrails."""
    from agent.tool_claims import (
        build_denied_tools,
        classify_gap_triage,
        remove_sentences_naming_tools,
        sanitize_feedback,
    )

    filler = "\n".join(
        f"- Collaborate across cross-functional stakeholder operations, "
        f"reporting, compliance, documentation, auditing, governance, "
        f"scheduling, quality assurance, risk management ({i})."
        for i in range(6)
    )
    jd = (
        "## Responsibilities\n"
        f"{filler}\n"
        "## Requirements\n"
        "- Active CPA credential for external financial auditing and tax compliance.\n"
        "- Current RN license for acute bedside patient triage and clinical care.\n"
        "- PMP certification leading enterprise agile program delivery.\n"
    )
    resume = (
        "## Experience\n"
        "- Conducted financial auditing, tax compliance, and clinical care coordination.\n"
        "- Managed agile program delivery with a valid driver's license.\n"
    )

    rows = compute_requirement_match_table(jd, resume, semantic_matches={"rn license", "cpa", "pmp"} if False else None)
    by_req = {r["requirement"]: r for r in rows}

    cpa_row = next(r for k, r in by_req.items() if "CPA" in k)
    rn_row = next(r for k, r in by_req.items() if "RN license" in k)
    pmp_row = next(r for k, r in by_req.items() if "PMP" in k)

    assert cpa_row["status"] != "covered"
    assert any("cpa" in m.lower() for m in cpa_row["missing"])
    assert rn_row["status"] != "covered"
    assert any("rn" in m.lower() for m in rn_row["missing"])
    assert pmp_row["status"] != "covered"
    assert any("pmp" in m.lower() for m in pmp_row["missing"])

    # Declined non-tech credential stays blocked even with semantic match hints.
    rows_decl = compute_requirement_match_table(
        jd,
        resume,
        semantic_matches={"cpa", "rn license", "pmp"},
        declined_requests=["Do NOT feature: CPA", "RN license", "PMP"],
    )
    for tag in ("CPA", "RN license", "PMP"):
        matched = next(r for r in rows_decl if tag in r["requirement"])
        assert matched["status"] != "covered"

    # Full-name aliases in confirmed evidence DO satisfy them cleanly.
    aliased_jd = (
        "## Requirements\n"
        "- Active CPA credential for audits.\n"
        "- Current RN license for nursing.\n"
        "- Active PMP certification for projects.\n"
    )
    aliased_resume = (
        "## Experience & Credentials\n"
        "- Active Certified Public Accountant credential leading financial audits.\n"
        "- Current Registered Nurse delivering acute nursing care.\n"
        "- Active Project Management Professional certification leading enterprise projects.\n"
    )
    rows_alias = compute_requirement_match_table(aliased_jd, aliased_resume)
    for tag in ("CPA", "RN license", "PMP"):
        matched = next(r for r in rows_alias if tag in r["requirement"])
        assert matched["status"] == "covered", f"Expected alias to cover {tag}: {matched}"

    # Tool-claim denial / reviewer feedback / cover letter / gap triage guardrails:
    denied = build_denied_tools(resume, job_text=jd)
    assert {"CPA", "RN license", "PMP"} <= denied
    cleaned_fb, fb_removals = sanitize_feedback(
        "Quantify audit impact with concrete savings. Mention CPA and PMP certification or an active RN license.",
        denied,
    )
    assert fb_removals
    assert "CPA" not in cleaned_fb
    assert "PMP" not in cleaned_fb
    assert "RN license" not in cleaned_fb
    assert "Quantify audit impact" in cleaned_fb

    cleaned_cl, cl_removals = remove_sentences_naming_tools(
        "Brought financial auditing expertise to complex engagements. My Registered Nurse background elevates clinical safety.",
        denied,
        stage="cover letter",
    )
    assert cl_removals
    assert "Registered Nurse" not in cleaned_cl
    assert "financial auditing" in cleaned_cl

    triage = classify_gap_triage("- CPA\n- RN license\n- PMP\n- financial auditing\n", resume)
    by_skill = {g["skill"]: g["status"] for g in triage}
    assert by_skill["CPA"] == "needs_user_input"
    assert by_skill["RN license"] == "needs_user_input"
    assert by_skill["PMP"] == "needs_user_input"
    assert by_skill["financial auditing"] == "rephrasable"


def test_disjunctive_or_requirements_covered_by_exact_or_alias_but_not_neighbors():
    """Item 3: 'A, B, or C' counts as covered when >=1 named alternative has
    exact/alias evidence, while neighbor words never satisfy absent credentials/tools."""
    jd = (
        "## Requirements\n"
        "- Experience building LLM and RAG systems using FAISS, vector search, Hugging Face Transformers, or PyTorch.\n"
        "- Active CPA, PMP, or RN license required for compliance.\n"
        "- Experience with n8n or a similar automation platform.\n"
    )
    # Candidate has PyTorch (one of 4 OR items) and Certified Public Accountant (alias for CPA),
    # plus generic 'automation', but NO n8n.
    resume_hit = (
        "## Experience\n"
        "- Built LLM and RAG workflows using PyTorch in production.\n"
        "- Active Certified Public Accountant leading financial compliance audits.\n"
        "- Built internal automation scripts in Python.\n"
    )
    rows = compute_requirement_match_table(jd, resume_hit)
    llm_row = next(r for r in rows if "PyTorch" in r["requirement"])
    cred_row = next(r for r in rows if "CPA" in r["requirement"])
    n8n_row = next(r for r in rows if "n8n" in r["requirement"])
    assert llm_row["status"] == "covered", f"Expected PyTorch to satisfy OR-list: {llm_row}"
    assert cred_row["status"] == "covered", f"Expected CPA alias to satisfy OR-list: {cred_row}"
    # Guardrail: generic 'automation' NEVER satisfies 'n8n or a similar automation platform'
    assert n8n_row["status"] != "covered"
    assert "n8n" in n8n_row["missing"]

    # Reverse direction: neighbor words alone ('compliance', 'nursing', 'clinical') NEVER cover CPA/PMP/RN license.
    resume_neighbor_only = (
        "## Experience\n"
        "- Financial compliance auditing and clinical patient care coordination.\n"
    )
    rows_miss = compute_requirement_match_table(jd, resume_neighbor_only)
    cred_miss = next(r for r in rows_miss if "CPA" in r["requirement"])
    assert cred_miss["status"] != "covered"


def test_ci_tool_aliases_one_way_toward_cicd_and_guardrail_reverse():
    """Item 3: GitHub Actions / GitLab CI / CircleCI / Jenkins satisfy generic CI/CD,
    but generic CI/CD alone does NOT falsely cover a named CI tool like Jenkins or GitHub Actions."""
    jd_cicd = "## Requirements\n- Experience with Docker and CI/CD pipelines.\n"
    for tool in ("GitHub Actions", "GitLab CI", "CircleCI", "Jenkins"):
        rows = compute_requirement_match_table(
            jd_cicd, f"## Experience\n- Built Docker containers and {tool} pipelines."
        )
        assert len(rows) == 1
        assert rows[0]["status"] == "covered", f"{tool} failed to cover CI/CD: {rows[0]}"
        ats = compute_ats_match(jd_cicd, f"Docker and {tool}")
        found = {k["keyword"] for k in ats["keywords"] if k["found"]}
        assert "ci/cd" in found

    # Reverse guardrail: generic 'CI/CD' must NOT cover named tools Jenkins / GitHub Actions.
    jd_specific = (
        "## Requirements\n"
        "- Experience managing Jenkins build pipelines.\n"
        "- Hands-on workflow automation with GitHub Actions.\n"
    )
    rows_rev = compute_requirement_match_table(
        jd_specific, "## Experience\n- Built automated CI/CD build pipelines and workflow automation."
    )
    assert all(r["status"] != "covered" for r in rows_rev)


def test_job_title_lines_skipped_and_nice_to_have_weighs_less_and_never_blocks_ceiling():
    """Item 3: job title headers never become requirements; Nice to have lines weigh
    less in ATS and do not act as blockers in ats_ceiling."""
    from server.runners import _extract_results

    jd = (
        "Senior AI / Backend Systems Engineer\n"
        "Requirements:\n"
        "- Build production Python APIs and PostgreSQL services.\n"
        "- Nice to have: Redis, Kafka, Terraform, LangGraph.\n"
    )
    resume = "# Senior AI / Backend Systems Engineer\n## Experience\n- Built production Python APIs backed by PostgreSQL services.\n"
    rows = compute_requirement_match_table(jd, resume)
    reqs = [r["requirement"] for r in rows]
    assert not any("Senior AI / Backend Systems Engineer" in r for r in reqs)
    assert len(rows) == 2
    assert rows[0]["status"] == "covered"

    # Nice-to-have tools weigh less than required tools (PostgreSQL=3, nice-to-have Redis/Kafka/Terraform/LangGraph < 3)
    ats = compute_ats_match(jd, resume)
    by_kw = {k["keyword"]: k["weight"] for k in ats["keywords"]}
    assert by_kw["postgresql"] == 3
    for opt_kw in ("redis", "kafka", "terraform", "langgraph"):
        if opt_kw in by_kw:
            assert by_kw[opt_kw] < 3, f"Expected optional keyword {opt_kw} to weigh < 3, got {by_kw[opt_kw]}"

    # Nice-to-have-only unconfirmed gap chip does not pull ats_ceiling below 100
    res = _extract_results({
        "job_text": jd,
        "optimized_resume": resume,
        "score": 85,
        "ats_percentage": ats["percentage"],
        "ats_keywords": ats["keywords"],
        "requirement_matches": rows,
        "gap_triage": [
            {"skill": "Nice to have: Redis, Kafka, Terraform, LangGraph", "status": "needs_user_input", "reason": "optional"},
        ],
    })
    assert res["ats_ceiling"] == 100

