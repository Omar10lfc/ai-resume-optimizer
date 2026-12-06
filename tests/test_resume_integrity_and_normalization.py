"""Tests for deep resume integrity and normalization modules (Candidate 3)."""

import ast
import os
import subprocess
import sys
from collections import defaultdict
from pathlib import Path

os.environ["LANGCHAIN_TRACING_V2"] = "false"
os.environ.setdefault("GROQ_API_KEY", "gsk_test_dummy_key_for_tests")

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT))

import agent.helpers as helpers  # noqa: E402
import agent.resume_integrity as resume_integrity  # noqa: E402
import agent.resume_normalization as resume_normalization  # noqa: E402


def test_modules_load_without_heavy_or_server_imports():
    """In-process isolation: core integrity/normalization/helper modules import no server or LLM stack."""
    for mod in ("agent.resume_integrity", "agent.resume_normalization", "agent.helpers"):
        proc = subprocess.run(
            [
                sys.executable,
                "-c",
                (
                    f"import sys, {mod}; "
                    "heavy = [m for m in ('server', 'langgraph', 'langchain', "
                    "'langchain_core', 'langchain_groq', 'agent.config', "
                    "'agent.fallback_pdf', 'agent.db_utils') if m in sys.modules]; "
                    "assert not heavy, f'Unexpected heavy/shim imports for "
                    f"{mod}: {{heavy}}'"
                ),
            ],
            cwd=str(REPO_ROOT),
            capture_output=True,
            text=True,
            check=True,
        )
        assert proc.returncode == 0


def test_helpers_shims_removed_and_fallback_pdf_cycle_broken():
    """agent/helpers.py has zero intra-package imports and zero shim exports."""
    helpers_tree = ast.parse((REPO_ROOT / "agent" / "helpers.py").read_text(encoding="utf-8"))
    relative_imports = [
        node
        for node in ast.walk(helpers_tree)
        if isinstance(node, ast.ImportFrom) and node.level > 0
    ]
    assert relative_imports == [], f"Expected zero intra-package imports in helpers.py, found {relative_imports}"

    for shim_attr in ("ensure_db_migrations", "remove_wal_residue", "db_schema_version", "_html_to_pdf", "_sanitize_html_for_pdf"):
        assert not hasattr(helpers, shim_attr), f"Shim attribute still present on agent.helpers: {shim_attr}"

    # Verify static 2-node import graph has no (agent.fallback_pdf, agent.helpers) cycle
    graph: dict[str, set[str]] = defaultdict(set)
    agent_mods: dict[str, Path] = {}
    for p in sorted((REPO_ROOT / "agent").rglob("*.py")):
        if "__pycache__" in p.parts:
            continue
        rel = p.relative_to(REPO_ROOT).with_suffix("")
        mod_name = ".".join(rel.parts)
        if mod_name.endswith(".__init__"):
            mod_name = mod_name[:-9]
        agent_mods[mod_name] = p

    for mod_name, p in agent_mods.items():
        tree = ast.parse(p.read_text(encoding="utf-8"))
        pkg_parts = mod_name.split(".") if p.name == "__init__.py" else mod_name.split(".")[:-1]
        for node in ast.walk(tree):
            if isinstance(node, ast.ImportFrom):
                if node.level > 0:
                    base = pkg_parts[: len(pkg_parts) - node.level + 1]
                    target = ".".join(base + ([node.module] if node.module else []))
                else:
                    target = node.module or ""
                if target in agent_mods and target != mod_name:
                    graph[mod_name].add(target)

    assert not (
        "agent.helpers" in graph["agent.fallback_pdf"]
        and "agent.fallback_pdf" in graph["agent.helpers"]
    )


def test_apply_resume_integrity_runs_full_ordered_guardrail_pipeline():
    source_resume = (
        "Jane Roe\n"
        "Austin, TX | jane@example.com | https://github.com/janeroe | https://linkedin.com/in/janeroe\n\n"
        "## Experience\n"
        "**Software Engineer** | Acme | 2022 - Present\n"
        "- Built backend APIs reducing latency by 45% across 12 services.\n"
        "- Improved search precision to 96.2%.\n"
    )
    human_notes = "Aegis: Built workflow telemetry orchestrator with FastAPI."
    missing_skills = "- Experience with n8n\nDo NOT feature: Terraform.\n"

    draft = (
        "# Jane Roe\n"
        "Austin, TX | jane@example.com | https://github.com/janeroe | N/A\n\n"
        "## Experience\n"
        "**Software Engineer** | Acme | Location not specified | 62 % faster | 2022 - Present\n"
        "- Built backend APIs with Claude\u202fCode and Hands\u2011on optimization hitting 45 % throughput.\n"
        "- Automated workflows with n8n cutting manual triage by 35%.\n"
        "- Deployed cloud stacks with Terraform.\n\n"
        "## Certifications\n"
        "- AWS Solutions Architect (2025)\n"
        "DECLINED: Terraform experience not supported by evidence\n"
    )

    res = resume_integrity.apply_resume_integrity(
        draft,
        resume_text=source_resume,
        human_notes=human_notes,
        missing_skills=missing_skills,
    )

    assert isinstance(res, resume_integrity.ResumeIntegrityResult)
    assert res.declined_requests == ["Terraform experience not supported by evidence"]
    assert "DECLINED:" not in res.text
    assert "\u202f" not in res.text and "\u2011" not in res.text
    assert "Claude Code" in res.text and "Hands-on" in res.text
    assert "45%" in res.text
    assert "## Certifications" not in res.text
    assert "n8n" not in res.text
    assert "Terraform" not in res.text
    assert "35%" not in res.text
    assert "62%" in res.unevidenced_metrics
    assert "linkedin.com/in/janeroe" in res.text
    assert "Location not specified" not in res.text
    assert "N/A" not in res.text
    assert any("no longer" in w.lower() or "96.2%" in w for w in res.guardrail_warnings)
    assert "Aegis" in res.unused_context_terms
    assert res.scrub_removals  # gap-echo / metric removals recorded


def test_apply_resume_integrity_protects_empty_scrub_draft():
    source_resume = "# Sam Lee\nsam@example.com\n\n## Skills\n**Core**: Python\n"
    draft = "- Built n8n pipelines cutting latency by 40%.\n"
    res = resume_integrity.apply_resume_integrity(
        draft,
        resume_text=source_resume,
        missing_skills="- Experience with n8n",
    )
    # Pathological all-removed draft keeps non-empty content and warns loudly.
    assert "Built n8n pipelines" in res.text
    assert any("kept draft" in w for w in res.guardrail_warnings)


def test_public_metric_and_residue_interfaces():
    assert resume_integrity.metric_matches_evidence("96.2%", "Improved accuracy to 96%", ["96%"]) is True
    assert resume_integrity.metric_matches_evidence("380 ms", "Latency 400 ms", ["400 ms"]) is False
    assert resume_integrity.metric_matches_evidence("42.69%", "Accuracy reached 42.69 % overall", []) is True
    assert resume_integrity.metric_matches_evidence("150/150 benchmark passes", "Passed 150/150 benchmark passes", []) is True

    tokens = [m.group(1) for m in resume_integrity.METRIC_TOKEN_RE.finditer("Cut latency 40% (2.6x) to 1.7 ms; 10/10 tests")]
    assert tokens == ["40%", "2.6x", "1.7 ms", "10/10"]

    assert resume_integrity.tidy_removal_residue("Built tools ()  , fast .") == "Built tools, fast."


def test_resume_normalization_repairs_pdf_shapes_links_and_sections():
    dirty_md = (
        "# Jane Roe\n"
        "Cairo | jane@example.com\n\n"
        "## Education\n"
        "Egypt-Japan University of Science and Technology (E-JUST), Alexandria - Oct 2022 to Jun 2026\n"
        "B.Sc. in Computer Science\n\n"
        "## Projects\n"
        "[Smart Lecture](https://demo.example.com) [(Grad)](https://github.com/j/repo) [Sep 2025 - Jun 2026 | Live Demo |](https://demo.example.com)\n"
        "- Fine-tuned CAMeL-BERT\n"
        "+ FAISS retrieval stack achieving halluci-\n"
        "nated token reduction.\n"
        "- Trained multi-\n"
        "class classifiers.\n\n"
        "## Skills\n"
        "Languages: Python, TypeScript,\n"
        "Go\n"
    )
    cleaned = resume_normalization.normalize_markdown_links(dirty_md)
    assert "**Egypt-Japan University of Science and Technology (E-JUST)** | Alexandria | B.Sc. in Computer Science | Oct 2022 to Jun 2026" in cleaned
    assert "**Smart Lecture** [Live Demo](https://demo.example.com)" in cleaned
    assert "CAMeL-BERT + FAISS retrieval stack" in cleaned
    assert "hallucinated" in cleaned
    assert "multi-class" in cleaned
    assert "Languages: Python, TypeScript, Go" in cleaned

    targets = resume_normalization.markdown_link_targets(cleaned)
    assert targets == frozenset({"demo.example.com", "github.com/j/repo"})

    assert resume_normalization.canonical_feedback_section("work experience") == "Experience"
    assert resume_normalization.canonical_feedback_section("formatting") is None

    blocks = resume_normalization.split_markdown_sections("## Summary\nOld summary\n\n## Skills\nPython\n")
    assert blocks == [
        ("Professional Summary", "## Summary", "Old summary"),
        ("Technical Skills", "## Skills", "Python"),
    ]
    merged, replaced = resume_normalization.merge_rewritten_sections(
        "# Jane Roe\n\n## Summary\nOld summary\n\n## Skills\nPython\n",
        {"Professional Summary": "New concise summary."},
    )
    assert replaced == ["Professional Summary"]
    assert merged.startswith("# Jane Roe\n\n## Summary\nNew concise summary.")
    assert "## Skills\nPython" in merged
