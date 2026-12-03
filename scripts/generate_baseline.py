"""Generate deterministic 39-pair corpus scores, gap lists, and timings -> baseline.json."""
import argparse
import json
import os
import sys
import tempfile
import time
from pathlib import Path

os.environ.setdefault("LANGCHAIN_TRACING_V2", "false")
os.environ.setdefault("GROQ_API_KEY", "gsk_test_dummy")

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO))
sys.path.insert(0, str(REPO / "scripts"))

from corpus_data import FINANCE_JDS, TECH_JDS, audit_pdf_geometry, load_corpus_resumes  # noqa: E402
from agent.ats import compute_ats_match  # noqa: E402
from agent.bullet_impact import compute_bullet_impact  # noqa: E402
from agent.html_render import HAVE_BROWSER, html_to_pdf, render_density_tiers, render_resume_html  # noqa: E402
from agent.latex_render import (  # noqa: E402
    HAVE_PDFLATEX,
    latex_to_pdf,
    parse_markdown_resume,
    pdf_page_count,
    render_compact_tiers,
    render_resume_tex,
)
from agent.match import compute_requirement_match_table  # noqa: E402
from agent.pdf_verify import verify_pdf  # noqa: E402
from agent.tool_claims import build_denied_tools  # noqa: E402


def main() -> None:
    parser = argparse.ArgumentParser(description="Generate 39-pair corpus baseline JSON.")
    parser.add_argument("--output", default="baseline.json", help="Output JSON filename or path.")
    args = parser.parse_args()
    resumes = load_corpus_resumes()
    geometry_timings = []
    with tempfile.TemporaryDirectory(prefix="baseline39_") as tmp:
        tmp_dir = Path(tmp)
        for name, md in resumes.items():
            data = parse_markdown_resume(md)
            g_row: dict = {"resume": name}
            if HAVE_PDFLATEX:
                t0 = time.perf_counter()
                tex = render_resume_tex(data, compact=False)
                r_dir = tmp_dir / name / "latex"
                pdf = latex_to_pdf(tex, r_dir, "base.pdf")
                pages = pdf_page_count(pdf) if pdf else 0
                if pages and pages > 1:
                    tiered = render_compact_tiers(data, r_dir, "shipped.pdf")
                    if tiered:
                        pdf = tiered["pdf_path"]
                dt_tex = time.perf_counter() - t0
                audit = audit_pdf_geometry(pdf)
                v = verify_pdf(pdf, expected_pages=1, required_literals=[])
                g_row["latex"] = {
                    "time_s": round(dt_tex, 3),
                    "pages": audit["pages"],
                    "margin_ovf": len(audit["right_margin_overflows"]),
                    "verify_ok": v["ok"],
                }
            if HAVE_BROWSER:
                t0 = time.perf_counter()
                h_dir = tmp_dir / name / "html"
                html = render_resume_html(data, theme="classic")
                h_pdf = html_to_pdf(html, h_dir, "base.pdf")
                h_pages = pdf_page_count(h_pdf) if h_pdf else 0
                if h_pages and h_pages > 1:
                    tiered = render_density_tiers(data, h_dir, "shipped.pdf", theme="classic")
                    if tiered:
                        h_pdf = tiered["pdf_path"]
                dt_h = time.perf_counter() - t0
                h_audit = audit_pdf_geometry(h_pdf)
                h_v = verify_pdf(h_pdf, expected_pages=1, required_literals=[])
                g_row["html"] = {
                    "time_s": round(dt_h, 3),
                    "pages": h_audit["pages"],
                    "margin_ovf": len(h_audit["right_margin_overflows"]),
                    "verify_ok": h_v["ok"],
                }
            geometry_timings.append(g_row)

    pairs = []
    t_all = time.perf_counter()
    for r_name, md in resumes.items():
        jds = FINANCE_JDS if "non_tech" in r_name else TECH_JDS
        bi = compute_bullet_impact(md)
        for jd_name, jd_text in jds.items():
            t0 = time.perf_counter()
            ats = compute_ats_match(jd_text, md)
            req = compute_requirement_match_table(jd_text, md)
            denied = sorted(build_denied_tools(md, job_text=jd_text))
            elapsed_ms = round((time.perf_counter() - t0) * 1000, 2)
            missing_keywords = [
                kw["keyword"] for kw in ats.get("keywords", []) if not kw.get("found")
            ]
            gap_requirements = [
                {
                    "requirement": r["requirement"],
                    "status": r["status"],
                    "missing": r.get("missing") or [],
                }
                for r in req
                if r.get("status") in {"gap", "partial"}
            ]
            pairs.append({
                "resume": r_name,
                "jd": jd_name,
                "fit_tier": "high" if "high" in jd_name else ("mid" if "mid" in jd_name else "poor"),
                "ats_percentage": ats["percentage"],
                "keywords_found": sum(1 for kw in ats.get("keywords", []) if kw.get("found")),
                "keywords_total": len(ats.get("keywords", [])),
                "missing_keywords": missing_keywords,
                "requirement_counts": {
                    "covered": sum(1 for r in req if r["status"] == "covered"),
                    "partial": sum(1 for r in req if r["status"] == "partial"),
                    "gap": sum(1 for r in req if r["status"] == "gap"),
                    "total": len(req),
                },
                "gap_list": gap_requirements,
                "denied_tools": denied,
                "bullet_impact_summary": {
                    "high": sum(1 for b in bi if b["grade"] == "high"),
                    "medium": sum(1 for b in bi if b["grade"] == "medium"),
                    "low": sum(1 for b in bi if b["grade"] == "low"),
                },
                "scoring_time_ms": elapsed_ms,
            })

    summary_by_tier = {}
    for tier in ("high", "mid", "poor"):
        sub = [p for p in pairs if p["fit_tier"] == tier]
        summary_by_tier[tier] = {
            "count": len(sub),
            "avg_ats_percentage": round(sum(p["ats_percentage"] for p in sub) / len(sub), 2),
            "avg_req_covered": round(sum(p["requirement_counts"]["covered"] for p in sub) / len(sub), 2),
            "avg_req_gap": round(sum(p["requirement_counts"]["gap"] for p in sub) / len(sub), 2),
            "avg_scoring_ms": round(sum(p["scoring_time_ms"] for p in sub) / len(sub), 2),
        }

    baseline = {
        "note": (
            "Post-Issue 2 baseline across 39 pairs (13 resumes x 3 JDs). "
            "Issue 2 changed keyword weighting and named-tool/credential rules, so old pre-Issue 2 numbers are not comparable."
        ),
        "generated_at_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "total_pairs": len(pairs),
        "total_scoring_elapsed_s": round(time.perf_counter() - t_all, 3),
        "summary_by_fit_tier": summary_by_tier,
        "geometry_timings": geometry_timings,
        "pairs": pairs,
    }
    out_path = Path(args.output)
    dest = out_path if out_path.is_absolute() else (REPO / out_path)
    dest.write_text(json.dumps(baseline, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"Wrote {dest} ({len(pairs)} pairs)")


if __name__ == "__main__":
    main()
