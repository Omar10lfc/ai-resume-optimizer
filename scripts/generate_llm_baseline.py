"""Run scanner and reviewer LLM stages across the 39-pair corpus -> llm_baseline.json.

Records scanner gaps, reviewer score, timeout/fallback rate, and model per call
without storing raw resume text or PII in the output file.
"""
import json
import os
import statistics
import sys
import time
from pathlib import Path

from dotenv import load_dotenv

REPO = Path(__file__).resolve().parents[1]
load_dotenv(REPO / ".env", override=True)
os.environ.setdefault("LANGCHAIN_TRACING_V2", "false")

sys.path.insert(0, str(REPO))
sys.path.insert(0, str(REPO / "scripts"))

from corpus_data import FINANCE_JDS, TECH_JDS, load_corpus_resumes  # noqa: E402
from agent import config as cfg  # noqa: E402
from agent.llm_gateway import default_gateway, resolve_model_name  # noqa: E402
from agent.nodes.reviewer import reviewer_node  # noqa: E402
from agent.nodes.scanner import scanner_node  # noqa: E402


def main() -> None:
    if not os.environ.get("GROQ_API_KEY") or os.environ["GROQ_API_KEY"].startswith("gsk_test"):
        raise RuntimeError("Valid GROQ_API_KEY required to run LLM baseline.")

    resumes = load_corpus_resumes()
    scanner_model_name = resolve_model_name(
        default_gateway().get_model("strict"), default=cfg._PRIMARY_MODEL
    )
    rows = []

    for r_name, md in resumes.items():
        jds = FINANCE_JDS if "non_tech" in r_name else TECH_JDS
        for jd_name, jd_text in jds.items():
            state_scan = {
                "job_text": jd_text,
                "resume_text": md,
                "human_notes": "",
                "declined_requests": [],
            }
            ts0 = time.perf_counter()
            scan_out = scanner_node(state_scan)
            scan_s = round(time.perf_counter() - ts0, 3)

            gaps = [
                line.lstrip("-•*· ").strip()
                for line in (scan_out.get("missing_skills") or "").splitlines()
                if line.strip()
            ]
            triage = [
                {"skill": g.get("skill", ""), "status": g.get("status", "")}
                for g in (scan_out.get("gap_triage") or [])
                if isinstance(g, dict)
            ]

            state_rev = {
                "resume_text": md,
                "optimized_resume": md,
                "job_text": jd_text,
                "human_notes": "",
                "declined_requests": [],
                "guardrail_warnings": [],
                "scrub_removals": [],
            }
            tr0 = time.perf_counter()
            rev_out = reviewer_node(state_rev)
            rev_s = round(time.perf_counter() - tr0, 3)

            row = {
                "resume": r_name,
                "jd": jd_name,
                "fit_tier": "high" if "high" in jd_name else ("mid" if "mid" in jd_name else "poor"),
                "scanner": {
                    "model": scanner_model_name,
                    "latency_s": scan_s,
                    "gaps": gaps,
                    "gap_triage": triage,
                },
                "reviewer": {
                    "model": rev_out.get("reviewer_model") or "",
                    "method": rev_out.get("reviewer_method") or "",
                    "fallback_used": bool(rev_out.get("reviewer_fallback_used")),
                    "review_failed": bool(rev_out.get("review_failed")),
                    "llm_quality_score": rev_out.get("llm_quality_score"),
                    "feedback_sections": rev_out.get("feedback_sections") or [],
                    "latency_s": rev_s,
                },
            }
            rows.append(row)
            print(
                f"{r_name:24s} x {jd_name:22s} | "
                f"scan={scan_s:5.2f}s ({len(gaps)} gaps) | "
                f"rev={rev_s:5.2f}s q={rev_out.get('llm_quality_score')} "
                f"model={rev_out.get('reviewer_model')} method={rev_out.get('reviewer_method')} "
                f"fb={rev_out.get('reviewer_fallback_used')}"
            )

    rev_latencies = sorted(r["reviewer"]["latency_s"] for r in rows)
    fallback_count = sum(1 for r in rows if r["reviewer"]["fallback_used"])
    timeout_fallback_count = sum(1 for r in rows if r["reviewer"]["method"] == "fast_fallback")
    schema_refusal_fallback_count = sum(
        1 for r in rows if r["reviewer"]["method"] == "json_schema_fallback"
    )
    failed_count = sum(1 for r in rows if r["reviewer"]["review_failed"])

    out = {
        "note": (
            f"LLM-stage outputs across {len(rows)} pairs using REVIEWER_TIMEOUT_SECONDS="
            f"{cfg.REVIEWER_TIMEOUT_SECONDS}s (timeout/schema-refusal fallback to llm_fast)."
        ),
        "generated_at_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "total_pairs": len(rows),
        "reviewer_timeout_seconds": cfg.REVIEWER_TIMEOUT_SECONDS,
        "summary": {
            "scanner_model": scanner_model_name,
            "reviewer_calls": len(rows),
            "fallback_count": fallback_count,
            "fallback_rate_pct": round(100.0 * fallback_count / len(rows), 2) if rows else 0.0,
            "timeout_fallback_count": timeout_fallback_count,
            "schema_refusal_fallback_count": schema_refusal_fallback_count,
            "review_failed_count": failed_count,
            "reviewer_latency_s": {
                "min": rev_latencies[0] if rev_latencies else 0.0,
                "median": round(statistics.median(rev_latencies), 3) if rev_latencies else 0.0,
                "p95": rev_latencies[min(len(rev_latencies) - 1, int(0.95 * len(rev_latencies)))]
                if rev_latencies else 0.0,
                "max": rev_latencies[-1] if rev_latencies else 0.0,
            },
        },
        "pairs": rows,
    }
    dest = REPO / "llm_baseline.json"
    dest.write_text(json.dumps(out, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"\nWrote {dest} ({len(rows)} pairs)")
    print("SUMMARY:", json.dumps(out["summary"], indent=2))


if __name__ == "__main__":
    main()
