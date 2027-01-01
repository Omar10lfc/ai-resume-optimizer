import test from "node:test";
import assert from "node:assert/strict";
import fs from "node:fs";
import path from "node:path";
import React from "react";
import { renderToStaticMarkup } from "react-dom/server";
import { createServer } from "vite";

import {
  computeFunnelDiagnostic,
  computeInsightsAnalytics,
} from "../src/lib/insightsAnalytics.ts";
import {
  clearLocalWorkspace,
  createLocalVaultItem,
  getLocalInsightsAnalytics,
  recordLocalApplicationAttempt,
  setLocalWorkspaceDriverForTests,
  updateLocalApplication,
} from "../src/lib/localWorkspaceStore.ts";

function utcSec(year, month, day, hour = 12) {
  return Date.UTC(year, month - 1, day, hour, 0, 0) / 1000;
}

function makeMemoryDriver() {
  let snapshot = null;
  return {
    async read() {
      return snapshot === null ? null : structuredClone(snapshot);
    },
    async write(state) {
      snapshot = structuredClone(state);
    },
    async clear() {
      snapshot = null;
    },
  };
}

test("computeInsightsAnalytics handles UTC leap year, year rollover, and 60-bucket cap", () => {
  const state = {
    applications: [
      {
        id: 1,
        title: "Leap Day Role",
        status: "tailored",
        applied_at: null,
        created_at: utcSec(2024, 2, 29, 23),
        updated_at: utcSec(2024, 2, 29, 23),
        runs: [{ id: 1, score: 80, ats_percentage: 76, llm_score: 86, created_at: utcSec(2024, 2, 29, 23) }],
      },
      {
        id: 2,
        title: "Year End Role",
        status: "tailored",
        applied_at: null,
        created_at: utcSec(2025, 12, 31, 23),
        updated_at: utcSec(2025, 12, 31, 23),
        runs: [{ id: 2, score: 86, ats_percentage: 84, llm_score: 89, created_at: utcSec(2025, 12, 31, 23) }],
      },
      {
        id: 3,
        title: "New Year Role",
        status: "applied",
        applied_at: utcSec(2026, 1, 1, 2),
        created_at: utcSec(2026, 1, 1, 1),
        updated_at: utcSec(2026, 1, 1, 2),
        runs: [{ id: 3, score: 92, ats_percentage: 90, llm_score: 95, created_at: utcSec(2026, 1, 1, 1) }],
      },
    ],
    proof_items: [
      {
        id: 1,
        title: "Latency win",
        story: "Cut p95 by 42%",
        skills: ["Redis"],
        story_lens: "success",
        source_app_id: null,
        created_at: utcSec(2026, 1, 2, 12),
        updated_at: utcSec(2026, 1, 2, 12),
      },
    ],
  };

  const now = utcSec(2026, 1, 10, 12);
  const byMonth = computeInsightsAnalytics(state, "all", "month", now);
  const mMap = Object.fromEntries(byMonth.activity_series.map((p) => [p.key, p]));
  assert.equal(mMap["2024-02"].tailored, 1);
  assert.equal(mMap["2025-12"].tailored, 1);
  assert.equal(mMap["2026-01"].tailored, 1);
  assert.equal(mMap["2026-01"].applied, 1);
  assert.equal(mMap["2026-01"].brag_entries, 1);
  assert.equal(byMonth.totals.median_ats_score, 84);
  assert.deepEqual(byMonth.totals.deltas.tailored, { diff: null, pct: null });

  const byQuarter = computeInsightsAnalytics(state, "all", "quarter", now);
  const qMap = Object.fromEntries(byQuarter.activity_series.map((p) => [p.key, p]));
  assert.equal(qMap["2024-Q1"].tailored, 1);
  assert.equal(qMap["2025-Q4"].tailored, 1);
  assert.equal(qMap["2026-Q1"].tailored, 1);

  const byYear = computeInsightsAnalytics(state, "all", "year", now);
  const yMap = Object.fromEntries(byYear.activity_series.map((p) => [p.key, p]));
  assert.equal(yMap["2024"].tailored, 1);
  assert.equal(yMap["2025"].tailored, 1);
  assert.equal(yMap["2026"].tailored, 1);

  const byWeek = computeInsightsAnalytics(state, "all", "week", now);
  assert.equal(byWeek.activity_series.length, 60);
  const wMap = Object.fromEntries(byWeek.activity_series.map((p) => [p.key, p]));
  assert.equal(wMap["2025-12-29"].tailored, 2);
});

test("computeInsightsAnalytics handles zero-denominator deltas and funnel diagnostic thresholds", () => {
  const empty = computeInsightsAnalytics({ applications: [], proof_items: [] }, "90d", "month", utcSec(2026, 6, 15));
  assert.equal(empty.totals.tailored, 0);
  assert.equal(empty.totals.median_ats_score, null);
  assert.deepEqual(empty.totals.deltas.tailored, { diff: 0, pct: null });
  assert.equal(empty.diagnostic.stage, "insufficient_data");

  // Prototype-key safety check
  const protoSafe = computeInsightsAnalytics(
    {
      applications: [{ id: 1, status: "toString", created_at: utcSec(2026, 6, 1) }],
      proof_items: [],
      debriefs: [{ created_at: utcSec(2026, 6, 1), questions: [{ category: "constructor" }] }],
    },
    "toString",
    "month",
    utcSec(2026, 6, 15),
  );
  assert.equal(protoSafe.range, "1y");
  assert.equal(protoSafe.question_breakdown[0]?.category, "other");
  assert.equal(protoSafe.question_breakdown[0]?.label, "Other");

  assert.equal(computeFunnelDiagnostic({ tailored: 6, applied: 4, interviewing: 0, offer: 0 }).stage, "insufficient_data");
  assert.equal(computeFunnelDiagnostic({ tailored: 12, applied: 10, interviewing: 1, offer: 0 }).stage, "targeting_or_resume");
  assert.equal(computeFunnelDiagnostic({ tailored: 12, applied: 10, interviewing: 4, offer: 0 }).stage, "onsite_to_offer");
  assert.equal(computeFunnelDiagnostic({ tailored: 12, applied: 10, interviewing: 4, offer: 1 }).stage, "healthy");

  for (const counts of [
    { tailored: 0, applied: 0, interviewing: 0, offer: 0 },
    { tailored: 10, applied: 10, interviewing: 0, offer: 0 },
    { tailored: 10, applied: 10, interviewing: 4, offer: 0 },
    { tailored: 10, applied: 10, interviewing: 4, offer: 1 },
  ]) {
    const diag = computeFunnelDiagnostic(counts);
    assert.equal(diag.headline.includes("\u2014"), false);
    assert.equal(diag.explanation.includes("\u2014"), false);
    assert.equal(diag.headline.includes(" \u2013 "), false);
    assert.equal(diag.explanation.includes(" \u2013 "), false);
  }
});

test("getLocalInsightsAnalytics matches computeInsightsAnalytics in stateless mode", async () => {
  setLocalWorkspaceDriverForTests(makeMemoryDriver());
  try {
    await clearLocalWorkspace();
    const rec = await recordLocalApplicationAttempt(
      "Platform Engineer\nBuild FastAPI and Kubernetes services",
      "Built FastAPI APIs",
      "11111111-1111-1111-1111-111111111111",
      {
        session: "11111111-1111-1111-1111-111111111111",
        optimized_resume: "Built FastAPI APIs",
        cover_letter: "Hello",
        interview_questions: "Q1",
        ats_result: "Good",
        feedback: "Clear",
        ats_percentage: 82,
        score: 84,
        score_class: "good",
        weights: { ats: 0.6, llm: 0.4 },
        artifacts: [],
        status: "done",
      },
    );
    await updateLocalApplication(rec.app_id, { status: "applied" });
    await createLocalVaultItem({
      title: "Postgres tuning",
      story: "Cut query p95 by 38%",
      skills: ["PostgreSQL"],
      story_lens: "leadership",
    });

    const analytics = await getLocalInsightsAnalytics("1y", "month");
    assert.equal(analytics.totals.tailored, 1);
    assert.equal(analytics.totals.applied, 1);
    assert.equal(analytics.totals.brag_entries, 1);
    assert.equal(analytics.totals.median_ats_score, 82);
    assert.equal(analytics.vault_by_lens.leadership, 1);
  } finally {
    setLocalWorkspaceDriverForTests(null);
  }
});

test("CareerCharts and InsightsView SSR enforce SVG accessibility, semantic tokens, and zero slop", async () => {
  const vite = await createServer({
    root: path.resolve("."),
    server: { middlewareMode: true },
    appType: "custom",
    logLevel: "silent",
  });
  try {
    const chartsMod = await vite.ssrLoadModule("/src/components/charts/CareerCharts.tsx");
    const sample = computeInsightsAnalytics(
      {
        applications: [
          {
            id: 1,
            title: "Senior Engineer",
            status: "applied",
            applied_at: utcSec(2026, 6, 5),
            created_at: utcSec(2026, 6, 1),
            updated_at: utcSec(2026, 6, 5),
            runs: [{ id: 1, score: 85, ats_percentage: 82, llm_score: 89, created_at: utcSec(2026, 6, 1) }],
          },
        ],
        proof_items: [
          {
            id: 1,
            title: "Shipped cache",
            story: "Cut latency 40%",
            skills: ["Redis"],
            story_lens: "success",
            source_app_id: null,
            created_at: utcSec(2026, 6, 3),
            updated_at: utcSec(2026, 6, 3),
          },
        ],
      },
      "90d",
      "month",
      utcSec(2026, 6, 15),
    );

    const activityHtml = renderToStaticMarkup(
      React.createElement(chartsMod.ActivityBarChart, { data: sample.activity_series }),
    );
    assert.ok(activityHtml.includes("<svg"));
    assert.ok(activityHtml.includes('class="sr-only"'));
    assert.ok(activityHtml.includes("<table"));
    assert.ok(activityHtml.includes('tabindex="0"'));

    const trendHtml = renderToStaticMarkup(
      React.createElement(chartsMod.ScoreTrendChart, { data: sample.score_trend }),
    );
    assert.ok(trendHtml.includes("<svg"));
    assert.ok(trendHtml.includes("<table"));
    assert.ok(trendHtml.includes('tabindex="0"'));

    const { InsightsView } = await vite.ssrLoadModule("/src/components/InsightsView.tsx");
    const populatedHtml = renderToStaticMarkup(
      React.createElement(InsightsView, {
        onNavigateSpace() {},
        initialData: sample,
      }),
    );
    assert.match(populatedHtml, /<h1[^>]*>Career insights<\/h1>/);
    assert.ok(populatedHtml.includes("Career log"));
    assert.equal(/brag/i.test(populatedHtml), false, "UI copy should use Career log instead of Brag");
    assert.ok(populatedHtml.includes("Prepare review packet"));
    assert.ok(populatedHtml.includes("Open question bank"));
    for (const label of ["30d", "90d", "6m", "1y", "All", "Week", "Month", "Quarter", "Year"]) {
      assert.ok(populatedHtml.includes(label), `Missing filter label: ${label}`);
    }

    const emptySample = computeInsightsAnalytics(
      { applications: [], proof_items: [] },
      "1y",
      "month",
      utcSec(2026, 6, 15),
    );
    const emptyHtml = renderToStaticMarkup(
      React.createElement(InsightsView, {
        onNavigateSpace() {},
        initialData: emptySample,
      }),
    );
    assert.ok(emptyHtml.includes("No activity in this window yet"));

    for (const rel of [
      "src/components/charts/CareerCharts.tsx",
      "src/components/InsightsView.tsx",
      "src/lib/insightsAnalytics.ts",
    ]) {
      const src = fs.readFileSync(path.resolve(rel), "utf-8");
      assert.equal(/#[0-9a-fA-F]{3,8}\b/.test(src), false, `Hardcoded hex color found in ${rel}`);
      assert.equal(src.includes("font-mono"), false, `font-mono found in ${rel}`);
      assert.equal(src.includes("\u2014"), false, `em dash found in ${rel}`);
      assert.equal(src.includes(" \u2013 "), false, `spaced en dash found in ${rel}`);
      assert.equal(src.includes("transition-all"), false, `transition-all found in ${rel}`);
    }
  } finally {
    await vite.close();
  }
});
