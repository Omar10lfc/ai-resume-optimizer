import test from "node:test";
import assert from "node:assert/strict";
import path from "node:path";
import React from "react";
import { renderToStaticMarkup } from "react-dom/server";
import { createServer } from "vite";

import {
  computeFunnelDiagnostic,
  summarizeDebriefRounds,
} from "../src/lib/funnelDiagnostics.ts";
import {
  clearLocalWorkspace,
  createLocalDebrief,
  getLocalInsightsAnalytics,
  getLocalJourneyInsights,
  recordLocalApplicationAttempt,
  setLocalWorkspaceDriverForTests,
  updateLocalApplication,
} from "../src/lib/localWorkspaceStore.ts";
import { scanProseHygiene } from "../src/lib/proseHygiene.ts";

function makeMemoryDriver() {
  let saved = null;
  return {
    async read() {
      return saved === null ? null : structuredClone(saved);
    },
    async write(state) {
      saved = structuredClone(state);
    },
    async clear() {
      saved = null;
    },
  };
}

function assertCleanCopy(diag) {
  for (const key of ["headline", "explanation", "next_action_label"]) {
    assert.deepEqual(scanProseHygiene(diag[key]), [], `Prose hit in ${key}: ${diag[key]}`);
    assert.equal(diag[key].includes("\u2014"), false);
    assert.equal(diag[key].includes(" \u2013 "), false);
    assert.equal(/\bslop\b/i.test(diag[key]), false);
  }
}

test("computeFunnelDiagnostic covers sample guard, integer boundaries, and clean copy", () => {
  const lowSample = computeFunnelDiagnostic({ tailored: 6, applied: 4, interviewing: 0, offer: 0 });
  assert.equal(lowSample.stage, "insufficient_data");
  assert.equal(lowSample.headline, "Gathering signal");
  assert.equal(lowSample.next_action_target, "craft");
  assertCleanCopy(lowSample);

  const stalledApply = computeFunnelDiagnostic({ tailored: 12, applied: 10, interviewing: 1, offer: 0 });
  assert.equal(stalledApply.stage, "targeting_or_resume");
  assert.equal(stalledApply.next_action_target, "craft");
  assertCleanCopy(stalledApply);

  // 3/25 = 12% exact boundary -> not targeting_or_resume
  const applyBoundary = computeFunnelDiagnostic({ tailored: 25, applied: 25, interviewing: 3, offer: 0 });
  assert.notEqual(applyBoundary.stage, "targeting_or_resume");

  // Screen -> onsite guard (< 3 screens ignored)
  const fewScreens = computeFunnelDiagnostic({
    tailored: 10, applied: 10, interviewing: 2, offer: 0,
    screenApps: 2, advancedFromScreenApps: 0, stumpedCount: 0,
  });
  assert.notEqual(fewScreens.stage, "screen_to_onsite");

  // 1/3 < 35% -> triage when no stumped, question_bank when stumped > 0
  const screenTriage = computeFunnelDiagnostic({
    tailored: 10, applied: 10, interviewing: 3, offer: 0,
    screenApps: 3, advancedFromScreenApps: 1, stumpedCount: 0,
  });
  assert.equal(screenTriage.stage, "screen_to_onsite");
  assert.equal(screenTriage.next_action_target, "triage");
  assertCleanCopy(screenTriage);

  const screenQb = computeFunnelDiagnostic({
    tailored: 10, applied: 10, interviewing: 3, offer: 0,
    screenApps: 3, advancedFromScreenApps: 1, stumpedCount: 2,
  });
  assert.equal(screenQb.stage, "screen_to_onsite");
  assert.equal(screenQb.next_action_target, "question_bank");
  assert.ok(screenQb.explanation.includes("2"));
  assertCleanCopy(screenQb);

  // Onsite -> offer boundary & stumped routing
  const offerVault = computeFunnelDiagnostic({
    tailored: 12, applied: 10, interviewing: 4, offer: 0, stumpedCount: 0,
  });
  assert.equal(offerVault.stage, "onsite_to_offer");
  assert.equal(offerVault.next_action_target, "vault");
  assertCleanCopy(offerVault);

  const offerQb = computeFunnelDiagnostic({
    tailored: 12, applied: 10, interviewing: 4, offer: 0, stumpedCount: 3,
  });
  assert.equal(offerQb.stage, "onsite_to_offer");
  assert.equal(offerQb.next_action_target, "question_bank");
  assertCleanCopy(offerQb);

  const healthy = computeFunnelDiagnostic({
    tailored: 12, applied: 10, interviewing: 5, offer: 1, stumpedCount: 1,
  });
  assert.equal(healthy.stage, "healthy");
  assert.equal(healthy.next_action_target, "journey");
  assertCleanCopy(healthy);
});

test("summarizeDebriefRounds classifies rounds and counts offer advancement", () => {
  const debriefs = [
    { application_id: 1, round_label: "Recruiter screen", questions: [{ stumped_me: true }] },
    { application_id: 1, round_label: "Technical interview", questions: [{ stumped_me: false }] },
    { application_id: 2, round_label: "Hiring manager", questions: [] },
    { application_id: 3, round_label: "Phone intro", questions: [{ stumped_me: true }] },
    { application_id: 4, round_label: "System design", questions: [] },
  ];
  const res = summarizeDebriefRounds(debriefs, new Set([2]));
  assert.deepEqual(res, { screenApps: 3, advancedFromScreenApps: 2, stumpedCount: 2 });

  // Override prevents recruiter/non-technical screen labels from being treated as onsite rounds.
  const overrideRes = summarizeDebriefRounds([
    { application_id: 1, round_label: "Recruiter tech screen", questions: [] },
    { application_id: 2, round_label: "Non-technical screen", questions: [] },
    { application_id: 3, round_label: "Final recruiter call", questions: [] },
  ]);
  assert.deepEqual(overrideRes, { screenApps: 3, advancedFromScreenApps: 0, stumpedCount: 0 });
});

test("getLocalJourneyInsights returns debrief-aware diagnostic matching Python parity", async () => {
  setLocalWorkspaceDriverForTests(makeMemoryDriver());
  try {
    await clearLocalWorkspace();
    const appIds = [];
    for (let i = 0; i < 6; i += 1) {
      const rec = await recordLocalApplicationAttempt(
        `Role ${i}\nJD ${i}`,
        "Resume",
        `sess-local-fd-${i}`,
        { score: 80, ats_percentage: 75 },
      );
      await updateLocalApplication(rec.app_id, { status: i < 3 ? "interviewing" : "applied" });
      appIds.push(rec.app_id);
    }
    for (let i = 0; i < 3; i += 1) {
      await createLocalDebrief(appIds[i], {
        round_label: "Recruiter screen",
        questions: [{ id: `q-${i}`, prompt: "Why us?", category: "behavioral", stumped_me: i === 0 }],
      });
    }
    await createLocalDebrief(appIds[0], { round_label: "System design" });

    const insights = await getLocalJourneyInsights();
    assert.ok(insights.diagnostic);
    assert.equal(insights.diagnostic.stage, "screen_to_onsite");
    assert.equal(insights.diagnostic.next_action_target, "question_bank");
    assertCleanCopy(insights.diagnostic);

    const analytics = await getLocalInsightsAnalytics("1y", "month");
    assert.equal(analytics.diagnostic.stage, "screen_to_onsite");
    assert.equal(analytics.diagnostic.next_action_target, "question_bank");
    assertCleanCopy(analytics.diagnostic);
  } finally {
    setLocalWorkspaceDriverForTests(null);
  }
});

test("rejected and archived screens count toward screen_to_onsite without inflating active funnel", async () => {
  setLocalWorkspaceDriverForTests(makeMemoryDriver());
  try {
    await clearLocalWorkspace();
    for (let i = 0; i < 5; i += 1) {
      const rec = await recordLocalApplicationAttempt(
        `Active Role ${i}\nJD ${i}`,
        "Resume",
        `sess-act-${i}`,
        { score: 80, ats_percentage: 75 },
      );
      await updateLocalApplication(rec.app_id, { status: "applied" });
    }
    for (const [i, status] of ["rejected", "rejected", "archived"].entries()) {
      const rec = await recordLocalApplicationAttempt(
        `Closed Screen ${i}\nJD ${i}`,
        "Resume",
        `sess-closed-${i}`,
        { score: 78, ats_percentage: 72 },
      );
      await createLocalDebrief(rec.app_id, { round_label: "Recruiter screen" });
      await updateLocalApplication(rec.app_id, { status });
    }

    const insights = await getLocalJourneyInsights();
    assert.equal(insights.funnel.interviewing, 0);
    assert.equal(insights.diagnostic.stage, "screen_to_onsite");
    assert.equal(insights.diagnostic.next_action_target, "triage");
    assertCleanCopy(insights.diagnostic);

    const analytics = await getLocalInsightsAnalytics("1y", "month");
    assert.equal(analytics.diagnostic.stage, "screen_to_onsite");
    assert.equal(analytics.diagnostic.next_action_target, "triage");
    assertCleanCopy(analytics.diagnostic);
  } finally {
    setLocalWorkspaceDriverForTests(null);
  }

  // 30 applied + 3 rejected screens (10% < 12%) still flags targeting_or_resume
  const lowRate = computeFunnelDiagnostic({
    tailored: 30,
    applied: 30,
    interviewing: 0,
    offer: 0,
    screenApps: 3,
    advancedFromScreenApps: 0,
  });
  assert.equal(lowRate.stage, "targeting_or_resume");
  assertCleanCopy(lowRate);
});

test("JourneyView SSR renders funnel diagnostic callout and action button", async () => {
  const vite = await createServer({
    root: path.resolve("."),
    logLevel: "silent",
    server: { middlewareMode: true },
    appType: "custom",
  });
  try {
    const { JourneyView } = await vite.ssrLoadModule("/src/components/JourneyView.tsx");
    const html = renderToStaticMarkup(
      React.createElement(JourneyView, {
        onCraftSavedChapter() {},
        onAddProofForSkill() {},
        initialInsights: {
          weekly_effort: { crafted_7d: 6, applied_7d: 6, stories_total: 4, active_chapters: 6 },
          stage_counts: { saved: 0, tailored: 0, applied: 3, interviewing: 3, offer: 0, archived: 0 },
          field_gaps: [],
          overdue_followups: [],
          funnel: {
            tailored: 6,
            applied: 6,
            interviewing: 3,
            offer: 0,
            tailored_to_applied: 1,
            applied_to_interviewing: 0.5,
            interviewing_to_offer: 0,
          },
          diagnostic: {
            stage: "screen_to_onsite",
            headline: "Screens are stalling before later rounds",
            explanation: "Fewer than 35% of logged screens moved to a technical or onsite round.",
            next_action_label: "Review triage preferences",
            next_action_target: "triage",
          },
        },
      }),
    );
    assert.ok(html.includes("Screens are stalling before later rounds"));
    assert.ok(html.includes("Review triage preferences"));
  } finally {
    await vite.close();
  }
});
