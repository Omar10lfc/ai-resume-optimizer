import test from "node:test";
import assert from "node:assert/strict";
import path from "node:path";
import React from "react";
import { renderToStaticMarkup } from "react-dom/server";
import { createServer } from "vite";

import {
  MAX_GAP_MILESTONES,
  MAX_GAP_PLANS,
  clearLocalWorkspace,
  createLocalGapPlan,
  deleteLocalGapPlan,
  deleteLocalVaultItem,
  getLocalJourneyInsights,
  graduateLocalGapPlan,
  listLocalGapPlans,
  listLocalVaultItems,
  recordLocalApplicationAttempt,
  setLocalWorkspaceDriverForTests,
  updateLocalGapPlan,
} from "../src/lib/localWorkspaceStore.ts";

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

test("localWorkspaceStore gap plans CRUD, status derivation, validation, cap, and idempotent graduation", async () => {
  setLocalWorkspaceDriverForTests(makeMemoryDriver());
  try {
    await clearLocalWorkspace();
    assert.deepEqual(await listLocalGapPlans(), []);

    // Record a role missing Kubernetes
    await recordLocalApplicationAttempt(
      "Platform Engineer\nKubernetes and Go",
      "Resume",
      "sess-lgp-1",
      {
        score: 76,
        requirement_matches: [
          { status: "gap", requirement: "Infra", missing: ["Kubernetes"] },
        ],
      },
    );
    const before = await getLocalJourneyInsights();
    assert.equal(before.field_gaps[0].skill, "kubernetes");
    assert.equal(before.field_gaps[0].covered_in_vault, false);

    // Reject unsafe evidence URLs
    await assert.rejects(
      () => createLocalGapPlan({ skill: "Kubernetes", project_title: "Lab", evidence_url: "javascript:alert(1)" }),
      (err) => err?.status === 422 && err?.code === "VALIDATION_ERROR",
    );
    await assert.rejects(
      () => createLocalGapPlan({ skill: "Kubernetes", project_title: "Lab", evidence_url: "https://@example.com" }),
      (err) => err?.status === 422 && err?.code === "VALIDATION_ERROR",
    );
    await assert.rejects(
      () =>
        createLocalGapPlan({
          skill: "Kubernetes",
          project_title: "Too many milestones",
          milestones: Array.from({ length: MAX_GAP_MILESTONES + 1 }, (_, i) => ({
            id: `m-${i}`,
            label: `Step ${i}`,
            done: false,
          })),
        }),
      (err) => err?.status === 422 && err?.code === "VALIDATION_ERROR",
    );

    const plan = await createLocalGapPlan({
      skill: "Kubernetes",
      project_title: "Helm deployment lab",
      milestones: [
        { id: "m-1", label: "Write manifests", done: false },
        { id: "m-2", label: "Configure HPA", done: false },
      ],
      evidence_url: "https://github.com/org/k8s-lab",
    });
    assert.equal(plan.status, "planned");
    assert.equal(plan.graduated_proof_id, null);

    // Partial done -> in_progress
    const p2 = await updateLocalGapPlan(plan.id, {
      milestones: [
        { id: "m-1", label: "Write manifests", done: true },
        { id: "m-2", label: "Configure HPA", done: false },
      ],
    });
    assert.equal(p2.status, "in_progress");

    // All done -> completed
    const p3 = await updateLocalGapPlan(plan.id, {
      milestones: [
        { id: "m-1", label: "Write manifests", done: true },
        { id: "m-2", label: "Configure HPA", done: true },
      ],
    });
    assert.equal(p3.status, "completed");

    // Idempotent graduation
    const g1 = await graduateLocalGapPlan(plan.id, {
      story: "Deployed a Go API on Kind with Helm and autoscaling.",
    });
    assert.equal(g1.created, true);
    assert.equal(g1.plan.graduated_proof_id, g1.proof_item.id);
    assert.equal(g1.proof_item.story_lens, "brag");
    assert.ok(g1.proof_item.skills.includes("Kubernetes"));

    const g2 = await graduateLocalGapPlan(plan.id, {});
    assert.equal(g2.created, false);
    assert.equal(g2.proof_item.id, g1.proof_item.id);
    assert.equal((await listLocalVaultItems()).length, 1);

    // Journey coverage flips true!
    const after = await getLocalJourneyInsights();
    assert.equal(after.field_gaps[0].covered_in_vault, true);

    // Deleting proof item clears graduated_proof_id
    await deleteLocalVaultItem(g1.proof_item.id);
    const refreshed = (await listLocalGapPlans())[0];
    assert.equal(refreshed.graduated_proof_id, null);

    // Explicit empty evidence_url on graduate clears stored link
    const gClear = await graduateLocalGapPlan(plan.id, { evidence_url: "" });
    assert.equal(gClear.created, true);
    assert.equal(gClear.plan.evidence_url, "");
    assert.equal(gClear.proof_item.evidence_url, "");

    // Non-object milestone entry rejected with 422
    await assert.rejects(
      () => createLocalGapPlan({ skill: "Go", project_title: "Bad", milestones: ["oops"] }),
      (err) => err?.status === 422 && err?.code === "VALIDATION_ERROR",
    );

    // 404 UNKNOWN_GAP_PLAN parity
    await deleteLocalGapPlan(plan.id);
    await assert.rejects(
      () => deleteLocalGapPlan(plan.id),
      (err) => err?.status === 404 && err?.code === "UNKNOWN_GAP_PLAN",
    );

    // Cap enforcement at MAX_GAP_PLANS (50)
    for (let i = 0; i < MAX_GAP_PLANS; i += 1) {
      await createLocalGapPlan({ skill: `Skill ${i}`, project_title: `Project ${i}` });
    }
    await assert.rejects(
      () => createLocalGapPlan({ skill: "Overflow", project_title: "Too many" }),
      (err) => err?.status === 422 && err?.code === "VALIDATION_ERROR",
    );

    await clearLocalWorkspace();
    assert.deepEqual(await listLocalGapPlans(), []);
  } finally {
    setLocalWorkspaceDriverForTests(null);
  }
});

test("SSR contracts for JourneyView Plan project button and Skill planner trigger", async () => {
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
          weekly_effort: { crafted_7d: 2, applied_7d: 1, stories_total: 0, active_chapters: 2 },
          stage_counts: { saved: 0, tailored: 1, applied: 1, interviewing: 0, offer: 0, archived: 0 },
          field_gaps: [
            { skill: "kubernetes", role_count: 3, example_roles: ["Platform Eng"], covered_in_vault: false },
          ],
          overdue_followups: [],
        },
      }),
    );
    assert.ok(html.includes("Skill planner"));
    assert.ok(html.includes("Plan project"));
  } finally {
    await vite.close();
  }
});
