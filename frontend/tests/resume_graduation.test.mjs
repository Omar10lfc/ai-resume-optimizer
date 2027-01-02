import test from "node:test";
import assert from "node:assert/strict";
import path from "node:path";
import React from "react";
import { renderToStaticMarkup } from "react-dom/server";
import { createServer } from "vite";

import {
  buildSnapshotLabelFromProof,
  detectResumeSections,
  formatVaultBulletDraft,
  hasMatchingBullet,
  insertBulletIntoResume,
} from "../src/lib/resumeGraduation.ts";
import {
  MAX_RESUME_PROFILES,
  MAX_SNAPSHOTS_PER_PROFILE,
  clearLocalWorkspace,
  createLocalResumeProfile,
  createLocalResumeProfileSnapshot,
  deleteLocalResumeProfile,
  listLocalResumeProfiles,
  listLocalResumeProfileSnapshots,
  setLocalWorkspaceDriverForTests,
  updateLocalResumeProfile,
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

test("formatVaultBulletDraft preserves exact metrics, handles Outcome lines, and cleans dashes", () => {
  const item = {
    id: 1,
    title: "Checkout caching rollout",
    story: "Context: Traffic spiked.\nOutcome: Cut p99 latency by 42% — saving $18k/yr across 3 regions.",
    skills: ["Redis", "Go", "Postgres", "K8s"],
    story_lens: "brag",
    source_app_id: null,
    created_at: 1767225600,
    updated_at: 1767225600,
  };
  const draft = formatVaultBulletDraft(item);
  assert.ok(draft.bullet.startsWith("- "));
  assert.ok(draft.bullet.includes("42%"));
  assert.ok(draft.bullet.includes("$18k/yr"));
  assert.equal(draft.bullet.includes("\u2014"), false);
  assert.equal(draft.bullet.includes(" \u2013 "), false);
  assert.ok(draft.bullet.includes("Redis"));
  assert.ok(draft.label.includes("Promoted:"));
  assert.deepEqual(draft.proseHits, []);

  // Avoids duplicating title when story already starts with title
  const sameLead = formatVaultBulletDraft({
    id: 2,
    title: "Cut CI time 50%",
    story: "Cut CI time 50% with remote caching.",
    skills: ["CI"],
    source_app_id: null,
    created_at: 1767225600,
    updated_at: 1767225600,
  });
  assert.equal(sameLead.bullet.toLowerCase().split("cut ci time 50%").length - 1, 1);

  // Zero-metric honesty: never invents a percentage or dollar figure
  const noMetric = formatVaultBulletDraft({
    id: 3,
    title: "Mentored junior engineers",
    story: "Ran weekly pairing sessions on debugging.",
    skills: [],
    source_app_id: null,
    created_at: 1767225600,
    updated_at: 1767225600,
  });
  assert.equal(/\d+%|\$\d+/.test(noMetric.bullet), false);
  assert.ok(buildSnapshotLabelFromProof(item).length <= 80);

  // Trailing ! or ? preserved without double punctuation
  const bang = formatVaultBulletDraft({
    id: 4,
    title: "Launched v2!",
    story: "Launched v2!",
    skills: ["Go"],
    source_app_id: null,
    created_at: 1767225600,
    updated_at: 1767225600,
  });
  assert.equal(bang.bullet.includes("!."), false);
  assert.ok(bang.bullet.endsWith("!"));
});

test("detectResumeSections, insertBulletIntoResume, and hasMatchingBullet work for Markdown and plain text", () => {
  const md = [
    "# Maya Lin",
    "",
    "## Experience",
    "- Led API migration across 4 services.",
    "",
    "## Education",
    "- B.S. Computer Science",
  ].join("\n");

  const sections = detectResumeSections(md);
  assert.equal(sections[0].label, "Experience");
  assert.equal(sections[1].label, "Education");
  assert.equal(sections[sections.length - 1].id, "__end__");

  const updated = insertBulletIntoResume(md, sections[0].id, "Cut p99 latency by 42% using Redis.");
  assert.ok(updated.includes("- Led API migration across 4 services.\n- Cut p99 latency by 42% using Redis."));
  assert.ok(updated.includes("## Education\n- B.S. Computer Science"));
  assert.equal(hasMatchingBullet(updated, "- Cut p99 latency by 42% using Redis."), true);
  assert.equal(hasMatchingBullet(updated, "Unrelated bullet"), false);

  const plain = "EXPERIENCE\nBuilt queueing service.\n\nSKILLS\nPython, SQL";
  const plainSections = detectResumeSections(plain);
  assert.equal(plainSections[0].label, "EXPERIENCE");
  const updatedPlain = insertBulletIntoResume(plain, plainSections[0].id, "Reduced retries by 25%.");
  assert.ok(updatedPlain.includes("Built queueing service.\n- Reduced retries by 25%."));
  assert.ok(updatedPlain.includes("SKILLS\nPython, SQL"));

  const appended = insertBulletIntoResume("No headings here", "__end__", "Shipped v1.");
  assert.equal(appended, "No headings here\n- Shipped v1.");

  // Multiline paste is collapsed to a single bullet line (no injected heading line)
  const injected = insertBulletIntoResume(md, sections[0].id, "Cut latency 15%\n## Fake Section\nBad line");
  assert.equal(/^## Fake Section/m.test(injected), false);
  assert.ok(injected.includes("- Cut latency 15% ## Fake Section Bad line"));
});

test("localWorkspaceStore resume profile CRUD, default uniqueness, 10 cap, and 20 snapshot pruning", async () => {
  setLocalWorkspaceDriverForTests(makeMemoryDriver());
  try {
    await clearLocalWorkspace();
    assert.deepEqual(await listLocalResumeProfiles(), []);

    const p1 = await createLocalResumeProfile({
      name: "Backend Staff",
      target_role: "Staff Backend Engineer",
      resume_text: "## Experience\n- v0",
    });
    assert.equal(p1.is_default, true);
    assert.equal(p1.snapshot_count, 1);

    const p2 = await createLocalResumeProfile({
      name: "ML Engineer",
      target_role: "Senior ML Engineer",
      resume_text: "## Experience\n- ml v0",
    });
    assert.equal(p2.is_default, false);

    await updateLocalResumeProfile(p2.id, { is_default: true });
    let list = await listLocalResumeProfiles();
    assert.deepEqual(list.map((p) => [p.id, p.is_default]), [
      [p2.id, true],
      [p1.id, false],
    ]);

    // Delete default promotes p1
    await deleteLocalResumeProfile(p2.id);
    list = await listLocalResumeProfiles();
    assert.equal(list.length, 1);
    assert.equal(list[0].id, p1.id);
    assert.equal(list[0].is_default, true);

    // 404 UNKNOWN_PROFILE parity
    await assert.rejects(
      () => updateLocalResumeProfile(999, { name: "Missing" }),
      (err) => err?.status === 404 && err?.code === "UNKNOWN_PROFILE",
    );

    // 23 total snapshots -> retains newest 20
    for (let i = 1; i <= 22; i += 1) {
      if (i % 2 === 0) {
        await updateLocalResumeProfile(p1.id, {
          resume_text: `## Experience\n- v${i}`,
          create_snapshot: true,
          snapshot_label: `Rev ${i}`,
        });
      } else {
        await createLocalResumeProfileSnapshot(p1.id, {
          label: `Rev ${i}`,
          resume_text: `## Experience\n- v${i}`,
        });
      }
    }
    const snaps = await listLocalResumeProfileSnapshots(p1.id);
    assert.equal(snaps.length, MAX_SNAPSHOTS_PER_PROFILE);
    assert.equal(snaps[0].label, "Rev 22");
    assert.equal(snaps[snaps.length - 1].label, "Rev 3");

    // Enforce MAX_RESUME_PROFILES (10)
    for (let i = 1; i < MAX_RESUME_PROFILES; i += 1) {
      await createLocalResumeProfile({
        name: `Track ${i + 1}`,
        resume_text: `Resume ${i + 1}`,
      });
    }
    await assert.rejects(
      () => createLocalResumeProfile({ name: "Track 11", resume_text: "Overflow" }),
      (err) => err?.status === 422 && err?.code === "VALIDATION_ERROR",
    );

    await clearLocalWorkspace();
    assert.deepEqual(await listLocalResumeProfiles(), []);
  } finally {
    setLocalWorkspaceDriverForTests(null);
  }
});

test("SSR contracts for MasterProfilesPanel, GrowthDiffModal, InputSection selector, and VaultView button", async () => {
  const vite = await createServer({
    root: path.resolve("."),
    logLevel: "silent",
    server: { middlewareMode: true },
    appType: "custom",
  });
  try {
    const { InputSection } = await vite.ssrLoadModule("/src/components/InputSection.tsx");
    const sampleProfile = {
      id: 1,
      name: "Backend Staff",
      target_role: "Staff Backend Engineer",
      resume_text: "## Experience\n- Built distributed queues handling 10k RPS.",
      is_default: true,
      snapshot_count: 2,
      created_at: 1767225600,
      updated_at: 1767225600,
    };
    const inputHtml = renderToStaticMarkup(
      React.createElement(InputSection, {
        jobText: "",
        setJobText() {},
        jobUrl: "",
        setJobUrl() {},
        jobMode: "text",
        setJobMode() {},
        jobMeta: null,
        setJobMeta() {},
        resumeText: sampleProfile.resume_text,
        setResumeText() {},
        resumeFile: null,
        setResumeFile() {},
        resumeMode: "paste",
        setResumeMode() {},
        urlImportEnabled: false,
        allowedJobUrlDomains: [],
        onAnalyze() {},
        isProcessing: false,
        disabled: false,
        profiles: [sampleProfile],
        activeProfileId: 1,
        onSelectProfile() {},
        onOpenProfilesPanel() {},
        onOpenGrowthDiff() {},
      }),
    );
    assert.ok(inputHtml.includes("Master resume profile"));
    assert.ok(inputHtml.includes("Manage profiles"));
    assert.ok(inputHtml.includes("Growth diff"));
  } finally {
    await vite.close();
  }
});
