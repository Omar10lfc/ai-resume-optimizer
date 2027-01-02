import test from "node:test";
import assert from "node:assert/strict";

import {
  CAREER_LOG_REMINDER_KEY,
  DEFAULT_SNOOZE_SEC,
  MONTHLY_REMINDER_SEC,
  QUARTERLY_REMINDER_SEC,
  applyReminderActivity,
  applyReminderDismiss,
  applyReminderSnooze,
  defaultReminderState,
  epochToIsoDate,
  groupItemsByQuarterMonth,
  isoDateToEpoch,
  readCareerLogReminder,
  shouldShowCareerLogReminder,
  validateEvidenceUrl,
  writeCareerLogReminder,
} from "../src/lib/bragTimeline.ts";
import {
  clearLocalWorkspace,
  createLocalVaultItem,
  exportLocalWorkspaceBackup,
  importLocalWorkspaceBackup,
  listLocalVaultItems,
  setLocalWorkspaceDriverForTests,
  updateLocalVaultItem,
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

function utcNoon(year, month, day) {
  return Date.UTC(year, month - 1, day, 12, 0, 0) / 1000;
}

test("validateEvidenceUrl allows empty or valid HTTPS URLs and rejects unsafe schemes", () => {
  assert.deepEqual(validateEvidenceUrl(""), { ok: true, url: "" });
  assert.deepEqual(validateEvidenceUrl("   "), { ok: true, url: "" });
  assert.deepEqual(validateEvidenceUrl("https://github.com/org/repo/pull/42"), {
    ok: true,
    url: "https://github.com/org/repo/pull/42",
  });

  for (const bad of [
    "javascript:alert(1)",
    "data:text/html,hi",
    "http://example.com",
    "https://",
    "https://github.com:pass@evil.example/pr/1",
    "https://@example.com",
    "https://:@example.com",
    "https:example.com",
    "https://github.com\\@evil.example/pr/1",
    "https://example.com/with space",
    "https://example.com/a\nb",
    "https://example.com/" + "a".repeat(500),
  ]) {
    const res = validateEvidenceUrl(bad);
    assert.equal(res.ok, false, `Expected rejection for ${bad}`);
  }
});

test("groupItemsByQuarterMonth groups newest-first using happened_at fallback to created_at", () => {
  assert.deepEqual(groupItemsByQuarterMonth([]), []);

  const items = [
    {
      id: 1,
      title: "Jan 2027 win",
      story: "A",
      skills: [],
      story_lens: "brag",
      happened_at: utcNoon(2027, 1, 10),
      source_app_id: null,
      created_at: utcNoon(2026, 5, 1),
      updated_at: utcNoon(2026, 5, 1),
    },
    {
      id: 2,
      title: "Nov 2026 fallback win",
      story: "B",
      skills: [],
      story_lens: "success",
      happened_at: null,
      source_app_id: null,
      created_at: utcNoon(2026, 11, 20),
      updated_at: utcNoon(2026, 11, 20),
    },
    {
      id: 3,
      title: "Jan 2027 newer win",
      story: "C",
      skills: [],
      story_lens: "brag",
      happened_at: utcNoon(2027, 1, 25),
      source_app_id: null,
      created_at: utcNoon(2027, 1, 25),
      updated_at: utcNoon(2027, 1, 25),
    },
  ];

  const grouped = groupItemsByQuarterMonth(items);
  assert.equal(grouped.length, 2);
  assert.equal(grouped[0].label, "Q1 2027");
  assert.equal(grouped[0].months[0].label, "January 2027");
  assert.deepEqual(grouped[0].months[0].items.map((x) => x.id), [3, 1]);
  assert.equal(grouped[1].label, "Q4 2026");
  assert.equal(grouped[1].months[0].label, "November 2026");
  assert.deepEqual(grouped[1].months[0].items.map((x) => x.id), [2]);

  assert.equal(epochToIsoDate(isoDateToEpoch("2027-01-15")), "2027-01-15");
  assert.equal(isoDateToEpoch("not-a-date"), null);
});

test("passive reminder cadence math handles off, monthly, quarterly, snooze, dismiss, and storage", async () => {
  const now = utcNoon(2027, 2, 1);

  assert.equal(shouldShowCareerLogReminder(defaultReminderState(), now), false);
  assert.equal(
    shouldShowCareerLogReminder({ cadence: "off", lastPromptedAt: null, snoozedUntil: null, lastLoggedAt: null }, now),
    false,
  );
  assert.equal(
    shouldShowCareerLogReminder({ cadence: "monthly", lastPromptedAt: null, snoozedUntil: null, lastLoggedAt: null }, now),
    true,
  );
  assert.equal(
    shouldShowCareerLogReminder(
      { cadence: "monthly", lastPromptedAt: now - (MONTHLY_REMINDER_SEC - 60), snoozedUntil: null, lastLoggedAt: null },
      now,
    ),
    false,
  );
  assert.equal(
    shouldShowCareerLogReminder(
      { cadence: "monthly", lastPromptedAt: now - (MONTHLY_REMINDER_SEC + 60), snoozedUntil: null, lastLoggedAt: null },
      now,
    ),
    true,
  );
  assert.equal(
    shouldShowCareerLogReminder(
      { cadence: "quarterly", lastPromptedAt: now - (QUARTERLY_REMINDER_SEC - 60), snoozedUntil: null, lastLoggedAt: null },
      now,
    ),
    false,
  );
  assert.equal(
    shouldShowCareerLogReminder(
      { cadence: "quarterly", lastPromptedAt: now - (QUARTERLY_REMINDER_SEC + 60), snoozedUntil: null, lastLoggedAt: null },
      now,
    ),
    true,
  );

  const snoozed = applyReminderSnooze(
    { cadence: "monthly", lastPromptedAt: null, snoozedUntil: null, lastLoggedAt: null },
    now,
  );
  assert.equal(snoozed.snoozedUntil, now + DEFAULT_SNOOZE_SEC);
  assert.equal(shouldShowCareerLogReminder(snoozed, now + 86400), false);
  assert.equal(shouldShowCareerLogReminder(snoozed, now + DEFAULT_SNOOZE_SEC + 60), true);

  const dismissed = applyReminderDismiss(snoozed, now);
  assert.equal(dismissed.lastPromptedAt, now);
  assert.equal(shouldShowCareerLogReminder(dismissed, now + 86400), false);

  const logged = applyReminderActivity(dismissed, now + 500);
  assert.equal(logged.lastLoggedAt, now + 500);

  // Storage fallback never throws when absent.
  const prevLs = globalThis.localStorage;
  try {
    const map = new Map();
    globalThis.localStorage = {
      getItem: (k) => map.get(k) ?? null,
      setItem: (k, v) => map.set(k, v),
      removeItem: (k) => map.delete(k),
    };
    await writeCareerLogReminder({ cadence: "quarterly", lastPromptedAt: now, snoozedUntil: null, lastLoggedAt: now });
    assert.ok(map.has(CAREER_LOG_REMINDER_KEY));
    const read = await readCareerLogReminder();
    assert.equal(read.cadence, "quarterly");
    assert.equal(read.lastPromptedAt, now);
  } finally {
    if (prevLs === undefined) delete globalThis.localStorage;
    else globalThis.localStorage = prevLs;
  }
});

test("localWorkspaceStore supports brag metadata, HTTPS validation, tag search, and backup roundtrip", async () => {
  setLocalWorkspaceDriverForTests(makeMemoryDriver());
  try {
    await clearLocalWorkspace();
    const happened = utcNoon(2026, 10, 12);
    const created = await createLocalVaultItem({
      title: "Cut CI time in half",
      story: "Added remote caching across monorepo builds.",
      skills: ["CI", "Bazel"],
      story_lens: "brag",
      happened_at: happened,
      project_tag: "DevEx",
      evidence_url: "https://github.com/org/app/pull/77",
    });
    assert.equal(created.project_tag, "DevEx");
    assert.equal(created.evidence_url, "https://github.com/org/app/pull/77");
    assert.equal(created.happened_at, happened);

    // Search matches project_tag.
    const found = await listLocalVaultItems({ q: "devex" });
    assert.equal(found.length, 1);

    // Rejects non-HTTPS evidence_url.
    await assert.rejects(
      () =>
        createLocalVaultItem({
          title: "Bad URL win",
          story: "Should fail.",
          skills: [],
          evidence_url: "javascript:alert(1)",
        }),
      (err) => err?.status === 422 && err?.code === "VALIDATION_ERROR",
    );

    // Update clears happened_at with null.
    const updated = await updateLocalVaultItem(created.id, {
      happened_at: null,
      project_tag: "Build Infra",
    });
    assert.equal(updated.happened_at, null);
    assert.equal(updated.project_tag, "Build Infra");

    // Restore happened_at and verify backup export/import preserves metadata.
    await updateLocalVaultItem(created.id, { happened_at: happened });
    const exported = await exportLocalWorkspaceBackup();
    assert.equal(exported.proof_items[0].project_tag, "Build Infra");
    assert.equal(exported.proof_items[0].evidence_url, "https://github.com/org/app/pull/77");
    assert.equal(exported.proof_items[0].happened_at, happened);

    await clearLocalWorkspace();
    await importLocalWorkspaceBackup(exported);
    const restored = await listLocalVaultItems();
    assert.equal(restored.length, 1);
    assert.equal(restored[0].project_tag, "Build Infra");
    assert.equal(restored[0].evidence_url, "https://github.com/org/app/pull/77");
    assert.equal(restored[0].happened_at, happened);
  } finally {
    setLocalWorkspaceDriverForTests(null);
  }
});
