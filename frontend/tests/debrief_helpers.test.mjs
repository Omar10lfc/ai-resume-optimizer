import test from "node:test";
import assert from "node:assert/strict";

import {
  DEBRIEF_MAX_QUESTIONS,
  DEBRIEF_RAW_THOUGHTS_MAX,
  buildDebriefPayload,
  clearDebriefDraft,
  createEmptyDebriefDraft,
  createEmptyQuestionEntry,
  debriefDraftStorageKey,
  hasUnsavedDebriefContent,
  loadDebriefDraft,
  saveDebriefDraft,
} from "../src/lib/debriefDraft.ts";
import {
  clearLocalWorkspace,
  createLocalApplicationBookmark,
  createLocalDebrief,
  deleteLocalApplication,
  deleteLocalDebrief,
  getLocalInsightsAnalytics,
  getLocalRecentWeakSpots,
  listLocalDebriefQuestions,
  listLocalDebriefs,
  setLocalWorkspaceDriverForTests,
  updateLocalDebrief,
} from "../src/lib/localWorkspaceStore.ts";

function makeMemoryStorage() {
  const map = new Map();
  return {
    getItem(k) {
      return map.has(k) ? map.get(k) : null;
    },
    setItem(k, v) {
      map.set(k, String(v));
    },
    removeItem(k) {
      map.delete(k);
    },
  };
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

test("debrief draft autosaves, restores on reload, clears, and guards unsaved content", () => {
  const storage = makeMemoryStorage();
  const key = debriefDraftStorageKey(42);
  assert.equal(key, "canto_debrief_draft_42");

  const empty = createEmptyDebriefDraft();
  assert.equal(hasUnsavedDebriefContent(empty), false);

  const q = createEmptyQuestionEntry();
  q.prompt = "How do you debug slow Postgres queries?";
  q.category = "technical";
  q.stumped_me = true;
  q.better_next_time = "Mention EXPLAIN ANALYZE and index selectivity.";

  const draft = {
    ...empty,
    round_label: "Technical",
    interviewer_names: "Samira Ali",
    raw_thoughts: "Team wants someone comfortable owning migrations.",
    questions: [q],
    landed_vault_ids: [3],
    next_step_note: "Send thank-you note tonight.",
  };

  assert.equal(hasUnsavedDebriefContent(draft), true);
  assert.equal(saveDebriefDraft(42, draft, storage), true);

  const loaded = loadDebriefDraft(42, storage);
  assert.ok(loaded);
  assert.equal(loaded.round_label, "Technical");
  assert.equal(loaded.raw_thoughts, "Team wants someone comfortable owning migrations.");
  assert.equal(loaded.questions.length, 1);
  assert.equal(loaded.questions[0].stumped_me, true);
  assert.deepEqual(loaded.landed_vault_ids, [3]);

  const payload = buildDebriefPayload(loaded);
  assert.equal(payload.questions.length, 1);
  assert.ok(payload.raw_thoughts.length <= DEBRIEF_RAW_THOUGHTS_MAX);
  assert.ok(payload.questions.length <= DEBRIEF_MAX_QUESTIONS);

  clearDebriefDraft(42, storage);
  assert.equal(loadDebriefDraft(42, storage), null);

  // Storage throwing errors never crashes.
  const broken = {
    getItem() {
      throw new Error("denied");
    },
    setItem() {
      throw new Error("quota");
    },
    removeItem() {
      throw new Error("denied");
    },
  };
  assert.equal(saveDebriefDraft(42, draft, broken), false);
  assert.equal(loadDebriefDraft(42, broken), null);
  clearDebriefDraft(42, broken);
});

test("localWorkspaceStore debrief CRUD, cascade, Question Bank filters, weak spots, and Insights parity", async () => {
  setLocalWorkspaceDriverForTests(makeMemoryDriver());
  try {
    await clearLocalWorkspace();
    const { application: appA } = await createLocalApplicationBookmark({
      title: "Backend Engineer at Northline",
      job_text: "Python, PostgreSQL, queues.",
    });
    const { application: appB } = await createLocalApplicationBookmark({
      title: "Analytics Engineer at Harbor",
      job_text: "dbt, SQL, experimentation.",
    });

    const d1 = await createLocalDebrief(appA.id, {
      round_label: "System Design",
      interviewer_names: "Alex",
      raw_thoughts: "Strong focus on reliability.",
      questions: [
        {
          id: "q1",
          prompt: "How do you handle webhook backpressure?",
          category: "system_design",
          stumped_me: true,
          my_answer: "Retries only.",
          better_next_time: "Bounded queue, backoff, idempotency.",
          tags: ["queues"],
        },
        {
          id: "q2",
          prompt: "Tell me about a time scope changed mid-sprint.",
          category: "behavioral",
          stumped_me: false,
          my_answer: "Cut lower-priority charts.",
          better_next_time: "",
          tags: ["scope"],
        },
      ],
      landed_vault_ids: [10],
      flat_vault_ids: [],
      next_step_note: "Follow up Tuesday.",
    });

    await createLocalDebrief(appB.id, {
      round_label: "Hiring Manager",
      raw_thoughts: "Prefers incremental rollouts.",
      questions: [
        {
          id: "q3",
          prompt: "How do you design guardrail metrics?",
          category: "domain",
          stumped_me: true,
          better_next_time: "",
          tags: ["experimentation"],
        },
      ],
    });

    const listA = await listLocalDebriefs(appA.id);
    assert.equal(listA.length, 1);
    assert.equal(listA[0].id, d1.id);

    const updated = await updateLocalDebrief(d1.id, {
      next_step_note: "Thank-you sent.",
    });
    assert.equal(updated.next_step_note, "Thank-you sent.");

    const stumped = await listLocalDebriefQuestions({ stumped_only: true });
    assert.equal(stumped.length, 2);

    const domainOnly = await listLocalDebriefQuestions({ category: "domain" });
    assert.equal(domainOnly.length, 1);
    assert.equal(domainOnly[0].application_title, "Analytics Engineer at Harbor");

    const searched = await listLocalDebriefQuestions({ q: "backpressure" });
    assert.equal(searched.length, 1);

    const weakSpots = await getLocalRecentWeakSpots(5);
    assert.equal(weakSpots.length, 2);
    assert.ok(weakSpots.some((w) => /backpressure/i.test(w)));

    const insights = await getLocalInsightsAnalytics("1y", "month");
    assert.equal(insights.totals.debriefs_logged, 2);
    const byCat = Object.fromEntries(insights.question_breakdown.map((row) => [row.category, row]));
    assert.equal(byCat.system_design.stumped_count, 1);
    assert.equal(byCat.system_design.recovered_count, 1);
    assert.equal(byCat.domain.stumped_count, 1);
    assert.equal(byCat.domain.recovered_count, 0);

    // Unknown application_id rejects with 404 UNKNOWN_APPLICATION
    await assert.rejects(
      () => listLocalDebriefs(99999),
      (err) => err?.status === 404 && err?.code === "UNKNOWN_APPLICATION",
    );

    // Legacy better_answer field is surfaced as better_next_time and searchable
    await createLocalDebrief(appA.id, {
      round_label: "Legacy round",
      questions: [
        {
          id: "q-legacy",
          prompt: "How do you debug flaky CI?",
          category: "technical",
          stumped_me: true,
          better_answer: "Isolate nondeterministic clock seeds.",
        },
      ],
    });
    const legacyHits = await listLocalDebriefQuestions({ q: "clock seeds" });
    assert.equal(legacyHits.length, 1);
    assert.equal(legacyHits[0].better_next_time, "Isolate nondeterministic clock seeds.");

    await deleteLocalDebrief(d1.id);
    assert.equal((await listLocalDebriefs(appA.id)).length, 1);

    // Deleting appB cascades debrief deletion while keeping appA's legacy debrief.
    await deleteLocalApplication(appB.id);
    assert.equal((await listLocalDebriefQuestions()).length, 1);
  } finally {
    setLocalWorkspaceDriverForTests(null);
  }
});
