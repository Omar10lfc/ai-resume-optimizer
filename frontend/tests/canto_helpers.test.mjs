import test from "node:test";
import assert from "node:assert/strict";

import {
  ACTIVE_SESSION_KEY,
  clearActiveSession,
  readActiveSession,
  resolveReattachAction,
  writeActiveSession,
} from "../src/lib/sessionReattach.ts";
import {
  readSessionValue,
  removeSessionValue,
  writeSessionValue,
} from "../src/lib/storage.ts";
import {
  ApiError,
  createApplicationBookmark,
  createVaultItem,
  deleteVaultItem,
  fetchJourneyInsights,
  fetchRunStatus,
  fetchVaultItems,
  matchVaultGaps,
  updateApplication,
  updateVaultItem,
} from "../src/api.ts";

async function withPatchedGlobals(overrides, fn) {
  const previous = new Map();
  for (const [key, value] of Object.entries(overrides)) {
    previous.set(key, Object.getOwnPropertyDescriptor(globalThis, key));
    if (value === undefined) {
      delete globalThis[key];
    } else {
      Object.defineProperty(globalThis, key, {
        value,
        configurable: true,
        writable: true,
      });
    }
  }
  try {
    return await fn();
  } finally {
    for (const [key, desc] of previous.entries()) {
      if (desc === undefined) {
        delete globalThis[key];
      } else {
        Object.defineProperty(globalThis, key, desc);
      }
    }
  }
}

function makeMockWebStorage(initial = {}) {
  const store = new Map(Object.entries(initial));
  return {
    getItem(key) {
      return store.has(key) ? store.get(key) : null;
    },
    setItem(key, value) {
      store.set(key, String(value));
    },
    removeItem(key) {
      store.delete(key);
    },
    dump() {
      return Object.fromEntries(store.entries());
    },
  };
}

function makeMockChromeSession(initial = {}) {
  const store = new Map(Object.entries(initial));
  return {
    async get(keys) {
      const list = Array.isArray(keys) ? keys : [keys];
      const out = {};
      for (const k of list) {
        if (store.has(k)) out[k] = store.get(k);
      }
      return out;
    },
    async set(items) {
      for (const [k, v] of Object.entries(items)) {
        store.set(k, String(v));
      }
    },
    async remove(keys) {
      const list = Array.isArray(keys) ? keys : [keys];
      for (const k of list) {
        store.delete(k);
      }
    },
    dump() {
      return Object.fromEntries(store.entries());
    },
  };
}

function jsonResponse(status, body) {
  return new Response(JSON.stringify(body), {
    status,
    headers: { "Content-Type": "application/json" },
  });
}

function makeSnapshot(overrides = {}) {
  return {
    session: "11111111-1111-1111-1111-111111111111",
    status: "done",
    step: "Finished",
    error: "",
    missing_skills: "",
    result: null,
    created_at: 1700000000,
    updated_at: 1700000010,
    ...overrides,
  };
}

function makeOptimizationResult(overrides = {}) {
  return {
    session: "11111111-1111-1111-1111-111111111111",
    optimized_resume: "# Resume\n- Shipped FastAPI services",
    cover_letter: "Dear Hiring Manager,",
    interview_questions: "1. Walk through your FastAPI system.",
    ats_result: "ATS matched 9/10",
    feedback: "Strong technical alignment.",
    ats_percentage: 90,
    score: 88,
    score_class: "good",
    weights: { ats: 0.45, llm: 0.55 },
    artifacts: [],
    status: "done",
    ...overrides,
  };
}

// ---------------------------------------------------------------------------
// resolveReattachAction
// ---------------------------------------------------------------------------

test("resolveReattachAction restores result only when done snapshot carries an object result", () => {
  const result = makeOptimizationResult();
  const action = resolveReattachAction(
    makeSnapshot({ status: "done", result }),
    { hasPastedResume: false, resumeMode: "upload" },
  );
  assert.deepEqual(action, { kind: "restore_result", result });

  const strippedResult = makeOptimizationResult();
  delete strippedResult.session;
  const restored = resolveReattachAction(
    makeSnapshot({ session: "  restored-session-99  ", status: "done", result: strippedResult }),
    { hasPastedResume: false, resumeMode: "upload" },
  );
  assert.deepEqual(restored, {
    kind: "restore_result",
    result: { ...strippedResult, session: "restored-session-99" },
  });
  assert.equal("session" in strippedResult, false);

  const blankSessionResult = makeOptimizationResult({ session: "   " });
  const restoredBlank = resolveReattachAction(
    makeSnapshot({ session: "snapshot-session-77", status: "done", result: blankSessionResult }),
    { hasPastedResume: false, resumeMode: "upload" },
  );
  assert.deepEqual(restoredBlank, {
    kind: "restore_result",
    result: { ...blankSessionResult, session: "snapshot-session-77" },
  });
  assert.equal(blankSessionResult.session, "   ");

  const emptyDone = resolveReattachAction(
    makeSnapshot({ status: "done", result: null }),
    { hasPastedResume: true, resumeMode: "paste" },
  );
  assert.deepEqual(emptyDone, { kind: "ignore" });

  const arrayDone = resolveReattachAction(
    makeSnapshot({ status: "done", result: [] }),
    { hasPastedResume: true, resumeMode: "paste" },
  );
  assert.deepEqual(arrayDone, { kind: "ignore" });
});

test("resolveReattachAction surfaces trimmed error or clean fallback without em dash on failed snapshot", () => {
  const withMsg = resolveReattachAction(
    makeSnapshot({ status: "failed", error: "  Pipeline timed out on step 2.  " }),
    { hasPastedResume: false, resumeMode: "upload" },
  );
  assert.deepEqual(withMsg, {
    kind: "show_error",
    message: "Pipeline timed out on step 2.",
  });

  const withoutMsg = resolveReattachAction(
    makeSnapshot({ status: "failed", error: "   " }),
    { hasPastedResume: false, resumeMode: "upload" },
  );
  assert.equal(withoutMsg.kind, "show_error");
  assert.equal(withoutMsg.message, "The previous run did not finish.");
  assert.equal(withoutMsg.message.includes("\u2014"), false);
  assert.equal(withoutMsg.message.includes(" \u2013 "), false);
});

test("resolveReattachAction differentiates paste+resume vs upload/missing-resume for awaiting_notes", () => {
  const pasteReady = resolveReattachAction(
    makeSnapshot({ status: "awaiting_notes", missing_skills: "- Docker\n- Kubernetes" }),
    { hasPastedResume: true, resumeMode: "paste" },
  );
  assert.deepEqual(pasteReady, {
    kind: "restore_review",
    missingSkills: "- Docker\n- Kubernetes",
  });

  const pasteMissingText = resolveReattachAction(
    makeSnapshot({ status: "awaiting_notes", missing_skills: "- Docker" }),
    { hasPastedResume: false, resumeMode: "paste" },
  );
  assert.deepEqual(pasteMissingText, {
    kind: "prompt_reattach_file",
    missingSkills: "- Docker",
  });

  const uploadMode = resolveReattachAction(
    makeSnapshot({ status: "awaiting_notes", missing_skills: "- Terraform" }),
    { hasPastedResume: true, resumeMode: "upload" },
  );
  assert.deepEqual(uploadMode, {
    kind: "prompt_reattach_file",
    missingSkills: "- Terraform",
  });
});

test("resolveReattachAction ignores running, superseded, and unknown statuses", () => {
  for (const status of ["running", "superseded", "queued", ""]) {
    const action = resolveReattachAction(
      makeSnapshot({ status }),
      { hasPastedResume: true, resumeMode: "paste" },
    );
    assert.deepEqual(action, { kind: "ignore" }, `Expected ignore for status=${status}`);
  }
});

// ---------------------------------------------------------------------------
// Session storage & active session helpers
// ---------------------------------------------------------------------------

test("session storage and active session helpers work with mocked web sessionStorage", async () => {
  const sessionStorage = makeMockWebStorage();
  await withPatchedGlobals(
    { chrome: undefined, sessionStorage },
    async () => {
      assert.equal(ACTIVE_SESSION_KEY, "cantoActiveSession");
      assert.equal(await readActiveSession(), "");

      await writeActiveSession("  sess-abc-123  ");
      assert.equal(sessionStorage.getItem("cantoActiveSession"), "sess-abc-123");
      assert.equal(await readActiveSession(), "sess-abc-123");

      await writeActiveSession("   ");
      assert.equal(sessionStorage.getItem("cantoActiveSession"), null);
      assert.equal(await readActiveSession(), "");

      await writeActiveSession("sess-before-null");
      await writeActiveSession(null);
      assert.equal(sessionStorage.getItem("cantoActiveSession"), null);
      await writeActiveSession("sess-before-undef");
      await writeActiveSession(undefined);
      assert.equal(sessionStorage.getItem("cantoActiveSession"), null);

      await writeSessionValue("customKey", "hello");
      assert.equal(await readSessionValue("customKey"), "hello");
      await removeSessionValue("customKey");
      assert.equal(await readSessionValue("customKey"), "");

      await writeActiveSession("sess-xyz");
      await clearActiveSession();
      assert.equal(await readActiveSession(), "");
    },
  );
});

test("session storage helpers use chrome.storage.session without requiring chrome.storage.local", async () => {
  const chromeSession = makeMockChromeSession();
  const webSession = makeMockWebStorage({ cantoActiveSession: "stale-web-session" });

  await withPatchedGlobals(
    {
      chrome: { storage: { session: chromeSession } },
      sessionStorage: webSession,
    },
    async () => {
      assert.equal(await readActiveSession(), "");

      await writeActiveSession("  ext-session-42  ");
      assert.deepEqual(chromeSession.dump(), { cantoActiveSession: "ext-session-42" });
      assert.equal(await readActiveSession(), "ext-session-42");
      assert.equal(webSession.getItem("cantoActiveSession"), "stale-web-session");

      await writeActiveSession("");
      assert.deepEqual(chromeSession.dump(), {});

      await writeActiveSession("ext-session-99");
      await clearActiveSession();
      assert.deepEqual(chromeSession.dump(), {});
    },
  );
});

test("session storage helpers never throw when storage is absent or throws errors", async () => {
  await withPatchedGlobals(
    { chrome: undefined, sessionStorage: undefined },
    async () => {
      assert.equal(await readSessionValue("k"), "");
      await writeSessionValue("k", "v");
      await removeSessionValue("k");
      assert.equal(await readActiveSession(), "");
      await writeActiveSession("s1");
      await clearActiveSession();
    },
  );

  const throwingWeb = {
    getItem() {
      throw new Error("SecurityError");
    },
    setItem() {
      throw new Error("QuotaExceededError");
    },
    removeItem() {
      throw new Error("SecurityError");
    },
  };
  await withPatchedGlobals(
    { chrome: undefined, sessionStorage: throwingWeb },
    async () => {
      assert.equal(await readActiveSession(), "");
      await writeActiveSession("s2");
      await clearActiveSession();
    },
  );

  const throwingChrome = {
    storage: {
      session: {
        async get() {
          throw new Error("Extension context invalidated");
        },
        async set() {
          throw new Error("Extension context invalidated");
        },
        async remove() {
          throw new Error("Extension context invalidated");
        },
      },
    },
  };
  await withPatchedGlobals(
    { chrome: throwingChrome, sessionStorage: undefined },
    async () => {
      assert.equal(await readActiveSession(), "");
      await writeActiveSession("s3");
      await clearActiveSession();
    },
  );
});

// ---------------------------------------------------------------------------
// Canto API client methods
// ---------------------------------------------------------------------------

test("fetchRunStatus validates non-empty session, URI-encodes path, and surfaces 404 ApiError", async () => {
  let fetchCalls = 0;
  await withPatchedGlobals(
    {
      chrome: undefined,
      localStorage: makeMockWebStorage({
        resume_optimizer_settings: JSON.stringify({ backendUrl: "http://127.0.0.1:8000/" }),
      }),
      fetch: async () => {
        fetchCalls += 1;
        return jsonResponse(200, makeSnapshot());
      },
    },
    async () => {
      await assert.rejects(
        () => fetchRunStatus("   "),
        (err) => err instanceof ApiError && err.status === 400 && err.code === "INVALID_SESSION_ID",
      );
      assert.equal(fetchCalls, 0);
    },
  );

  const calls = [];
  const expectedSnapshot = makeSnapshot({
    session: "run/abc?x=1",
    status: "awaiting_notes",
    missing_skills: "- Docker",
  });
  await withPatchedGlobals(
    {
      chrome: undefined,
      localStorage: makeMockWebStorage({
        resume_optimizer_settings: JSON.stringify({ backendUrl: "http://127.0.0.1:8000/" }),
      }),
      fetch: async (url, init) => {
        calls.push({ url, init });
        return jsonResponse(200, expectedSnapshot);
      },
    },
    async () => {
      const snap = await fetchRunStatus("  run/abc?x=1  ");
      assert.deepEqual(snap, expectedSnapshot);
      assert.equal(calls.length, 1);
      assert.equal(calls[0].url, "http://127.0.0.1:8000/api/v1/runs/run%2Fabc%3Fx%3D1");
    },
  );

  await withPatchedGlobals(
    {
      chrome: undefined,
      localStorage: undefined,
      fetch: async () => jsonResponse(200, { session: "only-session" }),
    },
    async () => {
      await assert.rejects(
        () => fetchRunStatus("11111111-1111-1111-1111-111111111111"),
        (err) => err instanceof ApiError && err.code === "INVALID_RESPONSE",
      );
    },
  );

  await withPatchedGlobals(
    {
      chrome: undefined,
      localStorage: undefined,
      fetch: async () =>
        jsonResponse(404, {
          error: { code: "UNKNOWN_SESSION", message: "Unknown session." },
        }),
    },
    async () => {
      await assert.rejects(
        () => fetchRunStatus("11111111-1111-1111-1111-111111111111"),
        (err) =>
          err instanceof ApiError &&
          err.status === 404 &&
          err.code === "UNKNOWN_SESSION" &&
          err.message === "Unknown session.",
      );
    },
  );
});

test("createApplicationBookmark distinguishes 201 created vs 200 deduped chapter", async () => {
  const sampleApp = {
    id: 14,
    title: "Staff Platform Engineer",
    status: "saved",
    note: "Referral pending",
    applied_at: null,
    created_at: 1700000000,
    updated_at: 1700000000,
    attempts: 0,
    best_score: null,
    last_run_at: null,
  };
  const calls = [];
  let nextStatus = 201;

  await withPatchedGlobals(
    {
      chrome: undefined,
      localStorage: makeMockWebStorage({
        resume_optimizer_settings: JSON.stringify({
          backendUrl: "http://localhost:8000",
          appAuthUser: "ada",
          appAuthPass: "secret",
        }),
      }),
      fetch: async (url, init) => {
        calls.push({ url, init });
        return jsonResponse(nextStatus, sampleApp);
      },
    },
    async () => {
      const createdRes = await createApplicationBookmark({
        title: "Staff Platform Engineer",
        job_text: "Build reliable Python APIs.",
        note: "Referral pending",
      });
      assert.deepEqual(createdRes, { application: sampleApp, created: true });
      assert.equal(calls[0].url, "http://localhost:8000/api/v1/applications");
      assert.equal(calls[0].init.method, "POST");
      assert.equal(calls[0].init.headers["Content-Type"], "application/json");
      assert.ok(calls[0].init.headers["Authorization"]?.startsWith("Basic "));
      assert.deepEqual(JSON.parse(calls[0].init.body), {
        title: "Staff Platform Engineer",
        job_text: "Build reliable Python APIs.",
        note: "Referral pending",
      });

      nextStatus = 200;
      const dedupedRes = await createApplicationBookmark({
        job_text: "Build reliable Python APIs.",
      });
      assert.deepEqual(dedupedRes, { application: sampleApp, created: false });
    },
  );
});

test("updateApplication validates positive integer id and PATCHes status/note", async () => {
  let fetchCalls = 0;
  const calls = [];
  const updatedApp = {
    id: 9,
    title: "Backend Engineer",
    status: "applied",
    note: "Applied on portal",
    applied_at: 1700000500,
    created_at: 1700000000,
    updated_at: 1700000500,
    attempts: 1,
    best_score: 86,
    last_run_at: 1700000200,
  };

  await withPatchedGlobals(
    {
      chrome: undefined,
      localStorage: undefined,
      fetch: async (url, init) => {
        fetchCalls += 1;
        calls.push({ url, init });
        return jsonResponse(200, updatedApp);
      },
    },
    async () => {
      for (const badId of [0, -1, 1.5, Number.NaN]) {
        await assert.rejects(
          () => updateApplication(badId, { status: "applied" }),
          (err) => err instanceof ApiError && err.status === 400,
        );
      }
      assert.equal(fetchCalls, 0);

      const res = await updateApplication(9, { status: "applied", note: "Applied on portal" });
      assert.deepEqual(res, updatedApp);
      assert.equal(calls[0].url, "/api/v1/applications/9");
      assert.equal(calls[0].init.method, "PATCH");
      assert.equal(calls[0].init.headers["Content-Type"], "application/json");
      assert.deepEqual(JSON.parse(calls[0].init.body), {
        status: "applied",
        note: "Applied on portal",
      });
    },
  );

  await withPatchedGlobals(
    {
      chrome: undefined,
      localStorage: undefined,
      fetch: async () =>
        jsonResponse(404, {
          error: { code: "UNKNOWN_APPLICATION", message: "Unknown application." },
        }),
    },
    async () => {
      await assert.rejects(
        () => updateApplication(999, { status: "applied" }),
        (err) =>
          err instanceof ApiError &&
          err.status === 404 &&
          err.code === "UNKNOWN_APPLICATION",
      );
    },
  );
});

test("fetchJourneyInsights parses valid payload and rejects malformed response", async () => {
  const validPayload = {
    weekly_effort: { crafted_7d: 3, applied_7d: 2, stories_total: 5, active_chapters: 4 },
    stage_counts: { saved: 1, tailored: 2, applied: 2, interviewing: 1, offer: 0, archived: 0 },
    field_gaps: [
      {
        skill: "Kubernetes",
        role_count: 3,
        example_roles: ["Platform Engineer"],
        covered_in_vault: false,
      },
    ],
  };

  await withPatchedGlobals(
    {
      chrome: undefined,
      localStorage: undefined,
      fetch: async (url) => {
        assert.equal(url, "/api/v1/journey/insights");
        return jsonResponse(200, validPayload);
      },
    },
    async () => {
      const insights = await fetchJourneyInsights();
      assert.deepEqual(insights, validPayload);
    },
  );

  await withPatchedGlobals(
    {
      chrome: undefined,
      localStorage: undefined,
      fetch: async () => jsonResponse(200, { weekly_effort: {}, stage_counts: {} }),
    },
    async () => {
      await assert.rejects(
        () => fetchJourneyInsights(),
        (err) => err instanceof ApiError && err.code === "INVALID_RESPONSE",
      );
    },
  );
});

test("fetchVaultItems omits empty query params and encodes trimmed q and skill filters", async () => {
  const calls = [];
  const sampleItems = [
    {
      id: 1,
      title: "Zero-downtime DB migration",
      story: "Led zero-downtime Postgres migration for 12M rows.",
      skills: ["PostgreSQL", "Python"],
      source_app_id: 9,
      created_at: 1700000000,
      updated_at: 1700000000,
    },
  ];

  await withPatchedGlobals(
    {
      chrome: undefined,
      localStorage: undefined,
      fetch: async (url) => {
        calls.push(url);
        return jsonResponse(200, { items: sampleItems });
      },
    },
    async () => {
      const all = await fetchVaultItems();
      assert.deepEqual(all, sampleItems);
      assert.equal(calls[0], "/api/v1/vault");

      await fetchVaultItems({ q: "   ", skill: " " });
      assert.equal(calls[1], "/api/v1/vault");

      await fetchVaultItems({ q: "  migration ", skill: " PostgreSQL " });
      assert.equal(calls[2], "/api/v1/vault?q=migration&skill=PostgreSQL");
    },
  );
});

test("createVaultItem, updateVaultItem, and deleteVaultItem validate ids, payloads, and 404 UNKNOWN_PROOF_ITEM", async () => {
  const createdItem = {
    id: 7,
    title: "API latency cut by 42%",
    story: "Profiled FastAPI worker pool and added Redis read-through cache.",
    skills: ["FastAPI", "Redis"],
    source_app_id: null,
    created_at: 1700000100,
    updated_at: 1700000100,
  };
  const calls = [];

  await withPatchedGlobals(
    {
      chrome: undefined,
      localStorage: undefined,
      fetch: async (url, init) => {
        calls.push({ url, init });
        if (url === "/api/v1/vault" && init?.method === "POST") {
          return jsonResponse(201, createdItem);
        }
        if (url === "/api/v1/vault/7" && init?.method === "PATCH") {
          return jsonResponse(200, { ...createdItem, title: "Updated title" });
        }
        if (url === "/api/v1/vault/7" && init?.method === "DELETE") {
          return new Response(null, { status: 204 });
        }
        if (url === "/api/v1/vault/999" && init?.method === "PATCH") {
          return jsonResponse(404, {
            error: { code: "UNKNOWN_PROOF_ITEM", message: "Unknown proof item." },
          });
        }
        if (url === "/api/v1/vault/999" && init?.method === "DELETE") {
          return jsonResponse(404, {
            error: { code: "UNKNOWN_PROOF_ITEM", message: "Unknown proof item." },
          });
        }
        throw new Error(`Unexpected fetch: ${init?.method} ${url}`);
      },
    },
    async () => {
      const created = await createVaultItem({
        title: "API latency cut by 42%",
        story: "Profiled FastAPI worker pool and added Redis read-through cache.",
        skills: ["FastAPI", "Redis"],
        source_app_id: null,
      });
      assert.deepEqual(created, createdItem);
      assert.equal(calls[0].init.method, "POST");

      for (const badId of [0, -1, 1.5]) {
        await assert.rejects(
          () => updateVaultItem(badId, { title: "Bad" }),
          (err) => err instanceof ApiError && err.status === 400,
        );
        await assert.rejects(
          () => deleteVaultItem(badId),
          (err) => err instanceof ApiError && err.status === 400,
        );
      }

      const updated = await updateVaultItem(7, { title: "Updated title" });
      assert.equal(updated.title, "Updated title");
      assert.equal(calls[1].url, "/api/v1/vault/7");
      assert.equal(calls[1].init.method, "PATCH");

      await deleteVaultItem(7);
      assert.equal(calls[2].url, "/api/v1/vault/7");
      assert.equal(calls[2].init.method, "DELETE");

      await assert.rejects(
        () => updateVaultItem(999, { title: "Missing" }),
        (err) =>
          err instanceof ApiError &&
          err.status === 404 &&
          err.code === "UNKNOWN_PROOF_ITEM",
      );

      await assert.rejects(
        () => deleteVaultItem(999),
        (err) =>
          err instanceof ApiError &&
          err.status === 404 &&
          err.code === "UNKNOWN_PROOF_ITEM" &&
          err.message === "Unknown proof item.",
      );
    },
  );
});

test("matchVaultGaps short-circuits on empty input and POSTs gap_labels otherwise", async () => {
  const calls = [];
  const sampleMatches = [
    {
      item: {
        id: 7,
        title: "K8s rollout",
        story: "Migrated 4 services to Kubernetes.",
        skills: ["Kubernetes"],
        source_app_id: null,
        created_at: 1700000100,
        updated_at: 1700000100,
      },
      matched_gaps: ["Kubernetes"],
    },
  ];

  await withPatchedGlobals(
    {
      chrome: undefined,
      localStorage: undefined,
      fetch: async (url, init) => {
        calls.push({ url, init });
        return jsonResponse(200, { matches: sampleMatches });
      },
    },
    async () => {
      const empty = await matchVaultGaps([]);
      assert.deepEqual(empty, []);
      assert.equal(calls.length, 0);

      const hits = await matchVaultGaps(["Kubernetes", "Docker"]);
      assert.deepEqual(hits, sampleMatches);
      assert.equal(calls.length, 1);
      assert.equal(calls[0].url, "/api/v1/vault/match");
      assert.equal(calls[0].init.method, "POST");
      assert.equal(calls[0].init.headers["Content-Type"], "application/json");
      assert.deepEqual(JSON.parse(calls[0].init.body), {
        gap_labels: ["Kubernetes", "Docker"],
      });
    },
  );

  await withPatchedGlobals(
    {
      chrome: undefined,
      localStorage: undefined,
      fetch: async () => jsonResponse(200, { matches: "not-an-array" }),
    },
    async () => {
      await assert.rejects(
        () => matchVaultGaps(["Docker"]),
        (err) => err instanceof ApiError && err.code === "INVALID_RESPONSE",
      );
    },
  );
});
