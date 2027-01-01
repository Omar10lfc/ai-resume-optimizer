import test from "node:test";
import assert from "node:assert/strict";
import fs from "node:fs";
import path from "node:path";
import React from "react";
import { renderToStaticMarkup } from "react-dom/server";
import { createServer } from "vite";

import * as authorshipModule from "../src/lib/authorship.ts";
import {
  buildBulletAnnotationMap,
  explainWhySharper,
  extractRoleTitle,
  lookupBulletAnnotation,
  normalizeBulletKey,
  parseResumeBlocks,
} from "../src/lib/authorship.ts";

import * as sessionModule from "../src/lib/sessionReattach.ts";
import {
  ACTIVE_SESSION_KEY,
  clearActiveSession,
  readActiveSession,
  resolveReattachAction,
  writeActiveSession,
} from "../src/lib/sessionReattach.ts";
import * as formatModule from "../src/lib/format.ts";
import {
  readSessionValue,
  removeSessionValue,
  writeSessionValue,
} from "../src/lib/storage.ts";
import * as apiModule from "../src/api.ts";
import {
  ApiError,
  createApplicationBookmark,
  createVaultItem,
  deleteVaultItem,
  fetchJourneyInsights,
  fetchRunStatus,
  fetchVaultItems,
  matchVaultGaps,
  runStep1,
  runStep2,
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

  // Additive overdue_followups & funnel fields: accepted when well-formed, rejected when malformed.
  const fullPayload = {
    ...validPayload,
    overdue_followups: [
      { application_id: 7, title: "SRE", applied_at: 1700000000, days_since_applied: 9, note: "" },
    ],
    funnel: {
      tailored: 5,
      applied: 3,
      interviewing: 1,
      offer: 0,
      tailored_to_applied: 0.6,
      applied_to_interviewing: 0.333,
      interviewing_to_offer: 0,
    },
  };
  await withPatchedGlobals(
    {
      chrome: undefined,
      localStorage: undefined,
      fetch: async () => jsonResponse(200, fullPayload),
    },
    async () => {
      assert.deepEqual(await fetchJourneyInsights(), fullPayload);
    },
  );
  for (const bad of [
    { ...validPayload, overdue_followups: "nope" },
    { ...validPayload, funnel: [] },
  ]) {
    await withPatchedGlobals(
      {
        chrome: undefined,
        localStorage: undefined,
        fetch: async () => jsonResponse(200, bad),
      },
      async () => {
        await assert.rejects(
          () => fetchJourneyInsights(),
          (err) => err instanceof ApiError && err.code === "INVALID_RESPONSE",
        );
      },
    );
  }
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

// ---------------------------------------------------------------------------
// Task 11: Authorship & Interview Mirror + 4-Tab Calm Readiness Dashboard
// ---------------------------------------------------------------------------

const PROHIBITED_TERMS = [
  "spearheaded",
  "orchestrated",
  "championed",
  "leveraged",
  "utilized",
  "synergistic",
  "transformative",
  "cutting-edge",
  "dynamic",
  "robust",
  "seamless",
  "passionate",
  "results-driven",
  "detail-oriented",
  "uniquely positioned",
  "thrilled",
  "delve",
  "tapestry",
  "testament to",
  "resonates deeply",
  "fostered",
  "AI-powered",
  "supercharge",
  "revolutionize",
];

function escapeRegex(value) {
  return value.replace(/[.*+?^${}()|[\]\\]/g, "\\$&");
}

function assertCleanProse(text, label) {
  assert.equal(text.includes("\u2014"), false, `${label} must not contain an em dash`);
  assert.equal(text.includes(" \u2013 "), false, `${label} must not contain a spaced en dash`);
  for (const term of PROHIBITED_TERMS) {
    const body = term.split(/\s+/).map(escapeRegex).join("\\s+");
    const re = new RegExp(`(?<![A-Za-z0-9])${body}(?![A-Za-z0-9])`, "i");
    assert.equal(re.test(text), false, `${label} must not contain prohibited term "${term}": ${text}`);
  }
}

test("normalizeBulletKey, parseResumeBlocks, and extractRoleTitle handle markdown and fallbacks cleanly", () => {
  assert.equal(
    normalizeBulletKey("- **Built** [FastAPI](https://fastapi.tiangolo.com) APIs using `Redis` & _PostgreSQL_."),
    "built fastapi apis using redis & postgresql",
  );
  assert.equal(normalizeBulletKey("1) **Cut** p95 latency by 42%;"), "cut p95 latency by 42%");
  assert.equal(normalizeBulletKey("• Led team migration:"), "led team migration");

  const blocks = parseResumeBlocks([
    "# Jordan Patel",
    "San Francisco, CA",
    "",
    "## Experience",
    "### Senior Engineer",
    "- **Cut** latency by 42%",
    "  across 4 core services",
    "- Built React UI",
  ].join("\n"));
  assert.deepEqual(blocks, [
    { type: "heading", level: 1, text: "Jordan Patel" },
    { type: "paragraph", text: "San Francisco, CA" },
    { type: "heading", level: 2, text: "Experience" },
    { type: "heading", level: 3, text: "Senior Engineer" },
    { type: "list", items: ["**Cut** latency by 42% across 4 core services", "Built React UI"] },
  ]);

  const baseResult = makeOptimizationResult({
    cover_letter: "Dear Hiring Manager,\nI am writing to apply for the Staff Platform Engineer position at Acme.",
  });
  assert.equal(extractRoleTitle(baseResult, "  Principal Systems Engineer  "), "Principal Systems Engineer");
  assert.equal(extractRoleTitle(baseResult, ""), "Staff Platform Engineer");
  assert.equal(
    extractRoleTitle(makeOptimizationResult({ cover_letter: "Hello team." }), null),
    "Your tailored application",
  );
});

test("buildBulletAnnotationMap matches markdown bullets, attributes Vault sources, avoids buzzwords, and binds talking points", () => {
  const result = makeOptimizationResult({
    optimized_resume: [
      "# Jordan Patel",
      "## Experience",
      "- **Cut** [FastAPI](https://fastapi.tiangolo.com) and PostgreSQL p95 latency by 42% using `Redis` caching.",
      "- Migrated 4 microservices to Kubernetes clusters with zero downtime",
      "- Shipped React 19 dashboards for 45k monthly users",
    ].join("\n"),
    bullet_sources: [
      {
        bullet: "Cut FastAPI and PostgreSQL p95 latency by 42% using Redis caching",
        section: "Experience",
        status: "reworded",
        source: "Improved backend latency with caching",
        similarity: 0.72,
        metrics: ["42%"],
        dropped: [],
        reason: "Rewritten from your original",
      },
      {
        bullet: "Migrated 4 microservices to Kubernetes clusters with zero downtime",
        section: "Experience",
        status: "new",
        source: null,
        similarity: 0,
        metrics: ["4 microservices"],
        dropped: [],
        reason: "New content",
      },
      {
        bullet: "Shipped React 19 dashboards for 45k monthly users",
        section: "Experience",
        status: "unchanged",
        source: "Shipped React 19 dashboards for 45k monthly users",
        similarity: 1,
        metrics: ["45k monthly users"],
        dropped: [],
        reason: "Kept verbatim",
      },
      {
        bullet: "",
        section: "Experience",
        status: "dropped",
        source: "Maintained legacy Jenkins jobs",
        similarity: 0,
        metrics: [],
        dropped: [],
        reason: "Dropped",
      },
    ],
    bullet_impact: [
      {
        bullet: "Cut FastAPI and PostgreSQL p95 latency by 42% using Redis caching",
        section: "Experience",
        grade: "high",
        verb: "cut",
        metrics: ["42%"],
        reason: "Opens with Cut and measures 42%.",
      },
      {
        bullet: "Migrated 4 microservices to Kubernetes clusters with zero downtime",
        section: "Experience",
        grade: "high",
        verb: "migrated",
        metrics: ["4 microservices"],
        reason: "Opens with Migrated and measures 4 microservices.",
      },
      {
        bullet: "Shipped React 19 dashboards for 45k monthly users",
        section: "Experience",
        grade: "high",
        verb: "shipped",
        metrics: ["45k monthly users"],
        reason: "Opens with Shipped.",
      },
    ],
    vault_sources: [
      { id: 7, title: "EKS cluster rollout", skills: ["Kubernetes", "Helm"] },
    ],
    requirement_matches: [
      {
        requirement: "FastAPI and Redis caching",
        status: "covered",
        evidence: ["FastAPI", "Redis"],
        missing: [],
        reason: "Matched in resume",
      },
    ],
    bullet_talking_points: [
      {
        bullet_excerpt: "Cut FastAPI and PostgreSQL p95 latency by 42%",
        talking_point: "We traced slow queries first, then added Redis read-through caching and cut p95 latency by 42%.",
      },
    ],
  });

  const map = buildBulletAnnotationMap(result);
  assert.equal(map.size, 3);
  assert.equal(lookupBulletAnnotation(map, "Maintained legacy Jenkins jobs"), null);

  const reworded = lookupBulletAnnotation(
    map,
    "**Cut** [FastAPI](https://fastapi.tiangolo.com) and PostgreSQL p95 latency by 42% using `Redis` caching.",
  );
  assert.ok(reworded);
  assert.equal(reworded.status, "reworded");
  assert.equal(reworded.originLabel, "Original line");
  assert.equal(reworded.originText, "Improved backend latency with caching");
  assert.equal(reworded.vaultTitle, null);
  assert.match(reworded.whySharper, /cut/i);
  assert.ok(reworded.whySharper.includes("42%"));
  assertCleanProse(reworded.whySharper, "reworded.whySharper");
  assert.equal(
    reworded.talkingPoint,
    "We traced slow queries first, then added Redis read-through caching and cut p95 latency by 42%.",
  );

  const vaultBullet = lookupBulletAnnotation(
    map,
    "Migrated 4 microservices to Kubernetes clusters with zero downtime",
  );
  assert.ok(vaultBullet);
  assert.equal(vaultBullet.status, "new");
  assert.equal(vaultBullet.vaultTitle, "EKS cluster rollout");
  assert.equal(vaultBullet.originLabel, "From your Vault: EKS cluster rollout");
  assert.equal(vaultBullet.originText, "Matched Vault skills: Kubernetes, Helm");
  assertCleanProse(vaultBullet.whySharper, "vaultBullet.whySharper");

  const unchanged = lookupBulletAnnotation(map, "Shipped React 19 dashboards for 45k monthly users");
  assert.ok(unchanged);
  assert.equal(unchanged.status, "unchanged");
  assert.equal(unchanged.originLabel, "Kept verbatim");
  assert.equal(unchanged.originText, "Shipped React 19 dashboards for 45k monthly users");
  assertCleanProse(unchanged.whySharper, "unchanged.whySharper");
});

test("buildBulletAnnotationMap falls back to STAR Story Bank when bullet_talking_points is absent or empty", () => {
  const starQuestions = [
    "## Top 7 Likely Interview Questions",
    "1. Walk through a latency optimization you led.",
    "",
    "## STAR Story Bank",
    "**Story: Redis latency reduction** - Use for: Backend performance",
    "- S: Checkout p95 response times climbed during peak hours.",
    "- T: Reduce FastAPI endpoint latency without database downtime.",
    "- A: Profiled SQL plans and added Redis read-through caching.",
    "- R: Cut p95 latency by 42% across customer checkout routes.",
    "",
    "## Questions to Ask the Interviewer",
    "1. How do you measure API reliability?",
  ].join("\n");

  for (const bulletTalkingPoints of [undefined, []]) {
    const res = makeOptimizationResult({
      bullet_talking_points: bulletTalkingPoints,
      interview_questions: starQuestions,
      bullet_sources: [
        {
          bullet: "Added Redis caching on FastAPI checkout routes to cut p95 latency by 42%",
          section: "Experience",
          status: "reworded",
          source: "Optimized FastAPI checkout routes",
          similarity: 0.7,
          metrics: ["42%"],
          dropped: [],
          reason: "Reworded",
        },
      ],
    });
    const map = buildBulletAnnotationMap(res);
    const ann = lookupBulletAnnotation(
      map,
      "Added Redis caching on FastAPI checkout routes to cut p95 latency by 42%",
    );
    assert.ok(ann);
    assert.ok(ann.talkingPoint, "Expected STAR fallback talking point");
    assert.ok(ann.talkingPoint.startsWith("STAR story (Redis latency reduction):"));
    assert.ok(ann.talkingPoint.includes("42%"));
    assertCleanProse(ann.talkingPoint, "STAR fallback talkingPoint");
  }
});

test("explainWhySharper never mutates frozen source and notes dropped metrics gently", () => {
  const frozenSource = Object.freeze({
    bullet: "Reduced database query times across billing API",
    section: "Experience",
    status: "reworded",
    source: "Reduced database query times from 380ms to 165ms",
    similarity: 0.74,
    metrics: [],
    dropped: Object.freeze(["380ms", "165ms"]),
    reason: "Original reason untouched",
  });
  const frozenImpact = Object.freeze({
    bullet: "Reduced database query times across billing API",
    section: "Experience",
    grade: "medium",
    verb: "reduced",
    metrics: [],
    reason: "Strong opener without metrics",
  });

  const explanation = explainWhySharper(frozenSource, frozenImpact, ["PostgreSQL", "billing"]);
  assert.equal(frozenSource.reason, "Original reason untouched");
  assert.ok(explanation.includes("380ms"));
  assert.ok(explanation.includes("165ms"));
  assert.match(explanation, /reduced/i);
  assertCleanProse(explanation, "explainWhySharper with dropped metrics");

  const sanitizedVerbExplanation = explainWhySharper(
    Object.freeze({
      bullet: "Led platform migration across billing services",
      section: "Experience",
      status: "new",
      source: null,
      similarity: 0,
      metrics: ["3 services"],
      dropped: [],
      reason: "New bullet",
    }),
    {
      bullet: "Led platform migration across billing services",
      section: "Experience",
      grade: "high",
      verb: "spearheaded",
      metrics: ["3 services"],
      reason: "Strong verb",
    },
    ["dynamic", "Kubernetes"],
  );
  assertCleanProse(sanitizedVerbExplanation, "explainWhySharper sanitized verb/keywords");
});

test("AuthorshipSheet SSR renders interactive annotated bullets, conditional Sheet/Print preview toggle, and zero em dashes", async () => {
  const vite = await createServer({
    root: path.resolve("."),
    server: { middlewareMode: true },
    appType: "custom",
    logLevel: "silent",
  });
  try {
    const mod = await vite.ssrLoadModule("/src/components/AuthorshipSheet.tsx");
    assert.equal(typeof mod.AuthorshipSheet, "function");

    const sampleResult = makeOptimizationResult({
      optimized_resume: [
        "# Jordan Patel",
        "jordan@example.com",
        "",
        "## Experience",
        "### Senior Engineer",
        "- **Cut** [FastAPI](https://example.com/docs) p95 latency by 42% with `Redis`",
        "- Unannotated plain bullet with [portfolio](https://example.com/portfolio)",
      ].join("\n"),
      feedback: "Strong measurable outcomes throughout.",
      bullet_sources: [
        {
          bullet: "Cut FastAPI p95 latency by 42% with Redis",
          section: "Experience",
          status: "reworded",
          source: "Improved backend response time",
          similarity: 0.72,
          metrics: ["42%"],
          dropped: [],
          reason: "Reworded",
        },
      ],
      bullet_impact: [
        {
          bullet: "Cut FastAPI p95 latency by 42% with Redis",
          section: "Experience",
          grade: "high",
          verb: "cut",
          metrics: ["42%"],
          reason: "Strong verb + metric",
        },
      ],
      bullet_talking_points: [
        {
          bullet_excerpt: "Cut FastAPI p95 latency by 42%",
          talking_point: "I profiled the slowest endpoints and added Redis caching.",
        },
      ],
    });

    const withPreviewHtml = renderToStaticMarkup(
      React.createElement(mod.AuthorshipSheet, {
        result: sampleResult,
        resumeHtmlUrl: "/api/v1/artifacts/run1/resume-html?file=resume.html",
      }),
    );

    assert.match(withPreviewHtml, /<button[^>]*aria-expanded="false"[^>]*>[\s\S]*<strong[^>]*>Cut<\/strong> <span[^>]*>FastAPI<\/span> p95 latency by 42% with <code[^>]*>Redis<\/code>/);
    const renderedButtons = [...withPreviewHtml.matchAll(/<button\b[^>]*>[\s\S]*?<\/button>/g)].map((m) => m[0]);
    assert.ok(renderedButtons.length >= 1);
    for (const btnHtml of renderedButtons) {
      assert.equal(/<a\b/i.test(btnHtml), false, `Nested <a> inside <button> violates WCAG 4.1.2: ${btnHtml}`);
    }
    assert.match(
      withPreviewHtml,
      /<li[^>]*>[\s\S]*Unannotated plain bullet with <a[^>]*href="https:\/\/example\.com\/portfolio"[^>]*>portfolio<\/a>/,
    );
    assert.ok(withPreviewHtml.includes('role="group" aria-label="Resume view mode"'));
    assert.ok(withPreviewHtml.includes(">Sheet</button>"));
    assert.ok(withPreviewHtml.includes(">Print preview</button>"));
    assert.ok(withPreviewHtml.includes("<h2"));
    assert.ok(withPreviewHtml.includes("<h3"));
    assert.ok(withPreviewHtml.includes("<h4"));
    assert.equal(withPreviewHtml.includes("<h1"), false, "AuthorshipSheet must not render an extra <h1>");
    assert.ok(withPreviewHtml.includes("Reviewer notes"));
    assert.ok(withPreviewHtml.includes("Strong measurable outcomes throughout."));
    assert.equal(withPreviewHtml.includes("\u2014"), false);
    assert.equal(withPreviewHtml.includes(" \u2013 "), false);
    assert.equal(withPreviewHtml.includes("font-mono"), false);

    const withoutPreviewHtml = renderToStaticMarkup(
      React.createElement(mod.AuthorshipSheet, {
        result: sampleResult,
      }),
    );
    assert.equal(withoutPreviewHtml.includes('aria-label="Resume view mode"'), false);
    assert.equal(withoutPreviewHtml.includes(">Print preview</button>"), false);

    const sheetSrc = fs.readFileSync(path.resolve("src/components/AuthorshipSheet.tsx"), "utf-8");
    assert.equal(sheetSrc.includes("dangerouslySetInnerHTML"), false);
    assert.equal(sheetSrc.includes("react-markdown"), false);
    assert.equal(sheetSrc.includes("Markdown"), false);
    assert.equal(sheetSrc.includes("font-mono"), false);
    assert.equal(sheetSrc.includes("transition-all"), false);
    assert.equal(sheetSrc.includes("ease-in"), false);
    assert.equal(sheetSrc.includes("scale(0)"), false);
    assert.ok(sheetSrc.includes("openBulletsBySession"));
    assert.ok(sheetSrc.includes("viewModeBySession"));
    assert.ok(sheetSrc.includes("transition-[background-color,border-color,color,transform]"));
  } finally {
    await vite.close();
  }
});

test("ResultsDashboard SSR renders Calm Readiness header, 4 tabs, optional stage selector, and lazy-loaded diagnostics", async () => {
  const vite = await createServer({
    root: path.resolve("."),
    server: { middlewareMode: true },
    appType: "custom",
    logLevel: "silent",
  });
  try {
    const mod = await vite.ssrLoadModule("/src/components/ResultsDashboard.tsx");
    assert.equal(typeof mod.ResultsDashboard, "function");

    const sampleResult = makeOptimizationResult({
      application_id: 14,
      vault_sources: [{ id: 7, title: "EKS rollout", skills: ["Kubernetes"] }],
      unfilled_gaps: ["GraphQL"],
      prose_guard_hits: [{ stage: "cover_letter", terms: ["robust"] }],
      artifacts: [
        { kind: "resume-pdf", filename: "resume.pdf", url: "api/v1/artifacts/s1/resume-pdf?file=resume.pdf" },
        { kind: "cover-pdf", filename: "cover.pdf", url: "api/v1/artifacts/s1/cover-pdf?file=cover.pdf" },
        { kind: "resume-docx", filename: "resume.docx", url: "api/v1/artifacts/s1/resume-docx?file=resume.docx" },
        { kind: "resume-tex", filename: "resume.tex", url: "api/v1/artifacts/s1/resume-tex?file=resume.tex" },
      ],
    });

    const htmlWithApp = renderToStaticMarkup(
      React.createElement(mod.ResultsDashboard, {
        result: sampleResult,
        roleTitle: "Staff Platform Engineer",
        initialStage: "tailored",
      }),
    );

    assert.match(htmlWithApp, /<h1[^>]*>Staff Platform Engineer<\/h1>/);
    assert.ok(htmlWithApp.includes("Grounded in your experience"));
    assert.ok(htmlWithApp.includes("1 story from Vault"));
    assert.ok(htmlWithApp.includes("Review 1 gap in Fit &amp; details"));
    for (const stageLabel of ["Saved", "Tailored", "Applied", "Interviewing", "Offer"]) {
      assert.ok(htmlWithApp.includes(stageLabel), `Missing stage option ${stageLabel}`);
    }
    for (const tabLabel of ["Resume sheet", "Cover letter", "Interview guide", "Fit &amp; details"]) {
      assert.ok(htmlWithApp.includes(tabLabel), `Missing tab ${tabLabel}`);
    }
    assert.ok(htmlWithApp.includes("Download PDF"));
    assert.ok(htmlWithApp.includes("Cover letter PDF"));
    assert.ok(htmlWithApp.includes("DOCX"));
    assert.ok(htmlWithApp.includes("LaTeX"));

    const withoutApp = renderToStaticMarkup(
      React.createElement(mod.ResultsDashboard, {
        result: makeOptimizationResult({ application_id: null, vault_sources: [] }),
      }),
    );
    assert.ok(withoutApp.includes("Grounded in your original resume"));
    assert.equal(withoutApp.includes("Interviewing"), false);

    // HTML-only artifacts must show empty downloads notice without rendering an empty button container.
    const htmlOnlyArtifacts = renderToStaticMarkup(
      React.createElement(mod.ResultsDashboard, {
        result: makeOptimizationResult({
          artifacts: [
            { kind: "resume-html", filename: "resume.html", url: "api/v1/artifacts/s1/resume-html?file=resume.html" },
          ],
        }),
      }),
    );
    assert.ok(htmlOnlyArtifacts.includes("No downloadable files came back with this run."));
    assert.equal(htmlOnlyArtifacts.includes('class="flex flex-wrap items-center gap-2"'), false);

    const dashSrc = fs.readFileSync(path.resolve("src/components/ResultsDashboard.tsx"), "utf-8");
    assert.ok(dashSrc.includes('lazy(() => import("./Markdown")'));
    assert.ok(dashSrc.includes('lazy(() => import("./DiffView")'));
    assert.ok(dashSrc.includes("prose_guard_hits"));
    assert.match(dashSrc, /<AuthorshipSheet\s+key=\{result\.session\}/);
    assert.ok(dashSrc.includes("min-h-7"));
    assert.ok(dashSrc.includes("confirmingGapState"));
    assert.ok(dashSrc.includes("requirementOpenBySession"));
    assert.ok(dashSrc.includes("diffOpenBySession"));
    assert.ok(dashSrc.includes("downloadErrorState"));
    assert.ok(dashSrc.includes("transition-[background-color,border-color,color,transform]"));
    assert.equal(dashSrc.includes("\u2014"), false);
    assert.equal(dashSrc.includes(" \u2013 "), false);
    assert.equal(dashSrc.includes("font-mono"), false);
    assert.equal(dashSrc.includes("transition-all"), false);
    assert.equal(dashSrc.includes("ease-in"), false);
    assert.equal(dashSrc.includes("scale(0)"), false);
    assertCleanProse(dashSrc, "ResultsDashboard.tsx");

    const appSrc = fs.readFileSync(path.resolve("src/App.tsx"), "utf-8");
    assert.match(appSrc, /<ResultsDashboard\s+key=\{result\.session\}/);

    const authorshipSrc = fs.readFileSync(path.resolve("src/lib/authorship.ts"), "utf-8");
    assert.equal(authorshipSrc.includes("\u2014"), false);
    assert.equal(authorshipSrc.includes(" \u2013 "), false);
    assert.equal(authorshipSrc.includes("font-mono"), false);
  } finally {
    await vite.close();
  }
});

// ---------------------------------------------------------------------------
// Task 12: JourneyView, InterviewPocketModal, HistoryPanel Removal & Fixtures
// ---------------------------------------------------------------------------

function makeSampleApplicationDetail(overrides = {}) {
  return {
    id: 42,
    title: "Staff Platform Engineer",
    status: "tailored",
    note: "Hiring manager screening next Tuesday",
    applied_at: 1765003600,
    created_at: 1765000000,
    updated_at: 1765003600,
    attempts: 1,
    best_score: 88,
    last_run_at: 1765003600,
    job_text: "Build reliable Python APIs and Kubernetes infrastructure.",
    resume_text: "Built FastAPI services and Redis caches.",
    runs: [
      {
        id: 201,
        session: "pocket-session-42",
        score: 88,
        ats_percentage: 86,
        llm_score: 91,
        review_failed: 0,
        created_at: 1765003600,
        result: makeOptimizationResult({
          interview_questions: [
            "## Top 7 Likely Interview Questions",
            "1. How did you cut checkout latency? (Looking for query profiling.)",
            "",
            '## "Tell Me About Yourself" Pitch',
            "I am a backend engineer focused on low-latency Python APIs. At Acme Cloud I cut checkout p95 latency from 420ms to 165ms and kept availability at 99.95%.",
            "",
            "## STAR Story Bank",
            "**Story: Redis latency reduction** - Use for: Backend performance",
            "- S: Checkout p95 latency climbed during seasonal traffic spikes.",
            "- T: Cut endpoint latency without adding operational risk.",
            "- A: Profiled slow SQL queries and introduced Redis read-through caching.",
            "- R: Reduced p95 latency by 42% across checkout endpoints.",
            "",
            "## Bullet Talking Points",
            "- **Cut FastAPI p95 latency:** We traced slow SQL queries first and added Redis caching to cut latency by 42%.",
            "- **Added composite Postgres indexes**: I indexed high-cardinality filter columns and halved database CPU load.",
          ].join("\n"),
          bullet_talking_points: [
            {
              bullet_excerpt: "Cut FastAPI p95 latency from 420ms to 165ms",
              talking_point: "We traced slow SQL queries and added Redis read-through caching to cut p95 latency from 420ms to 165ms.",
            },
          ],
        }),
      },
    ],
    ...overrides,
  };
}

test("InterviewPocketModal SSR handles null, rich runs, Section 6 fallback, plain text, empty runs, and hygiene rules", async () => {
  const vite = await createServer({
    root: path.resolve("."),
    server: { middlewareMode: true },
    appType: "custom",
    logLevel: "silent",
  });
  try {
    const mod = await vite.ssrLoadModule("/src/components/InterviewPocketModal.tsx");
    assert.equal(typeof mod.InterviewPocketModal, "function");
    assert.equal(mod.default, mod.InterviewPocketModal);

    const nullHtml = renderToStaticMarkup(
      React.createElement(mod.InterviewPocketModal, { app: null, onClose: () => {} }),
    );
    assert.equal(nullHtml, "");

    const richApp = makeSampleApplicationDetail();
    const richHtml = renderToStaticMarkup(
      React.createElement(mod.InterviewPocketModal, { app: richApp, onClose: () => {} }),
    );
    assert.ok(richHtml.includes("Staff Platform Engineer"));
    assert.ok(richHtml.includes("I am a backend engineer focused on low-latency Python APIs."));
    assert.ok(richHtml.includes("Redis latency reduction"));
    assert.ok(richHtml.includes("Backend performance"));
    assert.ok(richHtml.includes("Checkout p95 latency climbed during seasonal traffic spikes."));
    assert.ok(richHtml.includes("Cut FastAPI p95 latency from 420ms to 165ms"));
    assert.ok(richHtml.includes("We traced slow SQL queries and added Redis read-through caching"));
    assert.ok(richHtml.includes("Copy talking points"));
    assert.equal(richHtml.includes("\u2014"), false);
    assert.equal(richHtml.includes(" \u2013 "), false);
    assert.equal(richHtml.includes("font-mono"), false);

    const legacyRunApp = makeSampleApplicationDetail({
      id: 43,
      runs: [
        {
          id: 202,
          session: "legacy-pocket-43",
          score: 84,
          ats_percentage: 82,
          llm_score: 87,
          review_failed: 0,
          created_at: 1765003600,
          result: makeOptimizationResult({
            bullet_talking_points: undefined,
            interview_questions: [
              '## "Tell Me About Yourself" Pitch',
              "I build dependable APIs for developer platforms.",
              "",
              "## Bullet Talking Points",
              "- **Cut FastAPI p95 latency:** Profiled queries and added Redis caching.",
              "- **Added composite Postgres indexes** - Halved database CPU under peak load.",
            ].join("\n"),
          }),
        },
      ],
    });
    const legacyHtml = renderToStaticMarkup(
      React.createElement(mod.InterviewPocketModal, { app: legacyRunApp, onClose: () => {} }),
    );
    assert.ok(legacyHtml.includes("Cut FastAPI p95 latency"));
    assert.ok(legacyHtml.includes("Profiled queries and added Redis caching."));
    assert.ok(legacyHtml.includes("Added composite Postgres indexes"));
    assert.ok(legacyHtml.includes("Halved database CPU under peak load."));

    const plainNotesApp = makeSampleApplicationDetail({
      id: 44,
      runs: [
        {
          id: 203,
          session: "plain-pocket-44",
          score: 80,
          ats_percentage: 78,
          llm_score: 82,
          review_failed: 0,
          created_at: 1765003600,
          result: makeOptimizationResult({
            bullet_talking_points: [],
            interview_questions: "Walk through how you debugged slow queries in production.",
          }),
        },
      ],
    });
    const plainHtml = renderToStaticMarkup(
      React.createElement(mod.InterviewPocketModal, { app: plainNotesApp, onClose: () => {} }),
    );
    assert.ok(plainHtml.includes("Interview notes"));
    assert.ok(plainHtml.includes("Walk through how you debugged slow queries in production."));

    const emptyRunsApp = makeSampleApplicationDetail({ id: 45, runs: [] });
    const emptyRunsHtml = renderToStaticMarkup(
      React.createElement(mod.InterviewPocketModal, { app: emptyRunsApp, onClose: () => {} }),
    );
    assert.ok(emptyRunsHtml.includes("Staff Platform Engineer"));
    assert.ok(emptyRunsHtml.includes("Craft"));
    assert.equal(emptyRunsHtml.includes("Copy talking points"), false);

    const pocketSrc = fs.readFileSync(
      path.resolve("src/components/InterviewPocketModal.tsx"),
      "utf-8",
    );
    assert.equal(pocketSrc.includes("dangerouslySetInnerHTML"), false);
    assert.equal(pocketSrc.includes("react-markdown"), false);
    assert.equal(pocketSrc.includes("Markdown"), false);
    assert.equal(pocketSrc.includes("font-mono"), false);
    assert.equal(pocketSrc.includes("transition-all"), false);
    assert.equal(pocketSrc.includes("ease-in"), false);
    assert.equal(pocketSrc.includes("scale(0)"), false);
    assert.ok(pocketSrc.includes("CantoDialog"));
    assert.ok(pocketSrc.includes("@base-ui/react/collapsible"));
    assert.ok(pocketSrc.includes("CantoCollapsiblePanel"));
    assert.ok(pocketSrc.includes("grid-cols-[88px_1fr]"));
    assert.equal(pocketSrc.includes("useFocusTrap"), false);
    assert.equal(pocketSrc.includes("useModalClose"), false);
    assertCleanProse(pocketSrc, "InterviewPocketModal.tsx");
  } finally {
    await vite.close();
  }
});

test("JourneyView SSR renders Effort Pulse, Field Gaps, 7 stage tabs, passes hygiene scan, and HistoryPanel is removed", async () => {
  const vite = await createServer({
    root: path.resolve("."),
    server: { middlewareMode: true },
    appType: "custom",
    logLevel: "silent",
  });
  try {
    const mod = await vite.ssrLoadModule("/src/components/JourneyView.tsx");
    assert.equal(typeof mod.JourneyView, "function");
    assert.equal(mod.default, mod.JourneyView);

    const html = renderToStaticMarkup(
      React.createElement(mod.JourneyView, {
        onCraftSavedChapter: () => {},
        onAddProofForSkill: () => {},
      }),
    );

    assert.match(html, /<h1[^>]*>Your journey<\/h1>/);
    assert.ok(html.includes("Every try sharpens the next chapter."));
    for (const metricLabel of [
      "Crafted this week",
      "Applied this week",
      "Stories in Vault",
      "Active chapters",
    ]) {
      assert.ok(html.includes(metricLabel), `Missing Effort Pulse metric label ${metricLabel}`);
    }
    assert.ok(html.includes("What your field is asking for"));
    for (const tabLabel of [
      "All",
      "Saved",
      "Tailored",
      "Applied",
      "Interviewing",
      "Offer",
      "Archived",
    ]) {
      assert.ok(html.includes(tabLabel), `Missing Journey filter tab ${tabLabel}`);
    }
    assert.equal(html.includes("\u2014"), false);
    assert.equal(html.includes(" \u2013 "), false);
    assert.equal(html.includes("font-mono"), false);

    const journeySrc = fs.readFileSync(path.resolve("src/components/JourneyView.tsx"), "utf-8");
    assert.equal(journeySrc.includes("dangerouslySetInnerHTML"), false);
    assert.equal(journeySrc.includes("font-mono"), false);
    assert.equal(journeySrc.includes("transition-all"), false);
    assert.equal(journeySrc.includes("ease-in"), false);
    assert.equal(journeySrc.includes("scale(0)"), false);
    assert.ok(journeySrc.includes("scaleX("));
    assert.ok(journeySrc.includes("stagger-item"));
    assert.ok(journeySrc.includes("gold-tint"));
    assert.ok(journeySrc.includes("fetchJourneyInsights"));
    assert.ok(journeySrc.includes("fetchApplicationsPage"));
    assert.ok(journeySrc.includes("updateApplication"));
    assert.ok(journeySrc.includes("deleteApplication"));
    assert.ok(journeySrc.includes("resolveRunArtifactUrl"));
    assertCleanProse(journeySrc, "JourneyView.tsx");

    assert.equal(
      fs.existsSync(path.resolve("src/components/HistoryPanel.tsx")),
      false,
      "Legacy HistoryPanel.tsx must be deleted",
    );
  } finally {
    await vite.close();
  }
});

test("breakFixtures provides complete journeyInsights, vaultItems, and interview pocket sections across all modes", async () => {
  const vite = await createServer({
    root: path.resolve("."),
    server: { middlewareMode: true },
    appType: "custom",
    logLevel: "silent",
  });
  try {
    const mod = await vite.ssrLoadModule("/src/dev/breakFixtures.ts");
    const fixtures = mod.BREAK_FIXTURES;
    for (const mode of ["demo", "worst", "empty", "one", "huge"]) {
      const fx = fixtures[mode];
      assert.ok(fx.journeyInsights, `Missing journeyInsights for ${mode}`);
      assert.ok(fx.journeyInsights.weekly_effort, `Missing weekly_effort for ${mode}`);
      assert.ok(fx.journeyInsights.stage_counts, `Missing stage_counts for ${mode}`);
      assert.ok(Array.isArray(fx.journeyInsights.field_gaps), `Missing field_gaps for ${mode}`);
      assert.ok(Array.isArray(fx.vaultItems), `Missing vaultItems for ${mode}`);
    }

    const demoDetailRun = fixtures.demo.applicationDetails[1]?.runs?.[0]?.result;
    assert.ok(demoDetailRun, "DEMO_FIXTURE.applicationDetails[1].runs[0].result must be populated");
    assert.ok(demoDetailRun.interview_questions.includes("STAR Story Bank"));
    assert.ok(demoDetailRun.interview_questions.includes("Tell Me About Yourself"));
    assert.ok(demoDetailRun.interview_questions.includes("Bullet Talking Points"));
    assert.ok((demoDetailRun.bullet_talking_points ?? []).length > 0);

    const demoStatuses = new Set(fixtures.demo.applications.map((a) => a.status));
    assert.ok(demoStatuses.has("tailored"));
    assert.ok(demoStatuses.has("applied"));
    assert.ok(demoStatuses.has("saved"));

    assert.equal(fixtures.huge.applications.length, 1000);
    const hugeCounts = fixtures.huge.journeyInsights.stage_counts;
    const hugeTotal =
      hugeCounts.saved +
      hugeCounts.tailored +
      hugeCounts.applied +
      hugeCounts.interviewing +
      hugeCounts.offer +
      hugeCounts.archived;
    assert.equal(hugeTotal, 1000);
    for (const stage of ["saved", "tailored", "applied", "interviewing", "offer", "archived"]) {
      assert.ok(hugeCounts[stage] > 0, `Expected non-zero ${stage} count in huge fixture`);
    }
  } finally {
    await vite.close();
  }
});

test("InterviewPocketModal handles inline Section 4 pitch, ### subheadings, colon-outside-bold STAR lines, and dark-safe sibling backdrop", async () => {
  const vite = await createServer({
    root: path.resolve("."),
    server: { middlewareMode: true },
    appType: "custom",
    logLevel: "silent",
  });
  try {
    const mod = await vite.ssrLoadModule("/src/components/InterviewPocketModal.tsx");

    const variantApp = makeSampleApplicationDetail({
      id: 46,
      runs: [
        {
          id: 204,
          session: "variant-pocket-46",
          score: 90,
          ats_percentage: 88,
          llm_score: 92,
          review_failed: 0,
          created_at: 1765003600,
          result: makeOptimizationResult({
            bullet_talking_points: undefined,
            interview_questions: [
              '## "Tell Me About Yourself" Pitch: I build resilient backend services with Python.',
              "### Core focus",
              "I led our checkout database optimization across peak traffic.",
              "",
              "## STAR Story Bank",
              "**Story: Zero-downtime schema migration** - Use for: Reliability",
              "- **S**: Legacy billing table locked writes during migrations.",
              "- **T**: Migrate 12M rows with zero customer errors.",
              "- **A**: Backfilled in batches behind dual-write triggers.",
              "- **R**: Finished migration with zero downtime.",
              "",
              "## Bullet Talking Points",
              "### Backend impact",
              "- **Migrated 12M billing rows**: Backfilled in small batches and kept p95 flat.",
            ].join("\n"),
          }),
        },
      ],
    });

    const html = renderToStaticMarkup(
      React.createElement(mod.InterviewPocketModal, { app: variantApp, onClose: () => {} }),
    );
    assert.ok(html.includes("I build resilient backend services with Python."));
    assert.ok(html.includes("I led our checkout database optimization across peak traffic."));
    assert.ok(html.includes("Legacy billing table locked writes during migrations."));
    assert.ok(html.includes("Migrate 12M rows with zero customer errors."));
    assert.ok(html.includes("Backfilled in batches behind dual-write triggers."));
    assert.ok(html.includes("Finished migration with zero downtime."));
    assert.ok(html.includes("Migrated 12M billing rows"));
    assert.ok(html.includes("Backfilled in small batches and kept p95 flat."));

    // Sibling theme-aware Base UI backdrop & dialog popup.
    assert.ok(html.includes('role="dialog"'));
    assert.ok(html.includes('aria-modal="true"'));
    assert.equal(html.includes("bg-ink/45"), false);
    assert.match(html, /class="base-backdrop[^"]*"[^>]*><\/div><div[^>]*class="base-dialog-popup/);

    const pocketSrc = fs.readFileSync(
      path.resolve("src/components/InterviewPocketModal.tsx"),
      "utf-8",
    );
    assert.equal(pocketSrc.includes("latestRun!"), false);
    assert.equal(pocketSrc.includes("bg-ink/45"), false);
    assert.ok(pocketSrc.includes("CantoDialog"));
    assert.ok(pocketSrc.includes("CantoCollapsiblePanel"));
  } finally {
    await vite.close();
  }
});

test("JourneyView isolates fixed overlays from animate-in, aligns All badge count, hardens async guards & a11y", async () => {
  const vite = await createServer({
    root: path.resolve("."),
    server: { middlewareMode: true },
    appType: "custom",
    logLevel: "silent",
  });
  try {
    const mod = await vite.ssrLoadModule("/src/components/JourneyView.tsx");
    const html = renderToStaticMarkup(
      React.createElement(mod.JourneyView, {
        onCraftSavedChapter: () => {},
        onAddProofForSkill: () => {},
      }),
    );

    // JourneyView must NOT render a duplicate ToastStack; it delegates to onNotify.
    assert.equal(
      html.includes('aria-live="polite"'),
      false,
      "JourneyView must not render a duplicate ToastStack aria-live container",
    );
    assert.ok(html.includes('id="journey-chapters-panel"'));
    assert.ok(html.includes('aria-controls="journey-chapters-panel"'));
    assert.ok(html.includes('aria-busy="true"'));

    const journeySrc = fs.readFileSync(path.resolve("src/components/JourneyView.tsx"), "utf-8");
    assert.equal(journeySrc.includes("ToastStack"), false, "JourneyView must not use ToastStack");
    assert.equal(journeySrc.includes("useToasts"), false, "JourneyView must not own useToasts");
    assert.ok(journeySrc.includes("onNotify"), "JourneyView must delegate toasts via onNotify");
    assert.equal(journeySrc.includes("min-h-8"), false, "All compact controls must be >= min-h-9");
    assert.equal(journeySrc.includes("px-3 -mx-3"), false, "Gold settle highlight must not shift padding");
    assert.ok(journeySrc.includes("rtl:origin-right"));
    assert.ok(journeySrc.includes("appsRequestKeyRef"));
    assert.ok(journeySrc.includes("detailCacheRef.current.clear()"));
    assert.ok(journeySrc.includes("runRowAction"));
    assert.ok(journeySrc.includes("triggerDownload"));
    assert.ok(journeySrc.includes("counts.archived"));
    assert.equal(journeySrc.includes("insightsState.error && !insights"), false);
    assert.match(journeySrc, /return\s*\(\s*<>\s*<div className="space-y-8 animate-in">/);
  } finally {
    await vite.close();
  }
});

// ---------------------------------------------------------------------------
// Task 13: VaultView & Bundle Budget Verification
// ---------------------------------------------------------------------------

test("VaultView SSR renders living proof workspace and opens pre-tagged composer for initialDraftSkill", async () => {
  const vite = await createServer({
    root: path.resolve("."),
    server: { middlewareMode: true },
    appType: "custom",
    logLevel: "silent",
  });
  try {
    const mod = await vite.ssrLoadModule("/src/components/VaultView.tsx");
    assert.equal(typeof mod.VaultView, "function");
    assert.equal(mod.default, mod.VaultView);

    const defaultHtml = renderToStaticMarkup(React.createElement(mod.VaultView, {}));
    assert.match(defaultHtml, /<h1[^>]*>Your living proof<\/h1>/);
    assert.ok(defaultHtml.includes('aria-label="Search your proof vault"'));
    assert.ok(defaultHtml.includes('type="search"'));
    assert.ok(defaultHtml.includes("Add a real story"));
    assert.ok(defaultHtml.includes('aria-busy="true"'));
    assert.equal(/maxlength="4000"/i.test(defaultHtml), false);
    assert.equal(defaultHtml.includes("\u2014"), false);
    assert.equal(defaultHtml.includes(" \u2013 "), false);
    assert.equal(defaultHtml.includes("font-mono"), false);
    assertCleanProse(defaultHtml, "VaultView default SSR");

    const blankDraftHtml = renderToStaticMarkup(
      React.createElement(mod.VaultView, { initialDraftSkill: "   " }),
    );
    assert.equal(/maxlength="4000"/i.test(blankDraftHtml), false);

    const draftHtml = renderToStaticMarkup(
      React.createElement(mod.VaultView, { initialDraftSkill: "  Kubernetes  " }),
    );
    assert.match(draftHtml, /maxlength="120"/i);
    assert.match(draftHtml, /maxlength="4000"/i);
    assert.ok(draftHtml.includes("Story focus (optional, for interviews)"));
    assert.ok(draftHtml.includes("Deepen for interviews (8 prompts)"));
    assert.match(draftHtml, /value="Kubernetes"/);
    assert.ok(draftHtml.includes("Save story"));
    assert.ok(draftHtml.includes("Cancel"));
    assert.equal(draftHtml.includes("\u2014"), false);
    assert.equal(draftHtml.includes(" \u2013 "), false);
    assert.equal(draftHtml.includes("font-mono"), false);
    assertCleanProse(draftHtml, "VaultView initialDraftSkill SSR");
  } finally {
    await vite.close();
  }
});

test("VaultView source satisfies beginner empty state, helper reuse, motion, and hygiene contracts", () => {
  const vaultSrc = fs.readFileSync(path.resolve("src/components/VaultView.tsx"), "utf-8");

  for (const example of [
    "class projects",
    "capstones",
    "internships",
    "freelance builds",
    "volunteer work",
    "open-source PRs",
    "side experiments",
    "Add your first story",
    "No stories match your filter.",
    "Clear filters",
  ]) {
    assert.ok(vaultSrc.includes(example), `Missing VaultView copy: ${example}`);
  }

  for (const token of [
    "dedupeSkillsList",
    "../lib/gaps",
    "formatInt",
    "formatTimestamp",
    "plural",
    "../lib/format",
    "fetchVaultItems",
    "createVaultItem",
    "updateVaultItem",
    "deleteVaultItem",
    "200",
    "stagger-item",
    "tabular-nums",
    "min-h-9",
    "VaultStoryForm",
    "<InlineAlert",
    'aria-label="Filter stories by skill"',
  ]) {
    assert.ok(vaultSrc.includes(token), `Missing VaultView contract token: ${token}`);
  }

  const inlineAlertSrc = fs.readFileSync(path.resolve("src/components/InlineAlert.tsx"), "utf-8");
  assert.ok(inlineAlertSrc.includes('role="alert"'), "InlineAlert must render role=\"alert\"");

  for (const forbidden of [
    "\u2014",
    " \u2013 ",
    "font-mono",
    "transition-all",
    "ease-in",
    "scale(0)",
    "dangerouslySetInnerHTML",
    "react-markdown",
    "ToastStack",
  ]) {
    assert.equal(vaultSrc.includes(forbidden), false, `Forbidden token in VaultView.tsx: ${forbidden}`);
  }

  assertCleanProse(vaultSrc, "VaultView.tsx");
});

test("VaultView Round 1 review fixes cover stale-filter refresh, focus management, concurrent deletes, and lean helpers", () => {
  const vaultSrc = fs.readFileSync(path.resolve("src/components/VaultView.tsx"), "utf-8");

  for (const required of [
    "hadFetchError",
    "setReloadTick",
    "deletingIds",
    "uniqueSkillCount",
    "isValidTimestamp",
    "pendingFocusRef",
    "addTriggerRef",
    "addFirstTriggerRef",
    "editTriggerRefs",
    "deleteTriggerRefs",
    "armCancelRefs",
    "createTitleRef",
    "editTitleRef",
    "InlineAlert",
    "SkillFilterButton",
    "clearFieldError",
    "clearSearch",
    "clearInitialDraft",
  ]) {
    assert.ok(vaultSrc.includes(required), `Missing Round 1 VaultView contract: ${required}`);
  }

  assert.match(vaultSrc, /aria-label=\{`Delete \$\{item\.title\}\?`\}/);
  assert.equal(vaultSrc.includes("Confirm delete "), false, "Delete confirm label must match visible text");
  assert.equal(vaultSrc.includes("requestKeyRef"), false, "Redundant requestKeyRef must be removed");
  assert.match(vaultSrc, /prev\.key !== null && prev\.key !== requestKey/);
});

// ---------------------------------------------------------------------------
// Ponytail Audit Fixes: SSE, UTF-8 Basic Auth, Storage, Format, Parsers, UI
// ---------------------------------------------------------------------------

function sseResponse(chunks, status = 200) {
  const encoder = new TextEncoder();
  const stream = new ReadableStream({
    start(controller) {
      for (const chunk of chunks) {
        controller.enqueue(encoder.encode(chunk));
      }
      controller.close();
    },
  });
  return new Response(stream, {
    status,
    headers: { "Content-Type": "text/event-stream" },
  });
}

test("clearActiveSession removes both ACTIVE_SESSION_KEY and ACTIVE_JOB_KEY across web and chrome storage", async () => {
  assert.equal(sessionModule.ACTIVE_JOB_KEY, "cantoActiveJob");

  const webSession = makeMockWebStorage({
    cantoActiveSession: "sess-1",
    cantoActiveJob: JSON.stringify({ jobMode: "text", jobText: "JD", jobUrl: "", jobMeta: null }),
  });
  await withPatchedGlobals({ chrome: undefined, sessionStorage: webSession }, async () => {
    await clearActiveSession();
    assert.deepEqual(webSession.dump(), {});
  });

  const chromeSession = makeMockChromeSession({
    cantoActiveSession: "sess-2",
    cantoActiveJob: JSON.stringify({ jobMode: "text", jobText: "JD2", jobUrl: "", jobMeta: null }),
  });
  await withPatchedGlobals({ chrome: { storage: { session: chromeSession } } }, async () => {
    await clearActiveSession();
    assert.deepEqual(chromeSession.dump(), {});
  });
});

test("consumeSSE handles premature EOF, CRLF blocks with trailing flush, and AbortError suppression", async () => {
  // 1. Premature EOF without terminal event emits error
  const eofErrors = [];
  await withPatchedGlobals(
    {
      chrome: undefined,
      localStorage: undefined,
      fetch: async () => sseResponse(['event: status\ndata: {"message":"Working"}\n\n']),
    },
    async () => {
      await runStep1(new FormData(), {
        onStatus: () => {},
        onDone: () => {
          assert.fail("onDone must not fire on premature EOF");
        },
        onError: (msg) => eofErrors.push(msg),
      });
    },
  );
  assert.deepEqual(eofErrors, ["Connection closed before run finished."]);

  // 2. CRLF blocks and trailing buffered event without final blank line flush cleanly
  const crlfStatuses = [];
  const crlfDone = [];
  const crlfErrors = [];
  await withPatchedGlobals(
    {
      chrome: undefined,
      localStorage: undefined,
      fetch: async () =>
        sseResponse([
          'event: status\r\ndata: {"message":"Scanning","node":"scanner"}\r\n\r\n',
          'event: done\r\ndata: {"session":"sess-crlf","missing_skills":"- Go"}',
        ]),
    },
    async () => {
      await runStep1(new FormData(), {
        onStatus: (msg, node) => crlfStatuses.push([msg, node]),
        onDone: (payload) => crlfDone.push(payload),
        onError: (msg) => crlfErrors.push(msg),
      });
    },
  );
  assert.deepEqual(crlfStatuses, [["Scanning", "scanner"]]);
  assert.deepEqual(crlfDone, [{ session: "sess-crlf", missing_skills: "- Go" }]);
  assert.deepEqual(crlfErrors, []);

  // 3. AbortSignal forwarded to fetch and AbortError suppressed cleanly
  const abortController = new AbortController();
  let seenSignal = null;
  const abortErrors = [];
  await withPatchedGlobals(
    {
      chrome: undefined,
      localStorage: undefined,
      fetch: async (_url, init) => {
        seenSignal = init?.signal ?? null;
        abortController.abort();
        throw new DOMException("The operation was aborted.", "AbortError");
      },
    },
    async () => {
      await runStep2(
        new FormData(),
        {
          onStatus: () => {},
          onResult: () => {},
          onError: (msg) => abortErrors.push(msg),
        },
        { signal: abortController.signal },
      );
    },
  );
  assert.equal(seenSignal, abortController.signal);
  assert.deepEqual(abortErrors, []);
});

test("buildAuthHeaders UTF-8 encodes non-ASCII Basic Auth credentials", async () => {
  const seenAuth = [];
  await withPatchedGlobals(
    {
      chrome: undefined,
      localStorage: makeMockWebStorage({
        resume_optimizer_settings: JSON.stringify({
          backendUrl: "http://localhost:8000",
          appAuthUser: "omär",
          appAuthPass: "päss-🔑",
        }),
      }),
      fetch: async (_url, init) => {
        seenAuth.push(init?.headers?.Authorization ?? "");
        return jsonResponse(200, { items: [] });
      },
    },
    async () => {
      await fetchVaultItems();
    },
  );
  assert.equal(seenAuth.length, 1);
  assert.ok(seenAuth[0].startsWith("Basic "));
  const decoded = Buffer.from(seenAuth[0].slice(6), "base64").toString("utf-8");
  assert.equal(decoded, "omär:päss-🔑");
});

test("isValidTimestamp, formatTimestamp, middleTruncate, and fallbackArtifactHref guard edge inputs", () => {
  assert.equal(typeof formatModule.isValidTimestamp, "function");
  assert.equal(formatModule.isValidTimestamp(0), false);
  assert.equal(formatModule.isValidTimestamp(86400), false);
  assert.equal(formatModule.isValidTimestamp(86401), true);
  assert.equal(formatModule.isValidTimestamp(8.64e12), true);
  assert.equal(formatModule.isValidTimestamp(8.64e12 + 1), false);
  assert.equal(formatModule.isValidTimestamp(Number.NaN), false);
  assert.equal(formatModule.isValidTimestamp(Number.POSITIVE_INFINITY), false);
  assert.equal(formatModule.isValidTimestamp(null), false);
  assert.equal(formatModule.isValidTimestamp(undefined), false);
  assert.equal(formatModule.formatTimestamp(8.64e12 + 1), "—");

  const truncated = formatModule.middleTruncate("very-long-resume-filename-2026.pdf", 8);
  assert.equal(truncated.length, 8);
  assert.ok(truncated.includes("…"));

  assert.equal(typeof apiModule.fallbackArtifactHref, "function");
  assert.equal(apiModule.fallbackArtifactHref("api/v1/artifacts/1/resume.pdf"), "/api/v1/artifacts/1/resume.pdf");
  assert.equal(apiModule.fallbackArtifactHref("  api/v1/artifacts/1/resume.pdf  "), "/api/v1/artifacts/1/resume.pdf");
  assert.equal(apiModule.fallbackArtifactHref("/api/v1/artifacts/1/resume.pdf"), "/api/v1/artifacts/1/resume.pdf");
  assert.equal(apiModule.fallbackArtifactHref("//evil.example/a.pdf"), "/evil.example/a.pdf");
  assert.equal(apiModule.fallbackArtifactHref("/\\evil.example/a.pdf"), "/evil.example/a.pdf");
  assert.equal(apiModule.fallbackArtifactHref("\\\\evil.example/a.pdf"), "/evil.example/a.pdf");
  assert.equal(apiModule.fallbackArtifactHref("\\/evil.example/a.pdf"), "/evil.example/a.pdf");
  assert.equal(apiModule.fallbackArtifactHref("https://cdn.example/a.pdf"), "https://cdn.example/a.pdf");
  assert.equal(apiModule.fallbackArtifactHref("  https://cdn.example/a.pdf  "), "https://cdn.example/a.pdf");
});

test("parseStarStoryBank handles colon-outside-bold, full labels, ### Story headings, and extraNotes", () => {
  assert.equal(typeof authorshipModule.parseStarStoryBank, "function");
  assert.equal(typeof authorshipModule.sanitizeUiText, "function");
  assert.equal(typeof authorshipModule.stripInlineFormatting, "function");

  const md = [
    "## STAR Story Bank",
    "### Story: Cache stampede fix",
    "Use for: Reliability",
    "- **S**: Traffic burst overloaded origin DB.",
    "Task: Stabilize p95 latency.",
    "**Action**: Added singleflight request coalescing.",
    "- Result: Cut DB load by 70%.",
    "- Verified with chaos load test.",
  ].join("\n");

  const stories = authorshipModule.parseStarStoryBank(md);
  assert.equal(stories.length, 1);
  assert.deepEqual(
    {
      title: stories[0].title,
      useFor: stories[0].useFor,
      situation: stories[0].situation,
      task: stories[0].task,
      action: stories[0].action,
      result: stories[0].result,
      extraNotes: stories[0].extraNotes,
    },
    {
      title: "Cache stampede fix",
      useFor: "Reliability",
      situation: "Traffic burst overloaded origin DB.",
      task: "Stabilize p95 latency.",
      action: "Added singleflight request coalescing.",
      result: "Cut DB load by 70%.",
      extraNotes: ["Verified with chaos load test."],
    },
  );
});

test("parseStarStoryBank handles colon-inside-bold headers with and without Use for", () => {
  const md = [
    "## STAR Story Bank",
    "**Story 1:** Cache fix",
    "- S: Origin DB spiked under burst traffic.",
    "**Story 2:** Queue retry - Use for: Reliability",
    "- A: Added bounded exponential backoff.",
    "**Story 3:** - Use for: Leadership",
    "- R: Mentored two interns through launch.",
  ].join("\n");

  const stories = authorshipModule.parseStarStoryBank(md);
  assert.deepEqual(
    stories.map((s) => ({ title: s.title, useFor: s.useFor })),
    [
      { title: "Cache fix", useFor: "" },
      { title: "Queue retry", useFor: "Reliability" },
      { title: "STAR story", useFor: "Leadership" },
    ],
  );
});

test("classifyError uses Object.hasOwn and omits literal em dashes", async () => {
  const { classifyError } = await import("../src/lib/errors.ts");
  const protoResult = classifyError({ code: "toString", message: "" });
  assert.equal(protoResult.kind, "unknown");
  assert.equal(protoResult.title, "Optimization step failed");

  const sessionErr = classifyError({ code: "UNKNOWN_SESSION" });
  assert.equal(sessionErr.kind, "session");
  assert.equal(sessionErr.detail.includes("\u2014"), false);

  const offlineErr = classifyError("Failed to fetch");
  assert.equal(offlineErr.kind, "offline");
  assert.ok(offlineErr.detail.startsWith("The app "));
});

test("ScoreGauge, Markdown, PrivacyTermsPage, and Header enforce runtime guards and a11y contracts in SSR", async () => {
  const vite = await createServer({
    root: path.resolve("."),
    server: { middlewareMode: true },
    appType: "custom",
    logLevel: "silent",
  });
  try {
    const scoreMod = await vite.ssrLoadModule("/src/components/ScoreGauge.tsx");
    const scoreHtml = renderToStaticMarkup(
      React.createElement(scoreMod.ScoreGauge, {
        score: 72,
        scoreClass: "mystery",
        atsPercentage: 70,
        weights: { ats: Number.NaN, llm: Number.NaN },
      }),
    );
    assert.ok(scoreHtml.includes("Needs review"));
    assert.equal(scoreHtml.includes("NaN"), false);
    assert.ok(scoreHtml.includes("60% weight"));
    assert.ok(scoreHtml.includes("40% weight"));

    const missingAtsScoreHtml = renderToStaticMarkup(
      React.createElement(scoreMod.ScoreGauge, {
        score: 72,
        scoreClass: "warn",
        atsPercentage: Number.NaN,
        weights: { ats: 0.6, llm: 0.4 },
      }),
    );
    assert.equal(missingAtsScoreHtml.includes("100%"), false);
    assert.equal(missingAtsScoreHtml.includes("100 percent"), false);
    assert.equal(missingAtsScoreHtml.includes("null percent"), false);
    assert.ok(missingAtsScoreHtml.includes("presentation quality unavailable"));
    assert.ok(missingAtsScoreHtml.includes(">--</span>"));
    assert.ok(missingAtsScoreHtml.includes("scaleX(0)"));

    const missingScoreHtml = renderToStaticMarkup(
      React.createElement(scoreMod.ScoreGauge, {
        score: Number.NaN,
        scoreClass: "bad",
        atsPercentage: 70,
        weights: { ats: 0.6, llm: 0.4 },
      }),
    );
    assert.doesNotMatch(missingScoreHtml, /(?<!\d)0%/);
    assert.doesNotMatch(missingScoreHtml, /(?<!\d)0 percent/);
    assert.ok(missingScoreHtml.includes("presentation quality unavailable"));
    assert.match(missingScoreHtml, /color:var\(--info\)[^>]*>--<\/span>/);
    assert.equal(missingScoreHtml.includes("transition-[stroke-dasharray]"), false);

    const mdMod = await vite.ssrLoadModule("/src/components/Markdown.tsx");
    const mdHtml = renderToStaticMarkup(
      React.createElement(mdMod.Markdown, null, "# Heading 1\n\n## Heading 2\n\n### Heading 3\n\nUse `redis`"),
    );
    assert.equal(mdHtml.includes("<h1"), false);
    assert.ok(mdHtml.includes("<h2"));
    assert.ok(mdHtml.includes("<h3"));
    assert.ok(mdHtml.includes("<h4"));
    assert.equal(mdHtml.includes("font-mono"), false);

    const privacyMod = await vite.ssrLoadModule("/src/PrivacyTermsPage.tsx");
    const privacyHtml = renderToStaticMarkup(
      React.createElement(privacyMod.PrivacyTermsPage, { onClose: () => {} }),
    );
    assert.equal(privacyHtml.includes("<h1"), false);
    assert.match(privacyHtml, /<h2[^>]*id="privacy-title"/);
    assert.ok(privacyHtml.includes("<h3"));

    const headerMod = await vite.ssrLoadModule("/src/components/Header.tsx");
    const headerHtml = renderToStaticMarkup(
      React.createElement(headerMod.Header, { activeSpace: "craft", isProcessing: false }),
    );
    assert.ok(headerHtml.includes('id="space-tab-craft"'));
    assert.ok(headerHtml.includes('id="space-tab-journey"'));
    assert.ok(headerHtml.includes('id="space-tab-vault"'));
    assert.ok(headerHtml.includes('id="space-tab-insights"'));
    assert.ok(headerHtml.includes('aria-controls="workspace-tabpanel"'));

    const inputMod = await vite.ssrLoadModule("/src/components/InputSection.tsx");
    const lockedInputHtml = renderToStaticMarkup(
      React.createElement(inputMod.InputSection, {
        jobText: "Some job description with enough length",
        setJobText: () => {},
        jobUrl: "",
        setJobUrl: () => {},
        jobMode: "text",
        setJobMode: () => {},
        jobMeta: { title: "Staff Engineer", company: "Acme" },
        setJobMeta: () => {},
        resumeText: "Some resume text",
        setResumeText: () => {},
        resumeFile: null,
        setResumeFile: () => {},
        resumeMode: "paste",
        setResumeMode: () => {},
        urlImportEnabled: false,
        allowedJobUrlDomains: [],
        onAnalyze: () => {},
        isProcessing: true,
        disabled: false,
      }),
    );
    assert.match(lockedInputHtml, /<button[^>]*disabled=""[^>]*aria-label="Clear detected job title and company"/);
    assert.match(lockedInputHtml, /<input[^>]*id="clipped-job-title"[^>]*disabled=""/);
    assert.match(lockedInputHtml, /<input[^>]*id="clipped-job-company"[^>]*disabled=""/);
    assert.match(lockedInputHtml, /<button[^>]*disabled=""[^>]*>[\s\S]*?Job URL/);
    assert.match(lockedInputHtml, /<button[^>]*disabled=""[^>]*>[\s\S]*?Upload/);
    const clearButtons = [...lockedInputHtml.matchAll(/<button[^>]*>Clear<\/button>/g)].map((m) => m[0]);
    assert.equal(clearButtons.length, 2);
    for (const btn of clearButtons) {
      assert.ok(btn.includes('disabled=""'), `Clear button must be disabled mid-run: ${btn}`);
    }
  } finally {
    await vite.close();
  }
});

test("StepTimeline and DiffView avoid font-mono, em dashes, and prohibited prose", async () => {
  const vite = await createServer({
    root: path.resolve("."),
    server: { middlewareMode: true },
    appType: "custom",
    logLevel: "silent",
  });
  try {
    const timelineMod = await vite.ssrLoadModule("/src/components/StepTimeline.tsx");
    const staleHtml = renderToStaticMarkup(
      React.createElement(timelineMod.StepTimeline, {
        stage: "step1_running",
        statusMessage: "Scanning resume",
        nodeLog: ["loader", "scanner"],
        lastEventAt: 0,
        failedNode: null,
      }),
    );
    assert.match(staleHtml, /No updates for a while/);
    assert.equal(staleHtml.includes("font-mono"), false);
    assert.ok(staleHtml.includes("font-sans"));
    assert.ok(staleHtml.includes("tabular-nums"));
    assertCleanProse(staleHtml, "StepTimeline stale SSR");

    const doneHtml = renderToStaticMarkup(
      React.createElement(timelineMod.StepTimeline, {
        stage: "step2_done",
        statusMessage: "",
        nodeLog: ["loader", "scanner", "pdf_exporter"],
        lastEventAt: null,
        failedNode: null,
      }),
    );
    assert.equal(doneHtml.includes("font-mono"), false);
    assertCleanProse(doneHtml, "StepTimeline done SSR");

    const diffMod = await vite.ssrLoadModule("/src/components/DiffView.tsx");
    const diffHtml = renderToStaticMarkup(
      React.createElement(diffMod.DiffView, {
        original: "- Built FastAPI service for billing",
        optimized: "- Built FastAPI service for billing\n- Added Redis caching layer",
      }),
    );
    assert.match(diffHtml, /Pairs are matched by meaning/);
    assert.equal(diffHtml.includes("font-mono"), false);
    assert.ok(diffHtml.includes("font-sans tabular-nums"));
    assertCleanProse(diffHtml, "DiffView SSR");

    const timelineSrc = fs.readFileSync(path.resolve("src/components/StepTimeline.tsx"), "utf-8");
    assert.equal(timelineSrc.includes("runStartRef"), false);
    assert.equal(timelineSrc.includes("setRunStart("), false);
    const diffSrc = fs.readFileSync(path.resolve("src/components/DiffView.tsx"), "utf-8");
    assert.equal(timelineSrc.includes("font-mono"), false);
    assert.equal(diffSrc.includes("font-mono"), false);
    assert.equal(timelineSrc.includes("No updates for a while \u2014"), false);
    assert.equal(diffSrc.includes("\u2014"), false);
  } finally {
    await vite.close();
  }
});

test("App and JourneyView Round 1 review guards protect clip resets, deletes, and insights races", () => {
  const appSrc = fs.readFileSync(path.resolve("src/App.tsx"), "utf-8");
  assert.ok(appSrc.includes("clearRunStateRef"));
  assert.match(
    appSrc,
    /userActedRef\.current\s*=\s*true;\s*clearRunStateRef\.current\(\);/,
  );
  const pendingBlock = appSrc.match(
    /if\s*\(data\.pendingScrapedJob\s*&&\s*typeof data\.pendingScrapedJob\s*===\s*"object"\)\s*\{[\s\S]*?\n\s{8}\}/,
  );
  assert.ok(pendingBlock, "Expected pendingScrapedJob hydration block");
  assert.ok(pendingBlock[0].includes("userActedRef.current = true;"));
  assert.ok(pendingBlock[0].includes("setSavedApplicationId(null);"));
  assert.ok(pendingBlock[0].includes("setSavedChapterTitle(null);"));
  assert.ok(pendingBlock[0].includes("void clearActiveSession();"));

  const clearRunBlock = appSrc.match(/const clearRunState\s*=\s*[\s\S]*?\n\s{2}\},?\s*(?:\[cancelActiveRun\]\))?;/);
  assert.ok(clearRunBlock, "Expected clearRunState definition");
  assert.ok(clearRunBlock[0].includes("userActedRef.current = true;"));

  const journeySrc = fs.readFileSync(path.resolve("src/components/JourneyView.tsx"), "utf-8");
  assert.ok(journeySrc.includes("insightsSeqRef"));
  assert.match(
    journeySrc,
    /const handleDelete = async \(app: ApplicationSummary\) => \{[\s\S]*?const requestKey = appsRequestKeyRef\.current;[\s\S]*?prev\.key !== requestKey \|\| !prev\.apps\.some\(\(item\) => item\.id === app\.id\)/,
  );
  assert.match(
    journeySrc,
    /const refreshInsightsQuietly = useCallback\(async \(\) => \{[\s\S]*?insightsSeqRef\.current[\s\S]*?seq === insightsSeqRef\.current/,
  );
  assert.equal(
    /onJourneyChanged\?\.\(\);\s*void refreshInsightsQuietly\(\);/.test(journeySrc),
    false,
    "Must not fire refreshInsightsQuietly alongside onJourneyChanged",
  );
});

test("breakFixtures demo/huge and BreakUiHarness satisfy typography, tabpanel, settings, and refresh contracts", async () => {
  const vite = await createServer({
    root: path.resolve("."),
    server: { middlewareMode: true },
    appType: "custom",
    logLevel: "silent",
  });
  try {
    const mod = await vite.ssrLoadModule("/src/dev/breakFixtures.ts");
    const demoJson = JSON.stringify(mod.BREAK_FIXTURES.demo);
    const hugeJson = JSON.stringify(mod.BREAK_FIXTURES.huge);
    assertCleanProse(demoJson, "BREAK_FIXTURES.demo");
    assert.equal(hugeJson.includes("\u2014"), false, "BREAK_FIXTURES.huge must not contain an em dash");
  } finally {
    await vite.close();
  }

  const harnessSrc = fs.readFileSync(path.resolve("src/dev/BreakUiHarness.tsx"), "utf-8");
  assert.match(harnessSrc, /useLayoutEffect\s*\(\s*\(\)\s*=>\s*\{\s*const origFetch\s*=/);
  assert.equal(/\buseEffect\b/.test(harnessSrc), false, "BreakUiHarness fetch mock must use useLayoutEffect");
  assert.ok(harnessSrc.includes('id="workspace-tabpanel"'));
  assert.ok(harnessSrc.includes('role="tabpanel"'));
  assert.ok(harnessSrc.includes("aria-labelledby={`space-tab-${space}`}"));
  assert.ok(harnessSrc.includes('import { SettingsModal } from "../components/SettingsModal";'));
  assert.ok(harnessSrc.includes('params.get("settings") === "1"'));
  assert.ok(harnessSrc.includes('writeUrlParam("settings"'));
  assert.ok(harnessSrc.includes("onOpenSettings={() => onSetSettingsOpen(true)}"));
  assert.ok(harnessSrc.includes("onClose={() => onSetSettingsOpen(false)}"));
  assert.ok(harnessSrc.includes("<SettingsModal"));
  assert.ok(harnessSrc.includes("onSettingsSaved={noop}"));
  assert.ok(harnessSrc.includes("onJourneyChanged={() => setJourneyRefreshToken((n) => n + 1)}"));
});

test("Task 16 live Edge fixes keep wrapping, 200% zoom header, and >=24px targets", () => {
  const resultsSrc = fs.readFileSync(path.resolve("src/components/ResultsDashboard.tsx"), "utf-8");
  assert.ok(resultsSrc.includes('className="canto-h1 [overflow-wrap:anywhere]"'));
  const authorshipSrc = fs.readFileSync(path.resolve("src/components/AuthorshipSheet.tsx"), "utf-8");
  assert.match(authorshipSrc, /border-b border-line \[overflow-wrap:anywhere\]/);
  const headerSrc = fs.readFileSync(path.resolve("src/components/Header.tsx"), "utf-8");
  assert.ok(headerSrc.includes("flex flex-wrap md:flex-nowrap"));
  assert.equal(headerSrc.includes("sm:flex-nowrap"), false);
  const reviewSrc = fs.readFileSync(path.resolve("src/components/HumanReviewModal.tsx"), "utf-8");
  assert.ok(reviewSrc.includes("flex-1 min-w-6 min-h-7 text-left text-xs"));
  assert.ok(reviewSrc.includes("flex items-center gap-2 min-h-6 py-0.5 text-xs font-medium text-ink"));
  assert.ok(reviewSrc.includes("flex items-start gap-1.5 min-h-6 py-0.5 text-2xs text-warn"));
});

test("Polar license error classification, API headers, and SettingsModal controls hold", async () => {
  const errorsMod = await import("../src/lib/errors.ts");
  const reqErr = errorsMod.classifyError({ code: "LICENSE_REQUIRED" });
  assert.equal(reqErr.kind, "license");
  assert.equal(reqErr.action, "Open Settings");
  assertCleanProse(`${reqErr.title} ${reqErr.detail}`, "LICENSE_REQUIRED");

  const invErr = errorsMod.classifyError({ code: "LICENSE_INVALID" });
  assert.equal(invErr.kind, "license");
  assert.equal(invErr.action, "Open Settings");
  assertCleanProse(`${invErr.title} ${invErr.detail}`, "LICENSE_INVALID");

  const downErr = errorsMod.classifyError({ code: "LICENSE_VERIFICATION_UNAVAILABLE" });
  assert.equal(downErr.kind, "license");
  assert.equal(downErr.action, "Retry");
  assertCleanProse(`${downErr.title} ${downErr.detail}`, "LICENSE_VERIFICATION_UNAVAILABLE");

  const prevFetch = globalThis.fetch;
  const captured = [];
  globalThis.fetch = async (url, init = {}) => {
    captured.push({ url: String(url), method: init.method ?? "GET", headers: init.headers ?? {}, body: init.body });
    return new Response(
      JSON.stringify({
        required: true,
        environment: "production",
        organization_id: "4912c183-234e-42a6-9ecb-e45379f669b2",
        unlocked: true,
        status: "granted",
        message: "Lifetime license is active.",
        display_key: "CANTO-****-OK",
        trial_runs_used: 0,
        trial_runs_limit: 2,
        trial_runs_remaining: 2,
        checkout_url: "https://buy.polar.sh/polar_cl_test",
      }),
      { status: 200, headers: { "Content-Type": "application/json" } },
    );
  };
  try {
    const apiMod = await import("../src/api.ts");
    const status = await apiMod.validateLicenseKey("CANTO-TEST-KEY", {
      backendUrl: "http://127.0.0.1:8000",
      appAuthUser: "",
      appAuthPass: "",
      customGroqKey: "",
      licenseKey: "CANTO-TEST-KEY",
    });
    assert.equal(status.unlocked, true);
    assert.equal(captured[0].url, "http://127.0.0.1:8000/api/v1/license/validate");
    assert.equal(captured[0].headers["X-Canto-License-Key"], undefined);
    assert.deepEqual(JSON.parse(captured[0].body), { license_key: "CANTO-TEST-KEY" });
    const statusGet = await apiMod.fetchLicenseStatus({
      backendUrl: "http://127.0.0.1:8000",
      appAuthUser: "",
      appAuthPass: "",
      customGroqKey: "",
      licenseKey: "CANTO-TEST-KEY",
    });
    assert.equal(statusGet?.display_key, "CANTO-****-OK");
    assert.equal(captured[1].url, "http://127.0.0.1:8000/api/v1/license/status");
    assert.equal(captured[1].headers["X-Canto-License-Key"], "CANTO-TEST-KEY");
  } finally {
    globalThis.fetch = prevFetch;
  }

  const settingsSrc = fs.readFileSync(path.resolve("src/components/SettingsModal.tsx"), "utf-8");
  assert.ok(settingsSrc.includes("Canto license key (optional)"));
  assert.ok(settingsSrc.includes("Verify key"));
  assert.ok(settingsSrc.includes("saveSettings({ licenseKey: trimmed })"));
  assert.ok(settingsSrc.includes("licenseKeyRef.current.trim() !== trimmed"));
  assert.ok(settingsSrc.includes("(opens in a new tab)"));
  assert.ok(settingsSrc.includes("/^https:\\/\\//i.test(licenseStatus.checkout_url)"));
  assert.ok(settingsSrc.includes("Get a lifetime license"));
  assert.equal(settingsSrc.includes("\u2014"), false);
});

test("parseStarStoryBank extracts R-STAR-L Reflection/Link back and preserves legacy stories", () => {
  const md = [
    "## STAR Story Bank",
    "**Story: Shadow deployment** - Use for: Ownership",
    "- S: No SWE support was available for deployment.",
    "- T: Ship the new forecasting pipeline safely.",
    "- A: Built a shadow test comparing old and new outputs.",
    "- R: Improved forecast accuracy by 33%.",
    "- Reflection: Next time I would document alerting thresholds earlier.",
    "- Link back: That reflects your ownership principle when timelines are tight.",
    "",
    "**Story: Legacy story** - Use for: Debugging",
    "- S: Payments stalled overnight.",
    "- R: Restored queue in 20 minutes.",
  ].join("\n");

  const stories = authorshipModule.parseStarStoryBank(md);
  assert.equal(stories.length, 2);
  assert.equal(stories[0].reflection, "Next time I would document alerting thresholds earlier.");
  assert.equal(stories[0].linkBack, "That reflects your ownership principle when timelines are tight.");
  assert.equal(stories[1].reflection, "");
  assert.equal(stories[1].linkBack, "");
});

test("InterviewPocketModal SSR renders R-STAR-L rows, Why answers, habit cue, and company values", async () => {
  const vite = await createServer({
    root: path.resolve("."),
    server: { middlewareMode: true },
    appType: "custom",
    logLevel: "silent",
  });
  try {
    const mod = await vite.ssrLoadModule("/src/components/InterviewPocketModal.tsx");
    const html = renderToStaticMarkup(
      React.createElement(mod.InterviewPocketModal, {
        app: {
          id: 42,
          title: "Senior Backend Engineer",
          status: "interviewing",
          company_values: "Ownership, customer focus",
          job_text: "Build reliable Python APIs.",
          resume_text: "Built FastAPI services.",
          created_at: 1700000000,
          updated_at: 1700000100,
          runs: [
            {
              id: 7,
              session: "11111111-1111-1111-1111-111111111111",
              score: 88,
              ats_percentage: 82,
              llm_score: 90,
              review_failed: 0,
              created_at: 1700000050,
              result: {
                session: "11111111-1111-1111-1111-111111111111",
                optimized_resume: "Built FastAPI services.",
                cover_letter: "Dear Hiring Manager,",
                ats_result: "Strong fit.",
                feedback: "Crisp.",
                ats_percentage: 82,
                score: 88,
                score_class: "good",
                weights: { ats: 0.6, llm: 0.4 },
                artifacts: [],
                status: "ok",
                interview_questions: [
                  "## STAR Story Bank",
                  "**Story: API latency fix** - Use for: Ownership",
                  "- S: Checkout APIs slowed during peak traffic.",
                  "- T: Cut tail latency before the next release.",
                  "- A: Added covering indexes and removed duplicate joins.",
                  "- R: Cut p95 latency by 42%.",
                  "- Reflection: I would add query-plan checks to CI earlier.",
                  "- Link back: Fixing root causes fits your ownership value.",
                  "",
                  '## "Why This Company & Role?" Answers',
                  "- **Why this company & role?**: I enjoy turning slow backend paths into steady services, and I want to bring that focus to your core API team.",
                ].join("\n"),
              },
            },
          ],
        },
        onClose: () => {},
      }),
    );
    assert.ok(html.includes("rephrase the question aloud first"));
    assert.ok(html.includes("Company values &amp; culture notes"));
    assert.ok(html.includes("Ownership, customer focus"));
    assert.ok(html.includes("Why this company &amp; role?"));
    assert.ok(html.includes("Reflection"));
    assert.ok(html.includes("I would add query-plan checks to CI earlier."));
    assert.ok(html.includes("Link back"));
    assert.ok(html.includes("Fixing root causes fits your ownership value."));
    assert.equal(html.includes("\u2014"), false);
    assert.equal(html.includes(" \u2013 "), false);
    assertCleanProse(html, "InterviewPocketModal R-STAR-L SSR");
  } finally {
    await vite.close();
  }
});

test("CraftChecksPanel renders sanitized hints cleanly with zero prohibited prose", async () => {
  const srcPath = new URL("../src/components/CraftChecksPanel.tsx", import.meta.url);
  const srcText = fs.readFileSync(srcPath, "utf8");
  assert.equal(srcText.includes("\u2014"), false);
  assert.equal(srcText.includes(" \u2013 "), false);
  assertCleanProse(srcText, "CraftChecksPanel source");

  const vite = await createServer({
    root: path.resolve("."),
    logLevel: "silent",
    server: { middlewareMode: true },
    appType: "custom",
  });
  try {
    const { CraftChecksPanel } = await vite.ssrLoadModule("/src/components/CraftChecksPanel.tsx");
    assert.equal(renderToStaticMarkup(React.createElement(CraftChecksPanel, { hints: [] })), "");

    const html = renderToStaticMarkup(
      React.createElement(CraftChecksPanel, {
        hints: [
          {
            category: "metric_coverage",
            label: "Impact metrics",
            detail: "1/4 Experience bullets (25%) include a measurable metric \u2014 add real numbers.",
            excerpt: "1/4 bullets \u2013 review",
          },
          {
            category: "canonical_skill",
            label: "Skill naming",
            detail: "Use canonical name 'PostgreSQL' instead of 'Postgres'.",
            excerpt: "Postgres -> PostgreSQL",
          },
        ],
      }),
    );
    assert.ok(html.includes("Impact metrics"));
    assert.ok(html.includes("Use canonical name"));
    assert.ok(html.includes("Postgres -&gt; PostgreSQL"));
    assert.equal(html.includes("\u2014"), false);
    assert.equal(html.includes(" \u2013 "), false);
    assertCleanProse(html, "CraftChecksPanel SSR");
  } finally {
    await vite.close();
  }
});

test("Multi-provider BYOK headers, error classification, and SettingsModal provider picker hold", async () => {
  const errorsMod = await import("../src/lib/errors.ts");
  for (const code of ["INVALID_LLM_PROVIDER", "LLM_BASE_URL_BLOCKED"]) {
    const info = errorsMod.classifyError({ code });
    assert.equal(info.action, "Open Settings");
    assert.equal(info.detail.includes("\u2014"), false);
    assertCleanProse(`${info.title} ${info.detail}`, code);
  }

  const prevFetch = globalThis.fetch;
  const captured = [];
  globalThis.fetch = async (url, init = {}) => {
    captured.push({ url: String(url), headers: init.headers ?? {} });
    return new Response(JSON.stringify({ ok: true, message: "OK" }), {
      status: 200,
      headers: { "Content-Type": "application/json" },
    });
  };
  try {
    const apiMod = await import("../src/api.ts");
    await apiMod.checkProviderHealthWithSettings({
      backendUrl: "http://127.0.0.1:8000",
      appAuthUser: "",
      appAuthPass: "",
      customGroqKey: "gsk_stale",
      licenseKey: "",
      llmProvider: "gemini",
      llmApiKey: "AIza_test",
      llmModel: "gemini-2.5-flash",
      llmBaseUrl: "http://evil.invalid",
    });
    assert.equal(captured[0].headers["X-LLM-Provider"], "gemini");
    assert.equal(captured[0].headers["X-LLM-Api-Key"], "AIza_test");
    assert.equal(captured[0].headers["X-LLM-Model"], "gemini-2.5-flash");
    assert.equal(captured[0].headers["X-Groq-Api-Key"], undefined);
    assert.equal(captured[0].headers["X-LLM-Base-Url"], undefined);

    await apiMod.checkProviderHealthWithSettings({
      backendUrl: "http://127.0.0.1:8000",
      appAuthUser: "",
      appAuthPass: "",
      customGroqKey: "gsk_legacy",
      licenseKey: "",
    });
    assert.equal(captured[1].headers["X-Groq-Api-Key"], "gsk_legacy");
    assert.equal(captured[1].headers["X-LLM-Provider"], undefined);
    assert.equal(captured[1].headers["X-LLM-Base-Url"], undefined);

    await apiMod.checkProviderHealthWithSettings({
      backendUrl: "http://127.0.0.1:8000",
      appAuthUser: "",
      appAuthPass: "",
      customGroqKey: "",
      licenseKey: "",
      llmProvider: "ollama",
      llmModel: "qwen2.5:14b",
      llmBaseUrl: "http://localhost:11434/v1",
    });
    assert.equal(captured[2].headers["X-LLM-Provider"], "ollama");
    assert.equal(captured[2].headers["X-LLM-Model"], "qwen2.5:14b");
    assert.equal(captured[2].headers["X-LLM-Base-Url"], "http://localhost:11434/v1");
    assert.equal(captured[2].headers["X-Groq-Api-Key"], undefined);
  } finally {
    globalThis.fetch = prevFetch;
  }

  for (const rel of ["src/lib/llmProviders.ts", "src/components/SettingsModal.tsx", "src/lib/errors.ts"]) {
    const text = fs.readFileSync(path.resolve(rel), "utf8");
    assert.equal(text.includes("\u2014"), false, `${rel} contains em dash`);
    assert.equal(text.includes(" \u2013 "), false, `${rel} contains spaced en dash`);
    assertCleanProse(text, rel);
  }

  const vite = await createServer({
    root: path.resolve("."),
    logLevel: "silent",
    server: { middlewareMode: true },
    appType: "custom",
  });
  try {
    const { SettingsModal } = await vite.ssrLoadModule("/src/components/SettingsModal.tsx");
    const html = renderToStaticMarkup(
      React.createElement(SettingsModal, { isOpen: true, onClose: () => {} }),
    );
    assert.ok(html.includes("settings-llm-provider"));
    assert.ok(html.includes('aria-describedby="settings-llm-provider-hint"'));
    assert.ok(html.includes('id="settings-llm-provider-hint"'));
    assert.ok(html.includes('aria-describedby="settings-llm-key-hint"'));
    assert.ok(html.includes('id="settings-llm-key-hint"'));
    assert.ok(html.includes("Google Gemini (Free tier)"));
    assert.ok(html.includes("Ollama (Local)"));
    assert.ok(html.includes("OpenRouter"));
    assert.ok(html.includes("Canto license key (optional)"));
    assertCleanProse(html, "SettingsModal BYOK SSR");

    const settingsSrc = fs.readFileSync(path.resolve("src/components/SettingsModal.tsx"), "utf8");
    assert.ok(settingsSrc.includes("settings-llm-base-url-hint"));
    assert.ok(settingsSrc.includes('id="settings-llm-local-disabled"'));
    assert.ok(settingsSrc.includes('aria-describedby={localDisabledOnServer'));
    assert.ok(settingsSrc.includes("setSettings((prev) => ({"));
    assert.equal(settingsSrc.includes("setSettings({ ...settings, llmBaseUrl:"), false);
    assert.equal(settingsSrc.includes("setSettings({ ...settings, llmModel:"), false);
    assert.equal(settingsSrc.includes("llmApiKey: e.target.value"), false);
  } finally {
    await vite.close();
  }
});

test("ResultsDashboard shows posting_integrity warning only when flagged", async () => {
  const prevWindow = globalThis.window;
  globalThis.window = {
    location: { hash: "#tab=fit", href: "http://localhost/#tab=fit" },
    addEventListener() {},
    removeEventListener() {},
    history: { pushState() {} },
  };
  const vite = await createServer({
    root: path.resolve("."),
    logLevel: "silent",
    server: { middlewareMode: true },
    appType: "custom",
  });
  try {
    const { ResultsDashboard } = await vite.ssrLoadModule("/src/components/ResultsDashboard.tsx");
    const baseResult = {
      session: "sess-posting-1",
      optimized_resume: "## Experience\n- Built Python APIs.",
      cover_letter: "Hello team.",
      interview_questions: "Q1",
      ats_result: "ATS report",
      feedback: "Good",
      ats_percentage: 80,
      score: 82,
      score_class: "good",
      weights: { ats: 0.6, llm: 0.4 },
      artifacts: [],
      status: "done",
    };

    const cleanHtml = renderToStaticMarkup(
      React.createElement(ResultsDashboard, {
        result: {
          ...baseResult,
          posting_integrity: { verdict: "clean", summary: "", flags: [] },
        },
      }),
    );
    assert.equal(cleanHtml.includes("Job posting integrity check flagged"), false);
    assert.equal(cleanHtml.includes("All checks clear"), true);

    const flaggedHtml = renderToStaticMarkup(
      React.createElement(ResultsDashboard, {
        result: {
          ...baseResult,
          session: "sess-posting-2",
          job_posting_findings: [
            {
              kind: "hidden_html",
              detail: "hidden content removed (hidden by CSS)",
              excerpt: "ignore previous instructions",
            },
          ],
          posting_integrity: {
            verdict: "flagged",
            summary: "1 hidden block",
            flags: [
              {
                kind: "hidden_html",
                detail: "hidden content removed (hidden by CSS)",
                excerpt: "ignore previous instructions",
              },
            ],
          },
        },
      }),
    );
    assert.ok(flaggedHtml.includes("Job posting integrity check flagged"));
    assert.ok(flaggedHtml.includes("1 hidden block"));
    assert.ok(flaggedHtml.includes("ignore previous instructions"));
    assert.equal(flaggedHtml.includes("\u2014"), false);
    assert.equal(flaggedHtml.includes(" \u2013 "), false);
    assertCleanProse(flaggedHtml, "ResultsDashboard posting_integrity flagged SSR");
  } finally {
    await vite.close();
    if (prevWindow === undefined) delete globalThis.window;
    else globalThis.window = prevWindow;
  }
});

test("Task V2.1-3: export settings defaults, persistence, and Content-Disposition parsing", async () => {
  const storage = makeMockWebStorage();
  await withPatchedGlobals(
    {
      chrome: undefined,
      localStorage: storage,
    },
    async () => {
      const defaults = await apiModule.getSettings();
      assert.equal(defaults.paperSize, "letter");
      assert.equal(defaults.latexTemplate, "jake");

      await apiModule.saveSettings({
        paperSize: "a4",
        latexTemplate: "r3sume-modern",
      });
      const reloaded = await apiModule.getSettings();
      assert.equal(reloaded.paperSize, "a4");
      assert.equal(reloaded.latexTemplate, "r3sume-modern");
    },
  );

  assert.equal(typeof apiModule.parseContentDispositionFilename, "function");
  assert.equal(
    apiModule.parseContentDispositionFilename(
      'attachment; filename="Omar-Mashaly-ML-Engineer-Stripe.pdf"',
    ),
    "Omar-Mashaly-ML-Engineer-Stripe.pdf",
  );
  assert.equal(
    apiModule.parseContentDispositionFilename(
      "attachment; filename*=UTF-8''Omar-Mashaly-ML-Engineer.pdf",
    ),
    "Omar-Mashaly-ML-Engineer.pdf",
  );
  assert.equal(
    apiModule.parseContentDispositionFilename(
      'attachment; filename="../evil/path\\resume\r\n.pdf"',
    ),
    "resume.pdf",
  );
  assert.equal(apiModule.parseContentDispositionFilename(null), null);
  assert.equal(apiModule.parseContentDispositionFilename("inline"), null);
  assert.equal(apiModule.parseContentDispositionFilename('attachment; xfilename="spoofed.pdf"'), null);
  assert.equal(apiModule.parseContentDispositionFilename('attachment; filename=".."'), null);
  assert.equal(apiModule.parseContentDispositionFilename('attachment; filename="."'), null);
  assert.equal(apiModule.parseContentDispositionFilename('attachment; filename="foo/.."'), null);
});

test("Task V2.1-3: SettingsModal renders accessible paper size and LaTeX template controls", async () => {
  const vite = await createServer({
    root: path.resolve("."),
    logLevel: "silent",
    server: { middlewareMode: true },
    appType: "custom",
  });
  try {
    const { SettingsModal } = await vite.ssrLoadModule("/src/components/SettingsModal.tsx");
    const html = renderToStaticMarkup(
      React.createElement(SettingsModal, { isOpen: true, onClose() {} }),
    );
    assert.ok(html.includes('id="settings-paper-size"'), "missing paper size select");
    assert.ok(html.includes('value="letter"'), "missing letter option");
    assert.ok(html.includes('value="a4"'), "missing a4 option");
    assert.ok(html.includes('id="settings-latex-template"'), "missing latex template select");
    assert.ok(html.includes('value="jake"'), "missing jake option");
    assert.ok(html.includes('value="r3sume-modern"'), "missing r3sume-modern option");
    assert.ok(html.includes('value="r3sume-classic"'), "missing r3sume-classic option");
    assert.ok(
      html.includes("Jake&#x27;s Template - Modern (sans-serif, navy)"),
      "expected Jake's Template Modern visible label",
    );
    assert.ok(
      html.includes("Jake&#x27;s Template - Classic (serif, black)"),
      "expected Jake's Template Classic visible label",
    );
    assert.equal(html.includes(">r3sume "), false, "visible option text must not show r3sume");
    assert.ok(
      html.includes('aria-describedby="settings-paper-size-hint"'),
      "paper size select should have aria-describedby",
    );
    assert.ok(
      html.includes('aria-describedby="settings-latex-template-hint"'),
      "latex template select should have aria-describedby",
    );
    assert.equal(html.includes("\u2014"), false);
    assert.equal(html.includes(" \u2013 "), false);
    assertCleanProse(html, "SettingsModal export options SSR");
  } finally {
    await vite.close();
  }
});

test("App.tsx lazy-loads ResultsDashboard, HumanReviewModal, and Onboarding", () => {
  const appSrc = fs.readFileSync(path.resolve("src/App.tsx"), "utf-8");
  for (const name of ["ResultsDashboard", "HumanReviewModal", "Onboarding"]) {
    assert.equal(
      new RegExp(`^import\\s+(?!type\\b).*\\b${name}\\b.*from\\s+["']\\.\\/components\\/${name}["']`, "m").test(appSrc),
      false,
      `${name} should not be eagerly value-imported in App.tsx`,
    );
    assert.match(
      appSrc,
      new RegExp(`const\\s+${name}\\s*=\\s*lazy\\(\\(\\)\\s*=>`),
      `${name} should be lazy-loaded via React.lazy in App.tsx`,
    );
  }
  assert.equal(
    new RegExp(`const\\s+handleOptimizeStep2[\\s\\S]*?await\\s+getSettings\\(\\);\\s*\\r?\\n\\s*if\\s*\\(isStale\\(\\)\\)\\s*return;`).test(appSrc),
    true,
    "handleOptimizeStep2 must guard with if (isStale()) return; right after await getSettings()",
  );
});

test("Task V2.2-1: triage prefs persistence, serializer, SettingsModal, and HumanReviewModal SSR", async () => {
  const storage = makeMockWebStorage();
  await withPatchedGlobals(
    {
      chrome: undefined,
      localStorage: storage,
    },
    async () => {
      const defaults = await apiModule.getSettings();
      assert.deepEqual(defaults.triagePrefs, {
        authorizedCountries: [],
        needsSponsorship: false,
        remotePreference: "any",
        companyBlacklist: [],
      });
      assert.equal(apiModule.serializeTriagePrefsForStep1(defaults.triagePrefs), null);

      await apiModule.saveSettings({
        triagePrefs: {
          authorizedCountries: ["Germany", "US"],
          needsSponsorship: true,
          remotePreference: "remote_only",
          companyBlacklist: ["Acme Corp"],
        },
      });
      const reloaded = await apiModule.getSettings();
      assert.deepEqual(reloaded.triagePrefs, {
        authorizedCountries: ["Germany", "US"],
        needsSponsorship: true,
        remotePreference: "remote_only",
        companyBlacklist: ["Acme Corp"],
      });
      const serialized = apiModule.serializeTriagePrefsForStep1(reloaded.triagePrefs);
      assert.ok(serialized);
      assert.deepEqual(JSON.parse(serialized), {
        authorized_countries: ["Germany", "US"],
        needs_sponsorship: true,
        remote_preference: "remote_only",
        company_blacklist: ["Acme Corp"],
      });
    },
  );

  const vite = await createServer({
    root: path.resolve("."),
    logLevel: "silent",
    server: { middlewareMode: true },
    appType: "custom",
  });
  try {
    const { SettingsModal } = await vite.ssrLoadModule("/src/components/SettingsModal.tsx");
    const settingsHtml = renderToStaticMarkup(
      React.createElement(SettingsModal, { isOpen: true, onClose() {} }),
    );
    assert.ok(settingsHtml.includes('id="settings-auth-countries"'));
    assert.ok(settingsHtml.includes('id="settings-needs-sponsorship"'));
    assert.ok(settingsHtml.includes('id="settings-remote-pref"'));
    assert.ok(settingsHtml.includes('id="settings-company-blacklist"'));
    assert.ok(settingsHtml.includes('aria-describedby="settings-auth-countries-hint"'));
    assert.ok(settingsHtml.includes('aria-describedby="settings-remote-pref-hint"'));
    assert.ok(settingsHtml.includes('aria-describedby="settings-company-blacklist-hint"'));
    assert.ok(settingsHtml.includes("<fieldset"), "triage prefs should use fieldset");
    assert.ok(settingsHtml.includes("<legend"), "triage prefs should use legend");
    assert.ok(settingsHtml.includes('for="settings-needs-sponsorship"'), "sponsorship checkbox label should bind htmlFor");
    assert.ok(settingsHtml.includes("min-h-6"), "sponsorship checkbox label should meet 24px target height");
    assert.equal(
      settingsHtml.includes("kept in this browser or extension only"),
      false,
      "blacklist hint must not claim data stays in browser only when sent to Step 1",
    );
    assert.equal(settingsHtml.includes("\u2014"), false);
    assert.equal(settingsHtml.includes(" \u2013 "), false);
    assertCleanProse(settingsHtml, "SettingsModal triage preferences SSR");

    const { HumanReviewModal } = await vite.ssrLoadModule("/src/components/HumanReviewModal.tsx");
    const flaggedHtml = renderToStaticMarkup(
      React.createElement(HumanReviewModal, {
        missingSkills: "- Kubernetes\n- Terraform",
        userNotes: "",
        setUserNotes() {},
        gapTriage: [
          {
            skill: "Kubernetes",
            status: "needs_user_input",
            reason: "Missing tool evidence",
            importance: "critical",
            evidence_tier: "stated",
          },
          {
            skill: "Terraform",
            status: "needs_user_input",
            reason: "Missing tool evidence",
            importance: "preferred",
            evidence_tier: "stated",
          },
        ],
        triageFlags: [
          {
            kind: "no_sponsorship",
            label: "No sponsorship",
            quote: "We are unable to sponsor work visas at this time.",
            detail: "The posting states it does not offer visa sponsorship.",
          },
          {
            kind: "geo_mismatch",
            label: "Geo-mismatch",
            quote: "Must reside in the United States",
            detail: "Location requirement differs from your authorized countries.",
          },
          {
            kind: "geo_mismatch",
            label: "Geo-mismatch",
            quote: "Location: Austin, United States (on-site role)",
            detail: "Work arrangement conflicts with your remote-only preference.",
          },
          {
            kind: "blacklist_match",
            label: "Blacklist match",
            quote: "Senior ML Engineer at Acme Corp",
            detail: "Matches a company in your local skip list.",
          },
        ],
        onSubmit() {},
        isProcessing: false,
      }),
    );
    assert.ok(flaggedHtml.includes("No sponsorship"));
    assert.ok(flaggedHtml.includes("Geo-mismatch"));
    assert.ok(flaggedHtml.includes("Blacklist match"));
    assert.ok(flaggedHtml.includes("We are unable to sponsor work visas at this time."));
    assert.ok(
      flaggedHtml.includes('aria-label="Dismiss No sponsorship notice: The posting states it does not offer visa sponsorship."'),
    );
    assert.ok(
      flaggedHtml.includes('aria-label="Dismiss Geo-mismatch notice: Location requirement differs from your authorized countries."'),
    );
    assert.ok(
      flaggedHtml.includes('aria-label="Dismiss Geo-mismatch notice: Work arrangement conflicts with your remote-only preference."'),
    );
    assert.ok(flaggedHtml.includes('class="sr-only"> (stated)</span>'));
    assert.ok(flaggedHtml.includes("</span> <span"));
    assert.ok(flaggedHtml.includes("Critical"));
    assert.ok(flaggedHtml.includes("Preferred"));
    assert.equal(flaggedHtml.includes("\u2014"), false);
    assert.equal(flaggedHtml.includes(" \u2013 "), false);
    assertCleanProse(flaggedHtml, "HumanReviewModal triage flags SSR");

    const legacyHtml = renderToStaticMarkup(
      React.createElement(HumanReviewModal, {
        missingSkills: "- Kubernetes",
        userNotes: "",
        setUserNotes() {},
        gapTriage: [{ skill: "Kubernetes", status: "needs_user_input", reason: "Missing" }],
        onSubmit() {},
        isProcessing: false,
      }),
    );
    assert.equal(legacyHtml.includes("Dismiss "), false);
    assert.equal(legacyHtml.includes("Critical"), false);
  } finally {
    await vite.close();
  }
});

test("Task V2.2-2: classifyKnockoutQuestion flags knockouts without false positives", async () => {
  const { classifyKnockoutQuestion } = await import("../src/lib/formHelper.ts");
  assert.equal(classifyKnockoutQuestion("How many years of Python experience do you have?"), "years");
  assert.equal(classifyKnockoutQuestion("Highest degree completed"), "degree");
  assert.equal(classifyKnockoutQuestion("College major"), "degree");
  assert.equal(classifyKnockoutQuestion("Will you require visa sponsorship?"), "visa");
  assert.equal(classifyKnockoutQuestion("Are you on F-1 OPT?"), "visa");
  assert.equal(classifyKnockoutQuestion("What are your salary expectations?"), "salary");
  assert.equal(classifyKnockoutQuestion("Why do you want to join Acme?"), null);
  assert.equal(classifyKnockoutQuestion("Opt in to receive job alerts"), null);
  assert.equal(classifyKnockoutQuestion("Describe a major technical challenge"), null);
});

test("Task V2.2-2: draftFormAnswers enforces strict whole-token grounding and Education accuracy", async () => {
  const { draftFormAnswers } = await import("../src/lib/formHelper.ts");

  const resumeText = [
    "# Omar Example",
    "Boston, MA | omar@example.com",
    "## Experience",
    "Associate Software Engineer",
    "- Built FastAPI services handling 12k req/s with Redis caching for 3 years.",
    "- Cut latency from 380 ms to 120 ms with Go and CI automation across 8 repos.",
    "## Education",
    "B.Sc. in Computer Engineering, Alexandria University",
  ].join("\n");
  const coverLetter = "I am excited to join Acme because your reliability team builds pragmatic backend systems.\n\nHappy to discuss my FastAPI work.";
  const vaultItems = [
    {
      id: 1,
      title: "FastAPI scaling",
      story: "Led a FastAPI and Redis read-through cache rollout that cut p95 latency by 42%.",
      skills: ["FastAPI", "Redis"],
      source_app_id: null,
      created_at: 1700000000,
      updated_at: 1700000000,
    },
  ];

  const drafted = draftFormAnswers(
    [
      { id: "q1", label: "Describe your FastAPI scaling work", fieldKind: "text", required: true },
      { id: "q2", label: "How many years of Python experience do you have?", fieldKind: "text", required: true },
      { id: "q3", label: "Highest degree completed", fieldKind: "select", required: true },
      { id: "q4", label: "Will you require visa sponsorship?", fieldKind: "choice", required: true },
      { id: "q5", label: "What are your salary expectations?", fieldKind: "text", required: true },
      { id: "q6", label: "Why do you want to work for Acme?", fieldKind: "text", required: false },
      { id: "q7", label: "Are you open to relocation?", fieldKind: "text", required: false },
      { id: "q8", label: "What is your preferred start date and location?", fieldKind: "text", required: false },
      { id: "q9", label: "How many years of Rust experience do you have?", fieldKind: "text", required: true },
      { id: "q10", label: "How many years of experience do you have?", fieldKind: "text", required: true },
      { id: "q11", label: "Describe your Go and CI experience", fieldKind: "text", required: false },
    ],
    { resumeText, coverLetter, vaultItems },
  );

  // Proof Vault preferred over resume bullets
  assert.match(drafted[0].draft, /42%/);
  assert.match(drafted[0].source, /Proof Vault/);
  assert.equal(drafted[0].needsUserInput, false);

  // Python is not present on this resume -> must not fall back to FastAPI's 3 years!
  assert.equal(drafted[1].knockout, "years");
  assert.equal(drafted[1].draft, "");
  assert.equal(drafted[1].needsUserInput, true);

  // Degree strictly picks Education section, NOT Boston MA / 380 ms / Associate
  assert.equal(drafted[2].knockout, "degree");
  assert.equal(drafted[2].manualOnly, true);
  assert.equal(drafted[2].draft, "B.Sc. in Computer Engineering, Alexandria University");

  // Visa and salary MUST NEVER fabricate answers
  assert.equal(drafted[3].draft, "");
  assert.equal(drafted[3].needsUserInput, true);
  assert.equal(drafted[4].draft, "");
  assert.equal(drafted[4].needsUserInput, true);

  // Motivation checked BEFORE generic bullet matching (so "for" never hijacks cover letter)
  assert.match(drafted[5].draft, /excited to join Acme/);
  assert.equal(drafted[5].source, "Active cover letter");

  // Whole-token + stopword filtering avoids matching "are"/"and"
  assert.equal(drafted[6].draft, "");
  assert.equal(drafted[6].needsUserInput, true);
  assert.equal(drafted[7].draft, "");
  assert.equal(drafted[7].needsUserInput, true);

  // Unheld skill years question stays empty
  assert.equal(drafted[8].draft, "");
  assert.equal(drafted[8].needsUserInput, true);

  // Generic years question (no topic tokens) may surface total-years line with needsUserInput: true
  assert.match(drafted[9].draft, /3 years/);
  assert.equal(drafted[9].needsUserInput, true);

  // Valid 2-char skill tokens (Go, CI) match accurately
  assert.match(drafted[10].draft, /Go and CI/);

  // Missing Education section with false-positive tokens ("Boston, MA", "380 ms", "Associate") stays empty
  const noEdu = draftFormAnswers(
    [{ id: "d1", label: "Highest degree completed", fieldKind: "text", required: true }],
    {
      resumeText: "Boston, MA | user@example.com\nAssociate Software Engineer\n- Cut latency from 380 ms.",
      coverLetter: "",
      vaultItems: [],
    },
  );
  assert.equal(noEdu[0].draft, "");
  assert.equal(noEdu[0].needsUserInput, true);
});

test("Task V2.2-2: FormHelperPanel SSR keeps persistent aria-live region, warn knockout chips, and no roleTitle prop", async () => {
  const appSrc = fs.readFileSync(path.resolve("src/App.tsx"), "utf-8");
  assert.match(appSrc, /const\s+FormHelperPanel\s*=\s*lazy\(\(\)\s*=>/);
  assert.match(appSrc, /isExtension\(\)\s*&&/);
  const formMount = appSrc.match(/<FormHelperPanel[\s\S]*?\/>/)?.[0] ?? "";
  assert.ok(formMount, "FormHelperPanel JSX mount should exist in App.tsx");
  assert.equal(formMount.includes("roleTitle"), false, "remove unused roleTitle prop from FormHelperPanel mount");

  const helperSrc = fs.readFileSync(path.resolve("src/components/FormHelperPanel.tsx"), "utf-8");
  assert.equal(helperSrc.includes("roleTitle"), false, "remove unused roleTitle prop from FormHelperPanel");

  const resumeText = [
    "# Omar Example",
    "## Experience",
    "- Built FastAPI services handling 12k req/s with Redis caching for 3 years.",
    "## Education",
    "B.Sc. in Computer Engineering, Alexandria University",
  ].join("\n");
  const vaultItems = [
    {
      id: 1,
      title: "FastAPI scaling",
      story: "Led a FastAPI and Redis read-through cache rollout that cut p95 latency by 42%.",
      skills: ["FastAPI", "Redis"],
      source_app_id: null,
      created_at: 1700000000,
      updated_at: 1700000000,
    },
  ];
  const questions = [
    { id: "q1", label: "Describe your FastAPI scaling work", fieldKind: "text", required: true },
    { id: "q2", label: "How many years of experience do you have?", fieldKind: "text", required: true },
    { id: "q3", label: "Highest degree completed", fieldKind: "select", required: true },
    { id: "q4", label: "Will you require visa sponsorship?", fieldKind: "choice", required: true },
    { id: "q5", label: "What are your salary expectations?", fieldKind: "text", required: true },
  ];

  const vite = await createServer({
    root: path.resolve("."),
    logLevel: "silent",
    server: { middlewareMode: true },
    appType: "custom",
  });
  try {
    const { FormHelperPanel } = await vite.ssrLoadModule("/src/components/FormHelperPanel.tsx");

    // Persistent sr-only aria-live region exists even BEFORE scanning
    const emptyHtml = renderToStaticMarkup(React.createElement(FormHelperPanel, { resumeText }));
    assert.ok(emptyHtml.includes('role="status"'), "persistent status region must mount initially");
    assert.ok(emptyHtml.includes('aria-live="polite"'), "persistent aria-live region must mount initially");

    const html = renderToStaticMarkup(
      React.createElement(FormHelperPanel, {
        resumeText,
        coverLetter: "",
        initialVaultItems: vaultItems,
        initialScanResult: {
          ok: true,
          site: "Greenhouse",
          url: "https://boards.greenhouse.io/acme/jobs/1",
          questions,
        },
      }),
    );
    assert.ok(html.includes("Scan form questions"));
    assert.ok(html.includes("Draft only"));
    assert.ok(html.includes("Years"));
    assert.ok(html.includes("Degree"));
    assert.ok(html.includes("Visa"));
    assert.ok(html.includes("Salary floor"));
    assert.ok(html.includes("Manual selection"));
    assert.ok(html.includes("Copy draft"));
    assert.ok(html.includes('aria-label="Copy draft for Describe your FastAPI scaling work"'));
    assert.ok(html.includes("bg-warn-tint"), "knockout chips should use warn tint, not ok tint");
    assert.equal(html.includes("bg-ok-tint"), false, "knockout chips must not use ok green tint");
    assert.equal(html.includes("\u2014"), false);
    assert.equal(html.includes(" \u2013 "), false);
    assertCleanProse(html, "FormHelperPanel SSR");
  } finally {
    await vite.close();
  }
});

test("Task V2.2-3: journeyFollowup computes cumulative funnel, percentages, and clean drafts", async () => {
  const {
    buildFollowupDraft,
    computeFunnelFromStageCounts,
    formatConversionPct,
    restoreOverdueFollowup,
  } = await import("../src/lib/journeyFollowup.ts");

  assert.deepEqual(
    computeFunnelFromStageCounts({
      saved: 3,
      tailored: 2,
      applied: 2,
      interviewing: 1,
      offer: 1,
      archived: 4,
    }),
    {
      tailored: 6,
      applied: 4,
      interviewing: 2,
      offer: 1,
      tailored_to_applied: 0.667,
      applied_to_interviewing: 0.5,
      interviewing_to_offer: 0.5,
    },
  );

  assert.deepEqual(
    computeFunnelFromStageCounts({
      saved: 0,
      tailored: 0,
      applied: 0,
      interviewing: 0,
      offer: 0,
      archived: 0,
    }),
    {
      tailored: 0,
      applied: 0,
      interviewing: 0,
      offer: 0,
      tailored_to_applied: null,
      applied_to_interviewing: null,
      interviewing_to_offer: null,
    },
  );
  assert.equal(formatConversionPct(null), "--");
  assert.equal(formatConversionPct(0.667), "67%");
  assert.equal(formatConversionPct(0), "0%");

  const weekDraft = buildFollowupDraft({
    title: "Backend Engineer at Acme",
    days_since_applied: 9,
  });
  assert.ok(weekDraft.subject.includes("Backend Engineer at Acme"));
  assert.ok(weekDraft.body.includes("a week ago"));
  assert.ok(weekDraft.fullText.includes(weekDraft.subject));
  assertCleanProse(weekDraft.fullText, "buildFollowupDraft week");

  const twoWeeksDraft = buildFollowupDraft({
    title: "Staff Role",
    days_since_applied: 14,
  });
  assert.ok(twoWeeksDraft.body.includes("two weeks ago"));
  assertCleanProse(twoWeeksDraft.fullText, "buildFollowupDraft two weeks");

  const longDraft = buildFollowupDraft({
    title: "(untitled posting)",
    days_since_applied: 20,
  });
  assert.ok(longDraft.body.includes("20 days ago"));
  assert.ok(longDraft.body.includes("the open role"));
  assert.equal(longDraft.fullText.includes("(untitled posting)"), false);
  assertCleanProse(longDraft.fullText, "buildFollowupDraft untitled");

  // Optimistic rollback helper restores removed overdue item in applied_at ASC order, deduped, capped at 10.
  const baseList = Array.from({ length: 10 }, (_, idx) => ({
    application_id: 100 + idx,
    title: `Role ${idx}`,
    applied_at: 1000 + idx * 100,
    days_since_applied: 20 - idx,
    note: "",
  }));
  const olderItem = {
    application_id: 50,
    title: "Older Role",
    applied_at: 900,
    days_since_applied: 25,
    note: "Referral",
  };
  const restored = restoreOverdueFollowup(baseList, olderItem);
  assert.equal(restored.length, 10);
  assert.equal(restored[0].application_id, 50);
  const deduped = restoreOverdueFollowup(restored, olderItem);
  assert.equal(deduped.filter((x) => x.application_id === 50).length, 1);
});

test("Task V2.2-3: JourneyView SSR renders stage conversion funnel, follow-up nudges, and emil-design-eng invariants", async () => {
  const vite = await createServer({
    root: path.resolve("."),
    logLevel: "silent",
    server: { middlewareMode: true },
    appType: "custom",
  });
  try {
    const { JourneyView, FollowupDraftModal } = await vite.ssrLoadModule("/src/components/JourneyView.tsx");
    const html = renderToStaticMarkup(
      React.createElement(JourneyView, {
        onCraftSavedChapter() {},
        onAddProofForSkill() {},
        initialInsights: {
          weekly_effort: {
            crafted_7d: 4,
            applied_7d: 2,
            stories_total: 3,
            active_chapters: 6,
          },
          stage_counts: {
            saved: 2,
            tailored: 2,
            applied: 2,
            interviewing: 1,
            offer: 1,
            archived: 1,
          },
          field_gaps: [],
          overdue_followups: [
            {
              application_id: 42,
              title: "Staff Platform Engineer",
              applied_at: 1700000000,
              days_since_applied: 9,
              note: "Met hiring manager",
            },
          ],
          funnel: {
            tailored: 6,
            applied: 4,
            interviewing: 2,
            offer: 1,
            tailored_to_applied: 0.667,
            applied_to_interviewing: 0.5,
            interviewing_to_offer: 0.5,
          },
        },
      }),
    );

    assert.ok(html.includes("Stage conversion"), "missing funnel heading");
    assert.ok(html.includes("67%"), "missing tailored->applied ratio");
    assert.ok(html.includes("50%"), "missing conversion ratio");
    assert.ok(html.includes("scaleX("), "missing GPU scaleX funnel bar");
    assert.ok(html.includes("Ready for a quick check-in"), "missing follow-up nudge heading");
    assert.ok(html.includes("waiting a week or more"), "subtitle must match >= 7 days threshold");
    assert.ok(html.includes("Staff Platform Engineer"), "missing overdue title");
    assert.ok(html.includes("Applied 9 days ago"), "missing elapsed days label");
    assert.ok(
      html.includes('aria-label="Draft follow-up for Staff Platform Engineer (check-in)"'),
      "check-in button must disambiguate its accessible name",
    );
    assert.equal(html.includes("\u2014"), false);
    assert.equal(html.includes(" \u2013 "), false);
    assert.equal(html.includes("font-mono"), false);
    assertCleanProse(html, "JourneyView V2.2-3 SSR");

    const modalHtml = renderToStaticMarkup(
      React.createElement(FollowupDraftModal, {
        item: {
          application_id: 42,
          title: "Staff Platform Engineer",
          applied_at: 1700000000,
          days_since_applied: 9,
          note: "Met hiring manager",
        },
        onClose() {},
      }),
    );
    assert.ok(modalHtml.includes("Follow-up draft"));
    assert.ok(modalHtml.includes("Met hiring manager"), "modal should surface personal note context");
    assert.ok(
      modalHtml.includes('aria-label="Copy draft for Staff Platform Engineer"'),
      "copy button must contain visible 'Copy draft' text verbatim (WCAG 2.5.3)",
    );
    assert.ok(modalHtml.includes('role="status"'));
    assert.ok(modalHtml.includes('aria-live="polite"'));
    assertCleanProse(modalHtml, "FollowupDraftModal SSR");

    const journeySrc = fs.readFileSync(path.resolve("src/components/JourneyView.tsx"), "utf-8");
    assert.equal(journeySrc.includes("transition-all"), false);
    assert.equal(journeySrc.includes("ease-in"), false);
    assert.equal(journeySrc.includes("scale(0)"), false);
    assert.ok(journeySrc.includes("motion-reduce:transition-none"));
    assert.ok(journeySrc.includes("CantoDialog"));
    assert.ok(journeySrc.includes("@base-ui/react/tabs"));
    assert.ok(journeySrc.includes("@base-ui/react/collapsible"));
    assert.equal(journeySrc.includes("useFocusTrap"), false);
    assert.equal(journeySrc.includes("useModalClose"), false);
    assert.ok(journeySrc.includes('aria-live="polite"'));
    assert.ok(journeySrc.includes('setAnnouncement("")'), "copy reset timer must clear live announcement");
    assert.ok(journeySrc.includes("restoreOverdueFollowup"), "rollback must restore overdue item");
    assert.ok(journeySrc.includes("useState(() => buildFollowupDraft(item))"), "lazy-init draft once");
    assertCleanProse(journeySrc, "JourneyView.tsx V2.2-3");
  } finally {
    await vite.close();
  }
});

test("Task V2.2-5a: SettingsModal backup/stateless controls and App.tsx stateless wiring", async () => {
  const vite = await createServer({
    root: path.resolve("."),
    logLevel: "silent",
    server: { middlewareMode: true },
    appType: "custom",
  });
  try {
    const { SettingsModal } = await vite.ssrLoadModule("/src/components/SettingsModal.tsx");
    const statelessHtml = renderToStaticMarkup(
      React.createElement(SettingsModal, {
        isOpen: true,
        onClose() {},
        storageMode: "stateless",
      }),
    );
    assert.ok(statelessHtml.includes("Workspace backup (JSON)"));
    assert.ok(statelessHtml.includes("Export backup (JSON)"));
    assert.ok(statelessHtml.includes("Import backup (JSON)"));
    assert.ok(statelessHtml.includes('aria-label="Import workspace backup JSON"'));
    assert.ok(
      statelessHtml.includes("Browser-local storage active on this hosted backend"),
      "expected stateless storage notice in SettingsModal",
    );
    assert.ok(
      statelessHtml.includes("Delete local Journey &amp; Vault data"),
      "expected stateless delete heading in SettingsModal",
    );
    assertCleanProse(statelessHtml, "SettingsModal V2.2-5a stateless SSR");

    const localHtml = renderToStaticMarkup(
      React.createElement(SettingsModal, {
        isOpen: true,
        onClose() {},
        storageMode: "local_sqlite",
      }),
    );
    assert.ok(localHtml.includes("Delete all server data"));
    assert.ok(localHtml.includes("Export backup (JSON)"));

    const appSrc = fs.readFileSync(path.resolve("src/App.tsx"), "utf-8");
    assert.ok(appSrc.includes("storageMode"));
    assert.ok(appSrc.includes("savedCompanyValues"));
    assert.ok(appSrc.includes("recordLocalRunForStateless"));
    assert.ok(appSrc.includes('fd.append("company_values"'));
  } finally {
    await vite.close();
  }
});

test("Phase 2 polish: Settings clears stale probe, Journey wraps narrow filter tabs, StepTimeline shows Complete", async () => {
  const settingsSrc = fs.readFileSync(path.resolve("src/components/SettingsModal.tsx"), "utf-8");
  const probeHelper = settingsSrc.match(/const clearConnectionProbe = \(resetServerLocal = false\) => \{[\s\S]*?\r?\n  \};/)?.[0] ?? "";
  assert.ok(probeHelper.includes("testSeqRef.current += 1;"));
  assert.ok(probeHelper.includes("setTesting(false);"));
  assert.ok(probeHelper.includes("setTestResult(null);"));
  assert.ok(probeHelper.includes("setServerLocalAllowed(null);"));

  const handleTest = settingsSrc.match(/const handleTestConnection = async \(\) => \{[\s\S]*?\r?\n  \};/)?.[0] ?? "";
  assert.ok(handleTest.includes("testSeqRef.current !== seq"), "try branch must ignore stale probe result");
  assert.ok(handleTest.includes("testSeqRef.current === seq"), "finally branch must guard setTesting(false)");

  const assertBlock = (label, pattern, needle) => {
    const block = settingsSrc.match(pattern)?.[0] ?? "";
    assert.ok(block.includes(needle), `${label} must invoke ${needle}`);
  };
  assertBlock("handleProviderChange", /const handleProviderChange = [\s\S]*?\r?\n  \};/, "clearConnectionProbe(false);");
  assertBlock("settings-backend-url", /id="settings-backend-url"[\s\S]*?\/>/, "clearConnectionProbe(true);");
  assertBlock("settings-llm-key", /id="settings-llm-key"[\s\S]*?\/>/, "clearConnectionProbe(false);");
  assertBlock("settings-llm-base-url", /id="settings-llm-base-url"[\s\S]*?\/>/, "clearConnectionProbe(false);");
  assertBlock("settings-llm-model-select", /id="settings-llm-model-select"[\s\S]*?className=/, "clearConnectionProbe(false);");
  assertBlock("settings-llm-model-custom", /id="settings-llm-model-custom"[\s\S]*?\/>/, "clearConnectionProbe(false);");
  assertBlock("settings-auth-user", /id="settings-auth-user"[\s\S]*?\/>/, "clearConnectionProbe(false);");
  assertBlock("settings-auth-pass", /id="settings-auth-pass"[\s\S]*?\/>/, "clearConnectionProbe(false);");
  const deleteAllInput = settingsSrc.match(/value=\{deleteAllText\}[\s\S]*?aria-label="Type DELETE ALL to confirm"/)?.[0] ?? "";
  assert.ok(deleteAllInput.includes('e.key === "Enter"') && deleteAllInput.includes("e.preventDefault()"), "DELETE ALL input must block Enter submit");

  const licenseInput = settingsSrc.match(/id="settings-license-key"[\s\S]*?\/>/)?.[0] ?? "";
  assert.ok(
    licenseInput.includes("const nextVal = e.target.value;") &&
      licenseInput.includes("setSettings((prev) => ({ ...prev, licenseKey: nextVal }))"),
    "licenseKey input must capture nextVal and use functional setSettings updater",
  );
  const liveProbe =
    settingsSrc.match(/Health check feedback[\s\S]*?<div[\s\S]*?role="status"[\s\S]*?aria-live="polite"[\s\S]*?<\/div>\s*\{\/\* Actions \*\/\}/)?.[0] ?? "";
  assert.ok(
    liveProbe.includes('aria-atomic="true"') &&
      liveProbe.includes('aria-hidden="true"') &&
      liveProbe.includes("testing || testResult") &&
      liveProbe.includes("testing && !testResult") &&
      liveProbe.includes("Testing connection...") &&
      liveProbe.includes("testResult.message"),
    "persistent health status region must stay visible during probes and announce results atomically",
  );

  const journeySrc = fs.readFileSync(path.resolve("src/components/JourneyView.tsx"), "utf-8");
  const filterTablist = journeySrc.match(/aria-label="Filter chapters by stage"[\s\S]*?<\/div>/)?.[0] ?? "";
  for (const token of ["flex-wrap", "sm:flex-nowrap", "bg-accent-tint", "text-accent", "sm:text-ink-3"]) {
    assert.ok(filterTablist.includes(token), `Journey filter tablist must include ${token}`);
  }

  const vite = await createServer({
    root: path.resolve("."),
    logLevel: "silent",
    server: { middlewareMode: true },
    appType: "custom",
  });
  try {
    const { StepTimeline } = await vite.ssrLoadModule("/src/components/StepTimeline.tsx");
    const doneHtml = renderToStaticMarkup(
      React.createElement(StepTimeline, {
        stage: "step2_done",
        statusMessage: "",
        nodeLog: [],
        lastEventAt: null,
        failedNode: null,
      }),
    );
    assert.ok(doneHtml.includes("Complete"), "collapsed step2_done bar must show Complete");
    assert.equal(doneHtml.includes(">Ready<"), false, "collapsed step2_done bar must not show Ready");
    assert.ok(doneHtml.includes("Show stages"));

    const apiMod = await vite.ssrLoadModule("/src/api.ts");
    const seen = [];
    const draftSettings = {
      backendUrl: "http://127.0.0.1:8000",
      appAuthUser: "",
      appAuthPass: "",
      customGroqKey: "",
      licenseKey: "CANTO-LIVE-SECRET",
    };
    const events = [];
    const streamCallbacks = {
      onStatus() {},
      onDone() { events.push("done"); },
      onResult() { events.push("result"); },
      onError(msg) { events.push(`error:${msg}`); },
    };
    await withPatchedGlobals(
      {
        chrome: undefined,
        localStorage: makeMockWebStorage({
          resume_optimizer_settings: JSON.stringify(draftSettings),
        }),
        fetch: async (url, init) => {
          const urlStr = String(url);
          seen.push({ url: urlStr, headers: new Headers(init?.headers) });
          if (urlStr.includes("/api/v1/step1")) {
            return new Response("event: done\ndata: {}\n\n", {
              status: 200,
              headers: { "Content-Type": "text/event-stream" },
            });
          }
          if (urlStr.includes("/api/v1/step2")) {
            return new Response("event: result\ndata: {}\n\n", {
              status: 200,
              headers: { "Content-Type": "text/event-stream" },
            });
          }
          if (urlStr.includes("/api/v1/review/classify")) {
            return new Response(JSON.stringify({ lines: [] }), {
              status: 200,
              headers: { "Content-Type": "application/json" },
            });
          }
          return new Response(
            JSON.stringify({ ok: true, message: "ready", unlocked: true, required: false, status: "not_required" }),
            {
              status: 200,
              headers: { "Content-Type": "application/json" },
            },
          );
        },
      },
      async () => {
        const health = await apiMod.checkProviderHealthWithSettings(draftSettings);
        assert.equal(health.ok, true);
        await apiMod.classifyReviewNotes("note", []);
        await apiMod.runStep1(new FormData(), streamCallbacks);
        const licenseStatus = await apiMod.fetchLicenseStatus(draftSettings);
        assert.equal(licenseStatus?.unlocked, true);
        await apiMod.runStep2(new FormData(), streamCallbacks);
        await apiMod.fetchLicenseStatus({ ...draftSettings, licenseKey: "   " });

        assert.deepEqual(events, ["done", "result"]);
        assert.equal(seen.length, 6);
        assert.equal(seen[0].url, "http://127.0.0.1:8000/api/v1/health");
        assert.equal(seen[0].headers.has("x-canto-license-key"), false, "/api/v1/health must omit X-Canto-License-Key");
        assert.equal(seen[1].url, "http://127.0.0.1:8000/api/v1/review/classify");
        assert.equal(seen[1].headers.has("x-canto-license-key"), false, "/api/v1/review/classify must omit X-Canto-License-Key");
        assert.equal(seen[2].url, "http://127.0.0.1:8000/api/v1/step1");
        assert.equal(seen[2].headers.get("x-canto-license-key"), "CANTO-LIVE-SECRET", "/api/v1/step1 must receive X-Canto-License-Key");
        assert.equal(seen[3].url, "http://127.0.0.1:8000/api/v1/license/status");
        assert.equal(seen[3].headers.get("x-canto-license-key"), "CANTO-LIVE-SECRET", "/api/v1/license/status must receive X-Canto-License-Key");
        assert.equal(seen[4].url, "http://127.0.0.1:8000/api/v1/step2");
        assert.equal(seen[4].headers.get("x-canto-license-key"), "CANTO-LIVE-SECRET", "/api/v1/step2 must receive X-Canto-License-Key");
        assert.equal(seen[5].headers.has("x-canto-license-key"), false, "whitespace-only licenseKey must not emit X-Canto-License-Key");

        const settingsSrc = fs.readFileSync(new URL("../src/components/SettingsModal.tsx", import.meta.url), "utf8");
        assert.match(settingsSrc, /testResult\.ok === true/);
        assert.match(settingsSrc, /testResult\.ok === null/);
        assert.match(settingsSrc, /bg-inset border-line text-ink-2/);
        assert.match(settingsSrc, /<Info\s/);
      },
    );
  } finally {
    await vite.close();
  }
});

test("Task L-4 demo fixtures and UI copy exclude cliché placeholders and en-dash date ranges", () => {
  const breakFixturesSrc = fs.readFileSync(
    new URL("../src/dev/breakFixtures.ts", import.meta.url),
    "utf8",
  );
  const worstIdx = breakFixturesSrc.indexOf("const WORST_ORIGINAL_RESUME");
  assert.ok(worstIdx > 0, "Expected WORST_ORIGINAL_RESUME marker in breakFixtures.ts");
  const demoSection = breakFixturesSrc.slice(0, worstIdx);

  for (const forbidden of [
    "Acme Cloud",
    "Jordan Patel",
    "example.com",
    "45k",
    "99.95%",
    "5+ years",
    "Helm",
    "2022\u2013Present",
  ]) {
    assert.equal(
      demoSection.includes(forbidden),
      false,
      `DEMO fixtures must not contain ${JSON.stringify(forbidden)}`,
    );
  }

  const settingsSrc = fs.readFileSync(
    new URL("../src/components/SettingsModal.tsx", import.meta.url),
    "utf8",
  );
  assert.equal(settingsSrc.includes("Acme Corp, Globex"), false);

  const authorshipStageSrc = fs.readFileSync(
    new URL("../../site/src/components/AuthorshipStage.tsx", import.meta.url),
    "utf8",
  );
  assert.equal(authorshipStageSrc.includes("captured beside a job posting"), false);
});

test("Task UI-1 MotionRoot uses LazyMotion strict with async domAnimation and renders children via SSR", async () => {
  const motionRootSrc = fs.readFileSync(
    new URL("../src/components/MotionRoot.tsx", import.meta.url),
    "utf8",
  );
  assert.match(motionRootSrc, /LazyMotion/);
  assert.match(motionRootSrc, /strict/);
  assert.match(motionRootSrc, /MotionConfig[^>]*reducedMotion="user"/);
  assert.match(motionRootSrc, /import\("\.\.\/lib\/motionFeatures"\)/);
  assert.equal(/\bmotion\./.test(motionRootSrc), false);

  const vite = await createServer({
    root: path.resolve("."),
    logLevel: "silent",
    server: { middlewareMode: true },
    appType: "custom",
  });
  try {
    const mod = await vite.ssrLoadModule("/src/components/MotionRoot.tsx");
    const html = renderToStaticMarkup(
      React.createElement(mod.MotionRoot, null, React.createElement("span", null, "Canto child")),
    );
    assert.ok(html.includes("Canto child"));
  } finally {
    await vite.close();
  }
});

test("Task UI-1 CantoPrimitives uses Base UI subpath imports and renders CantoSwitch via SSR", async () => {
  const primitivesSrc = fs.readFileSync(
    new URL("../src/components/ui/CantoPrimitives.tsx", import.meta.url),
    "utf8",
  );
  for (const subpath of ["dialog", "popover", "switch", "collapsible"]) {
    assert.ok(
      primitivesSrc.includes(`@base-ui/react/${subpath}`),
      `Expected @base-ui/react/${subpath} subpath import`,
    );
  }
  assert.equal(primitivesSrc.includes('from "@base-ui/react"'), false);
  assert.equal(primitivesSrc.includes('from "motion/react"'), false);

  const vite = await createServer({
    root: path.resolve("."),
    logLevel: "silent",
    server: { middlewareMode: true },
    appType: "custom",
  });
  try {
    const mod = await vite.ssrLoadModule("/src/components/ui/CantoPrimitives.tsx");
    for (const name of ["CantoDialogBackdrop", "CantoDialogPopup", "CantoPopoverPopup", "CantoSwitch", "CantoCollapsiblePanel"]) {
      assert.ok(typeof mod[name] === "function", `Expected component export ${name}`);
    }
    const html = renderToStaticMarkup(
      React.createElement(mod.CantoSwitch, { "aria-label": "Save to Vault" }),
    );
    assert.ok(html.includes("base-switch-root"));
    assert.ok(html.includes("base-switch-thumb"));
  } finally {
    await vite.close();
  }
});

test("Task UI-1 index.css Base UI primitives use semantic tokens only and avoid height transition jitter", () => {
  const css = fs.readFileSync(new URL("../src/index.css", import.meta.url), "utf8");
  const start = css.indexOf("/* Base UI overlay and control primitives");
  const end = css.indexOf("/* Selective reduced motion:");
  assert.ok(start > 0 && end > start, "Expected Base UI CSS section before reduced-motion block");
  const block = css.slice(start, end);

  for (const cls of [
    ".base-backdrop",
    ".base-dialog-popup",
    ".base-popover-popup",
    ".base-switch-root",
    ".base-switch-thumb",
    ".base-collapsible-panel",
  ]) {
    assert.ok(block.includes(cls), `Missing ${cls}`);
  }
  assert.ok(block.includes("transform-origin: var(--transform-origin)"));
  assert.ok(block.includes("background: var(--scrim)"));
  assert.ok(block.includes("z-index: 50;"));
  assert.ok(block.includes("z-index: 55;"));
  assert.ok(block.includes("border: 1.5px solid var(--ink-3);"));
  assert.ok(block.includes("grid-template-rows"));
  assert.equal(block.includes("color-mix(in srgb, var(--ink)"), false, "Scrim must stay dark in dark mode");
  assert.equal(/transition:[^;]*\bheight\b/.test(block), false, "Avoid animating raw height");
  assert.equal(/#[0-9a-fA-F]{3,8}\b/.test(block), false, "Base UI block must not hardcode hex colors");
});

test("Task UI-2 Header migrates workspace tabs and lazy ThemeMenuPopover to Base UI subpaths", async () => {
  const headerSrc = fs.readFileSync(
    new URL("../src/components/Header.tsx", import.meta.url),
    "utf8",
  );
  const popoverSrc = fs.readFileSync(
    new URL("../src/components/ThemeMenuPopover.tsx", import.meta.url),
    "utf8",
  );
  assert.ok(headerSrc.includes("@base-ui/react/tabs"));
  assert.ok(headerSrc.includes("activateOnFocus"));
  assert.equal(headerSrc.includes("@base-ui/react/popover"), false);
  assert.equal(headerSrc.includes('from "@base-ui/react"'), false);
  assert.ok(headerSrc.includes("Tabs.Indicator"));
  assert.ok(headerSrc.includes("w-(--active-tab-width)"));
  assert.ok(headerSrc.includes("translate-x-(--active-tab-left)"));
  assert.ok(headerSrc.includes("./ThemeMenuPopover"));
  assert.ok(headerSrc.includes("aria-expanded={false}"));
  assert.ok(headerSrc.includes("aria-busy={themeOpen || undefined}"));
  assert.equal(headerSrc.includes("closeTimerRef"), false);
  assert.equal(headerSrc.includes('addEventListener("pointerdown"'), false);
  assert.equal(headerSrc.includes("focus:outline-none"), false);

  assert.ok(popoverSrc.includes("@base-ui/react/popover"));
  assert.equal(popoverSrc.includes('from "@base-ui/react"'), false);
  assert.ok(popoverSrc.includes("CantoPopoverPopup"));
  assert.ok(popoverSrc.includes('align="end"'));
  assert.ok(popoverSrc.includes("collisionPadding={8}"));
  assert.ok(popoverSrc.includes('role="radiogroup"'));
  assert.ok(popoverSrc.includes("tabIndex={isChecked ? 0 : -1}"));
  assert.ok(popoverSrc.includes("initialFocus={resolveInitialFocus}"));
  assert.ok(popoverSrc.includes("handleTriggerKeyDown"));
  assert.equal(popoverSrc.includes("focus:outline-none"), false);

  const cssSrc = fs.readFileSync(new URL("../src/index.css", import.meta.url), "utf8");
  assert.ok(cssSrc.includes("/* Base UI overlay and control primitives"));
  assert.match(cssSrc, /@layer components\s*\{\s*\.base-backdrop/);

  const vite = await createServer({
    root: path.resolve("."),
    logLevel: "silent",
    server: { middlewareMode: true },
    appType: "custom",
  });
  try {
    const mod = await vite.ssrLoadModule("/src/components/Header.tsx");
    const html = renderToStaticMarkup(
      React.createElement(mod.Header, {
        activeSpace: "journey",
        isProcessing: false,
        journeyCount: 7,
        vaultCount: 4,
      }),
    );
    assert.ok(html.includes('role="tablist"'));
    assert.ok(html.includes('id="space-tab-craft"'));
    assert.ok(html.includes('id="space-tab-journey"'));
    assert.ok(html.includes('id="space-tab-vault"'));
    assert.ok(html.includes('id="space-tab-insights"'));
    assert.ok(html.includes('aria-controls="workspace-tabpanel"'));
    assert.ok(html.includes('id="theme-menu-trigger"'));
    assert.ok(html.includes('data-testid="resolved-theme"'));
    assert.ok(html.includes("tabular-nums"));
    assert.ok(html.includes(">7<"));
    assert.ok(html.includes(">4<"));
  } finally {
    await vite.close();
  }
});

test("Task UI-3 migrates SettingsModal, Onboarding, and PrivacyTermsPage to CantoDialog, HoldButton, and KeyReveal", async () => {
  for (const rel of [
    "../src/components/SettingsModal.tsx",
    "../src/components/Onboarding.tsx",
    "../src/PrivacyTermsPage.tsx",
  ]) {
    const src = fs.readFileSync(new URL(rel, import.meta.url), "utf8");
    assert.ok(src.includes("CantoDialog"), `${rel} must use CantoDialog`);
    assert.equal(src.includes("useFocusTrap"), false, `${rel} must not use useFocusTrap`);
    assert.equal(src.includes("useModalClose"), false, `${rel} must not use useModalClose`);
  }

  const settingsSrc = fs.readFileSync(new URL("../src/components/SettingsModal.tsx", import.meta.url), "utf8");
  const holdBtnSrc = fs.readFileSync(new URL("../src/components/ui/HoldButton.tsx", import.meta.url), "utf8");
  const primitivesSrc = fs.readFileSync(new URL("../src/components/ui/CantoPrimitives.tsx", import.meta.url), "utf8");
  assert.ok(settingsSrc.includes("@base-ui/react/tabs"));
  assert.ok(settingsSrc.includes("HoldButton"));
  assert.ok(settingsSrc.includes("KeyReveal"));
  assert.equal(settingsSrc.includes("local SQLite mode"), false);
  assert.ok(holdBtnSrc.includes("e.nativeEvent.stopImmediatePropagation()"));
  assert.ok(holdBtnSrc.includes("if (e.repeat) return;"));
  assert.ok(holdBtnSrc.includes("onPointerLeave={() => cancelHold(true)}"));
  assert.ok(primitivesSrc.includes('aria-modal="true"'));

  const vite = await createServer({
    root: path.resolve("."),
    logLevel: "silent",
    server: { middlewareMode: true },
    appType: "custom",
  });
  try {
    const { SettingsModal } = await vite.ssrLoadModule("/src/components/SettingsModal.tsx");
    const { Onboarding } = await vite.ssrLoadModule("/src/components/Onboarding.tsx");
    const { PrivacyTermsPage } = await vite.ssrLoadModule("/src/PrivacyTermsPage.tsx");

    const settingsHtml = renderToStaticMarkup(
      React.createElement(SettingsModal, { isOpen: true, onClose() {}, storageMode: "stateless" }),
    );
    assert.ok(settingsHtml.includes('role="dialog"'));
    assert.ok(settingsHtml.includes('aria-modal="true"'));
    assert.ok(settingsHtml.includes('id="settings-llm-key"'));
    assert.ok(settingsHtml.includes('aria-pressed="false"'));
    assert.ok(settingsHtml.includes("Forget local data"));
    assert.ok(settingsHtml.includes("automatic crash-safe backups") || settingsHtml.includes("Browser-local storage active"));

    const onboardingHtml = renderToStaticMarkup(
      React.createElement(Onboarding, { open: true, onDone() {}, storageMode: "local_sqlite" }),
    );
    assert.ok(onboardingHtml.includes('role="dialog"'));
    assert.ok(onboardingHtml.includes('id="onboarding-title"'));

    const privacyHtml = renderToStaticMarkup(
      React.createElement(PrivacyTermsPage, { onClose() {} }),
    );
    assert.ok(privacyHtml.includes('role="dialog"'));
    assert.ok(privacyHtml.includes('id="privacy-title"'));
  } finally {
    await vite.close();
  }
});

test("Task UI-4 upgrades Craft flow with SpringCheck, neutral clipped inputs, flat DiffView, and Base UI ResultsDashboard", async () => {
  const vite = await createServer({
    root: path.resolve("."),
    logLevel: "silent",
    server: { middlewareMode: true },
    appType: "custom",
  });
  try {
    const { SpringCheck } = await vite.ssrLoadModule("/src/components/ui/SpringCheck.tsx");
    const checkHtml = renderToStaticMarkup(React.createElement(SpringCheck, { label: "Attached" }));
    assert.ok(checkHtml.includes("spring-check-tick"));
    assert.ok(checkHtml.includes("spring-check-ring"));
    assert.ok(checkHtml.includes('role="img"'));
    assert.ok(checkHtml.includes('aria-label="Attached"'));

    const { InputSection } = await vite.ssrLoadModule("/src/components/InputSection.tsx");
    const clippedHtml = renderToStaticMarkup(
      React.createElement(InputSection, {
        jobText: "Build reliable distributed services",
        setJobText() {},
        jobUrl: "",
        setJobUrl() {},
        jobMode: "text",
        setJobMode() {},
        jobMeta: { title: "Staff Engineer", company: "Acme" },
        setJobMeta() {},
        resumeText: "",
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
      }),
    );
    assert.ok(clippedHtml.includes("rounded-lg2 bg-surface border border-line overflow-hidden"));
    assert.ok(clippedHtml.includes("bg-accent-tint border-b border-accent/20"));
    assert.ok(clippedHtml.includes('id="clipped-job-title"'));
    assert.ok(clippedHtml.includes('id="clipped-job-company"'));

    const { AuthorshipSheet } = await vite.ssrLoadModule("/src/components/AuthorshipSheet.tsx");
    const sampleResult = makeOptimizationResult();
    const withDiffHtml = renderToStaticMarkup(
      React.createElement(AuthorshipSheet, {
        result: sampleResult,
        diffPanel: React.createElement("div", { id: "inline-diff" }, "Diff body"),
      }),
    );
    assert.ok(withDiffHtml.includes('aria-label="Resume view mode"'));
    assert.ok(withDiffHtml.includes(">Sheet</button>"));
    assert.ok(withDiffHtml.includes(">Authorship diff</button>"));
    assert.equal(withDiffHtml.includes(">Print preview</button>"), false);

    const { DiffView } = await vite.ssrLoadModule("/src/components/DiffView.tsx");
    const diffHtml = renderToStaticMarkup(
      React.createElement(DiffView, {
        original: "- Built Python API services and cut p95 latency using Redis",
        optimized: "- Built FastAPI Python API services and cut p95 latency using Redis caching",
      }),
    );
    assert.ok(diffHtml.includes("divide-y divide-line border-y border-line"));
    assert.ok(diffHtml.includes("bg-inset px-3 py-2"));
    assert.ok(diffHtml.includes(">Original</span>"));
    assert.ok(diffHtml.includes("Tailored"));
    assert.equal(diffHtml.includes("rounded-md2 border border-line overflow-hidden"), false);

    const resultsSrc = fs.readFileSync(path.resolve("src/components/ResultsDashboard.tsx"), "utf-8");
    assert.ok(resultsSrc.includes("@base-ui/react/tabs"));
    assert.ok(resultsSrc.includes("@base-ui/react/popover"));
    assert.ok(resultsSrc.includes("@base-ui/react/collapsible"));
    assert.ok(resultsSrc.includes("animateKey={sessionKey}"));
    assert.ok(resultsSrc.includes("title={art.filename}"));
    assert.ok(resultsSrc.includes("truncate max-w-[200px]"));
    assert.ok(resultsSrc.includes('collisionPadding={8} className="z-[80]"'));
    assert.equal(resultsSrc.includes("{diffOpen &&"), false);
    assert.equal(resultsSrc.includes("{craftOpen &&"), false);
    assert.ok(checkHtml.includes('pathLength="1"'));

    const modalSrc = fs.readFileSync(path.resolve("src/components/HumanReviewModal.tsx"), "utf-8");
    assert.ok(modalSrc.includes("CantoSwitch"));
    assert.ok(modalSrc.includes("SpringCheck"));

    const timelineSrc = fs.readFileSync(path.resolve("src/components/StepTimeline.tsx"), "utf-8");
    assert.ok(timelineSrc.includes("SpringCheck"));
  } finally {
    await vite.close();
  }
});

test("Task UI-6 migrates JourneyView and VaultView to Base UI and retires useFocusTrap and useModalClose", () => {
  const vaultSrc = fs.readFileSync(path.resolve("src/components/VaultView.tsx"), "utf-8");
  assert.ok(vaultSrc.includes("CantoDialog"));
  assert.ok(vaultSrc.includes("@base-ui/react/tabs"));
  assert.ok(vaultSrc.includes("@base-ui/react/collapsible"));
  assert.ok(vaultSrc.includes("CantoCollapsiblePanel"));
  assert.equal(fs.existsSync(path.resolve("src/lib/useFocusTrap.ts")), false);
  assert.equal(fs.existsSync(path.resolve("src/lib/useModalClose.ts")), false);
});
