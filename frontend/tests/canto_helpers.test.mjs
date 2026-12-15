import test from "node:test";
import assert from "node:assert/strict";
import fs from "node:fs";
import path from "node:path";
import React from "react";
import { renderToStaticMarkup } from "react-dom/server";
import { createServer } from "vite";

import {
  buildBulletAnnotationMap,
  explainWhySharper,
  extractRoleTitle,
  lookupBulletAnnotation,
  normalizeBulletKey,
  parseResumeBlocks,
} from "../src/lib/authorship.ts";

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
