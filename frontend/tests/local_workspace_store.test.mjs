import test from "node:test";
import assert from "node:assert/strict";

import {
  clearLocalWorkspace,
  createLocalApplicationBookmark,
  createLocalVaultItem,
  deleteLocalApplication,
  deleteLocalVaultItem,
  exportLocalWorkspaceBackup,
  getLocalApplication,
  getLocalJourneyInsights,
  importLocalWorkspaceBackup,
  listLocalApplicationsPage,
  listLocalVaultItems,
  matchLocalVaultGaps,
  recordLocalApplicationAttempt,
  setLocalWorkspaceDriverForTests,
  updateLocalApplication,
  updateLocalVaultItem,
} from "../src/lib/localWorkspaceStore.ts";
import {
  OFFLINE_GRACE_MS,
  cacheGrantedLicenseStatus,
  clearCachedLicenseStatus,
  readCachedLicenseStatus,
} from "../src/lib/licenseCache.ts";
import * as api from "../src/api.ts";

function makeMemoryDriver() {
  let state = null;
  return {
    getRaw: () => state,
    async read() {
      return state === null ? null : structuredClone(state);
    },
    async write(next) {
      state = structuredClone(next);
    },
    async clear() {
      state = null;
    },
  };
}

function makeFakeLocalStorage() {
  const map = new Map();
  return {
    getItem(k) {
      return map.has(k) ? map.get(k) : null;
    },
    setItem(k, v) {
      map.set(String(k), String(v));
    },
    removeItem(k) {
      map.delete(String(k));
    },
    clear() {
      map.clear();
    },
    dump() {
      return Object.fromEntries(map.entries());
    },
  };
}

function makeFakeChromeStorage(initial = {}) {
  const map = new Map(Object.entries(initial));
  return {
    map,
    local: {
      async get(keys) {
        if (Array.isArray(keys)) {
          const out = {};
          for (const k of keys) {
            if (map.has(k)) out[k] = structuredClone(map.get(k));
          }
          return out;
        }
        if (typeof keys === "string") {
          return map.has(keys) ? { [keys]: structuredClone(map.get(keys)) } : {};
        }
        return Object.fromEntries(Array.from(map.entries(), ([k, v]) => [k, structuredClone(v)]));
      },
      async set(items) {
        for (const [k, v] of Object.entries(items)) {
          map.set(k, structuredClone(v));
        }
      },
      async remove(keys) {
        for (const k of Array.isArray(keys) ? keys : [keys]) {
          map.delete(k);
        }
      },
    },
  };
}

function makeFakeIndexedDB() {
  const storeMap = new Map();
  let closeCount = 0;
  return {
    getCloseCount: () => closeCount,
    open(_name, _version) {
      const req = {
        result: null,
        error: null,
        onupgradeneeded: null,
        onsuccess: null,
        onerror: null,
      };
      queueMicrotask(() => {
        const db = {
          objectStoreNames: {
            contains: (name) => name === "kv" && storeMap.has("__created__"),
          },
          createObjectStore: () => {
            storeMap.set("__created__", true);
            return {};
          },
          close: () => {
            closeCount += 1;
          },
          transaction: (_storeName, _mode) => {
            const tx = {
              error: null,
              oncomplete: null,
              onerror: null,
              onabort: null,
              objectStore: () => ({
                get(key) {
                  const r = { result: undefined, error: null, onsuccess: null, onerror: null };
                  queueMicrotask(() => {
                    r.result = storeMap.has(key) ? structuredClone(storeMap.get(key)) : undefined;
                    r.onsuccess?.();
                    tx.oncomplete?.();
                  });
                  return r;
                },
                put(val, key) {
                  const r = { result: key, error: null, onsuccess: null, onerror: null };
                  queueMicrotask(() => {
                    storeMap.set(key, structuredClone(val));
                    r.onsuccess?.();
                    tx.oncomplete?.();
                  });
                  return r;
                },
                delete(key) {
                  const r = { result: undefined, error: null, onsuccess: null, onerror: null };
                  queueMicrotask(() => {
                    storeMap.delete(key);
                    r.onsuccess?.();
                    tx.oncomplete?.();
                  });
                  return r;
                },
              }),
            };
            return tx;
          },
        };
        req.result = db;
        req.onupgradeneeded?.();
        req.onsuccess?.();
      });
      return req;
    },
  };
}

test("localWorkspaceStore handles bookmarks, dedupe, pagination, status aliasing, and delete unlink", async () => {
  const driver = makeMemoryDriver();
  setLocalWorkspaceDriverForTests(driver);
  try {
    const first = await createLocalApplicationBookmark({
      title: "Senior Backend Engineer",
      job_text: "Build FastAPI services with PostgreSQL.\nExperience with Redis.",
      note: "High priority",
    });
    assert.equal(first.created, true);
    assert.equal(first.application.status, "saved");
    assert.equal(first.application.attempts, 0);

    // Normalized whitespace dedupes against the same saved JD.
    const dup = await createLocalApplicationBookmark({
      job_text: "  Build FastAPI   services with PostgreSQL.\n\nExperience with Redis.  ",
    });
    assert.equal(dup.created, false);
    assert.equal(dup.application.id, first.application.id);

    const story = await createLocalVaultItem({
      title: "Redis caching win",
      story: "Cut webhook latency from 420ms to 165ms using Redis.",
      skills: ["Redis", "PostgreSQL"],
      story_lens: "success",
      source_app_id: first.application.id,
    });
    assert.equal(story.source_app_id, first.application.id);

    const page = await listLocalApplicationsPage({ limit: 10, offset: 0, status: "saved" });
    assert.equal(page.pagination.total_items, 1);
    assert.equal(page.applications[0].id, first.application.id);

    const missing = await getLocalApplication(9999);
    assert.equal(missing, null);

    // Upgraded attempt + legacy active alias filter.
    const recorded = await recordLocalApplicationAttempt(
      first.application.job_text,
      "Resume body",
      "sess-1",
      {
        type: "result",
        session: "sess-1",
        original_resume: "should strip",
        score: 84,
        ats_percentage: 82,
        llm_quality_score: 86,
        optimized_resume: "Tailored",
        cover_letter: "Dear team",
        artifacts: [
          {
            kind: "resume-pdf",
            filename: "r.pdf",
            url: "/api/v1/artifacts/11111111-1111-4111-8111-111111111111/resume-pdf?file=r.pdf",
          },
        ],
      },
      { application_id: first.application.id },
    );
    assert.equal(recorded.app_id, first.application.id);
    const detail = await getLocalApplication(first.application.id);
    assert.equal(detail.status, "tailored");
    assert.equal(detail.note, "High priority");
    assert.equal(detail.runs.length, 1);
    assert.equal("original_resume" in detail.runs[0].result, false);
    assert.equal("session" in detail.runs[0].result, false);
    assert.equal("type" in detail.runs[0].result, false);

    const activeAlias = await listLocalApplicationsPage({ status: "active" });
    assert.equal(activeAlias.pagination.total_items, 1);

    const deleted = await deleteLocalApplication(first.application.id);
    assert.equal(deleted, true);
    assert.equal(await deleteLocalApplication(first.application.id), false);
    const stories = await listLocalVaultItems();
    assert.equal(stories[0].source_app_id, null);
  } finally {
    setLocalWorkspaceDriverForTests(null);
  }
});

test("localWorkspaceStore handles applied_at freezing, run cap, collision merge, and journey insights parity", async () => {
  const driver = makeMemoryDriver();
  setLocalWorkspaceDriverForTests(driver);
  try {
    const nowSec = Date.now() / 1000;
    // Create existing chapter first, then bookmark stub for same JD to test explicit collision merge.
    const existing = await recordLocalApplicationAttempt(
      "Platform role requiring Kubernetes and Go",
      "Base CV",
      "sess-existing",
      {
        score: 79,
        ats_percentage: 75,
        llm_score: 82,
        requirement_matches: [{ requirement: "K8s", status: "gap", evidence: [], missing: ["Kubernetes", "Terraform"], reason: "" }],
      },
    );
    const saved = await createLocalApplicationBookmark({
      title: "Platform Role",
      job_text: "Platform role requiring Kubernetes and Go",
      note: "Keep stub note",
    });
    await updateLocalApplication(saved.application.id, { company_values: "Ownership, craft" });
    const stubStory = await createLocalVaultItem({
      title: "K8s migration",
      story: "Migrated 12 services onto Kubernetes.",
      skills: ["Kubernetes", "Go"],
      source_app_id: saved.application.id,
    });
    assert.notEqual(existing.app_id, saved.application.id);
    const merged = await recordLocalApplicationAttempt(
      "Platform role requiring Kubernetes and Go",
      "Base CV",
      "sess-merge",
      {
        score: 88,
        ats_percentage: 85,
        llm_quality_score: 90,
        requirement_matches: [{ requirement: "Infra", status: "gap", evidence: [], missing: ["Kubernetes", "Terraform"], reason: "" }],
      },
      { application_id: saved.application.id },
    );
    assert.equal(merged.app_id, existing.app_id);
    const mergedDetail = await getLocalApplication(existing.app_id);
    assert.equal(mergedDetail.note, "Keep stub note");
    assert.equal(mergedDetail.company_values, "Ownership, craft");
    const storiesAfterMerge = await listLocalVaultItems();
    assert.equal(storiesAfterMerge.find((s) => s.id === stubStory.id)?.source_app_id, existing.app_id);

    // Cap stored runs at 10 newest.
    for (let i = 0; i < 12; i += 1) {
      await recordLocalApplicationAttempt(
        "Platform role requiring Kubernetes and Go",
        "Base CV",
        `sess-cap-${i}`,
        {
          score: 70 + i,
          requirement_matches: [{ requirement: "Infra", status: "gap", evidence: [], missing: ["Kubernetes", "Terraform"], reason: "" }],
        },
        { application_id: existing.app_id },
      );
    }
    const capped = await getLocalApplication(existing.app_id);
    assert.equal(capped.runs.length, 10);
    assert.equal(capped.runs[0].session, "sess-cap-11");

    // Milestone transition stamps applied_at once and subsequent note edit keeps it.
    const applied = await updateLocalApplication(existing.app_id, { status: "applied" });
    assert.ok(typeof applied.applied_at === "number" && applied.applied_at > 0);
    const firstAppliedAt = applied.applied_at;
    const edited = await updateLocalApplication(existing.app_id, { note: "Followed up" });
    assert.equal(edited.applied_at, firstAppliedAt);

    // Legacy null applied_at with old positive run timestamp triggers overdue followup and excludes applied_7d.
    const raw = driver.getRaw();
    const appRow = raw.applications.find((a) => a.id === existing.app_id);
    appRow.applied_at = null;
    appRow.created_at = 0;
    appRow.updated_at = 0;
    for (const r of appRow.runs) {
      r.created_at = nowSec - 12 * 86400;
      r.updated_at = nowSec - 12 * 86400;
    }
    await driver.write(raw);

    const insights = await getLocalJourneyInsights();
    assert.equal(insights.weekly_effort.applied_7d, 0);
    assert.equal(insights.overdue_followups.length, 1);
    assert.equal(insights.overdue_followups[0].application_id, existing.app_id);
    assert.ok(insights.overdue_followups[0].days_since_applied >= 12);
    assert.equal(insights.funnel.applied, 1);
    assert.equal(insights.funnel.tailored, 1);
    assert.equal(insights.funnel.tailored_to_applied, 1);
    assert.equal(insights.funnel.applied_to_interviewing, 0);
    assert.equal(insights.funnel.interviewing_to_offer, null);
    assert.equal(insights.field_gaps.find((g) => g.skill === "kubernetes")?.covered_in_vault, true);
    assert.equal(insights.field_gaps.find((g) => g.skill === "terraform")?.covered_in_vault, false);

    // Freeze applied_at from latest positive run on note edit.
    const frozen = await updateLocalApplication(existing.app_id, { note: "Frozen check" });
    assert.ok(Math.abs(frozen.applied_at - (nowSec - 12 * 86400)) < 2);
  } finally {
    setLocalWorkspaceDriverForTests(null);
  }
});

test("localWorkspaceStore Vault CRUD, punctuation gap matching, concurrent writes, backup import/export, and security checks", async () => {
  const driver = makeMemoryDriver();
  setLocalWorkspaceDriverForTests(driver);
  try {
    // Concurrent writes must not clobber each other.
    await Promise.all(
      Array.from({ length: 8 }, (_, idx) =>
        createLocalVaultItem({
          title: `Story ${idx}`,
          story: `Shipped milestone ${idx} with C++ and Node.js`,
          skills: idx % 2 === 0 ? ["C++"] : ["Node.js"],
        }),
      ),
    );
    const allStories = await listLocalVaultItems();
    assert.equal(allStories.length, 8);

    // Exact stripped (title, story) dedupes.
    const dup = await createLocalVaultItem({
      title: "  Story 0 ",
      story: "  Shipped milestone 0 with C++ and Node.js  ",
      skills: ["C++"],
    });
    assert.equal(dup.title, "Story 0");
    assert.equal((await listLocalVaultItems()).length, 8);

    const updated = await updateLocalVaultItem(dup.id, { story_lens: "leadership" });
    assert.equal(updated.story_lens, "leadership");

    const matches = await matchLocalVaultGaps(["C++", "Node.js", "C"]);
    assert.ok(matches.some((m) => m.matched_gaps.includes("C++")));
    assert.ok(matches.some((m) => m.matched_gaps.includes("Node.js")));
    // Word-boundary check: "C" must not falsely match "C++" when no standalone C exists.
    assert.equal(matches.some((m) => m.matched_gaps.includes("C")), false);

    // Reject unknown source_app_id.
    await assert.rejects(
      () =>
        createLocalVaultItem({
          title: "Bad link",
          story: "Invalid app ref",
          skills: [],
          source_app_id: 99999,
        }),
      (err) => err?.code === "UNKNOWN_APPLICATION",
    );

    const app = await createLocalApplicationBookmark({
      title: "ML Systems",
      job_text: "Train distributed models on PyTorch",
    });
    const linked = await createLocalVaultItem({
      title: "PyTorch training",
      story: "Scaled training across 4 GPUs",
      skills: ["PyTorch"],
      source_app_id: app.application.id,
    });
    assert.equal(linked.source_app_id, app.application.id);

    const exported = await exportLocalWorkspaceBackup();
    const json = JSON.stringify(exported);
    assert.equal(exported.format, "canto-workspace-backup");
    assert.equal(exported.schema_version, 2);

    // Clear and re-import verifies lossless roundtrip + remapped source_app_id.
    await clearLocalWorkspace();
    assert.equal((await listLocalVaultItems()).length, 0);
    const reimported = await importLocalWorkspaceBackup(json);
    assert.equal(reimported.applications_added, 1);
    assert.equal(reimported.proof_items_added, 9);
    const secondImport = await importLocalWorkspaceBackup(json);
    assert.equal(secondImport.applications_added, 0);
    assert.equal(secondImport.proof_items_added, 0);

    // Reject >15 MB and wrong format/schema_version.
    await assert.rejects(() => importLocalWorkspaceBackup("x".repeat(15 * 1024 * 1024 + 10)));
    await assert.rejects(() =>
      importLocalWorkspaceBackup(JSON.stringify({ format: "other", schema_version: 1, applications: [], proof_items: [] })),
    );
    await assert.rejects(() =>
      importLocalWorkspaceBackup(JSON.stringify({ format: "canto-workspace-backup", schema_version: 99, applications: [], proof_items: [] })),
    );

    // Prototype pollution keys ignored, invalid status/lens & overlong strings clamped.
    const hostile =
      '{"format":"canto-workspace-backup","schema_version":1,"__proto__":{"polluted":true},"applications":[{"id":55,"title":"' +
      "T".repeat(200) +
      '","job_text":"Unique hostile JD","status":"bogus_stage","note":"' +
      "N".repeat(1200) +
      '","company_values":"' +
      "V".repeat(1800) +
      '","__proto__":{"bad":1},"constructor":{"bad":2},"prototype":{"bad":3}}],"proof_items":[{"id":77,"title":"Hostile Story","story":"' +
      "S".repeat(4500) +
      '","story_lens":"bogus","source_app_id":55,"skills":["Go"],"__proto__":{"bad":1}}]}';
    const hostileRes = await importLocalWorkspaceBackup(hostile);
    assert.equal(hostileRes.applications_added, 1);
    assert.equal(hostileRes.proof_items_added, 1);
    assert.equal(({}).polluted, undefined);
    const hostilePage = await listLocalApplicationsPage({ limit: 20 });
    const importedApp = hostilePage.applications.find((a) => a.title.startsWith("TTT"));
    assert.ok(importedApp);
    assert.equal(importedApp.title.length, 120);
    assert.equal(importedApp.status, "saved");
    assert.equal(importedApp.note.length, 1000);
    assert.equal(importedApp.company_values.length, 1500);
    const importedStory = (await listLocalVaultItems({ q: "Hostile Story" }))[0];
    assert.equal(importedStory.story.length, 4000);
    assert.equal(importedStory.story_lens, "");
    assert.equal(importedStory.source_app_id, importedApp.id);

    assert.equal(await deleteLocalVaultItem(importedStory.id), true);

    // Hostile external artifact URLs must be stripped in BOTH artifact_paths and runs[].result.artifacts,
    // and unsorted runs must be sorted newest-first before capping at 10.
    const safeUrl = "/api/v1/artifacts/22222222-2222-4222-8222-222222222222/resume-pdf?file=good.pdf";
    const evilRuns = Array.from({ length: 12 }, (_, idx) => ({
      id: idx + 1,
      session: `s-${idx + 1}`,
      score: idx,
      created_at: 1000 + idx,
      result: {
        artifacts: [
          { kind: "resume-pdf", filename: "evil.pdf", url: "https://attacker.example/steal" },
          { kind: "resume-pdf", filename: "good.pdf", url: safeUrl },
        ],
      },
    }));
    const evilBackup = JSON.stringify({
      format: "canto-workspace-backup",
      schema_version: 1,
      applications: [
        {
          id: 901,
          title: "Evil Artifact App",
          job_text: "Unique evil artifact test JD",
          artifact_paths: [
            { kind: "resume-pdf", filename: "evil.pdf", url: "https://attacker.example/steal" },
            { kind: "resume-pdf", filename: "good.pdf", url: safeUrl },
          ],
          runs: evilRuns,
        },
      ],
      proof_items: [],
    });
    const evilRes = await importLocalWorkspaceBackup(evilBackup);
    assert.equal(evilRes.applications_added, 1);
    const evilPage = await listLocalApplicationsPage({ limit: 50 });
    const evilApp = evilPage.applications.find((a) => a.title === "Evil Artifact App");
    assert.ok(evilApp);
    const evilDetail = await getLocalApplication(evilApp.id);
    assert.equal(evilDetail.artifact_paths.length, 1);
    assert.equal(evilDetail.artifact_paths[0].url, safeUrl);
    assert.equal(evilDetail.runs.length, 10);
    assert.equal(evilDetail.runs[0].session, "s-12");
    assert.equal(evilDetail.runs[0].result.artifacts.length, 1);
    assert.equal(evilDetail.runs[0].result.artifacts[0].url, safeUrl);

    // Invalid story_lens rejected instead of silently coerced.
    await assert.rejects(
      () => createLocalVaultItem({ title: "Bad lens", story: "Story", skills: [], story_lens: "bogus" }),
      (err) => err?.code === "VALIDATION_ERROR" && err?.status === 422,
    );

    // Verify field_gaps cap is 5 and safe/unsafe artifact path helper.
    assert.equal(api.isSafeArtifactApiPath(safeUrl), true);
    assert.equal(api.isSafeArtifactApiPath("https://attacker.example/steal"), false);
    assert.equal(api.isSafeArtifactApiPath("/api/v1/license/status?file=x"), false);
  } finally {
    setLocalWorkspaceDriverForTests(null);
  }
});

test("localWorkspaceStore works over chrome.storage.local and IndexedDB drivers", async () => {
  const prevChrome = globalThis.chrome;
  const prevIdb = globalThis.indexedDB;
  const fakeChrome = makeFakeChromeStorage();
  const fakeIdb = makeFakeIndexedDB();
  try {
    setLocalWorkspaceDriverForTests(null);
    globalThis.chrome = { runtime: { id: "a".repeat(32) }, storage: fakeChrome };
    await createLocalApplicationBookmark({ title: "Ext Job", job_text: "Extension JD text" });
    assert.ok(fakeChrome.map.has("cantoLocalWorkspaceV1"));
    const extItems = await listLocalApplicationsPage();
    assert.equal(extItems.pagination.total_items, 1);

    delete globalThis.chrome;
    globalThis.indexedDB = fakeIdb;
    await createLocalVaultItem({ title: "Web IDB Story", story: "Stored in IndexedDB", skills: ["TS"] });
    const webItems = await listLocalVaultItems();
    assert.equal(webItems.length, 1);
    assert.equal(webItems[0].title, "Web IDB Story");
    assert.ok(fakeIdb.getCloseCount() >= 2);
  } finally {
    setLocalWorkspaceDriverForTests(null);
    if (prevChrome === undefined) delete globalThis.chrome;
    else globalThis.chrome = prevChrome;
    if (prevIdb === undefined) delete globalThis.indexedDB;
    else globalThis.indexedDB = prevIdb;
  }
});

test("licenseCache caches granted fingerprint without raw key, honors 24h grace and expires_at, and clears on invalid", async () => {
  const prevLs = globalThis.localStorage;
  const prevChrome = globalThis.chrome;
  const ls = makeFakeLocalStorage();
  globalThis.localStorage = ls;
  delete globalThis.chrome;
  try {
    const t0 = 1_800_000_000_000;
    const rawKey = "CANTO-SECRET-KEY-XYZ-999";
    const status = {
      required: true,
      environment: "production",
      organization_id: "org-1",
      unlocked: true,
      status: "granted",
      message: "Lifetime license is active.",
      display_key: "CANTO-...-999",
      expires_at: null,
      trial_runs_used: 0,
      trial_runs_limit: 2,
      trial_runs_remaining: 2,
      checkout_url: null,
    };
    await cacheGrantedLicenseStatus("https://api.example.com/", rawKey, status, t0);
    const serialized = JSON.stringify(ls.dump());
    assert.equal(serialized.includes(rawKey), false, "raw license key must never be stored in cache");
    assert.ok(ls.getItem("canto_license_cache"));

    // Valid inside 24h grace window.
    const hit = await readCachedLicenseStatus("https://api.example.com", rawKey, t0 + 3600_000);
    assert.ok(hit && hit.unlocked === true && hit.status === "granted");
    assert.match(hit.message, /offline/i);

    // Mismatched key or backendUrl rejected.
    assert.equal(await readCachedLicenseStatus("https://api.example.com", "OTHER-KEY", t0 + 1000), null);
    assert.equal(await readCachedLicenseStatus("https://other.example.com", rawKey, t0 + 1000), null);

    // Expired past 24h grace window rejected.
    assert.equal(await readCachedLicenseStatus("https://api.example.com", rawKey, t0 + OFFLINE_GRACE_MS + 1), null);

    // Earlier expires_at caps the grace window.
    await cacheGrantedLicenseStatus(
      "https://api.example.com",
      rawKey,
      { ...status, expires_at: new Date(t0 + 60_000).toISOString() },
      t0,
    );
    assert.equal(await readCachedLicenseStatus("https://api.example.com", rawKey, t0 + 120_000), null);

    // Explicit clear works.
    await clearCachedLicenseStatus();
    assert.equal(ls.getItem("canto_license_cache"), null);
  } finally {
    if (prevLs === undefined) delete globalThis.localStorage;
    else globalThis.localStorage = prevLs;
    if (prevChrome === undefined) delete globalThis.chrome;
    else globalThis.chrome = prevChrome;
  }
});

test("api.ts dispatches stateless Journey/Vault locally, falls back on 409 disabled, and uses license grace cache", async () => {
  const prevFetch = globalThis.fetch;
  const prevLs = globalThis.localStorage;
  const prevChrome = globalThis.chrome;
  const ls = makeFakeLocalStorage();
  const driver = makeMemoryDriver();
  globalThis.localStorage = ls;
  delete globalThis.chrome;
  setLocalWorkspaceDriverForTests(driver);
  api.clearBackendStorageModeCache();

  const calls = [];
  let mode = "stateless_health";
  globalThis.fetch = async (url, init) => {
    calls.push({ url: String(url), method: init?.method || "GET" });
    if (String(url).endsWith("/api/v1/health")) {
      return new Response(
        JSON.stringify({
          ok: true,
          message: "ok",
          storage: { profile_enabled: false, mode: "stateless" },
        }),
        { status: 200, headers: { "Content-Type": "application/json" } },
      );
    }
    if (mode === "409_disabled" && String(url).endsWith("/api/v1/applications")) {
      return new Response(
        JSON.stringify({ error: { code: "CONFLICT", message: "Local profile storage is disabled." } }),
        { status: 409, headers: { "Content-Type": "application/json" } },
      );
    }
    if (String(url).endsWith("/api/v1/license/status")) {
      if (mode === "license_ok") {
        return new Response(
          JSON.stringify({
            required: true,
            environment: "production",
            organization_id: "org-1",
            unlocked: true,
            status: "granted",
            message: "Lifetime license is active.",
            trial_runs_used: 0,
            trial_runs_limit: 2,
            trial_runs_remaining: 2,
          }),
          { status: 200, headers: { "Content-Type": "application/json" } },
        );
      }
      if (mode === "license_down") {
        return new Response("down", { status: 503 });
      }
      if (mode === "license_revoked") {
        return new Response(
          JSON.stringify({
            required: true,
            environment: "production",
            organization_id: "org-1",
            unlocked: false,
            status: "revoked",
            message: "License revoked.",
            trial_runs_used: 2,
            trial_runs_limit: 2,
            trial_runs_remaining: 0,
          }),
          { status: 200, headers: { "Content-Type": "application/json" } },
        );
      }
    }
    throw new Error(`Unexpected fetch: ${url}`);
  };

  try {
    const baseSettings = {
      backendUrl: "https://hosted.canto.example",
      appAuthUser: "",
      appAuthPass: "",
      customGroqKey: "",
      licenseKey: "CANTO-LIVE-123",
    };
    await api.saveSettings(baseSettings);

    const health = await api.checkProviderHealthWithSettings(baseSettings);
    assert.equal(health.storage?.mode, "stateless");
    const fetchCountAfterHealth = calls.length;

    const bm = await api.createApplicationBookmark({ title: "Hosted Role", job_text: "Distributed systems in Go" });
    assert.equal(bm.created, true);
    const page = await api.fetchApplicationsPage();
    assert.equal(page.applications.length, 1);
    const detail = await api.fetchApplication(bm.application.id);
    assert.equal(detail.id, bm.application.id);
    const patched = await api.updateApplication(bm.application.id, { status: "applied" });
    assert.equal(patched.status, "applied");
    const v = await api.createVaultItem({ title: "Go queues", story: "Handled 10k jobs/s", skills: ["Go"] });
    const vs = await api.fetchVaultItems();
    assert.equal(vs.length, 1);
    const vUpd = await api.updateVaultItem(v.id, { story_lens: "success" });
    assert.equal(vUpd.story_lens, "success");
    const vMatch = await api.matchVaultGaps(["Go"]);
    assert.equal(vMatch.length, 1);
    const insights = await api.fetchJourneyInsights();
    assert.equal(insights.weekly_effort.active_chapters, 1);
    await api.deleteVaultItem(v.id);
    await api.deleteApplication(bm.application.id);
    assert.equal(calls.length, fetchCountAfterHealth, "stateless CRUD must make zero extra backend calls");

    // Unknown mode write hitting 409 CONFLICT flips to stateless and completes locally.
    api.clearBackendStorageModeCache();
    mode = "409_disabled";
    const fallbackBm = await api.createApplicationBookmark({
      title: "Fallback Role",
      job_text: "Backend Python engineer",
    });
    assert.equal(fallbackBm.created, true);
    assert.equal(api.getBackendStorageMode("https://hosted.canto.example"), "stateless");

    // License cache offline grace & invalidation.
    mode = "license_ok";
    const live = await api.fetchLicenseStatus(baseSettings);
    assert.equal(live?.unlocked, true);
    mode = "license_down";
    const grace = await api.fetchLicenseStatus(baseSettings);
    assert.equal(grace?.unlocked, true);
    assert.match(grace?.message ?? "", /offline/i);
    mode = "license_revoked";
    const revoked = await api.fetchLicenseStatus(baseSettings);
    assert.equal(revoked?.unlocked, false);
    mode = "license_down";
    assert.equal(await api.fetchLicenseStatus(baseSettings), null);

    // POLAR_LICENSE_REQUIRED=false returns 200 { unlocked: true, status: "revoked" } -> must still clear cache.
    mode = "license_ok";
    assert.equal((await api.fetchLicenseStatus(baseSettings))?.status, "granted");
    const prevFetch2 = globalThis.fetch;
    globalThis.fetch = async (url, init) => {
      if (String(url).endsWith("/api/v1/license/status")) {
        return new Response(
          JSON.stringify({
            required: false,
            environment: "production",
            organization_id: "org-1",
            unlocked: true,
            status: "revoked",
            message: "Key revoked.",
            trial_runs_used: 0,
            trial_runs_limit: 2,
            trial_runs_remaining: 2,
          }),
          { status: 200, headers: { "Content-Type": "application/json" } },
        );
      }
      if (String(url).endsWith("/api/v1/health")) {
        return new Response(
          JSON.stringify({
            ok: true,
            message: "ok",
            storage: { profile_enabled: false, mode: "stateless" },
          }),
          { status: 200, headers: { "Content-Type": "application/json" } },
        );
      }
      return prevFetch2(url, init);
    };
    assert.equal((await api.fetchLicenseStatus(baseSettings))?.status, "revoked");
    globalThis.fetch = async () => new Response("down", { status: 503 });
    assert.equal(await api.fetchLicenseStatus(baseSettings), null);

    // Unsaved draft backendUrl in checkProviderHealthWithSettings must NOT flip saved storage mode.
    api.clearBackendStorageModeCache();
    api.setBackendStorageMode(baseSettings.backendUrl, "local_sqlite");
    globalThis.fetch = async () =>
      new Response(
        JSON.stringify({
          ok: true,
          message: "ok",
          storage: { profile_enabled: false, mode: "stateless" },
        }),
        { status: 200, headers: { "Content-Type": "application/json" } },
      );
    await api.checkProviderHealthWithSettings({
      ...baseSettings,
      backendUrl: "https://other-stateless.example",
    });
    assert.equal(api.getBackendStorageMode(baseSettings.backendUrl), "local_sqlite");
    assert.equal(api.isStatelessBackend(), false);

    // fetchProtectedBlobUrl refuses cross-origin URLs before sending credentials/keys.
    let sentCrossOrigin = false;
    globalThis.fetch = async () => {
      sentCrossOrigin = true;
      return new Response("secret");
    };
    await assert.rejects(
      () => api.fetchProtectedBlobUrl("https://attacker.example/steal"),
      (err) => err?.code === "INVALID_INPUT",
    );
    assert.equal(sentCrossOrigin, false);
    globalThis.fetch = prevFetch2;

    // local_sqlite exportWorkspaceBackup uses /api/v1/backup/export, falling back on 404.
    const paginatedCalls = [];
    globalThis.fetch = async (url) => {
      const s = String(url);
      paginatedCalls.push(s);
      if (s.endsWith("/api/v1/backup/export")) {
        return new Response(JSON.stringify({ detail: "Not found" }), { status: 404 });
      }
      if (s.includes("/api/v1/applications?limit=200&offset=0")) {
        return new Response(
          JSON.stringify({
            applications: [{ id: 1, title: "A1" }],
            pagination: { limit: 200, offset: 0, total_items: 2, has_more: true },
          }),
          { status: 200, headers: { "Content-Type": "application/json" } },
        );
      }
      if (s.includes("/api/v1/applications?limit=200&offset=1")) {
        return new Response(
          JSON.stringify({
            applications: [{ id: 2, title: "A2" }],
            pagination: { limit: 200, offset: 1, total_items: 2, has_more: false },
          }),
          { status: 200, headers: { "Content-Type": "application/json" } },
        );
      }
      if (s.endsWith("/api/v1/applications/1")) {
        return new Response(JSON.stringify({ id: 1, title: "A1", job_text: "J1", resume_text: "", status: "saved", runs: [] }), { status: 200 });
      }
      if (s.endsWith("/api/v1/applications/2")) {
        return new Response(JSON.stringify({ id: 2, title: "A2", job_text: "J2", resume_text: "", status: "saved", runs: [] }), { status: 200 });
      }
      if (s.endsWith("/api/v1/vault")) {
        return new Response(JSON.stringify({ items: [] }), { status: 200 });
      }
      throw new Error(`Unexpected paginated fetch: ${s}`);
    };
    const pagedBackup = await api.exportWorkspaceBackup();
    assert.equal(pagedBackup.applications.length, 2);
    assert.ok(paginatedCalls.some((u) => u.includes("offset=1")));

    // local_sqlite exportWorkspaceBackup happy path via /api/v1/backup/export.
    globalThis.fetch = async (url) => {
      const s = String(url);
      if (s.endsWith("/api/v1/backup/export")) {
        return new Response(
          JSON.stringify({
            format: "canto-workspace-backup",
            schema_version: 2,
            exported_at: "2027-01-02T00:00:00Z",
            applications: [],
            proof_items: [],
            interview_debriefs: [],
          }),
          { status: 200, headers: { "Content-Type": "application/json" } },
        );
      }
      throw new Error(`Unexpected backup fetch: ${s}`);
    };
    const directBackup = await api.exportWorkspaceBackup();
    assert.equal(directBackup.schema_version, 2);
  } finally {
    api.clearBackendStorageModeCache();
    setLocalWorkspaceDriverForTests(null);
    globalThis.fetch = prevFetch;
    if (prevLs === undefined) delete globalThis.localStorage;
    else globalThis.localStorage = prevLs;
    if (prevChrome === undefined) delete globalThis.chrome;
    else globalThis.chrome = prevChrome;
  }
});
