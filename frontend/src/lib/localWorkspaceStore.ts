import { isExtension } from "./storage.ts";
import { sha256Hex } from "./licenseCache.ts";
import { MAX_PROJECT_TAG_LEN, validateEvidenceUrl } from "./bragTimeline.ts";
import { computeFunnelDiagnostic, summarizeDebriefRounds } from "./funnelDiagnostics.ts";
import { computeInsightsAnalytics } from "./insightsAnalytics.ts";
import type {
  ApplicationDetail,
  ApplicationRun,
  ApplicationSummary,
  Artifact,
  ChapterStage,
  DebriefCreatePayload,
  DebriefQuestionCategory,
  DebriefQuestionEntry,
  DebriefUpdatePayload,
  GapMilestone,
  GapPlan,
  GapPlanCreatePayload,
  GapPlanGraduatePayload,
  GapPlanGraduateResult,
  GapPlanStatus,
  GapPlanUpdatePayload,
  InsightsAnalyticsResponse,
  InsightsBucket,
  InsightsRange,
  InterviewDebrief,
  JourneyInsights,
  OptimizationResult,
  PaginatedApplicationsResponse,
  ProofItem,
  QuestionBankItem,
  ResumeProfile,
  ResumeProfileCreatePayload,
  ResumeProfileSnapshot,
  ResumeProfileSnapshotCreatePayload,
  ResumeProfileUpdatePayload,
  StoryLens,
  VaultMatchHit,
} from "../types.ts";

const EXT_WORKSPACE_KEY = "cantoLocalWorkspaceV1";
const IDB_NAME = "canto_workspace_v1";
const IDB_STORE = "kv";
const IDB_RECORD_KEY = "workspace";

export const MAX_LOCAL_APPLICATIONS = 200;
export const MAX_RUNS_PER_APP = 10;
export const MAX_LOCAL_PROOF_ITEMS = 200;
export const MAX_BACKUP_RUNS_PER_APP = 25;
export const MAX_BACKUP_PROOF_ITEMS = 500;
export const MAX_LOCAL_DEBRIEFS = 400;
export const MAX_RESUME_PROFILES = 10;
export const MAX_SNAPSHOTS_PER_PROFILE = 20;
export const MAX_PROFILE_NAME_LEN = 60;
export const MAX_PROFILE_TARGET_ROLE_LEN = 100;
export const MAX_PROFILE_RESUME_CHARS = 50_000;
export const MAX_SNAPSHOT_LABEL_LEN = 80;
export const MAX_GAP_PLANS = 50;
export const MAX_GAP_SKILL_LEN = 80;
export const MAX_GAP_PROJECT_TITLE_LEN = 120;
export const MAX_GAP_MILESTONES = 12;
export const MAX_GAP_MILESTONE_LABEL_LEN = 160;
const ALLOWED_GAP_STATUSES = new Set<GapPlanStatus>(["planned", "in_progress", "completed"]);
export const MAX_BACKUP_BYTES = 15 * 1024 * 1024;
export const FOLLOWUP_NUDGE_DAYS = 7;
export const MAX_OVERDUE_FOLLOWUPS = 10;
export const MAX_FIELD_GAPS = 5;

const SAFE_ARTIFACT_PATH_RE =
  /^\/api\/v1\/artifacts\/[0-9a-fA-F]{8}-[0-9a-fA-F]{4}-[0-9a-fA-F]{4}-[0-9a-fA-F]{4}-[0-9a-fA-F]{12}\/(resume-pdf|cover-pdf|cover-tex|resume-docx|resume-tex|resume-html)$/;

/** Allow only same-backend relative `/api/v1/artifacts/<uuid>/<kind>?file=<basename>` URLs. */
export function isSafeArtifactApiPath(rawUrl: string): boolean {
  if (typeof rawUrl !== "string") return false;
  const trimmed = rawUrl.trim();
  if (!trimmed.startsWith("/api/v1/artifacts/") || trimmed.includes("\\")) return false;
  let parsed: URL;
  try {
    parsed = new URL(trimmed, "http://canto.local");
  } catch {
    return false;
  }
  if (parsed.origin !== "http://canto.local" || parsed.hash) return false;
  if (!SAFE_ARTIFACT_PATH_RE.test(parsed.pathname)) return false;
  const keys = Array.from(parsed.searchParams.keys());
  if (keys.length !== 1 || keys[0] !== "file") return false;
  const fileParam = parsed.searchParams.get("file") ?? "";
  if (
    !fileParam ||
    fileParam === "." ||
    fileParam === ".." ||
    fileParam.includes("/") ||
    fileParam.includes("\\")
  ) {
    return false;
  }
  return true;
}

const ALLOWED_STATUSES = new Set<string>([
  "saved",
  "tailored",
  "applied",
  "interviewing",
  "offer",
  "archived",
  "active",
  "rejected",
]);
const MILESTONE_STATUSES = new Set<string>(["applied", "interviewing", "offer"]);
const ALLOWED_LENSES = new Set<StoryLens>(["", "success", "failure", "leadership", "brag"]);
const ALLOWED_DEBRIEF_CATEGORIES = new Set<DebriefQuestionCategory>([
  "technical",
  "behavioral",
  "system_design",
  "domain",
  "curveball",
]);
const ALLOWED_ARTIFACT_KINDS = new Set<string>([
  "resume-pdf",
  "cover-pdf",
  "cover-tex",
  "resume-docx",
  "resume-tex",
  "resume-html",
]);

export class LocalStoreError extends Error {
  readonly status: number;
  readonly code: string;

  constructor(status: number, code: string, message: string) {
    super(message);
    this.name = "LocalStoreError";
    this.status = status;
    this.code = code;
  }
}

export interface StoredLocalApplication extends ApplicationDetail {
  jd_hash: string;
  resume_hash: string;
}

interface LocalWorkspaceState {
  version: 1;
  nextAppId: number;
  nextRunId: number;
  nextProofId: number;
  nextDebriefId: number;
  nextProfileId: number;
  nextSnapshotId: number;
  nextGapPlanId: number;
  applications: StoredLocalApplication[];
  proof_items: ProofItem[];
  debriefs: InterviewDebrief[];
  resume_profiles: Omit<ResumeProfile, "snapshot_count">[];
  resume_profile_snapshots: ResumeProfileSnapshot[];
  gap_plans: GapPlan[];
}

export interface LocalStorageDriver {
  read(): Promise<unknown>;
  write(state: LocalWorkspaceState): Promise<void>;
  clear(): Promise<void>;
}

export interface WorkspaceBackupApplication {
  id: number;
  title: string;
  job_text: string;
  resume_text: string;
  status: string;
  note: string;
  company_values: string;
  applied_at: number | null;
  created_at: number;
  updated_at: number;
  cover_letter_text: string;
  artifact_paths: Artifact[];
  runs: ApplicationRun[];
}

export interface WorkspaceBackupEnvelope {
  format: "canto-workspace-backup";
  schema_version: 1 | 2;
  exported_at: string;
  applications: WorkspaceBackupApplication[];
  proof_items: ProofItem[];
  interview_debriefs: InterviewDebrief[];
}

let testDriver: LocalStorageDriver | null = null;
let memoryFallback: LocalWorkspaceState | null = null;
let writeChain: Promise<unknown> = Promise.resolve();

export function setLocalWorkspaceDriverForTests(driver: LocalStorageDriver | null): void {
  testDriver = driver;
  memoryFallback = null;
  writeChain = Promise.resolve();
}

function emptyState(): LocalWorkspaceState {
  return {
    version: 1,
    nextAppId: 1,
    nextRunId: 1,
    nextProofId: 1,
    nextDebriefId: 1,
    nextProfileId: 1,
    nextSnapshotId: 1,
    nextGapPlanId: 1,
    applications: [],
    proof_items: [],
    debriefs: [],
    resume_profiles: [],
    resume_profile_snapshots: [],
    gap_plans: [],
  };
}

function openWorkspaceDb(): Promise<IDBDatabase> {
  return new Promise((resolve, reject) => {
    const req = indexedDB.open(IDB_NAME, 1);
    req.onupgradeneeded = () => {
      const db = req.result;
      if (!db.objectStoreNames.contains(IDB_STORE)) {
        db.createObjectStore(IDB_STORE);
      }
    };
    req.onsuccess = () => resolve(req.result);
    req.onerror = () => reject(req.error ?? new Error("IndexedDB open failed"));
  });
}

async function withIdbStore<T>(
  mode: IDBTransactionMode,
  op: (store: IDBObjectStore) => IDBRequest,
): Promise<T> {
  const db = await openWorkspaceDb();
  try {
    return await new Promise<T>((resolve, reject) => {
      const tx = db.transaction(IDB_STORE, mode);
      const req = op(tx.objectStore(IDB_STORE));
      let result: unknown = null;
      req.onsuccess = () => {
        result = req.result ?? null;
      };
      tx.oncomplete = () => resolve(result as T);
      req.onerror = () => reject(req.error ?? new Error(`IndexedDB ${mode} failed`));
      tx.onerror = () => reject(tx.error ?? new Error(`IndexedDB ${mode} failed`));
      tx.onabort = () => reject(tx.error ?? new Error(`IndexedDB ${mode} aborted`));
    });
  } finally {
    db.close();
  }
}

const idbGet = (): Promise<unknown> =>
  withIdbStore("readonly", (store) => store.get(IDB_RECORD_KEY));
const idbPut = (state: LocalWorkspaceState): Promise<void> =>
  withIdbStore<void>("readwrite", (store) => store.put(state, IDB_RECORD_KEY));
const idbDelete = (): Promise<void> =>
  withIdbStore<void>("readwrite", (store) => store.delete(IDB_RECORD_KEY));

function activeDriver(): LocalStorageDriver {
  if (testDriver) return testDriver;
  if (isExtension()) {
    return {
      async read() {
        const res = (await chrome.storage.local.get([EXT_WORKSPACE_KEY])) as Record<string, unknown>;
        return res?.[EXT_WORKSPACE_KEY] ?? null;
      },
      async write(state) {
        await chrome.storage.local.set({ [EXT_WORKSPACE_KEY]: state });
      },
      async clear() {
        await chrome.storage.local.remove([EXT_WORKSPACE_KEY]);
      },
    };
  }
  if (typeof indexedDB !== "undefined") {
    return { read: idbGet, write: idbPut, clear: idbDelete };
  }
  return {
    async read() {
      return memoryFallback ? structuredClone(memoryFallback) : null;
    },
    async write(state) {
      memoryFallback = structuredClone(state);
    },
    async clear() {
      memoryFallback = null;
    },
  };
}

function isPlainRecord(val: unknown): val is Record<string, unknown> {
  return typeof val === "object" && val !== null && !Array.isArray(val);
}

function cleanStr(val: unknown, maxLen: number): string {
  return typeof val === "string" ? val.slice(0, maxLen) : "";
}

function positiveNumOrNull(val: unknown): number | null {
  return typeof val === "number" && Number.isFinite(val) && val > 0 ? val : null;
}

function nonNegNum(val: unknown, fallback: number): number {
  return typeof val === "number" && Number.isFinite(val) && val >= 0 ? val : fallback;
}

function positiveIntOrNull(val: unknown): number | null {
  return typeof val === "number" && Number.isSafeInteger(val) && val >= 1 ? val : null;
}

function normalizeSkills(skills: unknown): string[] {
  if (!Array.isArray(skills)) return [];
  const seen = new Set<string>();
  const out: string[] = [];
  for (const raw of skills) {
    if (typeof raw !== "string") continue;
    const item = raw.trim().slice(0, 120);
    if (!item) continue;
    const key = item.toLowerCase();
    if (seen.has(key)) continue;
    seen.add(key);
    out.push(item);
    if (out.length >= 20) break;
  }
  return out;
}

function normalizeArtifacts(raw: unknown): Artifact[] {
  if (!Array.isArray(raw)) return [];
  const out: Artifact[] = [];
  for (const entry of raw) {
    if (!isPlainRecord(entry)) continue;
    const kind = typeof entry.kind === "string" ? entry.kind : "";
    const url = typeof entry.url === "string" ? entry.url.trim().slice(0, 1024) : "";
    if (!ALLOWED_ARTIFACT_KINDS.has(kind) || !isSafeArtifactApiPath(url)) continue;
    out.push({
      kind: kind as Artifact["kind"],
      filename: cleanStr(entry.filename, 240),
      url,
    });
    if (out.length >= 12) break;
  }
  return out;
}

function stripRunResult(raw: unknown): OptimizationResult | null {
  if (!isPlainRecord(raw)) return null;
  const copy = Object.create(null) as Record<string, unknown>;
  for (const key of Object.keys(raw)) {
    if (key === "type" || key === "session" || key === "original_resume") continue;
    if (key === "__proto__" || key === "constructor" || key === "prototype") continue;
    if (key === "artifacts") {
      copy[key] = normalizeArtifacts(raw[key]);
      continue;
    }
    copy[key] = raw[key];
  }
  return Object.assign({}, copy) as unknown as OptimizationResult;
}

function normalizeRun(raw: unknown, fallbackId: number): ApplicationRun | null {
  if (!isPlainRecord(raw)) return null;
  const id = positiveIntOrNull(raw.id) ?? fallbackId;
  const nowSec = Date.now() / 1000;
  return {
    id,
    session: cleanStr(raw.session, 128),
    score: typeof raw.score === "number" && Number.isFinite(raw.score) ? raw.score : 0,
    ats_percentage:
      typeof raw.ats_percentage === "number" && Number.isFinite(raw.ats_percentage)
        ? raw.ats_percentage
        : 0,
    llm_score:
      typeof raw.llm_score === "number" && Number.isFinite(raw.llm_score) ? raw.llm_score : 0,
    review_failed: raw.review_failed ? 1 : 0,
    created_at: nonNegNum(raw.created_at, nowSec),
    result: stripRunResult(raw.result),
  };
}

function normalizeState(raw: unknown): LocalWorkspaceState {
  if (!isPlainRecord(raw)) return emptyState();
  const apps = Array.isArray(raw.applications) ? (raw.applications as StoredLocalApplication[]) : [];
  const proofs = Array.isArray(raw.proof_items) ? (raw.proof_items as ProofItem[]) : [];
  let maxAppId = 0;
  let maxRunId = 0;
  for (const a of apps) {
    if (a?.id > maxAppId) maxAppId = a.id;
    if (Array.isArray(a?.runs)) {
      for (const r of a.runs) {
        if (r?.id > maxRunId) maxRunId = r.id;
      }
    }
  }
  let maxProofId = 0;
  for (const p of proofs) {
    if (p?.id > maxProofId) maxProofId = p.id;
  }
  const debriefs = Array.isArray(raw.debriefs) ? (raw.debriefs as InterviewDebrief[]) : [];
  let maxDebriefId = 0;
  for (const d of debriefs) {
    if (d?.id > maxDebriefId) maxDebriefId = d.id;
  }
  const profiles = Array.isArray(raw.resume_profiles)
    ? (raw.resume_profiles as Omit<ResumeProfile, "snapshot_count">[]).filter(isPlainRecord)
    : [];
  let maxProfileId = 0;
  let seenDefault = false;
  for (const p of profiles) {
    if (p?.id > maxProfileId) maxProfileId = p.id;
    if (p.is_default) {
      if (seenDefault) p.is_default = false;
      else seenDefault = true;
    }
  }
  if (!seenDefault && profiles.length > 0) {
    const newest = [...profiles].sort((a, b) => (b.updated_at ?? 0) - (a.updated_at ?? 0) || b.id - a.id)[0];
    newest.is_default = true;
  }
  const snapshots = Array.isArray(raw.resume_profile_snapshots)
    ? (raw.resume_profile_snapshots as ResumeProfileSnapshot[]).filter(isPlainRecord)
    : [];
  let maxSnapshotId = 0;
  for (const s of snapshots) {
    if (s?.id > maxSnapshotId) maxSnapshotId = s.id;
  }
  const gapPlans = Array.isArray(raw.gap_plans)
    ? (raw.gap_plans as GapPlan[]).filter(isPlainRecord)
    : [];
  let maxGapPlanId = 0;
  for (const gp of gapPlans) {
    if (gp?.id > maxGapPlanId) maxGapPlanId = gp.id;
  }
  return {
    version: 1,
    nextAppId: Math.max(positiveIntOrNull(raw.nextAppId) ?? 1, maxAppId + 1),
    nextRunId: Math.max(positiveIntOrNull(raw.nextRunId) ?? 1, maxRunId + 1),
    nextProofId: Math.max(positiveIntOrNull(raw.nextProofId) ?? 1, maxProofId + 1),
    nextDebriefId: Math.max(positiveIntOrNull(raw.nextDebriefId) ?? 1, maxDebriefId + 1),
    nextProfileId: Math.max(positiveIntOrNull(raw.nextProfileId) ?? 1, maxProfileId + 1),
    nextSnapshotId: Math.max(positiveIntOrNull(raw.nextSnapshotId) ?? 1, maxSnapshotId + 1),
    nextGapPlanId: Math.max(positiveIntOrNull(raw.nextGapPlanId) ?? 1, maxGapPlanId + 1),
    applications: apps.filter(isPlainRecord),
    proof_items: proofs.filter(isPlainRecord),
    debriefs: debriefs.filter(isPlainRecord),
    resume_profiles: profiles,
    resume_profile_snapshots: snapshots,
    gap_plans: gapPlans,
  };
}

async function readState(): Promise<LocalWorkspaceState> {
  return normalizeState(await activeDriver().read());
}

function withWriteLock<T>(fn: () => Promise<T>): Promise<T> {
  const result = writeChain.then(fn, fn);
  writeChain = result.then(
    () => undefined,
    () => undefined,
  );
  return result;
}

async function hashText(text: string): Promise<string> {
  const normalized = (text || "").trim().split(/\s+/).filter(Boolean).join(" ");
  return sha256Hex(normalized);
}

function titleFrom(jobText: string): string {
  const firstLine = (jobText || "")
    .split(/\r?\n/)
    .map((line) => line.trim())
    .find(Boolean);
  return (firstLine || "(untitled posting)").slice(0, 120);
}

function toSummary(app: StoredLocalApplication): ApplicationSummary {
  const runs = Array.isArray(app.runs) ? app.runs : [];
  let bestScore: number | null = null;
  let lastRunAt: number | null = null;
  for (const r of runs) {
    if (bestScore === null || r.score > bestScore) bestScore = r.score;
    if (lastRunAt === null || r.created_at > lastRunAt) lastRunAt = r.created_at;
  }
  return {
    id: app.id,
    title: app.title,
    status: app.status,
    note: app.note ?? "",
    company_values: app.company_values ?? "",
    applied_at: app.applied_at ?? null,
    created_at: app.created_at,
    updated_at: app.updated_at,
    attempts: runs.length,
    best_score: bestScore,
    last_run_at: lastRunAt,
  };
}

function toDetail(app: StoredLocalApplication): ApplicationDetail {
  const summary = toSummary(app);
  const runs = [...(Array.isArray(app.runs) ? app.runs : [])].sort(
    (a, b) => b.created_at - a.created_at || b.id - a.id,
  );
  return {
    ...summary,
    job_text: app.job_text,
    resume_text: app.resume_text,
    cover_letter_text: app.cover_letter_text ?? "",
    artifact_paths: normalizeArtifacts(app.artifact_paths),
    runs,
  };
}

function latestPositiveRunTs(app: StoredLocalApplication): number | null {
  let latest: number | null = null;
  for (const run of app.runs || []) {
    const rawUpd = (run as unknown as { updated_at?: unknown }).updated_at;
    const candidate = positiveNumOrNull(rawUpd) ?? positiveNumOrNull(run.created_at);
    if (candidate !== null && (latest === null || candidate > latest)) {
      latest = candidate;
    }
  }
  return latest;
}

function positiveHistoricalTs(app: StoredLocalApplication): number | null {
  return (
    positiveNumOrNull(app.updated_at) ??
    positiveNumOrNull(app.created_at) ??
    latestPositiveRunTs(app)
  );
}

function effectiveAppliedAt(app: StoredLocalApplication): number | null {
  return positiveNumOrNull(app.applied_at) ?? positiveHistoricalTs(app);
}

function escapeRegExp(str: string): string {
  return str.replace(/[.*+?^${}()|[\]\\]/g, "\\$&");
}

function keywordFoundInText(termLower: string, textLower: string): boolean {
  const needle = termLower.trim();
  if (!needle || !textLower) return false;
  const pattern = new RegExp(`(?:^|[^a-z0-9+#])${escapeRegExp(needle)}(?:[^a-z0-9+#]|$)`, "i");
  return pattern.test(textLower);
}

function gapMatchesProof(labelLower: string, blobLower: string, skillsLower: string[]): boolean {
  return (
    keywordFoundInText(labelLower, blobLower) ||
    skillsLower.some((sk) => keywordFoundInText(sk, labelLower))
  );
}

function extractGapTerms(result: OptimizationResult | null): Set<string> {
  const terms = new Set<string>();
  if (!result || typeof result !== "object") return terms;
  const reqMatches = result.requirement_matches;
  if (Array.isArray(reqMatches) && reqMatches.length > 0) {
    for (const row of reqMatches) {
      if (!row || !Array.isArray(row.missing)) continue;
      for (const m of row.missing) {
        const norm = String(m || "").trim().toLowerCase().replace(/\s+/g, " ");
        if (norm) terms.add(norm);
      }
    }
    return terms;
  }
  const gapPotentials = result.gap_potentials;
  if (Array.isArray(gapPotentials)) {
    for (const g of gapPotentials) {
      const norm = String(g?.label || "").trim().toLowerCase().replace(/\s+/g, " ");
      if (norm) terms.add(norm);
    }
  }
  return terms;
}

function computeFunnel(stageCounts: JourneyInsights["stage_counts"]): NonNullable<JourneyInsights["funnel"]> {
  const offer = stageCounts.offer || 0;
  const interviewing = (stageCounts.interviewing || 0) + offer;
  const applied = (stageCounts.applied || 0) + interviewing;
  const tailored = (stageCounts.tailored || 0) + applied;
  const ratio = (num: number, den: number): number | null =>
    den > 0 ? Math.round((num / den) * 1000) / 1000 : null;
  return {
    tailored,
    applied,
    interviewing,
    offer,
    tailored_to_applied: ratio(applied, tailored),
    applied_to_interviewing: ratio(interviewing, applied),
    interviewing_to_offer: ratio(offer, interviewing),
  };
}

function pruneOldestApplications(state: LocalWorkspaceState): void {
  if (state.applications.length <= MAX_LOCAL_APPLICATIONS) return;
  state.applications.sort((a, b) => b.updated_at - a.updated_at || b.id - a.id);
  const removed = state.applications.splice(MAX_LOCAL_APPLICATIONS);
  const removedIds = new Set(removed.map((a) => a.id));
  for (const item of state.proof_items) {
    if (item.source_app_id !== null && removedIds.has(item.source_app_id)) {
      item.source_app_id = null;
    }
  }
  state.debriefs = state.debriefs.filter((d) => !removedIds.has(d.application_id));
}

function pruneProofItems(state: LocalWorkspaceState): void {
  if (state.proof_items.length <= MAX_LOCAL_PROOF_ITEMS) return;
  state.proof_items.sort((a, b) => b.updated_at - a.updated_at || b.id - a.id);
  const removed = state.proof_items.splice(MAX_LOCAL_PROOF_ITEMS);
  const removedIds = new Set(removed.map((p) => p.id));
  for (const plan of state.gap_plans) {
    if (plan.graduated_proof_id !== null && removedIds.has(plan.graduated_proof_id)) {
      plan.graduated_proof_id = null;
    }
  }
}

export async function listLocalApplicationsPage(params?: {
  limit?: number;
  offset?: number;
  status?: string;
}): Promise<PaginatedApplicationsResponse> {
  const state = await readState();
  const limit = Math.min(200, Math.max(1, params?.limit ?? 50));
  const offset = Math.max(0, params?.offset ?? 0);
  const filter = params?.status;
  const filtered = state.applications.filter((a) => {
    if (!filter) return true;
    if (filter === "tailored" || filter === "active") {
      return a.status === "tailored" || a.status === "active";
    }
    return a.status === filter;
  });
  filtered.sort((a, b) => b.updated_at - a.updated_at || b.id - a.id);
  const slice = filtered.slice(offset, offset + limit).map(toSummary);
  return {
    applications: slice,
    pagination: {
      limit,
      offset,
      total_items: filtered.length,
      has_more: offset + slice.length < filtered.length,
    },
  };
}

export async function getLocalApplication(appId: number): Promise<ApplicationDetail | null> {
  const state = await readState();
  const found = state.applications.find((a) => a.id === appId);
  return found ? toDetail(found) : null;
}

export async function createLocalApplicationBookmark(payload: {
  title?: string;
  job_text: string;
  note?: string;
}): Promise<{ application: ApplicationSummary; created: boolean }> {
  const jobText = payload.job_text || "";
  const jdHash = await hashText(jobText);
  return withWriteLock(async () => {
    const state = await readState();
    const existing = state.applications.find(
      (a) => a.jd_hash === jdHash && a.resume_hash === "",
    );
    if (existing) {
      return { application: toSummary(existing), created: false };
    }
    const now = Date.now() / 1000;
    const app: StoredLocalApplication = {
      id: state.nextAppId++,
      jd_hash: jdHash,
      resume_hash: "",
      title: (payload.title || "").trim().slice(0, 120) || titleFrom(jobText),
      job_text: jobText,
      resume_text: "",
      status: "saved",
      note: (payload.note || "").slice(0, 1000),
      company_values: "",
      applied_at: null,
      created_at: now,
      updated_at: now,
      cover_letter_text: "",
      artifact_paths: [],
      runs: [],
    };
    state.applications.push(app);
    pruneOldestApplications(state);
    await activeDriver().write(state);
    return { application: toSummary(app), created: true };
  });
}

export async function updateLocalApplication(
  appId: number,
  patch: { status?: ChapterStage | "active" | "rejected"; note?: string; company_values?: string },
): Promise<ApplicationSummary | null> {
  if (patch.status !== undefined && !ALLOWED_STATUSES.has(patch.status)) {
    throw new LocalStoreError(400, "INVALID_INPUT", `Unsupported application status: ${patch.status}`);
  }
  return withWriteLock(async () => {
    const state = await readState();
    const app = state.applications.find((a) => a.id === appId);
    if (!app) return null;
    const now = Date.now() / 1000;
    let stampedAppliedAt = false;
    if (app.applied_at === null && MILESTONE_STATUSES.has(app.status)) {
      const fallbackTs = positiveHistoricalTs(app);
      if (fallbackTs !== null) {
        app.applied_at = fallbackTs;
      }
      stampedAppliedAt = true;
    }
    if (patch.status !== undefined) {
      app.status = patch.status;
      if (MILESTONE_STATUSES.has(patch.status) && !stampedAppliedAt && app.applied_at === null) {
        app.applied_at = now;
      }
    }
    if (patch.note !== undefined) {
      app.note = patch.note.slice(0, 1000);
    }
    if (patch.company_values !== undefined) {
      app.company_values = patch.company_values.slice(0, 1500);
    }
    app.updated_at = now;
    await activeDriver().write(state);
    return toSummary(app);
  });
}

export async function deleteLocalApplication(appId: number): Promise<boolean> {
  return withWriteLock(async () => {
    const state = await readState();
    const idx = state.applications.findIndex((a) => a.id === appId);
    if (idx === -1) return false;
    state.applications.splice(idx, 1);
    for (const item of state.proof_items) {
      if (item.source_app_id === appId) item.source_app_id = null;
    }
    state.debriefs = state.debriefs.filter((d) => d.application_id !== appId);
    await activeDriver().write(state);
    return true;
  });
}

export async function recordLocalApplicationAttempt(
  jobText: string,
  resumeText: string,
  session: string,
  result: Partial<OptimizationResult> & Record<string, unknown>,
  options?: { application_id?: number | null },
): Promise<{ app_id: number; run_id: number }> {
  const cleanJob = jobText || "";
  const cleanResume = resumeText || "";
  const [jdHash, resumeHash] = await Promise.all([hashText(cleanJob), hashText(cleanResume)]);
  return withWriteLock(async () => {
    const state = await readState();
    const now = Date.now() / 1000;
    const explicitId = positiveIntOrNull(options?.application_id);
    let target =
      (explicitId !== null ? state.applications.find((a) => a.id === explicitId) : undefined) ??
      state.applications.find((a) => a.jd_hash === jdHash && a.resume_hash === resumeHash) ??
      state.applications
        .filter((a) => a.jd_hash === jdHash && a.resume_hash === "" && a.status === "saved")
        .sort((a, b) => b.updated_at - a.updated_at || b.id - a.id)[0];

    const coverLetterText = typeof result.cover_letter === "string" ? result.cover_letter : "";
    const artifacts = normalizeArtifacts(result.artifacts);
    let app: StoredLocalApplication;

    if (!target) {
      app = {
        id: state.nextAppId++,
        jd_hash: jdHash,
        resume_hash: resumeHash,
        title: titleFrom(cleanJob),
        job_text: cleanJob,
        resume_text: cleanResume,
        status: "tailored",
        note: "",
        company_values: "",
        applied_at: null,
        created_at: now,
        updated_at: now,
        cover_letter_text: coverLetterText,
        artifact_paths: artifacts,
        runs: [],
      };
      state.applications.push(app);
    } else {
      const collision = state.applications.find(
        (a) => a.jd_hash === jdHash && a.resume_hash === resumeHash && a.id !== target!.id,
      );
      if (collision) {
        app = collision;
        if (!app.note) app.note = target.note || "";
        if (!app.company_values) app.company_values = target.company_values || "";
      } else {
        app = target;
        app.jd_hash = jdHash;
        app.resume_hash = resumeHash;
        app.job_text = cleanJob;
        app.resume_text = cleanResume;
      }
      if (app.applied_at === null && MILESTONE_STATUSES.has(app.status)) {
        const frozen = positiveHistoricalTs(app);
        if (frozen !== null) app.applied_at = frozen;
      }
      if (app.status === "saved") app.status = "tailored";
      app.updated_at = now;
      if (coverLetterText) app.cover_letter_text = coverLetterText;
      app.artifact_paths = artifacts;
      if (collision && target.resume_hash === "") {
        for (const item of state.proof_items) {
          if (item.source_app_id === target.id) item.source_app_id = app.id;
        }
        for (const d of state.debriefs) {
          if (d.application_id === target.id) d.application_id = app.id;
        }
        state.applications = state.applications.filter((a) => a.id !== target!.id);
      }
    }

    const run: ApplicationRun = {
      id: state.nextRunId++,
      session: cleanStr(session, 128),
      score: typeof result.score === "number" && Number.isFinite(result.score) ? result.score : 0,
      ats_percentage:
        typeof result.ats_percentage === "number" && Number.isFinite(result.ats_percentage)
          ? result.ats_percentage
          : 0,
      llm_score:
        typeof result.llm_quality_score === "number" && Number.isFinite(result.llm_quality_score)
          ? result.llm_quality_score
          : typeof result.llm_score === "number" && Number.isFinite(result.llm_score)
            ? result.llm_score
            : 0,
      review_failed: result.review_failed ? 1 : 0,
      created_at: now,
      result: stripRunResult(result),
    };
    app.runs = [run, ...(Array.isArray(app.runs) ? app.runs : [])]
      .sort((a, b) => b.created_at - a.created_at || b.id - a.id)
      .slice(0, MAX_RUNS_PER_APP);

    pruneOldestApplications(state);
    await activeDriver().write(state);
    return { app_id: app.id, run_id: run.id };
  });
}

export async function getLocalJourneyInsights(): Promise<JourneyInsights> {
  const state = await readState();
  const now = Date.now() / 1000;
  const weekCutoff = now - 7 * 86400;
  const followupCutoff = now - FOLLOWUP_NUDGE_DAYS * 86400;

  let crafted7d = 0;
  let applied7d = 0;
  let activeChapters = 0;
  const stageCounts: JourneyInsights["stage_counts"] = {
    saved: 0,
    tailored: 0,
    applied: 0,
    interviewing: 0,
    offer: 0,
    archived: 0,
  };
  const overdue: NonNullable<JourneyInsights["overdue_followups"]> = [];
  const gapCounts = new Map<string, number>();
  const gapRoles = new Map<string, string[]>();

  const orderedApps = [...state.applications].sort(
    (a, b) => b.updated_at - a.updated_at || b.id - a.id,
  );
  for (const app of orderedApps) {
    if (app.status !== "archived" && app.status !== "rejected") {
      activeChapters += 1;
    }
    const bucket = app.status === "active" ? "tailored" : app.status;
    if (bucket in stageCounts) {
      stageCounts[bucket as keyof JourneyInsights["stage_counts"]] += 1;
    }
    if (typeof app.applied_at === "number" && app.applied_at >= weekCutoff) {
      applied7d += 1;
    }
    const runs = Array.isArray(app.runs) ? app.runs : [];
    for (const r of runs) {
      if (r.created_at >= weekCutoff) crafted7d += 1;
    }
    if (app.status === "applied") {
      const eff = effectiveAppliedAt(app);
      if (eff !== null && eff <= followupCutoff) {
        overdue.push({
          application_id: app.id,
          title: app.title.trim() || "(untitled posting)",
          applied_at: eff,
          days_since_applied: Math.max(
            FOLLOWUP_NUDGE_DAYS,
            Math.floor((now - eff) / 86400),
          ),
          note: app.note ?? "",
        });
      }
    }
    if (app.status !== "archived" && runs.length > 0) {
      const latest = [...runs].sort((a, b) => b.created_at - a.created_at || b.id - a.id)[0];
      const title = app.title.trim();
      for (const skill of extractGapTerms(latest.result)) {
        gapCounts.set(skill, (gapCounts.get(skill) ?? 0) + 1);
        const list = gapRoles.get(skill) ?? [];
        if (title && !list.includes(title) && list.length < 3) {
          list.push(title);
          gapRoles.set(skill, list);
        }
      }
    }
  }

  overdue.sort((a, b) => a.applied_at - b.applied_at || a.application_id - b.application_id);
  const matchers = state.proof_items.map((item) => ({
    blobLower: `${item.title} ${item.story} ${item.skills.join(" ")}`.toLowerCase(),
    skillsLower: item.skills.map((s) => s.toLowerCase()).filter(Boolean),
  }));
  const fieldGaps = Array.from(gapCounts.entries())
    .sort((a, b) => b[1] - a[1] || a[0].localeCompare(b[0]))
    .slice(0, MAX_FIELD_GAPS)
    .map(([skill, roleCount]) => ({
      skill,
      role_count: roleCount,
      example_roles: gapRoles.get(skill) ?? [],
      covered_in_vault: matchers.some((m) =>
        gapMatchesProof(skill, m.blobLower, m.skillsLower),
      ),
    }));

  const funnel = computeFunnel(stageCounts);
  const existingAppIds = new Set<number>();
  const offerAppIds = new Set<number>();
  for (const app of state.applications) {
    existingAppIds.add(app.id);
    if (app.status === "offer") offerAppIds.add(app.id);
  }
  const allDebriefs = state.debriefs.filter((d) => existingAppIds.has(d.application_id));
  const roundSummary = summarizeDebriefRounds(allDebriefs, offerAppIds);

  return {
    weekly_effort: {
      crafted_7d: crafted7d,
      applied_7d: applied7d,
      stories_total: state.proof_items.length,
      active_chapters: activeChapters,
    },
    stage_counts: stageCounts,
    field_gaps: fieldGaps,
    overdue_followups: overdue.slice(0, MAX_OVERDUE_FOLLOWUPS),
    funnel,
    diagnostic: computeFunnelDiagnostic({
      tailored: funnel.tailored,
      applied: funnel.applied,
      interviewing: funnel.interviewing,
      offer: funnel.offer,
      screenApps: roundSummary.screenApps,
      advancedFromScreenApps: roundSummary.advancedFromScreenApps,
      stumpedCount: roundSummary.stumpedCount,
    }),
  };
}

export async function getLocalInsightsAnalytics(
  range: InsightsRange = "1y",
  bucket: InsightsBucket = "month",
): Promise<InsightsAnalyticsResponse> {
  const state = await readState();
  const existingAppIds = new Set<number>(state.applications.map((app) => app.id));
  return computeInsightsAnalytics(
    {
      applications: state.applications.map((app) => ({
        ...app,
        effective_applied_at: effectiveAppliedAt(app),
      })),
      proof_items: state.proof_items,
      debriefs: state.debriefs
        .filter((d) => existingAppIds.has(d.application_id))
        .map((d) => ({
          application_id: d.application_id,
          round_label: d.round_label,
          created_at: d.created_at,
          questions: d.questions.map((q) => ({
            category: q.category,
            stumped_me: q.stumped_me,
            better_next_time: q.better_next_time,
          })),
        })),
    },
    range,
    bucket,
  );
}

function normalizeDebriefQuestions(raw: unknown): DebriefQuestionEntry[] {
  if (!Array.isArray(raw)) return [];
  const out: DebriefQuestionEntry[] = [];
  for (let i = 0; i < Math.min(raw.length, 30); i += 1) {
    const entry = raw[i];
    if (!isPlainRecord(entry)) continue;
    const prompt = cleanStr(entry.prompt, 500).trim();
    if (!prompt) continue;
    const rawCat = typeof entry.category === "string" ? entry.category.trim().toLowerCase() : "technical";
    const category: DebriefQuestionCategory = ALLOWED_DEBRIEF_CATEGORIES.has(rawCat as DebriefQuestionCategory)
      ? (rawCat as DebriefQuestionCategory)
      : "technical";
    const tagsRaw = Array.isArray(entry.tags) ? entry.tags : [];
    const seenTags = new Set<string>();
    const tags: string[] = [];
    for (const t of tagsRaw) {
      if (typeof t !== "string") continue;
      const cleaned = t.trim().slice(0, 40);
      if (cleaned && !seenTags.has(cleaned.toLowerCase())) {
        seenTags.add(cleaned.toLowerCase());
        tags.push(cleaned);
        if (tags.length >= 8) break;
      }
    }
    out.push({
      id: cleanStr(entry.id, 64) || `q-${i + 1}`,
      prompt,
      category,
      stumped_me: Boolean(entry.stumped_me),
      my_answer: cleanStr(entry.my_answer, 2000).trim(),
      better_next_time: cleanStr(entry.better_next_time || entry.better_answer, 2000).trim(),
      tags,
    });
  }
  return out;
}

function normalizeVaultIds(raw: unknown): number[] {
  if (!Array.isArray(raw)) return [];
  const out: number[] = [];
  const seen = new Set<number>();
  for (const val of raw) {
    const id = positiveIntOrNull(val);
    if (id !== null && !seen.has(id)) {
      seen.add(id);
      out.push(id);
      if (out.length >= 30) break;
    }
  }
  return out;
}

export async function listLocalDebriefs(appId: number): Promise<InterviewDebrief[]> {
  const state = await readState();
  if (!state.applications.some((a) => a.id === appId)) {
    throw new LocalStoreError(404, "UNKNOWN_APPLICATION", "Unknown application.");
  }
  return state.debriefs
    .filter((d) => d.application_id === appId)
    .sort((a, b) => b.updated_at - a.updated_at || b.id - a.id);
}

export async function createLocalDebrief(
  appId: number,
  payload: DebriefCreatePayload,
): Promise<InterviewDebrief> {
  return withWriteLock(async () => {
    const state = await readState();
    if (!state.applications.some((a) => a.id === appId)) {
      throw new LocalStoreError(404, "UNKNOWN_APPLICATION", "Unknown application.");
    }
    const now = Date.now() / 1000;
    const item: InterviewDebrief = {
      id: state.nextDebriefId++,
      application_id: appId,
      round_label: cleanStr(payload.round_label, 80).trim(),
      interviewed_at: positiveNumOrNull(payload.interviewed_at),
      interviewer_names: cleanStr(payload.interviewer_names, 200).trim(),
      raw_thoughts: cleanStr(payload.raw_thoughts, 6000).trim(),
      questions: normalizeDebriefQuestions(payload.questions),
      landed_vault_ids: normalizeVaultIds(payload.landed_vault_ids),
      flat_vault_ids: normalizeVaultIds(payload.flat_vault_ids),
      next_step_note: cleanStr(payload.next_step_note, 600).trim(),
      created_at: now,
      updated_at: now,
    };
    state.debriefs.push(item);
    if (state.debriefs.length > MAX_LOCAL_DEBRIEFS) {
      state.debriefs.sort((a, b) => b.updated_at - a.updated_at || b.id - a.id);
      state.debriefs = state.debriefs.slice(0, MAX_LOCAL_DEBRIEFS);
    }
    await activeDriver().write(state);
    return item;
  });
}

export async function updateLocalDebrief(
  debriefId: number,
  patch: DebriefUpdatePayload,
): Promise<InterviewDebrief | null> {
  return withWriteLock(async () => {
    const state = await readState();
    const item = state.debriefs.find((d) => d.id === debriefId);
    if (!item) return null;
    if (patch.round_label !== undefined) item.round_label = cleanStr(patch.round_label, 80).trim();
    if (patch.interviewed_at !== undefined) {
      item.interviewed_at = positiveNumOrNull(patch.interviewed_at);
    }
    if (patch.interviewer_names !== undefined) {
      item.interviewer_names = cleanStr(patch.interviewer_names, 200).trim();
    }
    if (patch.raw_thoughts !== undefined) item.raw_thoughts = cleanStr(patch.raw_thoughts, 6000).trim();
    if (patch.questions !== undefined) item.questions = normalizeDebriefQuestions(patch.questions);
    if (patch.landed_vault_ids !== undefined) {
      item.landed_vault_ids = normalizeVaultIds(patch.landed_vault_ids);
    }
    if (patch.flat_vault_ids !== undefined) {
      item.flat_vault_ids = normalizeVaultIds(patch.flat_vault_ids);
    }
    if (patch.next_step_note !== undefined) {
      item.next_step_note = cleanStr(patch.next_step_note, 600).trim();
    }
    item.updated_at = Date.now() / 1000;
    await activeDriver().write(state);
    return item;
  });
}

export async function deleteLocalDebrief(debriefId: number): Promise<boolean> {
  return withWriteLock(async () => {
    const state = await readState();
    const idx = state.debriefs.findIndex((d) => d.id === debriefId);
    if (idx === -1) return false;
    state.debriefs.splice(idx, 1);
    await activeDriver().write(state);
    return true;
  });
}

export async function listLocalDebriefQuestions(params?: {
  stumped_only?: boolean;
  category?: string;
  q?: string;
}): Promise<QuestionBankItem[]> {
  const state = await readState();
  const appTitles = new Map<number, string>();
  for (const a of state.applications) {
    appTitles.set(a.id, a.title.trim() || "Untitled chapter");
  }
  const catFilter = (params?.category || "").trim().toLowerCase();
  const query = (params?.q || "").trim().toLowerCase();
  const sorted = [...state.debriefs].sort(
    (a, b) => b.updated_at - a.updated_at || b.id - a.id,
  );
  const out: QuestionBankItem[] = [];
  for (const d of sorted) {
    const appTitle = appTitles.get(d.application_id) ?? "Untitled chapter";
    for (const entry of d.questions ?? []) {
      const prompt = (entry.prompt || "").trim();
      if (!prompt) continue;
      const better = String(
        entry.better_next_time || (entry as unknown as Record<string, unknown>).better_answer || "",
      ).trim();
      if (params?.stumped_only && !entry.stumped_me) continue;
      if (catFilter && entry.category !== catFilter) continue;
      if (query) {
        const hay = [
          prompt,
          entry.my_answer,
          better,
          appTitle,
          d.round_label,
          ...(entry.tags ?? []),
        ]
          .join(" ")
          .toLowerCase();
        if (!hay.includes(query)) continue;
      }
      out.push({
        debrief_id: d.id,
        application_id: d.application_id,
        application_title: appTitle,
        round_label: d.round_label,
        interviewed_at: d.interviewed_at,
        updated_at: d.updated_at,
        ...entry,
        better_next_time: better,
      });
    }
  }
  return out;
}

export async function getLocalRecentWeakSpots(limit = 5): Promise<string[]> {
  const cap = Math.max(0, Math.min(5, Math.floor(limit)));
  if (cap === 0) return [];
  const items = await listLocalDebriefQuestions({ stumped_only: true });
  const out: string[] = [];
  const seen = new Set<string>();
  for (const item of items) {
    const prompt = item.prompt.trim().slice(0, 240);
    const key = prompt.toLowerCase();
    if (prompt && !seen.has(key)) {
      seen.add(key);
      out.push(prompt);
      if (out.length >= cap) break;
    }
  }
  return out;
}

export async function listLocalVaultItems(params?: {
  q?: string;
  skill?: string;
}): Promise<ProofItem[]> {
  const state = await readState();
  const q = (params?.q || "").trim().toLowerCase();
  const skill = (params?.skill || "").trim().toLowerCase();
  return state.proof_items
    .filter((item) => {
      if (q) {
        const blob = `${item.title} ${item.story} ${item.project_tag ?? ""} ${item.skills.join(" ")}`.toLowerCase();
        if (!blob.includes(q)) return false;
      }
      if (skill) {
        if (!item.skills.some((s) => s.toLowerCase() === skill)) return false;
      }
      return true;
    })
    .sort((a, b) => b.updated_at - a.updated_at || b.id - a.id);
}

export async function getLocalVaultItemsByIds(itemIds: number[]): Promise<ProofItem[]> {
  if (!itemIds.length) return [];
  const state = await readState();
  const idSet = new Set(itemIds);
  return state.proof_items.filter((item) => idSet.has(item.id));
}

export async function createLocalVaultItem(payload: {
  title: string;
  story: string;
  skills: string[];
  story_lens?: StoryLens;
  happened_at?: number | null;
  project_tag?: string;
  evidence_url?: string;
  source_app_id?: number | null;
}): Promise<ProofItem> {
  const title = (payload.title || "").trim().slice(0, 120);
  const story = (payload.story || "").trim().slice(0, 4000);
  if (!title || !story) {
    throw new LocalStoreError(400, "INVALID_INPUT", "Title and story are required.");
  }
  if (payload.story_lens !== undefined && !ALLOWED_LENSES.has(payload.story_lens)) {
    throw new LocalStoreError(422, "VALIDATION_ERROR", "Unsupported story lens.");
  }
  const urlCheck = validateEvidenceUrl(payload.evidence_url);
  if (!urlCheck.ok) {
    throw new LocalStoreError(422, "VALIDATION_ERROR", urlCheck.error);
  }
  const lens: StoryLens = payload.story_lens ?? "";
  const happenedAt = positiveNumOrNull(payload.happened_at);
  const projectTag = cleanStr(payload.project_tag, MAX_PROJECT_TAG_LEN).trim();
  const sourceAppId = payload.source_app_id === undefined ? null : payload.source_app_id;
  return withWriteLock(async () => {
    const state = await readState();
    if (sourceAppId !== null && !state.applications.some((a) => a.id === sourceAppId)) {
      throw new LocalStoreError(404, "UNKNOWN_APPLICATION", "Unknown application.");
    }
    const existing = state.proof_items.find(
      (p) => p.title.trim() === title && p.story.trim() === story,
    );
    if (existing) return existing;
    const now = Date.now() / 1000;
    const item: ProofItem = {
      id: state.nextProofId++,
      title,
      story,
      skills: normalizeSkills(payload.skills),
      story_lens: lens,
      happened_at: happenedAt,
      project_tag: projectTag,
      evidence_url: urlCheck.url,
      source_app_id: sourceAppId,
      created_at: now,
      updated_at: now,
    };
    state.proof_items.push(item);
    pruneProofItems(state);
    await activeDriver().write(state);
    return item;
  });
}

export async function updateLocalVaultItem(
  itemId: number,
  patch: Partial<{
    title: string;
    story: string;
    skills: string[];
    story_lens: StoryLens;
    happened_at: number | null;
    project_tag: string;
    evidence_url: string;
    source_app_id: number | null;
  }>,
): Promise<ProofItem | null> {
  if (patch.evidence_url !== undefined) {
    const urlCheck = validateEvidenceUrl(patch.evidence_url);
    if (!urlCheck.ok) {
      throw new LocalStoreError(422, "VALIDATION_ERROR", urlCheck.error);
    }
  }
  return withWriteLock(async () => {
    const state = await readState();
    const item = state.proof_items.find((p) => p.id === itemId);
    if (!item) return null;
    if (patch.source_app_id !== undefined && patch.source_app_id !== null) {
      if (!state.applications.some((a) => a.id === patch.source_app_id)) {
        throw new LocalStoreError(404, "UNKNOWN_APPLICATION", "Unknown application.");
      }
      item.source_app_id = patch.source_app_id;
    } else if (patch.source_app_id === null) {
      item.source_app_id = null;
    }
    if (patch.title !== undefined) {
      const next = patch.title.trim().slice(0, 120);
      if (!next) throw new LocalStoreError(400, "INVALID_INPUT", "Title must not be empty.");
      item.title = next;
    }
    if (patch.story !== undefined) {
      const next = patch.story.trim().slice(0, 4000);
      if (!next) throw new LocalStoreError(400, "INVALID_INPUT", "Story must not be empty.");
      item.story = next;
    }
    if (patch.skills !== undefined) {
      item.skills = normalizeSkills(patch.skills);
    }
    if (patch.story_lens !== undefined) {
      if (!ALLOWED_LENSES.has(patch.story_lens)) {
        throw new LocalStoreError(422, "VALIDATION_ERROR", "Unsupported story lens.");
      }
      item.story_lens = patch.story_lens;
    }
    if (patch.happened_at !== undefined) {
      item.happened_at = positiveNumOrNull(patch.happened_at);
    }
    if (patch.project_tag !== undefined) {
      item.project_tag = cleanStr(patch.project_tag, MAX_PROJECT_TAG_LEN).trim();
    }
    if (patch.evidence_url !== undefined) {
      const checked = validateEvidenceUrl(patch.evidence_url);
      item.evidence_url = checked.ok ? checked.url : "";
    }
    item.updated_at = Date.now() / 1000;
    await activeDriver().write(state);
    return item;
  });
}

export async function deleteLocalVaultItem(itemId: number): Promise<boolean> {
  return withWriteLock(async () => {
    const state = await readState();
    const idx = state.proof_items.findIndex((p) => p.id === itemId);
    if (idx === -1) return false;
    state.proof_items.splice(idx, 1);
    for (const plan of state.gap_plans) {
      if (plan.graduated_proof_id === itemId) {
        plan.graduated_proof_id = null;
      }
    }
    await activeDriver().write(state);
    return true;
  });
}

export async function matchLocalVaultGaps(gapLabels: string[]): Promise<VaultMatchHit[]> {
  if (!gapLabels.length) return [];
  const seen = new Set<string>();
  const cleaned: string[] = [];
  for (const raw of gapLabels) {
    const label = String(raw || "").trim();
    if (!label) continue;
    const key = label.toLowerCase();
    if (seen.has(key)) continue;
    seen.add(key);
    cleaned.push(label);
  }
  if (!cleaned.length) return [];
  const items = await listLocalVaultItems();
  const hits: VaultMatchHit[] = [];
  for (const item of items) {
    const blobLower = `${item.title} ${item.story} ${item.skills.join(" ")}`.toLowerCase();
    const skillsLower = item.skills.map((s) => s.toLowerCase()).filter(Boolean);
    const matched = cleaned.filter((label) =>
      gapMatchesProof(label.toLowerCase(), blobLower, skillsLower),
    );
    if (matched.length > 0) {
      hits.push({ item, matched_gaps: matched });
    }
  }
  hits.sort((a, b) => b.matched_gaps.length - a.matched_gaps.length || b.item.updated_at - a.item.updated_at);
  return hits;
}

export function buildWorkspaceBackupEnvelope(
  applications: ApplicationDetail[],
  proofItems: ProofItem[],
  debriefs: InterviewDebrief[] = [],
): WorkspaceBackupEnvelope {
  return {
    format: "canto-workspace-backup",
    schema_version: 2,
    exported_at: new Date().toISOString(),
    applications: applications.map((app) => ({
      id: app.id,
      title: cleanStr(app.title, 120),
      job_text: cleanStr(app.job_text, 20000),
      resume_text: cleanStr(app.resume_text, 50000),
      status: ALLOWED_STATUSES.has(app.status) ? app.status : "saved",
      note: cleanStr(app.note ?? "", 1000),
      company_values: cleanStr(app.company_values ?? "", 1500),
      applied_at: positiveNumOrNull(app.applied_at),
      created_at: nonNegNum(app.created_at, 0),
      updated_at: nonNegNum(app.updated_at, 0),
      cover_letter_text: cleanStr(app.cover_letter_text ?? "", 20000),
      artifact_paths: normalizeArtifacts(app.artifact_paths),
      runs: (Array.isArray(app.runs) ? app.runs : [])
        .slice(0, MAX_BACKUP_RUNS_PER_APP)
        .map((r, i) => normalizeRun(r, i + 1))
        .filter((r): r is ApplicationRun => r !== null),
    })),
    proof_items: proofItems.slice(0, MAX_BACKUP_PROOF_ITEMS).map((item) => {
      const urlCheck = validateEvidenceUrl(item.evidence_url);
      return {
        id: item.id,
        title: cleanStr(item.title, 120),
        story: cleanStr(item.story, 4000),
        skills: normalizeSkills(item.skills),
        story_lens: item.story_lens && ALLOWED_LENSES.has(item.story_lens) ? item.story_lens : "",
        happened_at: positiveNumOrNull(item.happened_at),
        project_tag: cleanStr(item.project_tag, MAX_PROJECT_TAG_LEN).trim(),
        evidence_url: urlCheck.ok ? urlCheck.url : "",
        source_app_id: positiveIntOrNull(item.source_app_id),
        created_at: nonNegNum(item.created_at, 0),
        updated_at: nonNegNum(item.updated_at, 0),
      };
    }),
    interview_debriefs: debriefs.slice(0, MAX_LOCAL_DEBRIEFS).map((d) => ({
      id: d.id,
      application_id: d.application_id,
      round_label: cleanStr(d.round_label, 80).trim(),
      interviewed_at: positiveNumOrNull(d.interviewed_at),
      interviewer_names: cleanStr(d.interviewer_names, 200).trim(),
      raw_thoughts: cleanStr(d.raw_thoughts, 6000).trim(),
      questions: normalizeDebriefQuestions(d.questions),
      landed_vault_ids: normalizeVaultIds(d.landed_vault_ids),
      flat_vault_ids: normalizeVaultIds(d.flat_vault_ids),
      next_step_note: cleanStr(d.next_step_note, 600).trim(),
      created_at: nonNegNum(d.created_at, 0),
      updated_at: nonNegNum(d.updated_at, 0),
    })),
  };
}

export function parseAndValidateWorkspaceBackup(rawJson: string): WorkspaceBackupEnvelope {
  if (typeof rawJson !== "string" || !rawJson.trim()) {
    throw new LocalStoreError(400, "INVALID_INPUT", "Backup file is empty.");
  }
  if (rawJson.length > MAX_BACKUP_BYTES) {
    throw new LocalStoreError(413, "PAYLOAD_TOO_LARGE", "Backup file exceeds the 15 MB limit.");
  }
  const byteLen =
    typeof TextEncoder !== "undefined"
      ? new TextEncoder().encode(rawJson).byteLength
      : rawJson.length;
  if (byteLen > MAX_BACKUP_BYTES) {
    throw new LocalStoreError(413, "PAYLOAD_TOO_LARGE", "Backup file exceeds the 15 MB limit.");
  }
  let parsed: unknown;
  try {
    parsed = JSON.parse(rawJson, (key, value) =>
      key === "__proto__" || key === "constructor" || key === "prototype" ? undefined : value,
    );
  } catch {
    throw new LocalStoreError(400, "INVALID_INPUT", "Backup file is not valid JSON.");
  }
  if (
    !isPlainRecord(parsed) ||
    parsed.format !== "canto-workspace-backup" ||
    (parsed.schema_version !== 1 && parsed.schema_version !== 2) ||
    !Array.isArray(parsed.applications) ||
    !Array.isArray(parsed.proof_items)
  ) {
    throw new LocalStoreError(400, "INVALID_INPUT", "Unsupported Canto backup format or version.");
  }

  const nowSec = Date.now() / 1000;
  const applications: WorkspaceBackupApplication[] = [];
  for (const rawApp of parsed.applications.slice(0, MAX_LOCAL_APPLICATIONS)) {
    if (!isPlainRecord(rawApp)) continue;
    const jobText = cleanStr(rawApp.job_text, 20000);
    if (!jobText.trim()) continue;
    const statusRaw = typeof rawApp.status === "string" ? rawApp.status : "saved";
    const status = ALLOWED_STATUSES.has(statusRaw) ? statusRaw : "saved";
    const runs = Array.isArray(rawApp.runs)
      ? rawApp.runs
          .map((r, i) => normalizeRun(r, i + 1))
          .filter((r): r is ApplicationRun => r !== null)
          .sort((a, b) => b.created_at - a.created_at || b.id - a.id)
          .slice(0, MAX_BACKUP_RUNS_PER_APP)
      : [];
    applications.push({
      id: positiveIntOrNull(rawApp.id) ?? applications.length + 1,
      title: cleanStr(rawApp.title, 120).trim() || titleFrom(jobText),
      job_text: jobText,
      resume_text: cleanStr(rawApp.resume_text, 50000),
      status,
      note: cleanStr(rawApp.note, 1000),
      company_values: cleanStr(rawApp.company_values, 1500),
      applied_at: positiveNumOrNull(rawApp.applied_at),
      created_at: nonNegNum(rawApp.created_at, nowSec),
      updated_at: nonNegNum(rawApp.updated_at, nowSec),
      cover_letter_text: cleanStr(rawApp.cover_letter_text, 20000),
      artifact_paths: normalizeArtifacts(rawApp.artifact_paths),
      runs,
    });
  }

  const proof_items: ProofItem[] = [];
  for (const rawItem of parsed.proof_items.slice(0, MAX_BACKUP_PROOF_ITEMS)) {
    if (!isPlainRecord(rawItem)) continue;
    const title = cleanStr(rawItem.title, 120).trim();
    const story = cleanStr(rawItem.story, 4000).trim();
    if (!title || !story) continue;
    const rawLens = typeof rawItem.story_lens === "string" ? rawItem.story_lens : "";
    const storyLens: StoryLens = ALLOWED_LENSES.has(rawLens as StoryLens)
      ? (rawLens as StoryLens)
      : "";
    const rawUrl = validateEvidenceUrl(
      typeof rawItem.evidence_url === "string" ? rawItem.evidence_url : "",
    );
    proof_items.push({
      id: positiveIntOrNull(rawItem.id) ?? proof_items.length + 1,
      title,
      story,
      skills: normalizeSkills(rawItem.skills),
      story_lens: storyLens,
      happened_at: positiveNumOrNull(rawItem.happened_at),
      project_tag: cleanStr(rawItem.project_tag, MAX_PROJECT_TAG_LEN).trim(),
      evidence_url: rawUrl.ok ? rawUrl.url : "",
      source_app_id: positiveIntOrNull(rawItem.source_app_id),
      created_at: nonNegNum(rawItem.created_at, nowSec),
      updated_at: nonNegNum(rawItem.updated_at, nowSec),
    });
  }

  const interview_debriefs: InterviewDebrief[] = [];
  if (Array.isArray(parsed.interview_debriefs)) {
    for (const rawDebrief of parsed.interview_debriefs.slice(0, MAX_LOCAL_DEBRIEFS)) {
      if (!isPlainRecord(rawDebrief)) continue;
      const appId = positiveIntOrNull(rawDebrief.application_id);
      if (appId === null) continue;
      interview_debriefs.push({
        id: positiveIntOrNull(rawDebrief.id) ?? interview_debriefs.length + 1,
        application_id: appId,
        round_label: cleanStr(rawDebrief.round_label, 80).trim(),
        interviewed_at: positiveNumOrNull(rawDebrief.interviewed_at),
        interviewer_names: cleanStr(rawDebrief.interviewer_names, 200).trim(),
        raw_thoughts: cleanStr(rawDebrief.raw_thoughts, 6000).trim(),
        questions: normalizeDebriefQuestions(rawDebrief.questions),
        landed_vault_ids: normalizeVaultIds(rawDebrief.landed_vault_ids),
        flat_vault_ids: normalizeVaultIds(rawDebrief.flat_vault_ids),
        next_step_note: cleanStr(rawDebrief.next_step_note, 600).trim(),
        created_at: nonNegNum(rawDebrief.created_at, nowSec),
        updated_at: nonNegNum(rawDebrief.updated_at, nowSec),
      });
    }
  }

  return {
    format: "canto-workspace-backup",
    schema_version: parsed.schema_version,
    exported_at:
      typeof parsed.exported_at === "string"
        ? parsed.exported_at.slice(0, 64)
        : new Date().toISOString(),
    applications,
    proof_items,
    interview_debriefs,
  };
}

export async function exportLocalWorkspaceBackup(): Promise<WorkspaceBackupEnvelope> {
  const state = await readState();
  return buildWorkspaceBackupEnvelope(
    state.applications.map(toDetail),
    state.proof_items,
    state.debriefs,
  );
}

export async function importLocalWorkspaceBackup(
  rawOrEnvelope: string | WorkspaceBackupEnvelope,
): Promise<{ applications_added: number; proof_items_added: number; debriefs_added: number }> {
  const backup =
    typeof rawOrEnvelope === "string"
      ? parseAndValidateWorkspaceBackup(rawOrEnvelope)
      : parseAndValidateWorkspaceBackup(JSON.stringify(rawOrEnvelope));
  const hashedApps = await Promise.all(
    backup.applications.map(async (app) => ({
      app,
      jdHash: await hashText(app.job_text),
      resumeHash: app.resume_text.trim() ? await hashText(app.resume_text) : "",
    })),
  );

  return withWriteLock(async () => {
    const state = await readState();
    const appIdMap = new Map<number, number>();
    const proofIdMap = new Map<number, number>();
    const addedAppIds = new Set<number>();
    const addedProofIds = new Set<number>();
    const addedDebriefIds = new Set<number>();

    for (const { app, jdHash, resumeHash } of hashedApps) {
      const existing = state.applications.find(
        (a) => a.jd_hash === jdHash && a.resume_hash === resumeHash,
      );
      if (existing) {
        appIdMap.set(app.id, existing.id);
        continue;
      }
      const newAppId = state.nextAppId++;
      appIdMap.set(app.id, newAppId);
      const runs = app.runs.slice(0, MAX_RUNS_PER_APP).map((r) => ({ ...r, id: state.nextRunId++ }));
      state.applications.push({
        id: newAppId,
        jd_hash: jdHash,
        resume_hash: resumeHash,
        title: app.title,
        job_text: app.job_text,
        resume_text: app.resume_text,
        status: app.status,
        note: app.note,
        company_values: app.company_values,
        applied_at: app.applied_at,
        created_at: app.created_at,
        updated_at: app.updated_at,
        cover_letter_text: app.cover_letter_text,
        artifact_paths: app.artifact_paths,
        runs,
      });
      addedAppIds.add(newAppId);
    }

    for (const item of backup.proof_items) {
      const existing = state.proof_items.find(
        (p) => p.title.trim() === item.title && p.story.trim() === item.story,
      );
      if (existing) {
        proofIdMap.set(item.id, existing.id);
        continue;
      }
      const newProofId = state.nextProofId++;
      proofIdMap.set(item.id, newProofId);
      const mappedSource =
        item.source_app_id !== null ? (appIdMap.get(item.source_app_id) ?? null) : null;
      state.proof_items.push({
        id: newProofId,
        title: item.title,
        story: item.story,
        skills: item.skills,
        story_lens: item.story_lens,
        happened_at: item.happened_at ?? null,
        project_tag: item.project_tag ?? "",
        evidence_url: item.evidence_url ?? "",
        source_app_id: mappedSource,
        created_at: item.created_at,
        updated_at: item.updated_at,
      });
      addedProofIds.add(newProofId);
    }

    const debriefKey = (
      appId: number,
      roundLabel: string,
      interviewedAt: number | null,
      rawThoughts: string,
      questions: InterviewDebrief["questions"],
    ) =>
      `${appId}\0${roundLabel}\0${interviewedAt ?? ""}\0${rawThoughts}\0${JSON.stringify(questions)}`;

    const seenDebriefs = new Set(
      state.debriefs.map((d) =>
        debriefKey(d.application_id, d.round_label, d.interviewed_at, d.raw_thoughts, d.questions),
      ),
    );

    for (const d of backup.interview_debriefs) {
      const mappedAppId = appIdMap.get(d.application_id);
      if (mappedAppId === undefined) continue;
      const key = debriefKey(
        mappedAppId,
        d.round_label,
        d.interviewed_at,
        d.raw_thoughts,
        d.questions,
      );
      if (seenDebriefs.has(key)) continue;
      seenDebriefs.add(key);
      const remapIds = (ids: number[]) => {
        const out: number[] = [];
        const seen = new Set<number>();
        for (const id of ids) {
          const mapped = proofIdMap.get(id);
          if (mapped !== undefined && !seen.has(mapped)) {
            seen.add(mapped);
            out.push(mapped);
          }
        }
        return out;
      };
      const newDebriefId = state.nextDebriefId++;
      state.debriefs.push({
        id: newDebriefId,
        application_id: mappedAppId,
        round_label: d.round_label,
        interviewed_at: d.interviewed_at,
        interviewer_names: d.interviewer_names,
        raw_thoughts: d.raw_thoughts,
        questions: d.questions,
        landed_vault_ids: remapIds(d.landed_vault_ids),
        flat_vault_ids: remapIds(d.flat_vault_ids),
        next_step_note: d.next_step_note,
        created_at: d.created_at,
        updated_at: d.updated_at,
      });
      addedDebriefIds.add(newDebriefId);
    }

    if (state.debriefs.length > MAX_LOCAL_DEBRIEFS) {
      state.debriefs.sort((a, b) => b.updated_at - a.updated_at || b.id - a.id);
      state.debriefs = state.debriefs.slice(0, MAX_LOCAL_DEBRIEFS);
    }

    pruneOldestApplications(state);
    pruneProofItems(state);
    await activeDriver().write(state);
    return {
      applications_added: state.applications.filter((a) => addedAppIds.has(a.id)).length,
      proof_items_added: state.proof_items.filter((p) => addedProofIds.has(p.id)).length,
      debriefs_added: state.debriefs.filter((d) => addedDebriefIds.has(d.id)).length,
    };
  });
}

export async function clearLocalWorkspace(): Promise<void> {
  await withWriteLock(async () => {
    await activeDriver().clear();
  });
}

function toPublicProfile(
  state: LocalWorkspaceState,
  p: Omit<ResumeProfile, "snapshot_count">,
): ResumeProfile {
  const snapshotCount = state.resume_profile_snapshots.filter((s) => s.profile_id === p.id).length;
  return { ...p, is_default: Boolean(p.is_default), snapshot_count: snapshotCount };
}

function pruneLocalProfileSnapshots(state: LocalWorkspaceState, profileId: number): void {
  const mine = state.resume_profile_snapshots
    .filter((s) => s.profile_id === profileId)
    .sort((a, b) => b.created_at - a.created_at || b.id - a.id);
  if (mine.length <= MAX_SNAPSHOTS_PER_PROFILE) return;
  const keepIds = new Set(mine.slice(0, MAX_SNAPSHOTS_PER_PROFILE).map((s) => s.id));
  state.resume_profile_snapshots = state.resume_profile_snapshots.filter(
    (s) => s.profile_id !== profileId || keepIds.has(s.id),
  );
}

export async function listLocalResumeProfiles(): Promise<ResumeProfile[]> {
  const state = await readState();
  return [...state.resume_profiles]
    .sort((a, b) => {
      const defDiff = Number(Boolean(b.is_default)) - Number(Boolean(a.is_default));
      if (defDiff !== 0) return defDiff;
      return b.updated_at - a.updated_at || b.id - a.id;
    })
    .map((p) => toPublicProfile(state, p));
}

export async function createLocalResumeProfile(
  payload: ResumeProfileCreatePayload,
): Promise<ResumeProfile> {
  const name = String(payload.name ?? "").trim();
  if (!name) throw new LocalStoreError(422, "VALIDATION_ERROR", "Profile name is required.");
  if (name.length > MAX_PROFILE_NAME_LEN) {
    throw new LocalStoreError(
      422,
      "VALIDATION_ERROR",
      `Profile name must be ${MAX_PROFILE_NAME_LEN} characters or fewer.`,
    );
  }
  const targetRole = String(payload.target_role ?? "").trim();
  if (targetRole.length > MAX_PROFILE_TARGET_ROLE_LEN) {
    throw new LocalStoreError(
      422,
      "VALIDATION_ERROR",
      `Target role must be ${MAX_PROFILE_TARGET_ROLE_LEN} characters or fewer.`,
    );
  }
  const resumeText = String(payload.resume_text ?? "").trim();
  if (!resumeText) throw new LocalStoreError(422, "VALIDATION_ERROR", "Resume text is required.");
  if (resumeText.length > MAX_PROFILE_RESUME_CHARS) {
    throw new LocalStoreError(
      422,
      "VALIDATION_ERROR",
      `Resume text must be ${MAX_PROFILE_RESUME_CHARS} characters or fewer.`,
    );
  }
  const rawSnapLabel = String(payload.snapshot_label ?? "").trim();
  if (rawSnapLabel.length > MAX_SNAPSHOT_LABEL_LEN) {
    throw new LocalStoreError(
      422,
      "VALIDATION_ERROR",
      `Snapshot label must be ${MAX_SNAPSHOT_LABEL_LEN} characters or fewer.`,
    );
  }
  const snapLabel = rawSnapLabel || "Initial version";

  return withWriteLock(async () => {
    const state = await readState();
    if (state.resume_profiles.length >= MAX_RESUME_PROFILES) {
      throw new LocalStoreError(
        422,
        "VALIDATION_ERROR",
        `You can save up to ${MAX_RESUME_PROFILES} Master Resume profiles.`,
      );
    }
    const now = Date.now() / 1000;
    const makeDefault = state.resume_profiles.length === 0 ? true : Boolean(payload.is_default);
    if (makeDefault) {
      for (const existing of state.resume_profiles) {
        existing.is_default = false;
      }
    }
    const profile: Omit<ResumeProfile, "snapshot_count"> = {
      id: state.nextProfileId++,
      name,
      target_role: targetRole,
      resume_text: resumeText,
      is_default: makeDefault,
      created_at: now,
      updated_at: now,
    };
    state.resume_profiles.push(profile);
    state.resume_profile_snapshots.push({
      id: state.nextSnapshotId++,
      profile_id: profile.id,
      label: snapLabel,
      resume_text: resumeText,
      created_at: now,
    });
    await activeDriver().write(state);
    return toPublicProfile(state, profile);
  });
}

export async function updateLocalResumeProfile(
  profileId: number,
  patch: ResumeProfileUpdatePayload,
): Promise<ResumeProfile> {
  return withWriteLock(async () => {
    const state = await readState();
    const existing = state.resume_profiles.find((p) => p.id === profileId);
    if (!existing) {
      throw new LocalStoreError(404, "UNKNOWN_PROFILE", "Unknown resume profile.");
    }
    if (patch.name !== undefined) {
      const name = String(patch.name).trim();
      if (!name) throw new LocalStoreError(422, "VALIDATION_ERROR", "Profile name cannot be blank.");
      if (name.length > MAX_PROFILE_NAME_LEN) {
        throw new LocalStoreError(
          422,
          "VALIDATION_ERROR",
          `Profile name must be ${MAX_PROFILE_NAME_LEN} characters or fewer.`,
        );
      }
      existing.name = name;
    }
    if (patch.target_role !== undefined) {
      const targetRole = String(patch.target_role).trim();
      if (targetRole.length > MAX_PROFILE_TARGET_ROLE_LEN) {
        throw new LocalStoreError(
          422,
          "VALIDATION_ERROR",
          `Target role must be ${MAX_PROFILE_TARGET_ROLE_LEN} characters or fewer.`,
        );
      }
      existing.target_role = targetRole;
    }
    if (patch.resume_text !== undefined) {
      const resumeText = String(patch.resume_text).trim();
      if (!resumeText) {
        throw new LocalStoreError(422, "VALIDATION_ERROR", "Resume text cannot be blank.");
      }
      if (resumeText.length > MAX_PROFILE_RESUME_CHARS) {
        throw new LocalStoreError(
          422,
          "VALIDATION_ERROR",
          `Resume text must be ${MAX_PROFILE_RESUME_CHARS} characters or fewer.`,
        );
      }
      existing.resume_text = resumeText;
    }
    if (patch.is_default === true) {
      for (const p of state.resume_profiles) {
        p.is_default = p.id === profileId;
      }
    } else if (patch.is_default === false && existing.is_default) {
      const others = state.resume_profiles
        .filter((p) => p.id !== profileId)
        .sort((a, b) => b.updated_at - a.updated_at || b.id - a.id);
      if (others.length > 0) {
        existing.is_default = false;
        others[0].is_default = true;
      }
    }
    const now = Date.now() / 1000;
    existing.updated_at = now;
    if (patch.create_snapshot) {
      const rawSnapLabel = String(patch.snapshot_label ?? "").trim();
      if (rawSnapLabel.length > MAX_SNAPSHOT_LABEL_LEN) {
        throw new LocalStoreError(
          422,
          "VALIDATION_ERROR",
          `Snapshot label must be ${MAX_SNAPSHOT_LABEL_LEN} characters or fewer.`,
        );
      }
      const snapLabel = rawSnapLabel || "Saved snapshot";
      state.resume_profile_snapshots.push({
        id: state.nextSnapshotId++,
        profile_id: existing.id,
        label: snapLabel,
        resume_text: existing.resume_text,
        created_at: now,
      });
      pruneLocalProfileSnapshots(state, existing.id);
    }
    await activeDriver().write(state);
    return toPublicProfile(state, existing);
  });
}

export async function deleteLocalResumeProfile(profileId: number): Promise<{ deleted: number }> {
  return withWriteLock(async () => {
    const state = await readState();
    const idx = state.resume_profiles.findIndex((p) => p.id === profileId);
    if (idx < 0) {
      throw new LocalStoreError(404, "UNKNOWN_PROFILE", "Unknown resume profile.");
    }
    const wasDefault = Boolean(state.resume_profiles[idx].is_default);
    state.resume_profiles.splice(idx, 1);
    state.resume_profile_snapshots = state.resume_profile_snapshots.filter(
      (s) => s.profile_id !== profileId,
    );
    if (wasDefault && state.resume_profiles.length > 0) {
      state.resume_profiles.sort((a, b) => b.updated_at - a.updated_at || b.id - a.id);
      state.resume_profiles[0].is_default = true;
    }
    await activeDriver().write(state);
    return { deleted: profileId };
  });
}

export async function listLocalResumeProfileSnapshots(
  profileId: number,
): Promise<ResumeProfileSnapshot[]> {
  const state = await readState();
  const exists = state.resume_profiles.some((p) => p.id === profileId);
  if (!exists) {
    throw new LocalStoreError(404, "UNKNOWN_PROFILE", "Unknown resume profile.");
  }
  return state.resume_profile_snapshots
    .filter((s) => s.profile_id === profileId)
    .sort((a, b) => b.created_at - a.created_at || b.id - a.id);
}

export async function createLocalResumeProfileSnapshot(
  profileId: number,
  payload: ResumeProfileSnapshotCreatePayload,
): Promise<ResumeProfileSnapshot> {
  return withWriteLock(async () => {
    const state = await readState();
    const existing = state.resume_profiles.find((p) => p.id === profileId);
    if (!existing) {
      throw new LocalStoreError(404, "UNKNOWN_PROFILE", "Unknown resume profile.");
    }
    const text =
      payload.resume_text !== undefined ? String(payload.resume_text).trim() : existing.resume_text;
    if (!text) {
      throw new LocalStoreError(422, "VALIDATION_ERROR", "Snapshot resume text cannot be blank.");
    }
    if (text.length > MAX_PROFILE_RESUME_CHARS) {
      throw new LocalStoreError(
        422,
        "VALIDATION_ERROR",
        `Resume text must be ${MAX_PROFILE_RESUME_CHARS} characters or fewer.`,
      );
    }
    const rawSnapLabel = String(payload.label ?? "").trim();
    if (rawSnapLabel.length > MAX_SNAPSHOT_LABEL_LEN) {
      throw new LocalStoreError(
        422,
        "VALIDATION_ERROR",
        `Snapshot label must be ${MAX_SNAPSHOT_LABEL_LEN} characters or fewer.`,
      );
    }
    const snapLabel = rawSnapLabel || "Saved snapshot";
    const now = Date.now() / 1000;
    const snap: ResumeProfileSnapshot = {
      id: state.nextSnapshotId++,
      profile_id: profileId,
      label: snapLabel,
      resume_text: text,
      created_at: now,
    };
    state.resume_profile_snapshots.push(snap);
    pruneLocalProfileSnapshots(state, profileId);
    await activeDriver().write(state);
    return snap;
  });
}

function normalizeGapMilestones(raw: unknown): GapMilestone[] {
  if (raw === undefined || raw === null) return [];
  if (!Array.isArray(raw)) {
    throw new LocalStoreError(422, "VALIDATION_ERROR", "Milestones must be a list.");
  }
  if (raw.length > MAX_GAP_MILESTONES) {
    throw new LocalStoreError(
      422,
      "VALIDATION_ERROR",
      `You can add up to ${MAX_GAP_MILESTONES} milestones per plan.`,
    );
  }
  const out: GapMilestone[] = [];
  const seenIds = new Set<string>();
  for (let i = 0; i < raw.length; i += 1) {
    const entry = raw[i];
    if (!isPlainRecord(entry)) {
      throw new LocalStoreError(422, "VALIDATION_ERROR", "Each milestone must be an object.");
    }
    if (entry.id !== undefined && typeof entry.id !== "string") {
      throw new LocalStoreError(422, "VALIDATION_ERROR", "Milestone id must be a string.");
    }
    if (entry.done !== undefined && typeof entry.done !== "boolean") {
      throw new LocalStoreError(422, "VALIDATION_ERROR", "Milestone done must be a boolean.");
    }
    const label = String(entry.label ?? "").trim();
    if (!label) {
      throw new LocalStoreError(422, "VALIDATION_ERROR", "Milestone label is required.");
    }
    if (label.length > MAX_GAP_MILESTONE_LABEL_LEN) {
      throw new LocalStoreError(
        422,
        "VALIDATION_ERROR",
        `Milestone label must be ${MAX_GAP_MILESTONE_LABEL_LEN} characters or fewer.`,
      );
    }
    const baseId = String(entry.id ?? "").trim().slice(0, 64) || `m-${i + 1}`;
    let mid = baseId;
    let suffix = 1;
    while (seenIds.has(mid)) {
      suffix += 1;
      mid = `${baseId.slice(0, 58)}-${suffix}`;
    }
    seenIds.add(mid);
    out.push({ id: mid, label, done: Boolean(entry.done) });
  }
  return out;
}

function deriveGapPlanStatus(milestones: ReadonlyArray<GapMilestone>): GapPlanStatus {
  if (milestones.length > 0 && milestones.every((m) => m.done)) return "completed";
  if (milestones.some((m) => m.done)) return "in_progress";
  return "planned";
}

export async function listLocalGapPlans(skill = ""): Promise<GapPlan[]> {
  const state = await readState();
  const skillNorm = (skill || "").trim().toLowerCase();
  const sorted = [...state.gap_plans].sort((a, b) => b.updated_at - a.updated_at || b.id - a.id);
  return skillNorm ? sorted.filter((p) => p.skill.trim().toLowerCase() === skillNorm) : sorted;
}

export async function createLocalGapPlan(payload: GapPlanCreatePayload): Promise<GapPlan> {
  const skill = String(payload.skill ?? "").trim();
  if (!skill) throw new LocalStoreError(422, "VALIDATION_ERROR", "Skill name is required.");
  if (skill.length > MAX_GAP_SKILL_LEN) {
    throw new LocalStoreError(422, "VALIDATION_ERROR", `Skill must be ${MAX_GAP_SKILL_LEN} characters or fewer.`);
  }
  const projectTitle = String(payload.project_title ?? "").trim();
  if (!projectTitle) throw new LocalStoreError(422, "VALIDATION_ERROR", "Project title is required.");
  if (projectTitle.length > MAX_GAP_PROJECT_TITLE_LEN) {
    throw new LocalStoreError(
      422,
      "VALIDATION_ERROR",
      `Project title must be ${MAX_GAP_PROJECT_TITLE_LEN} characters or fewer.`,
    );
  }
  const milestones = normalizeGapMilestones(payload.milestones);
  const urlCheck = validateEvidenceUrl(payload.evidence_url ?? "");
  if (!urlCheck.ok) {
    throw new LocalStoreError(422, "VALIDATION_ERROR", urlCheck.error);
  }
  let status: GapPlanStatus;
  if (payload.status !== undefined) {
    if (!ALLOWED_GAP_STATUSES.has(payload.status)) {
      throw new LocalStoreError(422, "VALIDATION_ERROR", `Unsupported status: ${payload.status}`);
    }
    status = payload.status;
  } else {
    status = deriveGapPlanStatus(milestones);
  }

  return withWriteLock(async () => {
    const state = await readState();
    if (state.gap_plans.length >= MAX_GAP_PLANS) {
      throw new LocalStoreError(422, "VALIDATION_ERROR", `You can keep up to ${MAX_GAP_PLANS} gap plans.`);
    }
    const now = Date.now() / 1000;
    const plan: GapPlan = {
      id: state.nextGapPlanId++,
      skill,
      project_title: projectTitle,
      milestones,
      status,
      graduated_proof_id: null,
      evidence_url: urlCheck.url,
      created_at: now,
      updated_at: now,
    };
    state.gap_plans.push(plan);
    await activeDriver().write(state);
    return plan;
  });
}

export async function updateLocalGapPlan(
  planId: number,
  patch: GapPlanUpdatePayload,
): Promise<GapPlan> {
  return withWriteLock(async () => {
    const state = await readState();
    const existing = state.gap_plans.find((p) => p.id === planId);
    if (!existing) {
      throw new LocalStoreError(404, "UNKNOWN_GAP_PLAN", "Unknown gap plan.");
    }
    if (patch.skill !== undefined) {
      const skill = String(patch.skill).trim();
      if (!skill) throw new LocalStoreError(422, "VALIDATION_ERROR", "Skill name cannot be blank.");
      if (skill.length > MAX_GAP_SKILL_LEN) {
        throw new LocalStoreError(422, "VALIDATION_ERROR", `Skill must be ${MAX_GAP_SKILL_LEN} characters or fewer.`);
      }
      existing.skill = skill;
    }
    if (patch.project_title !== undefined) {
      const title = String(patch.project_title).trim();
      if (!title) throw new LocalStoreError(422, "VALIDATION_ERROR", "Project title cannot be blank.");
      if (title.length > MAX_GAP_PROJECT_TITLE_LEN) {
        throw new LocalStoreError(
          422,
          "VALIDATION_ERROR",
          `Project title must be ${MAX_GAP_PROJECT_TITLE_LEN} characters or fewer.`,
        );
      }
      existing.project_title = title;
    }
    let updatedMilestones: GapMilestone[] | null = null;
    if (patch.milestones !== undefined) {
      updatedMilestones = normalizeGapMilestones(patch.milestones);
      existing.milestones = updatedMilestones;
    }
    if (patch.evidence_url !== undefined) {
      const urlCheck = validateEvidenceUrl(patch.evidence_url);
      if (!urlCheck.ok) {
        throw new LocalStoreError(422, "VALIDATION_ERROR", urlCheck.error);
      }
      existing.evidence_url = urlCheck.url;
    }
    if (patch.status !== undefined) {
      if (!ALLOWED_GAP_STATUSES.has(patch.status)) {
        throw new LocalStoreError(422, "VALIDATION_ERROR", `Unsupported status: ${patch.status}`);
      }
      existing.status = patch.status;
    } else if (updatedMilestones !== null) {
      existing.status = deriveGapPlanStatus(updatedMilestones);
    }
    existing.updated_at = Date.now() / 1000;
    await activeDriver().write(state);
    return { ...existing };
  });
}

export async function deleteLocalGapPlan(planId: number): Promise<{ deleted: number }> {
  return withWriteLock(async () => {
    const state = await readState();
    const idx = state.gap_plans.findIndex((p) => p.id === planId);
    if (idx < 0) {
      throw new LocalStoreError(404, "UNKNOWN_GAP_PLAN", "Unknown gap plan.");
    }
    state.gap_plans.splice(idx, 1);
    await activeDriver().write(state);
    return { deleted: planId };
  });
}

export async function graduateLocalGapPlan(
  planId: number,
  payload: GapPlanGraduatePayload = {},
): Promise<GapPlanGraduateResult> {
  return withWriteLock(async () => {
    const state = await readState();
    const plan = state.gap_plans.find((p) => p.id === planId);
    if (!plan) {
      throw new LocalStoreError(404, "UNKNOWN_GAP_PLAN", "Unknown gap plan.");
    }
    if (plan.graduated_proof_id !== null) {
      const existingProof = state.proof_items.find((p) => p.id === plan.graduated_proof_id);
      if (existingProof) {
        return { plan: { ...plan }, proof_item: { ...existingProof }, created: false };
      }
    }

    let evidenceUrl = plan.evidence_url;
    if (payload.evidence_url !== undefined) {
      const urlCheck = validateEvidenceUrl(payload.evidence_url);
      if (!urlCheck.ok) {
        throw new LocalStoreError(422, "VALIDATION_ERROR", urlCheck.error);
      }
      evidenceUrl = urlCheck.url;
    }
    const title = (String(payload.title ?? "").trim() || plan.project_title).slice(0, 120);
    const doneLabels = plan.milestones.filter((m) => m.done).map((m) => m.label);
    const rawStory = String(payload.story ?? "").trim();
    const story = (
      rawStory ||
      (doneLabels.length > 0
        ? `Completed hands-on ${plan.skill} project: ${plan.project_title}. Milestones completed: ${doneLabels.join("; ")}.`
        : `Completed hands-on ${plan.skill} project: ${plan.project_title}.`)
    ).slice(0, 4000);
    const projectTag = (String(payload.project_tag ?? "").trim() || plan.skill).slice(0, MAX_PROJECT_TAG_LEN);
    const now = Date.now() / 1000;
    const proofItem: ProofItem = {
      id: state.nextProofId++,
      title,
      story,
      skills: [plan.skill],
      story_lens: "brag",
      happened_at: now,
      project_tag: projectTag,
      evidence_url: evidenceUrl,
      source_app_id: null,
      created_at: now,
      updated_at: now,
    };
    state.proof_items.push(proofItem);
    pruneProofItems(state);
    plan.graduated_proof_id = proofItem.id;
    plan.status = "completed";
    plan.evidence_url = evidenceUrl;
    plan.updated_at = now;
    await activeDriver().write(state);
    return { plan: { ...plan }, proof_item: { ...proofItem }, created: true };
  });
}
