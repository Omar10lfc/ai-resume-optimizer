import { isExtension } from "./lib/storage.ts";
import {
  buildReviewPacketFilename,
  type ReviewPacketMode,
  type ReviewPacketResult,
} from "./lib/reviewPacket.ts";
import {
  LocalStoreError,
  MAX_BACKUP_BYTES,
  buildWorkspaceBackupEnvelope,
  clearLocalWorkspace,
  createLocalApplicationBookmark,
  createLocalDebrief,
  createLocalGapPlan,
  createLocalResumeProfile,
  createLocalResumeProfileSnapshot,
  createLocalVaultItem,
  deleteLocalApplication,
  deleteLocalDebrief,
  deleteLocalGapPlan,
  deleteLocalResumeProfile,
  deleteLocalVaultItem,
  exportLocalWorkspaceBackup,
  getLocalApplication,
  getLocalInsightsAnalytics,
  getLocalJourneyInsights,
  getLocalRecentWeakSpots,
  getLocalVaultItemsByIds,
  graduateLocalGapPlan,
  importLocalWorkspaceBackup,
  isSafeArtifactApiPath,
  listLocalApplicationsPage,
  listLocalDebriefQuestions,
  listLocalDebriefs,
  listLocalGapPlans,
  listLocalResumeProfileSnapshots,
  listLocalResumeProfiles,
  listLocalVaultItems,
  matchLocalVaultGaps,
  parseAndValidateWorkspaceBackup,
  recordLocalApplicationAttempt,
  updateLocalApplication,
  updateLocalDebrief,
  updateLocalGapPlan,
  updateLocalResumeProfile,
  updateLocalVaultItem,
} from "./lib/localWorkspaceStore.ts";
import type { WorkspaceBackupEnvelope } from "./lib/localWorkspaceStore.ts";
import {
  cacheGrantedLicenseStatus,
  clearCachedLicenseStatus,
  readCachedLicenseStatus,
} from "./lib/licenseCache.ts";
import type {
  ApiErrorEnvelope,
  ApplicationDetail,
  ApplicationSummary,
  ChapterStage,
  ClassifiedNoteLine,
  DebriefCreatePayload,
  DebriefUpdatePayload,
  GapPlan,
  GapPlanCreatePayload,
  GapPlanGraduatePayload,
  GapPlanGraduateResult,
  GapPlanUpdatePayload,
  InsightsAnalyticsResponse,
  InsightsBucket,
  InsightsRange,
  InterviewDebrief,
  JourneyInsights,
  LatexTemplate,
  LicenseStatus,
  LlmProviderId,
  OptimizationResult,
  PaginatedApplicationsResponse,
  PaperSize,
  ProofItem,
  QuestionBankItem,
  RemotePreference,
  ResumeProfile,
  ResumeProfileCreatePayload,
  ResumeProfileSnapshot,
  ResumeProfileSnapshotCreatePayload,
  ResumeProfileUpdatePayload,
  RunStatusSnapshot,
  Step1DonePayload,
  StoryLens,
  TriagePreferences,
  VaultMatchHit,
  VaultSourceRef,
} from "./types.ts";

export { MAX_BACKUP_BYTES, isSafeArtifactApiPath };
export type { WorkspaceBackupEnvelope };
export type BackendStorageMode = "local_sqlite" | "stateless";

const backendStorageModes = new Map<string, BackendStorageMode>();
let lastKnownBaseUrl = "";
let licenseCacheGen = 0;

function normalizeModeUrl(baseUrl: string): string {
  return (baseUrl || "").trim().replace(/\/+$/, "").toLowerCase();
}

export function setBackendStorageMode(baseUrl: string, mode: BackendStorageMode): void {
  const key = normalizeModeUrl(baseUrl);
  lastKnownBaseUrl = key;
  backendStorageModes.set(key, mode);
}

export function getBackendStorageMode(baseUrl?: string): BackendStorageMode | null {
  const key = baseUrl !== undefined ? normalizeModeUrl(baseUrl) : lastKnownBaseUrl;
  return backendStorageModes.get(key) ?? null;
}

export function isStatelessBackend(baseUrl?: string): boolean {
  return getBackendStorageMode(baseUrl) === "stateless";
}

export function clearBackendStorageModeCache(): void {
  backendStorageModes.clear();
  lastKnownBaseUrl = "";
}

function isDisabledProfileError(err: unknown): boolean {
  return (
    err instanceof ApiError &&
    err.status === 409 &&
    err.code === "CONFLICT" &&
    /profile storage is disabled/i.test(err.message)
  );
}

function wrapLocalError(err: unknown): never {
  if (err instanceof LocalStoreError) {
    throw new ApiError(err.status, err.code, err.message);
  }
  throw err;
}

async function withStatelessFallback<T>(
  baseUrl: string,
  localFn: () => Promise<T>,
  remoteFn: () => Promise<T>,
): Promise<T> {
  if (getBackendStorageMode(baseUrl) === "stateless") {
    return localFn().catch(wrapLocalError);
  }
  try {
    return await remoteFn();
  } catch (err) {
    if (isDisabledProfileError(err)) {
      setBackendStorageMode(baseUrl, "stateless");
      return localFn().catch(wrapLocalError);
    }
    throw err;
  }
}

interface StreamCallbacks<T> {
  onStatus: (message: string, node?: string) => void;
  onWarning?: (message: string) => void;
  onSession?: (session: string) => void;
  onDone?: (data: T) => void;
  onResult?: (data: T) => void;
  onError: (error: string, code?: string) => void;
}

export interface StepRequestOptions {
  idempotencyKey?: string;
  includeDiff?: "original";
  signal?: AbortSignal;
}

export class ApiError extends Error {
  readonly status: number;
  readonly code: string;
  readonly details?: unknown;

  constructor(status: number, code: string, message: string, details?: unknown) {
    super(message);
    this.name = "ApiError";
    this.status = status;
    this.code = code;
    this.details = details;
  }
}

export async function parseApiError(res: Response): Promise<ApiError> {
  let code = res.status === 401 ? "UNAUTHORIZED" : `HTTP_${res.status}`;
  let message = `Request failed with status ${res.status}`;
  let details: unknown;
  try {
    const body = (await res.json()) as Partial<ApiErrorEnvelope> & { detail?: unknown };
    if (body && typeof body === "object") {
      if (body.error && typeof body.error === "object") {
        if (typeof body.error.code === "string" && body.error.code) {
          code = body.error.code;
        }
        if (typeof body.error.message === "string" && body.error.message) {
          message = body.error.message;
        }
        if ("details" in body.error) {
          details = body.error.details;
        }
      } else if (typeof body.detail === "string" && body.detail) {
        message = body.detail;
      } else if (Array.isArray(body.detail) && body.detail.length > 0) {
        const first = body.detail[0] as { loc?: unknown[]; msg?: unknown };
        if (first && typeof first.msg === "string") {
          const loc = Array.isArray(first.loc) ? first.loc.join(".") : "";
          message = loc ? `${loc}: ${first.msg}` : first.msg;
        }
        details = body.detail;
      }
    }
  } catch {
    // Non-JSON error body; keep status fallback message.
  }
  return new ApiError(res.status, code, message, details);
}

export interface ExtensionSettings {
  backendUrl: string;
  appAuthUser: string;
  appAuthPass: string;
  customGroqKey: string;
  licenseKey: string;
  llmProvider?: LlmProviderId;
  llmApiKey?: string;
  llmModel?: string;
  llmBaseUrl?: string;
  paperSize?: PaperSize;
  latexTemplate?: LatexTemplate;
  triagePrefs?: TriagePreferences;
}

export interface ProviderHealth {
  ok: boolean | null;
  message: string;
  url_import?: {
    enabled: boolean;
    allowed_domains: string[];
  };
  /** HTTP-edge limits (Item 8): the character caps + the pipeline timeout,
   * so the UI can show users the allowed counts before they hit a 413. */
  limits?: {
    resume_chars: number;
    job_chars: number;
    notes_chars: number;
    pipeline_timeout_seconds: number;
  };
  license?: {
    required: boolean;
    trial_runs_limit: number;
    checkout_url?: string | null;
    organization_id: string;
    environment: "production" | "sandbox";
  };
  llm?: {
    default_provider: string;
    local_providers_enabled: boolean;
    supported_providers: string[];
  };
  storage?: {
    profile_enabled: boolean;
    mode: BackendStorageMode;
  };
}

const DEFAULT_SETTINGS: ExtensionSettings = {
  backendUrl: typeof chrome !== "undefined" && chrome.runtime?.id ? "http://localhost:8000" : "",
  appAuthUser: "",
  appAuthPass: "",
  customGroqKey: "",
  licenseKey: "",
  llmProvider: "",
  llmApiKey: "",
  llmModel: "",
  llmBaseUrl: "",
  paperSize: "letter",
  latexTemplate: "jake",
  triagePrefs: {
    authorizedCountries: [],
    needsSponsorship: false,
    remotePreference: "any",
    companyBlacklist: [],
  },
};

function normalizeTriagePrefs(raw: unknown): TriagePreferences {
  const empty: TriagePreferences = {
    authorizedCountries: [],
    needsSponsorship: false,
    remotePreference: "any",
    companyBlacklist: [],
  };
  if (!raw || typeof raw !== "object" || Array.isArray(raw)) return empty;
  const obj = raw as Record<string, unknown>;
  const cleanList = (val: unknown, maxItems: number, maxLen: number): string[] => {
    if (!Array.isArray(val)) return [];
    const seen = new Set<string>();
    const out: string[] = [];
    for (const item of val) {
      if (typeof item !== "string") continue;
      const trimmed = item.trim().slice(0, maxLen);
      const key = trimmed.toLowerCase();
      if (!trimmed || seen.has(key)) continue;
      seen.add(key);
      out.push(trimmed);
      if (out.length >= maxItems) break;
    }
    return out;
  };
  const remoteRaw = typeof obj.remotePreference === "string" ? obj.remotePreference : "any";
  const remotePreference: RemotePreference =
    remoteRaw === "remote_only" || remoteRaw === "hybrid_ok" || remoteRaw === "onsite_ok"
      ? remoteRaw
      : "any";
  return {
    authorizedCountries: cleanList(obj.authorizedCountries, 30, 60),
    needsSponsorship: Boolean(obj.needsSponsorship),
    remotePreference,
    companyBlacklist: cleanList(obj.companyBlacklist, 50, 80),
  };
}

export function serializeTriagePrefsForStep1(prefs?: TriagePreferences): string | null {
  const norm = normalizeTriagePrefs(prefs);
  if (
    norm.authorizedCountries.length === 0 &&
    !norm.needsSponsorship &&
    norm.remotePreference === "any" &&
    norm.companyBlacklist.length === 0
  ) {
    return null;
  }
  return JSON.stringify({
    authorized_countries: norm.authorizedCountries,
    needs_sponsorship: norm.needsSponsorship,
    remote_preference: norm.remotePreference,
    company_blacklist: norm.companyBlacklist,
  });
}

export async function getSettings(): Promise<ExtensionSettings> {
  if (isExtension()) {
    try {
      const data = (await chrome.storage.local.get([
        "backendUrl",
        "appAuthUser",
        "appAuthPass",
        "customGroqKey",
        "licenseKey",
        "llmProvider",
        "llmApiKey",
        "llmModel",
        "llmBaseUrl",
        "paperSize",
        "latexTemplate",
        "triagePrefs",
      ])) as Record<string, unknown>;

      const legacyKey = typeof data.customGroqKey === "string" ? data.customGroqKey : "";
      const llmProvider = (typeof data.llmProvider === "string" ? data.llmProvider : "") as LlmProviderId;
      const llmApiKey = typeof data.llmApiKey === "string" && data.llmApiKey ? data.llmApiKey : legacyKey;
      const paperSize: PaperSize = data.paperSize === "a4" ? "a4" : "letter";
      const latexTemplate: LatexTemplate =
        data.latexTemplate === "r3sume-modern" || data.latexTemplate === "r3sume-classic"
          ? data.latexTemplate
          : "jake";
      return {
        backendUrl: typeof data.backendUrl === "string" ? data.backendUrl : DEFAULT_SETTINGS.backendUrl,
        appAuthUser: typeof data.appAuthUser === "string" ? data.appAuthUser : "",
        appAuthPass: typeof data.appAuthPass === "string" ? data.appAuthPass : "",
        customGroqKey: legacyKey,
        licenseKey: typeof data.licenseKey === "string" ? data.licenseKey : "",
        llmProvider,
        llmApiKey,
        llmModel: typeof data.llmModel === "string" ? data.llmModel : "",
        llmBaseUrl: typeof data.llmBaseUrl === "string" ? data.llmBaseUrl : "",
        paperSize,
        latexTemplate,
        triagePrefs: normalizeTriagePrefs(data.triagePrefs),
      };
    } catch {
      // fallback
    }
  }

  // Web browser fallback to localStorage
  try {
    const raw = localStorage.getItem("resume_optimizer_settings");
    if (raw) {
      const parsed = { ...DEFAULT_SETTINGS, ...JSON.parse(raw) } as ExtensionSettings;
      if (!parsed.llmApiKey && parsed.customGroqKey) {
        parsed.llmApiKey = parsed.customGroqKey;
      }
      parsed.paperSize = parsed.paperSize === "a4" ? "a4" : "letter";
      parsed.latexTemplate =
        parsed.latexTemplate === "r3sume-modern" || parsed.latexTemplate === "r3sume-classic"
          ? parsed.latexTemplate
          : "jake";
      parsed.triagePrefs = normalizeTriagePrefs(parsed.triagePrefs);
      return parsed;
    }
  } catch {
    // fallback
  }

  return DEFAULT_SETTINGS;
}

export async function saveSettings(settings: Partial<ExtensionSettings>): Promise<void> {
  const current = await getSettings();
  const updated = { ...current, ...settings };
  const keyChanged =
    settings.licenseKey !== undefined &&
    settings.licenseKey.trim() !== current.licenseKey.trim();

  if (isExtension()) {
    await chrome.storage.local.set(updated);
  } else {
    try {
      localStorage.setItem("resume_optimizer_settings", JSON.stringify(updated));
    } catch {
      // ignore
    }
  }

  if (keyChanged) {
    licenseCacheGen += 1;
    await clearCachedLicenseStatus();
  }

  // MV3 least privilege: a cloud backend origin is an OPTIONAL host
  // permission. Ask for it when the user saves the URL (a user gesture), so
  // the side panel never needs blanket https://*/* access. Localhost is a
  // required host permission in the manifest and needs no prompt.
  await ensureBackendHostAccess(updated.backendUrl);
}

/**
 * Requests access to a configured cloud backend origin. Returns false when
 * the user denies, or when the URL is not http(s) / is malformed. Safe to
 * call in a plain web page (no chrome.permissions -> no-op).
 */
async function ensureBackendHostAccess(backendUrl: string): Promise<boolean> {
  if (typeof chrome === "undefined" || !chrome.permissions?.request) return true;
  let url: URL;
  try {
    url = new URL(backendUrl);
  } catch {
    return false;
  }
  if (url.protocol !== "http:" && url.protocol !== "https:") return false;
  if (url.hostname === "localhost" || url.hostname === "127.0.0.1") return true;
  // Chrome match patterns carry no port; the origin pattern covers any port
  // on that host, which is what a configurable backend needs.
  const origin = `${url.protocol}//${url.hostname}/*`;
  try {
    return await chrome.permissions.request({ origins: [origin] });
  } catch {
    return false;
  }
}

function buildAuthHeaders(
  settings: ExtensionSettings,
  options?: { includeLicenseKey?: boolean },
): Record<string, string> {
  const headers: Record<string, string> = {};

  if (settings.appAuthUser && settings.appAuthPass) {
    const bytes = new TextEncoder().encode(`${settings.appAuthUser}:${settings.appAuthPass}`);
    let binary = "";
    for (const b of bytes) binary += String.fromCharCode(b);
    headers["Authorization"] = `Basic ${btoa(binary)}`;
  }

  const prov = settings.llmProvider || "";
  const apiKey = (
    settings.llmApiKey ||
    (prov === "" || prov === "groq" ? settings.customGroqKey : "")
  ).trim();
  if (prov) {
    headers["X-LLM-Provider"] = prov;
  }
  if (apiKey) {
    if (prov && prov !== "groq") {
      headers["X-LLM-Api-Key"] = apiKey;
    } else {
      headers["X-Groq-Api-Key"] = apiKey;
      if (prov === "groq") {
        headers["X-LLM-Api-Key"] = apiKey;
      }
    }
  }
  const model = settings.llmModel?.trim();
  if (model) {
    headers["X-LLM-Model"] = model;
  }
  if ((prov === "ollama" || prov === "lmstudio") && settings.llmBaseUrl?.trim()) {
    headers["X-LLM-Base-Url"] = settings.llmBaseUrl.trim();
  }

  if (options?.includeLicenseKey && settings.licenseKey?.trim()) {
    headers["X-Canto-License-Key"] = settings.licenseKey.trim();
  }

  return headers;
}

const CLIENT_ID_EXT_KEY = "cantoClientId";
const CLIENT_ID_WEB_KEY = "canto_client_id";

function generateClientId(): string {
  if (typeof crypto !== "undefined" && typeof crypto.randomUUID === "function") {
    return crypto.randomUUID();
  }
  return `canto-${Date.now()}-${Math.random().toString(36).slice(2, 10)}`;
}

async function getOrCreateClientId(): Promise<string> {
  try {
    if (isExtension()) {
      const data = (await chrome.storage.local.get([CLIENT_ID_EXT_KEY])) as Record<string, unknown>;
      if (typeof data?.[CLIENT_ID_EXT_KEY] === "string" && data[CLIENT_ID_EXT_KEY]) {
        return data[CLIENT_ID_EXT_KEY];
      }
      const created = generateClientId();
      await chrome.storage.local.set({ [CLIENT_ID_EXT_KEY]: created });
      return created;
    }
    const existing = globalThis.localStorage?.getItem(CLIENT_ID_WEB_KEY);
    if (existing) return existing;
    const created = generateClientId();
    globalThis.localStorage?.setItem(CLIENT_ID_WEB_KEY, created);
    return created;
  } catch {
    return "";
  }
}

async function getRequestConfig(
  settingsOverride?: ExtensionSettings,
  options?: { includeLicenseKey?: boolean },
): Promise<{ baseUrl: string; headers: Record<string, string> }> {
  const settings = settingsOverride ?? (await getSettings());
  const headers = buildAuthHeaders(settings, options);
  const clientId = await getOrCreateClientId();
  if (clientId) {
    headers["X-Canto-Client-Id"] = clientId;
  }
  return {
    baseUrl: (settings.backendUrl || "").replace(/\/+$/, ""),
    headers,
  };
}

async function getBaseUrl(): Promise<string> {
  const { baseUrl } = await getRequestConfig();
  return baseUrl;
}

/** Normalize a fallback artifact href without doubling leading slashes or allowing `//` or `\\`. */
export function fallbackArtifactHref(url: string): string {
  const trimmed = url.trim();
  if (trimmed.startsWith("http://") || trimmed.startsWith("https://")) {
    return trimmed;
  }
  return `/${trimmed.replace(/^[/\\]+/, "")}`;
}

/** Trigger an anchor download for a resolved or blob URL and clean up the DOM node. */
export function triggerDownload(href: string, filename: string): void {
  const anchor = document.createElement("a");
  anchor.href = href;
  anchor.download = filename;
  document.body.appendChild(anchor);
  anchor.click();
  anchor.remove();
}

export async function resolveArtifactUrl(relativePath: string): Promise<string> {
  const cleanPath = fallbackArtifactHref(relativePath);
  if (cleanPath.startsWith("http://") || cleanPath.startsWith("https://")) {
    return cleanPath;
  }
  const baseUrl = await getBaseUrl();
  return `${baseUrl}${cleanPath}`;
}

/**
 * BB1 Phase B (PB2): the server REGENERATES this artifact from the run's
 * stored text (through the current template), so history downloads keep
 * working long after the original files hit the 24h cleanup sweep.
 */
export async function resolveRunArtifactUrl(
  appId: number,
  runId: number,
  kind: "resume-pdf" | "cover-pdf"
): Promise<string> {
  const baseUrl = await getBaseUrl();
  return `${baseUrl}/api/v1/applications/${appId}/runs/${runId}/artifacts/${kind}`;
}

// BB1: application history (persistent profile store).

export async function fetchApplicationsPage(params?: {
  limit?: number;
  offset?: number;
  status?: string;
}): Promise<PaginatedApplicationsResponse> {
  const { baseUrl, headers } = await getRequestConfig();
  if (getBackendStorageMode(baseUrl) === "stateless") {
    return listLocalApplicationsPage(params);
  }
  const limit = params?.limit ?? 50;
  const offset = params?.offset ?? 0;
  const qs = new URLSearchParams({
    limit: String(limit),
    offset: String(offset),
  });
  if (params?.status) qs.set("status", params.status);

  const res = await fetch(`${baseUrl}/api/v1/applications?${qs.toString()}`, { headers });
  if (!res.ok) throw await parseApiError(res);
  const data = (await res.json()) as Partial<PaginatedApplicationsResponse> | null;
  if (!data || !Array.isArray(data.applications)) {
    throw new ApiError(res.status, "INVALID_RESPONSE", "Unexpected applications response format.");
  }
  const applications = data.applications;
  const pagination = data.pagination ?? {
    limit,
    offset,
    total_items: offset + applications.length,
    has_more: false,
  };
  return { applications, pagination };
}

export async function fetchApplication(id: number): Promise<ApplicationDetail> {
  const { baseUrl, headers } = await getRequestConfig();
  if (getBackendStorageMode(baseUrl) === "stateless") {
    const detail = await getLocalApplication(id);
    if (!detail) {
      throw new ApiError(404, "UNKNOWN_APPLICATION", "Unknown application.");
    }
    return detail;
  }
  const res = await fetch(`${baseUrl}/api/v1/applications/${id}`, { headers });
  if (!res.ok) throw await parseApiError(res);
  const data = (await res.json()) as Partial<ApplicationDetail> | null;
  if (!data || typeof data.id !== "number" || !Array.isArray(data.runs)) {
    throw new ApiError(res.status, "INVALID_RESPONSE", "Unexpected application detail response.");
  }
  return data as ApplicationDetail;
}

export async function deleteApplication(id: number): Promise<void> {
  const { baseUrl, headers } = await getRequestConfig();
  return withStatelessFallback(
    baseUrl,
    async () => {
      const removed = await deleteLocalApplication(id);
      if (!removed) throw new ApiError(404, "UNKNOWN_APPLICATION", "Unknown application.");
    },
    async () => {
      const res = await fetch(`${baseUrl}/api/v1/applications/${id}`, {
        method: "DELETE",
        headers,
      });
      if (!res.ok) throw await parseApiError(res);
    },
  );
}

export async function deleteAllServerData(): Promise<{ ok: true } | { ok: false; detail: string }> {
  const { baseUrl, headers } = await getRequestConfig();
  const res = await fetch(`${baseUrl}/api/v1/data`, {
    method: "DELETE",
    headers,
  });
  if (!res.ok) {
    const err = await parseApiError(res);
    return { ok: false, detail: err.message };
  }
  return { ok: true };
}

function isAbortError(err: unknown, signal?: AbortSignal): boolean {
  if (signal?.aborted) return true;
  return (
    typeof err === "object" &&
    err !== null &&
    "name" in err &&
    (err as { name?: unknown }).name === "AbortError"
  );
}

async function consumeSSE<T>(
  response: Response,
  callbacks: StreamCallbacks<T>,
  terminalEventType: "done" | "result",
  signal?: AbortSignal,
) {
  if (!response.ok) {
    const err = await parseApiError(response);
    callbacks.onError(err.message, err.code);
    return;
  }

  const reader = response.body?.getReader();
  if (!reader) {
    callbacks.onError("No response body received from server");
    return;
  }

  const decoder = new TextDecoder();
  let buffer = "";
  let receivedTerminal = false;

  const processBlock = (block: string): boolean => {
    if (!block.trim()) return false;

    let eventType = "message";
    const dataLines: string[] = [];

    for (const rawLine of block.split(/\r?\n/)) {
      if (rawLine.startsWith("event:")) {
        eventType = rawLine.slice(6).trim();
      } else if (rawLine.startsWith("data:")) {
        dataLines.push(rawLine.slice(5).trimStart());
      }
    }

    const dataStr = dataLines.join("\n").trim();
    if (!dataStr) return false;

    try {
      const payload = JSON.parse(dataStr);
      if (eventType === "status" && payload.message) {
        callbacks.onStatus(payload.message, payload.node);
      } else if (eventType === "warning" && payload.message) {
        callbacks.onWarning?.(payload.message);
      } else if (eventType === "session" && payload.session) {
        callbacks.onSession?.(payload.session);
      } else if (eventType === "error" && payload.message) {
        receivedTerminal = true;
        callbacks.onError(
          payload.message,
          typeof payload.code === "string" ? payload.code : undefined,
        );
        return true;
      } else if (eventType === terminalEventType) {
        receivedTerminal = true;
        if (terminalEventType === "done") {
          callbacks.onDone?.(payload as T);
        } else {
          callbacks.onResult?.(payload as T);
        }
        return true;
      }
    } catch {
      // Ignore invalid JSON chunk
    }
    return false;
  };

  try {
    while (true) {
      const { done, value } = await reader.read();
      if (done) {
        buffer += decoder.decode();
        break;
      }

      buffer += decoder.decode(value, { stream: true });
      const blocks = buffer.split(/\r?\n\r?\n/);
      buffer = blocks.pop() || "";

      for (const block of blocks) {
        if (processBlock(block)) return;
      }
    }

    if (buffer.trim() && processBlock(buffer)) {
      return;
    }

    if (!receivedTerminal && !signal?.aborted) {
      callbacks.onError("Connection closed before run finished.");
    }
  } catch (err: unknown) {
    if (isAbortError(err, signal)) return;
    const message = err instanceof Error ? err.message : "Stream processing error";
    callbacks.onError(message);
  } finally {
    reader.releaseLock();
  }
}

export async function classifyReviewNotes(
  freeText: string,
  chipLabels: string[],
  signal?: AbortSignal
): Promise<ClassifiedNoteLine[]> {
  const { baseUrl, headers } = await getRequestConfig();
  const res = await fetch(`${baseUrl}/api/v1/review/classify`, {
    method: "POST",
    headers: {
      ...headers,
      "Content-Type": "application/json",
    },
    body: JSON.stringify({
      free_text: freeText,
      chip_labels: chipLabels,
    }),
    signal,
  });
  if (!res.ok) {
    throw await parseApiError(res);
  }
  const data = (await res.json()) as { lines?: ClassifiedNoteLine[] } | null;
  if (!data || !Array.isArray(data.lines)) {
    throw new ApiError(res.status, "INVALID_RESPONSE", "Unexpected classification response.");
  }
  return data.lines;
}

async function streamStep<T>(
  path: string,
  formData: FormData,
  callbacks: StreamCallbacks<T>,
  terminalEventType: "done" | "result",
  options?: StepRequestOptions,
  includeLicenseKey = false,
) {
  try {
    const { baseUrl, headers } = await getRequestConfig(undefined, { includeLicenseKey });
    if (options?.idempotencyKey) {
      headers["Idempotency-Key"] = options.idempotencyKey;
    }

    const response = await fetch(`${baseUrl}${path}`, {
      method: "POST",
      headers,
      body: formData,
      signal: options?.signal,
    });
    await consumeSSE(response, callbacks, terminalEventType, options?.signal);
  } catch (err: unknown) {
    if (isAbortError(err, options?.signal)) return;
    const message = err instanceof Error ? err.message : "Failed to connect to server";
    const code = err instanceof ApiError ? err.code : undefined;
    callbacks.onError(message, code);
  }
}

export async function runStep1(
  formData: FormData,
  callbacks: StreamCallbacks<Step1DonePayload>,
  options?: StepRequestOptions,
) {
  return streamStep("/api/v1/step1", formData, callbacks, "done", options, true);
}

export async function runStep2(
  formData: FormData,
  callbacks: StreamCallbacks<OptimizationResult>,
  options?: StepRequestOptions,
) {
  const settings = await getSettings();
  const baseUrl = (settings.backendUrl || "").replace(/\/+$/, "");
  if (isStatelessBackend(baseUrl) && !formData.has("weak_spot_questions_json")) {
    try {
      const weakSpots = await getLocalRecentWeakSpots(5);
      if (weakSpots.length > 0) {
        formData.set("weak_spot_questions_json", JSON.stringify(weakSpots));
      }
    } catch {
      // Non-fatal: omit weak spots if local store read fails.
    }
  }
  const qs = options?.includeDiff === "original" ? "?include_diff=original" : "";
  return streamStep(`/api/v1/step2${qs}`, formData, callbacks, "result", options, true);
}

export async function hasBasicAuth(): Promise<boolean> {
  const settings = await getSettings();
  return Boolean(settings.appAuthUser && settings.appAuthPass);
}

export function parseContentDispositionFilename(header: string | null): string | null {
  if (!header) return null;
  const starMatch = header.match(/(?:^|;\s*)filename\*\s*=\s*(?:UTF-8''|utf-8'')([^;]+)/i);
  const plainMatch = header.match(/(?:^|;\s*)filename\s*=\s*(?:"([^"]*)"|([^;\s]+))/i);
  let raw = starMatch?.[1] ?? plainMatch?.[1] ?? plainMatch?.[2] ?? "";
  if (starMatch?.[1]) {
    try {
      raw = decodeURIComponent(raw.trim());
    } catch {
      raw = raw.trim();
    }
  }
  const noCtrl = Array.from(raw)
    .filter((ch) => {
      const code = ch.charCodeAt(0);
      return code >= 0x20 && code !== 0x7f && ch !== '"' && ch !== "'";
    })
    .join("");
  const cleaned = noCtrl.replace(/\\/g, "/").split("/").pop()?.trim() ?? "";
  if (!cleaned || cleaned === "." || cleaned === "..") return null;
  return cleaned;
}

export async function fetchProtectedBlobUrl(
  url: string,
): Promise<{ blobUrl: string; revoke: () => void; filename: string | null }> {
  const { baseUrl, headers } = await getRequestConfig();
  const originRef =
    baseUrl && /^https?:\/\//i.test(baseUrl)
      ? baseUrl
      : (typeof globalThis.location?.origin === "string" && globalThis.location.origin !== "null"
          ? globalThis.location.origin
          : "http://canto.local");
  const expectedOrigin = new URL(originRef).origin;
  const resolved = new URL(url, originRef);
  if (resolved.origin !== expectedOrigin || !resolved.pathname.startsWith("/api/v1/")) {
    throw new ApiError(400, "INVALID_INPUT", "Refusing to send credentials to an untrusted URL.");
  }
  const res = await fetch(url, { headers });
  if (!res.ok) {
    throw await parseApiError(res);
  }
  const blob = await res.blob();
  const blobUrl = URL.createObjectURL(blob);
  const filename = parseContentDispositionFilename(res.headers.get("content-disposition"));
  return { blobUrl, revoke: () => URL.revokeObjectURL(blobUrl), filename };
}

export async function checkProviderHealthWithSettings(
  draft?: Partial<ExtensionSettings>,
): Promise<ProviderHealth> {
  try {
    const stored = await getSettings();
    const effective = draft ? { ...stored, ...draft } : stored;
    const baseUrl = (effective.backendUrl || "").replace(/\/+$/, "");
    const headers = buildAuthHeaders(effective);

    const res = await fetch(`${baseUrl}/api/v1/health`, {
      headers,
    });
    if (!res.ok) {
      const err = await parseApiError(res);
      return { ok: false, message: err.message };
    }
    const body = (await res.json()) as Partial<ProviderHealth> | null;
    if (!body || typeof body !== "object" || !("ok" in body)) {
      return { ok: false, message: "Unexpected /api/v1/health response from server." };
    }
    if (
      body.storage &&
      (body.storage.mode === "stateless" || body.storage.mode === "local_sqlite") &&
      (!draft || normalizeModeUrl(effective.backendUrl) === normalizeModeUrl(stored.backendUrl))
    ) {
      setBackendStorageMode(baseUrl, body.storage.mode);
    }
    return body as ProviderHealth;
  } catch {
    return { ok: false, message: "Backend offline (check URL or run server)" };
  }
}

export async function checkProviderHealth(): Promise<ProviderHealth> {
  return checkProviderHealthWithSettings();
}

function isRecord(value: unknown): value is Record<string, unknown> {
  return typeof value === "object" && value !== null && !Array.isArray(value);
}

function assertPositiveId(id: number, label: string): void {
  if (!Number.isSafeInteger(id) || id < 1) {
    throw new ApiError(400, "INVALID_INPUT", `${label} ID must be a positive integer.`);
  }
}

async function requestJson(
  path: string,
  options?: { method?: string; body?: unknown },
): Promise<{ status: number; data: unknown }> {
  const { baseUrl, headers } = await getRequestConfig();
  const hasBody = options?.body !== undefined;
  const init: RequestInit = {
    ...(options?.method ? { method: options.method } : {}),
    headers: hasBody ? { ...headers, "Content-Type": "application/json" } : headers,
    ...(hasBody ? { body: JSON.stringify(options.body) } : {}),
  };
  const res = await fetch(`${baseUrl}${path}`, init);
  if (!res.ok) throw await parseApiError(res);

  let data: unknown;
  try {
    data = await res.json();
  } catch {
    throw new ApiError(
      res.status,
      "INVALID_RESPONSE",
      "Unexpected non-JSON response from server.",
    );
  }
  return { status: res.status, data };
}

function assertProofItemPayload(data: unknown, status: number, message: string): ProofItem {
  if (!isRecord(data) || typeof data.id !== "number" || typeof data.title !== "string") {
    throw new ApiError(status, "INVALID_RESPONSE", message);
  }
  return data as unknown as ProofItem;
}

/** Fetch the durable status snapshot of a run session for reload reattachment. */
export async function fetchRunStatus(session: string): Promise<RunStatusSnapshot> {
  const trimmed = typeof session === "string" ? session.trim() : "";
  if (!trimmed) {
    throw new ApiError(400, "INVALID_SESSION_ID", "Session ID is required.");
  }
  const { status, data } = await requestJson(`/api/v1/runs/${encodeURIComponent(trimmed)}`);
  if (!isRecord(data) || typeof data.session !== "string" || typeof data.status !== "string") {
    throw new ApiError(status, "INVALID_RESPONSE", "Unexpected run status response.");
  }
  return data as unknown as RunStatusSnapshot;
}

/** Bookmark a job description as a saved chapter (deduped by JD). */
export async function createApplicationBookmark(payload: {
  title?: string;
  job_text: string;
  note?: string;
}): Promise<{ application: ApplicationSummary; created: boolean }> {
  const { baseUrl } = await getRequestConfig();
  return withStatelessFallback(
    baseUrl,
    () => createLocalApplicationBookmark(payload),
    async () => {
      const { status, data } = await requestJson("/api/v1/applications", {
        method: "POST",
        body: payload,
      });
      if (!isRecord(data) || typeof data.id !== "number") {
        throw new ApiError(status, "INVALID_RESPONSE", "Unexpected application bookmark response.");
      }
      return {
        application: data as unknown as ApplicationSummary,
        created: status === 201,
      };
    },
  );
}

/** Update an application's chapter stage, personal note, and/or company values. */
export async function updateApplication(
  id: number,
  patch: { status?: ChapterStage | "active" | "rejected"; note?: string; company_values?: string },
): Promise<ApplicationSummary> {
  assertPositiveId(id, "Application");
  const { baseUrl } = await getRequestConfig();
  return withStatelessFallback(
    baseUrl,
    async () => {
      const updated = await updateLocalApplication(id, patch);
      if (!updated) throw new ApiError(404, "UNKNOWN_APPLICATION", "Unknown application.");
      return updated;
    },
    async () => {
      const { status, data } = await requestJson(`/api/v1/applications/${id}`, {
        method: "PATCH",
        body: patch,
      });
      if (!isRecord(data) || typeof data.id !== "number") {
        throw new ApiError(status, "INVALID_RESPONSE", "Unexpected application update response.");
      }
      return data as unknown as ApplicationSummary;
    },
  );
}

const VALID_DIAGNOSTIC_STAGES = new Set([
  "insufficient_data",
  "targeting_or_resume",
  "screen_to_onsite",
  "onsite_to_offer",
  "healthy",
]);
const VALID_DIAGNOSTIC_TARGETS = new Set([
  "craft",
  "triage",
  "question_bank",
  "vault",
  "journey",
]);

function isFunnelDiagnostic(value: unknown): boolean {
  return (
    isRecord(value) &&
    typeof value.stage === "string" &&
    VALID_DIAGNOSTIC_STAGES.has(value.stage) &&
    typeof value.headline === "string" &&
    typeof value.explanation === "string" &&
    typeof value.next_action_label === "string" &&
    typeof value.next_action_target === "string" &&
    VALID_DIAGNOSTIC_TARGETS.has(value.next_action_target)
  );
}

/** Fetch weekly effort, stage distribution, and recurring field gaps for Journey. */
export async function fetchJourneyInsights(): Promise<JourneyInsights> {
  const { baseUrl } = await getRequestConfig();
  if (getBackendStorageMode(baseUrl) === "stateless") {
    return getLocalJourneyInsights();
  }
  const { status, data } = await requestJson("/api/v1/journey/insights");
  if (
    !isRecord(data) ||
    !isRecord(data.weekly_effort) ||
    !isRecord(data.stage_counts) ||
    !Array.isArray(data.field_gaps) ||
    (data.overdue_followups !== undefined && !Array.isArray(data.overdue_followups)) ||
    (data.funnel !== undefined && !isRecord(data.funnel)) ||
    (data.diagnostic !== undefined && data.diagnostic !== null && !isFunnelDiagnostic(data.diagnostic))
  ) {
    throw new ApiError(status, "INVALID_RESPONSE", "Unexpected journey insights response.");
  }
  return data as unknown as JourneyInsights;
}

/** Fetch time-bucketed career analytics for the Insights tab (local or stateless parity). */
export async function fetchInsightsAnalytics(params?: {
  range?: InsightsRange;
  bucket?: InsightsBucket;
}): Promise<InsightsAnalyticsResponse> {
  const range: InsightsRange = params?.range ?? "1y";
  const bucket: InsightsBucket = params?.bucket ?? "month";
  const { baseUrl } = await getRequestConfig();
  if (getBackendStorageMode(baseUrl) === "stateless") {
    return getLocalInsightsAnalytics(range, bucket);
  }
  const qs = new URLSearchParams({ range, bucket });
  const { status, data } = await requestJson(`/api/v1/insights/analytics?${qs.toString()}`);
  if (
    !isRecord(data) ||
    !isRecord(data.totals) ||
    !Array.isArray(data.activity_series) ||
    !Array.isArray(data.score_trend) ||
    !Array.isArray(data.funnel_steps) ||
    !isFunnelDiagnostic(data.diagnostic) ||
    !Array.isArray(data.question_breakdown) ||
    !isRecord(data.vault_by_lens)
  ) {
    throw new ApiError(status, "INVALID_RESPONSE", "Unexpected insights analytics response.");
  }
  return data as unknown as InsightsAnalyticsResponse;
}

/** List Proof Vault stories newest-first, optionally filtered by query or skill. */
export async function fetchVaultItems(params?: {
  q?: string;
  skill?: string;
}): Promise<ProofItem[]> {
  const { baseUrl } = await getRequestConfig();
  if (getBackendStorageMode(baseUrl) === "stateless") {
    return listLocalVaultItems(params);
  }
  const qs = new URLSearchParams();
  const q = typeof params?.q === "string" ? params.q.trim() : "";
  const skill = typeof params?.skill === "string" ? params.skill.trim() : "";
  if (q) qs.set("q", q);
  if (skill) qs.set("skill", skill);
  const query = qs.toString();
  const path = query ? `/api/v1/vault?${query}` : "/api/v1/vault";
  const { status, data } = await requestJson(path);
  if (!isRecord(data) || !Array.isArray(data.items)) {
    throw new ApiError(status, "INVALID_RESPONSE", "Unexpected vault items response.");
  }
  return data.items as ProofItem[];
}

/** Create a reusable Proof Vault story. */
export async function createVaultItem(payload: {
  title: string;
  story: string;
  skills: string[];
  story_lens?: StoryLens;
  happened_at?: number | null;
  project_tag?: string;
  evidence_url?: string;
  source_app_id?: number | null;
}): Promise<ProofItem> {
  const { baseUrl } = await getRequestConfig();
  return withStatelessFallback(
    baseUrl,
    () => createLocalVaultItem(payload),
    async () => {
      const { status, data } = await requestJson("/api/v1/vault", {
        method: "POST",
        body: payload,
      });
      return assertProofItemPayload(data, status, "Unexpected proof item response.");
    },
  );
}

/** Partially update an existing Proof Vault story. */
export async function updateVaultItem(
  id: number,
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
): Promise<ProofItem> {
  assertPositiveId(id, "Proof item");
  const { baseUrl } = await getRequestConfig();
  return withStatelessFallback(
    baseUrl,
    async () => {
      const updated = await updateLocalVaultItem(id, patch);
      if (!updated) throw new ApiError(404, "UNKNOWN_PROOF_ITEM", "Unknown proof item.");
      return updated;
    },
    async () => {
      const { status, data } = await requestJson(`/api/v1/vault/${id}`, {
        method: "PATCH",
        body: patch,
      });
      return assertProofItemPayload(data, status, "Unexpected proof item update response.");
    },
  );
}

/** Delete a Proof Vault story by ID. */
export async function deleteVaultItem(id: number): Promise<void> {
  assertPositiveId(id, "Proof item");
  const { baseUrl, headers } = await getRequestConfig();
  return withStatelessFallback(
    baseUrl,
    async () => {
      const removed = await deleteLocalVaultItem(id);
      if (!removed) throw new ApiError(404, "UNKNOWN_PROOF_ITEM", "Unknown proof item.");
    },
    async () => {
      const res = await fetch(`${baseUrl}/api/v1/vault/${id}`, {
        method: "DELETE",
        headers,
      });
      if (!res.ok) throw await parseApiError(res);
    },
  );
}

/** Match Proof Vault stories deterministically against gap labels. */
export async function matchVaultGaps(gapLabels: string[]): Promise<VaultMatchHit[]> {
  if (!gapLabels.length) return [];
  const { baseUrl } = await getRequestConfig();
  if (getBackendStorageMode(baseUrl) === "stateless") {
    return matchLocalVaultGaps(gapLabels);
  }
  const { status, data } = await requestJson("/api/v1/vault/match", {
    method: "POST",
    body: { gap_labels: gapLabels },
  });
  if (!isRecord(data) || !Array.isArray(data.matches)) {
    throw new ApiError(status, "INVALID_RESPONSE", "Unexpected vault match response.");
  }
  return data.matches as VaultMatchHit[];
}

export async function recordLocalRunForStateless(
  jobText: string,
  resumeText: string,
  session: string,
  result: OptimizationResult,
  options?: { application_id?: number | null },
): Promise<{ app_id: number; run_id: number }> {
  return recordLocalApplicationAttempt(jobText, resumeText, session, result as unknown as Record<string, unknown>, options);
}

export async function getLocalVaultSourcesByIds(itemIds: number[]): Promise<VaultSourceRef[]> {
  const items = await getLocalVaultItemsByIds(itemIds);
  return items.map((item) => ({ id: item.id, title: item.title, skills: [...item.skills] }));
}

export async function clearLocalWorkspaceData(): Promise<void> {
  await clearLocalWorkspace();
}

export async function exportWorkspaceBackup(): Promise<WorkspaceBackupEnvelope> {
  const { baseUrl, headers } = await getRequestConfig();
  if (getBackendStorageMode(baseUrl) === "stateless") {
    return exportLocalWorkspaceBackup();
  }
  const direct = await fetch(`${baseUrl}/api/v1/backup/export`, { headers });
  if (direct.ok) {
    const rawText = await direct.text();
    return parseAndValidateWorkspaceBackup(rawText);
  }
  if (direct.status !== 404 && direct.status !== 405) {
    throw await parseApiError(direct);
  }
  // Fallback for older local backends without /api/v1/backup/export.
  const summaries: ApplicationSummary[] = [];
  let offset = 0;
  let hasMore = true;
  while (hasMore) {
    const page = await fetchApplicationsPage({ limit: 200, offset });
    summaries.push(...page.applications);
    offset += page.applications.length;
    hasMore = Boolean(page.pagination.has_more && page.applications.length > 0);
  }
  const details: ApplicationDetail[] = [];
  for (let i = 0; i < summaries.length; i += 5) {
    const batch = summaries.slice(i, i + 5);
    const fetched = await Promise.all(batch.map((app) => fetchApplication(app.id)));
    details.push(...fetched);
  }
  const proofItems = await fetchVaultItems();
  return buildWorkspaceBackupEnvelope(details, proofItems, []);
}

export async function importWorkspaceBackup(
  rawOrEnvelope: string | WorkspaceBackupEnvelope,
): Promise<{ applications_added: number; proof_items_added: number; debriefs_added: number }> {
  const { baseUrl, headers } = await getRequestConfig();
  if (getBackendStorageMode(baseUrl) === "stateless") {
    return importLocalWorkspaceBackup(rawOrEnvelope).catch(wrapLocalError);
  }
  const serialized =
    typeof rawOrEnvelope === "string" ? rawOrEnvelope : JSON.stringify(rawOrEnvelope);
  const backup = parseAndValidateWorkspaceBackup(serialized);
  const res = await fetch(`${baseUrl}/api/v1/backup/import`, {
    method: "POST",
    headers: { ...headers, "Content-Type": "application/json" },
    body: JSON.stringify(backup),
  });
  if (!res.ok) {
    throw await parseApiError(res);
  }
  const summary = (await res.json()) as {
    applications_added?: number;
    proof_items_added?: number;
    debriefs_added?: number;
  };
  return {
    applications_added: Number(summary.applications_added ?? 0),
    proof_items_added: Number(summary.proof_items_added ?? 0),
    debriefs_added: Number(summary.debriefs_added ?? 0),
  };
}

export async function fetchDebriefs(appId: number): Promise<InterviewDebrief[]> {
  if (!Number.isSafeInteger(appId) || appId <= 0) {
    throw new ApiError(400, "INVALID_INPUT", "Invalid application id.");
  }
  const { baseUrl, headers } = await getRequestConfig();
  return withStatelessFallback(
    baseUrl,
    () => listLocalDebriefs(appId),
    async () => {
      const res = await fetch(`${baseUrl}/api/v1/applications/${appId}/debriefs`, { headers });
      if (!res.ok) throw await parseApiError(res);
      const data = (await res.json()) as { debriefs?: InterviewDebrief[] };
      return Array.isArray(data?.debriefs) ? data.debriefs : [];
    },
  );
}

export async function createDebrief(
  appId: number,
  payload: DebriefCreatePayload,
): Promise<InterviewDebrief> {
  if (!Number.isSafeInteger(appId) || appId <= 0) {
    throw new ApiError(400, "INVALID_INPUT", "Invalid application id.");
  }
  const { baseUrl, headers } = await getRequestConfig();
  return withStatelessFallback(
    baseUrl,
    () => createLocalDebrief(appId, payload),
    async () => {
      const res = await fetch(`${baseUrl}/api/v1/applications/${appId}/debriefs`, {
        method: "POST",
        headers: { ...headers, "Content-Type": "application/json" },
        body: JSON.stringify(payload),
      });
      if (!res.ok) throw await parseApiError(res);
      return (await res.json()) as InterviewDebrief;
    },
  );
}

export async function updateDebrief(
  debriefId: number,
  patch: DebriefUpdatePayload,
): Promise<InterviewDebrief> {
  if (!Number.isSafeInteger(debriefId) || debriefId <= 0) {
    throw new ApiError(400, "INVALID_INPUT", "Invalid debrief id.");
  }
  const { baseUrl, headers } = await getRequestConfig();
  return withStatelessFallback(
    baseUrl,
    async () => {
      const updated = await updateLocalDebrief(debriefId, patch);
      if (!updated) throw new ApiError(404, "UNKNOWN_DEBRIEF", "Unknown debrief.");
      return updated;
    },
    async () => {
      const res = await fetch(`${baseUrl}/api/v1/debriefs/${debriefId}`, {
        method: "PATCH",
        headers: { ...headers, "Content-Type": "application/json" },
        body: JSON.stringify(patch),
      });
      if (!res.ok) throw await parseApiError(res);
      return (await res.json()) as InterviewDebrief;
    },
  );
}

export async function deleteDebrief(debriefId: number): Promise<void> {
  if (!Number.isSafeInteger(debriefId) || debriefId <= 0) {
    throw new ApiError(400, "INVALID_INPUT", "Invalid debrief id.");
  }
  const { baseUrl, headers } = await getRequestConfig();
  return withStatelessFallback(
    baseUrl,
    async () => {
      const ok = await deleteLocalDebrief(debriefId);
      if (!ok) throw new ApiError(404, "UNKNOWN_DEBRIEF", "Unknown debrief.");
    },
    async () => {
      const res = await fetch(`${baseUrl}/api/v1/debriefs/${debriefId}`, {
        method: "DELETE",
        headers,
      });
      if (!res.ok) throw await parseApiError(res);
    },
  );
}

export async function fetchQuestionBank(params?: {
  stumped_only?: boolean;
  category?: string;
  q?: string;
}): Promise<QuestionBankItem[]> {
  const { baseUrl, headers } = await getRequestConfig();
  return withStatelessFallback(
    baseUrl,
    () => listLocalDebriefQuestions(params),
    async () => {
      const qs = new URLSearchParams();
      if (params?.stumped_only) qs.set("stumped_only", "true");
      if (params?.category) qs.set("category", params.category);
      if (params?.q?.trim()) qs.set("q", params.q.trim());
      const suffix = qs.toString() ? `?${qs.toString()}` : "";
      const res = await fetch(`${baseUrl}/api/v1/debriefs/questions${suffix}`, { headers });
      if (!res.ok) throw await parseApiError(res);
      const data = (await res.json()) as { questions?: QuestionBankItem[] };
      return Array.isArray(data?.questions) ? data.questions : [];
    },
  );
}

/** Read current Polar license and trial status (uses 24h offline grace cache when unreachable). */
export async function fetchLicenseStatus(
  settingsOverride?: ExtensionSettings,
): Promise<LicenseStatus | null> {
  const effective = settingsOverride ?? (await getSettings());
  const trimmedKey = (effective.licenseKey || "").trim();
  const baseUrl = (effective.backendUrl || "").replace(/\/+$/, "");
  const gen = licenseCacheGen;
  try {
    const { headers } = await getRequestConfig(effective, { includeLicenseKey: true });
    const res = await fetch(`${baseUrl}/api/v1/license/status`, { headers });
    if (!res.ok) {
      if (res.status === 403) {
        if (gen === licenseCacheGen) await clearCachedLicenseStatus();
        return null;
      }
      if (trimmedKey && (res.status === 503 || res.status >= 500 || res.status === 429)) {
        return readCachedLicenseStatus(baseUrl, trimmedKey);
      }
      return null;
    }
    const data: unknown = await res.json();
    if (!isRecord(data) || typeof data.unlocked !== "boolean") return null;
    const status = data as unknown as LicenseStatus;
    if (trimmedKey && gen === licenseCacheGen) {
      if (status.unlocked && status.status === "granted") {
        await cacheGrantedLicenseStatus(baseUrl, trimmedKey, status);
      } else if (status.status !== "granted" && status.status !== "upstream_error") {
        await clearCachedLicenseStatus();
      }
    }
    return status;
  } catch {
    return trimmedKey ? readCachedLicenseStatus(baseUrl, trimmedKey) : null;
  }
}

/** Verify a Polar license key directly against the configured backend. */
export async function validateLicenseKey(
  licenseKey: string,
  settingsOverride?: ExtensionSettings,
): Promise<LicenseStatus> {
  const trimmed = licenseKey.trim();
  if (!trimmed) {
    throw new ApiError(400, "INVALID_INPUT", "Enter a Polar license key to verify it.");
  }
  const { baseUrl, headers } = await getRequestConfig(settingsOverride);
  const gen = licenseCacheGen;
  const res = await fetch(`${baseUrl}/api/v1/license/validate`, {
    method: "POST",
    headers: { ...headers, "Content-Type": "application/json" },
    body: JSON.stringify({ license_key: trimmed }),
  });
  if (!res.ok) {
    const err = await parseApiError(res);
    if (err.code === "LICENSE_INVALID" && gen === licenseCacheGen) {
      await clearCachedLicenseStatus();
    }
    throw err;
  }
  let data: unknown;
  try {
    data = await res.json();
  } catch {
    throw new ApiError(res.status, "INVALID_RESPONSE", "Unexpected license response.");
  }
  if (!isRecord(data) || typeof data.unlocked !== "boolean") {
    throw new ApiError(res.status, "INVALID_RESPONSE", "Unexpected license response.");
  }
  const status = data as unknown as LicenseStatus;
  if (gen === licenseCacheGen) {
    if (status.unlocked && status.status === "granted") {
      await cacheGrantedLicenseStatus(baseUrl, trimmed, status);
    } else if (status.status !== "granted" && status.status !== "upstream_error") {
      await clearCachedLicenseStatus();
    }
  }
  return status;
}

export interface ReviewPacketApiPayload {
  mode: ReviewPacketMode;
  date_from?: number | null;
  date_to?: number | null;
  project_tags?: string[];
  author_name?: string;
  polish?: boolean;
  items?: ProofItem[];
  markdown?: string;
  paper_size?: PaperSize;
  latex_template?: LatexTemplate;
}

/** Compile (or optionally BYOK-polish) a review packet via backend. */
export async function compileReviewPacket(
  payload: ReviewPacketApiPayload,
): Promise<ReviewPacketResult> {
  const { baseUrl, headers } = await getRequestConfig();
  const body =
    payload.items !== undefined || getBackendStorageMode(baseUrl) !== "stateless"
      ? payload
      : { ...payload, items: await listLocalVaultItems() };
  const res = await fetch(`${baseUrl}/api/v1/vault/review-packet`, {
    method: "POST",
    headers: { ...headers, "Content-Type": "application/json" },
    body: JSON.stringify(body),
  });
  if (!res.ok) {
    throw await parseApiError(res);
  }
  let data: unknown;
  try {
    data = await res.json();
  } catch {
    throw new ApiError(res.status, "INVALID_RESPONSE", "Unexpected review packet response.");
  }
  if (!isRecord(data) || typeof data.markdown !== "string" || typeof data.entry_count !== "number") {
    throw new ApiError(res.status, "INVALID_RESPONSE", "Unexpected review packet response.");
  }
  return data as unknown as ReviewPacketResult;
}

/** Download a pure-Python python-docx review packet from the backend. */
export async function downloadReviewPacketDocx(
  payload: ReviewPacketApiPayload,
): Promise<{ filename: string }> {
  const { baseUrl, headers } = await getRequestConfig();
  const fallbackName = buildReviewPacketFilename(payload.author_name, payload.mode, "docx");
  const body =
    payload.markdown || payload.items !== undefined || getBackendStorageMode(baseUrl) !== "stateless"
      ? payload
      : { ...payload, items: await listLocalVaultItems() };
  const res = await fetch(`${baseUrl}/api/v1/vault/review-packet/docx`, {
    method: "POST",
    headers: { ...headers, "Content-Type": "application/json" },
    body: JSON.stringify(body),
  });
  if (!res.ok) {
    throw await parseApiError(res);
  }
  const filename =
    parseContentDispositionFilename(res.headers.get("Content-Disposition")) ?? fallbackName;
  const blob = await res.blob();
  const blobUrl = URL.createObjectURL(blob);
  triggerDownload(blobUrl, filename);
  window.setTimeout(() => URL.revokeObjectURL(blobUrl), 1000);
  return { filename };
}

function assertProfilePayload(data: unknown, status: number, message: string): ResumeProfile {
  if (!isRecord(data) || typeof data.id !== "number" || typeof data.name !== "string") {
    throw new ApiError(status, "INVALID_RESPONSE", message);
  }
  return data as unknown as ResumeProfile;
}

/** List saved Master Resume profiles ordered by default then most recently updated. */
export async function fetchResumeProfiles(): Promise<ResumeProfile[]> {
  const { baseUrl } = await getRequestConfig();
  return withStatelessFallback(
    baseUrl,
    () => listLocalResumeProfiles(),
    async () => {
      const { status, data } = await requestJson("/api/v1/profiles");
      if (!isRecord(data) || !Array.isArray(data.profiles)) {
        throw new ApiError(status, "INVALID_RESPONSE", "Unexpected resume profiles response.");
      }
      return data.profiles as ResumeProfile[];
    },
  );
}

/** Create a Master Resume profile and save its initial snapshot. */
export async function createResumeProfile(
  payload: ResumeProfileCreatePayload,
): Promise<ResumeProfile> {
  const { baseUrl } = await getRequestConfig();
  return withStatelessFallback(
    baseUrl,
    () => createLocalResumeProfile(payload),
    async () => {
      const { status, data } = await requestJson("/api/v1/profiles", {
        method: "POST",
        body: payload,
      });
      return assertProfilePayload(data, status, "Unexpected create profile response.");
    },
  );
}

/** Update a Master Resume profile, optionally creating a snapshot. */
export async function updateResumeProfile(
  profileId: number,
  patch: ResumeProfileUpdatePayload,
): Promise<ResumeProfile> {
  assertPositiveId(profileId, "Resume profile");
  const { baseUrl } = await getRequestConfig();
  return withStatelessFallback(
    baseUrl,
    () => updateLocalResumeProfile(profileId, patch),
    async () => {
      const { status, data } = await requestJson(`/api/v1/profiles/${profileId}`, {
        method: "PATCH",
        body: patch,
      });
      return assertProfilePayload(data, status, "Unexpected update profile response.");
    },
  );
}

/** Delete a Master Resume profile and its snapshots. */
export async function deleteResumeProfile(profileId: number): Promise<{ deleted: number }> {
  assertPositiveId(profileId, "Resume profile");
  const { baseUrl } = await getRequestConfig();
  return withStatelessFallback(
    baseUrl,
    () => deleteLocalResumeProfile(profileId),
    async () => {
      const { status, data } = await requestJson(`/api/v1/profiles/${profileId}`, {
        method: "DELETE",
      });
      if (!isRecord(data) || typeof data.deleted !== "number") {
        throw new ApiError(status, "INVALID_RESPONSE", "Unexpected delete profile response.");
      }
      return data as { deleted: number };
    },
  );
}

/** List snapshots for a Master Resume profile newest-first. */
export async function fetchResumeProfileSnapshots(
  profileId: number,
): Promise<ResumeProfileSnapshot[]> {
  assertPositiveId(profileId, "Resume profile");
  const { baseUrl } = await getRequestConfig();
  return withStatelessFallback(
    baseUrl,
    () => listLocalResumeProfileSnapshots(profileId),
    async () => {
      const { status, data } = await requestJson(`/api/v1/profiles/${profileId}/snapshots`);
      if (!isRecord(data) || !Array.isArray(data.snapshots)) {
        throw new ApiError(status, "INVALID_RESPONSE", "Unexpected profile snapshots response.");
      }
      return data.snapshots as ResumeProfileSnapshot[];
    },
  );
}

/** Create a snapshot for a Master Resume profile (prunes oldest above 20). */
export async function createResumeProfileSnapshot(
  profileId: number,
  payload: ResumeProfileSnapshotCreatePayload,
): Promise<ResumeProfileSnapshot> {
  assertPositiveId(profileId, "Resume profile");
  const { baseUrl } = await getRequestConfig();
  return withStatelessFallback(
    baseUrl,
    () => createLocalResumeProfileSnapshot(profileId, payload),
    async () => {
      const { status, data } = await requestJson(`/api/v1/profiles/${profileId}/snapshots`, {
        method: "POST",
        body: payload,
      });
      if (!isRecord(data) || typeof data.id !== "number" || typeof data.label !== "string") {
        throw new ApiError(status, "INVALID_RESPONSE", "Unexpected create snapshot response.");
      }
      return data as unknown as ResumeProfileSnapshot;
    },
  );
}

function assertGapPlanPayload(data: unknown, status: number, message: string): GapPlan {
  if (!isRecord(data) || typeof data.id !== "number" || typeof data.skill !== "string") {
    throw new ApiError(status, "INVALID_RESPONSE", message);
  }
  return data as unknown as GapPlan;
}

/** List Close-the-Gap skill plans newest-first, optionally filtered by skill. */
export async function fetchGapPlans(skill = ""): Promise<GapPlan[]> {
  const { baseUrl } = await getRequestConfig();
  return withStatelessFallback(
    baseUrl,
    () => listLocalGapPlans(skill),
    async () => {
      const qs = skill.trim() ? `?skill=${encodeURIComponent(skill.trim())}` : "";
      const { status, data } = await requestJson(`/api/v1/gap-plans${qs}`);
      if (!isRecord(data) || !Array.isArray(data.plans)) {
        throw new ApiError(status, "INVALID_RESPONSE", "Unexpected gap plans response.");
      }
      return data.plans as GapPlan[];
    },
  );
}

/** Create a Close-the-Gap mini-project plan. */
export async function createGapPlan(payload: GapPlanCreatePayload): Promise<GapPlan> {
  const { baseUrl } = await getRequestConfig();
  return withStatelessFallback(
    baseUrl,
    () => createLocalGapPlan(payload),
    async () => {
      const { status, data } = await requestJson("/api/v1/gap-plans", {
        method: "POST",
        body: payload,
      });
      return assertGapPlanPayload(data, status, "Unexpected create gap plan response.");
    },
  );
}

/** Update a gap plan's title, milestones, status, or evidence link. */
export async function updateGapPlan(
  planId: number,
  patch: GapPlanUpdatePayload,
): Promise<GapPlan> {
  assertPositiveId(planId, "Gap plan");
  const { baseUrl } = await getRequestConfig();
  return withStatelessFallback(
    baseUrl,
    () => updateLocalGapPlan(planId, patch),
    async () => {
      const { status, data } = await requestJson(`/api/v1/gap-plans/${planId}`, {
        method: "PATCH",
        body: patch,
      });
      return assertGapPlanPayload(data, status, "Unexpected update gap plan response.");
    },
  );
}

/** Delete one gap plan. */
export async function deleteGapPlan(planId: number): Promise<{ deleted: number }> {
  assertPositiveId(planId, "Gap plan");
  const { baseUrl } = await getRequestConfig();
  return withStatelessFallback(
    baseUrl,
    () => deleteLocalGapPlan(planId),
    async () => {
      const { status, data } = await requestJson(`/api/v1/gap-plans/${planId}`, {
        method: "DELETE",
      });
      if (!isRecord(data) || typeof data.deleted !== "number") {
        throw new ApiError(status, "INVALID_RESPONSE", "Unexpected delete gap plan response.");
      }
      return data as { deleted: number };
    },
  );
}

/** Idempotently graduate a gap plan into a Proof Vault entry tagged with the skill. */
export async function graduateGapPlan(
  planId: number,
  payload: GapPlanGraduatePayload = {},
): Promise<GapPlanGraduateResult> {
  assertPositiveId(planId, "Gap plan");
  const { baseUrl } = await getRequestConfig();
  return withStatelessFallback(
    baseUrl,
    () => graduateLocalGapPlan(planId, payload),
    async () => {
      const { status, data } = await requestJson(`/api/v1/gap-plans/${planId}/graduate`, {
        method: "POST",
        body: payload,
      });
      if (!isRecord(data) || !isRecord(data.plan) || !isRecord(data.proof_item) || typeof data.created !== "boolean") {
        throw new ApiError(status, "INVALID_RESPONSE", "Unexpected graduate gap plan response.");
      }
      return data as unknown as GapPlanGraduateResult;
    },
  );
}
