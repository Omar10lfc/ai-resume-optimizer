import { isExtension } from "./lib/storage.ts";
import type {
  ApiErrorEnvelope,
  ApplicationDetail,
  ApplicationSummary,
  ChapterStage,
  ClassifiedNoteLine,
  JourneyInsights,
  LatexTemplate,
  LicenseStatus,
  LlmProviderId,
  OptimizationResult,
  PaginatedApplicationsResponse,
  PaperSize,
  ProofItem,
  RemotePreference,
  RunStatusSnapshot,
  Step1DonePayload,
  StoryLens,
  TriagePreferences,
  VaultMatchHit,
} from "./types.ts";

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

  if (isExtension()) {
    await chrome.storage.local.set(updated);
  } else {
    try {
      localStorage.setItem("resume_optimizer_settings", JSON.stringify(updated));
    } catch {
      // ignore
    }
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

function buildAuthHeaders(settings: ExtensionSettings): Record<string, string> {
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

  if (settings.licenseKey) {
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
): Promise<{ baseUrl: string; headers: Record<string, string> }> {
  const settings = settingsOverride ?? (await getSettings());
  const headers = buildAuthHeaders(settings);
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

async function getAuthHeaders(): Promise<Record<string, string>> {
  const { headers } = await getRequestConfig();
  return headers;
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
  const res = await fetch(`${baseUrl}/api/v1/applications/${id}`, {
    method: "DELETE",
    headers,
  });
  if (!res.ok) throw await parseApiError(res);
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
) {
  try {
    const { baseUrl, headers } = await getRequestConfig();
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
  return streamStep("/api/v1/step1", formData, callbacks, "done", options);
}

export async function runStep2(
  formData: FormData,
  callbacks: StreamCallbacks<OptimizationResult>,
  options?: StepRequestOptions,
) {
  const qs = options?.includeDiff === "original" ? "?include_diff=original" : "";
  return streamStep(`/api/v1/step2${qs}`, formData, callbacks, "result", options);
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
  const headers = await getAuthHeaders();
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

/** Bookmark a job description as a saved chapter (deduped by JD on the server). */
export async function createApplicationBookmark(payload: {
  title?: string;
  job_text: string;
  note?: string;
}): Promise<{ application: ApplicationSummary; created: boolean }> {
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
}

/** Update an application's chapter stage, personal note, and/or company values. */
export async function updateApplication(
  id: number,
  patch: { status?: ChapterStage | "active" | "rejected"; note?: string; company_values?: string },
): Promise<ApplicationSummary> {
  assertPositiveId(id, "Application");
  const { status, data } = await requestJson(`/api/v1/applications/${id}`, {
    method: "PATCH",
    body: patch,
  });
  if (!isRecord(data) || typeof data.id !== "number") {
    throw new ApiError(status, "INVALID_RESPONSE", "Unexpected application update response.");
  }
  return data as unknown as ApplicationSummary;
}

/** Fetch weekly effort, stage distribution, and recurring field gaps for Journey. */
export async function fetchJourneyInsights(): Promise<JourneyInsights> {
  const { status, data } = await requestJson("/api/v1/journey/insights");
  if (
    !isRecord(data) ||
    !isRecord(data.weekly_effort) ||
    !isRecord(data.stage_counts) ||
    !Array.isArray(data.field_gaps) ||
    (data.overdue_followups !== undefined && !Array.isArray(data.overdue_followups)) ||
    (data.funnel !== undefined && !isRecord(data.funnel))
  ) {
    throw new ApiError(status, "INVALID_RESPONSE", "Unexpected journey insights response.");
  }
  return data as unknown as JourneyInsights;
}

/** List Proof Vault stories newest-first, optionally filtered by query or skill. */
export async function fetchVaultItems(params?: {
  q?: string;
  skill?: string;
}): Promise<ProofItem[]> {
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
  source_app_id?: number | null;
}): Promise<ProofItem> {
  const { status, data } = await requestJson("/api/v1/vault", {
    method: "POST",
    body: payload,
  });
  return assertProofItemPayload(data, status, "Unexpected proof item response.");
}

/** Partially update an existing Proof Vault story. */
export async function updateVaultItem(
  id: number,
  patch: Partial<{ title: string; story: string; skills: string[]; story_lens: StoryLens; source_app_id: number | null }>,
): Promise<ProofItem> {
  assertPositiveId(id, "Proof item");
  const { status, data } = await requestJson(`/api/v1/vault/${id}`, {
    method: "PATCH",
    body: patch,
  });
  return assertProofItemPayload(data, status, "Unexpected proof item update response.");
}

/** Delete a Proof Vault story by ID. */
export async function deleteVaultItem(id: number): Promise<void> {
  assertPositiveId(id, "Proof item");
  const { baseUrl, headers } = await getRequestConfig();
  const res = await fetch(`${baseUrl}/api/v1/vault/${id}`, {
    method: "DELETE",
    headers,
  });
  if (!res.ok) throw await parseApiError(res);
}

/** Match Proof Vault stories deterministically against gap labels. */
export async function matchVaultGaps(gapLabels: string[]): Promise<VaultMatchHit[]> {
  if (!gapLabels.length) return [];
  const { status, data } = await requestJson("/api/v1/vault/match", {
    method: "POST",
    body: { gap_labels: gapLabels },
  });
  if (!isRecord(data) || !Array.isArray(data.matches)) {
    throw new ApiError(status, "INVALID_RESPONSE", "Unexpected vault match response.");
  }
  return data.matches as VaultMatchHit[];
}

/** Read current Polar license and trial status (returns null when unreachable). */
export async function fetchLicenseStatus(
  settingsOverride?: ExtensionSettings,
): Promise<LicenseStatus | null> {
  try {
    const { baseUrl, headers } = await getRequestConfig(settingsOverride);
    const res = await fetch(`${baseUrl}/api/v1/license/status`, { headers });
    if (!res.ok) return null;
    const data: unknown = await res.json();
    return isRecord(data) && typeof data.unlocked === "boolean"
      ? (data as unknown as LicenseStatus)
      : null;
  } catch {
    return null;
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
  delete headers["X-Canto-License-Key"];
  const res = await fetch(`${baseUrl}/api/v1/license/validate`, {
    method: "POST",
    headers: { ...headers, "Content-Type": "application/json" },
    body: JSON.stringify({ license_key: trimmed }),
  });
  if (!res.ok) throw await parseApiError(res);
  let data: unknown;
  try {
    data = await res.json();
  } catch {
    throw new ApiError(res.status, "INVALID_RESPONSE", "Unexpected license response.");
  }
  if (!isRecord(data) || typeof data.unlocked !== "boolean") {
    throw new ApiError(res.status, "INVALID_RESPONSE", "Unexpected license response.");
  }
  return data as unknown as LicenseStatus;
}
