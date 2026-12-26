import { isExtension } from "./storage.ts";
import type { LicenseStatus } from "../types.ts";

const EXT_KEY = "cantoLicenseCache";
const WEB_KEY = "canto_license_cache";

export const OFFLINE_GRACE_MS = 24 * 60 * 60 * 1000;

interface CachedLicenseEntry {
  fingerprint: string;
  cachedAtMs: number;
  graceUntilMs: number;
  status: LicenseStatus;
}

function fallbackHexDigest(input: string): string {
  // Deterministic 64-hex non-reversible fallback when SubtleCrypto is unavailable.
  const seeds = [0x811c9dc5, 0x9e3779b1, 0x85ebca6b, 0xc2b2ae35, 0x27d4eb2f, 0x165667b1, 0xd3a2646c, 0xfd7046c5];
  const words = seeds.slice();
  for (let i = 0; i < input.length; i += 1) {
    const ch = input.charCodeAt(i);
    for (let j = 0; j < words.length; j += 1) {
      let h = words[j] ^ (ch + j * 31 + i);
      h = Math.imul(h, 0x01000193);
      words[j] = ((h << 13) | (h >>> 19)) >>> 0;
    }
  }
  return words.map((w) => w.toString(16).padStart(8, "0")).join("");
}

export async function sha256Hex(input: string): Promise<string> {
  const subtle = globalThis.crypto?.subtle;
  if (subtle && typeof TextEncoder !== "undefined") {
    try {
      const bytes = new TextEncoder().encode(input);
      const digest = await subtle.digest("SHA-256", bytes);
      return Array.from(new Uint8Array(digest), (b) => b.toString(16).padStart(2, "0")).join("");
    } catch {
      // Fall through to deterministic JS digest when SubtleCrypto rejects.
    }
  }
  return fallbackHexDigest(input);
}

function normalizeBaseUrl(baseUrl: string): string {
  return (baseUrl || "").trim().replace(/\/+$/, "").toLowerCase();
}

async function fingerprintLicense(baseUrl: string, licenseKey: string): Promise<string> {
  return sha256Hex(`canto-license-v1\0${normalizeBaseUrl(baseUrl)}\0${licenseKey.trim()}`);
}

async function readRawEntry(): Promise<CachedLicenseEntry | null> {
  try {
    let raw: unknown = null;
    if (isExtension()) {
      const res = (await chrome.storage.local.get([EXT_KEY])) as Record<string, unknown>;
      raw = res?.[EXT_KEY];
    } else {
      const text = globalThis.localStorage?.getItem(WEB_KEY);
      if (!text) return null;
      raw = JSON.parse(text);
    }
    if (!raw || typeof raw !== "object" || Array.isArray(raw)) return null;
    const obj = raw as Record<string, unknown>;
    if (
      typeof obj.fingerprint !== "string" ||
      typeof obj.cachedAtMs !== "number" ||
      !Number.isFinite(obj.cachedAtMs) ||
      typeof obj.graceUntilMs !== "number" ||
      !Number.isFinite(obj.graceUntilMs) ||
      !obj.status ||
      typeof obj.status !== "object" ||
      Array.isArray(obj.status)
    ) {
      return null;
    }
    return {
      fingerprint: obj.fingerprint,
      cachedAtMs: obj.cachedAtMs,
      graceUntilMs: obj.graceUntilMs,
      status: obj.status as LicenseStatus,
    };
  } catch {
    return null;
  }
}

async function writeRawEntry(entry: CachedLicenseEntry): Promise<void> {
  try {
    if (isExtension()) {
      await chrome.storage.local.set({ [EXT_KEY]: entry });
    } else {
      globalThis.localStorage?.setItem(WEB_KEY, JSON.stringify(entry));
    }
  } catch {
    // Ignore storage quota/restriction errors.
  }
}

/** Cache a granted license check by fingerprint only (never persists the raw key). */
export async function cacheGrantedLicenseStatus(
  baseUrl: string,
  licenseKey: string,
  status: LicenseStatus,
  nowMs = Date.now(),
): Promise<void> {
  const trimmedKey = (licenseKey || "").trim();
  if (!trimmedKey || !status.unlocked || status.status !== "granted") return;

  let graceUntilMs = nowMs + OFFLINE_GRACE_MS;
  if (typeof status.expires_at === "string" && status.expires_at.trim()) {
    const expMs = Date.parse(status.expires_at);
    if (Number.isFinite(expMs)) {
      if (expMs <= nowMs) {
        await clearCachedLicenseStatus();
        return;
      }
      graceUntilMs = Math.min(graceUntilMs, expMs);
    }
  }

  const fingerprint = await fingerprintLicense(baseUrl, trimmedKey);
  const safeStatus: LicenseStatus = {
    required: Boolean(status.required),
    environment: status.environment === "sandbox" ? "sandbox" : "production",
    organization_id: typeof status.organization_id === "string" ? status.organization_id : "",
    unlocked: true,
    status: "granted",
    message: typeof status.message === "string" ? status.message : "Lifetime license is active.",
    display_key: typeof status.display_key === "string" ? status.display_key : null,
    expires_at: typeof status.expires_at === "string" ? status.expires_at : null,
    trial_runs_used: Number.isFinite(status.trial_runs_used) ? status.trial_runs_used : 0,
    trial_runs_limit: Number.isFinite(status.trial_runs_limit) ? status.trial_runs_limit : 2,
    trial_runs_remaining: Number.isFinite(status.trial_runs_remaining) ? status.trial_runs_remaining : 0,
    checkout_url: typeof status.checkout_url === "string" ? status.checkout_url : null,
  };
  await writeRawEntry({ fingerprint, cachedAtMs: nowMs, graceUntilMs, status: safeStatus });
}

/** Read a matching cached granted status while inside the 24h offline grace window. */
export async function readCachedLicenseStatus(
  baseUrl: string,
  licenseKey: string,
  nowMs = Date.now(),
): Promise<LicenseStatus | null> {
  const trimmedKey = (licenseKey || "").trim();
  if (!trimmedKey) return null;
  const entry = await readRawEntry();
  if (!entry) return null;
  const fingerprint = await fingerprintLicense(baseUrl, trimmedKey);
  if (entry.fingerprint !== fingerprint) return null;
  if (nowMs >= entry.graceUntilMs || nowMs < entry.cachedAtMs - 60_000) return null;
  if (typeof entry.status.expires_at === "string" && entry.status.expires_at.trim()) {
    const expMs = Date.parse(entry.status.expires_at);
    if (Number.isFinite(expMs) && expMs <= nowMs) return null;
  }
  return {
    ...entry.status,
    unlocked: true,
    status: "granted",
    message: "Lifetime license active (offline grace cache).",
  };
}

/** Clear cached license grace state from browser or extension storage. */
export async function clearCachedLicenseStatus(): Promise<void> {
  try {
    if (isExtension()) {
      await chrome.storage.local.remove([EXT_KEY]);
    } else {
      globalThis.localStorage?.removeItem(WEB_KEY);
    }
  } catch {
    // Ignore storage removal errors.
  }
}
