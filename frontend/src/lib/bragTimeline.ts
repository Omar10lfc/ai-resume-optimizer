import type { ProofItem } from "../types.ts";

export const CAREER_LOG_REMINDER_KEY = "cantoBragReminderV1";
export const MAX_PROJECT_TAG_LEN = 60;
export const MAX_EVIDENCE_URL_LEN = 500;
export const MONTHLY_REMINDER_SEC = 30 * 86400;
export const QUARTERLY_REMINDER_SEC = 90 * 86400;
export const DEFAULT_SNOOZE_SEC = 14 * 86400;

export type ReminderCadence = "off" | "monthly" | "quarterly";

export interface CareerLogReminderState {
  cadence: ReminderCadence;
  lastPromptedAt: number | null;
  snoozedUntil: number | null;
  lastLoggedAt: number | null;
}

export interface TimelineMonthGroup {
  key: string;
  label: string;
  items: ProofItem[];
}

export interface TimelineQuarterGroup {
  key: string;
  label: string;
  months: TimelineMonthGroup[];
}

const MONTH_NAMES = [
  "January",
  "February",
  "March",
  "April",
  "May",
  "June",
  "July",
  "August",
  "September",
  "October",
  "November",
  "December",
] as const;

export function validateEvidenceUrl(
  raw: string | null | undefined,
): { ok: true; url: string } | { ok: false; error: string } {
  if (raw === null || raw === undefined) return { ok: true, url: "" };
  const trimmed = String(raw).trim();
  if (!trimmed) return { ok: true, url: "" };
  if (trimmed.length > MAX_EVIDENCE_URL_LEN) {
    return {
      ok: false,
      error: `Evidence link must be ${MAX_EVIDENCE_URL_LEN} characters or fewer.`,
    };
  }
  if (/\s|\\/.test(trimmed)) {
    return { ok: false, error: "Evidence link must not contain spaces, backslashes, or control characters." };
  }
  for (let i = 0; i < trimmed.length; i += 1) {
    const code = trimmed.charCodeAt(i);
    if (code < 32 || (code >= 127 && code <= 159)) {
      return { ok: false, error: "Evidence link must not contain spaces or control characters." };
    }
  }
  if (!/^https:\/\//i.test(trimmed)) {
    return { ok: false, error: "Evidence link must start with https:// and include a host." };
  }
  const authority = trimmed.slice("https://".length).split(/[/?#]/, 1)[0] ?? "";
  let parsed: URL;
  try {
    parsed = new URL(trimmed);
  } catch {
    return { ok: false, error: "Enter a valid https:// link." };
  }
  if (parsed.protocol !== "https:" || !parsed.hostname) {
    return { ok: false, error: "Evidence link must start with https:// and include a host." };
  }
  if (parsed.username || parsed.password || authority.includes("@")) {
    return { ok: false, error: "Evidence link must not include embedded credentials." };
  }
  return { ok: true, url: trimmed };
}

export function isoDateToEpoch(iso: string): number | null {
  const match = /^(\d{4})-(\d{2})-(\d{2})$/.exec((iso || "").trim());
  if (!match) return null;
  const year = Number(match[1]);
  const month = Number(match[2]);
  const day = Number(match[3]);
  if (month < 1 || month > 12 || day < 1 || day > 31) return null;
  const dt = new Date(Date.UTC(year, month - 1, day, 12, 0, 0));
  if (
    dt.getUTCFullYear() !== year ||
    dt.getUTCMonth() !== month - 1 ||
    dt.getUTCDate() !== day
  ) {
    return null;
  }
  return dt.getTime() / 1000;
}

export function epochToIsoDate(epoch: number | null | undefined): string {
  if (typeof epoch !== "number" || !Number.isFinite(epoch) || epoch <= 0) {
    return "";
  }
  const dt = new Date(epoch * 1000);
  const y = dt.getUTCFullYear();
  const m = String(dt.getUTCMonth() + 1).padStart(2, "0");
  const d = String(dt.getUTCDate()).padStart(2, "0");
  return `${y}-${m}-${d}`;
}

export function todayIsoDate(): string {
  const dt = new Date();
  const y = dt.getFullYear();
  const m = String(dt.getMonth() + 1).padStart(2, "0");
  const d = String(dt.getDate()).padStart(2, "0");
  return `${y}-${m}-${d}`;
}

export function formatUtcDateLabel(epoch: number | null | undefined): string {
  if (typeof epoch !== "number" || !Number.isFinite(epoch) || epoch <= 0) {
    return "";
  }
  return new Intl.DateTimeFormat(undefined, {
    dateStyle: "medium",
    timeZone: "UTC",
  }).format(new Date(epoch * 1000));
}

export function effectiveItemTimestamp(
  item: Pick<ProofItem, "happened_at" | "created_at">,
): number {
  if (typeof item.happened_at === "number" && Number.isFinite(item.happened_at) && item.happened_at > 0) {
    return item.happened_at;
  }
  if (typeof item.created_at === "number" && Number.isFinite(item.created_at) && item.created_at > 0) {
    return item.created_at;
  }
  return 0;
}

export function groupItemsByQuarterMonth(
  items: ReadonlyArray<ProofItem>,
): TimelineQuarterGroup[] {
  if (items.length === 0) return [];
  const sorted = [...items].sort((a, b) => {
    const diff = effectiveItemTimestamp(b) - effectiveItemTimestamp(a);
    return diff !== 0 ? diff : b.id - a.id;
  });

  const quarterMap = new Map<string, { label: string; months: Map<string, TimelineMonthGroup> }>();
  for (const item of sorted) {
    const ts = effectiveItemTimestamp(item);
    const hasValidDate = ts > 0;
    const dt = hasValidDate ? new Date(ts * 1000) : null;
    const year = dt ? dt.getUTCFullYear() : 0;
    const monthIdx = dt ? dt.getUTCMonth() : 0;
    const quarter = dt ? Math.floor(monthIdx / 3) + 1 : 0;
    const qKey = hasValidDate ? `${year}-Q${quarter}` : "undated";
    const qLabel = hasValidDate ? `Q${quarter} ${year}` : "Undated";
    const mKey = hasValidDate ? `${year}-${String(monthIdx + 1).padStart(2, "0")}` : "undated";
    const mLabel = hasValidDate ? `${MONTH_NAMES[monthIdx]} ${year}` : "No date recorded";

    let qEntry = quarterMap.get(qKey);
    if (!qEntry) {
      qEntry = { label: qLabel, months: new Map() };
      quarterMap.set(qKey, qEntry);
    }
    let mEntry = qEntry.months.get(mKey);
    if (!mEntry) {
      mEntry = { key: mKey, label: mLabel, items: [] };
      qEntry.months.set(mKey, mEntry);
    }
    mEntry.items.push(item);
  }

  return Array.from(quarterMap.entries()).map(([key, entry]) => ({
    key,
    label: entry.label,
    months: Array.from(entry.months.values()),
  }));
}

export function defaultReminderState(): CareerLogReminderState {
  return {
    cadence: "off",
    lastPromptedAt: null,
    snoozedUntil: null,
    lastLoggedAt: null,
  };
}

function positiveSecOrNull(value: unknown): number | null {
  return typeof value === "number" && Number.isFinite(value) && value > 0 ? value : null;
}

export function normalizeReminderState(raw: unknown): CareerLogReminderState {
  if (!raw || typeof raw !== "object" || Array.isArray(raw)) {
    return defaultReminderState();
  }
  const obj = raw as Record<string, unknown>;
  const cadence: ReminderCadence =
    obj.cadence === "monthly" || obj.cadence === "quarterly" ? obj.cadence : "off";
  return {
    cadence,
    lastPromptedAt: positiveSecOrNull(obj.lastPromptedAt),
    snoozedUntil: positiveSecOrNull(obj.snoozedUntil),
    lastLoggedAt: positiveSecOrNull(obj.lastLoggedAt),
  };
}

export function shouldShowCareerLogReminder(
  state: CareerLogReminderState,
  nowSec: number = Date.now() / 1000,
): boolean {
  if (state.cadence === "off") return false;
  if (state.snoozedUntil !== null && nowSec < state.snoozedUntil) return false;
  const interval =
    state.cadence === "monthly" ? MONTHLY_REMINDER_SEC : QUARTERLY_REMINDER_SEC;
  const anchorCandidates = [state.lastPromptedAt, state.lastLoggedAt].filter(
    (v): v is number => typeof v === "number" && Number.isFinite(v) && v > 0,
  );
  if (anchorCandidates.length === 0) return true;
  const latestAnchor = Math.max(...anchorCandidates);
  return nowSec - latestAnchor >= interval;
}

export function applyReminderSnooze(
  state: CareerLogReminderState,
  nowSec: number = Date.now() / 1000,
  days = 14,
): CareerLogReminderState {
  const snoozeSec = Math.max(1, Math.floor(days)) * 86400;
  return {
    ...state,
    snoozedUntil: nowSec + snoozeSec,
  };
}

export function applyReminderDismiss(
  state: CareerLogReminderState,
  nowSec: number = Date.now() / 1000,
): CareerLogReminderState {
  return {
    ...state,
    lastPromptedAt: nowSec,
    snoozedUntil: null,
  };
}

export function applyReminderActivity(
  state: CareerLogReminderState,
  nowSec: number = Date.now() / 1000,
): CareerLogReminderState {
  return {
    ...state,
    lastLoggedAt: nowSec,
  };
}

function hasChromeStorageLocal(): boolean {
  const g = globalThis as { chrome?: { storage?: { local?: { get?: unknown; set?: unknown } } } };
  return Boolean(
    g.chrome?.storage?.local &&
      typeof g.chrome.storage.local.get === "function" &&
      typeof g.chrome.storage.local.set === "function",
  );
}

export async function readCareerLogReminder(): Promise<CareerLogReminderState> {
  try {
    if (hasChromeStorageLocal()) {
      const data = await new Promise<Record<string, unknown>>((resolve) => {
        chrome.storage.local.get([CAREER_LOG_REMINDER_KEY], (items) => {
          resolve((items as Record<string, unknown>) ?? {});
        });
      });
      return normalizeReminderState(data[CAREER_LOG_REMINDER_KEY]);
    }
    const raw = globalThis.localStorage?.getItem(CAREER_LOG_REMINDER_KEY);
    if (!raw) return defaultReminderState();
    return normalizeReminderState(JSON.parse(raw));
  } catch {
    return defaultReminderState();
  }
}

export async function writeCareerLogReminder(
  state: CareerLogReminderState,
): Promise<void> {
  const normalized = normalizeReminderState(state);
  try {
    if (hasChromeStorageLocal()) {
      await new Promise<void>((resolve) => {
        chrome.storage.local.set({ [CAREER_LOG_REMINDER_KEY]: normalized }, () => resolve());
      });
      return;
    }
    globalThis.localStorage?.setItem(CAREER_LOG_REMINDER_KEY, JSON.stringify(normalized));
  } catch {
    // Non-fatal in private browsing or restricted storage contexts.
  }
}
