/**
 * Pure draft autosave and payload serialization helpers for Post-Interview
 * Debriefs (Task V2.3-1). Zero LLM calls; safe when storage is unavailable.
 */

import type {
  DebriefCreatePayload,
  DebriefQuestionCategory,
  DebriefQuestionEntry,
} from "../types.ts";

export const DEBRIEF_RAW_THOUGHTS_MAX = 6000;
export const DEBRIEF_MAX_QUESTIONS = 30;
export const DEBRIEF_ROUND_MAX = 80;
export const DEBRIEF_INTERVIEWERS_MAX = 200;
export const DEBRIEF_NEXT_STEP_MAX = 600;

export const DEBRIEF_ROUND_PRESETS: readonly string[] = [
  "Recruiter screen",
  "Hiring manager",
  "Technical",
  "System design",
  "Case study",
  "Final",
];

export const DEBRIEF_CATEGORY_OPTIONS: ReadonlyArray<{
  id: DebriefQuestionCategory;
  label: string;
}> = [
  { id: "technical", label: "Technical" },
  { id: "behavioral", label: "Behavioral" },
  { id: "system_design", label: "System design" },
  { id: "domain", label: "Domain & product" },
  { id: "curveball", label: "Curveball" },
];

export interface DebriefDraft {
  round_label: string;
  interviewed_date: string;
  interviewer_names: string;
  raw_thoughts: string;
  questions: DebriefQuestionEntry[];
  landed_vault_ids: number[];
  flat_vault_ids: number[];
  next_step_note: string;
}

export interface StorageLike {
  getItem(key: string): string | null;
  setItem(key: string, value: string): void;
  removeItem(key: string): void;
}

const VALID_CATEGORIES = new Set<DebriefQuestionCategory>([
  "technical",
  "behavioral",
  "system_design",
  "domain",
  "curveball",
]);

let questionSeq = 0;

function nextQuestionId(): string {
  questionSeq = (questionSeq + 1) % 1_000_000;
  return `q-${Date.now()}-${questionSeq}`;
}

export function todayIsoDate(): string {
  const now = new Date();
  const y = now.getFullYear();
  const m = String(now.getMonth() + 1).padStart(2, "0");
  const d = String(now.getDate()).padStart(2, "0");
  return `${y}-${m}-${d}`;
}

export function epochToIsoDate(tsSec: number | null | undefined): string {
  if (typeof tsSec !== "number" || !Number.isFinite(tsSec) || tsSec <= 0) {
    return todayIsoDate();
  }
  const dt = new Date(tsSec * 1000);
  const y = dt.getFullYear();
  const m = String(dt.getMonth() + 1).padStart(2, "0");
  const d = String(dt.getDate()).padStart(2, "0");
  return `${y}-${m}-${d}`;
}

export function isoDateToEpoch(iso: string): number | null {
  const trimmed = (iso || "").trim();
  const match = /^(\d{4})-(\d{2})-(\d{2})$/.exec(trimmed);
  if (!match) return null;
  const year = Number(match[1]);
  const month = Number(match[2]);
  const day = Number(match[3]);
  const ms = Date.UTC(year, month - 1, day, 12, 0, 0);
  return Number.isFinite(ms) ? Math.floor(ms / 1000) : null;
}

export function createEmptyQuestionEntry(): DebriefQuestionEntry {
  return {
    id: nextQuestionId(),
    prompt: "",
    category: "technical",
    stumped_me: false,
    my_answer: "",
    better_next_time: "",
    tags: [],
  };
}

export function createEmptyDebriefDraft(): DebriefDraft {
  return {
    round_label: "",
    interviewed_date: todayIsoDate(),
    interviewer_names: "",
    raw_thoughts: "",
    questions: [],
    landed_vault_ids: [],
    flat_vault_ids: [],
    next_step_note: "",
  };
}

export function debriefDraftStorageKey(appId: number): string {
  return `canto_debrief_draft_${appId}`;
}

function defaultStorage(): StorageLike | null {
  try {
    if (typeof window !== "undefined" && window.localStorage) {
      return window.localStorage;
    }
  } catch {
    return null;
  }
  return null;
}

export function hasUnsavedDebriefContent(draft: DebriefDraft): boolean {
  if (draft.round_label.trim()) return true;
  if (draft.interviewer_names.trim()) return true;
  if (draft.raw_thoughts.trim()) return true;
  if (draft.next_step_note.trim()) return true;
  if (draft.landed_vault_ids.length > 0) return true;
  if (draft.flat_vault_ids.length > 0) return true;
  return draft.questions.some(
    (q) =>
      q.prompt.trim().length > 0 ||
      q.my_answer.trim().length > 0 ||
      q.better_next_time.trim().length > 0 ||
      q.tags.length > 0,
  );
}

function normalizeQuestion(raw: unknown, idx: number): DebriefQuestionEntry | null {
  if (!raw || typeof raw !== "object") return null;
  const obj = raw as Record<string, unknown>;
  const rawCat = typeof obj.category === "string" ? obj.category.toLowerCase() : "technical";
  const category: DebriefQuestionCategory = VALID_CATEGORIES.has(rawCat as DebriefQuestionCategory)
    ? (rawCat as DebriefQuestionCategory)
    : "technical";
  const tags = Array.isArray(obj.tags)
    ? obj.tags
        .filter((t): t is string => typeof t === "string")
        .map((t) => t.trim().slice(0, 40))
        .filter(Boolean)
        .slice(0, 8)
    : [];
  return {
    id:
      typeof obj.id === "string" && obj.id.trim()
        ? obj.id.trim().slice(0, 64)
        : `q-restored-${idx + 1}`,
    prompt: typeof obj.prompt === "string" ? obj.prompt.slice(0, 500) : "",
    category,
    stumped_me: Boolean(obj.stumped_me),
    my_answer: typeof obj.my_answer === "string" ? obj.my_answer.slice(0, 2000) : "",
    better_next_time:
      typeof obj.better_next_time === "string" ? obj.better_next_time.slice(0, 2000) : "",
    tags,
  };
}

function normalizeIds(raw: unknown): number[] {
  if (!Array.isArray(raw)) return [];
  const out: number[] = [];
  const seen = new Set<number>();
  for (const val of raw) {
    if (typeof val === "number" && Number.isSafeInteger(val) && val > 0 && !seen.has(val)) {
      seen.add(val);
      out.push(val);
      if (out.length >= 30) break;
    }
  }
  return out;
}

export function saveDebriefDraft(
  appId: number,
  draft: DebriefDraft,
  storage: StorageLike | null = defaultStorage(),
): boolean {
  if (!storage || !Number.isSafeInteger(appId) || appId <= 0) return false;
  try {
    storage.setItem(debriefDraftStorageKey(appId), JSON.stringify(draft));
    return true;
  } catch {
    return false;
  }
}

export function loadDebriefDraft(
  appId: number,
  storage: StorageLike | null = defaultStorage(),
): DebriefDraft | null {
  if (!storage || !Number.isSafeInteger(appId) || appId <= 0) return null;
  try {
    const raw = storage.getItem(debriefDraftStorageKey(appId));
    if (!raw) return null;
    const parsed = JSON.parse(raw) as unknown;
    if (!parsed || typeof parsed !== "object" || Array.isArray(parsed)) return null;
    const obj = parsed as Record<string, unknown>;
    const questionsRaw = Array.isArray(obj.questions) ? obj.questions : [];
    const questions = questionsRaw
      .slice(0, DEBRIEF_MAX_QUESTIONS)
      .map((item, idx) => normalizeQuestion(item, idx))
      .filter((item): item is DebriefQuestionEntry => item !== null);
    return {
      round_label: typeof obj.round_label === "string" ? obj.round_label.slice(0, DEBRIEF_ROUND_MAX) : "",
      interviewed_date:
        typeof obj.interviewed_date === "string" && /^\d{4}-\d{2}-\d{2}$/.test(obj.interviewed_date)
          ? obj.interviewed_date
          : todayIsoDate(),
      interviewer_names:
        typeof obj.interviewer_names === "string"
          ? obj.interviewer_names.slice(0, DEBRIEF_INTERVIEWERS_MAX)
          : "",
      raw_thoughts:
        typeof obj.raw_thoughts === "string" ? obj.raw_thoughts.slice(0, DEBRIEF_RAW_THOUGHTS_MAX) : "",
      questions,
      landed_vault_ids: normalizeIds(obj.landed_vault_ids),
      flat_vault_ids: normalizeIds(obj.flat_vault_ids),
      next_step_note:
        typeof obj.next_step_note === "string" ? obj.next_step_note.slice(0, DEBRIEF_NEXT_STEP_MAX) : "",
    };
  } catch {
    return null;
  }
}

export function clearDebriefDraft(
  appId: number,
  storage: StorageLike | null = defaultStorage(),
): void {
  if (!storage || !Number.isSafeInteger(appId) || appId <= 0) return;
  try {
    storage.removeItem(debriefDraftStorageKey(appId));
  } catch {
    // Ignore storage removal errors cleanly.
  }
}

export function buildDebriefPayload(draft: DebriefDraft): DebriefCreatePayload {
  const questions = draft.questions
    .map((q) => ({
      id: (q.id || nextQuestionId()).trim().slice(0, 64),
      prompt: q.prompt.trim().slice(0, 500),
      category: VALID_CATEGORIES.has(q.category) ? q.category : "technical",
      stumped_me: Boolean(q.stumped_me),
      my_answer: q.my_answer.trim().slice(0, 2000),
      better_next_time: q.better_next_time.trim().slice(0, 2000),
      tags: q.tags.map((t) => t.trim().slice(0, 40)).filter(Boolean).slice(0, 8),
    }))
    .filter((q) => q.prompt.length > 0)
    .slice(0, DEBRIEF_MAX_QUESTIONS);

  return {
    round_label: draft.round_label.trim().slice(0, DEBRIEF_ROUND_MAX),
    interviewed_at: isoDateToEpoch(draft.interviewed_date),
    interviewer_names: draft.interviewer_names.trim().slice(0, DEBRIEF_INTERVIEWERS_MAX),
    raw_thoughts: draft.raw_thoughts.trim().slice(0, DEBRIEF_RAW_THOUGHTS_MAX),
    questions,
    landed_vault_ids: normalizeIds(draft.landed_vault_ids),
    flat_vault_ids: normalizeIds(draft.flat_vault_ids),
    next_step_note: draft.next_step_note.trim().slice(0, DEBRIEF_NEXT_STEP_MAX),
  };
}
