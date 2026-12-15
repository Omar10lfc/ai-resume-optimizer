/**
 * Gap editor decision builders (zero regex/keyword classification mirrors).
 *
 * All gap-group and note-line classification rules live exclusively in backend
 * module `agent/review_intake.py`. This module formats parsed gap chips,
 * applies local UI toggles to backend classifications, builds structured
 * `ReviewDecisions` payloads for Step 2, and updates post-run gap
 * confirmations cleanly.
 */

import type {
  ClassifiedNoteLine,
  GapGroup,
  NoteLineClass,
  ReviewDecisions,
  ServerGapItem,
} from "../types";

export type {
  ClassifiedNoteLine,
  GapGroup,
  NoteLineClass,
  ReviewDecisions,
  ServerGapItem,
};

export interface GapItem {
  id: string;
  label: string;
  group: GapGroup;
  note?: string;
}

const VALID_GROUPS = new Set<GapGroup>(["tool", "concept", "general"]);

function normalize(label: string): string {
  return label.toLowerCase().trim();
}

function cleanGapLabel(raw: string): string {
  return (raw || "")
    .replace(/^\s*(?:[-•*·]|\d+[.)])\s*/, "")
    .replace(/[\u00a0\u2007\u202f]/g, " ")
    .replace(/[\u2010\u2011\u2012\ufe63]/g, "-")
    .trim();
}

/** Sentinel prefix avoids id collisions across re-runs (React keys). */
let idCounter = 0;
function nextId(): string {
  idCounter = (idCounter + 1) % 1_000_000;
  return "gap-" + idCounter;
}

export const GROUP_ORDER: GapGroup[] = ["tool", "concept", "general"];

export const GROUP_LABELS: Record<GapGroup, string> = {
  tool: "Tools and platforms",
  concept: "Concepts and methods",
  general: "General skills",
};

/**
 * Turns Step 1 backend `gap_items` (or raw fallback text) into editable UI chips.
 */
export function parseGapSkills(raw: string, serverItems?: ServerGapItem[]): GapItem[] {
  const seen = new Set<string>();
  const items: GapItem[] = [];

  if (serverItems && serverItems.length > 0) {
    for (const item of serverItems) {
      const label = cleanGapLabel(item.label);
      if (!label || label.length > 120 || !/[\p{L}\p{N}]/u.test(label)) continue;
      if (/^(?:missing(?:\s+skills?)?|skills?)\s*:?$/i.test(label)) continue;
      const key = normalize(label);
      if (seen.has(key)) continue;
      seen.add(key);
      const group: GapGroup = VALID_GROUPS.has(item.group) ? item.group : "general";
      items.push({ id: nextId(), label, group });
    }
    return items;
  }

  for (const line of (raw || "").split(/\r?\n/)) {
    const label = cleanGapLabel(line);
    if (!label || label.length > 120 || !/[\p{L}\p{N}]/u.test(label)) continue;
    if (/^(?:missing(?:\s+skills?)?|skills?)\s*:?$/i.test(label)) continue;
    const key = normalize(label);
    if (seen.has(key)) continue;
    seen.add(key);
    items.push({ id: nextId(), label, group: "general" });
  }
  return items;
}

export function normalizeNoteLine(s: string): string {
  return (s || "")
    .replace(/[\u00a0\u2007\u202f]/g, " ")
    .replace(/[\u2010-\u2012\u2212]/g, "-")
    .trim()
    .toLowerCase()
    .replace(/^[-*+•]\s*/, "")
    .replace(/\s+/g, " ");
}

/** Applies instant UI toggle overrides onto backend-classified note lines. */
export function applyLineOverrides(
  lines: ClassifiedNoteLine[],
  overrides: Record<number, NoteLineClass> = {},
): ClassifiedNoteLine[] {
  return lines.map((line) => {
    const override = overrides[line.index];
    const effectiveClass = override ?? line.defaultClass;
    const overridden = override !== undefined && override !== line.defaultClass;
    const requiresTruthConfirmation =
      effectiveClass === "experience" && line.matchedGapTools.length > 0;
    return {
      ...line,
      effectiveClass,
      overridden,
      requiresTruthConfirmation,
    };
  });
}

/** Fail-closed offline fallback when the classifier endpoint is unreachable. */
export function fallbackClassifyLines(freeText: string): ClassifiedNoteLine[] {
  const out: ClassifiedNoteLine[] = [];
  (freeText || "").split(/\r?\n/).forEach((rawLine, index) => {
    const raw = rawLine.trim();
    if (!raw) return;
    out.push({
      index,
      raw,
      defaultClass: "gap",
      effectiveClass: "gap",
      overridden: false,
      matchedGapTools: [],
      requiresTruthConfirmation: false,
    });
  });
  return out;
}

export interface BuiltReviewPayload {
  decisions: ReviewDecisions;
  notes: string;
  isDefault: boolean;
}

export interface VaultDraft {
  title: string;
  story: string;
  skills: string[];
}

export interface CreatedVaultDraftRef {
  id: number;
  key: string;
}

export type VaultDraftAction =
  | { action: "none" }
  | { action: "reuse"; id: number }
  | { action: "create"; key: string; draft: VaultDraft };

/** Formats a Proof Vault story title + body into a single concise evidence line. */
export function formatVaultStoryNote(item: { title: string; story: string }): string {
  const title = (item.title || "").trim();
  const story = (item.story || "").trim();
  if (title && story) return `${title}: ${story}`;
  return title || story;
}

/** Computes the combined character length of free notes, chip notes, and Vault stories. */
export function computeCombinedNotesLength(
  freeNotes: string,
  chipNotes: string[],
  selectedVaultStories: ReadonlyArray<{ title: string; story: string }>,
): number {
  const parts: string[] = [];
  const cleanFree = (freeNotes || "").trim();
  if (cleanFree) parts.push(cleanFree);
  for (const note of chipNotes) {
    const cleanChip = (note || "").trim();
    if (cleanChip) parts.push(cleanChip);
  }
  for (const item of selectedVaultStories) {
    const formatted = formatVaultStoryNote(item);
    if (formatted) parts.push(formatted);
  }
  return parts.join("\n").length;
}

export function dedupeSkillsList(rawSkills: ReadonlyArray<string>): string[] {
  const skills: string[] = [];
  const seen = new Set<string>();
  for (const raw of rawSkills) {
    const clean = (raw || "").trim().slice(0, 120);
    if (!clean) continue;
    const key = clean.toLowerCase();
    if (seen.has(key)) continue;
    seen.add(key);
    skills.push(clean);
    if (skills.length >= 20) break;
  }
  return skills;
}

/** Derives a prefilled Vault story draft from noted chips and confirmed experience lines. */
export function deriveDefaultVaultDraft(
  chips: ReadonlyArray<{ label: string; note?: string }>,
  confirmedLines: ReadonlyArray<string>,
): VaultDraft | null {
  const notedChips = chips.filter((chip) => Boolean((chip.note || "").trim()));
  const cleanLines = confirmedLines.map((line) => (line || "").trim()).filter(Boolean);
  if (notedChips.length === 0 && cleanLines.length === 0) return null;

  const skills = dedupeSkillsList(notedChips.map((chip) => chip.label));
  const storyParts = [
    ...notedChips.map((chip) =>
      formatVaultStoryNote({ title: chip.label, story: chip.note ?? "" }),
    ),
    ...cleanLines,
  ].filter(Boolean);
  const story = storyParts.join("\n").slice(0, 1500).trim();
  if (!story) return null;

  let title = "";
  if (notedChips.length > 0) {
    title = (notedChips[0].label || "").trim().slice(0, 120);
  }
  if (!title && cleanLines.length > 0) {
    const stripped = cleanLines[0].replace(/^[-*•]+\s*/, "").trim();
    title = stripped.split(/\s+/).filter(Boolean).slice(0, 6).join(" ").slice(0, 120);
    if (!title) {
      title = cleanLines[0].slice(0, 120);
    }
  }
  if (!title) return null;

  return { title, story, skills };
}

/** Resolves whether a Vault draft should be skipped, reused across retries, or created. */
export function resolveVaultDraftAction(
  draft: VaultDraft | null,
  existing: CreatedVaultDraftRef | null,
): VaultDraftAction {
  if (!draft) return { action: "none" };
  const title = (draft.title || "").trim().slice(0, 120);
  const story = (draft.story || "").trim().slice(0, 1500);
  if (!title || !story) return { action: "none" };

  const skills = dedupeSkillsList(draft.skills ?? []);
  const key = `${title}\u0000${story}`;
  if (
    existing &&
    Number.isSafeInteger(existing.id) &&
    existing.id >= 1 &&
    existing.key === key
  ) {
    return { action: "reuse", id: existing.id };
  }
  return { action: "create", key, draft: { title, story, skills } };
}

/** Builds structured `ReviewDecisions` plus a human-readable `notes` fallback. */
export function buildReviewDecisions(
  freeText: string,
  items: GapItem[],
  removedLabels: string[],
  classifiedLines: ClassifiedNoteLine[],
  truthConfirmations: Record<number, boolean> = {},
  selectedVaultStories: ReadonlyArray<{ title: string; story: string }> = [],
): BuiltReviewPayload {
  const byIdx = new Map<number, ClassifiedNoteLine>(
    classifiedLines.map((line) => [line.index, line]),
  );
  const confirmedEvidence: string[] = [];
  const keptGaps: string[] = [];
  const declinedGaps = removedLabels.map((lbl) => lbl.trim()).filter(Boolean);

  const textLines: string[] = [];
  (freeText || "").split(/\r?\n/).forEach((rawLine, idx) => {
    const s = rawLine.trim();
    if (!s) return;
    const entry = byIdx.get(idx);
    const heldByTruthGate = Boolean(
      entry && entry.requiresTruthConfirmation && !truthConfirmations[idx],
    );
    const isConfirmedExperience = Boolean(
      entry && entry.effectiveClass === "experience" && !heldByTruthGate,
    );

    if (isConfirmedExperience) {
      confirmedEvidence.push(s);
      textLines.push(entry!.overridden ? `[confirmed] ${s}` : s);
    } else {
      keptGaps.push(s);
      if (heldByTruthGate || (entry && entry.overridden) || !entry) {
        textLines.push(`[gap] ${s}`);
      } else {
        textLines.push(s);
      }
    }
  });

  const confirmedKeys = new Set(confirmedEvidence.map(normalizeNoteLine));
  const vaultNotes: string[] = [];
  const seenVaultKeys = new Set<string>();
  for (const story of selectedVaultStories) {
    const formatted = formatVaultStoryNote(story);
    if (!formatted) continue;
    const key = normalizeNoteLine(formatted);
    if (!key || seenVaultKeys.has(key)) continue;
    seenVaultKeys.add(key);
    vaultNotes.push(formatted);
    if (!confirmedKeys.has(key)) {
      confirmedKeys.add(key);
      confirmedEvidence.push(formatted);
    }
  }

  const lines: string[] = [];
  const text = textLines.join("\n").trim();
  if (text) lines.push(text);
  for (const entry of vaultNotes) {
    lines.push(`[confirmed] ${entry}`);
  }

  const kept = items.filter((i) => (i.note || "").trim());
  const bare = items.filter((i) => !(i.note || "").trim());

  for (const item of kept) {
    const formatted = `- ${item.label}: ${(item.note || "").trim()}`;
    keptGaps.push(formatted);
    lines.push(formatted);
  }
  for (const item of bare) {
    const formatted = `- ${item.label}`;
    keptGaps.push(formatted);
    lines.push(formatted);
  }
  if (declinedGaps.length > 0) {
    lines.push(`Do NOT feature: ${declinedGaps.join(", ")}.`);
  }

  return {
    decisions: {
      confirmed_evidence: confirmedEvidence,
      kept_gaps: keptGaps,
      declined_gaps: declinedGaps,
    },
    notes: lines.join("\n"),
    isDefault:
      text === "" && items.length === 0 && declinedGaps.length === 0 && vaultNotes.length === 0,
  };
}

/** Appends a post-run gap confirmation directly into `confirmed_evidence`. */
export function appendConfirmedGapEvidence(
  prev: ReviewDecisions | null,
  prevNotes: string,
  gap: string,
  note: string,
): { decisions: ReviewDecisions; notes: string } {
  const cleanNote = note.trim();
  const gapLabel = cleanGapLabel(gap) || gap.trim();
  const confirmedEntry = cleanNote ? `${gapLabel}: ${cleanNote}` : gapLabel;
  const targetKey = normalizeNoteLine(gapLabel);

  const matchesGap = (entry: string): boolean => {
    const norm = normalizeNoteLine(entry);
    if (!norm || !targetKey) return false;
    const head = norm.split(":", 1)[0].trim();
    return norm === targetKey || (targetKey.length >= 3 && head === targetKey);
  };

  const nextConfirmed = [...(prev?.confirmed_evidence ?? [])];
  const entryKey = normalizeNoteLine(confirmedEntry);
  if (confirmedEntry && !nextConfirmed.some((e) => normalizeNoteLine(e) === entryKey)) {
    nextConfirmed.push(confirmedEntry);
  }

  const nextKept = (prev?.kept_gaps ?? []).filter((g) => !matchesGap(g));
  const nextDeclined = (prev?.declined_gaps ?? []).filter((g) => !matchesGap(g));
  const inheritedRawNotes =
    prev?.raw_notes ?? (prev === null && prevNotes.trim() ? prevNotes.trim() : undefined);

  const decisions: ReviewDecisions = {
    confirmed_evidence: nextConfirmed,
    kept_gaps: nextKept,
    declined_gaps: nextDeclined,
    ...(inheritedRawNotes ? { raw_notes: inheritedRawNotes } : {}),
  };

  const tagLine = confirmedEntry ? `[confirmed] ${confirmedEntry}` : "";
  const nextNotes = [prevNotes.trim(), tagLine].filter(Boolean).join("\n");
  return { decisions, notes: nextNotes };
}
