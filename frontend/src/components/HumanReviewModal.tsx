import React, { useCallback, useEffect, useMemo, useRef, useState } from "react";
import {
  ArrowRight,
  ShieldCheck,
  Lightbulb,
  X,
  ArrowCounterClockwise,
  Notepad,
  Trash,
  CircleNotch,
} from "@phosphor-icons/react";
import { formatInt } from "../lib/format";
import {
  parseGapSkills,
  applyLineOverrides,
  fallbackClassifyLines,
  buildReviewDecisions,
  computeCombinedNotesLength,
  deriveDefaultVaultDraft,
  dedupeSkillsList,
  GROUP_ORDER,
  GROUP_LABELS,
  type GapGroup,
  type NoteLineClass,
  type VaultDraft,
} from "../lib/gaps";
import { classifyReviewNotes, matchVaultGaps } from "../api";
import { CantoSwitch } from "./ui/CantoPrimitives";
import { SpringCheck } from "./ui/SpringCheck";
import type {
  ClassifiedNoteLine,
  GapImportance,
  GapTriageItem,
  ReviewDecisions,
  ServerGapItem,
  TriageFlag,
  VaultMatchHit,
} from "../types";

const IMPORTANCE_RANK: Record<GapImportance, number> = {
  critical: 0,
  high: 1,
  meaningful: 2,
  preferred: 3,
};

const IMPORTANCE_LABELS: Record<GapImportance, string> = {
  critical: "Critical",
  high: "High",
  meaningful: "Meaningful",
  preferred: "Preferred",
};

/**
 * Step 1 -> Step 2 checkpoint UI.
 *
 * setUserNotes is invoked on submit with the composed review string built
 * from free-text notes + kept chips (with per-chip context) + selected Proof
 * Vault stories + an explicit "do not feature" line for deleted chips (so
 * deletes and Vault selections stay compatible with legacy flat notes).
 *
 * Keyboard (chips are buttons with global focus rings):
 *   Delete / Backspace : remove focused chip (one-level undo kept)
 *   U                  : restore last removed chip
 *   Enter              : rename focused chip inline
 *   N                  : open the note field for the focused chip
 *   Esc                : close the inline editor or note field
 */

export interface HumanReviewSubmitMeta {
  vaultItemIds: number[];
  newVaultDraft: VaultDraft | null;
}

export interface VaultMatchStripProps {
  matches: VaultMatchHit[];
  selectedIds: number[];
  onToggle: (id: number) => void;
  isItemDisabled?: (hit: VaultMatchHit) => boolean;
  disabled?: boolean;
  isLoading?: boolean;
}

export const VaultMatchStrip: React.FC<VaultMatchStripProps> = ({
  matches,
  selectedIds,
  onToggle,
  isItemDisabled,
  disabled = false,
  isLoading = false,
}) => {
  return (
    <section
      className="mt-4 p-3 rounded-md2 bg-inset border border-line space-y-2.5"
      aria-label="Matching Proof Vault stories"
    >
      <div className="flex flex-wrap items-center justify-between gap-2">
        <span className="text-2xs font-semibold text-ink-2">
          Matching Proof Vault stories
        </span>
        {isLoading && matches.length > 0 && (
          <span className="text-2xs text-ink-3" role="status">
            Updating matches...
          </span>
        )}
      </div>

      {isLoading && matches.length === 0 ? (
        <p className="text-2xs text-ink-3" role="status">
          Checking your Proof Vault...
        </p>
      ) : matches.length === 0 ? (
        <p className="text-2xs text-ink-3">
          No saved Vault stories matched these gaps yet.
        </p>
      ) : (
        <ul className="space-y-2">
          {matches.map((hit) => {
            const isSelected = selectedIds.includes(hit.item.id);
            const budgetBlocked = Boolean(isItemDisabled?.(hit));
            const rowDisabled = Boolean(disabled) || (!isSelected && budgetBlocked);
            return (
              <li
                key={hit.item.id}
                className="rounded-md2 bg-raised border border-line p-2.5"
              >
                <label
                  className={`flex items-start gap-2.5 ${
                    rowDisabled ? "cursor-not-allowed opacity-70" : "cursor-pointer"
                  }`}
                >
                  <input
                    type="checkbox"
                    className="mt-1 shrink-0 accent-[var(--accent)]"
                    checked={isSelected}
                    disabled={rowDisabled}
                    onChange={() => onToggle(hit.item.id)}
                  />
                  <div className="min-w-0 flex-1 space-y-1">
                    <div className="flex flex-wrap items-center justify-between gap-2">
                      <span className="text-xs font-medium text-ink [overflow-wrap:anywhere]">
                        {hit.item.title}
                      </span>
                      {isSelected && (
                        <span className="inline-flex items-center gap-1 text-2xs font-medium text-ok shrink-0">
                          <SpringCheck className="w-3.5 h-3.5 shrink-0" />
                          Attached
                        </span>
                      )}
                      {!isSelected && budgetBlocked && (
                        <span className="text-2xs font-medium text-warn">
                          Context budget full
                        </span>
                      )}
                    </div>
                    <p className="text-xs text-ink-2 leading-relaxed max-w-[65ch] whitespace-pre-wrap [overflow-wrap:anywhere]">
                      {hit.item.story}
                    </p>
                    {hit.matched_gaps.length > 0 && (
                      <p className="text-2xs text-ink-3 [overflow-wrap:anywhere]">
                        Matches: {hit.matched_gaps.join(", ")}
                      </p>
                    )}
                  </div>
                </label>
              </li>
            );
          })}
        </ul>
      )}
    </section>
  );
};

interface HumanReviewModalProps {
  missingSkills: string;
  userNotes: string;
  setUserNotes: (val: string) => void;
  gapTriage?: GapTriageItem[];
  triageFlags?: TriageFlag[];
  gapItems?: ServerGapItem[];
  classifyNotes?: (
    freeText: string,
    chipLabels: string[],
    signal?: AbortSignal,
  ) => Promise<ClassifiedNoteLine[]>;
  matchVault?: (gapLabels: string[]) => Promise<VaultMatchHit[]>;
  onSubmit: (
    notes: string,
    decisions: ReviewDecisions,
    meta: HumanReviewSubmitMeta,
  ) => void;
  isProcessing: boolean;
  maxNotesChars?: number;
}

interface EditorChip {
  id: string;
  label: string;
  group: GapGroup;
  note?: string;
  removed: boolean;
}

function parseVaultSkillsText(raw: string): string[] {
  return dedupeSkillsList(raw.split(","));
}

export const HumanReviewModal: React.FC<HumanReviewModalProps> = ({
  missingSkills,
  userNotes,
  setUserNotes,
  gapTriage,
  triageFlags,
  gapItems,
  classifyNotes = classifyReviewNotes,
  matchVault = matchVaultGaps,
  onSubmit,
  isProcessing,
  maxNotesChars = 4000,
}) => {
  const triageBySkill = useMemo(() => {
    const map = new Map<string, GapTriageItem>();
    for (const g of gapTriage ?? []) {
      map.set((g.skill || "").trim().toLowerCase(), g);
    }
    return map;
  }, [gapTriage]);
  const [chips, setChips] = useState<EditorChip[]>(() =>
    parseGapSkills(missingSkills, gapItems).map((g) => ({ ...g, removed: false }))
  );
  // Re-parse only when THE LIST ACTUALLY CHANGES (fresh Step 1 run), using the
  // render-phase derived-state idiom React documents for prop-derived lists.
  const [freeNotes, setFreeNotes] = useState(userNotes);
  const [lineOverrides, setLineOverrides] = useState<Record<number, NoteLineClass>>({});
  const [truthConfirmed, setTruthConfirmed] = useState<Record<number, boolean>>({});
  const [serverClassified, setServerClassified] = useState<ClassifiedNoteLine[]>([]);
  const [isClassifying, setIsClassifying] = useState(() => Boolean(userNotes.trim()));
  const [classifyOffline, setClassifyOffline] = useState(false);
  const [lastRemoved, setLastRemoved] = useState<EditorChip | null>(null);
  const [vaultMatchState, setVaultMatchState] = useState<{
    key: string;
    matches: VaultMatchHit[];
  }>({ key: "", matches: [] });
  const [selectedVaultIds, setSelectedVaultIds] = useState<number[]>([]);
  const [saveToVault, setSaveToVault] = useState(true);
  const [vaultTitleOverride, setVaultTitleOverride] = useState<string | null>(null);
  const [vaultSkillsOverride, setVaultSkillsOverride] = useState<string | null>(null);

  const [editingId, setEditingId] = useState<string | null>(null);
  const [editingValue, setEditingValue] = useState("");
  const [noteId, setNoteId] = useState<string | null>(null);
  const [noteValue, setNoteValue] = useState("");
  const [lastRaw, setLastRaw] = useState(missingSkills);
  const [lastGapItems, setLastGapItems] = useState(gapItems);
  const [lastTriageFlags, setLastTriageFlags] = useState(triageFlags);
  const [dismissedFlagKeys, setDismissedFlagKeys] = useState<string[]>([]);
  const [resetTick, setResetTick] = useState(0);
  if (missingSkills !== lastRaw || gapItems !== lastGapItems || triageFlags !== lastTriageFlags) {
    setLastRaw(missingSkills);
    setLastGapItems(gapItems);
    setLastTriageFlags(triageFlags);
    setDismissedFlagKeys([]);
    setResetTick((t) => t + 1);
    setChips(parseGapSkills(missingSkills, gapItems).map((g) => ({ ...g, removed: false })));
    setFreeNotes(userNotes); // fresh run: adopt whatever App holds (reset => "")
    setLineOverrides({});
    setTruthConfirmed({});
    setServerClassified([]);
    setIsClassifying(Boolean(userNotes.trim()));
    setClassifyOffline(false);
    setLastRemoved(null);
    setVaultMatchState({ key: "", matches: [] });
    setSelectedVaultIds([]);
    setSaveToVault(true);
    setVaultTitleOverride(null);
    setVaultSkillsOverride(null);
    setEditingId(null);
    setEditingValue("");
    setNoteId(null);
    setNoteValue("");
  }

  const editInputRef = useRef<HTMLInputElement>(null);
  const noteInputRef = useRef<HTMLInputElement>(null);

  useEffect(() => {
    if (editingId) editInputRef.current?.focus();
  }, [editingId]);
  useEffect(() => {
    if (noteId) noteInputRef.current?.focus();
  }, [noteId]);

  const keptChips = useMemo(() => chips.filter((c) => !c.removed), [chips]);
  const removedLabels = useMemo(
    () => chips.filter((c) => c.removed).map((c) => c.label),
    [chips],
  );

  const grouped = useMemo(() => {
    const map = new Map<GapGroup, EditorChip[]>();
    for (const group of GROUP_ORDER) map.set(group, []);
    for (const chip of keptChips) {
      map.get(chip.group)?.push(chip);
    }
    for (const group of GROUP_ORDER) {
      map.get(group)!.sort((a, b) => {
        const impA = triageBySkill.get(a.label.trim().toLowerCase())?.importance;
        const impB = triageBySkill.get(b.label.trim().toLowerCase())?.importance;
        const rankA = impA ? IMPORTANCE_RANK[impA] : 4;
        const rankB = impB ? IMPORTANCE_RANK[impB] : 4;
        if (rankA !== rankB) return rankA - rankB;
        return a.label.localeCompare(b.label);
      });
    }
    return map;
  }, [keptChips, triageBySkill]);

  const activeCount = keptChips.length;
  const removedCount = chips.length - activeCount;
  const noteCount = keptChips.filter((c) => (c.note || "").trim()).length;

  const handleRemove = useCallback(
    (id: string) => {
      const target = chips.find((c) => c.id === id);
      if (!target || target.removed) return;
      setLastRemoved(target);
      setChips((prev) => prev.map((c) => (c.id === id ? { ...c, removed: true } : c)));
    },
    [chips]
  );

  const handleUndoLast = useCallback(() => {
    if (!lastRemoved) return;
    setChips((prev) => prev.map((c) => (c.id === lastRemoved.id ? { ...c, removed: false } : c)));
    setLastRemoved(null);
  }, [lastRemoved]);

  const handleRestore = useCallback((id: string) => {
    setLastRemoved(null);
    setChips((prev) => prev.map((c) => (c.id === id ? { ...c, removed: false } : c)));
  }, []);

  const commitEdit = useCallback(() => {
    if (!editingId) return;
    const value = editingValue.trim().slice(0, 120);
    setChips((prev) => prev.map((c) => (c.id === editingId ? { ...c, label: value || c.label } : c)));
    setEditingId(null);
    setEditingValue("");
  }, [editingId, editingValue]);

  const commitNote = useCallback(() => {
    if (!noteId) return;
    const value = noteValue.trim().slice(0, 300);
    setChips((prev) => prev.map((c) => (c.id === noteId ? { ...c, note: value || undefined } : c)));
    setNoteId(null);
    setNoteValue("");
  }, [noteId, noteValue]);

  const chipLabelsKey = useMemo(
    () => JSON.stringify(chips.map((c) => c.label)),
    [chips]
  );

  const activeChipLabels = useMemo(
    () => keptChips.map((c) => c.label.trim()).filter(Boolean),
    [keptChips],
  );
  const activeChipLabelsKey = useMemo(
    () => JSON.stringify(activeChipLabels),
    [activeChipLabels],
  );

  useEffect(() => {
    if (!freeNotes.trim()) {
      return;
    }

    const controller = new AbortController();
    const timer = setTimeout(() => {
      const labels: string[] = JSON.parse(chipLabelsKey);
      void classifyNotes(freeNotes, labels, controller.signal)
        .then((lines) => {
          if (controller.signal.aborted) return;
          setServerClassified(lines);
          setClassifyOffline(false);
          setIsClassifying(false);
        })
        .catch((err: unknown) => {
          if (
            controller.signal.aborted ||
            (err instanceof DOMException && err.name === "AbortError")
          ) {
            return;
          }
          setServerClassified(fallbackClassifyLines(freeNotes));
          setClassifyOffline(true);
          setIsClassifying(false);
        });
    }, 150);

    return () => {
      clearTimeout(timer);
      controller.abort();
    };
  }, [freeNotes, chipLabelsKey, classifyNotes, resetTick]);

  useEffect(() => {
    if (activeChipLabelsKey === "[]") {
      return;
    }

    let cancelled = false;
    const timer = setTimeout(() => {
      const labels: string[] = JSON.parse(activeChipLabelsKey);
      const boundedLabels = labels.slice(0, 100).map((lbl) => lbl.slice(0, 300));
      void matchVault(boundedLabels)
        .then((hits) => {
          if (cancelled) return;
          const nextMatches = Array.isArray(hits) ? hits : [];
          const nextIds = new Set(nextMatches.map((h) => h.item.id));
          setVaultMatchState({ key: activeChipLabelsKey, matches: nextMatches });
          setSelectedVaultIds((prev) => prev.filter((id) => nextIds.has(id)));
        })
        .catch(() => {
          if (cancelled) return;
          setVaultMatchState({ key: activeChipLabelsKey, matches: [] });
          setSelectedVaultIds([]);
        });
    }, 100);

    return () => {
      cancelled = true;
      clearTimeout(timer);
    };
  }, [activeChipLabelsKey, matchVault, resetTick]);

  const effectiveServerLines = useMemo(
    () => (freeNotes.trim() ? serverClassified : []),
    [freeNotes, serverClassified]
  );

  const classifiedFreeLines = useMemo(
    () => applyLineOverrides(effectiveServerLines, lineOverrides),
    [effectiveServerLines, lineOverrides]
  );

  const classifyingNow = Boolean(freeNotes.trim()) && isClassifying;

  const effectiveVaultMatches = useMemo(
    () => (activeChipLabels.length > 0 ? vaultMatchState.matches : []),
    [activeChipLabels.length, vaultMatchState.matches],
  );
  const isMatchingVault =
    activeChipLabels.length > 0 && vaultMatchState.key !== activeChipLabelsKey;

  const effectiveSelectedVaultIds = useMemo(() => {
    const validIds = new Set(effectiveVaultMatches.map((h) => h.item.id));
    return selectedVaultIds.filter((id) => validIds.has(id));
  }, [effectiveVaultMatches, selectedVaultIds]);

  const selectedVaultItems = useMemo(
    () =>
      effectiveVaultMatches
        .filter((h) => effectiveSelectedVaultIds.includes(h.item.id))
        .map((h) => h.item),
    [effectiveVaultMatches, effectiveSelectedVaultIds],
  );

  const toggleVaultMatch = useCallback((id: number) => {
    setSelectedVaultIds((prev) =>
      prev.includes(id) ? prev.filter((itemId) => itemId !== id) : [...prev, id],
    );
  }, []);

  const toggleLineClass = useCallback((index: number, current: NoteLineClass) => {
    const next: NoteLineClass = current === "experience" ? "gap" : "experience";
    setLineOverrides((prev) => ({ ...prev, [index]: next }));
  }, []);

  const hasUnconfirmedGapUnlock = useMemo(
    () => classifiedFreeLines.some((l) => l.requiresTruthConfirmation && !truthConfirmed[l.index]),
    [classifiedFreeLines, truthConfirmed]
  );

  const chipNotesList = useMemo(
    () => keptChips.map((c) => c.note || ""),
    [keptChips],
  );

  const previewPayload = useMemo(
    () =>
      buildReviewDecisions(
        freeNotes,
        keptChips,
        removedLabels,
        classifiedFreeLines,
        truthConfirmed,
        selectedVaultItems,
      ),
    [freeNotes, keptChips, removedLabels, classifiedFreeLines, truthConfirmed, selectedVaultItems],
  );

  const combinedNotesLength = useMemo(
    () => computeCombinedNotesLength(freeNotes, chipNotesList, selectedVaultItems),
    [freeNotes, chipNotesList, selectedVaultItems],
  );

  const usedNotesChars = Math.max(combinedNotesLength, previewPayload.notes.length);
  const overNotesBudget = usedNotesChars > maxNotesChars;

  const wouldExceedBudget = useCallback(
    (hit: VaultMatchHit): boolean => {
      if (effectiveSelectedVaultIds.includes(hit.item.id)) return false;
      const nextItems = [...selectedVaultItems, hit.item];
      const nextCombined = computeCombinedNotesLength(freeNotes, chipNotesList, nextItems);
      const nextBuilt = buildReviewDecisions(
        freeNotes,
        keptChips,
        removedLabels,
        classifiedFreeLines,
        truthConfirmed,
        nextItems,
      );
      return Math.max(nextCombined, nextBuilt.notes.length) > maxNotesChars;
    },
    [
      effectiveSelectedVaultIds,
      selectedVaultItems,
      freeNotes,
      chipNotesList,
      keptChips,
      removedLabels,
      classifiedFreeLines,
      truthConfirmed,
      maxNotesChars,
    ],
  );

  const confirmedFreeLines = useMemo(
    () =>
      classifiedFreeLines
        .filter(
          (l) =>
            l.effectiveClass === "experience" &&
            !(l.requiresTruthConfirmation && !truthConfirmed[l.index]),
        )
        .map((l) => l.raw),
    [classifiedFreeLines, truthConfirmed],
  );

  const defaultDraft = useMemo(
    () => deriveDefaultVaultDraft(keptChips, confirmedFreeLines),
    [keptChips, confirmedFreeLines],
  );

  const displayedVaultTitle = vaultTitleOverride ?? defaultDraft?.title ?? "";
  const displayedVaultSkills =
    vaultSkillsOverride ?? (defaultDraft ? defaultDraft.skills.join(", ") : "");

  const handleSubmit = () => {
    if (hasUnconfirmedGapUnlock || classifyingNow || overNotesBudget) return;
    const finalTitle = defaultDraft
      ? displayedVaultTitle.trim().slice(0, 120) || defaultDraft.title
      : "";
    const finalSkills = defaultDraft ? parseVaultSkillsText(displayedVaultSkills) : [];
    const newVaultDraft: VaultDraft | null =
      saveToVault && defaultDraft
        ? {
            title: finalTitle,
            story: defaultDraft.story,
            skills: finalSkills,
          }
        : null;

    // Sync state (for retries/reload persistence) AND pass structured decisions
    // + readable notes directly: submit must never depend on committed state.
    setUserNotes(previewPayload.notes);
    onSubmit(previewPayload.notes, previewPayload.decisions, {
      vaultItemIds: effectiveSelectedVaultIds,
      newVaultDraft,
    });
  };

  const chipKeyboard = (chip: EditorChip) => (e: React.KeyboardEvent) => {
    if (editingId === chip.id || noteId === chip.id) return;
    if (e.key === "Delete" || e.key === "Backspace") {
      e.preventDefault();
      handleRemove(chip.id);
    } else if (e.key.toLowerCase() === "u") {
      e.preventDefault();
      handleUndoLast();
    } else if (e.key === "Enter") {
      e.preventDefault();
      setEditingId(chip.id);
      setEditingValue(chip.label);
    } else if (e.key.toLowerCase() === "n") {
      e.preventDefault();
      setNoteId(chip.id);
      setNoteValue(chip.note || "");
    }
  };

  const dismissedFlagSet = new Set(dismissedFlagKeys);
  const visibleTriageFlags = (triageFlags ?? []).filter(
    (flag) => !dismissedFlagSet.has(`${flag.kind}:${flag.detail}:${flag.quote}`),
  );

  return (
    <section className="panel p-4 mb-6" aria-label="Review gap analysis">
      <div className="flex flex-col sm:flex-row sm:items-center justify-between gap-2.5 pb-3 mb-4 border-b border-line">
        <div>
          <h2 className="font-serif text-[18px] font-semibold tracking-tight text-ink">
            Check what fits your experience
          </h2>
          <p className="text-2xs text-ink-3 mt-0.5 font-sans tabular-nums">
            {formatInt(activeCount)} gap{activeCount === 1 ? "" : "s"} detected · {formatInt(noteCount)} with context ·{" "}
            {formatInt(removedCount)} removed
          </p>
        </div>
        <div className="flex items-center gap-1.5 text-2xs font-medium text-ok bg-ok-tint border border-ok/25 px-2.5 py-1.5 rounded-md2 self-start">
          <ShieldCheck weight="bold" className="w-3.5 h-3.5 shrink-0" aria-hidden="true" />
          <span>Truthfulness guardrail active</span>
        </div>
      </div>

      {/* Dismissible pre-craft triage flags (advisory only) */}
      {visibleTriageFlags.length > 0 ? (
        <div className="space-y-2 mb-4" role="region" aria-label="Job fit notices">
          {visibleTriageFlags.map((flag) => {
            const key = `${flag.kind}:${flag.detail}:${flag.quote}`;
            return (
              <div
                key={key}
                className="p-3 rounded-md2 bg-warn-tint border border-warn/25 text-xs text-ink flex items-start justify-between gap-3"
              >
                <div className="min-w-0 space-y-1">
                  <div className="flex flex-wrap items-center gap-2">
                    <span className="font-semibold text-warn">{flag.label}</span>
                    <span className="text-ink-2">{flag.detail}</span>
                  </div>
                  <blockquote className="pl-2.5 border-l-2 border-warn/40 text-ink-2 italic [overflow-wrap:anywhere]">
                    &ldquo;{flag.quote}&rdquo;
                  </blockquote>
                  <p className="text-2xs text-ink-3">
                    Advisory check from your preferences. You decide whether to apply.
                  </p>
                </div>
                <button
                  type="button"
                  onClick={() => setDismissedFlagKeys((prev) => [...prev, key])}
                  aria-label={`Dismiss ${flag.label} notice: ${flag.detail}`}
                  className="btn btn-ghost btn-sm min-h-8 shrink-0 text-ink-2"
                >
                  Dismiss
                </button>
              </div>
            );
          })}
        </div>
      ) : null}

      {/* Grouped chips */}
      <div className="space-y-4">
        {GROUP_ORDER.map((group) => {
          const list = grouped.get(group)!;
          if (list.length === 0) return null;
          return (
            <div key={group}>
              <h3 className="flex items-center gap-1.5 text-2xs font-semibold text-ink-2 mb-2">
                <Lightbulb
                  weight="bold"
                  className={`w-3 h-3 ${
                    group === "tool" ? "text-accent" : group === "concept" ? "text-warn" : "text-ok"
                  }`}
                  aria-hidden="true"
                />
                <span>{GROUP_LABELS[group]}</span>
                <span className="text-ink-3 font-sans tabular-nums">({list.length})</span>
              </h3>
              <div role="list" className="flex flex-wrap gap-2">
                {list.map((chip) => {
                  const isEditing = editingId === chip.id;
                  const isNoting = noteId === chip.id;
                  const triage = triageBySkill.get(chip.label.trim().toLowerCase());
                  const importanceLabel = triage?.importance
                    ? IMPORTANCE_LABELS[triage.importance]
                    : undefined;
                  return (
                    <div key={chip.id} className="min-w-0" role="listitem">
                      <div className="flex items-center gap-1 px-2 py-1 rounded-md2 bg-raised border border-line max-w-full transition-colors hover:border-line-strong">
                        {isEditing ? (
                          <input
                            ref={editInputRef}
                            value={editingValue}
                            onChange={(e) => setEditingValue(e.target.value)}
                            onBlur={commitEdit}
                            onKeyDown={(e) => {
                              if (e.key === "Enter") {
                                e.preventDefault();
                                commitEdit();
                              }
                              if (e.key === "Escape") {
                                e.preventDefault();
                                setEditingId(null);
                                setEditingValue("");
                              }
                            }}
                            className="flex-1 min-w-0 bg-inset border border-line rounded-sm2 text-xs text-ink px-1.5 py-0.5"
                            aria-label={`Rename ${chip.label}`}
                          />
                        ) : (
                          <button
                            type="button"
                            onKeyDown={chipKeyboard(chip)}
                            onClick={() => {
                              setEditingId(chip.id);
                              setEditingValue(chip.label);
                            }}
                            className="flex-1 min-w-6 min-h-7 text-left text-xs text-ink px-1 py-1 leading-normal line-clamp-2 [overflow-wrap:anywhere] cursor-pointer"
                            title={
                              triage?.reason
                                ? `${chip.label}: ${triage.reason}${triage.evidence_tier ? ` (${triage.evidence_tier})` : ""}`
                                : `${chip.label}: Enter renames · N opens note · Delete removes`
                            }
                          >
                            <span>{chip.label}</span>
                            {importanceLabel && (
                              <>
                                {" "}
                                <span
                                  className={`ml-1.5 inline-block px-1.5 py-[1px] rounded text-2xs font-medium align-middle ${
                                    triage?.importance === "critical" || triage?.importance === "high"
                                      ? "bg-accent-tint text-accent"
                                      : "bg-inset text-ink-2"
                                  }`}
                                >
                                  {importanceLabel}
                                </span>
                              </>
                            )}
                            {triage?.evidence_tier && (
                              <span className="sr-only"> ({triage.evidence_tier})</span>
                            )}
                            {triage && (
                              <>
                                {" "}
                                <span
                                  className={`ml-1.5 inline-block px-1.5 py-[1px] rounded text-2xs font-medium align-middle ${
                                    triage.status === "rephrasable"
                                      ? "bg-ok-tint text-ok"
                                      : "bg-warn-tint text-warn"
                                  }`}
                                >
                                  {triage.status === "rephrasable"
                                    ? "In resume"
                                    : "Needs note"}
                                </span>
                              </>
                            )}
                          </button>
                        )}
                        <button
                          type="button"
                          onClick={() => {
                            if (isNoting) {
                              setNoteId(null);
                              setNoteValue("");
                            } else {
                              setNoteId(chip.id);
                              setNoteValue(chip.note || "");
                            }
                          }}
                          aria-label={`${isNoting ? "Close note for" : "Add note to"} ${chip.label}`}
                          className={`min-w-7 min-h-7 inline-flex items-center justify-center rounded-sm2 shrink-0 transition-colors cursor-pointer ${
                            chip.note ? "text-accent" : "text-ink-3 hover:text-accent"
                          }`}
                        >
                          <Notepad weight={chip.note ? "fill" : "regular"} className="w-3.5 h-3.5" />
                        </button>
                        <button
                          type="button"
                          onClick={() => handleRemove(chip.id)}
                          aria-label={`Remove ${chip.label} (Delete key)`}
                          className="min-w-7 min-h-7 inline-flex items-center justify-center rounded-sm2 text-ink-3 hover:text-danger transition-colors shrink-0 cursor-pointer"
                        >
                          <X weight="bold" className="w-3.5 h-3.5" />
                        </button>
                      </div>

                      {isNoting && (
                        <input
                          ref={noteInputRef}
                          value={noteValue}
                          onChange={(e) => setNoteValue(e.target.value)}
                          onBlur={commitNote}
                          onKeyDown={(e) => {
                            if (e.key === "Enter") {
                              e.preventDefault();
                              commitNote();
                            }
                            if (e.key === "Escape") {
                              e.preventDefault();
                              setNoteId(null);
                              setNoteValue("");
                            }
                          }}
                          placeholder="Where or how have you used this?"
                          aria-label={`Context note for ${chip.label}`}
                          className="input input-sm mt-1"
                        />
                      )}
                    </div>
                  );
                })}
              </div>
            </div>
          );
        })}

        {activeCount === 0 && (
          <div
            className="p-4 rounded-md2 bg-inset border border-line text-xs text-ink-2 leading-relaxed max-w-[65ch]"
            role="status"
          >
            No skill gaps flagged. The optimizer will work from the job description and your resume as-is.
          </div>
        )}
      </div>

      {/* Removed tray with undo affordances */}
      {removedCount > 0 && (
        <div className="mt-4 pt-3 border-t border-line">
          <div className="flex items-center justify-between gap-2 mb-2">
            <span className="text-2xs text-ink-3 font-medium flex items-center gap-1.5">
              <Trash weight="bold" className="w-3 h-3" aria-hidden="true" />
              Removed ({removedCount}) · will not be featured
            </span>
            {lastRemoved && (
              <button
                type="button"
                onClick={handleUndoLast}
                className="flex items-center gap-1 text-2xs text-accent hover:text-accent-strong font-medium px-2 min-h-7 rounded-sm2 transition-colors cursor-pointer"
              >
                <ArrowCounterClockwise weight="bold" className="w-3 h-3" aria-hidden="true" />
                Undo last (U)
              </button>
            )}
          </div>
          <div role="list" className="flex flex-wrap gap-1.5">
            {chips
              .filter((c) => c.removed)
              .map((chip) => (
                <button
                  key={chip.id}
                  type="button"
                  onClick={() => handleRestore(chip.id)}
                  aria-label={`Restore ${chip.label}`}
                  className="max-w-full min-w-0 text-left inline-flex items-center gap-1.5 px-2.5 py-1 min-h-7 rounded-md2 bg-inset border border-line text-2xs text-ink-3 line-through hover:text-ink hover:border-line-strong transition-colors [overflow-wrap:anywhere] cursor-pointer"
                >
                  <span>{chip.label}</span>
                  <ArrowCounterClockwise weight="bold" className="w-3 h-3 shrink-0" aria-hidden="true" />
                </button>
              ))}
          </div>
        </div>
      )}

      {/* Matching Proof Vault stories */}
      {activeChipLabels.length > 0 && (
        <VaultMatchStrip
          matches={effectiveVaultMatches}
          selectedIds={effectiveSelectedVaultIds}
          onToggle={toggleVaultMatch}
          isItemDisabled={wouldExceedBudget}
          disabled={isProcessing}
          isLoading={isMatchingVault}
        />
      )}

      {/* Free-form notes */}
      <div className="mt-5">
        <label htmlFor="human-notes-textarea" className="field-label">
          Anything else the optimizer should know?
        </label>
        <textarea
          id="human-notes-textarea"
          rows={4}
          value={freeNotes}
          maxLength={maxNotesChars}
          aria-describedby="human-notes-limit"
          onChange={(e) => {
            const val = e.target.value;
            setFreeNotes(val);
            setLineOverrides({});
            setTruthConfirmed({});
            if (!val.trim()) {
              setServerClassified([]);
              setClassifyOffline(false);
              setIsClassifying(false);
              setVaultTitleOverride(null);
              setVaultSkillsOverride(null);
            } else {
              setIsClassifying(true);
            }
          }}
          placeholder="Projects, courses, or hands-on context for the gaps above..."
          disabled={isProcessing}
          className="input font-sans resize-y"
        />
        <p
          id="human-notes-limit"
          className={`mt-1 text-2xs font-sans tabular-nums ${
            overNotesBudget ? "text-danger font-medium" : "text-ink-3"
          }`}
        >
          {formatInt(usedNotesChars)} / {formatInt(maxNotesChars)} characters
        </p>
        {overNotesBudget && (
          <p role="alert" className="mt-1.5 text-xs text-danger max-w-[65ch]">
            Combined notes and selected Vault stories exceed the {formatInt(maxNotesChars)} character limit. Uncheck a story or shorten your notes before continuing.
          </p>
        )}

        {classifyingNow && (
          <p className="mt-2 text-2xs text-ink-3 font-sans" role="status">
            Classifying note lines...
          </p>
        )}
        {classifyOffline && freeNotes.trim() !== "" && (
          <p className="mt-2 text-2xs text-warn" role="status">
            Backend classifier unreachable: lines default to Gap (click any line below to switch).
          </p>
        )}

        {classifiedFreeLines.length > 0 && (
          <div className="mt-2.5 p-2.5 rounded-md2 bg-inset border border-line space-y-1.5" aria-label="Note line classification">
            <div className="text-2xs text-ink-3 font-medium">
              Line classification (click to switch between Experience and Gap):
            </div>
            <ul className="space-y-1.5">
              {classifiedFreeLines.map((line) => {
                const isExp = line.effectiveClass === "experience";
                return (
                  <li
                    key={line.index}
                    className="flex flex-col gap-1 text-2xs py-0.5"
                  >
                    <div className="flex items-center justify-between gap-2">
                      <span className="font-sans text-ink [overflow-wrap:anywhere]" title={line.raw}>
                        {line.raw}
                      </span>
                      <button
                        type="button"
                        disabled={isProcessing}
                        onClick={() => toggleLineClass(line.index, line.effectiveClass)}
                        aria-label={`Switch "${line.raw}" to ${isExp ? "Gap" : "Experience"}`}
                        className={`shrink-0 px-2.5 py-1 min-h-7 inline-flex items-center rounded-full border text-2xs font-medium transition-colors cursor-pointer ${
                          isExp
                            ? "bg-ok-tint text-ok border-ok/30 hover:border-ok"
                            : "bg-warn-tint text-warn border-warn/30 hover:border-warn"
                        }`}
                      >
                        {isExp ? "Experience" : "Gap"} ⇄
                      </button>
                    </div>
                    {line.requiresTruthConfirmation && (
                      <label className="flex items-start gap-1.5 min-h-6 py-0.5 text-2xs text-warn font-medium cursor-pointer select-none pl-1">
                        <input
                          type="checkbox"
                          className="mt-0.5 shrink-0 accent-[var(--accent)]"
                          checked={Boolean(truthConfirmed[line.index])}
                          onChange={(e) =>
                            setTruthConfirmed((prev) => ({
                              ...prev,
                              [line.index]: e.target.checked,
                            }))
                          }
                          disabled={isProcessing}
                        />
                        <span className="min-w-0 [overflow-wrap:anywhere]">I confirm this is true ({line.matchedGapTools.join(", ")})</span>
                      </label>
                    )}
                  </li>
                );
              })}
            </ul>
            {hasUnconfirmedGapUnlock && (
              <p role="alert" className="text-2xs text-warn pt-1">
                Check &ldquo;I confirm this is true&rdquo; for each line that unlocks a gap tool, or switch it to Gap before continuing.
              </p>
            )}
          </div>
        )}
      </div>

      {/* Save new story to Proof Vault */}
      {defaultDraft && (
        <div className="mt-4 p-3 rounded-md2 bg-inset border border-line space-y-3">
          <label className="flex items-center gap-2 min-h-6 py-0.5 text-xs font-medium text-ink cursor-pointer select-none">
            <CantoSwitch
              checked={saveToVault}
              disabled={isProcessing}
              onCheckedChange={(checked) => {
                setSaveToVault(checked);
                if (!checked) {
                  setVaultTitleOverride(null);
                  setVaultSkillsOverride(null);
                }
              }}
            />
            <span>Save new story to my Vault</span>
          </label>
          {saveToVault && (
            <div className="grid grid-cols-1 sm:grid-cols-2 gap-3 pl-12">
              <div>
                <label htmlFor="vault-draft-title" className="field-label">
                  Story title
                </label>
                <input
                  id="vault-draft-title"
                  type="text"
                  maxLength={120}
                  value={displayedVaultTitle}
                  disabled={isProcessing}
                  onChange={(e) => setVaultTitleOverride(e.target.value)}
                  placeholder="Short title for this proof story"
                  className="input input-sm"
                />
              </div>
              <div>
                <label htmlFor="vault-draft-skills" className="field-label">
                  Skills (comma-separated)
                </label>
                <input
                  id="vault-draft-skills"
                  type="text"
                  maxLength={300}
                  value={displayedVaultSkills}
                  disabled={isProcessing}
                  onChange={(e) => setVaultSkillsOverride(e.target.value)}
                  placeholder="e.g. Kubernetes, Terraform"
                  className="input input-sm"
                />
              </div>
            </div>
          )}
        </div>
      )}

      <p className="text-2xs text-ink-3 mt-3 font-sans leading-relaxed">
        Keys: Delete removes · U restores · Enter renames · N opens a note
      </p>

      <div className="pt-4 flex justify-end">
        <button
          type="button"
          onClick={handleSubmit}
          disabled={isProcessing || hasUnconfirmedGapUnlock || classifyingNow || overNotesBudget}
          className="btn btn-primary min-h-10 w-full sm:w-auto"
        >
          {isProcessing ? (
            <>
              <CircleNotch weight="bold" className="w-3.5 h-3.5 animate-spin-slow shrink-0" aria-hidden="true" />
              <span>Crafting application...</span>
            </>
          ) : (
            <>
              <ArrowRight weight="bold" className="w-4 h-4 shrink-0" aria-hidden="true" />
              <span>Craft my application</span>
            </>
          )}
        </button>
      </div>
    </section>
  );
};
