import {
  useEffect,
  useId,
  useRef,
  useState,
  type FC,
  type FormEvent,
} from "react";
import { Collapsible } from "@base-ui/react/collapsible";
import { Switch } from "@base-ui/react/switch";
import { CaretRight, NotePencil, Plus, Trash, X } from "@phosphor-icons/react";
import {
  createDebrief,
  deleteDebrief,
  fetchDebriefs,
  fetchVaultItems,
  updateDebrief,
} from "../api";
import {
  DEBRIEF_CATEGORY_OPTIONS,
  DEBRIEF_INTERVIEWERS_MAX,
  DEBRIEF_MAX_QUESTIONS,
  DEBRIEF_NEXT_STEP_MAX,
  DEBRIEF_RAW_THOUGHTS_MAX,
  DEBRIEF_ROUND_MAX,
  DEBRIEF_ROUND_PRESETS,
  buildDebriefPayload,
  clearDebriefDraft,
  createEmptyDebriefDraft,
  createEmptyQuestionEntry,
  epochToIsoDate,
  hasUnsavedDebriefContent,
  loadDebriefDraft,
  saveDebriefDraft,
  type DebriefDraft,
} from "../lib/debriefDraft";
import { formatInt, formatTimestamp, isValidTimestamp } from "../lib/format";
import type {
  ApplicationDetail,
  DebriefQuestionCategory,
  InterviewDebrief,
  ProofItem,
} from "../types";
import { InlineAlert } from "./InlineAlert";
import { CantoCollapsiblePanel, CantoDialog } from "./ui/CantoPrimitives";

export interface InterviewDebriefModalProps {
  app: ApplicationDetail | null;
  onClose: () => void;
  onDebriefsChanged?: () => void;
  onNotify?: (tone: "info" | "success" | "warn" | "danger", message: string) => void;
}

function debriefToDraft(item: InterviewDebrief): DebriefDraft {
  return {
    round_label: item.round_label,
    interviewed_date: epochToIsoDate(item.interviewed_at ?? item.created_at),
    interviewer_names: item.interviewer_names,
    raw_thoughts: item.raw_thoughts,
    questions: item.questions.map((q) => ({ ...q, tags: [...(q.tags ?? [])] })),
    landed_vault_ids: [...(item.landed_vault_ids ?? [])],
    flat_vault_ids: [...(item.flat_vault_ids ?? [])],
    next_step_note: item.next_step_note,
  };
}

export const InterviewDebriefModal: FC<InterviewDebriefModalProps> = ({
  app,
  onClose,
  onDebriefsChanged,
  onNotify,
}) => {
  if (app === null) return null;
  return (
    <InterviewDebriefDialog
      key={app.id}
      app={app}
      onClose={onClose}
      onDebriefsChanged={onDebriefsChanged}
      onNotify={onNotify}
    />
  );
};

const InterviewDebriefDialog: FC<{
  app: ApplicationDetail;
  onClose: () => void;
  onDebriefsChanged?: () => void;
  onNotify?: (tone: "info" | "success" | "warn" | "danger", message: string) => void;
}> = ({ app, onClose, onDebriefsChanged, onNotify }) => {
  const titleId = useId();
  const baseId = useId();
  const roundId = `${baseId}-round`;
  const dateId = `${baseId}-date`;
  const peopleId = `${baseId}-people`;
  const thoughtsId = `${baseId}-thoughts`;
  const nextStepId = `${baseId}-next`;
  const [initialRestored] = useState<DebriefDraft | null>(() => loadDebriefDraft(app.id));
  const [draft, setDraft] = useState<DebriefDraft>(
    () => initialRestored ?? createEmptyDebriefDraft(),
  );
  const [editingId, setEditingId] = useState<number | null>(null);
  const [editBaseline, setEditBaseline] = useState<string>("");
  const [draftSavedNotice, setDraftSavedNotice] = useState(
    initialRestored ? "Restored unsaved draft from this browser." : "",
  );
  const [debriefs, setDebriefs] = useState<InterviewDebrief[]>([]);
  const [loadingHistory, setLoadingHistory] = useState(true);
  const [historyError, setHistoryError] = useState<string | null>(null);
  const [historyOpen, setHistoryOpen] = useState(false);
  const [vaultItems, setVaultItems] = useState<ProofItem[]>([]);
  const [saving, setSaving] = useState(false);
  const [error, setError] = useState<string | null>(null);
  const [confirmClose, setConfirmClose] = useState(false);
  const [armedDeleteId, setArmedDeleteId] = useState<number | null>(null);
  const [deletingId, setDeletingId] = useState<number | null>(null);
  const [tagInputs, setTagInputs] = useState<Record<string, string>>({});

  const closeBtnRef = useRef<HTMLButtonElement>(null);
  const keepWritingRef = useRef<HTMLButtonElement>(null);
  const addQuestionBtnRef = useRef<HTMLButtonElement>(null);
  const unmountedRef = useRef(false);

  const isDirty =
    editingId !== null
      ? JSON.stringify(draft) !== editBaseline
      : hasUnsavedDebriefContent(draft);

  useEffect(() => {
    if (confirmClose) {
      queueMicrotask(() => keepWritingRef.current?.focus());
    }
  }, [confirmClose]);

  useEffect(() => {
    unmountedRef.current = false;
    return () => {
      unmountedRef.current = true;
    };
  }, []);

  useEffect(() => {
    let cancelled = false;
    void Promise.all([
      fetchDebriefs(app.id).then(
        (items) => ({ items, err: null as string | null }),
        (err: unknown) => ({
          items: [] as InterviewDebrief[],
          err: err instanceof Error ? err.message : "Could not load saved debriefs.",
        }),
      ),
      fetchVaultItems().catch(() => []),
    ]).then(([debriefResult, loadedVault]) => {
      if (cancelled) return;
      setDebriefs(debriefResult.items);
      setHistoryError(debriefResult.err);
      setVaultItems(loadedVault);
      setLoadingHistory(false);
      if (debriefResult.items.length > 0 && !initialRestored) {
        setHistoryOpen(true);
      }
    });
    return () => {
      cancelled = true;
    };
  }, [app.id, initialRestored]);

  // Instant local draft autosave for new debrief drafts.
  useEffect(() => {
    if (editingId !== null) return;
    if (!hasUnsavedDebriefContent(draft)) return;
    saveDebriefDraft(app.id, draft);
  }, [app.id, draft, editingId]);

  const effectiveDraftNotice =
    draftSavedNotice || (editingId === null && isDirty ? "Draft saved locally" : "");

  const requestClose = () => {
    if (saving) return;
    if (editingId !== null && isDirty && !confirmClose) {
      setConfirmClose(true);
      return;
    }
    if (editingId === null && isDirty && !confirmClose) {
      saveDebriefDraft(app.id, draft);
      setConfirmClose(true);
      return;
    }
    onClose();
  };

  const restoreSavedDraftOrEmpty = (fallbackNotice: string) => {
    const saved = loadDebriefDraft(app.id);
    if (saved) {
      setDraft(saved);
      const tagsMap: Record<string, string> = {};
      for (const q of saved.questions) {
        tagsMap[q.id] = (q.tags ?? []).join(", ");
      }
      setTagInputs(tagsMap);
      setDraftSavedNotice(`${fallbackNotice} Restored your unsaved draft.`);
    } else {
      setDraft(createEmptyDebriefDraft());
      setTagInputs({});
      setDraftSavedNotice(fallbackNotice);
    }
  };

  const handleCancelEdit = () => {
    setEditingId(null);
    setEditBaseline("");
    restoreSavedDraftOrEmpty("Edit cancelled.");
    setConfirmClose(false);
    setError(null);
  };

  const handleDiscardDraft = () => {
    clearDebriefDraft(app.id);
    setDraft(createEmptyDebriefDraft());
    setTagInputs({});
    setEditingId(null);
    setEditBaseline("");
    setDraftSavedNotice("Draft discarded.");
    setConfirmClose(false);
    setError(null);
  };

  const addQuestion = () => {
    if (draft.questions.length >= DEBRIEF_MAX_QUESTIONS) return;
    const next = createEmptyQuestionEntry();
    setDraft((prev) => ({ ...prev, questions: [...prev.questions, next] }));
  };

  const removeQuestion = (qid: string) => {
    setDraft((prev) => ({
      ...prev,
      questions: prev.questions.filter((q) => q.id !== qid),
    }));
    setTagInputs((prev) => {
      if (!(qid in prev)) return prev;
      const next = { ...prev };
      delete next[qid];
      return next;
    });
    queueMicrotask(() => addQuestionBtnRef.current?.focus());
  };

  const updateQuestion = (
    qid: string,
    patch: Partial<DebriefDraft["questions"][number]>,
  ) => {
    setDraft((prev) => ({
      ...prev,
      questions: prev.questions.map((q) => (q.id === qid ? { ...q, ...patch } : q)),
    }));
  };

  const toggleVaultOutcome = (vaultId: number, outcome: "landed" | "flat") => {
    setDraft((prev) => {
      const landed = prev.landed_vault_ids.filter((id) => id !== vaultId);
      const flat = prev.flat_vault_ids.filter((id) => id !== vaultId);
      if (outcome === "landed" && !prev.landed_vault_ids.includes(vaultId)) {
        landed.push(vaultId);
      } else if (outcome === "flat" && !prev.flat_vault_ids.includes(vaultId)) {
        flat.push(vaultId);
      }
      return { ...prev, landed_vault_ids: landed, flat_vault_ids: flat };
    });
  };

  const handleSubmit = async (e: FormEvent) => {
    e.preventDefault();
    if (saving) return;
    setError(null);

    const mergedQuestions = draft.questions.map((q) => {
      const rawTags = tagInputs[q.id];
      if (rawTags === undefined) return q;
      const parsedTags = rawTags
        .split(",")
        .map((t) => t.trim().slice(0, 40))
        .filter(Boolean)
        .slice(0, 8);
      return { ...q, tags: parsedTags };
    });
    const payload = buildDebriefPayload({ ...draft, questions: mergedQuestions });

    const hasContent = Boolean(
      payload.round_label ||
        payload.interviewer_names ||
        payload.raw_thoughts ||
        payload.next_step_note ||
        (payload.questions && payload.questions.length > 0) ||
        (payload.landed_vault_ids && payload.landed_vault_ids.length > 0) ||
        (payload.flat_vault_ids && payload.flat_vault_ids.length > 0),
    );
    if (!hasContent) {
      setError("Add a round, a question, or a few raw thoughts before saving.");
      return;
    }

    setSaving(true);
    try {
      if (editingId !== null) {
        const updated = await updateDebrief(editingId, payload);
        if (unmountedRef.current) return;
        setDebriefs((prev) => prev.map((d) => (d.id === updated.id ? updated : d)));
        setEditingId(null);
        setEditBaseline("");
        restoreSavedDraftOrEmpty("Debrief updated.");
        onNotify?.("success", "Interview debrief updated.");
      } else {
        const created = await createDebrief(app.id, payload);
        if (unmountedRef.current) return;
        clearDebriefDraft(app.id);
        setDebriefs((prev) => [created, ...prev]);
        setDraft(createEmptyDebriefDraft());
        setTagInputs({});
        setDraftSavedNotice("Debrief saved.");
        setHistoryOpen(true);
        onNotify?.("success", "Interview debrief saved.");
      }
      setConfirmClose(false);
      onDebriefsChanged?.();
    } catch (err) {
      if (!unmountedRef.current) {
        setError(err instanceof Error ? err.message : "Could not save this debrief.");
      }
    } finally {
      if (!unmountedRef.current) setSaving(false);
    }
  };

  const handleEditExisting = (item: InterviewDebrief) => {
    const nextDraft = debriefToDraft(item);
    setEditingId(item.id);
    setDraft(nextDraft);
    setEditBaseline(JSON.stringify(nextDraft));
    const tagsMap: Record<string, string> = {};
    for (const q of item.questions) {
      tagsMap[q.id] = (q.tags ?? []).join(", ");
    }
    setTagInputs(tagsMap);
    setDraftSavedNotice(`Editing saved debrief from ${item.round_label || "this round"}.`);
    setConfirmClose(false);
    setError(null);
  };

  const handleDeleteExisting = async (item: InterviewDebrief) => {
    if (deletingId !== null) return;
    setDeletingId(item.id);
    setError(null);
    try {
      await deleteDebrief(item.id);
      if (unmountedRef.current) return;
      setDebriefs((prev) => prev.filter((d) => d.id !== item.id));
      if (editingId === item.id) {
        setEditingId(null);
        setEditBaseline("");
        restoreSavedDraftOrEmpty("Debrief removed.");
      }
      setArmedDeleteId(null);
      onDebriefsChanged?.();
      onNotify?.("info", "Debrief removed.");
    } catch (err) {
      if (!unmountedRef.current) {
        setError(err instanceof Error ? err.message : "Could not delete this debrief.");
      }
    } finally {
      if (!unmountedRef.current) setDeletingId(null);
    }
  };

  const roleTitle = app.title?.trim() || "Untitled chapter";

  return (
    <CantoDialog
      open
      onOpenChange={(nextOpen) => {
        if (!nextOpen) requestClose();
      }}
      disablePointerDismissal={isDirty}
      ariaLabelledBy={titleId}
      initialFocus={closeBtnRef}
      popupClassName="p-0 max-w-3xl w-[min(100vw-1.5rem,48rem)] max-h-[88dvh] flex flex-col overflow-hidden"
    >
      <header className="shrink-0 flex items-start justify-between gap-3 px-5 py-4 border-b border-line bg-surface">
        <div className="min-w-0 space-y-1">
          <h2
            id={titleId}
            className="font-serif text-[18px] font-semibold text-ink leading-snug [overflow-wrap:anywhere]"
          >
            Post-interview debrief
          </h2>
          <div className="flex flex-wrap items-center gap-x-3 gap-y-1 text-[13px] text-ink-3">
            <span className="[overflow-wrap:anywhere]">{roleTitle}</span>
            {effectiveDraftNotice && (
              <span role="status" className="text-ok font-medium">
                {effectiveDraftNotice}
              </span>
            )}
          </div>
        </div>
        <button
          ref={closeBtnRef}
          type="button"
          onClick={requestClose}
          aria-label="Close post-interview debrief"
          className="w-9 h-9 shrink-0 flex items-center justify-center rounded-sm2 text-ink-3 [@media(hover:hover)_and_(pointer:fine)]:hover:text-ink [@media(hover:hover)_and_(pointer:fine)]:hover:bg-raised-hover press-scale cursor-pointer"
        >
          <X weight="bold" className="w-4 h-4" aria-hidden="true" />
        </button>
      </header>

      {confirmClose && (
        <div
          role="alert"
          className="shrink-0 mx-5 mt-3 rounded-md2 border border-gold/35 bg-gold-tint p-3.5 flex flex-wrap items-center justify-between gap-3"
        >
          <p className="text-[13px] text-ink max-w-[52ch] leading-relaxed">
            {editingId !== null
              ? "You have unsaved edits to this debrief. Close without saving?"
              : "Your draft is saved locally in this browser and will be waiting when you return."}
          </p>
          <div className="flex flex-wrap items-center gap-2">
            <button
              ref={keepWritingRef}
              type="button"
              onClick={() => setConfirmClose(false)}
              className="btn btn-secondary btn-sm min-h-9"
            >
              Keep writing
            </button>
            <button
              type="button"
              onClick={onClose}
              className="btn btn-ghost btn-sm min-h-9 text-ink"
            >
              Close anyway
            </button>
          </div>
        </div>
      )}

      <div className="flex-1 min-h-0 overflow-y-auto overscroll-contain px-5 py-5 space-y-6">
        {historyError && <InlineAlert message={historyError} />}

        <form id={`${baseId}-form`} onSubmit={(e) => void handleSubmit(e)} className="space-y-6">
          <section className="space-y-3" aria-label="Interview round details">
            <div className="space-y-2">
              <label htmlFor={roundId} className="block text-[13px] font-semibold text-ink">
                Round
              </label>
              <div className="flex flex-wrap gap-1.5">
                {DEBRIEF_ROUND_PRESETS.map((preset) => {
                  const selected = draft.round_label.toLowerCase() === preset.toLowerCase();
                  return (
                    <button
                      key={preset}
                      type="button"
                      aria-pressed={selected}
                      onClick={() => setDraft((prev) => ({ ...prev, round_label: preset }))}
                      className={`min-h-9 px-3 rounded-full border text-[13px] cursor-pointer transition-colors duration-[160ms] ease-[var(--ease-out)] motion-reduce:transition-none ${
                        selected
                          ? "bg-accent-tint border-accent/35 text-accent font-semibold"
                          : "bg-raised border-line text-ink-2 [@media(hover:hover)_and_(pointer:fine)]:hover:text-ink"
                      }`}
                    >
                      {preset}
                    </button>
                  );
                })}
              </div>
              <input
                id={roundId}
                type="text"
                maxLength={DEBRIEF_ROUND_MAX}
                value={draft.round_label}
                onChange={(e) => setDraft((prev) => ({ ...prev, round_label: e.target.value }))}
                placeholder="Or type a custom round name..."
                className="input"
              />
            </div>

            <div className="grid grid-cols-1 sm:grid-cols-2 gap-3">
              <div className="space-y-1">
                <label htmlFor={dateId} className="block text-[13px] font-medium text-ink-2">
                  Interview date
                </label>
                <input
                  id={dateId}
                  type="date"
                  value={draft.interviewed_date}
                  onChange={(e) =>
                    setDraft((prev) => ({ ...prev, interviewed_date: e.target.value }))
                  }
                  className="input tabular-nums"
                />
              </div>
              <div className="space-y-1">
                <label htmlFor={peopleId} className="block text-[13px] font-medium text-ink-2">
                  Interviewer names (optional)
                </label>
                <input
                  id={peopleId}
                  type="text"
                  maxLength={DEBRIEF_INTERVIEWERS_MAX}
                  value={draft.interviewer_names}
                  onChange={(e) =>
                    setDraft((prev) => ({ ...prev, interviewer_names: e.target.value }))
                  }
                  placeholder="e.g., Samira Ali, David Park"
                  className="input"
                />
              </div>
            </div>
          </section>

          <section className="pt-5 border-t border-line space-y-3" aria-label="Questions asked">
            <div className="flex flex-wrap items-center justify-between gap-2">
              <div className="space-y-0.5">
                <h3 className="text-[13px] font-semibold text-ink">
                  Questions asked
                </h3>
                <p className="text-[13px] text-ink-3">
                  Flag questions that stumped you so future Interview Pocket Cards pull them in.
                </p>
              </div>
              <button
                ref={addQuestionBtnRef}
                type="button"
                disabled={draft.questions.length >= DEBRIEF_MAX_QUESTIONS}
                onClick={addQuestion}
                className="btn btn-secondary btn-sm min-h-9 shrink-0"
              >
                <Plus weight="bold" className="w-3.5 h-3.5" aria-hidden="true" />
                <span>Add question</span>
              </button>
            </div>

            {draft.questions.length === 0 ? (
              <p className="text-[13px] text-ink-3 py-1">
                No questions logged yet. Tap &ldquo;Add question&rdquo; to capture exact prompts while fresh.
              </p>
            ) : (
              <ul className="divide-y divide-line border-t border-line">
                {draft.questions.map((q, idx) => {
                  const qBase = `${baseId}-q-${q.id}`;
                  const promptId = `${qBase}-prompt`;
                  const catId = `${qBase}-cat`;
                  const stumpedId = `${qBase}-stumped`;
                  const myAnswerId = `${qBase}-my`;
                  const betterAnswerId = `${qBase}-better`;
                  const tagsId = `${qBase}-tags`;
                  return (
                    <li key={q.id} className="py-4 space-y-3">
                      <div className="flex items-start justify-between gap-2">
                        <div className="min-w-0 flex-1 space-y-1">
                          <label htmlFor={promptId} className="block text-[13px] font-semibold text-ink">
                            Question {idx + 1}
                          </label>
                          <textarea
                            id={promptId}
                            rows={2}
                            maxLength={500}
                            value={q.prompt}
                            onChange={(e) => updateQuestion(q.id, { prompt: e.target.value })}
                            placeholder="Exact question they asked..."
                            className="input leading-relaxed"
                          />
                        </div>
                        <button
                          type="button"
                          onClick={() => removeQuestion(q.id)}
                          aria-label={`Remove question ${idx + 1}`}
                          className="mt-6 w-9 h-9 shrink-0 flex items-center justify-center rounded-sm2 text-ink-3 [@media(hover:hover)_and_(pointer:fine)]:hover:text-danger [@media(hover:hover)_and_(pointer:fine)]:hover:bg-danger-tint cursor-pointer"
                        >
                          <Trash weight="regular" className="w-4 h-4" aria-hidden="true" />
                        </button>
                      </div>

                      <div className="flex flex-wrap items-center justify-between gap-3">
                        <div className="flex flex-wrap items-center gap-2">
                          <label htmlFor={catId} className="text-[13px] text-ink-2">
                            Category
                          </label>
                          <select
                            id={catId}
                            value={q.category}
                            onChange={(e) =>
                              updateQuestion(q.id, {
                                category: e.target.value as DebriefQuestionCategory,
                              })
                            }
                            className="input w-auto min-h-9 py-1"
                          >
                            {DEBRIEF_CATEGORY_OPTIONS.map((opt) => (
                              <option key={opt.id} value={opt.id}>
                                {opt.label}
                              </option>
                            ))}
                          </select>
                        </div>

                        <label
                          htmlFor={stumpedId}
                          className="inline-flex items-center gap-2 min-h-9 cursor-pointer select-none"
                        >
                          <span className="text-[13px] font-medium text-ink-2">Stumped me</span>
                          <Switch.Root
                            id={stumpedId}
                            checked={q.stumped_me}
                            onCheckedChange={(checked) => updateQuestion(q.id, { stumped_me: checked })}
                            className="relative inline-flex h-6 w-10 shrink-0 items-center rounded-full border border-line-strong bg-inset transition-colors duration-[160ms] ease-[var(--ease-out)] motion-reduce:transition-none data-[checked]:bg-gold data-[checked]:border-gold cursor-pointer"
                          >
                            <Switch.Thumb className="block h-4 w-4 rounded-full bg-surface shadow-sm transition-transform duration-[160ms] ease-[var(--ease-out)] motion-reduce:transition-none translate-x-0.5 data-[checked]:translate-x-[18px]" />
                          </Switch.Root>
                        </label>
                      </div>

                      <div className="grid grid-cols-1 sm:grid-cols-2 gap-3">
                        <div className="space-y-1">
                          <label htmlFor={myAnswerId} className="block text-[13px] text-ink-2">
                            What I said (optional)
                          </label>
                          <textarea
                            id={myAnswerId}
                            rows={2}
                            maxLength={2000}
                            value={q.my_answer}
                            onChange={(e) => updateQuestion(q.id, { my_answer: e.target.value })}
                            placeholder="Brief note on how you answered..."
                            className="input leading-relaxed"
                          />
                        </div>
                        <div className="space-y-1">
                          <label htmlFor={betterAnswerId} className="block text-[13px] text-ink-2">
                            Better answer next time
                          </label>
                          <textarea
                            id={betterAnswerId}
                            rows={2}
                            maxLength={2000}
                            value={q.better_next_time}
                            onChange={(e) =>
                              updateQuestion(q.id, { better_next_time: e.target.value })
                            }
                            placeholder="What real point or metric to lead with next time..."
                            className="input leading-relaxed"
                          />
                        </div>
                      </div>

                      <div className="space-y-1">
                        <label htmlFor={tagsId} className="block text-[13px] text-ink-2">
                          Tags (comma-separated, optional)
                        </label>
                        <input
                          id={tagsId}
                          type="text"
                          value={tagInputs[q.id] ?? (q.tags ?? []).join(", ")}
                          onChange={(e) => {
                            const raw = e.target.value;
                            setTagInputs((prev) => ({ ...prev, [q.id]: raw }));
                            const parsedTags = raw
                              .split(",")
                              .map((t) => t.trim().slice(0, 40))
                              .filter(Boolean)
                              .slice(0, 8);
                            updateQuestion(q.id, { tags: parsedTags });
                          }}
                          placeholder="e.g., postgres, queues, ownership"
                          className="input"
                        />
                      </div>
                    </li>
                  );
                })}
              </ul>
            )}
          </section>

          <section className="pt-5 border-t border-line space-y-2" aria-label="Raw thoughts and key details">
            <div className="flex flex-wrap items-baseline justify-between gap-2">
              <label htmlFor={thoughtsId} className="text-[13px] font-semibold text-ink">
                Raw thoughts &amp; key details
              </label>
              <span className="text-[13px] text-ink-3 tabular-nums">
                {formatInt(draft.raw_thoughts.length)} / {formatInt(DEBRIEF_RAW_THOUGHTS_MAX)}
              </span>
            </div>
            <textarea
              id={thoughtsId}
              rows={5}
              maxLength={DEBRIEF_RAW_THOUGHTS_MAX}
              value={draft.raw_thoughts}
              onChange={(e) => setDraft((prev) => ({ ...prev, raw_thoughts: e.target.value }))}
              placeholder="Write anything you do not want to forget: team priorities, stack nuances missing from the JD, comp or timeline hints, red or green flags, follow-up promises."
              className="input leading-relaxed"
            />
          </section>

          {vaultItems.length > 0 && (
            <section className="pt-5 border-t border-line space-y-2.5" aria-label="Proof Vault story outcomes">
              <div className="space-y-0.5">
                <h3 className="text-[13px] font-semibold text-ink">
                  Proof Vault stories used (optional)
                </h3>
                <p className="text-[13px] text-ink-3">
                  Mark which stories landed or fell flat in this round.
                </p>
              </div>
              <ul className="divide-y divide-line">
                {vaultItems.map((item) => {
                  const isLanded = draft.landed_vault_ids.includes(item.id);
                  const isFlat = draft.flat_vault_ids.includes(item.id);
                  return (
                    <li key={item.id} className="py-2 flex flex-wrap items-center justify-between gap-2">
                      <span className="min-w-0 text-[13px] font-medium text-ink [overflow-wrap:anywhere]">
                        {item.title}
                      </span>
                      <div className="flex items-center gap-1.5 shrink-0">
                        <button
                          type="button"
                          aria-pressed={isLanded}
                          aria-label={`Mark ${item.title} as landed`}
                          onClick={() => toggleVaultOutcome(item.id, "landed")}
                          className={`min-h-9 px-2.5 rounded-full border text-[13px] cursor-pointer ${
                            isLanded
                              ? "bg-ok-tint border-ok/35 text-ok font-semibold"
                              : "bg-raised border-line text-ink-2 [@media(hover:hover)_and_(pointer:fine)]:hover:text-ink"
                          }`}
                        >
                          Landed
                        </button>
                        <button
                          type="button"
                          aria-pressed={isFlat}
                          aria-label={`Mark ${item.title} as fell flat`}
                          onClick={() => toggleVaultOutcome(item.id, "flat")}
                          className={`min-h-9 px-2.5 rounded-full border text-[13px] cursor-pointer ${
                            isFlat
                              ? "bg-gold-tint border-gold/35 text-gold font-semibold"
                              : "bg-raised border-line text-ink-2 [@media(hover:hover)_and_(pointer:fine)]:hover:text-ink"
                          }`}
                        >
                          Fell flat
                        </button>
                      </div>
                    </li>
                  );
                })}
              </ul>
            </section>
          )}

          <section className="pt-5 border-t border-line space-y-1.5" aria-label="Next step note">
            <div className="flex items-baseline justify-between gap-2">
              <label htmlFor={nextStepId} className="text-[13px] font-semibold text-ink">
                Next step or follow-up note (optional)
              </label>
              <span className="text-[13px] text-ink-3 tabular-nums">
                {formatInt(draft.next_step_note.length)} / {formatInt(DEBRIEF_NEXT_STEP_MAX)}
              </span>
            </div>
            <input
              id={nextStepId}
              type="text"
              maxLength={DEBRIEF_NEXT_STEP_MAX}
              value={draft.next_step_note}
              onChange={(e) => setDraft((prev) => ({ ...prev, next_step_note: e.target.value }))}
              placeholder="e.g., Send thank-you note mentioning Postgres partitioning before Friday"
              className="input"
            />
          </section>

          {error && <InlineAlert message={error} />}
        </form>

        <Collapsible.Root
          open={historyOpen}
          onOpenChange={setHistoryOpen}
          className="rounded-md2 border border-line bg-inset px-3.5 py-2.5"
        >
          <Collapsible.Trigger className="group w-full flex items-center justify-between gap-2 min-h-9 text-left text-[13px] font-semibold text-ink cursor-pointer">
            <span className="inline-flex items-center gap-1.5">
              <CaretRight
                weight="bold"
                aria-hidden="true"
                className="w-3.5 h-3.5 text-ink-3 transition-transform duration-[180ms] ease-[var(--ease-out)] motion-reduce:transition-none group-aria-expanded:rotate-90"
              />
              <span>Saved debriefs for this chapter</span>
            </span>
            <span className="text-ink-3 font-normal tabular-nums">
              {loadingHistory ? "Loading..." : debriefs.length}
            </span>
          </Collapsible.Trigger>
          <CantoCollapsiblePanel id={`${baseId}-history-panel`}>
            <div className="pt-2.5 mt-2 border-t border-line">
              {debriefs.length === 0 ? (
                <p className="text-[13px] text-ink-3">No saved debriefs for this chapter yet.</p>
              ) : (
                <ul className="divide-y divide-line">
                  {debriefs.map((item) => {
                    const isArmed = armedDeleteId === item.id;
                    const isDeleting = deletingId === item.id;
                    const dateLabel = isValidTimestamp(item.interviewed_at ?? item.created_at)
                      ? formatTimestamp((item.interviewed_at ?? item.created_at) as number)
                      : "";
                    const stumpedCount = item.questions.filter((q) => q.stumped_me).length;
                    return (
                      <li key={item.id} className="py-3 first:pt-0 last:pb-0 space-y-1.5">
                        <div className="flex flex-wrap items-baseline justify-between gap-2">
                          <span className="text-[15px] font-semibold text-ink [overflow-wrap:anywhere]">
                            {item.round_label || "Interview round"}
                          </span>
                          <span className="text-[13px] text-ink-3 tabular-nums">
                            {dateLabel}
                            {item.questions.length > 0 ? ` · ${item.questions.length} Q` : ""}
                            {stumpedCount > 0 ? ` · ${stumpedCount} stumped` : ""}
                          </span>
                        </div>
                        {item.raw_thoughts && (
                          <p className="text-[13px] text-ink-2 leading-relaxed max-w-[65ch] whitespace-pre-wrap [overflow-wrap:anywhere]">
                            {item.raw_thoughts}
                          </p>
                        )}
                        <div className="flex flex-wrap items-center gap-2 pt-1">
                          <button
                            type="button"
                            onClick={() => handleEditExisting(item)}
                            className="btn btn-secondary btn-sm min-h-9"
                          >
                            <NotePencil weight="regular" className="w-3.5 h-3.5" aria-hidden="true" />
                            <span>Edit</span>
                          </button>
                          {isArmed ? (
                            <>
                              <button
                                type="button"
                                disabled={isDeleting}
                                onClick={() => void handleDeleteExisting(item)}
                                className="btn btn-danger-primary btn-sm min-h-9"
                              >
                                {isDeleting ? "Deleting..." : "Confirm delete"}
                              </button>
                              <button
                                type="button"
                                disabled={isDeleting}
                                onClick={() => setArmedDeleteId(null)}
                                className="btn btn-ghost btn-sm min-h-9"
                              >
                                Cancel
                              </button>
                            </>
                          ) : (
                            <button
                              type="button"
                              onClick={() => setArmedDeleteId(item.id)}
                              className="btn btn-ghost btn-sm min-h-9 text-ink-3 [@media(hover:hover)_and_(pointer:fine)]:hover:text-danger"
                            >
                              <Trash weight="regular" className="w-3.5 h-3.5" aria-hidden="true" />
                              <span>Delete</span>
                            </button>
                          )}
                        </div>
                      </li>
                    );
                  })}
                </ul>
              )}
            </div>
          </CantoCollapsiblePanel>
        </Collapsible.Root>
      </div>

      <footer className="shrink-0 flex flex-wrap items-center justify-between gap-2 px-5 py-3.5 border-t border-line bg-surface">
        <div>
          {(isDirty || editingId !== null) && (
            <button
              type="button"
              disabled={saving}
              onClick={editingId !== null ? handleCancelEdit : handleDiscardDraft}
              className="btn btn-ghost min-h-10 px-3 text-ink-3"
            >
              {editingId !== null ? "Cancel edit" : "Discard draft"}
            </button>
          )}
        </div>
        <div className="flex items-center gap-2 ml-auto">
          <button
            type="button"
            disabled={saving}
            onClick={requestClose}
            className="btn btn-secondary min-h-10 px-3"
          >
            Close
          </button>
          <button
            type="submit"
            form={`${baseId}-form`}
            disabled={saving}
            className="btn btn-primary min-h-10 px-4"
          >
            {saving ? "Saving..." : editingId !== null ? "Update debrief" : "Save debrief"}
          </button>
        </div>
      </footer>
    </CantoDialog>
  );
};

export default InterviewDebriefModal;
