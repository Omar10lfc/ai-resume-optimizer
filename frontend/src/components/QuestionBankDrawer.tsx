import { useEffect, useId, useMemo, useRef, useState, type FC } from "react";
import { Tabs } from "@base-ui/react/tabs";
import { Check, MagnifyingGlass, NotePencil, X } from "@phosphor-icons/react";
import { fetchDebriefs, fetchQuestionBank, updateDebrief } from "../api";
import { DEBRIEF_CATEGORY_OPTIONS } from "../lib/debriefDraft";
import { formatInt, formatTimestamp, isValidTimestamp } from "../lib/format";
import type { DebriefQuestionCategory, QuestionBankItem } from "../types";
import { InlineAlert } from "./InlineAlert";
import { CantoDialog } from "./ui/CantoPrimitives";

export interface QuestionBankDrawerProps {
  open: boolean;
  onClose: () => void;
  onQuestionsUpdated?: () => void;
}

type BankTab = "all" | "stumped";

export const QuestionBankDrawer: FC<QuestionBankDrawerProps> = ({
  open,
  onClose,
  onQuestionsUpdated,
}) => {
  if (!open) return null;
  return (
    <QuestionBankDialog
      onClose={onClose}
      onQuestionsUpdated={onQuestionsUpdated}
    />
  );
};

const QuestionBankDialog: FC<{
  onClose: () => void;
  onQuestionsUpdated?: () => void;
}> = ({ onClose, onQuestionsUpdated }) => {
  const titleId = useId();
  const searchId = useId();
  const [activeTab, setActiveTab] = useState<BankTab>("all");
  const [selectedCategory, setSelectedCategory] = useState<"" | DebriefQuestionCategory>("");
  const [searchInput, setSearchInput] = useState("");
  const [items, setItems] = useState<QuestionBankItem[]>([]);
  const [loading, setLoading] = useState(true);
  const [error, setError] = useState<string | null>(null);
  const [editingKey, setEditingKey] = useState<string | null>(null);
  const [betterDraft, setBetterDraft] = useState("");
  const [savingKey, setSavingKey] = useState<string | null>(null);
  const [savedKey, setSavedKey] = useState<string | null>(null);

  const closeBtnRef = useRef<HTMLButtonElement>(null);
  const unmountedRef = useRef(false);

  useEffect(() => {
    unmountedRef.current = false;
    return () => {
      unmountedRef.current = true;
    };
  }, []);

  useEffect(() => {
    let cancelled = false;
    void fetchQuestionBank()
      .then((loaded) => {
        if (cancelled) return;
        setItems(loaded);
        setLoading(false);
      })
      .catch((err) => {
        if (cancelled) return;
        setError(err instanceof Error ? err.message : "Could not load your Question Bank.");
        setLoading(false);
      });
    return () => {
      cancelled = true;
    };
  }, []);

  const stumpedTotal = useMemo(
    () => items.filter((item) => item.stumped_me).length,
    [items],
  );

  const visibleItems = useMemo(() => {
    const query = searchInput.trim().toLowerCase();
    return items.filter((item) => {
      if (activeTab === "stumped" && !item.stumped_me) return false;
      if (selectedCategory && item.category !== selectedCategory) return false;
      if (query) {
        const hay = [
          item.prompt,
          item.my_answer,
          item.better_next_time,
          item.application_title,
          item.round_label,
          ...(item.tags ?? []),
        ]
          .join(" ")
          .toLowerCase();
        if (!hay.includes(query)) return false;
      }
      return true;
    });
  }, [items, activeTab, selectedCategory, searchInput]);

  const itemKey = (item: QuestionBankItem) => `${item.debrief_id}:${item.id}:${item.prompt}`;

  const categoryLabel = (cat: DebriefQuestionCategory) =>
    DEBRIEF_CATEGORY_OPTIONS.find((opt) => opt.id === cat)?.label ?? cat;

  const handleSaveBetter = async (item: QuestionBankItem) => {
    const key = itemKey(item);
    if (savingKey !== null) return;
    setSavingKey(key);
    setError(null);
    setSavedKey(null);
    try {
      const siblingDebriefs = await fetchDebriefs(item.application_id);
      const target = siblingDebriefs.find((d) => d.id === item.debrief_id);
      if (!target) {
        throw new Error("Could not find the parent debrief for this question.");
      }
      const nextQuestions = target.questions.map((q) => {
        const matches = item.id ? q.id === item.id : q.prompt === item.prompt;
        return matches ? { ...q, better_next_time: betterDraft.trim().slice(0, 2000) } : q;
      });
      await updateDebrief(item.debrief_id, { questions: nextQuestions });
      if (unmountedRef.current) return;
      setItems((prev) =>
        prev.map((row) =>
          itemKey(row) === key
            ? { ...row, better_next_time: betterDraft.trim().slice(0, 2000) }
            : row,
        ),
      );
      setEditingKey(null);
      setSavedKey(key);
      onQuestionsUpdated?.();
    } catch (err) {
      if (!unmountedRef.current) {
        setError(err instanceof Error ? err.message : "Could not save your updated note.");
      }
    } finally {
      if (!unmountedRef.current) setSavingKey(null);
    }
  };

  return (
    <CantoDialog
      open
      onOpenChange={(nextOpen) => {
        if (!nextOpen) onClose();
      }}
      ariaLabelledBy={titleId}
      initialFocus={closeBtnRef}
      popupClassName="p-0 max-w-3xl w-[min(100vw-1.5rem,48rem)] max-h-[88dvh] flex flex-col overflow-hidden"
    >
      <header className="shrink-0 flex items-start justify-between gap-3 px-5 py-4 border-b border-line bg-surface">
        <div className="min-w-0 space-y-1">
          <h2 id={titleId} className="font-serif text-[18px] font-semibold text-ink leading-snug">
            Personal question bank
          </h2>
          <p className="text-[13px] text-ink-2 max-w-[65ch] leading-relaxed">
            Every interview question you logged across chapters. Stumped questions feed into future Interview Pocket Cards.
          </p>
        </div>
        <button
          ref={closeBtnRef}
          type="button"
          onClick={onClose}
          aria-label="Close personal question bank"
          className="w-9 h-9 shrink-0 flex items-center justify-center rounded-sm2 text-ink-3 [@media(hover:hover)_and_(pointer:fine)]:hover:text-ink [@media(hover:hover)_and_(pointer:fine)]:hover:bg-raised-hover press-scale cursor-pointer"
        >
          <X weight="bold" className="w-4 h-4" aria-hidden="true" />
        </button>
      </header>

      <Tabs.Root
        value={activeTab}
        onValueChange={(val) => setActiveTab(val as BankTab)}
        className="flex-1 min-h-0 flex flex-col overflow-hidden"
      >
        <div className="shrink-0 px-5 py-3 border-b border-line bg-surface space-y-3">
          <Tabs.List aria-label="Question bank filter" className="flex flex-wrap items-center gap-1.5">
            <Tabs.Tab
              value="all"
              className="min-h-9 px-3 rounded-full border text-[13px] font-medium whitespace-nowrap cursor-pointer border-line bg-raised text-ink-2 [@media(hover:hover)_and_(pointer:fine)]:hover:text-ink aria-selected:bg-accent-tint aria-selected:border-accent/35 aria-selected:text-accent aria-selected:font-semibold"
            >
              All questions ({formatInt(items.length)})
            </Tabs.Tab>
            <Tabs.Tab
              value="stumped"
              className="min-h-9 px-3 rounded-full border text-[13px] font-medium whitespace-nowrap cursor-pointer border-line bg-raised text-ink-2 [@media(hover:hover)_and_(pointer:fine)]:hover:text-ink aria-selected:bg-gold-tint aria-selected:border-gold/35 aria-selected:text-gold aria-selected:font-semibold"
            >
              Stumped me ({formatInt(stumpedTotal)})
            </Tabs.Tab>
          </Tabs.List>

          <div className="flex flex-col gap-2.5">
            <div role="search" className="relative w-full flex items-center">
              <label htmlFor={searchId} className="sr-only">
                Search logged interview questions
              </label>
              <MagnifyingGlass
                weight="regular"
                className="w-4 h-4 text-ink-3 absolute left-3 pointer-events-none"
                aria-hidden="true"
              />
              <input
                id={searchId}
                type="search"
                value={searchInput}
                onChange={(e) => setSearchInput(e.target.value)}
                placeholder="Search question, company, or tag..."
                className="input pl-9"
              />
            </div>

            <div className="flex flex-wrap items-center gap-1.5">
              <button
                type="button"
                aria-pressed={selectedCategory === ""}
                onClick={() => setSelectedCategory("")}
                className={`min-h-9 px-2.5 rounded-full border text-[13px] cursor-pointer ${
                  selectedCategory === ""
                    ? "bg-accent-tint border-accent/35 text-accent font-semibold"
                    : "bg-raised border-line text-ink-2"
                }`}
              >
                All
              </button>
              {DEBRIEF_CATEGORY_OPTIONS.map((opt) => (
                <button
                  key={opt.id}
                  type="button"
                  aria-pressed={selectedCategory === opt.id}
                  onClick={() =>
                    setSelectedCategory((cur) => (cur === opt.id ? "" : opt.id))
                  }
                  className={`min-h-9 px-2.5 rounded-full border text-[13px] cursor-pointer ${
                    selectedCategory === opt.id
                      ? "bg-accent-tint border-accent/35 text-accent font-semibold"
                      : "bg-raised border-line text-ink-2"
                  }`}
                >
                  {opt.label}
                </button>
              ))}
            </div>
          </div>
        </div>

        <Tabs.Panel
          value={activeTab}
          className="flex-1 min-h-0 overflow-y-auto overscroll-contain px-5 py-5 focus-visible:outline-2 focus-visible:outline-offset-[-2px] focus-visible:outline-accent"
        >
          {error && <div className="mb-4"><InlineAlert message={error} /></div>}

          {loading ? (
            <p role="status" className="text-[13px] text-ink-3 py-6">
              Loading your logged questions...
            </p>
          ) : visibleItems.length === 0 ? (
            <div className="py-8 space-y-2 max-w-[65ch]">
              <p className="text-[15px] font-semibold text-ink">
                {items.length === 0
                  ? "No interview questions logged yet"
                  : "No questions match these filters"}
              </p>
              <p className="text-[13px] text-ink-2 leading-relaxed">
                {items.length === 0
                  ? "Open any chapter in Journey and tap Log debrief right after a call to save questions and raw notes."
                  : "Try clearing your search or switching back to All questions."}
              </p>
            </div>
          ) : (
            <ul className="divide-y divide-line">
              {visibleItems.map((item) => {
                const key = itemKey(item);
                const isEditing = editingKey === key;
                const isSaving = savingKey === key;
                const dateLabel = isValidTimestamp(item.interviewed_at ?? item.updated_at)
                  ? formatTimestamp((item.interviewed_at ?? item.updated_at) as number)
                  : "";
                return (
                  <li key={key} className="py-4 first:pt-0 last:pb-0 space-y-2.5">
                    <div className="flex flex-wrap items-center gap-2">
                      <span className="px-2 py-0.5 rounded-sm2 border border-line bg-inset text-[13px] text-ink-2">
                        {categoryLabel(item.category)}
                      </span>
                      {item.stumped_me && (
                        <span className="px-2 py-0.5 rounded-sm2 border border-gold/30 bg-gold-tint text-[13px] font-semibold text-gold">
                          Stumped me
                        </span>
                      )}
                      {savedKey === key && (
                        <span role="status" className="inline-flex items-center gap-1 text-[13px] text-ok font-medium">
                          <Check weight="bold" className="w-3.5 h-3.5" aria-hidden="true" />
                          <span>Saved</span>
                        </span>
                      )}
                    </div>

                    <p className="text-[15px] font-semibold text-ink leading-snug max-w-[65ch] [overflow-wrap:anywhere]">
                      {item.prompt}
                    </p>

                    <p className="text-[13px] text-ink-3 tabular-nums [overflow-wrap:anywhere]">
                      {item.application_title}
                      {item.round_label ? ` · ${item.round_label}` : ""}
                      {dateLabel ? ` · ${dateLabel}` : ""}
                    </p>

                    {item.my_answer && (
                      <p className="text-[13px] text-ink-2 leading-relaxed max-w-[65ch] [overflow-wrap:anywhere]">
                        <span className="font-semibold text-ink">What I said:</span> {item.my_answer}
                      </p>
                    )}

                    {isEditing ? (
                      <div className="space-y-2 pt-1 max-w-[65ch]">
                        <label htmlFor={`${titleId}-edit`} className="block text-[13px] font-semibold text-ink">
                          Better answer next time
                        </label>
                        <textarea
                          id={`${titleId}-edit`}
                          rows={3}
                          maxLength={2000}
                          value={betterDraft}
                          onChange={(e) => setBetterDraft(e.target.value)}
                          className="input leading-relaxed"
                        />
                        <div className="flex flex-wrap items-center gap-2">
                          <button
                            type="button"
                            disabled={isSaving}
                            onClick={() => void handleSaveBetter(item)}
                            className="btn btn-primary btn-sm min-h-9"
                          >
                            {isSaving ? "Saving..." : "Save note"}
                          </button>
                          <button
                            type="button"
                            disabled={isSaving}
                            onClick={() => setEditingKey(null)}
                            className="btn btn-ghost btn-sm min-h-9"
                          >
                            Cancel
                          </button>
                        </div>
                      </div>
                    ) : (
                      <div className="space-y-2">
                        {item.better_next_time && (
                          <p className="text-[13px] text-ink-2 leading-relaxed max-w-[65ch] [overflow-wrap:anywhere]">
                            <span className="font-semibold text-accent">Better next time:</span> {item.better_next_time}
                          </p>
                        )}
                        <div className="flex flex-wrap items-center gap-2">
                          <button
                            type="button"
                            onClick={() => {
                              setEditingKey(key);
                              setBetterDraft(item.better_next_time);
                              setSavedKey(null);
                            }}
                            className="btn btn-secondary btn-sm min-h-9"
                          >
                            <NotePencil weight="regular" className="w-3.5 h-3.5" aria-hidden="true" />
                            <span>
                              {item.better_next_time ? "Edit better answer" : "Add better answer"}
                            </span>
                          </button>
                          {(item.tags ?? []).map((tag) => (
                            <span
                              key={tag}
                              className="px-2 py-0.5 rounded-sm2 bg-inset border border-line text-[13px] text-ink-3 [overflow-wrap:anywhere]"
                            >
                              {tag}
                            </span>
                          ))}
                        </div>
                      </div>
                    )}
                  </li>
                );
              })}
            </ul>
          )}
        </Tabs.Panel>
      </Tabs.Root>

      <footer className="shrink-0 flex items-center justify-end gap-2 px-5 py-3.5 border-t border-line bg-surface">
        <button type="button" onClick={onClose} className="btn btn-primary min-h-10 px-4">
          Done
        </button>
      </footer>
    </CantoDialog>
  );
};

export default QuestionBankDrawer;
