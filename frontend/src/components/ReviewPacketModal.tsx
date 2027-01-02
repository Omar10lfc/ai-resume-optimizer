import { useEffect, useId, useMemo, useRef, useState, type FC, type RefObject } from "react";
import { Tabs } from "@base-ui/react/tabs";
import { Check, Copy, DownloadSimple, FileDoc, NotePencil, X } from "@phosphor-icons/react";
import { compileReviewPacket, downloadReviewPacketDocx } from "../api";
import { epochToIsoDate, isoDateToEpoch, todayIsoDate } from "../lib/bragTimeline";
import { formatInt, plural } from "../lib/format";
import {
  buildReviewPacket,
  buildReviewPacketFilename,
  computePresetDateBounds,
  insightsRangeToPacketPreset,
  type ReviewPacketMode,
  type ReviewPacketPreset,
} from "../lib/reviewPacket";
import type { InsightsRange, ProofItem } from "../types";
import { InlineAlert } from "./InlineAlert";
import { CantoDialog } from "./ui/CantoPrimitives";

export interface ReviewPacketModalProps {
  open: boolean;
  onClose: () => void;
  vaultItems: ProofItem[];
  initialRange?: InsightsRange | null;
}

const MODE_TABS: ReadonlyArray<{ id: ReviewPacketMode; label: string }> = [
  { id: "self_review", label: "Self-Review" },
  { id: "promotion_packet", label: "Promotion Packet" },
  { id: "quarterly_summary", label: "Quarterly Summary" },
];

const PRESET_OPTIONS: ReadonlyArray<{ id: ReviewPacketPreset; label: string }> = [
  { id: "3m", label: "3m" },
  { id: "6m", label: "6m" },
  { id: "12m", label: "12m" },
  { id: "all", label: "All" },
  { id: "custom", label: "Custom" },
];

export const ReviewPacketModal: FC<ReviewPacketModalProps> = ({
  open,
  onClose,
  vaultItems,
  initialRange = null,
}) => {
  if (!open) return null;
  return (
    <ReviewPacketDialog
      onClose={onClose}
      vaultItems={vaultItems}
      initialRange={initialRange}
    />
  );
};

const ReviewPacketDialog: FC<Omit<ReviewPacketModalProps, "open">> = ({
  onClose,
  vaultItems,
  initialRange = null,
}) => {
  const baseId = useId();
  const titleId = `${baseId}-title`;
  const authorId = `${baseId}-author`;
  const dateFromId = `${baseId}-date-from`;
  const dateToId = `${baseId}-date-to`;

  const [mode, setMode] = useState<ReviewPacketMode>("self_review");
  const [preset, setPreset] = useState<ReviewPacketPreset>(() =>
    insightsRangeToPacketPreset(initialRange),
  );
  const [customFrom, setCustomFrom] = useState(() => {
    const bounds = computePresetDateBounds("6m");
    return epochToIsoDate(bounds.dateFrom);
  });
  const [customTo, setCustomTo] = useState(() => todayIsoDate());
  const [authorName, setAuthorName] = useState("");
  const [selectedTags, setSelectedTags] = useState<string[]>([]);
  const [polishedState, setPolishedState] = useState<{
    key: string;
    markdown: string;
    note: string;
    polished: boolean;
  } | null>(null);
  const [polishBusy, setPolishBusy] = useState(false);
  const [docxBusy, setDocxBusy] = useState(false);
  const [docxStatus, setDocxStatus] = useState<string | null>(null);
  const [error, setError] = useState<string | null>(null);
  const [copied, setCopied] = useState(false);

  const closeBtnRef = useRef<HTMLButtonElement>(null);
  const unmountedRef = useRef(false);

  useEffect(() => {
    unmountedRef.current = false;
    return () => {
      unmountedRef.current = true;
    };
  }, []);

  const availableTags = useMemo(() => {
    const map = new Map<string, string>();
    for (const it of vaultItems) {
      const clean = (it.project_tag ?? "").trim();
      if (clean && !map.has(clean.toLowerCase())) {
        map.set(clean.toLowerCase(), clean);
      }
    }
    return Array.from(map.values()).sort((a, b) => a.localeCompare(b));
  }, [vaultItems]);

  const dateBounds = useMemo(() => {
    if (preset === "custom") {
      const fromEpoch = customFrom ? isoDateToEpoch(customFrom) : null;
      const toRaw = customTo ? isoDateToEpoch(customTo) : null;
      return {
        dateFrom: fromEpoch !== null ? fromEpoch - 12 * 3600 : null,
        dateTo: toRaw !== null ? toRaw + 12 * 3600 - 1 : null,
      };
    }
    return computePresetDateBounds(preset);
  }, [preset, customFrom, customTo]);

  const deterministic = useMemo(
    () =>
      buildReviewPacket(vaultItems, {
        mode,
        dateFrom: dateBounds.dateFrom,
        dateTo: dateBounds.dateTo,
        projectTags: selectedTags,
        authorName,
      }),
    [vaultItems, mode, dateBounds.dateFrom, dateBounds.dateTo, selectedTags, authorName],
  );

  const itemsSig = useMemo(
    () => vaultItems.map((it) => `${it.id}:${it.updated_at ?? 0}`).join(","),
    [vaultItems],
  );
  const stateKey = `${mode}|${preset}|${customFrom}|${customTo}|${authorName}|${selectedTags.join(",")}|${itemsSig}`;
  const invertedCustomDates = Boolean(preset === "custom" && customFrom && customTo && customFrom > customTo);
  const activePolish = polishedState && polishedState.key === stateKey ? polishedState : null;
  const displayMarkdown = activePolish ? activePolish.markdown : deterministic.markdown;

  const toggleTag = (tag: string) => {
    const key = tag.toLowerCase();
    setSelectedTags((prev) =>
      prev.some((t) => t.toLowerCase() === key)
        ? prev.filter((t) => t.toLowerCase() !== key)
        : [...prev, tag],
    );
  };

  const handlePolish = async () => {
    if (!deterministic.markdown || polishBusy) return;
    setPolishBusy(true);
    setError(null);
    try {
      const res = await compileReviewPacket({
        mode,
        date_from: dateBounds.dateFrom,
        date_to: dateBounds.dateTo,
        project_tags: selectedTags,
        author_name: authorName,
        polish: true,
      });
      if (!unmountedRef.current) {
        setPolishedState({
          key: stateKey,
          markdown: res.markdown || deterministic.markdown,
          note: res.polish_note || (res.polished ? "Wording polished and verified." : "Kept deterministic draft."),
          polished: res.polished,
        });
      }
    } catch (err) {
      if (!unmountedRef.current) {
        setError(
          err instanceof Error
            ? err.message
            : "Could not polish wording. You can copy or export the deterministic draft.",
        );
      }
    } finally {
      if (!unmountedRef.current) setPolishBusy(false);
    }
  };

  const handleCopy = async () => {
    if (!displayMarkdown) return;
    try {
      await navigator.clipboard.writeText(displayMarkdown);
      setCopied(true);
      window.setTimeout(() => {
        if (!unmountedRef.current) setCopied(false);
      }, 2000);
    } catch {
      setError("Could not copy to clipboard in this browser.");
    }
  };

  const handleDownloadMd = () => {
    if (!displayMarkdown) return;
    const blob = new Blob([displayMarkdown], { type: "text/markdown;charset=utf-8" });
    const url = URL.createObjectURL(blob);
    const a = document.createElement("a");
    a.href = url;
    a.download = buildReviewPacketFilename(authorName, mode, "md");
    document.body.appendChild(a);
    a.click();
    a.remove();
    window.setTimeout(() => URL.revokeObjectURL(url), 1000);
  };

  const handleDownloadDocx = async () => {
    if (!displayMarkdown || docxBusy) return;
    setDocxBusy(true);
    setDocxStatus(null);
    setError(null);
    try {
      const { filename } = await downloadReviewPacketDocx({
        mode,
        date_from: dateBounds.dateFrom,
        date_to: dateBounds.dateTo,
        project_tags: selectedTags,
        author_name: authorName,
        markdown: displayMarkdown,
      });
      if (!unmountedRef.current) setDocxStatus(`Downloaded ${filename}.`);
    } catch (err) {
      if (!unmountedRef.current) {
        setError(
          err instanceof Error
            ? err.message
            : "Could not generate DOCX. Check your backend connection or download Markdown instead.",
        );
      }
    } finally {
      if (!unmountedRef.current) setDocxBusy(false);
    }
  };

  return (
    <CantoDialog
      open
      onOpenChange={(nextOpen) => {
        if (!nextOpen) onClose();
      }}
      ariaLabelledBy={titleId}
      initialFocus={closeBtnRef as RefObject<HTMLElement | null>}
      popupClassName="p-0 max-w-3xl w-[min(100vw-1rem,48rem)] max-h-[90dvh] flex flex-col overflow-hidden"
    >
      <div className="px-4 sm:px-5 py-3.5 border-b border-line flex items-start justify-between gap-3 shrink-0">
        <div className="min-w-0 space-y-0.5">
          <h2 id={titleId} className="canto-h2 text-ink">
            Performance review &amp; promotion packet
          </h2>
          <p className="text-[13px] text-ink-2 leading-relaxed">
            Compile verified Career Log wins by date range and project tag. Zero LLM calls by default.
          </p>
        </div>
        <button
          ref={closeBtnRef}
          type="button"
          onClick={onClose}
          aria-label="Close review packet builder"
          className="w-9 h-9 flex items-center justify-center rounded-sm2 text-ink-3 hover:text-ink hover:bg-raised-hover press-scale cursor-pointer shrink-0"
        >
          <X weight="bold" className="w-4 h-4" aria-hidden="true" />
        </button>
      </div>

      <Tabs.Root
        value={mode}
        onValueChange={(next) => setMode(next as ReviewPacketMode)}
        className="flex flex-col flex-1 min-h-0"
      >
        <div className="px-4 sm:px-5 pt-2.5 border-b border-line bg-surface shrink-0 overflow-x-auto">
          <Tabs.List
            aria-label="Review packet mode"
            className="flex items-center gap-1 min-w-max py-1.5 px-1"
          >
            {MODE_TABS.map((tab) => {
              const active = mode === tab.id;
              return (
                <Tabs.Tab
                  key={tab.id}
                  value={tab.id}
                  className={`px-3 min-h-9 rounded-md2 text-[13px] font-medium whitespace-nowrap transition-colors cursor-pointer ${
                    active
                      ? "bg-accent-tint text-accent border border-accent/25"
                      : "text-ink-2 hover:text-ink hover:bg-raised-hover border border-transparent"
                  }`}
                >
                  {tab.label}
                </Tabs.Tab>
              );
            })}
          </Tabs.List>
        </div>

        <div className="flex-1 min-h-0 overflow-y-auto px-4 sm:px-5 py-4 space-y-4">
          <div className="grid grid-cols-1 sm:grid-cols-2 gap-3 items-end">
            <div className="space-y-1">
              <span className="block text-[13px] font-medium text-ink-2">Date range</span>
              <div
                role="group"
                aria-label="Date range preset"
                className="inline-flex flex-wrap items-center gap-0.5 p-0.5 rounded-md2 bg-inset border border-line"
              >
                {PRESET_OPTIONS.map((opt) => (
                  <button
                    key={opt.id}
                    type="button"
                    aria-pressed={preset === opt.id}
                    onClick={() => setPreset(opt.id)}
                    className={`px-2.5 min-h-9 rounded-sm2 text-[13px] font-medium transition-colors cursor-pointer ${
                      preset === opt.id
                        ? "bg-raised text-ink shadow-card"
                        : "text-ink-2 hover:text-ink"
                    }`}
                  >
                    {opt.label}
                  </button>
                ))}
              </div>
            </div>
            <div className="space-y-1">
              <label htmlFor={authorId} className="block text-[13px] font-medium text-ink-2">
                Your name (optional)
              </label>
              <input
                id={authorId}
                type="text"
                maxLength={80}
                value={authorName}
                onChange={(e) => setAuthorName(e.target.value)}
                placeholder="For header and filename"
                className="input input-sm"
              />
            </div>
          </div>

          {preset === "custom" && (
            <div className="space-y-2">
              <div className="grid grid-cols-1 sm:grid-cols-2 gap-3">
                <div className="space-y-1">
                  <label htmlFor={dateFromId} className="block text-[13px] font-medium text-ink-2">
                    From date
                  </label>
                  <input
                    id={dateFromId}
                    type="date"
                    value={customFrom}
                    onChange={(e) => setCustomFrom(e.target.value)}
                    className="input input-sm tabular-nums"
                  />
                </div>
                <div className="space-y-1">
                  <label htmlFor={dateToId} className="block text-[13px] font-medium text-ink-2">
                    To date
                  </label>
                  <input
                    id={dateToId}
                    type="date"
                    value={customTo}
                    onChange={(e) => setCustomTo(e.target.value)}
                    className="input input-sm tabular-nums"
                  />
                </div>
              </div>
              {invertedCustomDates && (
                <p role="status" className="text-[12px] text-warn">
                  From date is after To date. Adjust the range to include entries.
                </p>
              )}
            </div>
          )}

          {availableTags.length > 0 && (
            <div className="space-y-1.5">
              <div className="flex items-center justify-between gap-2">
                <span className="text-[13px] font-medium text-ink-2">Filter by project tag</span>
                {selectedTags.length > 0 && (
                  <button
                    type="button"
                    onClick={() => setSelectedTags([])}
                    className="btn btn-ghost btn-sm min-h-9 text-ink-3"
                  >
                    Clear tags
                  </button>
                )}
              </div>
              <div role="group" aria-label="Project tag filters" className="flex flex-wrap gap-1.5">
                {availableTags.map((tag) => {
                  const selected = selectedTags.some((t) => t.toLowerCase() === tag.toLowerCase());
                  return (
                    <button
                      key={tag}
                      type="button"
                      aria-pressed={selected}
                      onClick={() => toggleTag(tag)}
                      className={`px-3 min-h-9 rounded-full text-[13px] font-medium border transition-colors cursor-pointer ${
                        selected
                          ? "bg-accent-tint text-accent border-accent/30"
                          : "bg-inset text-ink-2 border-line hover:text-ink"
                      }`}
                    >
                      {tag}
                    </button>
                  );
                })}
              </div>
            </div>
          )}

          {deterministic.entry_count === 0 ? (
            <div className="rounded-md2 border border-dashed border-line-strong p-6 text-center space-y-1">
              <p className="text-[14px] font-semibold text-ink">No entries match this window</p>
              <p className="text-[13px] text-ink-2">
                Widen the date range, clear project tags, or log a win in your Career Log.
              </p>
            </div>
          ) : (
            <>
              <div className="grid grid-cols-2 sm:grid-cols-4 gap-2.5">
                <div className="rounded-md2 border border-line bg-inset p-3">
                  <p className="text-[12px] text-ink-3">Entries</p>
                  <p className="text-[18px] font-semibold text-ink tabular-nums">
                    {formatInt(deterministic.entry_count)}
                  </p>
                </div>
                <div className="rounded-md2 border border-line bg-inset p-3">
                  <p className="text-[12px] text-ink-3">Projects</p>
                  <p className="text-[18px] font-semibold text-ink tabular-nums">
                    {formatInt(deterministic.project_count)}
                  </p>
                </div>
                <div className="rounded-md2 border border-line bg-inset p-3">
                  <p className="text-[12px] text-ink-3">Metrics cited</p>
                  <p className="text-[18px] font-semibold text-ink tabular-nums">
                    {formatInt(deterministic.metrics_found.length)}
                  </p>
                </div>
                <div className="rounded-md2 border border-line bg-inset p-3">
                  <p className="text-[12px] text-ink-3">Zero-metric</p>
                  <p className="text-[18px] font-semibold text-ink tabular-nums">
                    {formatInt(deterministic.zero_metric_titles.length)}
                  </p>
                </div>
              </div>

              {deterministic.zero_metric_titles.length > 0 && (
                <p role="status" className="rounded-md2 border border-warn/30 bg-warn-tint px-3.5 py-2.5 text-[13px] text-ink leading-relaxed">
                  {plural(deterministic.zero_metric_titles.length, "entry")}{" "}
                  {deterministic.zero_metric_titles.length === 1 ? "has" : "have"} no quantified metric yet ({deterministic.zero_metric_titles.slice(0, 3).join(", ")}). Canto never invents numbers; add real metrics in Proof Vault if you have them.
                </p>
              )}

              {activePolish && (
                <div
                  role="status"
                  className={`rounded-md2 border px-3.5 py-2.5 flex flex-wrap items-center justify-between gap-2 text-[13px] text-ink ${
                    activePolish.polished
                      ? "border-accent/25 bg-accent-tint"
                      : "border-warn/30 bg-warn-tint"
                  }`}
                >
                  <span>{activePolish.note}</span>
                  {activePolish.polished && (
                    <button
                      type="button"
                      onClick={() => setPolishedState(null)}
                      className="btn btn-secondary btn-sm min-h-9 shrink-0"
                    >
                      Use deterministic draft
                    </button>
                  )}
                </div>
              )}

              {error && <InlineAlert message={error} />}

              <div className="space-y-2">
                <div className="flex flex-wrap items-center justify-between gap-2">
                  <h3 className="text-[13px] font-semibold text-ink">
                    {activePolish?.polished ? "Polished Markdown preview" : "Deterministic Markdown preview"}
                  </h3>
                  <button
                    type="button"
                    disabled={polishBusy}
                    aria-busy={polishBusy || undefined}
                    onClick={() => void handlePolish()}
                    className="btn btn-secondary btn-sm min-h-9"
                  >
                    <NotePencil weight="bold" className="w-3.5 h-3.5 text-accent" aria-hidden="true" />
                    <span>{polishBusy ? "Polishing..." : "Polish wording (BYOK)"}</span>
                  </button>
                </div>
                <pre className="rounded-md2 border border-line bg-inset p-3.5 text-[13px] leading-relaxed font-mono text-ink whitespace-pre-wrap break-words max-h-[18rem] overflow-y-auto overflow-x-auto">
                  {displayMarkdown}
                </pre>
              </div>
            </>
          )}
        </div>
      </Tabs.Root>

      <div className="px-4 sm:px-5 py-3 border-t border-line bg-surface flex flex-wrap items-center justify-between gap-2 shrink-0">
        <button type="button" onClick={onClose} className="btn btn-ghost min-h-10">
          Close
        </button>
        <div className="flex flex-wrap items-center gap-2">
          <button
            type="button"
            disabled={!displayMarkdown}
            onClick={() => void handleCopy()}
            className="btn btn-secondary min-h-10"
          >
            {copied ? (
              <Check weight="bold" className="w-4 h-4 text-ok" aria-hidden="true" />
            ) : (
              <Copy weight="bold" className="w-4 h-4" aria-hidden="true" />
            )}
            <span>{copied ? "Copied" : "Copy Markdown"}</span>
          </button>
          <span role="status" aria-live="polite" className="sr-only">
            {copied ? "Review packet copied to clipboard." : ""}
          </span>
          <button
            type="button"
            disabled={!displayMarkdown}
            onClick={handleDownloadMd}
            className="btn btn-secondary min-h-10"
          >
            <DownloadSimple weight="bold" className="w-4 h-4" aria-hidden="true" />
            <span>Download .md</span>
          </button>
          <button
            type="button"
            disabled={!displayMarkdown || docxBusy}
            aria-busy={docxBusy || undefined}
            onClick={() => void handleDownloadDocx()}
            className="btn btn-primary min-h-10"
          >
            <FileDoc weight="bold" className="w-4 h-4" aria-hidden="true" />
            <span>{docxBusy ? "Exporting..." : "Download .docx"}</span>
          </button>
          <span role="status" aria-live="polite" className="sr-only">
            {docxStatus ?? ""}
          </span>
        </div>
      </div>
    </CantoDialog>
  );
};

export default ReviewPacketModal;
