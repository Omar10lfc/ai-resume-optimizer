import { useEffect, useId, useMemo, useRef, useState, type FC } from "react";
import { Tabs } from "@base-ui/react/tabs";
import { Check, Copy, DownloadSimple, X } from "@phosphor-icons/react";
import { triggerDownload } from "../api";
import {
  buildCaseStudyFilename,
  buildCaseStudyHtml,
  buildCaseStudyMarkdown,
  defaultConfidentialityChecks,
  isConfidentialityComplete,
  scanCaseStudyProseHits,
  scanConfidentialityHints,
  type CaseStudyExportTheme,
  type ConfidentialityChecks,
} from "../lib/caseStudyExport";
import { formatInt } from "../lib/format";
import type { ProofItem } from "../types";
import { CantoDialog } from "./ui/CantoPrimitives";

export interface CaseStudyExportModalProps {
  open: boolean;
  onClose: () => void;
  vaultItems: ProofItem[];
}

type PreviewFormat = "markdown" | "html";

const CONFIDENTIALITY_ITEMS: ReadonlyArray<{
  key: keyof ConfidentialityChecks;
  label: string;
}> = [
  { key: "noEmployerSecrets", label: "No employer secrets or confidential architecture details" },
  { key: "noPrivateUrls", label: "No private repo, internal wiki, or workspace links" },
  { key: "noCustomerPii", label: "No customer names, emails, or personal data" },
  { key: "noInternalRevenue", label: "No non-public revenue, pricing, or internal metrics" },
];

export const CaseStudyExportModal: FC<CaseStudyExportModalProps> = ({
  open,
  onClose,
  vaultItems,
}) => {
  if (!open) return null;
  return <CaseStudyExportDialog onClose={onClose} vaultItems={vaultItems} />;
};

const CaseStudyExportDialog: FC<{
  onClose: () => void;
  vaultItems: ProofItem[];
}> = ({ onClose, vaultItems }) => {
  const baseId = useId();
  const titleId = `${baseId}-title`;
  const docTitleId = `${baseId}-doc-title`;
  const authorId = `${baseId}-author`;
  const themeId = `${baseId}-theme`;
  const unlockHintId = `${baseId}-unlock-hint`;
  const closeRef = useRef<HTMLButtonElement>(null);
  const copyTimerRef = useRef<number | null>(null);

  useEffect(() => {
    return () => {
      if (copyTimerRef.current !== null) window.clearTimeout(copyTimerRef.current);
    };
  }, []);

  // Strictly opt-in: start with zero entries selected, links off, and all checks unchecked
  const [selectedIds, setSelectedIds] = useState<ReadonlySet<number>>(() => new Set());
  const [docTitle, setDocTitle] = useState("Selected Case Studies");
  const [author, setAuthor] = useState("");
  const [theme, setTheme] = useState<CaseStudyExportTheme>("auto");
  const [includeLinks, setIncludeLinks] = useState(false);
  const [checks, setChecks] = useState<ConfidentialityChecks>(() => defaultConfidentialityChecks());
  const [previewTab, setPreviewTab] = useState<PreviewFormat>("markdown");
  const [copied, setCopied] = useState(false);
  const [statusMsg, setStatusMsg] = useState("");

  const selectedItems = useMemo(
    () => vaultItems.filter((item) => selectedIds.has(item.id)),
    [vaultItems, selectedIds],
  );

  const hints = useMemo(
    () => scanConfidentialityHints(selectedItems, includeLinks, { title: docTitle, author }),
    [selectedItems, includeLinks, docTitle, author],
  );
  const proseHits = useMemo(() => scanCaseStudyProseHits(selectedItems), [selectedItems]);

  const markdown = useMemo(
    () => buildCaseStudyMarkdown(selectedItems, { title: docTitle, author, includeLinks }),
    [selectedItems, docTitle, author, includeLinks],
  );
  const html = useMemo(
    () => buildCaseStudyHtml(selectedItems, { title: docTitle, author, theme, includeLinks }),
    [selectedItems, docTitle, author, theme, includeLinks],
  );

  const canExport = selectedItems.length > 0 && isConfidentialityComplete(checks);

  const resetChecks = () => {
    setChecks(defaultConfidentialityChecks());
  };

  const toggleItem = (id: number) => {
    setSelectedIds((prev) => {
      const next = new Set(prev);
      if (next.has(id)) next.delete(id);
      else next.add(id);
      return next;
    });
    resetChecks();
  };

  const selectAll = () => {
    setSelectedIds(new Set(vaultItems.map((it) => it.id)));
    resetChecks();
  };

  const clearSelection = () => {
    setSelectedIds(new Set());
    resetChecks();
  };

  const handleCopyMarkdown = async () => {
    if (!canExport) return;
    try {
      await navigator.clipboard.writeText(markdown);
      setCopied(true);
      setStatusMsg("Copied case-study Markdown to clipboard.");
      if (copyTimerRef.current !== null) window.clearTimeout(copyTimerRef.current);
      copyTimerRef.current = window.setTimeout(() => setCopied(false), 1800);
    } catch {
      setStatusMsg("Could not copy automatically. Select and copy from the preview.");
    }
  };

  const handleDownload = (ext: "md" | "html") => {
    if (!canExport) return;
    const filename = buildCaseStudyFilename(docTitle, ext);
    const content = ext === "html" ? html : markdown;
    const mime = ext === "html" ? "text/html;charset=utf-8" : "text/markdown;charset=utf-8";
    const blob = new Blob([content], { type: mime });
    const blobUrl = URL.createObjectURL(blob);
    triggerDownload(blobUrl, filename);
    window.setTimeout(() => URL.revokeObjectURL(blobUrl), 1000);
    setStatusMsg(`Downloaded ${filename}.`);
  };

  return (
    <CantoDialog
      open
      onOpenChange={(next) => {
        if (!next) onClose();
      }}
      ariaLabelledBy={titleId}
      initialFocus={closeRef}
      backdropClassName="backdrop-blur-sm"
      popupClassName="w-[min(100vw-1.5rem,52rem)] max-w-3xl p-0 max-h-[90dvh] flex flex-col overflow-hidden"
    >
      <div className="shrink-0 flex items-center justify-between gap-3 px-5 py-4 border-b border-line bg-surface">
        <div className="min-w-0">
          <h2 id={titleId} className="font-serif text-[18px] font-semibold text-ink truncate">
            Export case study
          </h2>
          <p className="text-[13px] text-ink-3">
            Static Markdown or self-contained HTML with zero trackers or scripts
          </p>
        </div>
        <button
          ref={closeRef}
          type="button"
          onClick={onClose}
          aria-label="Close case study export"
          className="w-10 h-10 inline-flex items-center justify-center rounded-sm2 text-ink-3 hover:text-ink hover:bg-raised-hover press-scale cursor-pointer shrink-0"
        >
          <X weight="bold" className="w-4 h-4" aria-hidden="true" />
        </button>
      </div>

      <div className="flex-1 min-h-0 overflow-y-auto px-5 py-4 space-y-5">
        <p role="status" className="sr-only">
          {statusMsg}
        </p>

        {/* Metadata options */}
        <div className="grid grid-cols-1 sm:grid-cols-3 gap-3">
          <div>
            <label htmlFor={docTitleId} className="field-label">
              Portfolio title
            </label>
            <input
              id={docTitleId}
              type="text"
              maxLength={80}
              value={docTitle}
              onChange={(e) => {
                setDocTitle(e.target.value);
                resetChecks();
              }}
              className="input input-sm"
            />
          </div>
          <div>
            <label htmlFor={authorId} className="field-label">
              Author / byline (optional)
            </label>
            <input
              id={authorId}
              type="text"
              maxLength={80}
              value={author}
              onChange={(e) => {
                setAuthor(e.target.value);
                resetChecks();
              }}
              placeholder="Your name"
              className="input input-sm"
            />
          </div>
          <div>
            <label htmlFor={themeId} className="field-label">
              HTML theme
            </label>
            <select
              id={themeId}
              value={theme}
              onChange={(e) => {
                const v = e.target.value;
                setTheme(v === "light" || v === "dark" ? v : "auto");
              }}
              className="input input-sm"
            >
              <option value="auto">Auto (follows system)</option>
              <option value="light">Botanical Daylight (light)</option>
              <option value="dark">Deep Slate-Pine (dark)</option>
            </select>
          </div>
        </div>

        {/* Opt-in entry selection */}
        <fieldset className="space-y-2">
          <div className="flex flex-wrap items-center justify-between gap-2">
            <legend className="field-label">
              Select non-confidential entries ({formatInt(selectedItems.length)} selected)
            </legend>
            {vaultItems.length > 0 && (
              <div className="flex items-center gap-2">
                <button type="button" onClick={selectAll} className="btn btn-ghost btn-sm min-h-9">
                  Select all
                </button>
                <button
                  type="button"
                  disabled={selectedIds.size === 0}
                  onClick={clearSelection}
                  className="btn btn-ghost btn-sm min-h-9"
                >
                  Clear
                </button>
              </div>
            )}
          </div>

          {vaultItems.length === 0 ? (
            <p className="rounded-md2 border border-dashed border-line-strong p-4 text-[13px] text-ink-2">
              No Proof Vault entries saved yet. Add a project story first, then return here to export.
            </p>
          ) : (
            <ul className="max-h-44 overflow-y-auto divide-y divide-line border border-line rounded-md2 bg-surface">
              {vaultItems.map((item) => {
                const checked = selectedIds.has(item.id);
                return (
                  <li key={item.id}>
                    <label className="flex items-start gap-2.5 px-3 py-2.5 min-h-10 cursor-pointer hover:bg-raised-hover">
                      <input
                        type="checkbox"
                        checked={checked}
                        onChange={() => toggleItem(item.id)}
                        className="mt-0.5 accent-[var(--accent)] shrink-0"
                      />
                      <span className="min-w-0 flex-1 space-y-0.5">
                        <span className="block text-[13px] font-semibold text-ink [overflow-wrap:anywhere]">
                          {item.title}
                        </span>
                        {item.project_tag && (
                          <span className="block text-2xs text-ink-3">{item.project_tag}</span>
                        )}
                      </span>
                    </label>
                  </li>
                );
              })}
            </ul>
          )}

          <label className="inline-flex items-center gap-2 min-h-9 py-1 text-[13px] text-ink-2 cursor-pointer">
            <input
              type="checkbox"
              checked={includeLinks}
              onChange={(e) => {
                const nextVal = e.target.checked;
                setIncludeLinks(nextVal);
                if (nextVal) resetChecks();
              }}
              className="accent-[var(--accent)]"
            />
            <span>Include verified https:// evidence links</span>
          </label>
        </fieldset>

        {/* Advisory hints */}
        {hints.length > 0 && (
          <div role="status" className="rounded-md2 border border-warn/30 bg-warn-tint p-3.5 space-y-1">
            <p className="text-[13px] font-semibold text-ink">Heads up before publishing</p>
            <ul className="list-disc pl-5 text-[13px] text-ink-2 space-y-0.5">
              {hints.map((hint) => (
                <li key={hint.kind}>{hint.message}</li>
              ))}
            </ul>
          </div>
        )}

        {proseHits.length > 0 && (
          <p role="status" className="text-2xs text-warn leading-relaxed">
            Style note: selected entries contain terms worth tightening in Vault ({proseHits.slice(0, 6).join(", ")}).
          </p>
        )}

        {/* Mandatory confidentiality gate */}
        <fieldset className="rounded-md2 border border-line bg-inset p-4 space-y-2">
          <legend className="text-[13px] font-semibold text-ink px-1">
            Confidentiality checklist (required to unlock export)
          </legend>
          {CONFIDENTIALITY_ITEMS.map((entry) => (
            <label
              key={entry.key}
              className="flex items-start gap-2.5 min-h-9 py-1 text-[13px] text-ink-2 cursor-pointer"
            >
              <input
                type="checkbox"
                checked={checks[entry.key]}
                onChange={(e) =>
                  setChecks((prev) => ({ ...prev, [entry.key]: e.target.checked }))
                }
                className="mt-0.5 accent-[var(--accent)] shrink-0"
              />
              <span>{entry.label}</span>
            </label>
          ))}
        </fieldset>

        {/* Live escaped preview */}
        <Tabs.Root
          value={previewTab}
          onValueChange={(val) => setPreviewTab(val === "html" ? "html" : "markdown")}
          className="space-y-2"
        >
          <Tabs.List
            aria-label="Export preview format"
            className="inline-flex items-center gap-1 p-0.5 rounded-md2 bg-inset border border-line"
          >
            <Tabs.Tab
              value="markdown"
              className={`min-h-9 px-3 rounded-sm2 text-[13px] font-medium cursor-pointer ${
                previewTab === "markdown" ? "bg-raised text-ink shadow-card" : "text-ink-2 hover:text-ink"
              }`}
            >
              Markdown
            </Tabs.Tab>
            <Tabs.Tab
              value="html"
              className={`min-h-9 px-3 rounded-sm2 text-[13px] font-medium cursor-pointer ${
                previewTab === "html" ? "bg-raised text-ink shadow-card" : "text-ink-2 hover:text-ink"
              }`}
            >
              Static HTML
            </Tabs.Tab>
          </Tabs.List>
          <Tabs.Panel value={previewTab}>
            <pre
              tabIndex={0}
              aria-label={previewTab === "html" ? "Static HTML export preview" : "Markdown export preview"}
              className="rounded-md2 border border-line bg-inset p-3.5 text-[13px] leading-relaxed font-mono text-ink whitespace-pre-wrap break-words max-h-56 overflow-y-auto overflow-x-auto"
            >
              {previewTab === "html" ? html : markdown}
            </pre>
          </Tabs.Panel>
        </Tabs.Root>
      </div>

      <div className="shrink-0 flex flex-wrap items-center justify-between gap-2 px-5 py-3 border-t border-line bg-surface">
        <div className="flex items-center gap-3 min-w-0">
          <button type="button" onClick={onClose} className="btn btn-ghost min-h-10">
            Close
          </button>
          {!canExport && (
            <p id={unlockHintId} className="text-2xs text-ink-3 hidden sm:block">
              {selectedItems.length === 0
                ? "Select at least one entry to export."
                : "Complete all 4 confidentiality checks to unlock export."}
            </p>
          )}
        </div>
        <div className="flex flex-wrap items-center gap-2">
          <button
            type="button"
            disabled={!canExport}
            aria-describedby={!canExport ? unlockHintId : undefined}
            onClick={() => void handleCopyMarkdown()}
            className="btn btn-secondary min-h-10"
          >
            {copied ? (
              <Check weight="bold" className="w-4 h-4 text-ok" aria-hidden="true" />
            ) : (
              <Copy weight="bold" className="w-4 h-4" aria-hidden="true" />
            )}
            <span>{copied ? "Copied" : "Copy Markdown"}</span>
          </button>
          <button
            type="button"
            disabled={!canExport}
            aria-describedby={!canExport ? unlockHintId : undefined}
            onClick={() => handleDownload("md")}
            className="btn btn-secondary min-h-10"
          >
            <DownloadSimple weight="bold" className="w-4 h-4" aria-hidden="true" />
            <span>Download .md</span>
          </button>
          <button
            type="button"
            disabled={!canExport}
            aria-describedby={!canExport ? unlockHintId : undefined}
            onClick={() => handleDownload("html")}
            className="btn btn-primary min-h-10"
          >
            <DownloadSimple weight="bold" className="w-4 h-4" aria-hidden="true" />
            <span>Download .html</span>
          </button>
        </div>
      </div>
    </CantoDialog>
  );
};

export default CaseStudyExportModal;
