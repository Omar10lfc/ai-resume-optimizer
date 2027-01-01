import React, { lazy, Suspense, useCallback, useEffect, useMemo, useRef, useState } from "react";
import { Collapsible } from "@base-ui/react/collapsible";
import { Popover } from "@base-ui/react/popover";
import { Tabs } from "@base-ui/react/tabs";
import {
  ArrowsLeftRight,
  Article,
  CaretDown,
  CaretRight,
  ChartBar,
  Check,
  Copy,
  DownloadSimple,
  EnvelopeSimple,
  FileCode,
  FileDoc,
  FilePdf,
  Lightbulb,
  Prohibit,
  Question,
  ShieldCheck,
  ShieldWarning,
  Warning,
  X,
} from "@phosphor-icons/react";
import {
  fallbackArtifactHref,
  fetchProtectedBlobUrl,
  hasBasicAuth,
  resolveArtifactUrl,
  triggerDownload,
  updateApplication,
} from "../api";
import { extractRoleTitle, sanitizeUiText } from "../lib/authorship";
import { clampPercent, formatInt, plural } from "../lib/format";
import { isExtension } from "../lib/storage";
import type {
  Artifact,
  BulletImpactRow,
  BulletSourceRow,
  ChapterStage,
  CraftHint,
  OptimizationResult,
  PdfCheck,
  PostingFinding,
  ProseGuardHit,
  RequirementMatch,
  TrimSuggestion,
} from "../types";
import { AuthorshipSheet } from "./AuthorshipSheet";
import { InlineAlert } from "./InlineAlert";
import { ScoreGauge } from "./ScoreGauge";
import { CantoCollapsiblePanel, CantoPopoverPopup } from "./ui/CantoPrimitives";

const LazyMarkdown = lazy(() => import("./Markdown").then((m) => ({ default: m.Markdown })));
const LazyDiffView = lazy(() => import("./DiffView").then((m) => ({ default: m.DiffView })));
const LazyCraftChecksPanel = lazy(() =>
  import("./CraftChecksPanel").then((m) => ({ default: m.CraftChecksPanel })),
);

type TabId = "resume" | "cover" | "interview" | "fit";
const VALID_TAB_IDS = new Set<TabId>(["resume", "cover", "interview", "fit"]);
const LEGACY_FIT_TABS = new Set(["ats", "impact", "sources", "integrity", "usage"]);
const LIST_PAGE_SIZE = 50;

function readTabFromHash(): TabId | null {
  if (typeof window === "undefined" || isExtension()) return null;
  const m = window.location.hash.match(/^#tab=([a-z]+)$/);
  if (!m) return null;
  const raw = m[1];
  if (VALID_TAB_IDS.has(raw as TabId)) return raw as TabId;
  if (LEGACY_FIT_TABS.has(raw)) return "fit";
  return null;
}

export interface ResultsDashboardProps {
  result: OptimizationResult;
  /** Powers the before/after diff view: paste mode passes the client-held
   *  text, uploads rely on the server echo (PB3 include_diff=original). */
  originalResume?: string;
  onConfirmGapNote?: (gap: string, note: string) => void;
  isRerunning?: boolean;
  maxNotesChars?: number;
  roleTitle?: string | null;
  initialStage?: ChapterStage;
  onStageUpdated?: (stage: ChapterStage) => void;
}

const TABS: ReadonlyArray<{ id: TabId; label: string; icon: React.ElementType }> = [
  { id: "resume", label: "Resume sheet", icon: Article },
  { id: "cover", label: "Cover letter", icon: EnvelopeSimple },
  { id: "interview", label: "Interview guide", icon: Question },
  { id: "fit", label: "Fit & details", icon: ChartBar },
];

const CHAPTER_STAGES: ReadonlyArray<{ id: ChapterStage; label: string }> = [
  { id: "saved", label: "Saved" },
  { id: "tailored", label: "Tailored" },
  { id: "applied", label: "Applied" },
  { id: "interviewing", label: "Interviewing" },
  { id: "offer", label: "Offer" },
];

const MILESTONE_STAGES = new Set<ChapterStage>(["applied", "interviewing", "offer"]);

const DOWNLOAD_ORDER: ReadonlyArray<{
  kind: Artifact["kind"];
  label: string;
  icon: React.ElementType;
  primary?: boolean;
}> = [
  { kind: "resume-pdf", label: "Download PDF", icon: FilePdf, primary: true },
  { kind: "cover-pdf", label: "Cover letter PDF", icon: FilePdf },
  { kind: "cover-tex", label: "Cover LaTeX", icon: FileCode },
  { kind: "resume-docx", label: "DOCX", icon: FileDoc },
  { kind: "resume-tex", label: "LaTeX", icon: FileCode },
];

const POSTING_KIND_LABELS: Record<PostingFinding["kind"], string> = {
  hidden_html: "Hidden HTML",
  invisible_unicode: "Invisible text",
  instruction_line: "Instruction-shaped line",
  hidden_url: "Hidden URL",
  homoglyph: "Mixed-script word",
};

const PDF_CHECK_LABELS: Record<string, string> = {
  readable: "File opens",
  text_layer: "Text layer",
  page_count: "Page count",
  text_integrity: "Text integrity",
  ascii_dates: "ASCII dates",
  required_text: "Required text",
};

function useCopyFeedback(): { copied: string | null; copy: (text: string, label: string) => void } {
  const [copied, setCopied] = useState<string | null>(null);
  const timer = useRef<ReturnType<typeof setTimeout> | null>(null);
  useEffect(() => () => { if (timer.current) clearTimeout(timer.current); }, []);
  const copy = useCallback((text: string, label: string) => {
    if (typeof navigator === "undefined" || !navigator.clipboard) return;
    navigator.clipboard.writeText(text).then(
      () => {
        setCopied(label);
        if (timer.current) clearTimeout(timer.current);
        timer.current = setTimeout(() => setCopied(null), 2000);
      },
      () => {
        // clipboard may be blocked in some embedded contexts
      },
    );
  }, []);
  return { copied, copy };
}

function SheetFallback({ label }: { label: string }) {
  return (
    <div role="status" aria-busy="true" className="py-6 text-[13px] text-ink-3">
      {label}
    </div>
  );
}

export const ResultsDashboard: React.FC<ResultsDashboardProps> = ({
  result,
  originalResume,
  onConfirmGapNote,
  isRerunning,
  maxNotesChars = 4000,
  roleTitle,
  initialStage,
  onStageUpdated,
}) => {
  const sessionKey = result.session || "__default__";
  const [confirmingGapState, setConfirmingGapState] = useState<{
    session: string;
    gap: string;
    note: string;
    confirmed: boolean;
  } | null>(null);
  const [activeTab, setActiveTab] = useState<TabId>(() => readTabFromHash() ?? "resume");
  const [artifactUrls, setArtifactUrls] = useState<Record<string, string>>({});
  const [useAuthFetch, setUseAuthFetch] = useState(false);
  const [downloadErrorState, setDownloadErrorState] = useState<{
    session: string;
    message: string;
  } | null>(null);
  const [showAllGapPotentialsBySession, setShowAllGapPotentialsBySession] = useState<
    Record<string, boolean>
  >({});
  const [fitLimitBySession, setFitLimitBySession] = useState<Record<string, number>>({});
  const [impactLimitBySession, setImpactLimitBySession] = useState<Record<string, number>>({});
  const [sourceLimitBySession, setSourceLimitBySession] = useState<Record<string, number>>({});
  const [diffOpenBySession, setDiffOpenBySession] = useState<Record<string, boolean>>({});
  const [craftOpenBySession, setCraftOpenBySession] = useState<Record<string, boolean>>({});
  const [requirementOpenBySession, setRequirementOpenBySession] = useState<Record<string, boolean>>(
    {},
  );

  const confirmingGap =
    confirmingGapState?.session === sessionKey ? confirmingGapState.gap : null;
  const gapNoteInput =
    confirmingGapState?.session === sessionKey ? confirmingGapState.note : "";
  const gapNoteConfirmed =
    confirmingGapState?.session === sessionKey ? confirmingGapState.confirmed : false;
  const downloadError =
    downloadErrorState?.session === sessionKey ? downloadErrorState.message : null;
  const showAllGapPotentials = Boolean(showAllGapPotentialsBySession[sessionKey]);
  const fitLimit = fitLimitBySession[sessionKey] ?? LIST_PAGE_SIZE;
  const impactLimit = impactLimitBySession[sessionKey] ?? LIST_PAGE_SIZE;
  const sourceLimit = sourceLimitBySession[sessionKey] ?? LIST_PAGE_SIZE;
  const diffOpen = Boolean(diffOpenBySession[sessionKey]);
  const craftOpen = Boolean(craftOpenBySession[sessionKey]);

  const [stageByAppId, setStageByAppId] = useState<Record<number, ChapterStage>>({});
  const [updatingStageAppId, setUpdatingStageAppId] = useState<number | null>(null);
  const [stageError, setStageError] = useState<{ appId: number; message: string } | null>(null);

  const { copied, copy } = useCopyFeedback();

  const fitRows = (result.requirement_matches ?? []) as RequirementMatch[];
  const impactRows = (result.bullet_impact ?? []) as BulletImpactRow[];
  const sourceRows = (result.bullet_sources ?? []) as BulletSourceRow[];
  const pdfChecks = (result.pdf_checks ?? []) as PdfCheck[];
  const trimSuggestions = (result.trim_suggestions ?? []) as TrimSuggestion[];
  const proseGuardHits = (result.prose_guard_hits ?? []) as ProseGuardHit[];
  const craftHints = (result.craft_hints ?? []) as CraftHint[];
  const vaultSources = result.vault_sources ?? [];
  const unfilledGaps = result.unfilled_gaps ?? [];
  const taskUsage = result.task_usage ?? {};
  const usageRows = Object.entries(taskUsage);
  const usageTotals = usageRows.length
    ? usageRows.reduce(
      (acc, [, s]) => ({
        prompt_tokens: acc.prompt_tokens + s.prompt_tokens,
        completion_tokens: acc.completion_tokens + s.completion_tokens,
        total_tokens: acc.total_tokens + s.total_tokens,
        llm_calls: acc.llm_calls + s.llm_calls,
      }),
      { prompt_tokens: 0, completion_tokens: 0, total_tokens: 0, llm_calls: 0 },
    )
    : null;

  const postingFindings = (result.posting_integrity?.flags ??
    result.job_posting_findings ??
    []) as PostingFinding[];
  const postingFlagged =
    result.posting_integrity?.verdict === "flagged" ||
    (!result.posting_integrity && postingFindings.length > 0);
  const integrityIssueCount =
    (result.removals ?? []).length +
    (result.declined_requests ?? []).length +
    (result.unevidenced_metrics ?? []).length +
    (result.cover_letter_metrics ?? []).length +
    (result.cover_letter_unevidenced_tools ?? []).length +
    postingFindings.length +
    (result.prompt_prevention_failures ?? []).length +
    proseGuardHits.length +
    pdfChecks.filter((c) => !c.ok).length;

  const hasImpact = impactRows.length > 0;
  const hasSources = sourceRows.length > 0;
  const hasUsage = usageRows.length > 0;

  useEffect(() => {
    let isMounted = true;
    async function loadUrls() {
      const [map, authed] = await Promise.all([
        (async () => {
          const out: Record<string, string> = {};
          for (const art of result.artifacts) {
            out[art.url] = await resolveArtifactUrl(art.url);
          }
          return out;
        })(),
        hasBasicAuth(),
      ]);
      if (isMounted) {
        setArtifactUrls(map);
        setUseAuthFetch(authed);
      }
    }
    void loadUrls();
    return () => {
      isMounted = false;
    };
  }, [result]);

  useEffect(() => {
    if (isExtension()) return;
    const syncFromHash = () => {
      const hashTab = readTabFromHash();
      if (hashTab) {
        setActiveTab(hashTab);
      } else if (!window.location.hash) {
        setActiveTab("resume");
      }
    };
    window.addEventListener("hashchange", syncFromHash);
    window.addEventListener("popstate", syncFromHash);
    return () => {
      window.removeEventListener("hashchange", syncFromHash);
      window.removeEventListener("popstate", syncFromHash);
    };
  }, []);

  const selectTab = useCallback((nextId: TabId) => {
    setActiveTab(nextId);
    if (!isExtension() && typeof window !== "undefined") {
      const url = new URL(window.location.href);
      url.hash = nextId === "resume" ? "" : `tab=${nextId}`;
      window.history.pushState(null, "", url.toString());
    }
  }, []);

  const previewArtifact = result.artifacts.find((a) => a.kind === "resume-html");
  const previewUrl = previewArtifact
    ? (artifactUrls[previewArtifact.url] || fallbackArtifactHref(previewArtifact.url))
    : null;

  const artifactByKind = useMemo(() => {
    const map = new Map<Artifact["kind"], Artifact>();
    for (const art of result.artifacts) {
      if (!map.has(art.kind)) {
        map.set(art.kind, art);
      }
    }
    return map;
  }, [result.artifacts]);

  const coverPdfArtifact = artifactByKind.get("cover-pdf") ?? null;

  const handleAuthDownload = async (
    e: React.MouseEvent<HTMLAnchorElement>,
    href: string,
    filename: string,
  ) => {
    if (!useAuthFetch) return;
    e.preventDefault();
    setDownloadErrorState(null);
    try {
      const { blobUrl, revoke } = await fetchProtectedBlobUrl(href);
      triggerDownload(blobUrl, filename);
      setTimeout(revoke, 1000);
    } catch (err) {
      setDownloadErrorState({
        session: sessionKey,
        message: err instanceof Error ? err.message : "Failed to download file.",
      });
    }
  };

  const appId =
    typeof result.application_id === "number" && result.application_id > 0
      ? result.application_id
      : null;
  const currentStage: ChapterStage =
    appId !== null
      ? (stageByAppId[appId] ?? initialStage ?? "tailored")
      : (initialStage ?? "tailored");

  const handleStageSelect = async (nextStage: ChapterStage) => {
    if (appId === null || nextStage === currentStage || updatingStageAppId === appId) {
      return;
    }
    const hadOverride = Object.prototype.hasOwnProperty.call(stageByAppId, appId);
    const previousOverride = stageByAppId[appId];

    setStageError(null);
    setUpdatingStageAppId(appId);
    setStageByAppId((prev) => ({ ...prev, [appId]: nextStage }));

    try {
      await updateApplication(appId, { status: nextStage });
      onStageUpdated?.(nextStage);
    } catch (err) {
      setStageByAppId((prev) => {
        const next = { ...prev };
        if (hadOverride && previousOverride !== undefined) {
          next[appId] = previousOverride;
        } else {
          delete next[appId];
        }
        return next;
      });
      setStageError({
        appId,
        message: err instanceof Error ? err.message : "Could not update chapter stage.",
      });
    } finally {
      setUpdatingStageAppId((cur) => (cur === appId ? null : cur));
    }
  };

  const canDiff = Boolean(originalResume && originalResume.trim().length > 40);
  const resolvedRoleTitle = useMemo(
    () => extractRoleTitle(result, roleTitle),
    [result, roleTitle],
  );
  const safeAtsPct = clampPercent(result.ats_percentage);
  const effectiveRequirementOpen =
    requirementOpenBySession[sessionKey] ?? unfilledGaps.length > 0;

  const fitCounts = fitRows.length
    ? [
      fitRows.filter((r) => r.status === "covered").length,
      fitRows.filter((r) => r.status === "partial").length,
      fitRows.filter((r) => r.status === "gap").length,
    ]
    : null;
  const fitCopy = fitRows.length
    ? `Requirement fit (${fitCounts![0]}/${fitRows.length} fully covered):\n` +
      fitRows.map((r) => `[${r.status.toUpperCase()}] ${r.requirement}: ${r.reason}`).join("\n")
    : "";

  const impactCounts = impactRows.length
    ? [
      impactRows.filter((r) => r.grade === "high").length,
      impactRows.filter((r) => r.grade === "medium").length,
      impactRows.filter((r) => r.grade === "low").length,
    ]
    : null;
  const impactCopy = impactRows.length
    ? `Bullet impact (${impactCounts![0]} high / ${impactCounts![1]} medium / ${impactCounts![2]} low of ${impactRows.length} bullets):\n` +
      impactRows.map((r) => `[${r.grade.toUpperCase()}] ${r.bullet}: ${r.reason}`).join("\n")
    : "";

  const sourceCounts = sourceRows.length
    ? [
      sourceRows.filter((r) => r.status === "unchanged").length,
      sourceRows.filter((r) => r.status === "reworded").length,
      sourceRows.filter((r) => r.status === "new").length,
      sourceRows.filter((r) => r.status === "dropped").length,
    ]
    : null;
  const sourceCopy = sourceRows.length
    ? `Bullet sources (${sourceCounts![0]} unchanged / ${sourceCounts![1]} reworded / ${sourceCounts![2]} new / ${sourceCounts![3]} dropped):\n` +
      sourceRows.map((r) =>
        r.status === "dropped"
          ? `[DROPPED] ${r.source}: ${r.reason}`
          : `[${r.status.toUpperCase()}] ${r.bullet}${r.source ? ` (from: ${r.source})` : ""}${r.dropped.length ? ` (dropped: ${r.dropped.join(", ")})` : ""}: ${r.reason}`,
      ).join("\n")
    : "";

  const usageCopy = usageRows.length
    ? `Per-task token usage (${usageTotals!.llm_calls} LLM calls, ${usageTotals!.total_tokens} tokens):\n` +
      usageRows.map(([task, s]) =>
        `${task}: ${s.llm_calls} ${s.llm_calls === 1 ? "call" : "calls"}, ${s.prompt_tokens} in / ${s.completion_tokens} out`,
      ).join("\n")
    : "";

  const renderCopyButton = (label: string, text: string, buttonText = "Copy") => (
    <button
      type="button"
      onClick={() => copy(text, label)}
      className="btn btn-secondary btn-sm min-h-8"
    >
      {copied === label ? (
        <>
          <Check weight="bold" className="w-3.5 h-3.5 text-ok" aria-hidden="true" />
          <span className="text-ok">Copied</span>
        </>
      ) : (
        <>
          <Copy weight="regular" className="w-3.5 h-3.5" aria-hidden="true" />
          <span>{buttonText}</span>
        </>
      )}
    </button>
  );

  const downloadableArtifacts = DOWNLOAD_ORDER.flatMap((spec) => {
    const art = artifactByKind.get(spec.kind);
    return art ? [{ spec, art }] : [];
  });

  return (
    <section className="space-y-5 mb-10" aria-label="Application results">
      {/* 1. Calm Readiness Header */}
      <header className="space-y-4">
        <div className="space-y-1.5">
          <h1 className="canto-h1 [overflow-wrap:anywhere]">{resolvedRoleTitle}</h1>
          <div className="flex flex-wrap items-center gap-x-3 gap-y-1 text-[13px] text-ink-2">
            <span className="inline-flex items-center gap-1.5">
              <ShieldCheck weight="regular" className="w-4 h-4 text-ok shrink-0" aria-hidden="true" />
              <span className="tabular-nums">
                {vaultSources.length > 0
                  ? `Grounded in your experience · ${plural(vaultSources.length, "story", "stories")} from Vault`
                  : "Grounded in your original resume"}
              </span>
            </span>
            {unfilledGaps.length > 0 && (
              <button
                type="button"
                onClick={() => {
                  setRequirementOpenBySession((prev) => ({ ...prev, [sessionKey]: true }));
                  selectTab("fit");
                }}
                className="min-h-7 inline-flex items-center py-0.5 text-[13px] font-medium text-accent underline underline-offset-2 [@media(hover:hover)_and_(pointer:fine)]:hover:text-accent-strong cursor-pointer tabular-nums"
              >
                Review {plural(unfilledGaps.length, "gap")} in Fit &amp; details
              </button>
            )}
          </div>
        </div>

        {appId !== null && (
          <div className="space-y-1.5">
            <div
              role="group"
              aria-label="Chapter stage"
              aria-busy={updatingStageAppId === appId}
              className="flex flex-wrap items-center gap-1.5"
            >
              <span className="text-[13px] font-medium text-ink-3 mr-1">Stage</span>
              {CHAPTER_STAGES.map((stageItem) => {
                const isSelected = currentStage === stageItem.id;
                const activeTone = MILESTONE_STAGES.has(stageItem.id)
                  ? "bg-gold-tint border-gold-mark/40 text-gold font-semibold"
                  : "bg-accent-tint border-accent/35 text-accent font-semibold";
                return (
                  <button
                    key={stageItem.id}
                    type="button"
                    aria-pressed={isSelected}
                    disabled={updatingStageAppId === appId}
                    onClick={() => void handleStageSelect(stageItem.id)}
                    className={`min-h-8 px-2.5 sm:px-3 py-1 rounded-full border text-[12.5px] sm:text-[13px] cursor-pointer press-scale transition-[background-color,border-color,color,transform] duration-[260ms] ease-[var(--ease-out)] motion-reduce:transition-none disabled:opacity-60 disabled:cursor-not-allowed ${
                      isSelected
                        ? activeTone
                        : "bg-raised border-line text-ink-2 [@media(hover:hover)_and_(pointer:fine)]:hover:text-ink [@media(hover:hover)_and_(pointer:fine)]:hover:bg-raised-hover"
                    }`}
                  >
                    {stageItem.label}
                  </button>
                );
              })}
            </div>
            {stageError?.appId === appId && <InlineAlert message={stageError.message} />}
          </div>
        )}

        {/* Download bar */}
        <div className="space-y-2" aria-label="Downloads">
          {downloadableArtifacts.length === 0 ? (
            <p className="px-3.5 py-2.5 rounded-md2 bg-warn-tint border border-warn/25 text-[13px] text-warn" role="status">
              No downloadable files came back with this run. The tabs below hold everything that was generated.
            </p>
          ) : (
            <div className="flex flex-wrap items-center gap-1.5">
              {downloadableArtifacts.map(({ spec, art }) => {
                const Icon = spec.icon;
                const href = artifactUrls[art.url] || fallbackArtifactHref(art.url);
                return (
                  <a
                    key={art.url}
                    href={href}
                    download={art.filename}
                    title={art.filename}
                    onClick={(e) => void handleAuthDownload(e, href, art.filename)}
                    className={`btn text-center leading-tight whitespace-nowrap justify-center min-w-0 max-w-full ${
                      spec.primary
                        ? "btn-primary min-h-10 px-3.5 text-[13px]"
                        : "btn-secondary min-h-9 px-2.5 text-[12.5px]"
                    }`}
                  >
                    <Icon weight={spec.primary ? "bold" : "regular"} className="w-4 h-4 shrink-0" aria-hidden="true" />
                    <span className="truncate">{spec.label}</span>
                    {spec.primary && (
                      <DownloadSimple weight="regular" className="hidden sm:inline-block w-3.5 h-3.5 shrink-0 opacity-80" aria-hidden="true" />
                    )}
                  </a>
                );
              })}

              <Popover.Root>
                <Popover.Trigger
                  className="btn btn-ghost min-h-9 px-2.5 text-[12.5px] inline-flex items-center gap-1 shrink-0"
                  aria-label="Files and filenames"
                >
                  <span>Files</span>
                  <CaretDown weight="bold" className="w-3 h-3 shrink-0" aria-hidden="true" />
                </Popover.Trigger>
                <Popover.Portal>
                  <Popover.Positioner side="bottom" align="end" sideOffset={6} collisionPadding={8} className="z-[80]">
                    <CantoPopoverPopup className="p-1.5 min-w-[240px] max-w-[300px]">
                      <p className="px-2 py-1 text-2xs font-medium text-ink-3 border-b border-line mb-1">
                        Exported files
                      </p>
                      <ul className="space-y-0.5">
                        {downloadableArtifacts.map(({ spec, art }) => {
                          const Icon = spec.icon;
                          const href = artifactUrls[art.url] || fallbackArtifactHref(art.url);
                          return (
                            <li key={`pop-${art.url}`}>
                              <a
                                href={href}
                                download={art.filename}
                                title={art.filename}
                                onClick={(e) => void handleAuthDownload(e, href, art.filename)}
                                className="flex items-center gap-2 px-2 py-1.5 rounded-sm2 text-[12.5px] text-ink [@media(hover:hover)_and_(pointer:fine)]:hover:bg-raised-hover transition-colors motion-reduce:transition-none"
                              >
                                <Icon weight="regular" className="w-4 h-4 text-ink-3 shrink-0" aria-hidden="true" />
                                <span className="truncate max-w-[200px] flex-1 min-w-0">{art.filename}</span>
                                <DownloadSimple weight="regular" className="w-3.5 h-3.5 text-ink-3 shrink-0" aria-hidden="true" />
                              </a>
                            </li>
                          );
                        })}
                      </ul>
                    </CantoPopoverPopup>
                  </Popover.Positioner>
                </Popover.Portal>
              </Popover.Root>
            </div>
          )}
          {downloadError && <InlineAlert message={downloadError} />}
        </div>

        {result.page_target_expanded && (
          <div className="px-3.5 py-2.5 rounded-md2 bg-raised border border-line text-[13px] text-ink-2 flex items-start gap-2" role="status">
            <Lightbulb weight="regular" className="w-4 h-4 shrink-0 mt-0.5 text-accent" aria-hidden="true" />
            <span>Added content moved this to 2 pages.</span>
          </div>
        )}

        {result.page_overflow_warning && result.page_overflow_warning !== "Added content moved this to 2 pages." && (
          <div className="px-3.5 py-2.5 rounded-md2 bg-warn-tint border border-warn/25 text-[13px] text-warn" role="status">
            <div className="flex items-start gap-2">
              <Warning weight="bold" className="w-4 h-4 shrink-0 mt-0.5" aria-hidden="true" />
              <span>{sanitizeUiText(result.page_overflow_warning)}</span>
            </div>
            {trimSuggestions.length > 0 && (
              <>
                <p className="mt-2 pl-6 font-semibold">Safest cuts, cheapest first:</p>
                <ol className="mt-1 pl-9 space-y-1 list-decimal">
                  {trimSuggestions.map((s, i) => (
                    <li key={`trim-${i}`} className="leading-relaxed [overflow-wrap:anywhere]">
                      <span className="font-semibold">{s.section}</span>
                      {`: "${s.excerpt}" - ${sanitizeUiText(s.reason)}`}
                    </li>
                  ))}
                </ol>
              </>
            )}
          </div>
        )}
      </header>

      {/* 2. Connected 4-tab bar (Base UI Tabs: 2x2 on narrow side panels, underline row on sm+) */}
      <Tabs.Root value={activeTab} onValueChange={(nextVal) => selectTab(nextVal as TabId)}>
        <div className="sm:border-b sm:border-line mb-5">
          <Tabs.List
            activateOnFocus
            aria-label="Result sections"
            className="grid grid-cols-2 sm:flex sm:items-center gap-1"
          >
            {TABS.map((tab) => {
              const isSelected = activeTab === tab.id;
              const Icon = tab.icon;
              return (
                <Tabs.Tab
                  key={tab.id}
                  id={`tab-${tab.id}`}
                  value={tab.id}
                  className={`min-h-9 sm:min-h-10 px-2.5 sm:px-3.5 py-2 inline-flex items-center justify-center sm:justify-start gap-1.5 sm:gap-2 text-[13px] sm:text-[14px] whitespace-nowrap rounded-sm2 sm:rounded-none border sm:border-0 sm:border-b-2 transition-colors duration-[160ms] ease-[var(--ease-out)] motion-reduce:transition-none cursor-pointer shrink-0 ${
                    isSelected
                      ? "bg-accent-tint border-accent/35 sm:bg-transparent sm:border-accent text-accent font-semibold"
                      : "bg-raised border-line sm:bg-transparent sm:border-transparent text-ink-2 font-medium [@media(hover:hover)_and_(pointer:fine)]:hover:text-ink"
                  }`}
                >
                  <Icon weight={isSelected ? "bold" : "regular"} className="w-4 h-4 shrink-0" aria-hidden="true" />
                  <span>{tab.label}</span>
                </Tabs.Tab>
              );
            })}
          </Tabs.List>
        </div>

        {/* 3. Active Tab Panel */}
        <Tabs.Panel id="panel-resume" value="resume">
          <AuthorshipSheet
            key={result.session}
            result={result}
            resumeHtmlUrl={previewUrl}
            useAuthFetch={useAuthFetch}
            diffPanel={
              canDiff ? (
                <Suspense fallback={<SheetFallback label="Loading before and after comparison..." />}>
                  <LazyDiffView original={originalResume!} optimized={result.optimized_resume} />
                </Suspense>
              ) : null
            }
          />
        </Tabs.Panel>

        <Tabs.Panel id="panel-cover" value="cover">
          <article className="bg-surface border border-line rounded-lg2 p-5 sm:p-8">
            <div className="max-w-[65ch] mx-auto">
              <div className="flex flex-wrap items-center justify-between gap-3 pb-4 mb-6 border-b border-line">
                <p className="text-[13px] text-ink-3">Cover letter for this role</p>
                <div className="flex flex-wrap items-center gap-2">
                  {coverPdfArtifact && (() => {
                    const href = artifactUrls[coverPdfArtifact.url] || fallbackArtifactHref(coverPdfArtifact.url);
                    return (
                      <a
                        href={href}
                        download={coverPdfArtifact.filename}
                        onClick={(e) => void handleAuthDownload(e, href, coverPdfArtifact.filename)}
                        className="btn btn-secondary btn-sm min-h-8"
                      >
                        <FilePdf weight="regular" className="w-3.5 h-3.5" aria-hidden="true" />
                        <span>Download PDF</span>
                      </a>
                    );
                  })()}
                  {renderCopyButton("cover", result.cover_letter, "Copy letter")}
                </div>
              </div>
              <Suspense fallback={<SheetFallback label="Loading cover letter..." />}>
                <LazyMarkdown className="font-serif text-[15px] leading-[1.65] text-ink">
                  {result.cover_letter}
                </LazyMarkdown>
              </Suspense>
            </div>
          </article>
        </Tabs.Panel>

        <Tabs.Panel id="panel-interview" value="interview">
          <article className="bg-surface border border-line rounded-lg2 p-5 sm:p-8">
            <div className="max-w-[65ch] mx-auto">
              <div className="flex flex-wrap items-center justify-between gap-3 pb-4 mb-6 border-b border-line">
                <p className="text-[13px] text-ink-3">
                  Pitch, STAR stories, and likely interview questions
                </p>
                {renderCopyButton("interview", result.interview_questions, "Copy guide")}
              </div>
              <Suspense fallback={<SheetFallback label="Loading interview guide..." />}>
                <LazyMarkdown>{result.interview_questions}</LazyMarkdown>
              </Suspense>
            </div>
          </article>
        </Tabs.Panel>

        <Tabs.Panel id="panel-fit" value="fit">
          <div className="bg-surface border border-line rounded-lg2 px-5 sm:px-7 py-2 divide-y divide-line">
              {postingFlagged && (
                <div role="status" className="py-4">
                  <div className="p-3.5 rounded-md2 bg-warn-tint border border-warn/25 text-[13px] text-warn space-y-1.5">
                    <div className="flex items-start gap-2">
                      <ShieldWarning weight="bold" className="w-4 h-4 shrink-0 mt-0.5" aria-hidden="true" />
                      <p className="font-semibold leading-relaxed">
                        Job posting integrity check flagged{" "}
                        {result.posting_integrity?.summary || plural(postingFindings.length, "item")}
                      </p>
                    </div>
                    <p className="pl-6 text-ink-2 leading-relaxed">
                      Hidden or suspicious content was cleaned before analysis. Review the items in Integrity below before trusting unusual requirements.
                    </p>
                  </div>
                </div>
              )}

              {/* Section 1: ATS & score breakdown */}
              <Collapsible.Root defaultOpen className="py-4">
                <Collapsible.Trigger className="group w-full flex items-center justify-between gap-3 cursor-pointer select-none min-h-9 text-left">
                  <span className="inline-flex items-center gap-2 text-[15px] font-semibold text-ink">
                    <CaretRight
                      weight="bold"
                      aria-hidden="true"
                      className="w-3.5 h-3.5 text-ink-3 transition-transform duration-[180ms] ease-[var(--ease-out)] motion-reduce:transition-none group-aria-expanded:rotate-90"
                    />
                    <span>ATS &amp; score breakdown</span>
                  </span>
                  <span className="text-[13px] text-ink-3 tabular-nums">
                    {safeAtsPct === null ? "ATS unavailable" : `${safeAtsPct}% ATS match`}
                  </span>
                </Collapsible.Trigger>
                <CantoCollapsiblePanel>
                  <div className="pt-4 space-y-4">
                    <ScoreGauge
                      animateKey={sessionKey}
                      score={result.score}
                      scoreClass={result.score_class}
                      atsPercentage={result.ats_percentage}
                      llmQualityScore={result.llm_quality_score}
                      reviewFailed={result.review_failed}
                      scoreLabel={result.score_label}
                      weights={result.weights}
                    />
                    <div className="flex items-center justify-between gap-2 pt-2 border-t border-line">
                      <h2 className="text-[14px] font-semibold text-ink">Keyword coverage details</h2>
                      {renderCopyButton("ats", result.ats_result)}
                    </div>
                    <Suspense fallback={<SheetFallback label="Loading ATS report..." />}>
                      <LazyMarkdown>{result.ats_result}</LazyMarkdown>
                    </Suspense>
                  </div>
                </CantoCollapsiblePanel>
              </Collapsible.Root>

              {/* Section 2: Requirement fit & gaps */}
              <Collapsible.Root
                open={effectiveRequirementOpen}
                onOpenChange={(isOpen) =>
                  setRequirementOpenBySession((prev) => ({ ...prev, [sessionKey]: isOpen }))
                }
                className="py-4"
              >
                <Collapsible.Trigger className="group w-full flex flex-wrap items-center justify-between gap-3 cursor-pointer select-none min-h-9 text-left">
                  <span className="inline-flex items-center gap-2 text-[15px] font-semibold text-ink">
                    <CaretRight
                      weight="bold"
                      aria-hidden="true"
                      className="w-3.5 h-3.5 text-ink-3 transition-transform duration-[180ms] ease-[var(--ease-out)] motion-reduce:transition-none group-aria-expanded:rotate-90"
                    />
                    <span>Requirement fit &amp; gaps</span>
                  </span>
                  <span className="text-[13px] text-ink-3 tabular-nums">
                    {fitCounts
                      ? `${formatInt(fitCounts[0])}/${formatInt(fitRows.length)} covered`
                      : plural(unfilledGaps.length, "gap")}
                  </span>
                </Collapsible.Trigger>
                <CantoCollapsiblePanel>
                <div className="pt-4 space-y-3">
                  <div className="flex flex-wrap items-center justify-between gap-2">
                    <p className="text-[13px] text-ink-2 leading-relaxed max-w-[65ch]">
                      Each requirement the posting states, checked against your tailored resume.
                    </p>
                    {fitRows.length > 0 && renderCopyButton("fit", fitCopy)}
                  </div>

                  {(result.low_fit_warning ?? result.ats_percentage < 15) && (
                    <div role="status" className="p-3 rounded-md2 bg-danger-tint border border-danger/30 text-[13px] text-danger tabular-nums">
                      Low fit ({safeAtsPct ?? 0}% current ATS, below 15%). Potential score gains are hidden because this posting has minimal overlap with your resume. Add notes below only if you have this experience.
                    </div>
                  )}

                  {unfilledGaps.length > 0 && (() => {
                    const isLowFit = result.low_fit_warning ?? result.ats_percentage < 15;
                    const gapPotentials = result.gap_potentials ?? [];
                    const positiveGaps = gapPotentials.filter((gp) => gp.points > 0);
                    const visiblePositiveGaps = showAllGapPotentials ? positiveGaps : positiveGaps.slice(0, 4);
                    const potentialBySkill = new Map(gapPotentials.map((gp) => [gp.skill, gp]));
                    return (
                      <div className="p-3.5 rounded-md2 bg-inset border border-warn/30 space-y-2.5">
                        <div className="flex flex-wrap items-center justify-between gap-2">
                          <span className="text-[13px] font-semibold text-warn tabular-nums">
                            Needs your input ({formatInt(unfilledGaps.length)})
                          </span>
                          <div className="flex flex-wrap items-center gap-1.5 text-[13px] text-ink-2">
                            <span className="tabular-nums">Current ATS: {safeAtsPct ?? 0}%</span>
                            {!isLowFit && visiblePositiveGaps.map((gp, idx) => (
                              <span
                                key={`gp-${idx}`}
                                className="px-2 py-0.5 rounded-sm2 bg-warn-tint border border-warn/25 text-warn font-semibold tabular-nums [overflow-wrap:anywhere]"
                              >
                                {gp.display}
                              </span>
                            ))}
                            {!isLowFit && positiveGaps.length > 4 && (
                              <button
                                type="button"
                                onClick={() =>
                                  setShowAllGapPotentialsBySession((prev) => ({
                                    ...prev,
                                    [sessionKey]: !prev[sessionKey],
                                  }))
                                }
                                className="px-2 py-0.5 rounded-sm2 bg-surface border border-line text-[13px] text-ink-2 [@media(hover:hover)_and_(pointer:fine)]:hover:text-ink cursor-pointer"
                              >
                                {showAllGapPotentials ? "Show fewer" : `+${positiveGaps.length - 4} more`}
                              </button>
                            )}
                          </div>
                        </div>
                        <p className="text-[13px] text-ink-2">
                          Left out because these were absent from your resume and notes. Confirm and add context only if you have this experience:
                        </p>
                        <ul className="space-y-2">
                          {unfilledGaps.map((gap, gi) => {
                            const gp = potentialBySkill.get(gap);
                            const isConfirming = confirmingGap === gap;
                            return (
                              <li
                                key={`ug-${gi}`}
                                className={`flex flex-col gap-1.5 text-[13px]${
                                  isConfirming
                                    ? " border-l-2 border-accent pl-3 py-1.5 bg-accent-tint/35 rounded-r-sm2"
                                    : ""
                                }`}
                              >
                                <div className="flex items-center justify-between gap-2 flex-wrap">
                                  <div className="flex items-center gap-2 flex-wrap min-w-0">
                                    <span className="font-medium text-ink [overflow-wrap:anywhere]">{gap}</span>
                                    {!isLowFit && gp && gp.points > 0 && (
                                      <span className="px-2 py-0.5 rounded-sm2 bg-surface border border-line text-ink-2 tabular-nums [overflow-wrap:anywhere]">
                                        {gp.display}
                                      </span>
                                    )}
                                  </div>
                                  {onConfirmGapNote && (
                                    <button
                                      type="button"
                                      disabled={isRerunning}
                                      onClick={() => {
                                        setConfirmingGapState(
                                          confirmingGap === gap
                                            ? null
                                            : {
                                                session: sessionKey,
                                                gap,
                                                note: "",
                                                confirmed: false,
                                              },
                                        );
                                      }}
                                      className="btn btn-secondary btn-sm shrink-0"
                                    >
                                      I have this experience, add a note
                                    </button>
                                  )}
                                </div>
                                {confirmingGap === gap && onConfirmGapNote && (
                                  <div className="mt-1 space-y-2">
                                    <div className="flex flex-wrap items-center gap-2">
                                      <input
                                        value={gapNoteInput}
                                        maxLength={maxNotesChars}
                                        onChange={(e) => {
                                          const nextNote = e.target.value;
                                          setConfirmingGapState((prev) =>
                                            prev && prev.session === sessionKey && prev.gap === gap
                                              ? { ...prev, note: nextNote }
                                              : {
                                                  session: sessionKey,
                                                  gap,
                                                  note: nextNote,
                                                  confirmed: false,
                                                },
                                          );
                                        }}
                                        placeholder={`Where or how did you use ${gap}? (only if you have this experience)`}
                                        className="input input-sm flex-1 min-w-[160px]"
                                        aria-label={`Evidence note for ${gap}`}
                                      />
                                      <button
                                        type="button"
                                        disabled={isRerunning || !gapNoteInput.trim() || !gapNoteConfirmed}
                                        onClick={() => {
                                          const noteText = gapNoteInput.trim();
                                          if (!noteText || !gapNoteConfirmed) return;
                                          setConfirmingGapState(null);
                                          onConfirmGapNote(gap, noteText);
                                        }}
                                        className="btn btn-primary btn-sm shrink-0"
                                      >
                                        Add &amp; re-run
                                      </button>
                                    </div>
                                    <label className="flex items-start gap-2 text-[13px] text-warn font-medium cursor-pointer select-none pl-1">
                                      <input
                                        type="checkbox"
                                        className="mt-1 shrink-0 accent-[var(--accent)]"
                                        checked={gapNoteConfirmed}
                                        onChange={(e) => {
                                          const checked = e.target.checked;
                                          setConfirmingGapState((prev) =>
                                            prev && prev.session === sessionKey && prev.gap === gap
                                              ? { ...prev, confirmed: checked }
                                              : {
                                                  session: sessionKey,
                                                  gap,
                                                  note: "",
                                                  confirmed: checked,
                                                },
                                          );
                                        }}
                                        disabled={isRerunning}
                                      />
                                      <span className="min-w-0 [overflow-wrap:anywhere]">I confirm this is true ({gap})</span>
                                    </label>
                                  </div>
                                )}
                              </li>
                            );
                          })}
                        </ul>
                      </div>
                    );
                  })()}

                  {fitCounts && (
                    <div className="flex flex-wrap items-center gap-2">
                      <span className="px-2 py-0.5 rounded-sm2 bg-ok-tint border border-ok/25 text-[13px] text-ok font-semibold tabular-nums">
                        {formatInt(fitCounts[0])} covered
                      </span>
                      <span className="px-2 py-0.5 rounded-sm2 bg-warn-tint border border-warn/25 text-[13px] text-warn font-semibold tabular-nums">
                        {formatInt(fitCounts[1])} partial
                      </span>
                      <span className="px-2 py-0.5 rounded-sm2 bg-danger-tint border border-danger/25 text-[13px] text-danger font-semibold tabular-nums">
                        {formatInt(fitCounts[2])} gap
                      </span>
                    </div>
                  )}

                  {fitRows.length > 0 ? (
                    <ul className="divide-y divide-line border-t border-line">
                      {fitRows.slice(0, fitLimit).map((row, i) => (
                        <li key={`fit-${i}`} className="py-3">
                          <div className="flex items-start gap-2">
                            <span
                              aria-label={row.status}
                              className={`inline-flex items-center gap-1 px-2 py-0.5 rounded-sm2 border text-[13px] font-semibold shrink-0 ${
                                row.status === "covered"
                                  ? "bg-ok-tint border-ok/25 text-ok"
                                  : row.status === "partial"
                                    ? "bg-warn-tint border-warn/25 text-warn"
                                    : "bg-danger-tint border-danger/25 text-danger"
                              }`}
                            >
                              {row.status === "covered"
                                ? <Check weight="bold" className="w-3.5 h-3.5" aria-hidden="true" />
                                : row.status === "partial"
                                  ? <Prohibit weight="bold" className="w-3.5 h-3.5" aria-hidden="true" />
                                  : <X weight="bold" className="w-3.5 h-3.5" aria-hidden="true" />}
                              {row.status}
                            </span>
                            <span className="flex-1 min-w-0 text-[14px] text-ink leading-relaxed [overflow-wrap:anywhere]">
                              {row.requirement}
                            </span>
                          </div>
                          {row.reason && (
                            <p className="mt-1.5 text-[13px] text-ink-2 leading-relaxed [overflow-wrap:anywhere]">
                              {sanitizeUiText(row.reason)}
                            </p>
                          )}
                        </li>
                      ))}
                    </ul>
                  ) : (
                    <p className="text-[13px] text-ink-3">No per-requirement fit breakdown for this run.</p>
                  )}

                  {fitRows.length > fitLimit && (
                    <div className="flex flex-wrap items-center justify-between gap-2 pt-2 text-[13px] text-ink-3 tabular-nums">
                      <span>Showing {formatInt(Math.min(fitLimit, fitRows.length))} of {formatInt(fitRows.length)}</span>
                      <button
                        type="button"
                        onClick={() =>
                          setFitLimitBySession((prev) => ({
                            ...prev,
                            [sessionKey]: (prev[sessionKey] ?? LIST_PAGE_SIZE) + LIST_PAGE_SIZE,
                          }))
                        }
                        className="btn btn-secondary btn-sm"
                      >
                        Show {Math.min(LIST_PAGE_SIZE, fitRows.length - fitLimit)} more
                      </button>
                    </div>
                  )}
                </div>
                </CantoCollapsiblePanel>
              </Collapsible.Root>

              {/* Section 3: Before & after comparison */}
              {canDiff && (
                <Collapsible.Root
                  open={diffOpen}
                  onOpenChange={(isOpen) =>
                    setDiffOpenBySession((prev) => ({ ...prev, [sessionKey]: isOpen }))
                  }
                  className="py-4"
                >
                  <Collapsible.Trigger className="group w-full flex items-center justify-between gap-3 cursor-pointer select-none min-h-9 text-left">
                    <span className="inline-flex items-center gap-2 text-[15px] font-semibold text-ink">
                      <CaretRight
                        weight="bold"
                        aria-hidden="true"
                        className="w-3.5 h-3.5 text-ink-3 transition-transform duration-[180ms] ease-[var(--ease-out)] motion-reduce:transition-none group-aria-expanded:rotate-90"
                      />
                      <span>Before &amp; after comparison</span>
                    </span>
                    <span className="inline-flex items-center gap-1.5 text-[13px] text-ink-3">
                      <ArrowsLeftRight weight="regular" className="w-3.5 h-3.5" aria-hidden="true" />
                      <span>Line diff</span>
                    </span>
                  </Collapsible.Trigger>
                  <CantoCollapsiblePanel>
                    <div className="pt-4">
                      <Suspense fallback={<SheetFallback label="Loading before and after comparison..." />}>
                        <LazyDiffView original={originalResume!} optimized={result.optimized_resume} />
                      </Suspense>
                    </div>
                  </CantoCollapsiblePanel>
                </Collapsible.Root>
              )}

              {/* Section 4: Bullet impact & sources */}
              {(hasImpact || hasSources) && (
                <Collapsible.Root className="py-4">
                  <Collapsible.Trigger className="group w-full flex flex-wrap items-center justify-between gap-3 cursor-pointer select-none min-h-9 text-left">
                    <span className="inline-flex items-center gap-2 text-[15px] font-semibold text-ink">
                      <CaretRight
                        weight="bold"
                        aria-hidden="true"
                        className="w-3.5 h-3.5 text-ink-3 transition-transform duration-[180ms] ease-[var(--ease-out)] motion-reduce:transition-none group-aria-expanded:rotate-90"
                      />
                      <span>Bullet impact &amp; sources</span>
                    </span>
                    <span className="text-[13px] text-ink-3 tabular-nums">
                      {impactCounts
                        ? `${formatInt(impactCounts[0])} high impact · ${formatInt(impactRows.length)} audited`
                        : `${formatInt(sourceRows.length)} bullets traced`}
                    </span>
                  </Collapsible.Trigger>
                  <CantoCollapsiblePanel>
                  <div className="pt-4 space-y-6">
                    {hasImpact && (
                      <div className="space-y-3">
                        <div className="flex flex-wrap items-center justify-between gap-2">
                          <h2 className="text-[14px] font-semibold text-ink">Bullet impact</h2>
                          {renderCopyButton("impact", impactCopy)}
                        </div>
                        {impactCounts && (
                          <div className="flex flex-wrap items-center gap-2">
                            <span className="px-2 py-0.5 rounded-sm2 bg-ok-tint border border-ok/25 text-[13px] text-ok font-semibold tabular-nums">
                              {formatInt(impactCounts[0])} high
                            </span>
                            <span className="px-2 py-0.5 rounded-sm2 bg-warn-tint border border-warn/25 text-[13px] text-warn font-semibold tabular-nums">
                              {formatInt(impactCounts[1])} medium
                            </span>
                            <span className="px-2 py-0.5 rounded-sm2 bg-danger-tint border border-danger/25 text-[13px] text-danger font-semibold tabular-nums">
                              {formatInt(impactCounts[2])} low
                            </span>
                          </div>
                        )}
                        <ul className="divide-y divide-line border-t border-line">
                          {impactRows.slice(0, impactLimit).map((row, i) => (
                            <li key={`impact-${i}`} className="py-3">
                              <div className="flex items-start gap-2">
                                <span
                                  aria-label={row.grade}
                                  className={`inline-flex items-center gap-1 px-2 py-0.5 rounded-sm2 border text-[13px] font-semibold shrink-0 ${
                                    row.grade === "high"
                                      ? "bg-ok-tint border-ok/25 text-ok"
                                      : row.grade === "medium"
                                        ? "bg-warn-tint border-warn/25 text-warn"
                                        : "bg-danger-tint border-danger/25 text-danger"
                                  }`}
                                >
                                  {row.grade === "high"
                                    ? <Check weight="bold" className="w-3.5 h-3.5" aria-hidden="true" />
                                    : row.grade === "medium"
                                      ? <Warning weight="bold" className="w-3.5 h-3.5" aria-hidden="true" />
                                      : <X weight="bold" className="w-3.5 h-3.5" aria-hidden="true" />}
                                  {row.grade}
                                </span>
                                <span className="flex-1 min-w-0 text-[14px] text-ink leading-relaxed [overflow-wrap:anywhere]">
                                  {row.bullet}
                                </span>
                              </div>
                              {row.metrics.length > 0 && (
                                <div className="flex flex-wrap gap-1.5 mt-1.5">
                                  {row.metrics.map((metric, j) => (
                                    <span
                                      key={`impact-${i}-m-${j}`}
                                      className="px-2 py-0.5 rounded-sm2 bg-inset border border-line text-[13px] text-ink-2 tabular-nums [overflow-wrap:anywhere]"
                                    >
                                      {metric}
                                    </span>
                                  ))}
                                </div>
                              )}
                              {row.reason && (
                                <p className="mt-1.5 text-[13px] text-ink-2 leading-relaxed [overflow-wrap:anywhere]">
                                  {sanitizeUiText(row.reason)}
                                </p>
                              )}
                            </li>
                          ))}
                        </ul>
                        {impactRows.length > impactLimit && (
                          <div className="flex flex-wrap items-center justify-between gap-2 pt-2 text-[13px] text-ink-3 tabular-nums">
                            <span>Showing {formatInt(Math.min(impactLimit, impactRows.length))} of {formatInt(impactRows.length)}</span>
                            <button
                              type="button"
                              onClick={() =>
                                setImpactLimitBySession((prev) => ({
                                  ...prev,
                                  [sessionKey]:
                                    (prev[sessionKey] ?? LIST_PAGE_SIZE) + LIST_PAGE_SIZE,
                                }))
                              }
                              className="btn btn-secondary btn-sm"
                            >
                              Show {Math.min(LIST_PAGE_SIZE, impactRows.length - impactLimit)} more
                            </button>
                          </div>
                        )}
                      </div>
                    )}

                    {hasSources && (
                      <div className={hasImpact ? "pt-4 border-t border-line space-y-3" : "space-y-3"}>
                        <div className="flex flex-wrap items-center justify-between gap-2">
                          <h2 className="text-[14px] font-semibold text-ink">Bullet sources</h2>
                          {renderCopyButton("sources", sourceCopy)}
                        </div>
                        {sourceCounts && (
                          <div className="flex flex-wrap items-center gap-2">
                            <span className="px-2 py-0.5 rounded-sm2 bg-ok-tint border border-ok/25 text-[13px] text-ok font-semibold tabular-nums">
                              {formatInt(sourceCounts[0])} unchanged
                            </span>
                            <span className="px-2 py-0.5 rounded-sm2 bg-warn-tint border border-warn/25 text-[13px] text-warn font-semibold tabular-nums">
                              {formatInt(sourceCounts[1])} reworded
                            </span>
                            <span className="px-2 py-0.5 rounded-sm2 bg-inset border border-line text-[13px] text-ink-2 font-semibold tabular-nums">
                              {formatInt(sourceCounts[2])} new
                            </span>
                            <span className="px-2 py-0.5 rounded-sm2 bg-danger-tint border border-danger/25 text-[13px] text-danger font-semibold tabular-nums">
                              {formatInt(sourceCounts[3])} dropped
                            </span>
                          </div>
                        )}
                        <ul className="divide-y divide-line border-t border-line">
                          {sourceRows.slice(0, sourceLimit).map((row, i) => (
                            <li key={`source-${i}`} className="py-3">
                              <div className="flex items-start gap-2">
                                <span
                                  aria-label={row.status}
                                  className={`inline-flex items-center gap-1 px-2 py-0.5 rounded-sm2 border text-[13px] font-semibold shrink-0 ${
                                    row.status === "unchanged"
                                      ? "bg-ok-tint border-ok/25 text-ok"
                                      : row.status === "reworded"
                                        ? "bg-warn-tint border-warn/25 text-warn"
                                        : row.status === "new"
                                          ? "bg-inset border-line text-ink-2"
                                          : "bg-danger-tint border-danger/25 text-danger"
                                  }`}
                                >
                                  {row.status === "unchanged"
                                    ? <Check weight="bold" className="w-3.5 h-3.5" aria-hidden="true" />
                                    : row.status === "new"
                                      ? <Lightbulb weight="bold" className="w-3.5 h-3.5" aria-hidden="true" />
                                      : <Warning weight="bold" className="w-3.5 h-3.5" aria-hidden="true" />}
                                  {row.status}
                                </span>
                                <span className="flex-1 min-w-0 text-[14px] text-ink leading-relaxed [overflow-wrap:anywhere]">
                                  {row.status === "dropped"
                                    ? <span className="text-ink-3 italic">Removed from the tailored resume</span>
                                    : row.bullet}
                                </span>
                              </div>
                              {row.source && (
                                <p className="mt-1.5 text-[13px] text-ink-3 leading-relaxed [overflow-wrap:anywhere]">
                                  <span className="font-medium text-ink-2">Original:</span> {row.source}
                                  {row.similarity > 0 && row.status === "reworded" && (
                                    <span className="ml-1.5 tabular-nums">
                                      ({Math.round(row.similarity * 100)}% overlap)
                                    </span>
                                  )}
                                </p>
                              )}
                              {(row.metrics.length > 0 || row.dropped.length > 0) && (
                                <div className="flex flex-wrap gap-1.5 mt-1.5">
                                  {row.metrics.map((metric, j) => (
                                    <span
                                      key={`source-${i}-m-${j}`}
                                      className="px-2 py-0.5 rounded-sm2 bg-inset border border-line text-[13px] text-ink-2 tabular-nums [overflow-wrap:anywhere]"
                                    >
                                      {metric}
                                    </span>
                                  ))}
                                  {row.dropped.map((metric, j) => (
                                    <span
                                      key={`source-${i}-d-${j}`}
                                      className="px-2 py-0.5 rounded-sm2 bg-danger-tint border border-danger/25 text-[13px] text-danger line-through tabular-nums [overflow-wrap:anywhere]"
                                    >
                                      {metric}
                                    </span>
                                  ))}
                                </div>
                              )}
                              {row.reason && (
                                <p className="mt-1.5 text-[13px] text-ink-2 leading-relaxed [overflow-wrap:anywhere]">
                                  {sanitizeUiText(row.reason)}
                                </p>
                              )}
                            </li>
                          ))}
                        </ul>
                        {sourceRows.length > sourceLimit && (
                          <div className="flex flex-wrap items-center justify-between gap-2 pt-2 text-[13px] text-ink-3 tabular-nums">
                            <span>Showing {formatInt(Math.min(sourceLimit, sourceRows.length))} of {formatInt(sourceRows.length)}</span>
                            <button
                              type="button"
                              onClick={() =>
                                setSourceLimitBySession((prev) => ({
                                  ...prev,
                                  [sessionKey]:
                                    (prev[sessionKey] ?? LIST_PAGE_SIZE) + LIST_PAGE_SIZE,
                                }))
                              }
                              className="btn btn-secondary btn-sm"
                            >
                              Show {Math.min(LIST_PAGE_SIZE, sourceRows.length - sourceLimit)} more
                            </button>
                          </div>
                        )}
                      </div>
                    )}
                  </div>
                  </CantoCollapsiblePanel>
                </Collapsible.Root>
              )}

              {/* Section 5: Integrity, prose checks & PDF checks */}
              <Collapsible.Root defaultOpen={postingFlagged} className="py-4">
                <Collapsible.Trigger className="group w-full flex flex-wrap items-center justify-between gap-3 cursor-pointer select-none min-h-9 text-left">
                  <span className="inline-flex items-center gap-2 text-[15px] font-semibold text-ink">
                    <CaretRight
                      weight="bold"
                      aria-hidden="true"
                      className="w-3.5 h-3.5 text-ink-3 transition-transform duration-[180ms] ease-[var(--ease-out)] motion-reduce:transition-none group-aria-expanded:rotate-90"
                    />
                    <span>Integrity, prose checks &amp; PDF checks</span>
                  </span>
                  <span className={`inline-flex items-center gap-1.5 text-[13px] tabular-nums ${integrityIssueCount > 0 ? "text-warn font-medium" : "text-ok"}`}>
                    {integrityIssueCount > 0 ? (
                      <>
                        <ShieldWarning weight="bold" className="w-3.5 h-3.5" aria-hidden="true" />
                        <span>{plural(integrityIssueCount, "item")} to review</span>
                      </>
                    ) : (
                      <>
                        <Check weight="bold" className="w-3.5 h-3.5" aria-hidden="true" />
                        <span>All checks clear</span>
                      </>
                    )}
                  </span>
                </Collapsible.Trigger>
                <CantoCollapsiblePanel>
                <div className="pt-4 space-y-4">
                  <p className="text-[13px] text-ink-2 leading-relaxed max-w-[65ch]">
                    Automated verification against your original resume, confirmed notes, prose rules, and generated PDF files.
                  </p>

                  {integrityIssueCount === 0 && pdfChecks.length === 0 && (
                    <p className="text-[13px] text-ok">No discrepancies or prohibited wording remained after automated checks.</p>
                  )}

                  {proseGuardHits.length > 0 && (
                    <div className="space-y-1.5">
                      <h2 className="text-[14px] font-semibold text-ink">Prose guard findings</h2>
                      <p className="text-[13px] text-ink-2">
                        Phrases or punctuation flagged by the automated style check:
                      </p>
                      <ul className="space-y-1">
                        {proseGuardHits.map((hit, i) => (
                          <li key={`pg-${i}`} className="text-[13px] text-warn [overflow-wrap:anywhere]">
                            <span className="font-semibold">{hit.stage}:</span> {(hit.terms ?? []).join(", ")}
                          </li>
                        ))}
                      </ul>
                    </div>
                  )}

                  {postingFindings.length > 0 && (
                    <div className="space-y-1.5">
                      <h2 className="text-[14px] font-semibold text-ink">Job posting findings</h2>
                      <p className="text-[13px] text-ink-2">
                        Hidden or suspicious content cleaned or flagged before analysis:
                      </p>
                      <ul className="list-disc pl-5 space-y-1">
                        {postingFindings.map((finding, i) => (
                          <li key={`pf-${i}`} className="text-[13px] text-warn leading-relaxed [overflow-wrap:anywhere]">
                            <span className="font-semibold">{POSTING_KIND_LABELS[finding.kind] ?? finding.kind}</span>
                            {": "}{sanitizeUiText(finding.detail)}
                            {finding.excerpt ? ` - "${finding.excerpt}"` : ""}
                          </li>
                        ))}
                      </ul>
                    </div>
                  )}

                  {pdfChecks.length > 0 && (
                    <div className="space-y-1.5">
                      <h2 className="text-[14px] font-semibold text-ink">Exported PDF checks</h2>
                      <ul className="space-y-1">
                        {pdfChecks.map((check, i) => (
                          <li key={`pdf-${i}`} className={`flex items-start gap-2 text-[13px] leading-relaxed ${check.ok ? "text-ink-2" : "text-warn"}`}>
                            {check.ok
                              ? <Check weight="bold" className="w-3.5 h-3.5 shrink-0 mt-1 text-ok" aria-hidden="true" />
                              : <Warning weight="bold" className="w-3.5 h-3.5 shrink-0 mt-1" aria-hidden="true" />}
                            <span className="flex-1 min-w-0 [overflow-wrap:anywhere]">
                              <span className="font-semibold">
                                {check.target === "cover" ? "Cover letter" : "Resume"} · {PDF_CHECK_LABELS[check.name] ?? check.name}
                              </span>
                              {": "}{sanitizeUiText(check.detail)}
                            </span>
                          </li>
                        ))}
                      </ul>
                    </div>
                  )}

                  {(result.removals?.length ?? 0) > 0 && (
                    <div className="space-y-1.5">
                      <h2 className="text-[14px] font-semibold text-ink">Removed deterministically</h2>
                      <ul className="list-disc pl-5 space-y-1">
                        {result.removals!.map((item, i) => (
                          <li key={`rm-${i}`} className="text-[13px] text-warn leading-relaxed [overflow-wrap:anywhere]">
                            {item}
                          </li>
                        ))}
                      </ul>
                    </div>
                  )}

                  {(result.declined_requests?.length ?? 0) > 0 && (
                    <div className="space-y-1.5">
                      <h2 className="text-[14px] font-semibold text-ink flex items-center gap-1.5">
                        <Prohibit weight="regular" className="w-4 h-4 text-ink-3" aria-hidden="true" />
                        <span>Requests declined</span>
                      </h2>
                      <p className="text-[13px] text-ink-2">
                        Left out because your resume and confirmed notes do not support them:
                      </p>
                      <ul className="list-disc pl-5 space-y-1">
                        {result.declined_requests!.map((item, i) => (
                          <li key={`dc-${i}`} className="text-[13px] text-ink-2 leading-relaxed [overflow-wrap:anywhere]">
                            {item}
                          </li>
                        ))}
                      </ul>
                    </div>
                  )}

                  {(result.unevidenced_metrics?.length ?? 0) > 0 && (
                    <div className="space-y-1.5">
                      <h2 className="text-[14px] font-semibold text-ink">Resume numbers to verify</h2>
                      <div className="flex flex-wrap gap-1.5">
                        {result.unevidenced_metrics!.map((item, i) => (
                          <span key={`um-${i}`} className="px-2 py-0.5 rounded-sm2 bg-warn-tint border border-warn/25 text-[13px] text-warn tabular-nums [overflow-wrap:anywhere]">
                            {item}
                          </span>
                        ))}
                      </div>
                    </div>
                  )}

                  {(result.cover_letter_metrics?.length ?? 0) > 0 && (
                    <div className="space-y-1.5">
                      <h2 className="text-[14px] font-semibold text-ink">Cover-letter numbers to verify</h2>
                      <div className="flex flex-wrap gap-1.5">
                        {result.cover_letter_metrics!.map((item, i) => (
                          <span key={`clm-${i}`} className="px-2 py-0.5 rounded-sm2 bg-warn-tint border border-warn/25 text-[13px] text-warn tabular-nums [overflow-wrap:anywhere]">
                            {item}
                          </span>
                        ))}
                      </div>
                    </div>
                  )}

                  {(result.cover_letter_unevidenced_tools?.length ?? 0) > 0 && (
                    <div className="space-y-1.5">
                      <h2 className="text-[14px] font-semibold text-ink">Cover-letter tools removed</h2>
                      <div className="flex flex-wrap gap-1.5">
                        {result.cover_letter_unevidenced_tools!.map((item, i) => (
                          <span key={`clt-${i}`} className="px-2 py-0.5 rounded-sm2 bg-warn-tint border border-warn/25 text-[13px] text-warn [overflow-wrap:anywhere]">
                            {item}
                          </span>
                        ))}
                      </div>
                    </div>
                  )}

                  {(result.prompt_prevention_failures?.length ?? 0) > 0 && (
                    <div className="space-y-1.5">
                      <h2 className="text-[14px] font-semibold text-ink">Prompt prevention safety-net events</h2>
                      <ul className="space-y-1">
                        {result.prompt_prevention_failures!.map((f, i) => (
                          <li key={`ppf-${i}`} className="text-[13px] text-warn [overflow-wrap:anywhere]">
                            {f.stage}: {(f.terms ?? []).join(", ")}
                          </li>
                        ))}
                      </ul>
                    </div>
                  )}

                  {Object.keys(result.prompt_versions ?? {}).length > 0 && (
                    <p className="pt-2 border-t border-line text-[13px] text-ink-3 leading-relaxed break-all tabular-nums">
                      Prompt versions: {Object.values(result.prompt_versions ?? {}).join(" · ")}
                    </p>
                  )}
                </div>
                </CantoCollapsiblePanel>
              </Collapsible.Root>

              {/* Section 5b: Craft checks (optional deterministic coaching hints) */}
              {craftHints.length > 0 && (
                <Collapsible.Root
                  open={craftOpen}
                  onOpenChange={(isOpen) =>
                    setCraftOpenBySession((prev) => ({ ...prev, [sessionKey]: isOpen }))
                  }
                  className="py-4"
                >
                  <Collapsible.Trigger className="group w-full flex flex-wrap items-center justify-between gap-3 cursor-pointer select-none min-h-9 text-left">
                    <span className="inline-flex items-center gap-2 text-[15px] font-semibold text-ink">
                      <CaretRight
                        weight="bold"
                        aria-hidden="true"
                        className="w-3.5 h-3.5 text-ink-3 transition-transform duration-[180ms] ease-[var(--ease-out)] motion-reduce:transition-none group-aria-expanded:rotate-90"
                      />
                      <span>Craft checks</span>
                    </span>
                    <span className="text-[13px] text-ink-3 tabular-nums">
                      {plural(craftHints.length, "suggestion")}
                    </span>
                  </Collapsible.Trigger>
                  <CantoCollapsiblePanel>
                    <div className="pt-4">
                      <Suspense fallback={<SheetFallback label="Loading craft checks..." />}>
                        <LazyCraftChecksPanel hints={craftHints} />
                      </Suspense>
                    </div>
                  </CantoCollapsiblePanel>
                </Collapsible.Root>
              )}

              {/* Section 6: Token usage */}
              {hasUsage && (
                <Collapsible.Root className="py-4">
                  <Collapsible.Trigger className="group w-full flex flex-wrap items-center justify-between gap-3 cursor-pointer select-none min-h-9 text-left">
                    <span className="inline-flex items-center gap-2 text-[15px] font-semibold text-ink">
                      <CaretRight
                        weight="bold"
                        aria-hidden="true"
                        className="w-3.5 h-3.5 text-ink-3 transition-transform duration-[180ms] ease-[var(--ease-out)] motion-reduce:transition-none group-aria-expanded:rotate-90"
                      />
                      <span>Token usage</span>
                    </span>
                    {usageTotals && (
                      <span className="text-[13px] text-ink-3 tabular-nums">
                        {formatInt(usageTotals.total_tokens)} tokens · {plural(usageTotals.llm_calls, "call")}
                      </span>
                    )}
                  </Collapsible.Trigger>
                  <CantoCollapsiblePanel>
                  <div className="pt-4 space-y-3">
                    <div className="flex flex-wrap items-center justify-between gap-2">
                      <p className="text-[13px] text-ink-2">
                        Token usage reported by your model provider for each pipeline stage.
                      </p>
                      {renderCopyButton("usage", usageCopy)}
                    </div>
                    <ul className="divide-y divide-line border-t border-line">
                      {usageRows.map(([task, s]) => (
                        <li
                          key={`usage-${task}`}
                          className="flex flex-wrap items-baseline justify-between gap-x-4 gap-y-1 py-2.5 text-[13px]"
                        >
                          <span title={task} className="min-w-[140px] flex-1 font-medium text-ink [overflow-wrap:anywhere]">
                            {task}
                          </span>
                          <div className="flex flex-wrap items-baseline gap-x-4 gap-y-0.5 shrink-0 tabular-nums">
                            <span className="text-ink-3">{plural(s.llm_calls, "call")}</span>
                            <span className="text-ink-3">{formatInt(s.prompt_tokens)} in / {formatInt(s.completion_tokens)} out</span>
                            <span className="text-ink font-semibold min-w-16 text-right">{formatInt(s.total_tokens)}</span>
                          </div>
                        </li>
                      ))}
                    </ul>
                    {usageTotals && (
                      <div className="pt-2.5 border-t border-line flex flex-wrap items-baseline justify-between gap-x-4 gap-y-1 text-[13px]">
                        <span className="text-ink-2 font-semibold flex-1 min-w-[100px]">Total</span>
                        <div className="flex flex-wrap items-baseline gap-x-4 gap-y-0.5 shrink-0 tabular-nums">
                          <span className="text-ink-3">{plural(usageTotals.llm_calls, "call")}</span>
                          <span className="text-ink-3">{formatInt(usageTotals.prompt_tokens)} in / {formatInt(usageTotals.completion_tokens)} out</span>
                          <span className="text-ink font-semibold min-w-16 text-right">{formatInt(usageTotals.total_tokens)}</span>
                        </div>
                      </div>
                    )}
                  </div>
                  </CantoCollapsiblePanel>
                </Collapsible.Root>
              )}
          </div>
        </Tabs.Panel>
      </Tabs.Root>
    </section>
  );
};
