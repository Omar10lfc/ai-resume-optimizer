import {
  Suspense,
  lazy,
  useCallback,
  useEffect,
  useId,
  useRef,
  useState,
  type FC,
} from "react";
import { Collapsible } from "@base-ui/react/collapsible";
import { Tabs } from "@base-ui/react/tabs";
import {
  Archive,
  ArrowCounterClockwise,
  ArrowRight,
  CaretRight,
  Check,
  Copy,
  DownloadSimple,
  NotePencil,
  Plus,
  Trash,
  X,
} from "@phosphor-icons/react";
import {
  ApiError,
  deleteApplication,
  fetchApplication,
  fetchApplicationsPage,
  fetchJourneyInsights,
  fetchProtectedBlobUrl,
  isSafeArtifactApiPath,
  isStatelessBackend,
  resolveArtifactUrl,
  resolveRunArtifactUrl,
  triggerDownload,
  updateApplication,
  type BackendStorageMode,
} from "../api";
import {
  clampPercent,
  formatInt,
  formatTimestamp,
  isValidTimestamp,
  plural,
} from "../lib/format";
import {
  buildFollowupDraft,
  computeFunnelFromStageCounts,
  formatConversionPct,
  restoreOverdueFollowup,
} from "../lib/journeyFollowup";
import { computeFunnelDiagnostic } from "../lib/funnelDiagnostics";
import type {
  ApplicationDetail,
  ApplicationSummary,
  ChapterStage,
  JourneyInsights,
  OverdueFollowup,
  StageCounts,
  WorkspaceSpace,
} from "../types";
import { InlineAlert } from "./InlineAlert";
import { InterviewPocketModal } from "./InterviewPocketModal";
import { CantoCollapsiblePanel, CantoDialog } from "./ui/CantoPrimitives";

const InterviewDebriefModal = lazy(() =>
  import("./InterviewDebriefModal").then((m) => ({ default: m.InterviewDebriefModal })),
);
const QuestionBankDrawer = lazy(() =>
  import("./QuestionBankDrawer").then((m) => ({ default: m.QuestionBankDrawer })),
);
const GapPlannerDrawer = lazy(() => import("./GapPlannerDrawer"));

export interface JourneyViewProps {
  onCraftSavedChapter: (app: ApplicationDetail) => void;
  onAddProofForSkill: (skill: string) => void;
  onNavigateSpace?: (space: WorkspaceSpace) => void;
  onOpenSettings?: (section?: "triage") => void;
  onNotify?: (tone: "info" | "success" | "warn" | "danger", message: string) => void;
  onJourneyChanged?: () => void;
  refreshToken?: number;
  openQuestionBankToken?: number;
  initialInsights?: JourneyInsights | null;
  storageMode?: BackendStorageMode;
}

type JourneyFilter = "all" | ChapterStage;
type ActiveStage = "saved" | "tailored" | "applied" | "interviewing" | "offer";

const JOURNEY_PAGE_SIZE = 50;
const MILESTONE_STAGES = new Set<ChapterStage>(["applied", "interviewing", "offer"]);

const FILTER_TABS: ReadonlyArray<{ id: JourneyFilter; label: string }> = [
  { id: "all", label: "All" },
  { id: "saved", label: "Saved" },
  { id: "tailored", label: "Tailored" },
  { id: "applied", label: "Applied" },
  { id: "interviewing", label: "Interviewing" },
  { id: "offer", label: "Offer" },
  { id: "archived", label: "Archived" },
];

const STAGE_PILLS: ReadonlyArray<{ id: ActiveStage; label: string }> = [
  { id: "saved", label: "Saved" },
  { id: "tailored", label: "Tailored" },
  { id: "applied", label: "Applied" },
  { id: "interviewing", label: "Interviewing" },
  { id: "offer", label: "Offer" },
];

function currentEpochSeconds(): number {
  return Math.floor(Date.now() / 1000);
}

function formatMetricCount(value: number | null | undefined): string {
  if (value === null || value === undefined || !Number.isFinite(value)) return "--";
  return formatInt(value);
}

function normalizeActiveStage(status: string): ActiveStage | null {
  if (status === "active" || status === "tailored") return "tailored";
  if (
    status === "saved" ||
    status === "applied" ||
    status === "interviewing" ||
    status === "offer"
  ) {
    return status;
  }
  return null;
}

function stageBucket(status: string): keyof StageCounts | null {
  if (status === "active") return "tailored";
  if (
    status === "saved" ||
    status === "tailored" ||
    status === "applied" ||
    status === "interviewing" ||
    status === "offer" ||
    status === "archived"
  ) {
    return status;
  }
  return null;
}

function dedupeApplications(items: ApplicationSummary[]): ApplicationSummary[] {
  const seen = new Set<number>();
  const out: ApplicationSummary[] = [];
  for (const item of items) {
    if (seen.has(item.id)) continue;
    seen.add(item.id);
    out.push(item);
  }
  return out;
}

function countForFilterTab(
  tabId: JourneyFilter,
  insights: JourneyInsights | null,
  allLoadedTotal: number | null,
): number | null {
  if (tabId === "all") {
    if (allLoadedTotal !== null) return allLoadedTotal;
    if (!insights) return null;
    const counts = insights.stage_counts;
    return (
      counts.saved +
      counts.tailored +
      counts.applied +
      counts.interviewing +
      counts.offer +
      counts.archived
    );
  }
  return insights ? insights.stage_counts[tabId] : null;
}

function applyOptimisticStageCounts(
  insights: JourneyInsights,
  fromStatus: string,
  toStatus: string | null,
  appId?: number,
): JourneyInsights {
  const fromBucket = stageBucket(fromStatus);
  const toBucket = toStatus === null ? null : stageBucket(toStatus);
  const nextCounts: StageCounts = { ...insights.stage_counts };
  if (toStatus === null || fromBucket !== toBucket) {
    if (fromBucket) {
      nextCounts[fromBucket] = Math.max(0, nextCounts[fromBucket] - 1);
    }
    if (toBucket) {
      nextCounts[toBucket] = nextCounts[toBucket] + 1;
    }
  }

  const wasActive = fromStatus !== "archived" && fromStatus !== "rejected";
  const willBeActive =
    toStatus !== null && toStatus !== "archived" && toStatus !== "rejected";
  const activeDelta = (willBeActive ? 1 : 0) - (wasActive ? 1 : 0);

  const nextOverdue =
    appId !== undefined && toStatus !== "applied"
      ? (insights.overdue_followups ?? []).filter((item) => item.application_id !== appId)
      : insights.overdue_followups;

  return {
    ...insights,
    stage_counts: nextCounts,
    weekly_effort: {
      ...insights.weekly_effort,
      active_chapters: Math.max(0, insights.weekly_effort.active_chapters + activeDelta),
    },
    ...(nextOverdue !== undefined ? { overdue_followups: nextOverdue } : {}),
    funnel: computeFunnelFromStageCounts(nextCounts),
  };
}

interface FollowupDraftModalProps {
  item: OverdueFollowup;
  onClose: () => void;
}

export const FollowupDraftModal: FC<FollowupDraftModalProps> = ({ item, onClose }) => {
  const titleId = useId();
  const subjectId = useId();
  const bodyId = useId();
  const closeBtnRef = useRef<HTMLButtonElement | null>(null);
  const copyTimerRef = useRef<number | null>(null);
  const unmountedRef = useRef(false);

  const [initialDraft] = useState(() => buildFollowupDraft(item));
  const [subject, setSubject] = useState(initialDraft.subject);
  const [body, setBody] = useState(initialDraft.body);
  const [copied, setCopied] = useState(false);
  const [copyError, setCopyError] = useState("");
  const [announcement, setAnnouncement] = useState("");

  useEffect(() => {
    unmountedRef.current = false;
    return () => {
      unmountedRef.current = true;
      if (copyTimerRef.current !== null) {
        window.clearTimeout(copyTimerRef.current);
      }
    };
  }, []);

  const displayTitle = item.title?.trim() || "(untitled posting)";
  const contextNote = item.note?.trim() || "";

  const handleCopy = async () => {
    setCopyError("");
    if (typeof navigator === "undefined" || !navigator.clipboard?.writeText) {
      setCopyError("Clipboard copy is unavailable here. Select and copy the text manually.");
      return;
    }
    try {
      await navigator.clipboard.writeText(`Subject: ${subject}\n\n${body}`);
      if (unmountedRef.current) return;
      setCopied(true);
      setAnnouncement(`Copied draft for ${displayTitle}`);
      if (copyTimerRef.current !== null) {
        window.clearTimeout(copyTimerRef.current);
      }
      copyTimerRef.current = window.setTimeout(() => {
        copyTimerRef.current = null;
        if (!unmountedRef.current) {
          setCopied(false);
          setAnnouncement("");
        }
      }, 1800);
    } catch {
      if (!unmountedRef.current) {
        setCopyError("Could not copy draft. Select and copy the text manually.");
      }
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
      popupClassName="p-0 max-w-lg w-[min(100vw-1.5rem,32rem)] max-h-[85dvh] flex flex-col overflow-hidden"
    >
        <div role="status" aria-live="polite" className="sr-only">
          {announcement}
        </div>
        <header className="shrink-0 flex items-start justify-between gap-3 px-5 py-4 border-b border-line bg-surface">
          <div className="min-w-0 space-y-0.5">
            <h2
              id={titleId}
              className="font-serif text-[18px] font-semibold text-ink leading-snug [overflow-wrap:anywhere]"
            >
              Follow-up draft
            </h2>
            <p className="text-[13px] text-ink-3 tabular-nums [overflow-wrap:anywhere]">
              {displayTitle} · Applied {plural(item.days_since_applied, "day")} ago
            </p>
          </div>
          <button
            ref={closeBtnRef}
            type="button"
            onClick={onClose}
            aria-label="Close follow-up draft"
            className="w-9 h-9 shrink-0 flex items-center justify-center rounded-sm2 text-ink-3 [@media(hover:hover)_and_(pointer:fine)]:hover:text-ink [@media(hover:hover)_and_(pointer:fine)]:hover:bg-raised-hover press-scale cursor-pointer"
          >
            <X weight="bold" className="w-4 h-4" aria-hidden="true" />
          </button>
        </header>

        <div className="flex-1 min-h-0 overflow-y-auto overscroll-contain px-5 py-4 space-y-4">
          {contextNote && (
            <p className="rounded-md2 bg-inset border border-line px-3 py-2 text-[13px] text-ink-2 leading-relaxed [overflow-wrap:anywhere]">
              Your note: {contextNote}
            </p>
          )}
          <div className="space-y-1">
            <label htmlFor={subjectId} className="field-label">
              Subject
            </label>
            <input
              id={subjectId}
              type="text"
              value={subject}
              onChange={(e) => setSubject(e.target.value)}
              className="input input-sm"
            />
          </div>
          <div className="space-y-1">
            <label htmlFor={bodyId} className="field-label">
              Message
            </label>
            <textarea
              id={bodyId}
              value={body}
              onChange={(e) => setBody(e.target.value)}
              rows={8}
              className="input text-[13px] leading-relaxed"
            />
          </div>
          {copyError && <InlineAlert message={copyError} />}
        </div>

        <footer className="shrink-0 flex items-center justify-end gap-2 px-5 py-3 border-t border-line bg-surface">
          <button
            type="button"
            onClick={onClose}
            className="btn btn-ghost btn-sm min-h-9"
          >
            Close
          </button>
          <button
            type="button"
            onClick={() => void handleCopy()}
            aria-label={
              copied
                ? `Copied draft for ${displayTitle}`
                : `Copy draft for ${displayTitle}`
            }
            className="btn btn-primary btn-sm min-h-9"
          >
            {copied ? (
              <Check weight="bold" className="w-3.5 h-3.5 shrink-0" aria-hidden="true" />
            ) : (
              <Copy weight="regular" className="w-3.5 h-3.5 shrink-0" aria-hidden="true" />
            )}
            <span>{copied ? "Copied" : "Copy draft"}</span>
          </button>
        </footer>
    </CantoDialog>
  );
};

export const JourneyView: FC<JourneyViewProps> = ({
  onCraftSavedChapter,
  onAddProofForSkill,
  onNavigateSpace,
  onOpenSettings,
  onNotify,
  onJourneyChanged,
  refreshToken = 0,
  openQuestionBankToken = 0,
  initialInsights = null,
  storageMode = "local_sqlite",
}) => {
  const baseId = useId();
  const chaptersHeadingRef = useRef<HTMLHeadingElement>(null);

  const [filter, setFilter] = useState<JourneyFilter>("all");
  const [hasSwitchedFilter, setHasSwitchedFilter] = useState(false);
  const [retryTick, setRetryTick] = useState(0);

  const insightsRequestKey = `${refreshToken}:${retryTick}`;
  const [insightsState, setInsightsState] = useState<{
    key: string;
    data: JourneyInsights | null;
    error: string | null;
  }>({ key: "", data: initialInsights, error: null });

  const appsRequestKey = `${filter}:${refreshToken}:${retryTick}`;
  const [appsState, setAppsState] = useState<{
    key: string;
    apps: ApplicationSummary[];
    totalItems: number;
    hasMore: boolean;
    error: string | null;
    initialIds: Set<number> | null;
  }>({
    key: "",
    apps: [],
    totalItems: 0,
    hasMore: false,
    error: null,
    initialIds: null,
  });

  const [loadingMore, setLoadingMore] = useState(false);
  const [loadMoreError, setLoadMoreError] = useState<string | null>(null);
  const [updatingAppId, setUpdatingAppId] = useState<number | null>(null);
  const [settlingId, setSettlingId] = useState<number | null>(null);
  const [openNotes, setOpenNotes] = useState<Record<number, boolean>>({});
  const [noteDrafts, setNoteDrafts] = useState<Record<number, string>>({});
  const [savingNoteId, setSavingNoteId] = useState<number | null>(null);
  const [armedDeleteId, setArmedDeleteId] = useState<number | null>(null);
  const [deletingAppId, setDeletingAppId] = useState<number | null>(null);
  const [busyActions, setBusyActions] = useState<Set<string>>(() => new Set());
  const [rowErrors, setRowErrors] = useState<Record<number, string>>({});
  const [pocketApp, setPocketApp] = useState<ApplicationDetail | null>(null);
  const [debriefApp, setDebriefApp] = useState<ApplicationDetail | null>(null);
  const [questionBankOpen, setQuestionBankOpen] = useState<boolean>(openQuestionBankToken > 0);
  const [gapPlannerState, setGapPlannerState] = useState<{
    open: boolean;
    skill: string | null;
    exampleRoles: string[];
  }>({ open: false, skill: null, exampleRoles: [] });
  const [followupItem, setFollowupItem] = useState<OverdueFollowup | null>(null);
  const lastQuestionBankTokenRef = useRef(openQuestionBankToken);

  useEffect(() => {
    if (openQuestionBankToken > 0 && openQuestionBankToken !== lastQuestionBankTokenRef.current) {
      setQuestionBankOpen(true);
    }
    lastQuestionBankTokenRef.current = openQuestionBankToken;
  }, [openQuestionBankToken]);

  const detailCacheRef = useRef(new Map<number, ApplicationDetail>());
  const appsRequestKeyRef = useRef(appsRequestKey);
  const insightsSeqRef = useRef(0);
  const settleTimerRef = useRef<number | null>(null);
  const unmountedRef = useRef(false);

  const insightsLoading = insightsState.key !== insightsRequestKey;
  const appsLoading = appsState.key !== appsRequestKey;

  useEffect(() => {
    unmountedRef.current = false;
    return () => {
      unmountedRef.current = true;
      if (settleTimerRef.current !== null) {
        window.clearTimeout(settleTimerRef.current);
      }
    };
  }, []);

  useEffect(() => {
    detailCacheRef.current.clear();
    insightsSeqRef.current += 1;
    let cancelled = false;
    void (async () => {
      try {
        const data = await fetchJourneyInsights();
        if (!cancelled) {
          setInsightsState({ key: insightsRequestKey, data, error: null });
        }
      } catch (err) {
        if (!cancelled) {
          setInsightsState((prev) => ({
            key: insightsRequestKey,
            data: prev.data,
            error: err instanceof Error ? err.message : "Could not load journey insights.",
          }));
        }
      }
    })();
    return () => {
      cancelled = true;
    };
  }, [insightsRequestKey]);

  useEffect(() => {
    appsRequestKeyRef.current = appsRequestKey;
    let cancelled = false;
    void (async () => {
      try {
        const page = await fetchApplicationsPage({
          limit: JOURNEY_PAGE_SIZE,
          offset: 0,
          status: filter === "all" ? undefined : filter,
        });
        if (!cancelled) {
          const deduped = dedupeApplications(page.applications);
          setLoadMoreError(null);
          setAppsState((prev) => ({
            key: appsRequestKey,
            apps: deduped,
            totalItems: page.pagination.total_items,
            hasMore: page.pagination.has_more,
            error: null,
            initialIds:
              prev.initialIds !== null
                ? prev.initialIds
                : deduped.length > 0
                  ? new Set(deduped.slice(0, 5).map((a) => a.id))
                  : null,
          }));
        }
      } catch (err) {
        if (!cancelled) {
          setAppsState((prev) => ({
            key: appsRequestKey,
            apps: prev.key.startsWith(`${filter}:`) ? prev.apps : [],
            totalItems: prev.key.startsWith(`${filter}:`) ? prev.totalItems : 0,
            hasMore: prev.key.startsWith(`${filter}:`) ? prev.hasMore : false,
            error: err instanceof Error ? err.message : "Could not load your chapters.",
            initialIds: prev.initialIds,
          }));
        }
      }
    })();
    return () => {
      cancelled = true;
    };
  }, [appsRequestKey, filter]);

  const refreshInsightsQuietly = useCallback(async () => {
    const seq = ++insightsSeqRef.current;
    try {
      const latest = await fetchJourneyInsights();
      if (!unmountedRef.current && seq === insightsSeqRef.current) {
        setInsightsState((prev) => ({ ...prev, data: latest, error: null }));
      }
    } catch {
      // Keep optimistic insight state when silent refresh fails.
    }
  }, []);

  const getCachedOrFetchDetail = useCallback(async (appId: number): Promise<ApplicationDetail> => {
    const cached = detailCacheRef.current.get(appId);
    if (cached) return cached;
    const fetched = await fetchApplication(appId);
    detailCacheRef.current.set(appId, fetched);
    return fetched;
  }, []);

  const setRowError = useCallback((appId: number, message: string | null) => {
    setRowErrors((prev) => {
      if (message === null) {
        if (!(appId in prev)) return prev;
        const next = { ...prev };
        delete next[appId];
        return next;
      }
      return { ...prev, [appId]: message };
    });
  }, []);

  const selectFilterTab = useCallback((nextFilter: JourneyFilter) => {
    setHasSwitchedFilter(true);
    setFilter(nextFilter);
    setLoadingMore(false);
    setArmedDeleteId(null);
    setLoadMoreError(null);
  }, []);

  const triggerGoldSettle = useCallback((appId: number) => {
    setSettlingId(appId);
    if (settleTimerRef.current !== null) {
      window.clearTimeout(settleTimerRef.current);
    }
    settleTimerRef.current = window.setTimeout(() => {
      settleTimerRef.current = null;
      if (!unmountedRef.current) {
        setSettlingId((cur) => (cur === appId ? null : cur));
      }
    }, 700);
  }, []);

  const runRowAction = async (
    appId: number,
    actionKey: string,
    fallbackMessage: string,
    fn: (detail: ApplicationDetail) => Promise<void> | void,
  ) => {
    if (busyActions.has(actionKey)) return;
    setRowError(appId, null);
    setBusyActions((prev) => new Set(prev).add(actionKey));
    try {
      const detail = await getCachedOrFetchDetail(appId);
      if (unmountedRef.current) return;
      await fn(detail);
    } catch (err) {
      if (!unmountedRef.current) {
        const msg = err instanceof Error ? err.message : fallbackMessage;
        setRowError(appId, msg);
        onNotify?.("danger", msg);
      }
    } finally {
      if (!unmountedRef.current) {
        setBusyActions((prev) => {
          if (!prev.has(actionKey)) return prev;
          const next = new Set(prev);
          next.delete(actionKey);
          return next;
        });
      }
    }
  };

  const handleStageChange = async (app: ApplicationSummary, targetStatus: ChapterStage) => {
    const normalizedCurrent = normalizeActiveStage(app.status);
    if (
      targetStatus === app.status ||
      targetStatus === normalizedCurrent ||
      updatingAppId === app.id
    ) {
      return;
    }

    const previousStatus = app.status;
    const previousAppliedAt = app.applied_at;
    const optimisticAppliedAt =
      MILESTONE_STAGES.has(targetStatus) && !isValidTimestamp(app.applied_at)
        ? currentEpochSeconds()
        : app.applied_at;

    const requestKey = appsRequestKeyRef.current;
    const leavesCurrentFilter =
      filter !== "all" && stageBucket(targetStatus) !== filter;
    const prevIndex = appsState.apps.findIndex((item) => item.id === app.id);
    const removedOverdue =
      targetStatus !== "applied"
        ? (insightsState.data?.overdue_followups ?? []).find(
            (item) => item.application_id === app.id,
          )
        : undefined;

    setRowError(app.id, null);
    setUpdatingAppId(app.id);

    setAppsState((prev) => {
      if (prev.key !== requestKey) return prev;
      if (leavesCurrentFilter) {
        return {
          ...prev,
          apps: prev.apps.filter((item) => item.id !== app.id),
          totalItems: Math.max(0, prev.totalItems - 1),
        };
      }
      return {
        ...prev,
        apps: prev.apps.map((item) =>
          item.id === app.id
            ? { ...item, status: targetStatus, applied_at: optimisticAppliedAt }
            : item,
        ),
      };
    });
    insightsSeqRef.current += 1;
    setInsightsState((prev) => ({
      ...prev,
      data: prev.data
        ? applyOptimisticStageCounts(prev.data, previousStatus, targetStatus, app.id)
        : null,
    }));

    try {
      const updated = await updateApplication(app.id, { status: targetStatus });
      if (unmountedRef.current) return;
      setAppsState((prev) => {
        if (prev.key !== requestKey || leavesCurrentFilter) return prev;
        return {
          ...prev,
          apps: prev.apps.map((item) => (item.id === app.id ? updated : item)),
        };
      });
      const cachedDetail = detailCacheRef.current.get(app.id);
      if (cachedDetail) {
        detailCacheRef.current.set(app.id, {
          ...cachedDetail,
          status: updated.status,
          applied_at: updated.applied_at,
          updated_at: updated.updated_at,
        });
      }
      if (MILESTONE_STAGES.has(targetStatus)) {
        triggerGoldSettle(app.id);
      }
      if (previousStatus === "archived" || targetStatus === "archived" || previousStatus === "rejected") {
        if (onJourneyChanged) {
          onJourneyChanged();
        } else {
          void refreshInsightsQuietly();
        }
      } else {
        void refreshInsightsQuietly();
      }
    } catch (err) {
      if (unmountedRef.current) return;
      const msg = err instanceof Error ? err.message : "Could not update chapter stage.";
      setAppsState((prev) => {
        if (prev.key !== requestKey) return prev;
        if (leavesCurrentFilter) {
          if (prev.apps.some((item) => item.id === app.id)) return prev;
          const restored = [...prev.apps];
          const insertAt = Math.min(Math.max(0, prevIndex), restored.length);
          restored.splice(insertAt, 0, {
            ...app,
            status: previousStatus,
            applied_at: previousAppliedAt,
          });
          return {
            ...prev,
            apps: restored,
            totalItems: prev.totalItems + 1,
          };
        }
        return {
          ...prev,
          apps: prev.apps.map((item) =>
            item.id === app.id
              ? { ...item, status: previousStatus, applied_at: previousAppliedAt }
              : item,
          ),
        };
      });
      insightsSeqRef.current += 1;
      setInsightsState((prev) => {
        if (!prev.data) return prev;
        const reverted = applyOptimisticStageCounts(prev.data, targetStatus, previousStatus);
        if (removedOverdue && previousStatus === "applied" && reverted.overdue_followups) {
          reverted.overdue_followups = restoreOverdueFollowup(
            reverted.overdue_followups,
            removedOverdue,
          );
        }
        return { ...prev, data: reverted };
      });
      setRowError(app.id, msg);
      onNotify?.("danger", msg);
    } finally {
      if (!unmountedRef.current) {
        setUpdatingAppId((cur) => (cur === app.id ? null : cur));
      }
    }
  };

  const handleSaveNote = async (app: ApplicationSummary, draftValue: string) => {
    const savedNote = app.note ?? "";
    if (draftValue === savedNote || savingNoteId === app.id) return;

    setRowError(app.id, null);
    setSavingNoteId(app.id);

    try {
      const updated = await updateApplication(app.id, { note: draftValue });
      if (unmountedRef.current) return;
      const committedNote = updated.note ?? draftValue;
      setAppsState((prev) => ({
        ...prev,
        apps: prev.apps.map((item) => (item.id === app.id ? updated : item)),
      }));
      const cachedDetail = detailCacheRef.current.get(app.id);
      if (cachedDetail) {
        detailCacheRef.current.set(app.id, {
          ...cachedDetail,
          note: committedNote,
          updated_at: updated.updated_at,
        });
      }
      setNoteDrafts((prev) => {
        if (prev[app.id] !== draftValue) return prev;
        const next = { ...prev };
        delete next[app.id];
        return next;
      });
      onNotify?.("success", "Note saved");
    } catch (err) {
      if (unmountedRef.current) return;
      const msg = err instanceof Error ? err.message : "Could not save your note.";
      setRowError(app.id, msg);
      onNotify?.("danger", msg);
    } finally {
      if (!unmountedRef.current) {
        setSavingNoteId((cur) => (cur === app.id ? null : cur));
      }
    }
  };

  const handleDownloadRunPdf = (
    app: ApplicationSummary,
    kind: "resume-pdf" | "cover-pdf",
  ) => {
    void runRowAction(app.id, `${kind}-${app.id}`, "Could not download PDF.", async (detail) => {
      const latestRun = detail.runs[0];
      if (!latestRun) {
        const emptyMsg = "No tailored run artifacts are available for this chapter yet.";
        setRowError(app.id, emptyMsg);
        onNotify?.("danger", emptyMsg);
        return;
      }

      if (latestRun.result) {
        const docText =
          kind === "resume-pdf"
            ? latestRun.result.optimized_resume
            : latestRun.result.cover_letter;
        const listedArtifacts = latestRun.result.artifacts ?? [];
        const hasMatchingArtifact = listedArtifacts.some((art) => art.kind === kind);
        if (!hasMatchingArtifact && !docText?.trim()) {
          const missingMsg =
            kind === "resume-pdf"
              ? "No Resume PDF is available for this run."
              : "No Cover PDF is available for this run.";
          setRowError(app.id, missingMsg);
          onNotify?.("danger", missingMsg);
          return;
        }
      }

      if (storageMode === "stateless" || isStatelessBackend()) {
        const listedArtifacts = latestRun.result?.artifacts ?? [];
        const match = listedArtifacts.find((art) => art.kind === kind);
        if (!match?.url || !isSafeArtifactApiPath(match.url)) {
          const expiredMsg =
            "Saved PDF expired on the hosted server. Craft a fresh copy from this chapter to download again.";
          setRowError(app.id, expiredMsg);
          onNotify?.("danger", expiredMsg);
          return;
        }
        try {
          const url = await resolveArtifactUrl(match.url);
          const { blobUrl, revoke, filename: serverFilename } = await fetchProtectedBlobUrl(url);
          const fallbackFilename =
            match.filename ||
            (kind === "resume-pdf"
              ? `resume-run-${latestRun.id}.pdf`
              : `cover-run-${latestRun.id}.pdf`);
          triggerDownload(blobUrl, serverFilename || fallbackFilename);
          window.setTimeout(revoke, 1000);
          return;
        } catch (err) {
          if (err instanceof ApiError && err.status === 404) {
            const expiredMsg =
              "Saved PDF expired on the hosted server. Craft a fresh copy from this chapter to download again.";
            setRowError(app.id, expiredMsg);
            onNotify?.("danger", expiredMsg);
            return;
          }
          throw err;
        }
      }

      const url = await resolveRunArtifactUrl(app.id, latestRun.id, kind);
      const { blobUrl, revoke, filename: serverFilename } = await fetchProtectedBlobUrl(url);
      const fallbackFilename =
        kind === "resume-pdf"
          ? `resume-run-${latestRun.id}.pdf`
          : `cover-run-${latestRun.id}.pdf`;
      triggerDownload(blobUrl, serverFilename || fallbackFilename);
      window.setTimeout(revoke, 1000);
    });
  };

  const handleDelete = async (app: ApplicationSummary) => {
    if (deletingAppId === app.id) return;
    const requestKey = appsRequestKeyRef.current;
    setRowError(app.id, null);
    setDeletingAppId(app.id);
    try {
      await deleteApplication(app.id);
      if (unmountedRef.current) return;
      detailCacheRef.current.delete(app.id);
      setArmedDeleteId(null);
      setPocketApp((cur) => (cur?.id === app.id ? null : cur));
      setDebriefApp((cur) => (cur?.id === app.id ? null : cur));
      setAppsState((prev) => {
        if (prev.key !== requestKey || !prev.apps.some((item) => item.id === app.id)) {
          return prev;
        }
        return {
          ...prev,
          apps: prev.apps.filter((item) => item.id !== app.id),
          totalItems: Math.max(0, prev.totalItems - 1),
        };
      });
      insightsSeqRef.current += 1;
      setInsightsState((prev) => ({
        ...prev,
        data: prev.data ? applyOptimisticStageCounts(prev.data, app.status, null, app.id) : null,
      }));
      onNotify?.("info", "Chapter removed");
      if (onJourneyChanged) {
        onJourneyChanged();
      } else {
        void refreshInsightsQuietly();
      }
    } catch (err) {
      if (!unmountedRef.current) {
        const msg = err instanceof Error ? err.message : "Could not delete chapter.";
        setRowError(app.id, msg);
        onNotify?.("danger", msg);
      }
    } finally {
      if (!unmountedRef.current) {
        setDeletingAppId((cur) => (cur === app.id ? null : cur));
      }
    }
  };

  const handleLoadMore = async () => {
    if (loadingMore || !appsState.hasMore) return;
    const requestKey = appsRequestKey;
    setLoadingMore(true);
    setLoadMoreError(null);
    try {
      const page = await fetchApplicationsPage({
        limit: JOURNEY_PAGE_SIZE,
        offset: appsState.apps.length,
        status: filter === "all" ? undefined : filter,
      });
      if (unmountedRef.current || appsRequestKeyRef.current !== requestKey) return;
      setAppsState((prev) => ({
        ...prev,
        apps: dedupeApplications([...prev.apps, ...page.applications]),
        totalItems: page.pagination.total_items,
        hasMore: page.pagination.has_more,
      }));
    } catch (err) {
      if (!unmountedRef.current && appsRequestKeyRef.current === requestKey) {
        const msg = err instanceof Error ? err.message : "Could not load more chapters.";
        setLoadMoreError(msg);
        onNotify?.("danger", msg);
      }
    } finally {
      if (!unmountedRef.current && appsRequestKeyRef.current === requestKey) {
        setLoadingMore(false);
      }
    }
  };

  const insights = insightsState.data;
  const fieldGaps = (insights?.field_gaps ?? []).slice(0, 5);
  const overdueFollowups = insights?.overdue_followups ?? [];
  const overdueById = new Map<number, OverdueFollowup>();
  for (const item of overdueFollowups) {
    overdueById.set(item.application_id, item);
  }
  const funnel = insights
    ? insights.funnel ?? computeFunnelFromStageCounts(insights.stage_counts)
    : null;
  const diagnostic =
    insights?.diagnostic ??
    (funnel
      ? computeFunnelDiagnostic({
          tailored: funnel.tailored,
          applied: funnel.applied,
          interviewing: funnel.interviewing,
          offer: funnel.offer,
        })
      : null);
  const isBottleneck =
    diagnostic !== null &&
    diagnostic.stage !== "insufficient_data" &&
    diagnostic.stage !== "healthy";
  const handleDiagnosticAction = () => {
    if (!diagnostic) return;
    if (diagnostic.next_action_target === "question_bank") {
      setQuestionBankOpen(true);
    } else if (diagnostic.next_action_target === "triage") {
      if (onOpenSettings) onOpenSettings("triage");
      else onNavigateSpace?.("craft");
    } else if (diagnostic.next_action_target === "craft") {
      onNavigateSpace?.("craft");
    } else if (diagnostic.next_action_target === "vault") {
      onNavigateSpace?.("vault");
    } else {
      const reduced =
        typeof window !== "undefined" &&
        typeof window.matchMedia === "function" &&
        window.matchMedia("(prefers-reduced-motion: reduce)").matches;
      chaptersHeadingRef.current?.scrollIntoView({
        behavior: reduced ? "auto" : "smooth",
        block: "start",
      });
      chaptersHeadingRef.current?.focus();
    }
  };
  const maxRoleCount = Math.max(
    1,
    ...fieldGaps.map((g) =>
      Number.isFinite(g.role_count) && g.role_count > 0 ? g.role_count : 0,
    ),
  );
  const allLoadedTotal =
    filter === "all" && appsState.key === appsRequestKey && !appsState.error
      ? appsState.totalItems
      : null;

  const pulseMetrics = [
    { label: "Crafted this week", value: insights?.weekly_effort.crafted_7d },
    { label: "Applied this week", value: insights?.weekly_effort.applied_7d },
    { label: "Stories in Vault", value: insights?.weekly_effort.stories_total },
    { label: "Active chapters", value: insights?.weekly_effort.active_chapters },
  ];

  const funnelRows =
    funnel && funnel.tailored > 0
      ? [
          { label: "Tailored", count: funnel.tailored, ratio: 1, rate: null },
          {
            label: "Applied",
            count: funnel.applied,
            ratio: funnel.applied / funnel.tailored,
            rate: `Tailored to Applied ${formatConversionPct(funnel.tailored_to_applied)}`,
          },
          {
            label: "Interviewing",
            count: funnel.interviewing,
            ratio: funnel.interviewing / funnel.tailored,
            rate: `Applied to Interviewing ${formatConversionPct(funnel.applied_to_interviewing)}`,
          },
          {
            label: "Offer",
            count: funnel.offer,
            ratio: funnel.offer / funnel.tailored,
            rate: `Interviewing to Offer ${formatConversionPct(funnel.interviewing_to_offer)}`,
          },
        ]
      : [];

  return (
    <>
      <div className="space-y-8 animate-in">
        {/* 1. Header & Quiet Effort Pulse strip */}
        <section className="space-y-4" aria-label="Journey effort summary">
          <div className="flex flex-col sm:flex-row sm:items-end justify-between gap-3">
            <div className="space-y-1.5">
              <h1 className="canto-h1">Your journey</h1>
              <p className="max-w-[65ch] text-[15px] leading-relaxed text-ink-2">
                Every try sharpens the next chapter.
              </p>
            </div>
            <button
              type="button"
              onClick={() => setQuestionBankOpen(true)}
              className="btn btn-secondary btn-sm min-h-9 self-start sm:self-end shrink-0 press-scale"
            >
              <NotePencil weight="regular" className="w-3.5 h-3.5 shrink-0" aria-hidden="true" />
              <span>Question bank</span>
            </button>
          </div>

          <dl
            aria-busy={insightsLoading}
            className="border-y border-line py-3 sm:py-4 grid grid-cols-2 sm:grid-cols-4 gap-3 sm:gap-4"
          >
            {pulseMetrics.map((metric) => (
              <div key={metric.label} className="space-y-1">
                <dt className="text-[13px] text-ink-3">{metric.label}</dt>
                <dd className="text-[18px] font-semibold text-ink tabular-nums leading-snug">
                  {formatMetricCount(metric.value)}
                </dd>
              </div>
            ))}
          </dl>

          {insightsState.error && (
            <InlineAlert
              message={insightsState.error}
              actionLabel="Retry"
              onAction={() => setRetryTick((n) => n + 1)}
            />
          )}
        </section>

        {/* 1c. Quiet follow-up nudges */}
        {overdueFollowups.length > 0 && (
          <section className="space-y-3" aria-labelledby={`${baseId}-followups`}>
            <div className="space-y-1">
              <h2 id={`${baseId}-followups`} className="font-serif text-[18px] font-semibold text-ink">
                Ready for a quick check-in
              </h2>
              <p className="max-w-[65ch] text-[13px] leading-relaxed text-ink-2">
                Applied chapters waiting a week or more. Send a brief note if you want an update.
              </p>
            </div>
            <ul className="divide-y divide-line border-y border-line">
              {overdueFollowups.map((item) => {
                const title = item.title?.trim() || "(untitled posting)";
                return (
                  <li
                    key={item.application_id}
                    className="py-3 flex flex-col sm:flex-row sm:items-center justify-between gap-2.5"
                  >
                    <div className="min-w-0 space-y-0.5">
                      <p className="text-[14px] font-semibold text-ink leading-snug [overflow-wrap:anywhere]">
                        {title}
                      </p>
                      <p className="text-[13px] text-ink-3 tabular-nums">
                        Applied {plural(item.days_since_applied, "day")} ago
                      </p>
                    </div>
                    <button
                      type="button"
                      onClick={() => setFollowupItem(item)}
                      aria-label={`Draft follow-up for ${title} (check-in)`}
                      className="btn btn-secondary btn-sm min-h-9 shrink-0 self-start sm:self-center press-scale"
                    >
                      Draft follow-up
                    </button>
                  </li>
                );
              })}
            </ul>
          </section>
        )}

        {/* 3. Your chapters tracker */}
        <section className="space-y-4" aria-labelledby={`${baseId}-chapters`}>
          <h2 id={`${baseId}-chapters`} ref={chaptersHeadingRef} tabIndex={-1} className="font-serif text-[18px] font-semibold text-ink">
            Your chapters
          </h2>

          <Tabs.Root value={filter} onValueChange={(nextVal) => selectFilterTab(nextVal as JourneyFilter)}>
            <div className="sm:border-b sm:border-line">
              <Tabs.List
                activateOnFocus
                aria-label="Filter chapters by stage"
                className="flex flex-wrap sm:flex-nowrap items-center gap-1.5 sm:gap-1 sm:overflow-x-auto"
              >
                {FILTER_TABS.map((tab) => {
                  const isSelected = filter === tab.id;
                  const count = countForFilterTab(tab.id, insights, allLoadedTotal);
                  return (
                    <Tabs.Tab
                      key={tab.id}
                      id={`${baseId}-tab-${tab.id}`}
                      value={tab.id}
                      aria-controls="journey-chapters-panel"
                      className={`min-h-9 sm:min-h-10 px-2.5 sm:px-3 py-1.5 sm:py-2 inline-flex items-center gap-1.5 text-[13px] whitespace-nowrap rounded-sm2 sm:rounded-none border sm:border-0 sm:border-b-2 transition-none cursor-pointer shrink-0 ${
                        isSelected
                          ? "bg-accent-tint border-accent/35 sm:bg-transparent sm:border-accent text-accent font-semibold"
                          : "bg-raised border-line sm:bg-transparent sm:border-transparent text-ink-2 font-medium [@media(hover:hover)_and_(pointer:fine)]:hover:text-ink"
                      }`}
                    >
                      <span>{tab.label}</span>
                      {count !== null && (
                        <span
                          className={`tabular-nums text-[13px] ${
                            isSelected ? "text-accent sm:text-ink-3" : "text-ink-3"
                          }`}
                        >
                          {formatInt(count)}
                        </span>
                      )}
                    </Tabs.Tab>
                  );
                })}
              </Tabs.List>
            </div>
          </Tabs.Root>

          <div
            id="journey-chapters-panel"
            role="tabpanel"
            aria-labelledby={`${baseId}-tab-${filter}`}
            aria-busy={appsLoading}
            className="space-y-4"
          >
            {appsState.error && (
              <InlineAlert
                message={appsState.error}
                actionLabel="Retry"
                onAction={() => setRetryTick((n) => n + 1)}
              />
            )}

            {appsLoading && appsState.apps.length === 0 ? (
              <p role="status" className="py-6 text-[13px] text-ink-3">
                Loading chapters...
              </p>
            ) : !appsState.error && appsState.apps.length === 0 ? (
              <p className="py-6 text-[13px] text-ink-3 max-w-[65ch] leading-relaxed">
                {filter === "all"
                  ? "No chapters here yet. Paste a job posting in Craft to tailor your first chapter or save one for later."
                  : "No chapters in this stage yet."}
              </p>
            ) : (
              <>
                <ul className="divide-y divide-line">
                  {appsState.apps.map((app, idx) => {
                    const displayTitle = app.title?.trim() || "(untitled posting)";
                    const currentStage = normalizeActiveStage(app.status);
                    const bestScore = clampPercent(app.best_score);
                    const primaryTs = isValidTimestamp(app.last_run_at)
                      ? app.last_run_at
                      : isValidTimestamp(app.updated_at)
                        ? app.updated_at
                        : null;
                    const noteOpen = Boolean(openNotes[app.id]);
                    const savedNote = app.note ?? "";
                    const noteDraft = noteDrafts[app.id] ?? savedNote;
                    const isNoteDirty = noteDraft !== savedNote;
                    const isArmedDelete = armedDeleteId === app.id;
                    const rowError = rowErrors[app.id] ?? null;
                    const useStagger =
                      !hasSwitchedFilter &&
                      idx < 5 &&
                      Boolean(appsState.initialIds?.has(app.id));
                    const isSettling = settlingId === app.id;
                    const noteInputId = `${baseId}-note-${app.id}`;
                    const overdueInfo = overdueById.get(app.id);

                    return (
                      <li
                        key={app.id}
                        className={`py-4 space-y-3 rounded-md2 transition-[background-color] duration-[260ms] ease-[var(--ease-out)] ${
                          useStagger ? "stagger-item" : ""
                        } ${isSettling ? "bg-gold-tint" : ""}`}
                      >
                        <div className="space-y-1.5">
                          <h3 className="text-[15px] font-semibold text-ink leading-snug [overflow-wrap:anywhere]">
                            {displayTitle}
                          </h3>
                          <div className="flex flex-wrap items-center gap-x-3 gap-y-1 text-[13px] text-ink-3 tabular-nums">
                            <span>
                              {app.attempts > 0
                                ? plural(app.attempts, "attempt")
                                : "Saved bookmark"}
                            </span>
                            {bestScore !== null && app.attempts > 0 && (
                              <span className="text-ink-2 font-medium">Best {bestScore}/100</span>
                            )}
                            {primaryTs !== null && (
                              <span>Updated {formatTimestamp(primaryTs)}</span>
                            )}
                            {isValidTimestamp(app.applied_at) && (
                              <span className="text-gold font-medium">
                                Applied {formatTimestamp(app.applied_at)}
                              </span>
                            )}
                            {overdueInfo && (
                              <span className="px-2 py-0.5 rounded-sm2 bg-gold-tint border border-gold-mark/30 text-gold text-[13px] font-medium tabular-nums">
                                Applied {formatInt(overdueInfo.days_since_applied)}d ago
                              </span>
                            )}
                            {app.status === "rejected" && (
                              <span className="px-2 py-0.5 rounded-sm2 bg-inset border border-line text-ink-2 text-[13px]">
                                Closed
                              </span>
                            )}
                            {app.status === "archived" && (
                              <span className="px-2 py-0.5 rounded-sm2 bg-inset border border-line text-ink-3 text-[13px]">
                                Archived
                              </span>
                            )}
                          </div>
                        </div>

                        {/* Interactive Stage Pill Group */}
                        <div
                          role="group"
                          aria-label={`Stage for ${displayTitle}`}
                          className="flex flex-wrap items-center gap-1.5"
                        >
                          {STAGE_PILLS.map((pill) => {
                            const isSelected = currentStage === pill.id;
                            const activeClasses = MILESTONE_STAGES.has(pill.id)
                              ? "bg-gold-tint border-gold-mark/40 text-gold font-semibold"
                              : "bg-accent-tint border-accent/35 text-accent font-semibold";
                            return (
                              <button
                                key={pill.id}
                                type="button"
                                aria-pressed={isSelected}
                                disabled={updatingAppId === app.id}
                                onClick={() => void handleStageChange(app, pill.id)}
                                className={`min-h-9 px-3 py-1 rounded-full border text-[13px] cursor-pointer press-scale transition-[background-color,border-color,color,transform] duration-[200ms] ease-[var(--ease-out)] motion-reduce:transition-none disabled:opacity-60 disabled:cursor-not-allowed ${
                                  isSelected
                                    ? activeClasses
                                    : "bg-raised border-line text-ink-2 [@media(hover:hover)_and_(pointer:fine)]:hover:text-ink [@media(hover:hover)_and_(pointer:fine)]:hover:bg-raised-hover"
                                }`}
                              >
                                {pill.label}
                              </button>
                            );
                          })}
                        </div>

                        {/* Expandable Personal note */}
                        <Collapsible.Root
                          open={noteOpen}
                          onOpenChange={(open) =>
                            setOpenNotes((prev) => ({ ...prev, [app.id]: open }))
                          }
                          className="space-y-1"
                        >
                          <div className="flex flex-wrap items-start gap-x-3 gap-y-1">
                            <Collapsible.Trigger className="group inline-flex items-center gap-1.5 min-h-9 px-2 -ml-2 rounded-sm2 text-[13px] font-medium text-ink-2 [@media(hover:hover)_and_(pointer:fine)]:hover:text-ink [@media(hover:hover)_and_(pointer:fine)]:hover:bg-raised-hover press-scale cursor-pointer shrink-0">
                              <CaretRight
                                weight="bold"
                                aria-hidden="true"
                                className="w-3.5 h-3.5 text-ink-3 transition-transform duration-[180ms] ease-[var(--ease-out)] motion-reduce:transition-none group-aria-expanded:rotate-90"
                              />
                              <NotePencil weight="regular" className="w-3.5 h-3.5 shrink-0" aria-hidden="true" />
                              <span>{noteOpen ? "Hide note" : "Personal note"}</span>
                            </Collapsible.Trigger>
                            {!noteOpen && savedNote.trim() && (
                              <p className="text-[13px] text-ink-3 leading-relaxed max-w-[65ch] line-clamp-2 [overflow-wrap:anywhere] pt-1.5">
                                {savedNote}
                              </p>
                            )}
                          </div>

                          <CantoCollapsiblePanel>
                            <div className="space-y-2 max-w-[65ch] pt-1.5">
                              <label htmlFor={noteInputId} className="field-label mb-1">
                                Personal note
                              </label>
                              <textarea
                                id={noteInputId}
                                value={noteDraft}
                                onChange={(e) => {
                                  const nextVal = e.target.value;
                                  setNoteDrafts((prev) => ({ ...prev, [app.id]: nextVal }));
                                }}
                                onBlur={() => {
                                  if (noteDraft !== savedNote && savingNoteId !== app.id) {
                                    void handleSaveNote(app, noteDraft);
                                  }
                                }}
                                placeholder="Why I like this role or next follow-up"
                                maxLength={1000}
                                rows={3}
                                className="input text-[13px] leading-relaxed"
                              />
                              <div className="flex flex-wrap items-center justify-between gap-2">
                                <span className="text-[13px] text-ink-3 tabular-nums">
                                  {formatInt(noteDraft.length)} / 1,000
                                </span>
                                <button
                                  type="button"
                                  disabled={savingNoteId === app.id || !isNoteDirty}
                                  onClick={() => void handleSaveNote(app, noteDraft)}
                                  className="btn btn-secondary btn-sm min-h-9"
                                >
                                  {savingNoteId === app.id ? "Saving..." : "Save note"}
                                </button>
                              </div>
                            </div>
                          </CantoCollapsiblePanel>
                        </Collapsible.Root>

                        {/* Row actions */}
                        <div className="flex flex-wrap items-center gap-2 pt-0.5">
                          {app.attempts === 0 ? (
                            <button
                              type="button"
                              disabled={busyActions.has(`craft-${app.id}`)}
                              onClick={() =>
                                void runRowAction(
                                  app.id,
                                  `craft-${app.id}`,
                                  "Could not open chapter in Craft.",
                                  (detail) => onCraftSavedChapter(detail),
                                )
                              }
                              className="btn btn-primary btn-sm min-h-9"
                            >
                              <ArrowRight weight="bold" className="w-3.5 h-3.5 shrink-0" aria-hidden="true" />
                              <span>
                                {busyActions.has(`craft-${app.id}`)
                                  ? "Opening..."
                                  : "Craft this chapter"}
                              </span>
                            </button>
                          ) : (
                            <>
                              <button
                                type="button"
                                disabled={busyActions.has(`pocket-${app.id}`)}
                                onClick={() =>
                                  void runRowAction(
                                    app.id,
                                    `pocket-${app.id}`,
                                    "Could not load interview notes.",
                                    (detail) => setPocketApp(detail),
                                  )
                                }
                                className="btn btn-secondary btn-sm min-h-9"
                              >
                                <span>
                                  {busyActions.has(`pocket-${app.id}`)
                                    ? "Loading..."
                                    : "Open interview pocket card"}
                                </span>
                              </button>
                              <button
                                type="button"
                                disabled={busyActions.has(`resume-pdf-${app.id}`)}
                                onClick={() => handleDownloadRunPdf(app, "resume-pdf")}
                                className="btn btn-secondary btn-sm min-h-9"
                              >
                                <DownloadSimple weight="regular" className="w-3.5 h-3.5 shrink-0" aria-hidden="true" />
                                <span>Resume PDF</span>
                              </button>
                              <button
                                type="button"
                                disabled={busyActions.has(`cover-pdf-${app.id}`)}
                                onClick={() => handleDownloadRunPdf(app, "cover-pdf")}
                                className="btn btn-secondary btn-sm min-h-9"
                              >
                                <DownloadSimple weight="regular" className="w-3.5 h-3.5 shrink-0" aria-hidden="true" />
                                <span>Cover PDF</span>
                              </button>
                            </>
                          )}

                          <button
                            type="button"
                            disabled={busyActions.has(`debrief-${app.id}`)}
                            onClick={() =>
                              void runRowAction(
                                app.id,
                                `debrief-${app.id}`,
                                "Could not open interview debrief.",
                                (detail) => setDebriefApp(detail),
                              )
                            }
                            aria-label={`Log debrief for ${displayTitle}`}
                            className="btn btn-secondary btn-sm min-h-9 press-scale"
                          >
                            <NotePencil weight="regular" className="w-3.5 h-3.5 shrink-0" aria-hidden="true" />
                            <span>
                              {busyActions.has(`debrief-${app.id}`) ? "Opening..." : "Log debrief"}
                            </span>
                          </button>

                          {overdueInfo && (
                            <button
                              type="button"
                              onClick={() => setFollowupItem(overdueInfo)}
                              aria-label={`Draft follow-up for ${displayTitle}`}
                              className="btn btn-secondary btn-sm min-h-9 press-scale"
                            >
                              <span>Draft follow-up</span>
                            </button>
                          )}

                          {app.status === "archived" ? (
                            <button
                              type="button"
                              disabled={updatingAppId === app.id}
                              onClick={() =>
                                void handleStageChange(app, app.attempts > 0 ? "tailored" : "saved")
                              }
                              className="btn btn-ghost btn-sm min-h-9"
                            >
                              <ArrowCounterClockwise weight="regular" className="w-3.5 h-3.5 shrink-0" aria-hidden="true" />
                              <span>Restore</span>
                            </button>
                          ) : (
                            <button
                              type="button"
                              disabled={updatingAppId === app.id}
                              onClick={() => void handleStageChange(app, "archived")}
                              className="btn btn-ghost btn-sm min-h-9"
                            >
                              <Archive weight="regular" className="w-3.5 h-3.5 shrink-0" aria-hidden="true" />
                              <span>Archive</span>
                            </button>
                          )}

                          {isArmedDelete ? (
                            <div className="inline-flex items-center gap-1.5">
                              <button
                                type="button"
                                disabled={deletingAppId === app.id}
                                onClick={() => void handleDelete(app)}
                                aria-label={`Confirm delete ${displayTitle}`}
                                className="btn btn-danger-primary btn-sm min-h-9"
                              >
                                {deletingAppId === app.id ? "Deleting..." : "Delete?"}
                              </button>
                              <button
                                type="button"
                                disabled={deletingAppId === app.id}
                                onClick={() => setArmedDeleteId(null)}
                                className="btn btn-ghost btn-sm min-h-9"
                              >
                                Cancel
                              </button>
                            </div>
                          ) : (
                            <button
                              type="button"
                              onClick={() => setArmedDeleteId(app.id)}
                              aria-label={`Delete ${displayTitle}`}
                              className="btn btn-ghost btn-sm min-h-9 text-ink-3 [@media(hover:hover)_and_(pointer:fine)]:hover:text-danger"
                            >
                              <Trash weight="regular" className="w-3.5 h-3.5 shrink-0" aria-hidden="true" />
                              <span>Delete</span>
                            </button>
                          )}
                        </div>

                        {rowError && <InlineAlert message={rowError} />}
                      </li>
                    );
                  })}
                </ul>

                <div className="flex flex-wrap items-center justify-between gap-3 pt-3 border-t border-line text-[13px] text-ink-3 tabular-nums">
                  <span>
                    Showing {formatInt(appsState.apps.length)} of {formatInt(appsState.totalItems)}
                  </span>
                  {appsState.hasMore && (
                    <button
                      type="button"
                      disabled={loadingMore}
                      onClick={() => void handleLoadMore()}
                      className="btn btn-secondary btn-sm min-h-9"
                    >
                      {loadingMore ? "Loading..." : "Load more"}
                    </button>
                  )}
                </div>

                {loadMoreError && <InlineAlert message={loadMoreError} />}
              </>
            )}
          </div>
        </section>
        {/* 1b. Cumulative stage conversion funnel */}
        {funnelRows.length > 0 && (
          <section className="space-y-4" aria-labelledby={`${baseId}-funnel`}>
            <div className="space-y-1">
              <h2 id={`${baseId}-funnel`} className="font-serif text-[18px] font-semibold text-ink">
                Stage conversion
              </h2>
              <p className="max-w-[65ch] text-[13px] leading-relaxed text-ink-2">
                Cumulative active chapters that have reached each stage.
              </p>
            </div>
            <ul className="space-y-3 border-t border-line pt-3">
              {funnelRows.map((row) => (
                <li key={row.label} className="space-y-1.5">
                  <div className="flex flex-wrap items-baseline justify-between gap-x-3 gap-y-1">
                    <span className="text-[13px] font-semibold text-ink">
                      {row.label}
                    </span>
                    <div className="flex flex-wrap items-baseline gap-x-3 gap-y-0.5 text-[13px] tabular-nums">
                      {row.rate && (
                        <span className="text-ink-3">{row.rate}</span>
                      )}
                      <span className="font-semibold text-ink">
                        {formatInt(row.count)}
                      </span>
                    </div>
                  </div>
                  <div
                    aria-hidden="true"
                    className="h-1.5 w-full rounded-full bg-inset overflow-hidden"
                  >
                    <div
                      className="h-full w-full origin-left rtl:origin-right rounded-full bg-accent transition-transform duration-[260ms] ease-[var(--ease-out)] motion-reduce:transition-none"
                      style={{ transform: `scaleX(${Math.max(0, Math.min(1, row.ratio))})` }}
                    />
                  </div>
                </li>
              ))}
            </ul>
            {diagnostic && (
              <div
                className={`rounded-md2 border p-4 flex flex-col sm:flex-row sm:items-center justify-between gap-3 ${
                  isBottleneck
                    ? "border-warn/30 bg-warn-tint"
                    : "border-line bg-inset"
                }`}
              >
                <div className="space-y-1 max-w-[65ch]">
                  <p className="text-[14px] font-semibold text-ink">
                    {diagnostic.headline}
                  </p>
                  <p className="text-[13px] text-ink-2 leading-relaxed">
                    {diagnostic.explanation}
                  </p>
                </div>
                <button
                  type="button"
                  onClick={handleDiagnosticAction}
                  className="btn btn-secondary min-h-10 shrink-0 self-start sm:self-center"
                >
                  <span>{diagnostic.next_action_label}</span>
                  <ArrowRight weight="bold" className="w-3.5 h-3.5 shrink-0" aria-hidden="true" />
                </button>
              </div>
            )}
          </section>
        )}

        {/* 2. What your field is asking for */}
        <section className="space-y-4" aria-labelledby={`${baseId}-field-gaps`}>
          <div className="flex flex-col sm:flex-row sm:items-end justify-between gap-2.5">
            <div className="space-y-1">
              <h2 id={`${baseId}-field-gaps`} className="font-serif text-[18px] font-semibold text-ink">
                What your field is asking for
              </h2>
              <p className="max-w-[65ch] text-[13px] leading-relaxed text-ink-2">
                Skills that come up most often across your target roles, checked against your Proof Vault.
              </p>
            </div>
            <button
              type="button"
              onClick={() => setGapPlannerState({ open: true, skill: null, exampleRoles: [] })}
              className="btn btn-secondary btn-sm min-h-9 self-start sm:self-end shrink-0"
            >
              <span>Skill planner</span>
            </button>
          </div>

          {fieldGaps.length === 0 ? (
            <p className="text-[13px] text-ink-3 max-w-[65ch] leading-relaxed py-2">
              {insightsLoading
                ? "Checking your recent chapters for recurring role skills..."
                : "No recurring role gaps recorded yet. Craft a few chapters and Canto will highlight what your target roles ask for most."}
            </p>
          ) : (
            <ul className="divide-y divide-line border-t border-line">
              {fieldGaps.map((gap) => {
                const roleCount =
                  Number.isFinite(gap.role_count) && gap.role_count > 0 ? gap.role_count : 0;
                const ratio = Math.max(0, Math.min(1, roleCount / maxRoleCount));
                const exampleRoles = gap.example_roles.slice(0, 3).filter(Boolean);
                return (
                  <li
                    key={gap.skill}
                    className="py-3.5 flex flex-col sm:flex-row sm:items-center justify-between gap-3"
                  >
                    <div className="min-w-0 flex-1 space-y-1.5">
                      <div className="flex flex-wrap items-baseline justify-between gap-x-3 gap-y-1">
                        <span className="text-[15px] font-semibold text-ink [overflow-wrap:anywhere]">
                          {gap.skill}
                        </span>
                        <span className="text-[13px] text-ink-3 tabular-nums shrink-0">
                          Asked in {plural(roleCount, "role")}
                        </span>
                      </div>

                      <div
                        aria-hidden="true"
                        className="h-1.5 w-full rounded-full bg-inset overflow-hidden"
                      >
                        <div
                          className="h-full w-full origin-left rtl:origin-right rounded-full bg-accent transition-transform duration-[260ms] ease-[var(--ease-out)] motion-reduce:transition-none"
                          style={{ transform: `scaleX(${ratio})` }}
                        />
                      </div>

                      {exampleRoles.length > 0 && (
                        <p className="text-[13px] text-ink-3 leading-snug max-w-[65ch] [overflow-wrap:anywhere]">
                          Seen in: {exampleRoles.join(" · ")}
                        </p>
                      )}
                    </div>

                    <div className="shrink-0 self-start sm:self-center">
                      {gap.covered_in_vault ? (
                        <span className="inline-flex items-center gap-1.5 px-2.5 py-1 rounded-full bg-ok-tint border border-ok/25 text-[13px] font-semibold text-ok">
                          <Check weight="bold" className="w-3.5 h-3.5 shrink-0" aria-hidden="true" />
                          <span>Covered in your Vault</span>
                        </span>
                      ) : (
                        <div className="flex flex-wrap items-center gap-2">
                          <button
                            type="button"
                            onClick={() =>
                              setGapPlannerState({
                                open: true,
                                skill: gap.skill,
                                exampleRoles,
                              })
                            }
                            aria-label={`Plan project for ${gap.skill}`}
                            className="btn btn-primary btn-sm min-h-9"
                          >
                            <span>Plan project</span>
                          </button>
                          <button
                            type="button"
                            onClick={() => onAddProofForSkill(gap.skill)}
                            className="btn btn-secondary btn-sm min-h-9"
                          >
                            <Plus weight="bold" className="w-3.5 h-3.5 shrink-0" aria-hidden="true" />
                            <span>Add proof to Vault</span>
                          </button>
                        </div>
                      )}
                    </div>
                  </li>
                );
              })}
            </ul>
          )}
        </section>

      </div>

      <InterviewPocketModal
        app={pocketApp}
        onClose={() => setPocketApp(null)}
        onOpenDebrief={(detail) => {
          setPocketApp(null);
          setDebriefApp(detail);
        }}
        onApplicationUpdated={(updated) => {
          setAppsState((prev) => ({
            ...prev,
            apps: prev.apps.map((item) =>
              item.id === updated.id
                ? { ...item, company_values: updated.company_values, updated_at: updated.updated_at }
                : item,
            ),
          }));
          const cached = detailCacheRef.current.get(updated.id);
          if (cached) {
            detailCacheRef.current.set(updated.id, {
              ...cached,
              company_values: updated.company_values,
              updated_at: updated.updated_at,
            });
          }
          setPocketApp((cur) =>
            cur && cur.id === updated.id
              ? { ...cur, company_values: updated.company_values, updated_at: updated.updated_at }
              : cur,
          );
        }}
      />

      {debriefApp && (
        <Suspense fallback={null}>
          <InterviewDebriefModal
            app={debriefApp}
            onClose={() => setDebriefApp(null)}
            onDebriefsChanged={() => {
              if (onJourneyChanged) {
                onJourneyChanged();
              } else {
                void refreshInsightsQuietly();
              }
            }}
            onNotify={onNotify}
          />
        </Suspense>
      )}

      {questionBankOpen && (
        <Suspense fallback={null}>
          <QuestionBankDrawer
            open={questionBankOpen}
            onClose={() => setQuestionBankOpen(false)}
            onQuestionsUpdated={() => {
              if (onJourneyChanged) {
                onJourneyChanged();
              } else {
                void refreshInsightsQuietly();
              }
            }}
          />
        </Suspense>
      )}

      {gapPlannerState.open && (
        <Suspense fallback={null}>
          <GapPlannerDrawer
            open
            initialSkill={gapPlannerState.skill}
            initialExampleRoles={gapPlannerState.exampleRoles}
            onClose={() => setGapPlannerState({ open: false, skill: null, exampleRoles: [] })}
            onPlanGraduated={() => {
              if (onJourneyChanged) {
                onJourneyChanged();
              } else {
                void refreshInsightsQuietly();
              }
            }}
          />
        </Suspense>
      )}

      {followupItem && (
        <FollowupDraftModal
          item={followupItem}
          onClose={() => setFollowupItem(null)}
        />
      )}
    </>
  );
};

export default JourneyView;
