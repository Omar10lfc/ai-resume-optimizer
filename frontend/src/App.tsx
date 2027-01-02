import { lazy, Suspense, useCallback, useEffect, useRef, useState } from "react";
import { Header } from "./components/Header";
import { StepTimeline } from "./components/StepTimeline";
import { InputSection, type JobMeta } from "./components/InputSection";
import type { HumanReviewSubmitMeta } from "./components/HumanReviewModal";
import { ErrorState } from "./components/ErrorState";
import { MotionRoot } from "./components/MotionRoot";
import { ToastStack } from "./components/ToastStack";
import { useToasts } from "./lib/useToasts";
import { isOnboarded } from "./lib/onboarding";
import {
  parseGapSkills,
  appendConfirmedGapEvidence,
  resolveVaultDraftAction,
  type CreatedVaultDraftRef,
} from "./lib/gaps";
import { plural } from "./lib/format";
import {
  applyReminderDismiss,
  applyReminderSnooze,
  readCareerLogReminder,
  shouldShowCareerLogReminder,
  writeCareerLogReminder,
  type CareerLogReminderState,
} from "./lib/bragTimeline";
import {
  isExtension,
  readSessionValue,
  readWebValue,
  removeStorageValues,
  writeSessionValue,
  writeStorageValue,
} from "./lib/storage";
import {
  ACTIVE_JOB_KEY,
  clearActiveSession,
  readActiveSession,
  resolveReattachAction,
  writeActiveSession,
} from "./lib/sessionReattach";
import { Skeleton, ReviewSkeleton, ResultsSkeleton } from "./components/Skeleton";
import {
  ApiError,
  getLocalVaultSourcesByIds,
  getSettings,
  isStatelessBackend,
  recordLocalRunForStateless,
  runStep1,
  runStep2,
  serializeTriagePrefsForStep1,
  checkProviderHealth,
  fetchRunStatus,
  fetchJourneyInsights,
  fetchResumeProfiles,
  createApplicationBookmark,
  createVaultItem,
  updateVaultItem,
  type BackendStorageMode,
  type ProviderHealth,
} from "./api";
import { classifyError, type ErrorInfo } from "./lib/errors";
import type {
  ApplicationDetail,
  InsightsRange,
  PipelineStage,
  ResumeProfile,
  OptimizationResult,
  GapTriageItem,
  ReviewDecisions,
  ServerGapItem,
  TriageFlag,
  WorkspaceSpace,
} from "./types";
import { FileText, WarningCircle, X } from "@phosphor-icons/react";

const HumanReviewModal = lazy(() =>
  import("./components/HumanReviewModal").then((m) => ({ default: m.HumanReviewModal })),
);
const ResultsDashboard = lazy(() =>
  import("./components/ResultsDashboard").then((m) => ({ default: m.ResultsDashboard })),
);
const Onboarding = lazy(() =>
  import("./components/Onboarding").then((m) => ({ default: m.Onboarding })),
);
const FormHelperPanel = lazy(() =>
  import("./components/FormHelperPanel").then((m) => ({ default: m.FormHelperPanel })),
);
const JourneyView = lazy(() => import("./components/JourneyView"));
const VaultView = lazy(() => import("./components/VaultView"));
const InsightsView = lazy(() => import("./components/InsightsView"));
const SettingsModal = lazy(() =>
  import("./components/SettingsModal").then((m) => ({ default: m.SettingsModal })),
);
const PrivacyTermsPage = lazy(() =>
  import("./PrivacyTermsPage").then((m) => ({ default: m.PrivacyTermsPage })),
);
const ZeroToOneBuilder = lazy(() => import("./components/ZeroToOneBuilder"));
const MasterProfilesPanel = lazy(() => import("./components/MasterProfilesPanel"));
const GrowthDiffModal = lazy(() => import("./components/GrowthDiffModal"));

const RESUME_SAVE_DEBOUNCE_MS = 500;

interface PersistedActiveJob {
  jobMode: "text" | "url";
  jobText: string;
  jobUrl: string;
  jobMeta: JobMeta | null;
}

function hasValidJobContext(
  job: Pick<PersistedActiveJob, "jobMode" | "jobText" | "jobUrl">,
): boolean {
  return (job.jobMode === "url" ? job.jobUrl : job.jobText).trim().length > 0;
}

function parsePersistedActiveJob(raw: string): PersistedActiveJob | null {
  if (!raw.trim()) return null;
  try {
    const parsed: unknown = JSON.parse(raw);
    if (!parsed || typeof parsed !== "object" || Array.isArray(parsed)) return null;
    const obj = parsed as Record<string, unknown>;
    const jobMode: "text" | "url" = obj.jobMode === "url" ? "url" : "text";
    const jobText = typeof obj.jobText === "string" ? obj.jobText : "";
    const jobUrl = typeof obj.jobUrl === "string" ? obj.jobUrl : "";
    let jobMeta: JobMeta | null = null;
    if (obj.jobMeta && typeof obj.jobMeta === "object" && !Array.isArray(obj.jobMeta)) {
      const meta = obj.jobMeta as Record<string, unknown>;
      jobMeta = {
        title: typeof meta.title === "string" ? meta.title : "",
        company: typeof meta.company === "string" ? meta.company : "",
      };
    }
    return { jobMode, jobText, jobUrl, jobMeta };
  } catch {
    return null;
  }
}

function currentEpochMs(): number {
  return Date.now();
}

function mintIdempotencyKey(): string {
  return typeof crypto !== "undefined" && typeof crypto.randomUUID === "function"
    ? crypto.randomUUID()
    : `idem-${currentEpochMs()}-${Math.random().toString(36).slice(2, 10)}`;
}

function claimStepIntentKey(
  ref: { current: { fingerprint: string; key: string } | null },
  fingerprint: string,
  freshIntent = false,
): string {
  if (!freshIntent && ref.current && ref.current.fingerprint === fingerprint) {
    return ref.current.key;
  }
  const key = mintIdempotencyKey();
  ref.current = { fingerprint, key };
  return key;
}

function SpaceSkeleton({ label }: { label: string }) {
  return (
    <div className="panel p-6 sm:p-8 space-y-4" role="status" aria-busy="true" aria-label={label}>
      <Skeleton className="h-7 w-48" />
      <Skeleton className="h-4 w-full max-w-xl" />
      <div className="grid grid-cols-1 sm:grid-cols-2 gap-3 pt-2">
        <Skeleton className="h-24 w-full" />
        <Skeleton className="h-24 w-full" />
      </div>
    </div>
  );
}

export function App() {
  const [activeSpace, setActiveSpace] = useState<WorkspaceSpace>("craft");
  const [savedApplicationId, setSavedApplicationId] = useState<number | null>(null);
  const [savedChapterTitle, setSavedChapterTitle] = useState<string | null>(null);
  const [savedCompanyValues, setSavedCompanyValues] = useState<string>("");
  const [storageMode, setStorageMode] = useState<BackendStorageMode>("local_sqlite");
  const storageModeRef = useRef<BackendStorageMode>("local_sqlite");
  const healthReqSeqRef = useRef(0);
  const [isSavingBookmark, setIsSavingBookmark] = useState(false);
  const [createdVaultDraft, setCreatedVaultDraft] = useState<CreatedVaultDraftRef | null>(null);
  const createdVaultDraftRef = useRef<CreatedVaultDraftRef | null>(null);
  const pendingStep2MetaRef = useRef<HumanReviewSubmitMeta | null>(null);
  const [vaultDraftSkill, setVaultDraftSkill] = useState<string | null>(null);
  const [reviewPacketRange, setReviewPacketRange] = useState<InsightsRange | null>(null);
  const [journeyRefreshToken, setJourneyRefreshToken] = useState<number>(0);
  const [openQuestionBankToken, setOpenQuestionBankToken] = useState<number>(0);
  const [reminderState, setReminderState] = useState<CareerLogReminderState | null>(null);
  const [reminderReloadTick, setReminderReloadTick] = useState(0);
  const [journeyCount, setJourneyCount] = useState<number | undefined>(undefined);
  const [vaultCount, setVaultCount] = useState<number | undefined>(undefined);
  const [healthBannerDismissed, setHealthBannerDismissed] = useState<boolean>(false);
  const [reattachPrompt, setReattachPrompt] = useState<{ missingSkills: string } | null>(null);

  const [healthOk, setHealthOk] = useState<boolean | null>(null);
  const [healthMessage, setHealthMessage] = useState<string | null>(null);
  const [urlImport, setUrlImport] = useState<{
    enabled: boolean;
    allowedDomains: string[];
  } | null>(null);
  // Item 8: edge limits (resume/job/notes chars, pipeline timeout) from health.
  const [providerLimits, setProviderLimits] = useState<ProviderHealth["limits"]>(undefined);
  // Item 5: Privacy & terms page (reachable from the footer link).
  const [privacyOpen, setPrivacyOpen] = useState(false);
  const [stage, setStage] = useState<PipelineStage>("idle");
  const [statusMessage, setStatusMessage] = useState<string>("");
  const [errorInfo, setErrorInfo] = useState<ErrorInfo | null>(null);
  const [warningMessage, setWarningMessage] = useState<string | null>(null);
  // Graph node ids in arrival order, fed by status events carrying a node id
  // (drives the pipeline timeline without prose-sniffing status messages)
  const [nodeLog, setNodeLog] = useState<string[]>([]);
  const lastNodeRef = useRef<string | null>(null);
  const [lastEventAt, setLastEventAt] = useState<number | null>(null);
  const [failedNode, setFailedNode] = useState<string | null>(null);
  const [whichStepFailed, setWhichStepFailed] = useState<1 | 2 | null>(null);

  const [session, setSession] = useState<string>("");
  const [jobMode, setJobMode] = useState<"text" | "url">("text");
  const [jobText, setJobText] = useState<string>("");
  const [jobUrl, setJobUrl] = useState<string>("");
  const [jobMeta, setJobMeta] = useState<JobMeta | null>(null);

  // Web SPA restore (localStorage): read once as initial state. The extension
  // equivalent restores via chrome.storage in the mount effect below.
  const savedWebResume = readWebValue("saved_resume_text");
  const [resumeMode, setResumeMode] = useState<"upload" | "paste">(savedWebResume ? "paste" : "upload");
  const [resumeText, setResumeText] = useState<string>(savedWebResume);
  const [resumeFile, setResumeFile] = useState<File | null>(null);

  const [missingSkills, setMissingSkills] = useState<string>("");
  const [userNotes, setUserNotes] = useState<string>(readWebValue("pending_optimizer_notes"));
  // Round 14: the resume look (classic | serif | modern) - a per-run input
  // to step 2, persisted as a preference.
  const [resumeTheme, setResumeTheme] = useState<string>(readWebValue("resume_theme") || "classic");
  const [targetPages, setTargetPages] = useState<number>(0);
  // True after the scan produced gap chips; false when the zero-gap
  // straight-through path skips the review dialog entirely.
  const [reviewOpen, setReviewOpen] = useState<boolean>(false);
  const [gapTriage, setGapTriage] = useState<GapTriageItem[]>([]);
  const [triageFlags, setTriageFlags] = useState<TriageFlag[]>([]);
  const [gapItems, setGapItems] = useState<ServerGapItem[]>([]);
  const reviewDecisionsRef = useRef<ReviewDecisions | null>(null);

  const [result, setResult] = useState<OptimizationResult | null>(null);
  const [isSettingsOpen, setIsSettingsOpen] = useState<boolean>(false);
  const [settingsFocusSection, setSettingsFocusSection] = useState<"triage" | null>(null);
  const openSettings = (section?: "triage") => {
    setSettingsFocusSection(section ?? null);
    setIsSettingsOpen(true);
  };
  const closeSettings = () => {
    setIsSettingsOpen(false);
    setSettingsFocusSection(null);
  };
  const [showForm, setShowForm] = useState(true);

  const [onboardingOpen, setOnboardingOpen] = useState(false);
  const [zeroToOneOpen, setZeroToOneOpen] = useState(false);
  const [resumeProfiles, setResumeProfiles] = useState<ResumeProfile[]>([]);
  const [activeProfileId, setActiveProfileId] = useState<number | null>(null);
  const [profilesPanelOpen, setProfilesPanelOpen] = useState(false);
  const [growthDiffProfile, setGrowthDiffProfile] = useState<ResumeProfile | null>(null);
  const [profilesRefreshToken, setProfilesRefreshToken] = useState(0);
  const { toasts, push, dismiss } = useToasts();

  const resultsRef = useRef<HTMLDivElement>(null);

  // Intent-scoped Idempotency-Keys: preserved for retries/double-clicks of the
  // same submission intent, refreshed automatically if inputs change, after
  // completion, on Reset, or when the user explicitly clicks Retry.
  const step1IntentRef = useRef<{ fingerprint: string; key: string } | null>(null);
  const step2IntentRef = useRef<{ fingerprint: string; key: string } | null>(null);

  // Latest resume input (text/mode/file) for storage callbacks, which run
  // after the mount effect ([]) and would otherwise see stale state closures.
  const latestResumeRef = useRef({ text: "", mode: "upload" as "upload" | "paste", file: null as File | null });
  const latestJobRef = useRef<PersistedActiveJob>({
    jobMode: "text",
    jobText: "",
    jobUrl: "",
    jobMeta: null,
  });
  const userActedRef = useRef(false);

  // Becomes true once a meaningful resume text has been persisted, so actively
  // clearing the resume later purges the stale saved copy (without racing the
  // storage.get restore that happens on mount).
  const savedResumeOnceRef = useRef(false);

  // Latest user notes for closures that must not depend on committed state
  // (the zero-gap auto-run path fires from a step-1 stream callback).
  const userNotesRef = useRef(userNotes);
  const reviewOpenRef = useRef(reviewOpen);
  const isProcessingRef = useRef(false);
  const activeRunAbortRef = useRef<AbortController | null>(null);
  const runGenRef = useRef(0);
  const clearRunStateRef = useRef<() => void>(() => {});

  useEffect(() => {
    userNotesRef.current = userNotes;
  }, [userNotes]);
  useEffect(() => {
    reviewOpenRef.current = reviewOpen;
  }, [reviewOpen]);
  useEffect(() => {
    isProcessingRef.current = stage === "step1_running" || stage === "step2_running";
  }, [stage]);

  const cancelActiveRun = useCallback(() => {
    runGenRef.current += 1;
    activeRunAbortRef.current?.abort();
    activeRunAbortRef.current = null;
  }, []);

  useEffect(() => cancelActiveRun, [cancelActiveRun]);

  // Persist the optimizer context (chrome.storage.local / localStorage),
  // debounced like the resume vault. Purged by Reset, the Settings eraser,
  // and by actively clearing the text.
  const notesStoredOnceRef = useRef(false);
  useEffect(() => {
    if (userNotes.trim() !== "") {
      notesStoredOnceRef.current = true;
    } else if (notesStoredOnceRef.current && userNotes === "") {
      notesStoredOnceRef.current = false;
      void removeStorageValues(["pendingUserNotes"], ["pending_optimizer_notes"]);
      return;
    }
    if (userNotes.trim() === "") return;

    const t = setTimeout(
      () => void writeStorageValue("pendingUserNotes", "pending_optimizer_notes", userNotes),
      RESUME_SAVE_DEBOUNCE_MS,
    );
    return () => clearTimeout(t);
  }, [userNotes]);

  // Round 14: the look preference survives reloads (immediate - a tiny
  // string, no debounce). Never purged by Settings · Reset: it is a look
  // preference, not per-application content.
  useEffect(() => {
    void writeStorageValue("resumeTheme", "resume_theme", resumeTheme);
  }, [resumeTheme]);

  useEffect(() => {
    latestResumeRef.current = { text: resumeText, mode: resumeMode, file: resumeFile };
  }, [resumeText, resumeMode, resumeFile]);

  useEffect(() => {
    latestJobRef.current = { jobMode, jobText, jobUrl, jobMeta };
  }, [jobMode, jobText, jobUrl, jobMeta]);

  const refreshHealth = useCallback(() => {
    const seq = ++healthReqSeqRef.current;
    checkProviderHealth().then((res) => {
      if (seq !== healthReqSeqRef.current) return;
      setHealthOk(res.ok);
      setHealthMessage(res.message);
      setProviderLimits(res.limits);
      setUrlImport(
        res.url_import
          ? {
              enabled: res.url_import.enabled,
              allowedDomains: res.url_import.allowed_domains ?? [],
            }
          : null,
      );
      if (res.storage && (res.storage.mode === "stateless" || res.storage.mode === "local_sqlite")) {
        if (storageModeRef.current !== res.storage.mode) {
          storageModeRef.current = res.storage.mode;
          setStorageMode(res.storage.mode);
          setSavedApplicationId(null);
          setSavedChapterTitle(null);
          setSavedCompanyValues("");
          setJourneyRefreshToken((n) => n + 1);
        }
      }
      if (res.ok === true) {
        setHealthBannerDismissed(false);
      }
    });
  }, []);

  useEffect(() => {
    let cancelled = false;
    fetchJourneyInsights()
      .then((insights) => {
        if (!cancelled) {
          setJourneyCount(insights.weekly_effort.active_chapters);
          setVaultCount(insights.weekly_effort.stories_total);
        }
      })
      .catch(() => {
        /* backend offline or unconfigured */
      });
    return () => {
      cancelled = true;
    };
  }, [journeyRefreshToken]);

  useEffect(() => {
    let cancelled = false;
    fetchResumeProfiles()
      .then((list) => {
        if (cancelled) return;
        setResumeProfiles(list);
        setActiveProfileId((cur) => (cur !== null && list.some((p) => p.id === cur) ? cur : null));
      })
      .catch(() => {
        /* backend offline or unconfigured */
      });
    return () => {
      cancelled = true;
    };
  }, [profilesRefreshToken, journeyRefreshToken]);

  const handleSelectProfile = (profile: ResumeProfile) => {
    setResumeMode("paste");
    setResumeFile(null);
    setResumeText(profile.resume_text);
    setActiveProfileId(profile.id);
    push("info", `Loaded profile: ${profile.name}`);
  };

  const handleOpenGrowthDiff = (pid: number, profile?: ResumeProfile) => {
    const target = profile ?? resumeProfiles.find((p) => p.id === pid) ?? null;
    if (target) {
      setGrowthDiffProfile(target);
    }
    setProfilesRefreshToken((n) => n + 1);
  };

  const handleProfilesChanged = (updated?: ResumeProfile) => {
    if (updated) {
      const prev = resumeProfiles.find((p) => p.id === updated.id);
      setResumeProfiles((cur) => {
        const exists = cur.some((p) => p.id === updated.id);
        const next = exists
          ? cur.map((p) => (p.id === updated.id ? updated : p))
          : [updated, ...cur];
        return next.map((p) =>
          updated.is_default && p.id !== updated.id ? { ...p, is_default: false } : p,
        );
      });
      if (updated.id === activeProfileId && (!prev || prev.resume_text !== updated.resume_text)) {
        setResumeMode("paste");
        setResumeFile(null);
        setResumeText(updated.resume_text);
      }
      if (growthDiffProfile && growthDiffProfile.id === updated.id) {
        setGrowthDiffProfile(updated);
      }
    }
    setProfilesRefreshToken((n) => n + 1);
  };

  // Poll health on mount; restore saved inputs; listen for scraped jobs; reattach active session
  useEffect(() => {
    let cancelled = false;
    refreshHealth();

    const messageListener = (msg: {
      type?: string;
      job?: { title: string; company: string; description: string };
    }) => {
      if (msg.type === "JOB_DETECTED" && msg.job) {
        chrome.storage?.local?.remove?.(["pendingScrapedJob"]);
        if (isProcessingRef.current) {
          push("warn", "A run is already in progress. Finish it before loading the clipped job posting.");
          return;
        }
        userActedRef.current = true;
        clearRunStateRef.current();
        const nextJobText = msg.job.description || "";
        const nextJobMeta = { title: msg.job.title || "", company: msg.job.company || "" };
        latestJobRef.current = {
          jobMode: "text",
          jobText: nextJobText,
          jobUrl: latestJobRef.current.jobUrl,
          jobMeta: nextJobMeta,
        };
        setSavedApplicationId(null);
        setSavedChapterTitle(null);
        setSavedCompanyValues("");
        setJobText(nextJobText);
        setJobMode("text");
        setJobMeta(nextJobMeta);
        setActiveSpace("craft");
        setShowForm(true);
        push("info", "Clipped job posting into Craft");
      }
    };

    if (isExtension()) {
      chrome.runtime?.onMessage?.addListener(messageListener);
    }

    async function hydrateAndReattach() {
      let restoredHasPasted = false;
      let restoredMode: "upload" | "paste" = "upload";

      if (isExtension()) {
        const data = await new Promise<Record<string, unknown>>((resolve) => {
          chrome.storage.local.get(
            ["savedResumeText", "pendingScrapedJob", "onboardedAt", "pendingUserNotes", "resumeTheme"],
            (items) => resolve((items as Record<string, unknown>) ?? {}),
          );
        });
        if (cancelled) return;

        const current = latestResumeRef.current;
        const savedExtResume =
          typeof data.savedResumeText === "string" ? data.savedResumeText : "";
        restoredHasPasted = current.text.trim().length > 0;
        restoredMode = current.mode;

        if (savedExtResume && !current.text && !current.file) {
          setResumeText(savedExtResume);
          setResumeMode("paste");
          restoredHasPasted = savedExtResume.trim().length > 0;
          restoredMode = "paste";
          push("info", "Picked up your saved resume from this browser. Erase it any time in Settings.");
        }
        const savedNotes =
          typeof data.pendingUserNotes === "string" ? data.pendingUserNotes : "";
        if (savedNotes && !(userNotesRef.current || "").trim()) {
          setUserNotes(savedNotes);
          push("info", "Restored your optimization notes from this browser. Erase them in Settings.");
        }
        if (typeof data.resumeTheme === "string" && data.resumeTheme) {
          setResumeTheme(data.resumeTheme);
        }
        if (data.pendingScrapedJob && typeof data.pendingScrapedJob === "object") {
          userActedRef.current = true;
          const scraped = data.pendingScrapedJob as {
            title?: unknown;
            company?: unknown;
            description?: unknown;
          };
          const nextJobText = typeof scraped.description === "string" ? scraped.description : "";
          const nextJobMeta = {
            title: typeof scraped.title === "string" ? scraped.title : "",
            company: typeof scraped.company === "string" ? scraped.company : "",
          };
          latestJobRef.current = {
            jobMode: "text",
            jobText: nextJobText,
            jobUrl: latestJobRef.current.jobUrl,
            jobMeta: nextJobMeta,
          };
          setSavedApplicationId(null);
          setSavedChapterTitle(null);
          setSavedCompanyValues("");
          setJobText(nextJobText);
          setJobMode("text");
          setJobMeta(nextJobMeta);
          chrome.storage.local.remove(["pendingScrapedJob"]);
          void clearActiveSession();
        }
        if (!data.onboardedAt) {
          setOnboardingOpen(true);
        }
      } else {
        const webResume = readWebValue("saved_resume_text");
        restoredHasPasted = webResume.trim().length > 0;
        restoredMode = webResume ? "paste" : "upload";
        const done = await isOnboarded();
        if (!cancelled && !done) {
          setOnboardingOpen(true);
        }
      }

      if (cancelled || userActedRef.current) return;
      const activeSession = await readActiveSession();
      if (cancelled || userActedRef.current || !activeSession) return;

      let snapshot;
      try {
        snapshot = await fetchRunStatus(activeSession);
      } catch {
        if (!cancelled) {
          void clearActiveSession();
        }
        return;
      }
      if (cancelled || userActedRef.current) return;

      const action = resolveReattachAction(snapshot, {
        hasPastedResume: restoredHasPasted,
        resumeMode: restoredMode,
      });

      let hasJobContext = hasValidJobContext(latestJobRef.current);
      if (action.kind === "restore_review" || action.kind === "prompt_reattach_file") {
        const savedJob = parsePersistedActiveJob(await readSessionValue(ACTIVE_JOB_KEY));
        if (cancelled || userActedRef.current) return;
        const currentJob = latestJobRef.current;
        const currentIsBlank = !currentJob.jobText.trim() && !currentJob.jobUrl.trim();
        if (savedJob && currentIsBlank) {
          latestJobRef.current = savedJob;
          setJobMode(savedJob.jobMode);
          setJobText(savedJob.jobText);
          setJobUrl(savedJob.jobUrl);
          setJobMeta(savedJob.jobMeta);
          hasJobContext = hasValidJobContext(savedJob);
        }
      }

      switch (action.kind) {
        case "restore_result":
          setSession(action.result.session || snapshot.session);
          setResult(action.result);
          setStage("step2_done");
          setStatusMessage("Restored your latest results.");
          setShowForm(false);
          setReviewOpen(false);
          setReattachPrompt(null);
          setActiveSpace("craft");
          push("info", "Restored your latest results.");
          break;
        case "show_error":
          setSession(snapshot.session);
          setErrorInfo(classifyError({ message: action.message }));
          setStage("idle");
          setActiveSpace("craft");
          void clearActiveSession();
          break;
        case "restore_review":
          setSession(snapshot.session);
          setMissingSkills(action.missingSkills);
          if (!hasJobContext) {
            setShowForm(true);
            setStage("idle");
            setActiveSpace("craft");
            setReattachPrompt({ missingSkills: action.missingSkills });
            break;
          }
          setGapItems([]);
          setGapTriage([]);
          setReviewOpen(true);
          setStage("step1_review");
          setStatusMessage("Gap check restored. Review below to continue.");
          setActiveSpace("craft");
          setReattachPrompt(null);
          break;
        case "prompt_reattach_file":
          setSession(snapshot.session);
          setMissingSkills(action.missingSkills);
          setShowForm(true);
          setStage("idle");
          setActiveSpace("craft");
          setReattachPrompt({ missingSkills: action.missingSkills });
          break;
        case "ignore":
          if (snapshot.status === "superseded") {
            void clearActiveSession();
          }
          break;
      }
    }

    void hydrateAndReattach();

    return () => {
      cancelled = true;
      if (isExtension()) {
        chrome.runtime?.onMessage?.removeListener(messageListener);
      }
    };
  }, [push, refreshHealth]);

  // Auto-save resume text, debounced: chrome.storage.set per keystroke needs
  // avoiding on long documents (each write re-serializes the whole key).
  useEffect(() => {
    const meaningful = resumeText.trim().length > 50;

    if (meaningful) {
      savedResumeOnceRef.current = true;
    } else if (savedResumeOnceRef.current && resumeText.trim() === "") {
      savedResumeOnceRef.current = false;
      void removeStorageValues(["savedResumeText"], ["saved_resume_text"]);
      return; // purged: nothing to save
    }

    if (!meaningful) return;

    const t = setTimeout(
      () => void writeStorageValue("savedResumeText", "saved_resume_text", resumeText),
      RESUME_SAVE_DEBOUNCE_MS,
    );
    return () => clearTimeout(t);
  }, [resumeText]);

  // Smooth scroll to results once Step 2 finishes
  useEffect(() => {
    if (stage === "step2_done" && result) {
      setTimeout(() => {
        resultsRef.current?.scrollIntoView({ behavior: "smooth", block: "start" });
      }, 150);
    }
  }, [stage, result]);

  // Sync Privacy & Terms view to #privacy URL hash on web so Back closes it.
  useEffect(() => {
    if (isExtension()) return;
    const syncPrivacyFromHash = () => {
      setPrivacyOpen(window.location.hash === "#privacy");
    };
    syncPrivacyFromHash();
    window.addEventListener("hashchange", syncPrivacyFromHash);
    window.addEventListener("popstate", syncPrivacyFromHash);
    return () => {
      window.removeEventListener("hashchange", syncPrivacyFromHash);
      window.removeEventListener("popstate", syncPrivacyFromHash);
    };
  }, []);

  const openPrivacy = () => {
    setPrivacyOpen(true);
    if (!isExtension() && window.location.hash !== "#privacy") {
      const url = new URL(window.location.href);
      url.hash = "privacy";
      window.history.pushState(null, "", url.toString());
    }
  };

  const handleSaveZeroToOneResume = (markdown: string) => {
    // shortcut: hook into createResumeProfile() once V2.3-4 ships
    userActedRef.current = true;
    savedResumeOnceRef.current = true;
    setResumeMode("paste");
    setResumeFile(null);
    setActiveProfileId(null);
    setResumeText(markdown);
    void writeStorageValue("savedResumeText", "saved_resume_text", markdown);
    setActiveSpace("craft");
    setShowForm(true);
    setZeroToOneOpen(false);
    push("success", "First resume ready for Step 1.");
  };

  const closePrivacy = () => {
    setPrivacyOpen(false);
    if (!isExtension() && window.location.hash === "#privacy") {
      const url = new URL(window.location.href);
      url.hash = "";
      window.history.pushState(null, "", url.toString());
    }
  };

  const clearRunState = useCallback(() => {
    userActedRef.current = true;
    cancelActiveRun();
    isProcessingRef.current = false;
    reviewOpenRef.current = false;
    setStage("idle");
    setStatusMessage("");
    setErrorInfo(null);
    setWarningMessage(null);
    setNodeLog([]);
    lastNodeRef.current = null;
    setLastEventAt(null);
    setFailedNode(null);
    setWhichStepFailed(null);
    setSession("");
    setMissingSkills("");
    setGapTriage([]);
    setTriageFlags([]);
    setGapItems([]);
    reviewDecisionsRef.current = null;
    step1IntentRef.current = null;
    step2IntentRef.current = null;
    setCreatedVaultDraft(null);
    createdVaultDraftRef.current = null;
    pendingStep2MetaRef.current = null;
    setReviewOpen(false);
    setResult(null);
    setReattachPrompt(null);
    setShowForm(true);
    void clearActiveSession();
  }, [cancelActiveRun]);

  useEffect(() => {
    clearRunStateRef.current = clearRunState;
  }, [clearRunState]);

  const handleSelectSpace = (space: WorkspaceSpace) => {
    userActedRef.current = true;
    if (space !== "journey") {
      setOpenQuestionBankToken(0);
    }
    setActiveSpace(space);
  };

  const handleReset = () => {
    userActedRef.current = true;
    clearRunState();
    setUserNotes("");
    setSavedApplicationId(null);
    setSavedChapterTitle(null);
    setSavedCompanyValues("");
  };

  const handleCraftSavedChapter = (app: ApplicationDetail) => {
    userActedRef.current = true;
    clearRunState();
    setJobText(app.job_text);
    setJobMode("text");
    setJobMeta({ title: app.title, company: "" });
    setSavedApplicationId(app.id);
    setSavedChapterTitle(app.title);
    setSavedCompanyValues(app.company_values ?? "");
    setActiveSpace("craft");
    push("info", `Loaded "${app.title}" into Craft.`);
  };

  const handleAddProofForSkill = (skill: string) => {
    userActedRef.current = true;
    setVaultDraftSkill(skill);
    setActiveSpace("vault");
  };

  useEffect(() => {
    let cancelled = false;
    void readCareerLogReminder().then((state) => {
      if (!cancelled) setReminderState(state);
    });
    return () => {
      cancelled = true;
    };
  }, [reminderReloadTick]);

  const showCareerLogReminder =
    reminderState !== null && shouldShowCareerLogReminder(reminderState);

  const handleReminderLogWin = () => {
    userActedRef.current = true;
    if (reminderState) {
      const next = applyReminderDismiss(reminderState);
      setReminderState(next);
      void writeCareerLogReminder(next);
    }
    setActiveSpace("vault");
  };

  const handleReminderSnooze = () => {
    if (!reminderState) return;
    const next = applyReminderSnooze(reminderState);
    setReminderState(next);
    void writeCareerLogReminder(next);
  };

  const handleReminderDismiss = () => {
    if (!reminderState) return;
    const next = applyReminderDismiss(reminderState);
    setReminderState(next);
    void writeCareerLogReminder(next);
  };

  const handleSettingsSaved = useCallback(() => {
    refreshHealth();
    setHealthBannerDismissed(false);
    setJourneyRefreshToken((n) => n + 1);
    setReminderReloadTick((n) => n + 1);
  }, [refreshHealth]);

  // Node-bearing statuses append to the nodeLog; generic ones only update the chip
  const handleStreamStatus = (msg: string, node?: string) => {
    setStatusMessage(msg);
    setLastEventAt(currentEpochMs());
    if (node) {
      lastNodeRef.current = node;
      setNodeLog((log) => [...log, node]);
    }
  };

  const buildFormData = (effectiveSession = session): FormData => {
    const fd = new FormData();
    const finalJob = jobMode === "url" ? jobUrl.trim() : jobText.trim();
    fd.append("job_description", finalJob);
    if (resumeMode === "upload" && resumeFile) {
      fd.append("resume_file", resumeFile);
    } else {
      fd.append("resume_text", resumeText.trim());
    }
    if (effectiveSession) fd.append("session", effectiveSession);
    return fd;
  };

  const persistActiveJob = () => {
    const payload: PersistedActiveJob = { jobMode, jobText, jobUrl, jobMeta };
    void writeSessionValue(ACTIVE_JOB_KEY, JSON.stringify(payload));
  };

  const handleSaveForLater = async () => {
    const trimmedJob = jobText.trim();
    if (jobMode !== "text" || trimmedJob.length <= 20 || isSavingBookmark) return;
    userActedRef.current = true;
    setErrorInfo(null);
    setIsSavingBookmark(true);
    try {
      const title = jobMeta?.title?.trim().slice(0, 120);
      const res = await createApplicationBookmark({
        ...(title ? { title } : {}),
        job_text: trimmedJob,
      });
      setJourneyRefreshToken((n) => n + 1);
      push(
        res.created ? "success" : "info",
        res.created ? "Saved to your Journey" : "Already saved in your Journey",
      );
    } catch (err: unknown) {
      setErrorInfo(
        classifyError({
          code: err instanceof ApiError ? err.code : undefined,
          message: err instanceof Error ? err.message : "Could not save bookmark.",
        }),
      );
    } finally {
      setIsSavingBookmark(false);
    }
  };

  const handleAnalyzeStep1 = async (freshIntent = false) => {
    userActedRef.current = true;
    cancelActiveRun();
    const runGen = runGenRef.current;
    const controller = new AbortController();
    activeRunAbortRef.current = controller;
    const isStale = () => runGenRef.current !== runGen || controller.signal.aborted;

    isProcessingRef.current = true;
    reviewOpenRef.current = false;
    setReviewOpen(false);
    setCreatedVaultDraft(null);
    createdVaultDraftRef.current = null;
    pendingStep2MetaRef.current = null;
    const { triagePrefs } = await getSettings();
    if (isStale()) return;
    const serializedTriagePrefs = serializeTriagePrefsForStep1(triagePrefs);
    const fingerprint = JSON.stringify([
      jobMode,
      jobMode === "url" ? jobUrl.trim() : jobText.trim(),
      resumeMode,
      resumeMode === "upload" ? `${resumeFile?.name ?? ""}:${resumeFile?.size ?? 0}` : resumeText.trim(),
      session,
      ...(serializedTriagePrefs ? [serializedTriagePrefs] : []),
    ]);
    const idempotencyKey = claimStepIntentKey(step1IntentRef, fingerprint, freshIntent);

    persistActiveJob();
    setErrorInfo(null);
    setWarningMessage(null);
    setReattachPrompt(null);
    setNodeLog([]);
    lastNodeRef.current = null;
    setFailedNode(null);
    setWhichStepFailed(null);
    setStage("step1_running");
    setStatusMessage("Initializing documents...");
    setLastEventAt(currentEpochMs());
    setShowForm(true);

    const step1Fd = buildFormData();
    if (serializedTriagePrefs) {
      step1Fd.append("triage_prefs", serializedTriagePrefs);
    }

    runStep1(step1Fd, {
      onStatus: (msg, node) => {
        if (!isStale()) handleStreamStatus(msg, node);
      },
      onDone: (data) => {
        if (isStale()) return;
        activeRunAbortRef.current = null;
        step1IntentRef.current = null;
        setSession(data.session);
        void writeActiveSession(data.session);
        persistActiveJob();
        setMissingSkills(data.missing_skills);
        setGapTriage(data.gap_triage ?? []);
        setTriageFlags(data.triage_flags ?? []);
        setGapItems(data.gap_items ?? []);
        reviewDecisionsRef.current = null;
        const gapCount = parseGapSkills(data.missing_skills, data.gap_items).length;
        const scannerOutput = data.missing_skills.trim().length > 0;
        const hasTriageFlags = (data.triage_flags?.length ?? 0) > 0;
        if (gapCount === 0 && !scannerOutput && !hasTriageFlags) {
          // Nothing to decide AND the scanner reported nothing -> no review
          // checkpoint. Tailor straight away; pass data.session directly
          // because setSession is async.
          reviewOpenRef.current = false;
          setReviewOpen(false);
          setStatusMessage("No missing skills found, optimizing directly.");
          push("info", "No missing skills found, tailoring your resume to this job right away.");
          void handleOptimizeStep2(undefined, undefined, false, undefined, data.session);
          return;
        }
        if (gapCount === 0 && scannerOutput) {
          // Scanner produced text the parser can't turn into chips (exotic
          // bullet formatting, prose). Never auto-run past the decision
          // surface: the raw text goes to the review dialog so the user
          // decides what to feature.
          push("info", "Gap scan returned an unusual format. Review it below before optimizing.");
        }
        isProcessingRef.current = false;
        reviewOpenRef.current = true;
        setReviewOpen(true);
        setStage("step1_review");
        setStatusMessage("Gap analysis complete, awaiting your review.");
      },
      onError: (err, code) => {
        if (isStale()) return;
        activeRunAbortRef.current = null;
        isProcessingRef.current = false;
        setFailedNode(lastNodeRef.current ?? "loader");
        setWhichStepFailed(1);
        setErrorInfo(classifyError({ code, message: err }));
        setStage("idle");
        setStatusMessage("");
      },
    }, { idempotencyKey, signal: controller.signal });
  };

  /**
   * notesArg: the composed review string from the gap editor. Passed through
   * explicitly because setUserNotes in the modal doesn't commit synchronously
   * (stale-state race, live-run evidence Nov 5 2026). Retries and the
   * zero-gap auto-run fall back to the ref, which always holds the latest
   * typed context.
   */
  const handleOptimizeStep2 = async (
    notesArg?: string,
    decisionsArg?: ReviewDecisions | null,
    freshIntent = false,
    metaArg?: HumanReviewSubmitMeta,
    sessionArg?: string,
  ) => {
    userActedRef.current = true;
    cancelActiveRun();
    const runGen = runGenRef.current;
    const controller = new AbortController();
    activeRunAbortRef.current = controller;
    const isStale = () => runGenRef.current !== runGen || controller.signal.aborted;
    const effectiveSession = sessionArg ?? session;
    isProcessingRef.current = true;

    if (decisionsArg !== undefined) {
      reviewDecisionsRef.current = decisionsArg;
    }
    if (metaArg !== undefined) {
      pendingStep2MetaRef.current = metaArg;
    }
    const effectiveNotes = notesArg ?? userNotesRef.current;
    const effectiveMeta = metaArg ?? pendingStep2MetaRef.current;

    if (effectiveSession) {
      void writeActiveSession(effectiveSession);
    }
    persistActiveJob();

    setErrorInfo(null);
    setWarningMessage(null);
    setNodeLog([]);
    lastNodeRef.current = null;
    setFailedNode(null);
    setWhichStepFailed(null);
    setStage("step2_running");
    setStatusMessage("Resuming pipeline from checkpoint...");
    setLastEventAt(currentEpochMs());

    const vaultIds = [...(effectiveMeta?.vaultItemIds ?? [])];
    let activeCreatedVaultId: number | null = createdVaultDraftRef.current?.id ?? null;

    const draftDecision = resolveVaultDraftAction(
      effectiveMeta?.newVaultDraft ?? null,
      createdVaultDraftRef.current,
    );
    if (draftDecision.action === "reuse") {
      vaultIds.push(draftDecision.id);
      activeCreatedVaultId = draftDecision.id;
    } else if (draftDecision.action === "create") {
      try {
        const created = await createVaultItem({
          ...draftDecision.draft,
          source_app_id: savedApplicationId ?? null,
        });
        if (isStale()) return;
        const nextRef: CreatedVaultDraftRef = {
          id: created.id,
          key: draftDecision.key,
        };
        createdVaultDraftRef.current = nextRef;
        setCreatedVaultDraft(nextRef);
        activeCreatedVaultId = created.id;
        setJourneyRefreshToken((n) => n + 1);
        vaultIds.push(created.id);
      } catch {
        if (isStale()) return;
        push(
          "warn",
          "Could not save your new story to the Vault; continuing with your crafted application.",
        );
      }
    }

    const uniqueVaultIds = Array.from(
      new Set(vaultIds.filter((id) => Number.isSafeInteger(id) && id >= 1)),
    );
    const { paperSize = "letter", latexTemplate = "jake" } = await getSettings();
    if (isStale()) return;
    const decisionsJson = reviewDecisionsRef.current
      ? JSON.stringify(reviewDecisionsRef.current)
      : "";
    const stateless = storageModeRef.current === "stateless" || isStatelessBackend();
    const effectiveCompanyValues = stateless ? savedCompanyValues.trim().slice(0, 1500) : "";
    const fingerprint = JSON.stringify([
      jobMode,
      jobMode === "url" ? jobUrl.trim() : jobText.trim(),
      resumeMode,
      resumeMode === "upload" ? `${resumeFile?.name ?? ""}:${resumeFile?.size ?? 0}` : resumeText.trim(),
      effectiveNotes,
      decisionsJson,
      uniqueVaultIds,
      savedApplicationId,
      effectiveSession,
      resumeTheme,
      targetPages,
      ...(paperSize !== "letter" || latexTemplate !== "jake" ? [paperSize, latexTemplate] : []),
      ...(effectiveCompanyValues ? [effectiveCompanyValues] : []),
    ]);
    const idempotencyKey = claimStepIntentKey(step2IntentRef, fingerprint, freshIntent);

    const fd = buildFormData(effectiveSession);
    fd.append("notes", effectiveNotes);
    if (decisionsJson) {
      fd.append("review_decisions", decisionsJson);
    }
    if (stateless) {
      if (effectiveCompanyValues) {
        fd.append("company_values", effectiveCompanyValues);
      }
    } else {
      if (uniqueVaultIds.length > 0) {
        fd.append("vault_item_ids", JSON.stringify(uniqueVaultIds));
      }
      if (savedApplicationId !== null) {
        fd.append("application_id", String(savedApplicationId));
      }
    }
    // Round 14: the selected resume look (the server validates against the
    // THEMES vocabulary and falls back to the env knob / default).
    fd.append("resume_theme", resumeTheme);
    fd.append("target_pages", String(targetPages));
    fd.append("paper_size", paperSize);
    fd.append("latex_template", latexTemplate);

    runStep2(fd, {
      onStatus: (msg, node) => {
        if (!isStale()) handleStreamStatus(msg, node);
      },
      onWarning: (msg) => {
        if (!isStale()) setWarningMessage(msg);
      },
      onSession: (s) => {
        if (isStale()) return;
        setSession(s);
        void writeActiveSession(s);
      },
      onResult: (res) => {
        if (isStale()) return;
        activeRunAbortRef.current = null;
        isProcessingRef.current = false;
        step2IntentRef.current = null;
        const resolvedSession = res.session || effectiveSession;
        setSession(resolvedSession);
        void writeActiveSession(resolvedSession);
        if (stateless) {
          void (async () => {
            let finalRes = res;
            try {
              if ((!finalRes.vault_sources || finalRes.vault_sources.length === 0) && uniqueVaultIds.length > 0) {
                const localSources = await getLocalVaultSourcesByIds(uniqueVaultIds);
                finalRes = { ...finalRes, vault_sources: localSources };
              }
              const jobForLocal = jobMode === "url" ? jobUrl.trim() : jobText.trim();
              const resumeForLocal = finalRes.original_resume || resumeText.trim();
              const saved = await recordLocalRunForStateless(
                jobForLocal,
                resumeForLocal,
                resolvedSession,
                finalRes,
                { application_id: savedApplicationId },
              );
              finalRes = { ...finalRes, application_id: saved.app_id };
              if (!isStale()) {
                setSavedApplicationId(saved.app_id);
                setResult(finalRes);
                setJourneyRefreshToken((n) => n + 1);
                if (activeCreatedVaultId !== null && savedApplicationId === null) {
                  await updateVaultItem(activeCreatedVaultId, { source_app_id: saved.app_id }).catch(() => {});
                }
              }
            } catch {
              if (!isStale()) {
                setResult(finalRes);
                push("warn", "Could not save this run to browser storage; your documents are still ready below.");
              }
            }
          })();
          setResult(res);
          setStage("step2_done");
          setStatusMessage("Career documents generated successfully.");
          setShowForm(false);
          return;
        }
        setResult(res);
        setStage("step2_done");
        setStatusMessage("Career documents generated successfully.");
        setShowForm(false);
        setJourneyRefreshToken((n) => n + 1);
        if (
          activeCreatedVaultId !== null &&
          typeof res.application_id === "number" &&
          res.application_id >= 1 &&
          savedApplicationId === null
        ) {
          void updateVaultItem(activeCreatedVaultId, {
            source_app_id: res.application_id,
          }).catch(() => {});
        }
      },
      onError: (err, code) => {
        if (isStale()) return;
        activeRunAbortRef.current = null;
        isProcessingRef.current = false;
        setFailedNode(lastNodeRef.current ?? "improver");
        setWhichStepFailed(2);
        setErrorInfo(classifyError({ code, message: err }));
        // With a gap review: return to the checkpoint (reviewOpenRef is true ->
        // the modal stays open, notes intact). In the zero-gap straight-through
        // run, unlock back to idle while StepTimeline still highlights failedNode.
        setStage(reviewOpenRef.current ? "step1_review" : "idle");
        setStatusMessage("");
      },
    }, { idempotencyKey, includeDiff: "original", signal: controller.signal });
  };

  // Retry: rerun whichever step failed using a fresh Idempotency-Key
  const handleRetry = () => {
    if (whichStepFailed === 1) handleAnalyzeStep1(true);
    else if (whichStepFailed === 2) void handleOptimizeStep2(undefined, undefined, true);
  };

  const isProcessing = stage === "step1_running" || stage === "step2_running";
  const hasResumeInput = resumeFile !== null || resumeText.trim().length > 0;
  const hasJobInput = (jobMode === "url" ? jobUrl : jobText).trim().length > 0;

  return (
    <MotionRoot>
    <div className="min-h-[100dvh] bg-canvas text-ink flex flex-col font-sans selection:bg-accent-tint">
      {/* 1. Header */}
      <Header
        activeSpace={activeSpace}
        onSelectSpace={handleSelectSpace}
        onReset={activeSpace === "craft" ? handleReset : undefined}
        onOpenSettings={() => openSettings()}
        isProcessing={isProcessing}
        journeyCount={journeyCount}
        vaultCount={vaultCount}
      />

      {/* 2. Main content */}
      <main className="flex-1 max-w-5xl w-full mx-auto px-3 sm:px-6 pt-5 pb-14">
        {showCareerLogReminder && (
          <aside
            aria-label="Career Log reminder"
            className="mb-5 px-4 py-3 rounded-md2 bg-accent-tint border border-accent/25 flex flex-col sm:flex-row sm:items-center justify-between gap-3 animate-in motion-reduce:animate-none"
          >
            <div className="min-w-0 space-y-0.5">
              <p className="text-[13px] font-semibold text-ink">
                Time for a quick Career Log check-in
              </p>
              <p className="text-[13px] text-ink-2 leading-relaxed max-w-[65ch]">
                Jot down a recent win while the metrics and project details are still fresh.
              </p>
            </div>
            <div className="flex flex-wrap items-center gap-2 shrink-0 self-start sm:self-center">
              <button
                type="button"
                onClick={handleReminderLogWin}
                className="btn btn-primary btn-sm min-h-9"
              >
                Log a win
              </button>
              <button
                type="button"
                onClick={handleReminderSnooze}
                className="btn btn-secondary btn-sm min-h-9"
              >
                Snooze 2 weeks
              </button>
              <button
                type="button"
                onClick={handleReminderDismiss}
                aria-label="Dismiss Career Log reminder"
                className="btn btn-ghost btn-sm min-h-9 text-ink-2"
              >
                Dismiss
              </button>
            </div>
          </aside>
        )}

        {healthOk === false && !healthBannerDismissed && (
          <div
            role="status"
            className="mb-5 px-4 py-3 rounded-md2 bg-warn-tint border border-warn/30 flex flex-col sm:flex-row sm:items-center justify-between gap-3 animate-in motion-reduce:animate-none"
          >
            <div className="flex items-start gap-2.5 min-w-0">
              <WarningCircle weight="bold" className="w-4 h-4 text-warn shrink-0 mt-0.5" aria-hidden="true" />
              <div className="min-w-0">
                <p className="text-xs font-semibold text-ink">Backend unavailable</p>
                <p className="text-xs text-ink-2 leading-relaxed max-w-[65ch] [overflow-wrap:anywhere]">
                  {healthMessage || "Open Settings to check your server URL or provider connection."}
                </p>
              </div>
            </div>
            <div className="flex items-center gap-2 shrink-0 self-end sm:self-center">
              <button
                type="button"
                onClick={() => openSettings()}
                className="btn btn-secondary btn-sm min-h-9"
              >
                Open settings
              </button>
              <button
                type="button"
                onClick={() => setHealthBannerDismissed(true)}
                aria-label="Dismiss connection notice"
                className="w-8 h-8 flex items-center justify-center rounded-sm2 text-ink-3 hover:text-ink hover:bg-raised-hover press-scale cursor-pointer"
              >
                <X weight="bold" className="w-4 h-4" />
              </button>
            </div>
          </div>
        )}

        <section
          id="workspace-tabpanel"
          role="tabpanel"
          aria-labelledby={`space-tab-${activeSpace}`}
        >
          <div hidden={activeSpace !== "craft"}>
              {/* Flow banner: gap analysis done, but step 2 is running's timeline handle */}
              {stage === "step1_review" && (
                <p className="sr-only">Step one complete. Review and continue to step two.</p>
              )}

              {/* Run failure card (classified, with action) */}
              {errorInfo && (
                <ErrorState
                  error={errorInfo}
                  onRetry={whichStepFailed !== null ? handleRetry : undefined}
                  onStartOver={handleReset}
                  onOpenSettings={() => openSettings()}
                  onDismiss={() => setErrorInfo(null)}
                />
              )}

              {/* Mid-stream warning banner (e.g., auto-detected corrections) */}
              {warningMessage && (
                <div
                  role="status"
                  className="mb-6 p-4 rounded-md2 bg-warn-tint border border-warn/30 text-2xs text-warn flex items-start justify-between gap-3 animate-in motion-reduce:animate-none"
                >
                  <span className="leading-relaxed">{warningMessage}</span>
                  <button
                    type="button"
                    onClick={() => setWarningMessage(null)}
                    aria-label="Dismiss warning"
                    className="p-0.5 rounded-sm2 hover:text-warn transition-colors shrink-0"
                  >
                    <X weight="bold" className="w-3.5 h-3.5" />
                  </button>
                </div>
              )}

              {/* Upload-mode reload reattach prompt */}
              {reattachPrompt && (
                <div
                  role="status"
                  className="mb-5 px-4 py-3 rounded-md2 bg-info-tint border border-info/30 flex flex-col sm:flex-row sm:items-center justify-between gap-3 animate-in motion-reduce:animate-none"
                >
                  <div className="flex items-start gap-2.5 min-w-0">
                    <FileText weight="bold" className="w-4 h-4 text-info shrink-0 mt-0.5" aria-hidden="true" />
                    <div className="min-w-0">
                      <p className="text-xs font-semibold text-ink">
                        {!hasResumeInput
                          ? "Re-attach your resume file to continue your review"
                          : "Add the job posting to continue your review"}
                      </p>
                      <p className="text-xs text-ink-2 leading-relaxed max-w-[65ch]">
                        {!hasResumeInput && !hasJobInput
                          ? "Add your resume and job posting below, then continue to review the gaps from your previous scan."
                          : hasResumeInput && !hasJobInput
                            ? "Add the job posting below, then continue to review the gaps from your previous scan."
                            : "Add your resume below, then continue to review the gaps from your previous scan."}
                      </p>
                    </div>
                  </div>
                  <div className="flex items-center gap-2 shrink-0 self-end sm:self-center">
                    <button
                      type="button"
                      disabled={!hasResumeInput || !hasJobInput}
                      onClick={() => {
                        setMissingSkills(reattachPrompt.missingSkills);
                        setGapItems([]);
                        setGapTriage([]);
                        setReviewOpen(true);
                        setStage("step1_review");
                        setStatusMessage("Gap check restored. Review below to continue.");
                        setReattachPrompt(null);
                      }}
                      className="btn btn-primary btn-sm min-h-9"
                    >
                      Continue review
                    </button>
                    <button
                      type="button"
                      onClick={() => setReattachPrompt(null)}
                      aria-label="Dismiss resume reattach notice"
                      className="w-8 h-8 flex items-center justify-center rounded-sm2 text-ink-3 hover:text-ink hover:bg-raised-hover press-scale cursor-pointer"
                    >
                      <X weight="bold" className="w-4 h-4" />
                    </button>
                  </div>
                </div>
              )}

              {/* Craft workspace heading (hidden once results show so page keeps one h1) */}
              {!result && (
                <section className="mb-5">
                  <h1 className="canto-h1">Tailor a chapter</h1>
                  <p className="text-[13px] text-ink-2 leading-relaxed mt-1 max-w-[65ch]">
                    Check what a role asks for against your real experience.
                  </p>
                </section>
              )}

              {/* 3. Pipeline timeline */}
              <StepTimeline
                stage={stage}
                statusMessage={statusMessage}
                nodeLog={nodeLog}
                lastEventAt={lastEventAt}
                failedNode={failedNode}
              />

              {/* Skeleton while scanning */}
              {stage === "step1_running" && <ReviewSkeleton />}

              {/* 4. Inputs */}
              {stage === "step2_done" && !showForm && (
                <div className="panel p-3.5 mb-6 flex flex-col sm:flex-row sm:items-center justify-between gap-3 animate-in motion-reduce:animate-none">
                  <div className="flex flex-wrap items-center gap-x-3 gap-y-1 text-2xs min-w-0">
                    <span className="flex items-center gap-1.5 text-ink-2 min-w-0">
                      <FileText weight="bold" className="w-3.5 h-3.5 text-accent shrink-0" />
                      <span className="truncate">
                        {jobMeta?.title && jobMeta?.company
                          ? `${jobMeta.title} · ${jobMeta.company}`
                          : jobMode === "url"
                            ? jobUrl || "URL provided"
                            : `${plural(jobText.trim().split(/\s+/).filter(Boolean).length, "word")} job description`}
                      </span>
                    </span>
                    <span className="text-ink-3 font-sans tabular-nums">
                      {resumeMode === "upload" && resumeFile ? resumeFile.name : plural(resumeText.length, "char")}
                    </span>
                  </div>
                  <button
                    type="button"
                    onClick={() => setShowForm(true)}
                    className="btn btn-secondary btn-sm self-start sm:self-auto shrink-0"
                  >
                    Edit inputs & rerun
                  </button>
                </div>
              )}
              {showForm && (
                <InputSection
                  jobText={jobText}
                  setJobText={setJobText}
                  jobUrl={jobUrl}
                  setJobUrl={setJobUrl}
                  jobMode={jobMode}
                  setJobMode={setJobMode}
                  jobMeta={jobMeta}
                  setJobMeta={setJobMeta}
                  resumeText={resumeText}
                  setResumeText={(val) => {
                    setActiveProfileId(null);
                    setResumeText(val);
                  }}
                  resumeFile={resumeFile}
                  setResumeFile={(file) => {
                    if (file) setActiveProfileId(null);
                    setResumeFile(file);
                  }}
                  resumeMode={resumeMode}
                  setResumeMode={setResumeMode}
                  urlImportEnabled={urlImport ? urlImport.enabled : null}
                  allowedJobUrlDomains={urlImport?.allowedDomains ?? []}
                  limits={providerLimits}
                  onAnalyze={() => handleAnalyzeStep1(false)}
                  onSaveForLater={() => void handleSaveForLater()}
                  isSavingBookmark={isSavingBookmark}
                  savedChapterTitle={
                    savedApplicationId !== null ? savedChapterTitle || "Saved role" : null
                  }
                  onClearSavedChapter={() => {
                    setSavedApplicationId(null);
                    setSavedChapterTitle(null);
                    setSavedCompanyValues("");
                  }}
                  userNotes={userNotes}
                  setUserNotes={setUserNotes}
                  resumeTheme={resumeTheme}
                  setResumeTheme={setResumeTheme}
                  targetPages={targetPages}
                  setTargetPages={setTargetPages}
                  onOpenZeroToOneBuilder={() => setZeroToOneOpen(true)}
                  profiles={resumeProfiles}
                  activeProfileId={activeProfileId}
                  onSelectProfile={handleSelectProfile}
                  onOpenProfilesPanel={() => setProfilesPanelOpen(true)}
                  onOpenGrowthDiff={handleOpenGrowthDiff}
                  isProcessing={stage === "step1_running"}
                  disabled={stage === "step2_running"}
                />
              )}

              {/* 5. Human-in-the-loop review checkpoint (skipped when the scan
                   found no gaps: data.session flows straight to Step 2) */}
              {reviewOpen && (stage === "step1_review" || stage === "step2_running") && (
                <>
                  {createdVaultDraft !== null && (
                    <p
                      role="status"
                      className="mb-3 inline-flex items-center gap-1.5 px-2.5 py-1 rounded-md2 bg-ok-tint border border-ok/25 text-2xs font-medium text-ok"
                    >
                      Saved story in Vault
                    </p>
                  )}
                  <Suspense fallback={<ReviewSkeleton />}>
                    <HumanReviewModal
                      key={session || "new"}
                      missingSkills={missingSkills}
                      userNotes={userNotes}
                      setUserNotes={setUserNotes}
                      gapTriage={gapTriage}
                      triageFlags={triageFlags}
                      gapItems={gapItems}
                      maxNotesChars={providerLimits?.notes_chars ?? 4000}
                      onSubmit={(notes, decisions, meta) =>
                        void handleOptimizeStep2(notes, decisions, false, meta)
                      }
                      isProcessing={stage === "step2_running"}
                    />
                  </Suspense>
                </>
              )}

              {/* 6. Results (with skeleton while step 2 streams) */}
              {stage === "step2_running" && <ResultsSkeleton />}
              {result && (
                <div ref={resultsRef} className="scroll-mt-16">
                  <Suspense fallback={<ResultsSkeleton />}>
                    <ResultsDashboard
                      key={result.session}
                      result={result}
                      originalResume={result.original_resume
                        ?? (resumeMode === "paste" ? resumeText : undefined)}
                      isRerunning={isProcessing}
                      maxNotesChars={providerLimits?.notes_chars ?? 4000}
                      roleTitle={jobMeta?.title?.trim() || savedChapterTitle || null}
                      onStageUpdated={() => setJourneyRefreshToken((n) => n + 1)}
                      onConfirmGapNote={(gap, note) => {
                        const trimmed = note.trim();
                        if (!trimmed) return;
                        const { decisions, notes } = appendConfirmedGapEvidence(
                          reviewDecisionsRef.current,
                          userNotesRef.current,
                          gap,
                          trimmed,
                        );
                        setUserNotes(notes);
                        void handleOptimizeStep2(notes, decisions);
                      }}
                    />
                  </Suspense>
                </div>
              )}

              {isExtension() && (
                <Suspense fallback={null}>
                  <FormHelperPanel
                    resumeText={result?.optimized_resume || resumeText}
                    coverLetter={result?.cover_letter || ""}
                  />
                </Suspense>
              )}
          </div>

          {activeSpace === "journey" && (
            <Suspense fallback={<SpaceSkeleton label="Loading journey" />}>
              <JourneyView
                onCraftSavedChapter={handleCraftSavedChapter}
                onAddProofForSkill={handleAddProofForSkill}
                onNavigateSpace={handleSelectSpace}
                onOpenSettings={openSettings}
                onNotify={push}
                onJourneyChanged={() => setJourneyRefreshToken((n) => n + 1)}
                refreshToken={journeyRefreshToken}
                openQuestionBankToken={openQuestionBankToken}
                storageMode={storageMode}
              />
            </Suspense>
          )}

          {activeSpace === "vault" && (
            <Suspense fallback={<SpaceSkeleton label="Loading proof vault" />}>
              <VaultView
                initialDraftSkill={vaultDraftSkill}
                onClearInitialDraftSkill={() => setVaultDraftSkill(null)}
                initialReviewPacketRange={reviewPacketRange}
                onClearInitialReviewPacketRange={() => setReviewPacketRange(null)}
                onVaultChanged={() => {
                  setJourneyRefreshToken((n) => n + 1);
                  setReminderReloadTick((n) => n + 1);
                }}
                baseResumeText={result?.original_resume || resumeText}
                onProfilesChanged={handleProfilesChanged}
                onOpenGrowthDiff={handleOpenGrowthDiff}
              />
            </Suspense>
          )}

          {activeSpace === "insights" && (
            <Suspense fallback={<SpaceSkeleton label="Loading career insights" />}>
              <InsightsView
                onNavigateSpace={handleSelectSpace}
                onOpenSettings={openSettings}
                onOpenReviewPacket={(range) => {
                  userActedRef.current = true;
                  setReviewPacketRange(range);
                  setActiveSpace("vault");
                }}
                onOpenQuestionBank={() => {
                  userActedRef.current = true;
                  setActiveSpace("journey");
                  setOpenQuestionBankToken((n) => n + 1);
                }}
                refreshToken={journeyRefreshToken}
              />
            </Suspense>
          )}
        </section>
      </main>

      {/* Footer */}
      <footer className="w-full border-t border-line py-4 px-3 sm:px-6 text-xs text-ink-3 font-sans">
        <div className="max-w-5xl mx-auto flex flex-col sm:flex-row items-center justify-between gap-2">
          <span>{storageMode === "stateless" ? "Canto · Hosted workspace · model provider processes data" : "Canto · Local app · model provider processes data"}</span>
          <button
            type="button"
            onClick={openPrivacy}
            className="text-accent hover:underline inline-flex items-center min-h-9 px-2 py-1 rounded-sm2 press-scale cursor-pointer"
          >
            Privacy & terms
          </button>
        </div>
      </footer>

      {/* Toasts */}
      <ToastStack toasts={toasts} onDismiss={dismiss} />

      {/* Modals */}
      {privacyOpen && (
        <Suspense fallback={null}>
          <PrivacyTermsPage onClose={closePrivacy} />
        </Suspense>
      )}
      {onboardingOpen && (
        <Suspense fallback={null}>
          <Onboarding open storageMode={storageMode} onDone={() => setOnboardingOpen(false)} onOpenZeroToOneBuilder={() => setZeroToOneOpen(true)} />
        </Suspense>
      )}
      {profilesPanelOpen && (
        <Suspense fallback={null}>
          <MasterProfilesPanel
            open
            onClose={() => setProfilesPanelOpen(false)}
            profiles={resumeProfiles}
            activeProfileId={activeProfileId}
            seedResumeText={result?.original_resume || resumeText}
            onProfilesChanged={handleProfilesChanged}
            onUseProfile={handleSelectProfile}
            onOpenGrowthDiff={handleOpenGrowthDiff}
          />
        </Suspense>
      )}
      {growthDiffProfile !== null && (
        <Suspense fallback={null}>
          <GrowthDiffModal
            open
            profile={resumeProfiles.find((p) => p.id === growthDiffProfile.id) ?? growthDiffProfile}
            onClose={() => setGrowthDiffProfile(null)}
            onSnapshotSaved={() => setProfilesRefreshToken((n) => n + 1)}
          />
        </Suspense>
      )}
      {zeroToOneOpen && (
        <Suspense fallback={null}>
          <ZeroToOneBuilder
            open
            onClose={() => setZeroToOneOpen(false)}
            hasExistingResume={resumeText.trim().length > 0 || resumeFile !== null}
            maxResumeChars={providerLimits?.resume_chars ?? 12000}
            onSaveResume={handleSaveZeroToOneResume}
          />
        </Suspense>
      )}
      {isSettingsOpen && (
        <Suspense fallback={null}>
          <SettingsModal
            isOpen
            focusSection={settingsFocusSection}
            onClose={closeSettings}
            storageMode={storageMode}
            onWorkspaceImported={() => setJourneyRefreshToken((n) => n + 1)}
            onSettingsSaved={handleSettingsSaved}
            onLocalDataErased={() => {
              savedResumeOnceRef.current = false;
              notesStoredOnceRef.current = false;
              userNotesRef.current = "";
              latestJobRef.current = {
                jobMode: "text",
                jobText: "",
                jobUrl: "",
                jobMeta: null,
              };
              setResumeText("");
              setResumeFile(null);
              setJobText("");
              setJobUrl("");
              setJobMeta(null);
              setUserNotes("");
              setSavedApplicationId(null);
              setSavedChapterTitle(null);
              setSavedCompanyValues("");
              setActiveProfileId(null);
              setResumeProfiles([]);
              setProfilesRefreshToken((n) => n + 1);
              clearRunState();
            }}
            onServerDataDeleted={() => {
              setSavedApplicationId(null);
              setSavedChapterTitle(null);
              setSavedCompanyValues("");
              setActiveProfileId(null);
              setResumeProfiles([]);
              clearRunState();
              setJourneyRefreshToken((n) => n + 1);
              setProfilesRefreshToken((n) => n + 1);
            }}
          />
        </Suspense>
      )}
    </div>
    </MotionRoot>
  );
}

export default App;
