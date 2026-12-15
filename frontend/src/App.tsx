import { lazy, Suspense, useCallback, useEffect, useRef, useState } from "react";
import { Header } from "./components/Header";
import { StepTimeline } from "./components/StepTimeline";
import { InputSection, type JobMeta } from "./components/InputSection";
import { HumanReviewModal } from "./components/HumanReviewModal";
import { ResultsDashboard } from "./components/ResultsDashboard";
import { ErrorState } from "./components/ErrorState";
import { Onboarding } from "./components/Onboarding";
import { ToastStack } from "./components/ToastStack";
import { useToasts } from "./lib/useToasts";
import { isOnboarded } from "./lib/onboarding";
import { parseGapSkills, appendConfirmedGapEvidence } from "./lib/gaps";
import { plural } from "./lib/format";
import {
  isExtension,
  readSessionValue,
  readWebValue,
  removeSessionValue,
  removeStorageValues,
  writeSessionValue,
  writeStorageValue,
} from "./lib/storage";
import {
  clearActiveSession,
  readActiveSession,
  resolveReattachAction,
  writeActiveSession,
} from "./lib/sessionReattach";
import { Skeleton, ReviewSkeleton, ResultsSkeleton } from "./components/Skeleton";
import {
  runStep1,
  runStep2,
  checkProviderHealth,
  fetchRunStatus,
  fetchJourneyInsights,
  type ProviderHealth,
} from "./api";
import { classifyError, type ErrorInfo } from "./lib/errors";
import type {
  ApplicationDetail,
  PipelineStage,
  OptimizationResult,
  GapTriageItem,
  ReviewDecisions,
  ServerGapItem,
  WorkspaceSpace,
} from "./types";
import { FileText, WarningCircle, X } from "@phosphor-icons/react";

const JourneyView = lazy(() => import("./components/JourneyView"));
const VaultView = lazy(() => import("./components/VaultView"));
const SettingsModal = lazy(() =>
  import("./components/SettingsModal").then((m) => ({ default: m.SettingsModal })),
);
const PrivacyTermsPage = lazy(() =>
  import("./PrivacyTermsPage").then((m) => ({ default: m.PrivacyTermsPage })),
);

// Note: mirrors theme options validated by the backend (agent/html_render.py).
const THEME_OPTIONS = [
  { id: "classic", label: "Classic" },
  { id: "serif", label: "Serif" },
  { id: "modern", label: "Modern" },
] as const;

const RESUME_SAVE_DEBOUNCE_MS = 500;
const ACTIVE_JOB_KEY = "cantoActiveJob";

const SPACE_LABELS: Record<WorkspaceSpace, string> = {
  craft: "Craft",
  journey: "Journey",
  vault: "Vault",
};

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
  const [vaultDraftSkill, setVaultDraftSkill] = useState<string | null>(null);
  const [journeyRefreshToken, setJourneyRefreshToken] = useState<number>(0);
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
  const [gapItems, setGapItems] = useState<ServerGapItem[]>([]);
  const reviewDecisionsRef = useRef<ReviewDecisions | null>(null);

  const [result, setResult] = useState<OptimizationResult | null>(null);
  const [isSettingsOpen, setIsSettingsOpen] = useState<boolean>(false);
  const [showForm, setShowForm] = useState(true);

  const [onboardingOpen, setOnboardingOpen] = useState(false);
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
  useEffect(() => {
    userNotesRef.current = userNotes;
  }, [userNotes]);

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
    checkProviderHealth().then((res) => {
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

  // Poll health on mount; restore saved inputs; listen for scraped jobs; reattach active session
  useEffect(() => {
    let cancelled = false;
    refreshHealth();

    const messageListener = (msg: {
      type?: string;
      job?: { title: string; company: string; description: string };
    }) => {
      if (msg.type === "JOB_DETECTED" && msg.job) {
        const nextJobText = msg.job.description || "";
        const nextJobMeta = { title: msg.job.title || "", company: msg.job.company || "" };
        latestJobRef.current = {
          jobMode: "text",
          jobText: nextJobText,
          jobUrl: latestJobRef.current.jobUrl,
          jobMeta: nextJobMeta,
        };
        setJobText(nextJobText);
        setJobMode("text");
        setJobMeta(nextJobMeta);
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
          setJobText(nextJobText);
          setJobMode("text");
          setJobMeta(nextJobMeta);
          chrome.storage.local.remove(["pendingScrapedJob"]);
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
          void removeSessionValue(ACTIVE_JOB_KEY);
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
          void removeSessionValue(ACTIVE_JOB_KEY);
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
            void removeSessionValue(ACTIVE_JOB_KEY);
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

  const closePrivacy = () => {
    setPrivacyOpen(false);
    if (!isExtension() && window.location.hash === "#privacy") {
      const url = new URL(window.location.href);
      url.hash = "";
      window.history.pushState(null, "", url.toString());
    }
  };

  const clearRunState = () => {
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
    setGapItems([]);
    reviewDecisionsRef.current = null;
    step1IntentRef.current = null;
    step2IntentRef.current = null;
    setReviewOpen(false);
    setResult(null);
    setReattachPrompt(null);
    setShowForm(true);
    void clearActiveSession();
    void removeSessionValue(ACTIVE_JOB_KEY);
  };

  const handleSelectSpace = (space: WorkspaceSpace) => {
    userActedRef.current = true;
    setActiveSpace(space);
  };

  const handleReset = () => {
    userActedRef.current = true;
    clearRunState();
    setUserNotes("");
    setSavedApplicationId(null);
    setSavedChapterTitle(null);
  };

  const handleCraftSavedChapter = (app: ApplicationDetail) => {
    userActedRef.current = true;
    clearRunState();
    setJobText(app.job_text);
    setJobMode("text");
    setJobMeta({ title: app.title, company: "" });
    setSavedApplicationId(app.id);
    setSavedChapterTitle(app.title);
    setActiveSpace("craft");
    push("info", `Loaded "${app.title}" into Craft.`);
  };

  const handleAddProofForSkill = (skill: string) => {
    userActedRef.current = true;
    setVaultDraftSkill(skill);
    setActiveSpace("vault");
  };

  const handleSettingsSaved = useCallback(() => {
    refreshHealth();
    setHealthBannerDismissed(false);
    setJourneyRefreshToken((n) => n + 1);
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

  const buildFormData = (): FormData => {
    const fd = new FormData();
    const finalJob = jobMode === "url" ? jobUrl.trim() : jobText.trim();
    fd.append("job_description", finalJob);
    if (resumeMode === "upload" && resumeFile) {
      fd.append("resume_file", resumeFile);
    } else {
      fd.append("resume_text", resumeText.trim());
    }
    if (session) fd.append("session", session);
    return fd;
  };

  const persistActiveJob = () => {
    const payload: PersistedActiveJob = { jobMode, jobText, jobUrl, jobMeta };
    void writeSessionValue(ACTIVE_JOB_KEY, JSON.stringify(payload));
  };

  const handleAnalyzeStep1 = (freshIntent = false) => {
    userActedRef.current = true;
    const fingerprint = JSON.stringify([
      jobMode,
      jobMode === "url" ? jobUrl.trim() : jobText.trim(),
      resumeMode,
      resumeMode === "upload" ? `${resumeFile?.name ?? ""}:${resumeFile?.size ?? 0}` : resumeText.trim(),
      session,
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

    runStep1(buildFormData(), {
      onStatus: handleStreamStatus,
      onDone: (data) => {
        step1IntentRef.current = null;
        setSession(data.session);
        void writeActiveSession(data.session);
        persistActiveJob();
        setMissingSkills(data.missing_skills);
        setGapTriage(data.gap_triage ?? []);
        setGapItems(data.gap_items ?? []);
        reviewDecisionsRef.current = null;
        const gapCount = parseGapSkills(data.missing_skills, data.gap_items).length;
        const scannerOutput = data.missing_skills.trim().length > 0;
        if (gapCount === 0 && !scannerOutput) {
          // Nothing to decide AND the scanner reported nothing -> no review
          // checkpoint. Tailor straight away; optional context typed below
          // the inputs is picked up via the ref.
          setReviewOpen(false);
          setStatusMessage("No missing skills found, optimizing directly.");
          push("info", "No missing skills found, tailoring your resume to this job right away.");
          handleOptimizeStep2();
          return;
        }
        if (gapCount === 0 && scannerOutput) {
          // Scanner produced text the parser can't turn into chips (exotic
          // bullet formatting, prose). Never auto-run past the decision
          // surface: the raw text goes to the review dialog so the user
          // decides what to feature.
          push("info", "Gap scan returned an unusual format. Review it below before optimizing.");
        }
        setReviewOpen(true);
        setStage("step1_review");
        setStatusMessage("Gap analysis complete, awaiting your review.");
      },
      onError: (err, code) => {
        setFailedNode(lastNodeRef.current ?? "loader");
        setWhichStepFailed(1);
        setErrorInfo(classifyError({ code, message: err }));
        setStage("idle");
        setStatusMessage("");
      },
    }, { idempotencyKey });
  };

  /**
   * notesArg: the composed review string from the gap editor. Passed through
   * explicitly because setUserNotes in the modal doesn't commit synchronously
   * (stale-state race, live-run evidence Nov 5 2026). Retries and the
   * zero-gap auto-run fall back to the ref, which always holds the latest
   * typed context.
   */
  const handleOptimizeStep2 = (
    notesArg?: string,
    decisionsArg?: ReviewDecisions | null,
    freshIntent = false,
  ) => {
    userActedRef.current = true;
    if (decisionsArg !== undefined) {
      reviewDecisionsRef.current = decisionsArg;
    }
    const effectiveNotes = notesArg ?? userNotesRef.current;
    const decisionsJson = reviewDecisionsRef.current
      ? JSON.stringify(reviewDecisionsRef.current)
      : "";
    const fingerprint = JSON.stringify([
      jobMode,
      jobMode === "url" ? jobUrl.trim() : jobText.trim(),
      resumeMode,
      resumeMode === "upload" ? `${resumeFile?.name ?? ""}:${resumeFile?.size ?? 0}` : resumeText.trim(),
      effectiveNotes,
      decisionsJson,
      session,
      resumeTheme,
      targetPages,
    ]);
    const idempotencyKey = claimStepIntentKey(step2IntentRef, fingerprint, freshIntent);

    if (session) {
      void writeActiveSession(session);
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

    const fd = buildFormData();
    fd.append("notes", effectiveNotes);
    if (decisionsJson) {
      fd.append("review_decisions", decisionsJson);
    }
    // Round 14: the selected resume look (the server validates against the
    // THEMES vocabulary and falls back to the env knob / default).
    fd.append("resume_theme", resumeTheme);
    fd.append("target_pages", String(targetPages));

    runStep2(fd, {
      onStatus: handleStreamStatus,
      onWarning: (msg) => setWarningMessage(msg),
      onSession: (s) => {
        setSession(s);
        void writeActiveSession(s);
      },
      onResult: (res) => {
        step2IntentRef.current = null;
        const resolvedSession = res.session || session;
        setSession(resolvedSession);
        void writeActiveSession(resolvedSession);
        setResult(res);
        setStage("step2_done");
        setStatusMessage("Career documents generated successfully.");
        setShowForm(false);
        setJourneyRefreshToken((n) => n + 1);
      },
      onError: (err, code) => {
        setFailedNode(lastNodeRef.current ?? "improver");
        setWhichStepFailed(2);
        setErrorInfo(classifyError({ code, message: err }));
        // With a gap review: return to the checkpoint (reviewOpen is true ->
        // the modal stays open, notes intact). In the zero-gap straight-through
        // run, unlock back to idle while StepTimeline still highlights failedNode.
        setStage(reviewOpen ? "step1_review" : "idle");
        setStatusMessage("");
      },
    }, { idempotencyKey, includeDiff: "original" });
  };

  // Retry: rerun whichever step failed using a fresh Idempotency-Key
  const handleRetry = () => {
    if (whichStepFailed === 1) handleAnalyzeStep1(true);
    else if (whichStepFailed === 2) handleOptimizeStep2(undefined, undefined, true);
  };

  const isProcessing = stage === "step1_running" || stage === "step2_running";
  const hasResumeInput = resumeFile !== null || resumeText.trim().length > 0;
  const hasJobInput = (jobMode === "url" ? jobUrl : jobText).trim().length > 0;

  return (
    <div className="min-h-[100dvh] bg-canvas text-ink flex flex-col font-sans selection:bg-accent-tint">
      {/* 1. Header */}
      <Header
        activeSpace={activeSpace}
        onSelectSpace={handleSelectSpace}
        onReset={activeSpace === "craft" ? handleReset : undefined}
        onOpenSettings={() => setIsSettingsOpen(true)}
        isProcessing={isProcessing}
        journeyCount={journeyCount}
        vaultCount={vaultCount}
      />

      {/* 2. Main content */}
      <main className="flex-1 max-w-5xl w-full mx-auto px-3 sm:px-6 pt-5 pb-14">
        {healthOk === false && !healthBannerDismissed && (
          <div
            role="status"
            className="mb-5 px-4 py-3 rounded-md2 bg-warn-tint border border-warn/30 flex flex-col sm:flex-row sm:items-center justify-between gap-3 animate-in"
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
                onClick={() => setIsSettingsOpen(true)}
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

        <section role="tabpanel" aria-label={SPACE_LABELS[activeSpace]}>
          {activeSpace === "craft" && (
            <>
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
                  onOpenSettings={() => setIsSettingsOpen(true)}
                  onDismiss={() => setErrorInfo(null)}
                />
              )}

              {/* Mid-stream warning banner (e.g., auto-detected corrections) */}
              {warningMessage && (
                <div
                  role="status"
                  className="mb-6 p-4 rounded-md2 bg-warn-tint border border-warn/30 text-2xs text-warn flex items-start justify-between gap-3 animate-in"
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
                  className="mb-5 px-4 py-3 rounded-md2 bg-info-tint border border-info/30 flex flex-col sm:flex-row sm:items-center justify-between gap-3 animate-in"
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
                        {!hasJobInput
                          ? "Add your resume and job posting below, then continue to review the gaps from your previous scan."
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

              {/* Saved chapter indicator loaded from Journey */}
              {savedApplicationId !== null && (
                <div
                  role="status"
                  className="mb-5 px-4 py-2.5 rounded-md2 bg-accent-tint border border-accent/25 flex items-center justify-between gap-3 animate-in"
                >
                  <span className="text-xs font-medium text-ink min-w-0 truncate">
                    Chapter loaded: {savedChapterTitle || "Saved role"}
                  </span>
                  <button
                    type="button"
                    onClick={() => {
                      setSavedApplicationId(null);
                      setSavedChapterTitle(null);
                    }}
                    aria-label={`Clear loaded chapter ${savedChapterTitle || "Saved role"}`}
                    className="btn btn-ghost btn-sm min-h-9 shrink-0"
                  >
                    Clear
                  </button>
                </div>
              )}

              {/* Craft workspace heading */}
              <section className="mb-5">
                <h1 className="canto-h1">Tailor a chapter</h1>
                <p className="text-[13px] text-ink-2 leading-relaxed mt-1 max-w-[65ch]">
                  Check what a role asks for against your real experience.
                </p>
              </section>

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
                <div className="panel p-3.5 mb-6 flex flex-col sm:flex-row sm:items-center justify-between gap-3 animate-in">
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
                <>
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
                    setResumeText={setResumeText}
                    resumeFile={resumeFile}
                    setResumeFile={setResumeFile}
                    resumeMode={resumeMode}
                    setResumeMode={setResumeMode}
                    urlImportEnabled={urlImport ? urlImport.enabled : null}
                    allowedJobUrlDomains={urlImport?.allowedDomains ?? []}
                    limits={providerLimits}
                    onAnalyze={() => handleAnalyzeStep1(false)}
                    isProcessing={stage === "step1_running"}
                    disabled={stage === "step2_running"}
                  />

                  {/* Optional optimizer context. Feeds Step 2 even when the scan
                      finds no gaps (straight-through run) and pre-fills the gap
                      editor when a review checkpoint opens. Survives reloads. */}
                  <div className="panel p-3.5 mt-3">
                    <label htmlFor="optimizer-notes" className="text-2xs font-semibold text-ink">
                      Add context for the optimizer <span className="font-normal text-ink-3">(optional)</span>
                    </label>
                    <p className="text-2xs text-ink-3 leading-relaxed mt-1">
                      Projects or experience that prove a missing skill, tools to emphasize, or things to leave out.
                      This rides along with every run until you erase it (Settings · Reset).
                    </p>
                    <textarea
                      id="optimizer-notes"
                      value={userNotes}
                      onChange={(e) => setUserNotes(e.target.value)}
                      rows={3}
                      maxLength={providerLimits?.notes_chars ?? 4000}
                      aria-describedby="optimizer-notes-limit"
                      disabled={stage === "step1_running" || stage === "step2_running"}
                      placeholder={`e.g. "I built an n8n workflow cutting delivery errors 30%, feature it." or "Do NOT feature MCP, I have no hands-on experience."`}
                      className="input mt-2 w-full"
                    />
                    {/* Item 8: show the allowed character count for the notes field. */}
                    <p id="optimizer-notes-limit" className="text-2xs text-ink-3 mt-1 font-sans tabular-nums">
                      Context limit: {(providerLimits?.notes_chars ?? 4000).toLocaleString("en-US")} characters
                    </p>
                    {/* Round 14: the resume look - a pure CSS-variable set over
                        fonts/colors/decoration (never sizes, so the measured
                        1-page density ladder holds for every theme). Applies to
                        the HTML-rendered PDF; the LaTeX fallback prints the
                        classic look. Shown in the results Print preview tab. */}
                    <div className="flex flex-wrap items-center gap-3 mt-2.5">
                      <div className="flex items-center gap-2">
                        <label htmlFor="resume-theme" className="text-2xs font-semibold text-ink shrink-0">
                          Resume look
                        </label>
                        <select
                          id="resume-theme"
                          value={resumeTheme}
                          onChange={(e) => setResumeTheme(e.target.value)}
                          disabled={stage === "step1_running" || stage === "step2_running"}
                          className="input !w-auto text-2xs py-1 pr-6"
                        >
                          {THEME_OPTIONS.map((t) => (
                            <option key={t.id} value={t.id}>{t.label}</option>
                          ))}
                        </select>
                      </div>
                      <div className="flex items-center gap-2">
                        <label htmlFor="page-target" className="text-2xs font-semibold text-ink shrink-0">
                          Page limit
                        </label>
                        <select
                          id="page-target"
                          value={targetPages}
                          onChange={(e) => setTargetPages(Number(e.target.value))}
                          disabled={stage === "step1_running" || stage === "step2_running"}
                          className="input !w-auto text-2xs py-1 pr-6"
                        >
                          <option value={0}>Auto (match input)</option>
                          <option value={1}>1 page</option>
                          <option value={2}>2 pages</option>
                        </select>
                      </div>
                      <span className="text-2xs text-ink-3 truncate">
                        Applied to the PDF render
                      </span>
                    </div>
                  </div>
                </>
              )}

              {/* 5. Human-in-the-loop review checkpoint (skipped when the scan
                   found no gaps: data.session flows straight to Step 2) */}
              {reviewOpen && (stage === "step1_review" || stage === "step2_running") && (
                <HumanReviewModal
                  missingSkills={missingSkills}
                  userNotes={userNotes}
                  setUserNotes={setUserNotes}
                  gapTriage={gapTriage}
                  gapItems={gapItems}
                  maxNotesChars={providerLimits?.notes_chars ?? 4000}
                  onSubmit={(notes, decisions) => handleOptimizeStep2(notes, decisions)}
                  isProcessing={stage === "step2_running"}
                />
              )}

              {/* 6. Results (with skeleton while step 2 streams) */}
              {stage === "step2_running" && <ResultsSkeleton />}
              {result && (
                <div ref={resultsRef} className="scroll-mt-16">
                  <ResultsDashboard
                    result={result}
                    originalResume={result.original_resume
                      ?? (resumeMode === "paste" ? resumeText : undefined)}
                    isRerunning={isProcessing}
                    maxNotesChars={providerLimits?.notes_chars ?? 4000}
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
                      handleOptimizeStep2(notes, decisions);
                    }}
                  />
                </div>
              )}
            </>
          )}

          {activeSpace === "journey" && (
            <Suspense fallback={<SpaceSkeleton label="Loading journey" />}>
              <JourneyView
                onCraftSavedChapter={handleCraftSavedChapter}
                onAddProofForSkill={handleAddProofForSkill}
                refreshToken={journeyRefreshToken}
              />
            </Suspense>
          )}

          {activeSpace === "vault" && (
            <Suspense fallback={<SpaceSkeleton label="Loading proof vault" />}>
              <VaultView
                initialDraftSkill={vaultDraftSkill}
                onClearInitialDraftSkill={() => setVaultDraftSkill(null)}
                onVaultChanged={() => setJourneyRefreshToken((n) => n + 1)}
              />
            </Suspense>
          )}
        </section>
      </main>

      {/* Footer */}
      <footer className="w-full border-t border-line py-4 px-3 sm:px-6 text-xs text-ink-3 font-sans">
        <div className="max-w-5xl mx-auto flex flex-col sm:flex-row items-center justify-between gap-2">
          <span>Canto · Local app · model provider processes data</span>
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
      <Onboarding open={onboardingOpen} onDone={() => setOnboardingOpen(false)} />
      {isSettingsOpen && (
        <Suspense fallback={null}>
          <SettingsModal
            isOpen
            onClose={() => setIsSettingsOpen(false)}
            onSettingsSaved={handleSettingsSaved}
          />
        </Suspense>
      )}
    </div>
  );
}

export default App;
