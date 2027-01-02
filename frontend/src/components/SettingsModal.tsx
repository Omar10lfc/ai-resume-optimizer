import {
  useCallback,
  useEffect,
  useId,
  useRef,
  useState,
  type FC,
  type FormEvent as ReactFormEvent,
} from "react";
import { Tabs } from "@base-ui/react/tabs";
import {
  ArrowClockwise,
  Check,
  Globe,
  Info,
  Key,
  Lock,
  PlugsConnected,
  Shield,
  Trash,
  WarningCircle,
  X,
} from "@phosphor-icons/react";
import {
  MAX_BACKUP_BYTES,
  checkProviderHealthWithSettings,
  clearLocalWorkspaceData,
  deleteAllServerData,
  exportWorkspaceBackup,
  fetchLicenseStatus,
  getSettings,
  importWorkspaceBackup,
  saveSettings,
  triggerDownload,
  validateLicenseKey,
  type BackendStorageMode,
  type ExtensionSettings,
  type ProviderHealth,
} from "../api";
import type {
  LatexTemplate,
  LicenseStatus,
  LlmProviderId,
  PaperSize,
  RemotePreference,
} from "../types";
import {
  readCareerLogReminder,
  writeCareerLogReminder,
  type CareerLogReminderState,
  type ReminderCadence,
} from "../lib/bragTimeline";
import {
  MIN_PASSPHRASE_LENGTH,
  decryptWorkspaceBackup,
  encryptWorkspaceBackup,
  isEncryptedBackupText,
  summarizeBackupEnvelope,
  validatePassphrase,
} from "../lib/encryptedBackup";
import type { WorkspaceBackupEnvelope } from "../lib/localWorkspaceStore";
import { LLM_PROVIDER_OPTIONS, getProviderOption } from "../lib/llmProviders";
import { clearActiveSession } from "../lib/sessionReattach";
import { removeStorageValues } from "../lib/storage";
import { CantoDialog } from "./ui/CantoPrimitives";
import { HoldButton } from "./ui/HoldButton";
import { KeyReveal } from "./ui/KeyReveal";

/**
 * Connection settings and local/server data controls.
 * Preserves the api.ts storage contract (getSettings / saveSettings) and the
 * legacy localStorage/chrome.storage key removal set plus active session reset.
 * Backend URL and credentials stay intact when clearing local workspace data.
 */

export interface SettingsModalProps {
  isOpen: boolean;
  onClose: () => void;
  onSettingsSaved?: () => void;
  onLocalDataErased?: () => void;
  onServerDataDeleted?: () => void;
  onWorkspaceImported?: () => void;
  storageMode?: BackendStorageMode;
  initialTab?: SettingsTab;
  focusSection?: "triage" | null;
}

export const SettingsModal: FC<SettingsModalProps> = ({
  isOpen,
  onClose,
  onSettingsSaved,
  onLocalDataErased,
  onServerDataDeleted,
  onWorkspaceImported,
  storageMode = "local_sqlite",
  initialTab,
  focusSection = null,
}) => {
  if (!isOpen) return null;
  return (
    <SettingsDialog
      onClose={onClose}
      onSettingsSaved={onSettingsSaved}
      onLocalDataErased={onLocalDataErased}
      onServerDataDeleted={onServerDataDeleted}
      onWorkspaceImported={onWorkspaceImported}
      storageMode={storageMode}
      initialTab={initialTab}
      focusSection={focusSection}
    />
  );
};

const SETTINGS_TABS = [
  { id: "connection", label: "Connection" },
  { id: "preferences", label: "Export & fit" },
  { id: "data", label: "Data" },
] as const;

export type SettingsTab = (typeof SETTINGS_TABS)[number]["id"];

const SettingsDialog: FC<{
  onClose: () => void;
  onSettingsSaved?: () => void;
  onLocalDataErased?: () => void;
  onServerDataDeleted?: () => void;
  onWorkspaceImported?: () => void;
  storageMode: BackendStorageMode;
  initialTab?: SettingsTab;
  focusSection?: "triage" | null;
}> = ({
  onClose,
  onSettingsSaved,
  onLocalDataErased,
  onServerDataDeleted,
  onWorkspaceImported,
  storageMode,
  initialTab,
  focusSection = null,
}) => {
  const [settings, setSettings] = useState<ExtensionSettings>({
    backendUrl: "",
    appAuthUser: "",
    appAuthPass: "",
    customGroqKey: "",
    licenseKey: "",
    llmProvider: "",
    llmApiKey: "",
    llmModel: "",
    llmBaseUrl: "",
    paperSize: "letter",
    latexTemplate: "jake",
    triagePrefs: {
      authorizedCountries: [],
      needsSponsorship: false,
      remotePreference: "any",
      companyBlacklist: [],
    },
  });
  const [countriesInput, setCountriesInput] = useState("");
  const [blacklistInput, setBlacklistInput] = useState("");
  const [customModelMode, setCustomModelMode] = useState(false);
  const [testing, setTesting] = useState(false);
  const [testResult, setTestResult] = useState<ProviderHealth | null>(null);
  const [serverLocalAllowed, setServerLocalAllowed] = useState<boolean | null>(null);
  const [licenseStatus, setLicenseStatus] = useState<LicenseStatus | null>(null);
  const [licenseBusy, setLicenseBusy] = useState(false);
  const [licenseError, setLicenseError] = useState<string | null>(null);
  const [savedSuccess, setSavedSuccess] = useState(false);
  const [eraseDone, setEraseDone] = useState(false);
  const [deleteAllText, setDeleteAllText] = useState("");
  const [deleteAllBusy, setDeleteAllBusy] = useState(false);
  const [deleteAllDone, setDeleteAllDone] = useState(false);
  const [deleteAllError, setDeleteAllError] = useState<string | null>(null);
  const [backupBusy, setBackupBusy] = useState(false);
  const [backupMessage, setBackupMessage] = useState<string | null>(null);
  const [backupError, setBackupError] = useState<string | null>(null);
  const [cantoExportOpen, setCantoExportOpen] = useState(false);
  const [cantoPassphrase, setCantoPassphrase] = useState("");
  const [cantoPassphraseConfirm, setCantoPassphraseConfirm] = useState("");
  const [cantoRawToUnlock, setCantoRawToUnlock] = useState<string | null>(null);
  const [cantoUnlockPassphrase, setCantoUnlockPassphrase] = useState("");
  const [cantoPendingEnvelope, setCantoPendingEnvelope] = useState<WorkspaceBackupEnvelope | null>(null);
  const [cantoBusy, setCantoBusy] = useState(false);
  const [cantoMessage, setCantoMessage] = useState<string | null>(null);
  const [cantoError, setCantoError] = useState<string | null>(null);
  const [settingsTab, setSettingsTab] = useState<SettingsTab>(() =>
    focusSection === "triage" ? "preferences" : (initialTab ?? "connection"),
  );
  const [reminderState, setReminderState] = useState<CareerLogReminderState>({
    cadence: "off",
    lastPromptedAt: null,
    snoozedUntil: null,
    lastLoggedAt: null,
  });
  const [reminderDirty, setReminderDirty] = useState(false);

  const baseId = useId();
  const reminderSelectId = `${baseId}-career-log-reminder`;
  const reminderHintId = `${baseId}-career-log-reminder-hint`;
  const cantoPassId = `${baseId}-canto-pass`;
  const cantoConfirmId = `${baseId}-canto-confirm`;
  const cantoUnlockId = `${baseId}-canto-unlock`;
  const cantoWarnId = `${baseId}-canto-warn`;
  const cantoErrorId = `${baseId}-canto-error`;
  const firstInputRef = useRef<HTMLInputElement>(null);
  const triageSectionRef = useRef<HTMLFieldSetElement>(null);
  const triageFirstInputRef = useRef<HTMLInputElement>(null);
  const backupInputRef = useRef<HTMLInputElement>(null);
  const cantoInputRef = useRef<HTMLInputElement>(null);
  const cantoPassRef = useRef<HTMLInputElement>(null);
  const cantoUnlockRef = useRef<HTMLInputElement>(null);
  const cantoConfirmRestoreRef = useRef<HTMLButtonElement>(null);
  const unmountedRef = useRef(false);
  const licenseKeyRef = useRef("");
  const testSeqRef = useRef(0);

  const saveTimerRef = useRef<number | null>(null);
  const eraseDoneTimerRef = useRef<number | null>(null);

  useEffect(() => {
    licenseKeyRef.current = settings.licenseKey;
  }, [settings.licenseKey]);

  useEffect(() => {
    let active = true;
    void getSettings().then((loaded) => {
      if (!active) return;
      setSettings(loaded);
      setCountriesInput((loaded.triagePrefs?.authorizedCountries ?? []).join(", "));
      setBlacklistInput((loaded.triagePrefs?.companyBlacklist ?? []).join(", "));
      const loadedOpt = getProviderOption(loaded.llmProvider);
      if (loaded.llmModel && !loadedOpt.models.includes(loaded.llmModel)) {
        setCustomModelMode(true);
      }
      licenseKeyRef.current = loaded.licenseKey;
      void fetchLicenseStatus(loaded).then((status) => {
        if (active && status) setLicenseStatus(status);
      });
    });
    void readCareerLogReminder().then((loadedReminder) => {
      if (active) setReminderState(loadedReminder);
    });
    return () => {
      active = false;
    };
  }, []);

  useEffect(() => {
    unmountedRef.current = false;
    return () => {
      unmountedRef.current = true;
      if (saveTimerRef.current !== null) window.clearTimeout(saveTimerRef.current);
      if (eraseDoneTimerRef.current !== null) window.clearTimeout(eraseDoneTimerRef.current);
    };
  }, []);

  useEffect(() => {
    if (cantoExportOpen) cantoPassRef.current?.focus();
  }, [cantoExportOpen]);

  useEffect(() => {
    if (cantoRawToUnlock !== null) cantoUnlockRef.current?.focus();
  }, [cantoRawToUnlock]);

  useEffect(() => {
    if (cantoPendingEnvelope !== null) cantoConfirmRestoreRef.current?.focus();
  }, [cantoPendingEnvelope]);

  useEffect(() => {
    if (focusSection !== "triage") return;
    const raf = window.requestAnimationFrame(() => {
      const reduced =
        typeof window.matchMedia === "function" &&
        window.matchMedia("(prefers-reduced-motion: reduce)").matches;
      triageSectionRef.current?.scrollIntoView({
        behavior: reduced ? "auto" : "smooth",
        block: "start",
      });
      triageFirstInputRef.current?.focus({ preventScroll: true });
    });
    return () => window.cancelAnimationFrame(raf);
  }, [focusSection]);

  const requestClose = onClose;

  const clearConnectionProbe = (resetServerLocal = false) => {
    testSeqRef.current += 1;
    setTesting(false);
    setTestResult(null);
    if (resetServerLocal) {
      setServerLocalAllowed(null);
    }
  };

  const handleTestConnection = async () => {
    const seq = ++testSeqRef.current;
    setTesting(true);
    setTestResult(null);
    try {
      const result = await checkProviderHealthWithSettings(settings);
      if (unmountedRef.current || testSeqRef.current !== seq) return;
      setTestResult(result);
      if (result.llm && typeof result.llm.local_providers_enabled === "boolean") {
        setServerLocalAllowed(result.llm.local_providers_enabled);
      }
    } finally {
      if (!unmountedRef.current && testSeqRef.current === seq) {
        setTesting(false);
      }
    }
  };

  const handleVerifyLicense = async () => {
    const trimmed = settings.licenseKey.trim();
    if (!trimmed) {
      setLicenseError("Enter a Polar license key to verify it.");
      return;
    }
    setLicenseBusy(true);
    setLicenseError(null);
    try {
      const status = await validateLicenseKey(trimmed, settings);
      if (unmountedRef.current || licenseKeyRef.current.trim() !== trimmed) return;
      setLicenseStatus(status);
      if (status.unlocked && status.status === "granted") {
        await saveSettings({ licenseKey: trimmed });
      }
    } catch (err) {
      if (!unmountedRef.current && licenseKeyRef.current.trim() === trimmed) {
        setLicenseError(err instanceof Error ? err.message : "Could not verify license key.");
      }
    } finally {
      if (!unmountedRef.current) {
        setLicenseBusy(false);
      }
    }
  };

  const safeCheckoutUrl =
    licenseStatus?.checkout_url && /^https:\/\//i.test(licenseStatus.checkout_url)
      ? licenseStatus.checkout_url
      : null;

  const activeProvider = getProviderOption(settings.llmProvider);
  const localDisabledOnServer =
    activeProvider.isLocal &&
    (testResult?.llm?.local_providers_enabled === false || serverLocalAllowed === false);
  const activeKeyValue = settings.llmApiKey ?? settings.customGroqKey;
  const selectedModelPreset = customModelMode
    ? "__custom__"
    : (settings.llmModel && activeProvider.models.includes(settings.llmModel)
      ? settings.llmModel
      : "");

  const handleProviderChange = (nextId: LlmProviderId) => {
    const nextOpt = getProviderOption(nextId);
    setCustomModelMode(false);
    clearConnectionProbe(false);
    setSettings((prev) => {
      const prevId = prev.llmProvider ?? "";
      const sameGroqFamily =
        (prevId === "" || prevId === "groq") && (nextId === "" || nextId === "groq");
      const nextKey = nextOpt.isLocal
        ? ""
        : sameGroqFamily
          ? (prev.llmApiKey ?? prev.customGroqKey)
          : "";
      return {
        ...prev,
        llmProvider: nextId,
        llmApiKey: nextKey,
        customGroqKey: nextId === "" || nextId === "groq" ? nextKey : "",
        llmModel: "",
        llmBaseUrl: nextOpt.isLocal ? nextOpt.defaultBaseUrl : "",
      };
    });
  };

  const handleSave = async (e: ReactFormEvent) => {
    e.preventDefault();
    const prov = settings.llmProvider ?? "";
    const trimmedKey = (settings.llmApiKey ?? "").trim();
    const isGroqSlot = prov === "" || prov === "groq";
    const payload: ExtensionSettings = {
      ...settings,
      llmProvider: prov,
      llmApiKey: activeProvider.isLocal ? "" : trimmedKey,
      customGroqKey: isGroqSlot ? trimmedKey : "",
      llmModel: (settings.llmModel ?? "").trim(),
      llmBaseUrl: activeProvider.isLocal ? (settings.llmBaseUrl ?? "").trim() : "",
      paperSize: settings.paperSize === "a4" ? "a4" : "letter",
      latexTemplate:
        settings.latexTemplate === "r3sume-modern" || settings.latexTemplate === "r3sume-classic"
          ? settings.latexTemplate
          : "jake",
      triagePrefs: {
        authorizedCountries: countriesInput
          .split(",")
          .map((s) => s.trim())
          .filter(Boolean),
        needsSponsorship: Boolean(settings.triagePrefs?.needsSponsorship),
        remotePreference: settings.triagePrefs?.remotePreference ?? "any",
        companyBlacklist: blacklistInput
          .split(",")
          .map((s) => s.trim())
          .filter(Boolean),
      },
    };
    await saveSettings(payload);
    if (reminderDirty) {
      const latestReminder = await readCareerLogReminder();
      const enablingFromOff =
        latestReminder.cadence === "off" &&
        reminderState.cadence !== "off" &&
        latestReminder.lastPromptedAt === null &&
        latestReminder.lastLoggedAt === null;
      await writeCareerLogReminder({
        ...latestReminder,
        cadence: reminderState.cadence,
        lastPromptedAt: enablingFromOff
          ? Date.now() / 1000
          : latestReminder.lastPromptedAt,
        snoozedUntil:
          latestReminder.cadence === reminderState.cadence
            ? latestReminder.snoozedUntil
            : null,
      });
    }
    if (unmountedRef.current) return;
    setSavedSuccess(true);
    onSettingsSaved?.();
    if (saveTimerRef.current !== null) {
      window.clearTimeout(saveTimerRef.current);
    }
    saveTimerRef.current = window.setTimeout(() => {
      saveTimerRef.current = null;
      if (unmountedRef.current) return;
      setSavedSuccess(false);
      requestClose();
    }, 800);
  };

  const runLocalErase = useCallback(async () => {
    await removeStorageValues(
      ["savedResumeText", "pendingScrapedJob", "onboardedAt", "pendingUserNotes"],
      ["saved_resume_text", "pending_optimizer_notes", "onboardedAt"],
    );
    await clearActiveSession();
    if (unmountedRef.current) return;
    setEraseDone(true);
    if (eraseDoneTimerRef.current !== null) {
      window.clearTimeout(eraseDoneTimerRef.current);
    }
    eraseDoneTimerRef.current = window.setTimeout(() => {
      eraseDoneTimerRef.current = null;
      if (!unmountedRef.current) {
        setEraseDone(false);
      }
    }, 4000);
    onLocalDataErased?.();
  }, [onLocalDataErased]);

  const isStateless = storageMode === "stateless";

  const handleExportBackup = async () => {
    setBackupBusy(true);
    setBackupMessage(null);
    setBackupError(null);
    try {
      const envelope = await exportWorkspaceBackup();
      if (unmountedRef.current) return;
      const blob = new Blob([JSON.stringify(envelope, null, 2)], { type: "application/json" });
      const blobUrl = URL.createObjectURL(blob);
      const stamp = new Date().toISOString().slice(0, 10);
      triggerDownload(blobUrl, `canto-workspace-backup-${stamp}.json`);
      window.setTimeout(() => URL.revokeObjectURL(blobUrl), 1000);
      const debriefCount = envelope.interview_debriefs?.length ?? 0;
      setBackupMessage(
        `Exported ${envelope.applications.length} chapter${envelope.applications.length === 1 ? "" : "s"}, ${envelope.proof_items.length} Vault stor${envelope.proof_items.length === 1 ? "y" : "ies"}, and ${debriefCount} debrief${debriefCount === 1 ? "" : "s"}.`,
      );
    } catch (err) {
      if (!unmountedRef.current) {
        setBackupError(err instanceof Error ? err.message : "Could not export backup.");
      }
    } finally {
      if (!unmountedRef.current) setBackupBusy(false);
    }
  };

  const handleImportBackupFile = async (file: File | null) => {
    if (!file) return;
    if (file.size > MAX_BACKUP_BYTES) {
      setBackupMessage(null);
      setBackupError("Backup file exceeds the 15 MB limit.");
      if (backupInputRef.current) backupInputRef.current.value = "";
      return;
    }
    setBackupBusy(true);
    setBackupMessage(null);
    setBackupError(null);
    try {
      const raw = await file.text();
      const summary = await importWorkspaceBackup(raw);
      if (unmountedRef.current) return;
      setBackupMessage(
        `Imported ${summary.applications_added} chapter${summary.applications_added === 1 ? "" : "s"}, ${summary.proof_items_added} Vault stor${summary.proof_items_added === 1 ? "y" : "ies"}, and ${summary.debriefs_added} debrief${summary.debriefs_added === 1 ? "" : "s"}.`,
      );
      onWorkspaceImported?.();
    } catch (err) {
      if (!unmountedRef.current) {
        setBackupError(err instanceof Error ? err.message : "Could not import backup file.");
      }
    } finally {
      if (backupInputRef.current) backupInputRef.current.value = "";
      if (!unmountedRef.current) setBackupBusy(false);
    }
  };

  const resetCantoFlows = () => {
    setCantoExportOpen(false);
    setCantoPassphrase("");
    setCantoPassphraseConfirm("");
    setCantoRawToUnlock(null);
    setCantoUnlockPassphrase("");
    setCantoPendingEnvelope(null);
    setCantoError(null);
  };

  const handleDownloadEncryptedBackup = async () => {
    setCantoError(null);
    setCantoMessage(null);
    const passErr = validatePassphrase(cantoPassphrase);
    if (passErr) {
      setCantoError(passErr);
      return;
    }
    if (cantoPassphrase !== cantoPassphraseConfirm) {
      setCantoError("Passphrases do not match.");
      return;
    }
    const passphrase = cantoPassphrase;
    setCantoBusy(true);
    try {
      const envelope = await exportWorkspaceBackup();
      if (unmountedRef.current) return;
      const encrypted = await encryptWorkspaceBackup(envelope, passphrase);
      if (unmountedRef.current) return;
      const blob = new Blob([encrypted], { type: "application/octet-stream" });
      const blobUrl = URL.createObjectURL(blob);
      const stamp = new Date().toISOString().slice(0, 10);
      triggerDownload(blobUrl, `canto-backup-${stamp}.canto`);
      window.setTimeout(() => URL.revokeObjectURL(blobUrl), 1000);
      const counts = summarizeBackupEnvelope(envelope);
      setCantoPassphrase("");
      setCantoPassphraseConfirm("");
      setCantoExportOpen(false);
      setCantoMessage(
        `Encrypted backup saved (${counts.applications} chapter${counts.applications === 1 ? "" : "s"}, ${counts.proof_items} Vault stor${counts.proof_items === 1 ? "y" : "ies"}, ${counts.interview_debriefs} debrief${counts.interview_debriefs === 1 ? "" : "s"}).`,
      );
    } catch (err) {
      if (!unmountedRef.current) {
        setCantoError(err instanceof Error ? err.message : "Could not encrypt backup.");
      }
    } finally {
      if (!unmountedRef.current) setCantoBusy(false);
    }
  };

  const handleSelectCantoFile = async (file: File | null) => {
    if (!file) return;
    setCantoMessage(null);
    setCantoError(null);
    setCantoPendingEnvelope(null);
    setCantoRawToUnlock(null);
    setCantoUnlockPassphrase("");
    setCantoExportOpen(false);
    setCantoPassphrase("");
    setCantoPassphraseConfirm("");
    if (file.size > MAX_BACKUP_BYTES) {
      setCantoError("Backup file exceeds the 15 MB limit.");
      if (cantoInputRef.current) cantoInputRef.current.value = "";
      return;
    }
    try {
      const raw = await file.text();
      if (unmountedRef.current) return;
      if (isEncryptedBackupText(raw)) {
        setCantoRawToUnlock(raw);
      } else {
        const { parseAndValidateWorkspaceBackup } = await import("../lib/localWorkspaceStore");
        const envelope = parseAndValidateWorkspaceBackup(raw);
        if (!unmountedRef.current) setCantoPendingEnvelope(envelope);
      }
    } catch (err) {
      if (!unmountedRef.current) {
        setCantoError(err instanceof Error ? err.message : "Could not read backup file.");
      }
    } finally {
      if (cantoInputRef.current) cantoInputRef.current.value = "";
    }
  };

  const handleUnlockCantoBackup = async () => {
    if (!cantoRawToUnlock) return;
    setCantoError(null);
    setCantoBusy(true);
    try {
      const envelope = await decryptWorkspaceBackup(cantoRawToUnlock, cantoUnlockPassphrase);
      if (unmountedRef.current) return;
      setCantoUnlockPassphrase("");
      setCantoRawToUnlock(null);
      setCantoPendingEnvelope(envelope);
    } catch (err) {
      if (!unmountedRef.current) {
        setCantoError(err instanceof Error ? err.message : "Wrong passphrase or tampered backup file.");
      }
    } finally {
      if (!unmountedRef.current) setCantoBusy(false);
    }
  };

  const handleConfirmCantoRestore = async () => {
    if (!cantoPendingEnvelope) return;
    setCantoError(null);
    setCantoBusy(true);
    try {
      const summary = await importWorkspaceBackup(cantoPendingEnvelope);
      if (unmountedRef.current) return;
      setCantoPendingEnvelope(null);
      setCantoMessage(
        `Restored ${summary.applications_added} chapter${summary.applications_added === 1 ? "" : "s"}, ${summary.proof_items_added} Vault stor${summary.proof_items_added === 1 ? "y" : "ies"}, and ${summary.debriefs_added} debrief${summary.debriefs_added === 1 ? "" : "s"}.`,
      );
      onWorkspaceImported?.();
    } catch (err) {
      if (!unmountedRef.current) {
        setCantoError(err instanceof Error ? err.message : "Could not restore backup.");
      }
    } finally {
      if (!unmountedRef.current) setCantoBusy(false);
    }
  };

  const handleDeleteAll = async () => {
    if (deleteAllText.trim().toUpperCase() !== "DELETE ALL") {
      setDeleteAllError("Type DELETE ALL to confirm this destructive action.");
      return;
    }
    setDeleteAllBusy(true);
    setDeleteAllError(null);
    try {
      if (isStateless) {
        await clearLocalWorkspaceData();
        if (unmountedRef.current) return;
        setDeleteAllDone(true);
        setDeleteAllText("");
        onServerDataDeleted?.();
        return;
      }
      const outcome = await deleteAllServerData();
      if (unmountedRef.current) return;
      if (!outcome.ok) {
        setDeleteAllError(outcome.detail);
        return;
      }
      setDeleteAllDone(true);
      setDeleteAllText("");
      onServerDataDeleted?.();
    } catch {
      if (!unmountedRef.current) {
        setDeleteAllError(
          isStateless
            ? "Could not clear local workspace storage."
            : "Delete failed. Check that the backend is running.",
        );
      }
    } finally {
      if (!unmountedRef.current) {
        setDeleteAllBusy(false);
      }
    }
  };

  return (
    <CantoDialog
      open
      onOpenChange={(next) => {
        if (!next) requestClose();
      }}
      ariaLabelledBy="settings-title"
      initialFocus={focusSection === "triage" ? triageFirstInputRef : firstInputRef}
      backdropClassName="backdrop-blur-sm"
      popupClassName="w-[min(100vw-1.5rem,28rem)] max-w-md p-0 max-h-[90dvh] flex flex-col overflow-hidden"
    >
        <div className="shrink-0 flex items-center justify-between px-5 pt-5 pb-3 border-b border-line">
          <div className="flex items-center gap-2.5">
            <div className="p-2 rounded-md2 bg-accent-tint text-accent border border-accent/20">
              <PlugsConnected weight="bold" className="w-4.5 h-4.5" />
            </div>
            <div>
              <h2 id="settings-title" className="text-[15px] font-semibold text-ink leading-snug">
                Canto settings
              </h2>
              <p className="text-xs text-ink-3">Backend connection and local storage</p>
            </div>
          </div>
          <button
            type="button"
            onClick={requestClose}
            aria-label="Close settings"
            className="w-9 h-9 flex items-center justify-center rounded-sm2 text-ink-3 hover:text-ink hover:bg-raised-hover press-scale cursor-pointer"
          >
            <X weight="bold" className="w-4 h-4" />
          </button>
        </div>

        <Tabs.Root
          value={settingsTab}
          onValueChange={(val) => {
            if (val === "connection" || val === "preferences" || val === "data") {
              setSettingsTab(val);
            }
          }}
        >
          <Tabs.List
            activateOnFocus
            aria-label="Settings sections"
            className="shrink-0 grid grid-cols-3 gap-1 px-5 pt-2.5 border-b border-line bg-surface"
          >
            {SETTINGS_TABS.map((tab) => {
              const isSelected = settingsTab === tab.id;
              return (
                <Tabs.Tab
                  key={tab.id}
                  id={`settings-tab-${tab.id}`}
                  value={tab.id}
                  aria-controls={`settings-panel-${tab.id}`}
                  className={`min-h-9 px-2 pb-2 text-[13px] whitespace-nowrap border-b-2 cursor-pointer transition-colors duration-150 motion-reduce:transition-none ${
                    isSelected
                      ? "border-accent text-accent font-semibold"
                      : "border-transparent text-ink-2 font-medium hover:text-ink"
                  }`}
                >
                  {tab.label}
                </Tabs.Tab>
              );
            })}
          </Tabs.List>
        </Tabs.Root>

        <form onSubmit={handleSave} className="flex flex-col flex-1 min-h-0">
          <div className="flex-1 min-h-0 overflow-y-auto px-5 py-4">
            <div
              id="settings-panel-connection"
              role="tabpanel"
              aria-labelledby="settings-tab-connection"
              tabIndex={0}
              hidden={settingsTab !== "connection"}
              className="space-y-4"
            >
            <div>
              <label htmlFor="settings-backend-url" className="field-label flex items-center gap-1.5">
                <Globe weight="bold" className="w-3.5 h-3.5 text-accent" />
                Backend server URL
              </label>
              <input
                ref={firstInputRef}
                id="settings-backend-url"
                type="text"
                inputMode="url"
                value={settings.backendUrl}
                onChange={(e) => {
                  const nextVal = e.target.value;
                  clearConnectionProbe(true);
                  setSettings((prev) => ({ ...prev, backendUrl: nextVal }));
                }}
                placeholder="http://localhost:8000 (or cloud endpoint)"
                className="input input-sm"
              />
              <p className="text-xs text-ink-3 mt-1 max-w-[65ch] leading-relaxed">
                Leave blank on the web to use same-origin /api. In the extension, set your server URL.
              </p>
            </div>

            <div className="pt-3 border-t border-line space-y-3">
              <div>
                <label htmlFor="settings-llm-provider" className="field-label flex items-center gap-1.5">
                  <Key weight="bold" className="w-3.5 h-3.5 text-warn" />
                  AI provider &amp; key (BYOK)
                </label>
                <select
                  id="settings-llm-provider"
                  aria-describedby="settings-llm-provider-hint"
                  value={settings.llmProvider ?? ""}
                  onChange={(e) => handleProviderChange(e.target.value as LlmProviderId)}
                  className="input input-sm"
                >
                  {LLM_PROVIDER_OPTIONS.map((opt) => (
                    <option key={opt.id || "default"} value={opt.id}>
                      {opt.label}
                    </option>
                  ))}
                </select>
                <p id="settings-llm-provider-hint" className="text-xs text-ink-3 mt-1 max-w-[65ch] leading-relaxed">
                  {activeProvider.setupHint}{" "}
                  {activeProvider.keyConsoleUrl && activeProvider.keyConsoleLabel && (
                    <a
                      href={activeProvider.keyConsoleUrl}
                      target="_blank"
                      rel="noreferrer noopener"
                      className="text-accent font-medium underline underline-offset-2"
                    >
                      {activeProvider.keyConsoleLabel}
                      <span className="sr-only"> (opens in a new tab)</span>
                    </a>
                  )}
                </p>
              </div>

              {!activeProvider.isLocal && (
                <div>
                  <label htmlFor="settings-llm-key" className="field-label">
                    {activeProvider.id
                      ? `${activeProvider.label} API key`
                      : "Your Groq API key (optional)"}
                  </label>
                  <KeyReveal
                    id="settings-llm-key"
                    ariaDescribedBy="settings-llm-key-hint"
                    value={activeKeyValue}
                    onChange={(nextVal) => {
                      clearConnectionProbe(false);
                      setSettings((prev) => ({
                        ...prev,
                        llmApiKey: nextVal,
                        customGroqKey:
                          (prev.llmProvider ?? "") === "" || prev.llmProvider === "groq"
                            ? nextVal
                            : "",
                      }));
                    }}
                    placeholder={activeProvider.keyPlaceholder}
                  />
                  <p id="settings-llm-key-hint" className="text-xs text-ink-3 mt-1 max-w-[65ch] leading-relaxed">
                    Sent per request only. Stored locally in this browser or extension.
                  </p>
                </div>
              )}

              {activeProvider.isLocal && (
                <div>
                  <label htmlFor="settings-llm-base-url" className="field-label">
                    Local endpoint URL
                  </label>
                  <input
                    id="settings-llm-base-url"
                    type="text"
                    inputMode="url"
                    aria-describedby={localDisabledOnServer ? "settings-llm-base-url-hint settings-llm-local-disabled" : "settings-llm-base-url-hint"}
                    value={settings.llmBaseUrl ?? ""}
                    onChange={(e) => {
                      const nextVal = e.target.value;
                      clearConnectionProbe(false);
                      setSettings((prev) => ({ ...prev, llmBaseUrl: nextVal }));
                    }}
                    placeholder={activeProvider.defaultBaseUrl}
                    className="input input-sm"
                  />
                  <p id="settings-llm-base-url-hint" className="text-xs text-ink-3 mt-1 max-w-[65ch] leading-relaxed">
                    Loopback only (localhost or 127.0.0.1, port 1024 to 65535).
                  </p>
                  {localDisabledOnServer && (
                    <p id="settings-llm-local-disabled" role="alert" className="text-xs text-warn mt-1 leading-relaxed">
                      This hosted server disables local model endpoints. Pick a cloud provider key above or connect to a local Canto backend.
                    </p>
                  )}
                </div>
              )}

              {activeProvider.models.length > 0 && (
                <div className="space-y-2">
                  <label htmlFor="settings-llm-model-select" className="field-label">
                    Model (optional)
                  </label>
                  <select
                    id="settings-llm-model-select"
                    value={selectedModelPreset}
                    onChange={(e) => {
                      const val = e.target.value;
                      if (val === "__custom__") {
                        setCustomModelMode(true);
                      } else {
                        setCustomModelMode(false);
                        clearConnectionProbe(false);
                        setSettings((prev) => ({ ...prev, llmModel: val }));
                      }
                    }}
                    className="input input-sm"
                  >
                    <option value="">Provider default</option>
                    {activeProvider.models.map((m) => (
                      <option key={m} value={m}>
                        {m}
                      </option>
                    ))}
                    <option value="__custom__">Custom model ID...</option>
                  </select>
                  {customModelMode && (
                    <div>
                      <label htmlFor="settings-llm-model-custom" className="sr-only">
                        Custom model ID
                      </label>
                      <input
                        id="settings-llm-model-custom"
                        type="text"
                        autoComplete="off"
                        spellCheck={false}
                        value={settings.llmModel ?? ""}
                        onChange={(e) => {
                          const nextVal = e.target.value;
                          clearConnectionProbe(false);
                          setSettings((prev) => ({ ...prev, llmModel: nextVal }));
                        }}
                        placeholder="e.g. qwen2.5:14b or gpt-4.1-mini"
                        className="input input-sm"
                      />
                    </div>
                  )}
                </div>
              )}
            </div>

            <div className="pt-3 border-t border-line space-y-2">
              <label htmlFor="settings-license-key" className="field-label flex items-center gap-1.5">
                <Key weight="bold" className="w-3.5 h-3.5 text-accent" />
                Canto license key (optional)
              </label>
              <div className="flex flex-col sm:flex-row gap-2 items-stretch sm:items-center">
                <input
                  id="settings-license-key"
                  type="text"
                  autoComplete="off"
                  spellCheck={false}
                  value={settings.licenseKey}
                  onChange={(e) => {
                    const nextVal = e.target.value;
                    setSettings((prev) => ({ ...prev, licenseKey: nextVal }));
                    setLicenseError(null);
                  }}
                  placeholder="CANTO-..."
                  className="input input-sm flex-1 min-w-0"
                />
                <button
                  type="button"
                  onClick={() => void handleVerifyLicense()}
                  disabled={licenseBusy || !settings.licenseKey.trim()}
                  className="btn btn-secondary btn-sm min-h-9 shrink-0"
                >
                  {licenseBusy ? "Checking..." : "Verify key"}
                </button>
              </div>
              {licenseError && (
                <p role="alert" className="text-xs text-danger leading-relaxed">
                  {licenseError}
                </p>
              )}
              <div aria-live="polite" className="space-y-1.5">
                {!licenseError && licenseStatus && (licenseStatus.required || licenseStatus.status !== "not_required") && (
                  <p
                    className={`text-xs leading-relaxed tabular-nums ${
                      licenseStatus.status === "granted"
                        ? "text-ok"
                        : licenseStatus.status === "trial"
                          ? "text-ink-2"
                          : "text-warn"
                    }`}
                  >
                    {licenseStatus.status === "granted"
                      ? `Lifetime license active${licenseStatus.display_key ? ` (${licenseStatus.display_key})` : ""}.`
                      : licenseStatus.message}
                  </p>
                )}
              </div>
              <div className="flex flex-wrap items-center justify-between gap-2 text-xs text-ink-3">
                <span>Validated directly with Polar. No billing data is stored on this server.</span>
                {safeCheckoutUrl && (
                  <a
                    href={safeCheckoutUrl}
                    target="_blank"
                    rel="noreferrer noopener"
                    className="text-accent font-medium underline underline-offset-2 min-h-6 inline-flex items-center"
                  >
                    Get a lifetime license
                    <span className="sr-only"> (opens in a new tab)</span>
                  </a>
                )}
              </div>
            </div>

            <div className="pt-3 border-t border-line">
              <span className="field-label flex items-center gap-1.5">
                <Shield weight="bold" className="w-3.5 h-3.5 text-ok" />
                Backend Basic Auth (if the server enables it)
              </span>
              <div className="grid grid-cols-2 gap-2">
                <div>
                  <label htmlFor="settings-auth-user" className="sr-only">
                    Basic Auth username
                  </label>
                  <input
                    id="settings-auth-user"
                    type="text"
                    autoComplete="off"
                    value={settings.appAuthUser}
                    onChange={(e) => {
                      const nextVal = e.target.value;
                      clearConnectionProbe(false);
                      setSettings((prev) => ({ ...prev, appAuthUser: nextVal }));
                    }}
                    placeholder="Username"
                    className="input input-sm"
                  />
                </div>
                <div>
                  <label htmlFor="settings-auth-pass" className="sr-only">
                    Basic Auth password
                  </label>
                  <input
                    id="settings-auth-pass"
                    type="password"
                    autoComplete="new-password"
                    value={settings.appAuthPass}
                    onChange={(e) => {
                      const nextVal = e.target.value;
                      clearConnectionProbe(false);
                      setSettings((prev) => ({ ...prev, appAuthPass: nextVal }));
                    }}
                    placeholder="Password"
                    className="input input-sm"
                  />
                </div>
              </div>
            </div>
            </div>

            <div
              id="settings-panel-preferences"
              role="tabpanel"
              aria-labelledby="settings-tab-preferences"
              tabIndex={0}
              hidden={settingsTab !== "preferences"}
              className="space-y-4"
            >
            <div className="space-y-3">
              <div>
                <label htmlFor="settings-paper-size" className="field-label">
                  Export paper size
                </label>
                <select
                  id="settings-paper-size"
                  aria-describedby="settings-paper-size-hint"
                  value={settings.paperSize ?? "letter"}
                  onChange={(e) => {
                    const nextSize: PaperSize = e.target.value === "a4" ? "a4" : "letter";
                    setSettings((prev) => ({ ...prev, paperSize: nextSize }));
                  }}
                  className="input input-sm"
                >
                  <option value="letter">US Letter (8.5 x 11 in)</option>
                  <option value="a4">A4 (210 x 297 mm)</option>
                </select>
                <p id="settings-paper-size-hint" className="text-xs text-ink-3 mt-1 max-w-[65ch] leading-relaxed">
                  Applies to exported resume and cover letter PDFs and LaTeX files. Saved locally.
                </p>
              </div>
              <div>
                <label htmlFor="settings-latex-template" className="field-label">
                  LaTeX template
                </label>
                <select
                  id="settings-latex-template"
                  aria-describedby="settings-latex-template-hint"
                  value={settings.latexTemplate ?? "jake"}
                  onChange={(e) => {
                    const val = e.target.value;
                    const nextTpl: LatexTemplate =
                      val === "r3sume-modern" || val === "r3sume-classic" ? val : "jake";
                    setSettings((prev) => ({ ...prev, latexTemplate: nextTpl }));
                  }}
                  className="input input-sm"
                >
                  <option value="jake">Jake&apos;s Resume (default)</option>
                  <option value="r3sume-modern">Jake&apos;s Template - Modern (sans-serif, navy)</option>
                  <option value="r3sume-classic">Jake&apos;s Template - Classic (serif, black)</option>
                </select>
                <p id="settings-latex-template-hint" className="text-xs text-ink-3 mt-1 max-w-[65ch] leading-relaxed">
                  Used for LaTeX PDF compilation and downloadable .tex files (including cover letters). Saved locally.
                </p>
              </div>
            </div>

            <fieldset ref={triageSectionRef} className="pt-3 border-t border-line space-y-3 scroll-mt-4">
              <legend className="field-label">Job fit preferences</legend>
              <div>
                <label htmlFor="settings-auth-countries" className="field-label">
                  Authorized work countries
                </label>
                <input
                  ref={triageFirstInputRef}
                  id="settings-auth-countries"
                  type="text"
                  aria-describedby="settings-auth-countries-hint"
                  value={countriesInput}
                  onChange={(e) => setCountriesInput(e.target.value)}
                  placeholder="e.g. Germany, EU, UK"
                  className="input input-sm"
                />
                <p id="settings-auth-countries-hint" className="text-xs text-ink-3 mt-1 max-w-[65ch] leading-relaxed">
                  Comma-separated. Used only to surface optional location warnings in Step 1.
                </p>
              </div>
              <label
                htmlFor="settings-needs-sponsorship"
                className="flex items-start gap-2 min-h-6 py-0.5 text-xs text-ink-2 cursor-pointer"
              >
                <input
                  id="settings-needs-sponsorship"
                  type="checkbox"
                  checked={Boolean(settings.triagePrefs?.needsSponsorship)}
                  onChange={(e) => {
                    const checked = e.target.checked;
                    setSettings((prev) => ({
                      ...prev,
                      triagePrefs: {
                        authorizedCountries: prev.triagePrefs?.authorizedCountries ?? [],
                        needsSponsorship: checked,
                        remotePreference: prev.triagePrefs?.remotePreference ?? "any",
                        companyBlacklist: prev.triagePrefs?.companyBlacklist ?? [],
                      },
                    }));
                  }}
                  className="mt-0.5 shrink-0 accent-[var(--accent)]"
                />
                <span>I need visa sponsorship to work in a new country</span>
              </label>
              <div>
                <label htmlFor="settings-remote-pref" className="field-label">
                  Work arrangement preference
                </label>
                <select
                  id="settings-remote-pref"
                  aria-describedby="settings-remote-pref-hint"
                  value={settings.triagePrefs?.remotePreference ?? "any"}
                  onChange={(e) => {
                    const val = e.target.value;
                    const nextPref: RemotePreference =
                      val === "remote_only" || val === "hybrid_ok" || val === "onsite_ok"
                        ? val
                        : "any";
                    setSettings((prev) => ({
                      ...prev,
                      triagePrefs: {
                        authorizedCountries: prev.triagePrefs?.authorizedCountries ?? [],
                        needsSponsorship: Boolean(prev.triagePrefs?.needsSponsorship),
                        remotePreference: nextPref,
                        companyBlacklist: prev.triagePrefs?.companyBlacklist ?? [],
                      },
                    }));
                  }}
                  className="input input-sm"
                >
                  <option value="any">Any arrangement</option>
                  <option value="remote_only">Remote only</option>
                  <option value="hybrid_ok">Hybrid or remote</option>
                  <option value="onsite_ok">On-site ok</option>
                </select>
                <p id="settings-remote-pref-hint" className="text-xs text-ink-3 mt-1 max-w-[65ch] leading-relaxed">
                  Flags mismatches during review. Never blocks you from applying.
                </p>
              </div>
              <div>
                <label htmlFor="settings-company-blacklist" className="field-label">
                  Companies to flag (optional)
                </label>
                <input
                  id="settings-company-blacklist"
                  type="text"
                  aria-describedby="settings-company-blacklist-hint"
                  value={blacklistInput}
                  onChange={(e) => setBlacklistInput(e.target.value)}
                  placeholder="e.g. Northline Freight, Redpine Systems"
                  className="input input-sm"
                />
                <p id="settings-company-blacklist-hint" className="text-xs text-ink-3 mt-1 max-w-[65ch] leading-relaxed">
                  Comma-separated names saved in this browser or extension and sent to your configured Canto server during Step 1 checks.
                </p>
              </div>
            </fieldset>

            <fieldset className="pt-3 border-t border-line space-y-2">
              <legend className="field-label">Career Log reminders</legend>
              <div>
                <label htmlFor={reminderSelectId} className="sr-only">
                  Career Log reminder frequency
                </label>
                <select
                  id={reminderSelectId}
                  aria-describedby={reminderHintId}
                  value={reminderState.cadence}
                  onChange={(e) => {
                    const val = e.target.value;
                    const nextCadence: ReminderCadence =
                      val === "monthly" || val === "quarterly" ? val : "off";
                    setReminderDirty(true);
                    setReminderState((prev) => ({
                      ...prev,
                      cadence: nextCadence,
                      snoozedUntil: null,
                    }));
                  }}
                  className="input input-sm"
                >
                  <option value="off">Off</option>
                  <option value="monthly">Monthly (every 30 days)</option>
                  <option value="quarterly">Quarterly (every 90 days)</option>
                </select>
                <p id={reminderHintId} className="text-xs text-ink-3 mt-1 max-w-[65ch] leading-relaxed">
                  Shows a calm in-app reminder banner when it is time to log recent wins. Stored locally in your browser with zero extra permissions.
                </p>
              </div>
            </fieldset>
            </div>

            <div
              id="settings-panel-data"
              role="tabpanel"
              aria-labelledby="settings-tab-data"
              tabIndex={0}
              hidden={settingsTab !== "data"}
              className="space-y-4"
            >
            {/* Danger zone: local browser / extension data */}
            <div>
              <span className="field-label flex items-center gap-1.5">
                <WarningCircle weight="bold" className="w-3.5 h-3.5 text-danger" />
                Local workspace data
              </span>
              <p id="forget-local-hint" className="text-xs text-ink-3 mb-2.5 max-w-[65ch] leading-relaxed">
                Hold for 1.5s (or press Enter twice) to clear your saved resume, captured job, notes,
                active session, and onboarding flag. Connection settings stay saved.
              </p>
              <div className="flex flex-wrap items-center gap-2">
                <HoldButton
                  label="Forget local data"
                  armedLabel="Press Enter again to confirm erase"
                  doneLabel="Erased"
                  done={eraseDone}
                  describedBy="forget-local-hint"
                  onConfirm={() => void runLocalErase()}
                />
                {eraseDone && (
                  <span className="flex items-center gap-1 text-xs text-ok">
                    <Check weight="bold" className="w-3.5 h-3.5" aria-hidden="true" />
                    Local data cleared
                  </span>
                )}
              </div>
            </div>

            {/* Encrypted .canto backup (recommended) */}
            <div className="pt-3 border-t border-line space-y-2.5">
              <div className="space-y-1">
                <span className="field-label flex items-center gap-1.5">
                  <Lock weight="bold" className="w-3.5 h-3.5 text-accent" aria-hidden="true" />
                  Encrypted .canto backup (recommended)
                </span>
                <p className="text-xs text-ink-3 max-w-[65ch] leading-relaxed">
                  Encrypts your chapters, Proof Vault stories, and interview debriefs inside your browser with AES-256-GCM (PBKDF2-SHA256, 600,000 iterations). Safe to store in Drive, iCloud, or OneDrive. Your passphrase never leaves this browser and cannot be recovered if lost.
                </p>
              </div>
              <div className="flex flex-wrap items-center gap-2">
                <button
                  type="button"
                  disabled={cantoBusy}
                  onClick={() => {
                    if (cantoExportOpen) {
                      resetCantoFlows();
                      return;
                    }
                    setCantoRawToUnlock(null);
                    setCantoUnlockPassphrase("");
                    setCantoPendingEnvelope(null);
                    setCantoError(null);
                    setCantoMessage(null);
                    setCantoExportOpen(true);
                  }}
                  className="btn btn-primary btn-sm min-h-9"
                >
                  Export encrypted .canto
                </button>
                <button
                  type="button"
                  disabled={cantoBusy}
                  onClick={() => cantoInputRef.current?.click()}
                  className="btn btn-secondary btn-sm min-h-9"
                >
                  Restore .canto backup
                </button>
                <input
                  ref={cantoInputRef}
                  type="file"
                  accept=".canto,application/json,.json"
                  aria-label="Select encrypted .canto backup file"
                  className="sr-only"
                  onChange={(e) => void handleSelectCantoFile(e.target.files?.[0] ?? null)}
                />
              </div>

              {cantoExportOpen && (
                <div className="rounded-md2 border border-line bg-inset p-3.5 space-y-3">
                  <p id={cantoWarnId} className="text-xs text-gold leading-relaxed">
                    Passphrase cannot be recovered. Store it in a password manager before downloading this file.
                  </p>
                  <div className="grid grid-cols-1 sm:grid-cols-2 gap-2.5">
                    <div className="space-y-1">
                      <label htmlFor={cantoPassId} className="block text-xs font-medium text-ink-2">
                        Passphrase ({MIN_PASSPHRASE_LENGTH}+ characters)
                      </label>
                      <input
                        ref={cantoPassRef}
                        id={cantoPassId}
                        type="password"
                        autoComplete="new-password"
                        value={cantoPassphrase}
                        aria-invalid={Boolean(cantoError) || undefined}
                        aria-describedby={cantoError ? `${cantoWarnId} ${cantoErrorId}` : cantoWarnId}
                        onChange={(e) => {
                          setCantoPassphrase(e.target.value);
                          if (cantoError) setCantoError(null);
                        }}
                        onKeyDown={(e) => {
                          if (e.key === "Enter") {
                            e.preventDefault();
                            if (!cantoBusy) void handleDownloadEncryptedBackup();
                          }
                        }}
                        placeholder="Enter a strong passphrase"
                        className="input input-sm"
                      />
                    </div>
                    <div className="space-y-1">
                      <label htmlFor={cantoConfirmId} className="block text-xs font-medium text-ink-2">
                        Confirm passphrase
                      </label>
                      <input
                        id={cantoConfirmId}
                        type="password"
                        autoComplete="new-password"
                        value={cantoPassphraseConfirm}
                        aria-invalid={Boolean(cantoError) || undefined}
                        aria-describedby={cantoError ? `${cantoWarnId} ${cantoErrorId}` : cantoWarnId}
                        onChange={(e) => {
                          setCantoPassphraseConfirm(e.target.value);
                          if (cantoError) setCantoError(null);
                        }}
                        onKeyDown={(e) => {
                          if (e.key === "Enter") {
                            e.preventDefault();
                            if (!cantoBusy) void handleDownloadEncryptedBackup();
                          }
                        }}
                        placeholder="Re-enter passphrase"
                        className="input input-sm"
                      />
                    </div>
                  </div>
                  <div className="flex flex-wrap items-center gap-2">
                    <button
                      type="button"
                      disabled={cantoBusy}
                      onClick={() => void handleDownloadEncryptedBackup()}
                      className="btn btn-primary btn-sm min-h-9"
                    >
                      {cantoBusy ? "Encrypting..." : "Download .canto backup"}
                    </button>
                    <button
                      type="button"
                      disabled={cantoBusy}
                      onClick={resetCantoFlows}
                      className="btn btn-ghost btn-sm min-h-9"
                    >
                      Cancel
                    </button>
                  </div>
                </div>
              )}

              {cantoRawToUnlock !== null && (
                <div className="rounded-md2 border border-line bg-inset p-3.5 space-y-2.5">
                  <label htmlFor={cantoUnlockId} className="block text-xs font-medium text-ink-2">
                    Enter passphrase to unlock this .canto backup
                  </label>
                  <div className="flex flex-col sm:flex-row gap-2 sm:items-center">
                    <input
                      ref={cantoUnlockRef}
                      id={cantoUnlockId}
                      type="password"
                      autoComplete="current-password"
                      value={cantoUnlockPassphrase}
                      aria-invalid={Boolean(cantoError) || undefined}
                      aria-describedby={cantoError ? cantoErrorId : undefined}
                      onChange={(e) => {
                        setCantoUnlockPassphrase(e.target.value);
                        if (cantoError) setCantoError(null);
                      }}
                      onKeyDown={(e) => {
                        if (e.key === "Enter") {
                          e.preventDefault();
                          if (!cantoBusy && cantoUnlockPassphrase) void handleUnlockCantoBackup();
                        }
                      }}
                      placeholder="Backup passphrase"
                      className="input input-sm flex-1"
                    />
                    <button
                      type="button"
                      disabled={cantoBusy || !cantoUnlockPassphrase}
                      onClick={() => void handleUnlockCantoBackup()}
                      className="btn btn-primary btn-sm min-h-9 shrink-0"
                    >
                      {cantoBusy ? "Unlocking..." : "Unlock backup"}
                    </button>
                    <button
                      type="button"
                      disabled={cantoBusy}
                      onClick={resetCantoFlows}
                      className="btn btn-ghost btn-sm min-h-9 shrink-0"
                    >
                      Cancel
                    </button>
                  </div>
                </div>
              )}

              {cantoPendingEnvelope !== null && (() => {
                const counts = summarizeBackupEnvelope(cantoPendingEnvelope);
                return (
                  <div className="rounded-md2 border border-accent/35 bg-accent-tint p-3.5 space-y-2.5">
                    <p className="text-xs font-semibold text-ink">
                      Ready to restore (schema v{counts.schema_version})
                    </p>
                    <p className="text-xs text-ink-2 leading-relaxed tabular-nums">
                      {counts.applications} chapter{counts.applications === 1 ? "" : "s"}, {counts.proof_items} Vault stor{counts.proof_items === 1 ? "y" : "ies"}, {counts.interview_debriefs} debrief{counts.interview_debriefs === 1 ? "" : "s"} ({counts.questions} question{counts.questions === 1 ? "" : "s"}). Existing duplicates are skipped safely.
                    </p>
                    <div className="flex flex-wrap items-center gap-2">
                      <button
                        ref={cantoConfirmRestoreRef}
                        type="button"
                        disabled={cantoBusy}
                        onClick={() => void handleConfirmCantoRestore()}
                        className="btn btn-primary btn-sm min-h-9"
                      >
                        {cantoBusy ? "Restoring..." : "Confirm restore"}
                      </button>
                      <button
                        type="button"
                        disabled={cantoBusy}
                        onClick={resetCantoFlows}
                        className="btn btn-ghost btn-sm min-h-9"
                      >
                        Cancel
                      </button>
                    </div>
                  </div>
                );
              })()}

              <div aria-live="polite">
                {cantoMessage && (
                  <p className="flex items-center gap-1 text-xs text-ok">
                    <Check weight="bold" className="w-3.5 h-3.5 shrink-0" aria-hidden="true" />
                    {cantoMessage}
                  </p>
                )}
                {cantoError && (
                  <p id={cantoErrorId} role="alert" className="flex items-start gap-1.5 text-xs text-danger leading-relaxed">
                    <WarningCircle weight="bold" className="w-3.5 h-3.5 shrink-0 mt-0.5" aria-hidden="true" />
                    {cantoError}
                  </p>
                )}
              </div>
            </div>

            {/* Workspace backup (JSON) */}
            <div className="pt-3 border-t border-line">
              <span className="field-label">Workspace backup (JSON)</span>
              <p className="text-xs text-ink-3 mb-2.5 max-w-[65ch] leading-relaxed">
                {isStateless
                  ? "Browser-local storage active on this hosted backend. Chapters and Proof Vault stories stay in this browser; export a JSON backup to keep a copy or move devices."
                  : "Export your Journey chapters, runs, Proof Vault stories, and interview debriefs as JSON (saved locally on this computer with automatic crash-safe backups; duplicates are skipped)."}
              </p>
              <div className="flex flex-wrap items-center gap-2">
                <button
                  type="button"
                  disabled={backupBusy}
                  onClick={() => void handleExportBackup()}
                  className="btn btn-secondary btn-sm min-h-9"
                >
                  Export backup (JSON)
                </button>
                <button
                  type="button"
                  disabled={backupBusy}
                  onClick={() => backupInputRef.current?.click()}
                  className="btn btn-secondary btn-sm min-h-9"
                >
                  Import backup (JSON)
                </button>
                <input
                  ref={backupInputRef}
                  type="file"
                  accept="application/json,.json"
                  aria-label="Import workspace backup JSON"
                  className="sr-only"
                  onChange={(e) => void handleImportBackupFile(e.target.files?.[0] ?? null)}
                />
              </div>
              <div aria-live="polite" className="mt-1.5">
                {backupMessage && (
                  <p className="flex items-center gap-1 text-xs text-ok">
                    <Check weight="bold" className="w-3.5 h-3.5 shrink-0" aria-hidden="true" />
                    {backupMessage}
                  </p>
                )}
                {backupError && (
                  <p role="alert" className="flex items-start gap-1.5 text-xs text-danger leading-relaxed">
                    <WarningCircle weight="bold" className="w-3.5 h-3.5 shrink-0 mt-0.5" aria-hidden="true" />
                    {backupError}
                  </p>
                )}
              </div>
            </div>

            {/* Delete all workspace / server data */}
            <div className="pt-3 border-t border-line">
              <span className="field-label flex items-center gap-1.5">
                <Trash weight="bold" className="w-3.5 h-3.5 text-danger" />
                {isStateless ? "Delete local Journey & Vault data" : "Delete all server data"}
              </span>
              <p className="text-xs text-ink-3 mb-2.5 max-w-[65ch] leading-relaxed">
                {isStateless
                  ? "Removes every Journey chapter and Proof Vault story stored in this browser for stateless hosted mode. Export a JSON backup first if you want a copy."
                  : "Removes every saved chapter, run, checkpoint, artifact folder, and Proof Vault story on the server. Browser-side copies elsewhere stay untouched."}
              </p>
              <div className="flex flex-col sm:flex-row gap-2 items-stretch sm:items-center">
                <input
                  type="text"
                  value={deleteAllText}
                  onChange={(e) => {
                    setDeleteAllText(e.target.value);
                    if (deleteAllError) setDeleteAllError(null);
                  }}
                  onKeyDown={(e) => {
                    if (e.key === "Enter") e.preventDefault();
                  }}
                  placeholder="Type DELETE ALL to confirm"
                  className="input input-sm sm:max-w-[260px]"
                  aria-label="Type DELETE ALL to confirm"
                />
                <button
                  type="button"
                  onClick={handleDeleteAll}
                  disabled={deleteAllBusy || deleteAllText.trim().toUpperCase() !== "DELETE ALL"}
                  className="btn btn-danger-primary btn-sm min-h-9"
                >
                  {deleteAllBusy ? "Deleting..." : "Delete all"}
                </button>
              </div>
              {deleteAllDone && (
                <span role="status" aria-live="polite" className="flex items-center gap-1 text-xs text-ok mt-1.5">
                  <Check weight="bold" className="w-3.5 h-3.5" aria-hidden="true" />
                  {isStateless ? "Local Journey & Vault data deleted" : "All server data deleted"}
                </span>
              )}
              {deleteAllError && (
                <p role="alert" className="flex items-start gap-1.5 mt-1.5 text-xs text-danger leading-relaxed">
                  <WarningCircle weight="bold" className="w-3.5 h-3.5 shrink-0 mt-0.5" aria-hidden="true" />
                  {deleteAllError}
                </p>
              )}
            </div>
            </div>
          </div>

          {/* Health check feedback pinned above footer so visible on every tab */}
          <div
            role="status"
            aria-live="polite"
            aria-atomic="true"
            className={testing || testResult ? "shrink-0 px-5 py-2.5 border-t border-line bg-inset/40" : "sr-only"}
          >
            {testing && !testResult && (
              <div className="flex items-start gap-2 p-2.5 rounded-md2 border border-line bg-surface text-xs text-ink-2">
                <ArrowClockwise weight="bold" className="w-3.5 h-3.5 shrink-0 mt-0.5 animate-spin-slow text-accent" aria-hidden="true" />
                <span className="min-w-0 leading-relaxed">Testing connection...</span>
              </div>
            )}
            {testResult && (
              <div
                className={`flex items-start gap-2 p-2.5 rounded-md2 border text-xs ${
                  testResult.ok === true
                    ? "bg-ok-tint border-ok/30 text-ok"
                    : testResult.ok === null
                      ? "bg-inset border-line text-ink-2"
                      : "bg-danger-tint border-danger/30 text-danger"
                }`}
              >
                {testResult.ok === true ? (
                  <Check weight="bold" className="w-3.5 h-3.5 shrink-0 mt-0.5" aria-hidden="true" />
                ) : testResult.ok === null ? (
                  <Info weight="bold" className="w-3.5 h-3.5 shrink-0 mt-0.5 text-ink-3" aria-hidden="true" />
                ) : (
                  <WarningCircle weight="bold" className="w-3.5 h-3.5 shrink-0 mt-0.5" aria-hidden="true" />
                )}
                <span className="min-w-0 break-words [overflow-wrap:anywhere] leading-relaxed">
                  {testResult.message}
                </span>
              </div>
            )}
          </div>

          {/* Actions */}
          <div className="shrink-0 flex flex-wrap items-center justify-between gap-2 px-5 py-3.5 border-t border-line bg-surface">
            <button
              type="button"
              onClick={handleTestConnection}
              disabled={testing}
              aria-busy={testing}
              className="btn btn-secondary btn-sm min-h-9"
            >
              <ArrowClockwise weight="bold" className={`w-3.5 h-3.5 ${testing ? "animate-spin-slow" : ""}`} aria-hidden="true" />
              <span>Test connection</span>
            </button>

            <div className="flex items-center gap-2 ml-auto">
              <button type="button" onClick={requestClose} className="btn btn-ghost btn-sm min-h-9">
                Cancel
              </button>
              <button type="submit" className="btn btn-primary btn-sm min-h-9">
                {savedSuccess ? (
                  <>
                    <Check weight="bold" className="w-3.5 h-3.5" />
                    <span>Saved</span>
                  </>
                ) : (
                  <span>Save settings</span>
                )}
              </button>
            </div>
          </div>
        </form>
    </CantoDialog>
  );
};
