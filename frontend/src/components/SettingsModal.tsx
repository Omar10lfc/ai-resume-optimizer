import {
  useCallback,
  useEffect,
  useRef,
  useState,
  type FC,
  type FormEvent as ReactFormEvent,
  type KeyboardEvent as ReactKeyboardEvent,
  type MouseEvent as ReactMouseEvent,
  type PointerEvent as ReactPointerEvent,
} from "react";
import {
  ArrowClockwise,
  Check,
  Globe,
  Info,
  Key,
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
import { LLM_PROVIDER_OPTIONS, getProviderOption } from "../lib/llmProviders";
import { clearActiveSession } from "../lib/sessionReattach";
import { removeStorageValues } from "../lib/storage";
import { useFocusTrap } from "../lib/useFocusTrap";
import { useModalClose } from "../lib/useModalClose";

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
}

export const SettingsModal: FC<SettingsModalProps> = ({
  isOpen,
  onClose,
  onSettingsSaved,
  onLocalDataErased,
  onServerDataDeleted,
  onWorkspaceImported,
  storageMode = "local_sqlite",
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
    />
  );
};

const SETTINGS_TABS = [
  { id: "connection", label: "Connection" },
  { id: "preferences", label: "Export & fit" },
  { id: "data", label: "Data" },
] as const;

type SettingsTab = (typeof SETTINGS_TABS)[number]["id"];

const SettingsDialog: FC<{
  onClose: () => void;
  onSettingsSaved?: () => void;
  onLocalDataErased?: () => void;
  onServerDataDeleted?: () => void;
  onWorkspaceImported?: () => void;
  storageMode: BackendStorageMode;
}> = ({
  onClose,
  onSettingsSaved,
  onLocalDataErased,
  onServerDataDeleted,
  onWorkspaceImported,
  storageMode,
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
  const [holding, setHolding] = useState(false);
  const [keyboardArmed, setKeyboardArmed] = useState(false);
  const [eraseDone, setEraseDone] = useState(false);
  const [deleteAllText, setDeleteAllText] = useState("");
  const [deleteAllBusy, setDeleteAllBusy] = useState(false);
  const [deleteAllDone, setDeleteAllDone] = useState(false);
  const [deleteAllError, setDeleteAllError] = useState<string | null>(null);
  const [backupBusy, setBackupBusy] = useState(false);
  const [backupMessage, setBackupMessage] = useState<string | null>(null);
  const [backupError, setBackupError] = useState<string | null>(null);
  const [settingsTab, setSettingsTab] = useState<SettingsTab>("connection");

  const dialogRef = useRef<HTMLDivElement>(null);
  const firstInputRef = useRef<HTMLInputElement>(null);
  const backupInputRef = useRef<HTMLInputElement>(null);
  const tabRefs = useRef<Array<HTMLButtonElement | null>>([]);
  const pointerInteractionRef = useRef(false);
  const unmountedRef = useRef(false);
  const licenseKeyRef = useRef("");
  const testSeqRef = useRef(0);

  const saveTimerRef = useRef<number | null>(null);
  const holdTimerRef = useRef<number | null>(null);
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
    return () => {
      active = false;
    };
  }, []);

  useEffect(() => {
    unmountedRef.current = false;
    return () => {
      unmountedRef.current = true;
      if (saveTimerRef.current !== null) window.clearTimeout(saveTimerRef.current);
      if (holdTimerRef.current !== null) window.clearTimeout(holdTimerRef.current);
      if (eraseDoneTimerRef.current !== null) window.clearTimeout(eraseDoneTimerRef.current);
    };
  }, []);

  const { leaving, requestClose } = useModalClose(onClose, () => {
    if (holdTimerRef.current !== null) {
      window.clearTimeout(holdTimerRef.current);
      holdTimerRef.current = null;
    }
    setHolding(false);
    setKeyboardArmed(false);
  });

  useFocusTrap(true, dialogRef, requestClose, firstInputRef);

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
    setKeyboardArmed(false);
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

  const cancelHold = useCallback((clearPointer = false) => {
    if (holdTimerRef.current !== null) {
      window.clearTimeout(holdTimerRef.current);
      holdTimerRef.current = null;
    }
    if (clearPointer) {
      pointerInteractionRef.current = false;
    }
    setHolding(false);
  }, []);

  const handleHoldStart = (e: ReactPointerEvent<HTMLButtonElement>) => {
    if (!(e.button === 0 || e.pointerType !== "mouse")) return;
    pointerInteractionRef.current = true;
    setKeyboardArmed(false);
    cancelHold(false);
    setHolding(true);
    holdTimerRef.current = window.setTimeout(() => {
      holdTimerRef.current = null;
      setHolding(false);
      void runLocalErase();
    }, 1500);
  };

  const handleHoldKeyDown = (e: ReactKeyboardEvent<HTMLButtonElement>) => {
    if (e.key === "Escape" && keyboardArmed) {
      e.preventDefault();
      e.stopPropagation();
      setKeyboardArmed(false);
      return;
    }
    if (e.key === "Enter" || e.key === " ") {
      e.preventDefault();
      if (keyboardArmed) {
        setKeyboardArmed(false);
        void runLocalErase();
      } else {
        setKeyboardArmed(true);
      }
    }
  };

  const handleHoldClick = (e: ReactMouseEvent<HTMLButtonElement>) => {
    if (pointerInteractionRef.current || e.detail !== 0) {
      pointerInteractionRef.current = false;
      return;
    }
    if (keyboardArmed) {
      setKeyboardArmed(false);
      void runLocalErase();
    } else {
      setKeyboardArmed(true);
    }
  };

  const handleSettingsTabKeyDown = (e: ReactKeyboardEvent<HTMLButtonElement>, index: number) => {
    let nextIndex: number | null = null;
    if (e.key === "ArrowRight") nextIndex = (index + 1) % SETTINGS_TABS.length;
    else if (e.key === "ArrowLeft") nextIndex = (index - 1 + SETTINGS_TABS.length) % SETTINGS_TABS.length;
    else if (e.key === "Home") nextIndex = 0;
    else if (e.key === "End") nextIndex = SETTINGS_TABS.length - 1;
    if (nextIndex === null) return;
    e.preventDefault();
    setSettingsTab(SETTINGS_TABS[nextIndex].id);
    tabRefs.current[nextIndex]?.focus();
  };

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
      setBackupMessage(
        `Exported ${envelope.applications.length} chapter${envelope.applications.length === 1 ? "" : "s"} and ${envelope.proof_items.length} Vault stor${envelope.proof_items.length === 1 ? "y" : "ies"}.`,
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
      setBackupError("Backup file exceeds the 10 MB limit.");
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
        `Imported ${summary.applications_added} chapter${summary.applications_added === 1 ? "" : "s"} and ${summary.proof_items_added} Vault stor${summary.proof_items_added === 1 ? "y" : "ies"}.`,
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
    <div className="fixed inset-0 z-50 flex items-center justify-center p-4">
      <button
        type="button"
        tabIndex={-1}
        aria-label="Close settings"
        onClick={requestClose}
        data-leaving={leaving ? "true" : undefined}
        className="modal-backdrop fixed inset-0 bg-black/50 backdrop-blur-sm cursor-default"
      />
      <div
        ref={dialogRef}
        role="dialog"
        aria-modal="true"
        aria-labelledby="settings-title"
        tabIndex={-1}
        data-leaving={leaving ? "true" : undefined}
        className="modal-panel relative z-10 panel w-full max-w-md shadow-pop max-h-[90dvh] flex flex-col overflow-hidden"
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

        <div
          role="tablist"
          aria-label="Settings sections"
          className="shrink-0 grid grid-cols-3 gap-1 px-5 pt-2.5 border-b border-line bg-surface"
        >
          {SETTINGS_TABS.map((tab, idx) => {
            const isSelected = settingsTab === tab.id;
            return (
              <button
                key={tab.id}
                ref={(el) => {
                  tabRefs.current[idx] = el;
                }}
                id={`settings-tab-${tab.id}`}
                type="button"
                role="tab"
                aria-selected={isSelected}
                aria-controls={`settings-panel-${tab.id}`}
                tabIndex={isSelected ? 0 : -1}
                onClick={() => setSettingsTab(tab.id)}
                onKeyDown={(e) => handleSettingsTabKeyDown(e, idx)}
                className={`min-h-9 px-2 pb-2 text-[13px] whitespace-nowrap border-b-2 cursor-pointer transition-colors duration-150 motion-reduce:transition-none ${
                  isSelected
                    ? "border-accent text-accent font-semibold"
                    : "border-transparent text-ink-2 font-medium hover:text-ink"
                }`}
              >
                {tab.label}
              </button>
            );
          })}
        </div>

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
                  <input
                    id="settings-llm-key"
                    type="password"
                    autoComplete="off"
                    aria-describedby="settings-llm-key-hint"
                    value={activeKeyValue}
                    onChange={(e) => {
                      const nextVal = e.target.value;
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
                    className="input input-sm"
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

            <fieldset className="pt-3 border-t border-line space-y-3">
              <legend className="field-label">Job fit preferences</legend>
              <div>
                <label htmlFor="settings-auth-countries" className="field-label">
                  Authorized work countries
                </label>
                <input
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
                <button
                  type="button"
                  data-holding={holding ? "true" : undefined}
                  onPointerDown={handleHoldStart}
                  onPointerUp={() => cancelHold(false)}
                  onPointerLeave={(e) => cancelHold(e.pointerType === "mouse")}
                  onPointerCancel={() => cancelHold(true)}
                  onKeyDown={handleHoldKeyDown}
                  onKeyUp={(e) => {
                    if (e.key === " ") e.preventDefault();
                  }}
                  onBlur={() => setKeyboardArmed(false)}
                  onClick={handleHoldClick}
                  aria-describedby="forget-local-hint"
                  className="btn btn-sm btn-secondary text-danger hold-confirm-btn select-none min-h-9"
                >
                  <span aria-hidden="true" className="hold-confirm-overlay bg-danger/20" />
                  <span className="relative z-10">
                    {keyboardArmed
                      ? "Press Enter again to confirm erase"
                      : eraseDone
                        ? "Erased"
                        : "Forget local data"}
                  </span>
                </button>
                <span className="sr-only" aria-live="polite">
                  {keyboardArmed
                    ? "Press Enter again to confirm erase."
                    : eraseDone
                      ? "Local data cleared."
                      : ""}
                </span>
                {eraseDone && (
                  <span className="flex items-center gap-1 text-xs text-ok">
                    <Check weight="bold" className="w-3.5 h-3.5" aria-hidden="true" />
                    Local data cleared
                  </span>
                )}
              </div>
            </div>

            {/* Workspace backup (JSON) */}
            <div className="pt-3 border-t border-line">
              <span className="field-label">Workspace backup (JSON)</span>
              <p className="text-xs text-ink-3 mb-2.5 max-w-[65ch] leading-relaxed">
                {isStateless
                  ? "Browser-local storage active on this hosted backend. Chapters and Proof Vault stories stay in this browser; export a JSON backup to keep a copy or move devices."
                  : "Export your Journey chapters and Proof Vault stories as JSON, or import chapter bookmarks, notes, company values, stages, and Vault stories (run snapshots and resume text are skipped in local SQLite mode; duplicates are skipped)."}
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
      </div>
    </div>
  );
};
