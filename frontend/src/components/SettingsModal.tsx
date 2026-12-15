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
  Key,
  PlugsConnected,
  Shield,
  Trash,
  WarningCircle,
  X,
} from "@phosphor-icons/react";
import {
  checkProviderHealthWithSettings,
  deleteAllServerData,
  getSettings,
  saveSettings,
  type ExtensionSettings,
  type ProviderHealth,
} from "../api";
import { clearActiveSession } from "../lib/sessionReattach";
import { removeStorageValues } from "../lib/storage";
import { useFocusTrap } from "../lib/useFocusTrap";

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
}

export const SettingsModal: FC<SettingsModalProps> = ({
  isOpen,
  onClose,
  onSettingsSaved,
}) => {
  if (!isOpen) return null;
  return <SettingsDialog onClose={onClose} onSettingsSaved={onSettingsSaved} />;
};

const SettingsDialog: FC<{
  onClose: () => void;
  onSettingsSaved?: () => void;
}> = ({ onClose, onSettingsSaved }) => {
  const [settings, setSettings] = useState<ExtensionSettings>({
    backendUrl: "",
    appAuthUser: "",
    appAuthPass: "",
    customGroqKey: "",
  });
  const [leaving, setLeaving] = useState(false);
  const [testing, setTesting] = useState(false);
  const [testResult, setTestResult] = useState<ProviderHealth | null>(null);
  const [savedSuccess, setSavedSuccess] = useState(false);
  const [holding, setHolding] = useState(false);
  const [keyboardArmed, setKeyboardArmed] = useState(false);
  const [eraseDone, setEraseDone] = useState(false);
  const [deleteAllText, setDeleteAllText] = useState("");
  const [deleteAllBusy, setDeleteAllBusy] = useState(false);
  const [deleteAllDone, setDeleteAllDone] = useState(false);
  const [deleteAllError, setDeleteAllError] = useState<string | null>(null);

  const dialogRef = useRef<HTMLDivElement>(null);
  const firstInputRef = useRef<HTMLInputElement>(null);
  const leavingRef = useRef(false);
  const pointerInteractionRef = useRef(false);
  const unmountedRef = useRef(false);
  const onCloseRef = useRef(onClose);

  const closeTimerRef = useRef<number | null>(null);
  const saveTimerRef = useRef<number | null>(null);
  const holdTimerRef = useRef<number | null>(null);
  const eraseDoneTimerRef = useRef<number | null>(null);

  useEffect(() => {
    onCloseRef.current = onClose;
  }, [onClose]);

  useEffect(() => {
    let active = true;
    void getSettings().then((loaded) => {
      if (active) {
        setSettings(loaded);
      }
    });
    return () => {
      active = false;
    };
  }, []);

  useEffect(() => {
    unmountedRef.current = false;
    return () => {
      unmountedRef.current = true;
      if (closeTimerRef.current !== null) window.clearTimeout(closeTimerRef.current);
      if (saveTimerRef.current !== null) window.clearTimeout(saveTimerRef.current);
      if (holdTimerRef.current !== null) window.clearTimeout(holdTimerRef.current);
      if (eraseDoneTimerRef.current !== null) window.clearTimeout(eraseDoneTimerRef.current);
    };
  }, []);

  const requestClose = useCallback(() => {
    if (leavingRef.current) return;
    leavingRef.current = true;
    setLeaving(true);
    if (holdTimerRef.current !== null) {
      window.clearTimeout(holdTimerRef.current);
      holdTimerRef.current = null;
    }
    setHolding(false);
    setKeyboardArmed(false);
    if (closeTimerRef.current !== null) {
      window.clearTimeout(closeTimerRef.current);
    }
    closeTimerRef.current = window.setTimeout(() => {
      closeTimerRef.current = null;
      onCloseRef.current();
    }, 160);
  }, []);

  useFocusTrap(true, dialogRef, requestClose, firstInputRef);

  const handleTestConnection = async () => {
    setTesting(true);
    setTestResult(null);
    try {
      const result = await checkProviderHealthWithSettings(settings);
      if (unmountedRef.current) return;
      setTestResult(result);
    } finally {
      if (!unmountedRef.current) {
        setTesting(false);
      }
    }
  };

  const handleSave = async (e: ReactFormEvent) => {
    e.preventDefault();
    await saveSettings(settings);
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
  }, []);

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

  const handleDeleteAll = async () => {
    if (deleteAllText.trim().toUpperCase() !== "DELETE ALL") {
      setDeleteAllError("Type DELETE ALL to confirm this destructive action.");
      return;
    }
    setDeleteAllBusy(true);
    setDeleteAllError(null);
    try {
      const outcome = await deleteAllServerData();
      if (unmountedRef.current) return;
      if (!outcome.ok) {
        setDeleteAllError(outcome.detail);
        return;
      }
      setDeleteAllDone(true);
      onSettingsSaved?.();
    } catch {
      if (!unmountedRef.current) {
        setDeleteAllError("Delete failed. Check that the backend is running.");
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

        <form onSubmit={handleSave} className="flex flex-col flex-1 min-h-0">
          <div className="flex-1 min-h-0 overflow-y-auto px-5 py-4 space-y-4">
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
                onChange={(e) => setSettings({ ...settings, backendUrl: e.target.value })}
                placeholder="http://localhost:8000 (or cloud endpoint)"
                className="input input-sm"
              />
              <p className="text-xs text-ink-3 mt-1 max-w-[65ch] leading-relaxed">
                Leave blank on the web to use same-origin /api. In the extension, set your server URL.
              </p>
            </div>

            <div>
              <label htmlFor="settings-groq-key" className="field-label flex items-center gap-1.5">
                <Key weight="bold" className="w-3.5 h-3.5 text-warn" />
                Your Groq API key (optional)
              </label>
              <input
                id="settings-groq-key"
                type="password"
                autoComplete="off"
                value={settings.customGroqKey}
                onChange={(e) => setSettings({ ...settings, customGroqKey: e.target.value })}
                placeholder="gsk_..."
                className="input input-sm"
              />
              <p className="text-xs text-ink-3 mt-1 max-w-[65ch] leading-relaxed">
                Sent per request via{" "}
                <code className="font-sans font-semibold text-ink-2">X-Groq-Api-Key</code> to use your
                own quota. Stored locally in this browser or extension.
              </p>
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
                    onChange={(e) => setSettings({ ...settings, appAuthUser: e.target.value })}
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
                    onChange={(e) => setSettings({ ...settings, appAuthPass: e.target.value })}
                    placeholder="Password"
                    className="input input-sm"
                  />
                </div>
              </div>
            </div>

            {/* Health check feedback */}
            <div aria-live="polite">
              {testResult && (
                <div
                  className={`flex items-start gap-2 p-2.5 rounded-md2 border text-xs ${testResult.ok
                    ? "bg-ok-tint border-ok/30 text-ok"
                    : "bg-danger-tint border-danger/30 text-danger"
                    }`}
                >
                  {testResult.ok ? (
                    <Check weight="bold" className="w-3.5 h-3.5 shrink-0 mt-0.5" aria-hidden="true" />
                  ) : (
                    <WarningCircle weight="bold" className="w-3.5 h-3.5 shrink-0 mt-0.5" aria-hidden="true" />
                  )}
                  <span className="min-w-0 break-words [overflow-wrap:anywhere] leading-relaxed">
                    {testResult.message}
                  </span>
                </div>
              )}
            </div>

            {/* Danger zone: local browser / extension data */}
            <div className="pt-3 border-t border-line">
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

            {/* Delete all server data */}
            <div className="pt-3 border-t border-line">
              <span className="field-label flex items-center gap-1.5">
                <Trash weight="bold" className="w-3.5 h-3.5 text-danger" />
                Delete all server data
              </span>
              <p className="text-xs text-ink-3 mb-2.5 max-w-[65ch] leading-relaxed">
                Removes every saved chapter, run, checkpoint, artifact folder, and Proof Vault story
                on the server. Browser-side copies elsewhere stay untouched.
              </p>
              <div className="flex flex-col sm:flex-row gap-2 items-stretch sm:items-center">
                <input
                  type="text"
                  value={deleteAllText}
                  onChange={(e) => setDeleteAllText(e.target.value)}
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
                <span className="flex items-center gap-1 text-xs text-ok mt-1.5">
                  <Check weight="bold" className="w-3.5 h-3.5" aria-hidden="true" />
                  All server data deleted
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

          {/* Actions */}
          <div className="shrink-0 flex flex-wrap items-center justify-between gap-2 px-5 py-3.5 border-t border-line bg-surface">
            <button
              type="button"
              onClick={handleTestConnection}
              disabled={testing}
              className="btn btn-secondary btn-sm min-h-9"
            >
              <ArrowClockwise weight="bold" className={`w-3.5 h-3.5 ${testing ? "animate-spin-slow" : ""}`} />
              <span>{testing ? "Testing..." : "Test connection"}</span>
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
