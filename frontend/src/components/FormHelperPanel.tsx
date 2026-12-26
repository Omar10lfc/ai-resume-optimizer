import { useEffect, useMemo, useRef, useState } from "react";
import { Check, ClipboardText, MagnifyingGlass, WarningCircle } from "@phosphor-icons/react";
import { fetchVaultItems } from "../api";
import {
  KNOCKOUT_LABELS,
  draftFormAnswers,
  type FormScanResult,
  type KnockoutCategory,
} from "../lib/formHelper";
import type { ProofItem } from "../types";

export interface FormHelperPanelProps {
  resumeText: string;
  coverLetter?: string;
  onScan?: () => Promise<FormScanResult>;
  loadVault?: () => Promise<ProofItem[]>;
  initialScanResult?: FormScanResult | null;
  initialVaultItems?: ProofItem[];
}

const UNSUPPORTED_MESSAGE =
  "Open a Greenhouse, Lever, Ashby, Workday, or LinkedIn application page to scan form questions.";

const VALID_FIELD_KINDS = new Set(["text", "select", "choice"]);

function isFormScanResult(value: unknown): value is FormScanResult {
  if (!value || typeof value !== "object" || Array.isArray(value)) return false;
  const obj = value as Record<string, unknown>;
  if (obj.ok === false) {
    return obj.reason === "unsupported_page" && typeof obj.message === "string";
  }
  if (obj.ok === true) {
    if (typeof obj.site !== "string" || typeof obj.url !== "string" || !Array.isArray(obj.questions)) {
      return false;
    }
    return obj.questions.every((item) => {
      if (!item || typeof item !== "object" || Array.isArray(item)) return false;
      const q = item as Record<string, unknown>;
      return (
        typeof q.id === "string" &&
        typeof q.label === "string" &&
        typeof q.fieldKind === "string" &&
        VALID_FIELD_KINDS.has(q.fieldKind) &&
        typeof q.required === "boolean"
      );
    });
  }
  return false;
}

async function defaultScan(): Promise<FormScanResult> {
  if (typeof chrome === "undefined" || !chrome.runtime?.sendMessage) {
    return {
      ok: false,
      reason: "unsupported_page",
      message: UNSUPPORTED_MESSAGE,
    };
  }
  try {
    const response: unknown = await chrome.runtime.sendMessage({ type: "REQUEST_FORM_SCAN" });
    if (isFormScanResult(response)) {
      return response;
    }
  } catch {
    // Fall through to structured unsupported response.
  }
  return {
    ok: false,
    reason: "unsupported_page",
    message: UNSUPPORTED_MESSAGE,
  };
}

function defaultLoadVault(): Promise<ProofItem[]> {
  return fetchVaultItems();
}

export function FormHelperPanel({
  resumeText,
  coverLetter = "",
  onScan = defaultScan,
  loadVault = defaultLoadVault,
  initialScanResult = null,
  initialVaultItems = [],
}: FormHelperPanelProps) {
  const [scanResult, setScanResult] = useState<FormScanResult | null>(initialScanResult);
  const [vaultItems, setVaultItems] = useState<ProofItem[]>(initialVaultItems);
  const [isScanning, setIsScanning] = useState(false);
  const [copiedId, setCopiedId] = useState<string | null>(null);
  const [copyError, setCopyError] = useState("");
  const [announcement, setAnnouncement] = useState("");
  const copyTimerRef = useRef<number | null>(null);

  useEffect(() => {
    return () => {
      if (copyTimerRef.current !== null) {
        window.clearTimeout(copyTimerRef.current);
      }
    };
  }, []);

  const drafted = useMemo(() => {
    if (!scanResult || !scanResult.ok) return [];
    return draftFormAnswers(scanResult.questions, {
      resumeText,
      coverLetter,
      vaultItems,
    });
  }, [scanResult, resumeText, coverLetter, vaultItems]);

  const knockoutCounts = useMemo(() => {
    const counts: Partial<Record<KnockoutCategory, number>> = {};
    for (const item of drafted) {
      if (item.knockout) {
        counts[item.knockout] = (counts[item.knockout] ?? 0) + 1;
      }
    }
    return counts;
  }, [drafted]);

  const handleScan = async () => {
    setIsScanning(true);
    setCopyError("");
    try {
      const result = await onScan();
      setScanResult(result);
      if (result.ok && result.questions.length > 0) {
        setAnnouncement(
          `Scanned ${result.questions.length} ${result.questions.length === 1 ? "question" : "questions"} on ${result.site}.`,
        );
        try {
          const vault = await loadVault();
          setVaultItems(vault);
        } catch {
          // Keep previous Proof Vault items on transient backend failure.
        }
      } else if (result.ok) {
        setAnnouncement(`No visible application form questions found on ${result.site}.`);
      } else {
        setAnnouncement(result.message);
      }
    } finally {
      setIsScanning(false);
    }
  };

  const handleCopy = async (id: string, label: string, text: string) => {
    setCopyError("");
    try {
      if (!navigator?.clipboard?.writeText) {
        setCopyError("Clipboard copy is unavailable in this view. Select and copy the draft text manually.");
        return;
      }
      await navigator.clipboard.writeText(text);
      setCopiedId(id);
      setAnnouncement(`Copied draft for ${label}`);
      if (copyTimerRef.current !== null) {
        window.clearTimeout(copyTimerRef.current);
      }
      copyTimerRef.current = window.setTimeout(() => {
        copyTimerRef.current = null;
        setCopiedId((current) => (current === id ? null : current));
      }, 1800);
    } catch {
      setCopyError("Could not copy draft. Select and copy the text manually.");
    }
  };

  const knockoutEntries = Object.entries(knockoutCounts) as Array<[KnockoutCategory, number]>;

  return (
    <section
      aria-labelledby="form-helper-heading"
      className="panel p-4 mt-6 space-y-3"
    >
      <div role="status" aria-live="polite" className="sr-only">
        {announcement}
      </div>

      <div className="flex flex-col sm:flex-row sm:items-center justify-between gap-3">
        <div className="space-y-0.5 min-w-0">
          <div className="flex flex-wrap items-center gap-2">
            <h2 id="form-helper-heading" className="text-sm font-semibold text-ink">
              Application form helper
            </h2>
            <span className="inline-flex items-center px-2 py-0.5 rounded-sm2 border border-line text-2xs font-medium text-ink-2">
              Draft only
            </span>
          </div>
          <p className="text-xs text-ink-2 leading-relaxed">
            Scans visible labels on click only. Never auto-fills or submits any field.
          </p>
        </div>
        <button
          type="button"
          onClick={() => void handleScan()}
          disabled={isScanning}
          className="btn btn-secondary btn-sm min-h-9 shrink-0 self-start sm:self-center cursor-pointer"
        >
          <MagnifyingGlass weight="bold" className="w-3.5 h-3.5" aria-hidden="true" />
          {isScanning ? "Scanning..." : "Scan form questions"}
        </button>
      </div>

      {copyError && (
        <p role="alert" className="text-xs text-ink-2 flex items-center gap-1.5">
          <WarningCircle weight="bold" className="w-3.5 h-3.5 shrink-0" aria-hidden="true" />
          <span>{copyError}</span>
        </p>
      )}

      {scanResult && !scanResult.ok && (
        <div className="rounded-md2 border border-line p-3 text-xs text-ink-2 flex items-start gap-2">
          <WarningCircle weight="bold" className="w-4 h-4 shrink-0 mt-0.5" aria-hidden="true" />
          <span>{scanResult.message}</span>
        </div>
      )}

      {scanResult && scanResult.ok && (
        <div className="space-y-3">
          <div className="flex flex-wrap items-center gap-2 text-2xs text-ink-2">
            <span>
              Scanned {scanResult.questions.length}{" "}
              {scanResult.questions.length === 1 ? "question" : "questions"} on {scanResult.site}.
            </span>
            {knockoutEntries.map(([category, count]) => (
              <span
                key={category}
                className="inline-flex items-center px-2 py-0.5 rounded-sm2 bg-warn-tint border border-warn/30 font-medium text-ink"
              >
                {KNOCKOUT_LABELS[category]}: {count}
              </span>
            ))}
          </div>

          {drafted.length === 0 ? (
            <p className="text-xs text-ink-2">
              No visible application form questions were found on this tab.
            </p>
          ) : (
            <ul className="space-y-2.5">
              {drafted.map((item) => (
                <li
                  key={item.id}
                  className="rounded-md2 border border-line p-3 space-y-2"
                >
                  <div className="flex flex-wrap items-start justify-between gap-2">
                    <p className="text-xs font-medium text-ink leading-snug min-w-0">
                      {item.label}
                    </p>
                    <div className="flex flex-wrap items-center gap-1.5 shrink-0">
                      {item.required && (
                        <span className="px-1.5 py-0.5 rounded-sm2 border border-line text-2xs text-ink-2">
                          Required
                        </span>
                      )}
                      {item.knockout && (
                        <span className="px-1.5 py-0.5 rounded-sm2 bg-warn-tint border border-warn/30 text-2xs font-medium text-ink">
                          {KNOCKOUT_LABELS[item.knockout]}
                        </span>
                      )}
                      {item.manualOnly && (
                        <span className="px-1.5 py-0.5 rounded-sm2 border border-line text-2xs text-ink-2">
                          Manual selection
                        </span>
                      )}
                    </div>
                  </div>

                  {item.draft ? (
                    <div className="space-y-2">
                      <p className="text-xs text-ink-2 leading-relaxed whitespace-pre-wrap break-words rounded-sm2 border border-line p-2">
                        {item.draft}
                      </p>
                      <div className="flex flex-wrap items-center justify-between gap-2">
                        <span className="text-2xs text-ink-3">{item.source}</span>
                        <button
                          type="button"
                          onClick={() => void handleCopy(item.id, item.label, item.draft)}
                          aria-label={
                            copiedId === item.id
                              ? `Copied draft for ${item.label}`
                              : `Copy draft for ${item.label}`
                          }
                          className="btn btn-secondary btn-sm min-h-9 cursor-pointer"
                        >
                          {copiedId === item.id ? (
                            <Check weight="bold" className="w-3.5 h-3.5" aria-hidden="true" />
                          ) : (
                            <ClipboardText weight="bold" className="w-3.5 h-3.5" aria-hidden="true" />
                          )}
                          {copiedId === item.id ? "Copied" : "Copy draft"}
                        </button>
                      </div>
                    </div>
                  ) : (
                    <p className="text-2xs text-ink-2">{item.source}</p>
                  )}

                  <p className="text-2xs text-ink-3 leading-relaxed">{item.guidance}</p>
                </li>
              ))}
            </ul>
          )}
        </div>
      )}
    </section>
  );
}
