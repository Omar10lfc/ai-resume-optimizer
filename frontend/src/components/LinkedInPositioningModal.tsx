import { useEffect, useId, useMemo, useRef, useState, type FC } from "react";
import { Collapsible } from "@base-ui/react/collapsible";
import { Tabs } from "@base-ui/react/tabs";
import { CaretRight, Check, Copy, WarningCircle, X } from "@phosphor-icons/react";
import { formatInt } from "../lib/format";
import {
  LINKEDIN_ABOUT_MAX,
  LINKEDIN_HEADLINE_MAX,
  buildLinkedInPositioning,
} from "../lib/linkedinPositioning";
import type { ProofItem } from "../types";
import { CantoCollapsiblePanel, CantoDialog } from "./ui/CantoPrimitives";

export interface LinkedInPositioningModalProps {
  open: boolean;
  onClose: () => void;
  vaultItems: ProofItem[];
  baseResumeText?: string;
  initialTargetRole?: string;
  initialTargetJd?: string;
}

type ModalTab = "drafts" | "audit";

export const LinkedInPositioningModal: FC<LinkedInPositioningModalProps> = ({
  open,
  onClose,
  vaultItems,
  baseResumeText = "",
  initialTargetRole = "",
  initialTargetJd = "",
}) => {
  if (!open) return null;
  return (
    <LinkedInPositioningDialog
      key={`${initialTargetRole}\u0000${initialTargetJd.slice(0, 40)}`}
      onClose={onClose}
      vaultItems={vaultItems}
      baseResumeText={baseResumeText}
      initialTargetRole={initialTargetRole}
      initialTargetJd={initialTargetJd}
    />
  );
};

const LinkedInPositioningDialog: FC<Omit<LinkedInPositioningModalProps, "open">> = ({
  onClose,
  vaultItems,
  baseResumeText = "",
  initialTargetRole = "",
  initialTargetJd = "",
}) => {
  const titleId = useId();
  const roleInputId = useId();
  const jdInputId = useId();
  const curHeadlineId = useId();
  const curAboutId = useId();

  const [activeTab, setActiveTab] = useState<ModalTab>("drafts");
  const [targetRole, setTargetRole] = useState(initialTargetRole);
  const [targetJd, setTargetJd] = useState(initialTargetJd);
  const [compareOpen, setCompareOpen] = useState(false);
  const [currentHeadline, setCurrentHeadline] = useState("");
  const [currentAbout, setCurrentAbout] = useState("");
  const [selectedStoryIds, setSelectedStoryIds] = useState<number[]>(() =>
    vaultItems.slice(0, 3).map((item) => item.id),
  );
  const [copiedKey, setCopiedKey] = useState<string | null>(null);
  const [copyError, setCopyError] = useState<string | null>(null);

  const closeBtnRef = useRef<HTMLButtonElement>(null);
  const copyTimerRef = useRef<number | null>(null);
  const unmountedRef = useRef(false);

  useEffect(() => {
    unmountedRef.current = false;
    return () => {
      unmountedRef.current = true;
      if (copyTimerRef.current !== null) window.clearTimeout(copyTimerRef.current);
    };
  }, []);

  const result = useMemo(
    () =>
      buildLinkedInPositioning({
        targetRole,
        targetJd,
        currentHeadline,
        currentAbout,
        vaultItems,
        baseResumeText,
        selectedVaultIds: selectedStoryIds.length > 0 ? selectedStoryIds : undefined,
      }),
    [targetRole, targetJd, currentHeadline, currentAbout, vaultItems, baseResumeText, selectedStoryIds],
  );

  const toggleStory = (id: number) => {
    setSelectedStoryIds((prev) => {
      if (prev.includes(id)) return prev.filter((item) => item !== id);
      if (prev.length >= 3) return [...prev.slice(1), id];
      return [...prev, id];
    });
  };

  const handleCopy = async (key: string, text: string) => {
    setCopyError(null);
    if (typeof navigator === "undefined" || !navigator.clipboard?.writeText) {
      setCopyError("Clipboard access is unavailable in this browser view.");
      return;
    }
    try {
      await navigator.clipboard.writeText(text);
      if (unmountedRef.current) return;
      setCopiedKey(key);
      if (copyTimerRef.current !== null) window.clearTimeout(copyTimerRef.current);
      copyTimerRef.current = window.setTimeout(() => {
        copyTimerRef.current = null;
        if (!unmountedRef.current) setCopiedKey(null);
      }, 1800);
    } catch {
      if (!unmountedRef.current) {
        setCopyError("Could not copy text. Check clipboard permissions.");
      }
    }
  };

  const totalAuditItems =
    result.keywordAlignment.missingFromCurrentProfile.length +
    result.keywordAlignment.notInProofYet.length +
    result.currentProfileAudit.flaggedPhrases.length +
    (result.currentProfileAudit.pigeonholeRisk ? 1 : 0);

  return (
    <CantoDialog
      open
      onOpenChange={(nextOpen) => {
        if (!nextOpen) onClose();
      }}
      ariaLabelledBy={titleId}
      initialFocus={closeBtnRef}
      popupClassName="p-0 max-w-3xl w-[min(100vw-1.5rem,48rem)] max-h-[88dvh] flex flex-col overflow-hidden"
    >
      <header className="shrink-0 flex items-start justify-between gap-3 px-5 py-4 border-b border-line bg-surface">
        <div className="min-w-0 space-y-1">
          <h2 id={titleId} className="font-serif text-[18px] font-semibold text-ink leading-snug">
            LinkedIn positioning
          </h2>
          <p className="text-[13px] text-ink-2 max-w-[65ch] leading-relaxed">
            Built only from your Proof Vault and resume so recruiters find you for the role you want next.
          </p>
        </div>
        <button
          ref={closeBtnRef}
          type="button"
          onClick={onClose}
          aria-label="Close LinkedIn positioning"
          className="w-9 h-9 shrink-0 flex items-center justify-center rounded-sm2 text-ink-3 [@media(hover:hover)_and_(pointer:fine)]:hover:text-ink [@media(hover:hover)_and_(pointer:fine)]:hover:bg-raised-hover press-scale cursor-pointer"
        >
          <X weight="bold" className="w-4 h-4" aria-hidden="true" />
        </button>
      </header>

      <Tabs.Root
        value={activeTab}
        onValueChange={(val) => setActiveTab(val as ModalTab)}
        className="flex-1 min-h-0 flex flex-col overflow-hidden"
      >
        <div className="shrink-0 px-5 py-3 border-b border-line bg-surface">
          <Tabs.List aria-label="LinkedIn positioning views" className="flex flex-wrap items-center gap-1.5">
            <Tabs.Tab
              value="drafts"
              className="min-h-9 px-3 rounded-full border text-[13px] font-medium whitespace-nowrap transition-colors duration-[160ms] ease-[var(--ease-out)] motion-reduce:transition-none cursor-pointer border-line bg-raised text-ink-2 [@media(hover:hover)_and_(pointer:fine)]:hover:text-ink aria-selected:bg-accent-tint aria-selected:border-accent/35 aria-selected:text-accent aria-selected:font-semibold"
            >
              Drafts
            </Tabs.Tab>
            <Tabs.Tab
              value="audit"
              className="min-h-9 px-3 rounded-full border text-[13px] font-medium whitespace-nowrap transition-colors duration-[160ms] ease-[var(--ease-out)] motion-reduce:transition-none cursor-pointer border-line bg-raised text-ink-2 [@media(hover:hover)_and_(pointer:fine)]:hover:text-ink aria-selected:bg-accent-tint aria-selected:border-accent/35 aria-selected:text-accent aria-selected:font-semibold"
            >
              Keyword &amp; phrasing audit{totalAuditItems > 0 ? ` (${totalAuditItems})` : ""}
            </Tabs.Tab>
          </Tabs.List>
        </div>

        <div className="flex-1 min-h-0 overflow-y-auto overscroll-contain px-5 py-5 space-y-5">
        <section className="space-y-3" aria-label="Target role inputs">
          <div className="space-y-1.5">
            <label htmlFor={roleInputId} className="block text-[13px] font-semibold text-ink">
              Target role title
            </label>
            <input
              id={roleInputId}
              type="text"
              maxLength={80}
              value={targetRole}
              onChange={(e) => setTargetRole(e.target.value)}
              placeholder="e.g., Product Data Scientist"
              className="input"
            />
          </div>

          <div className="space-y-1.5">
            <label htmlFor={jdInputId} className="block text-[13px] font-semibold text-ink">
              Target job description (optional)
            </label>
            <textarea
              id={jdInputId}
              rows={3}
              value={targetJd}
              onChange={(e) => setTargetJd(e.target.value)}
              placeholder="Paste a representative JD to prioritize matching keywords and flag real gaps."
              className="input leading-relaxed"
            />
          </div>

          <Collapsible.Root
            open={compareOpen}
            onOpenChange={setCompareOpen}
            className="rounded-md2 border border-line bg-inset px-3.5 py-2.5"
          >
            <Collapsible.Trigger className="group w-full flex items-center justify-between gap-2 min-h-9 text-left text-[13px] font-semibold text-ink cursor-pointer">
              <span className="inline-flex items-center gap-1.5">
                <CaretRight
                  weight="bold"
                  aria-hidden="true"
                  className="w-3.5 h-3.5 text-ink-3 transition-transform duration-[180ms] ease-[var(--ease-out)] motion-reduce:transition-none group-aria-expanded:rotate-90"
                />
                <span>Compare against current LinkedIn profile</span>
              </span>
              <span className="text-ink-3 font-normal">
                {currentHeadline.trim() || currentAbout.trim() ? "Active" : "Optional"}
              </span>
            </Collapsible.Trigger>
            <CantoCollapsiblePanel id={`${curHeadlineId}-panel`}>
              <div className="space-y-3 pt-2.5 mt-2 border-t border-line">
                <div className="space-y-1.5">
                  <label htmlFor={curHeadlineId} className="block text-[13px] font-medium text-ink-2">
                    Current headline
                  </label>
                  <input
                    id={curHeadlineId}
                    type="text"
                    value={currentHeadline}
                    onChange={(e) => setCurrentHeadline(e.target.value)}
                    placeholder="Paste your current LinkedIn headline"
                    className="input"
                  />
                </div>
                <div className="space-y-1.5">
                  <label htmlFor={curAboutId} className="block text-[13px] font-medium text-ink-2">
                    Current About section
                  </label>
                  <textarea
                    id={curAboutId}
                    rows={3}
                    value={currentAbout}
                    onChange={(e) => setCurrentAbout(e.target.value)}
                    placeholder="Paste your current About text to scan for buzzwords and missing verified skills"
                    className="input leading-relaxed"
                  />
                </div>
              </div>
            </CantoCollapsiblePanel>
          </Collapsible.Root>
        </section>

        <Tabs.Panel value="drafts" className="space-y-6 pt-2 border-t border-line focus-visible:outline-2 focus-visible:outline-offset-2 focus-visible:outline-accent rounded-sm2">
            {vaultItems.length > 0 && (
              <section className="space-y-2" aria-label="Vault stories included in About draft">
                <div className="flex flex-wrap items-baseline justify-between gap-2">
                  <h3 className="text-[13px] font-semibold text-ink">
                    Proof Vault stories to feature (up to 3)
                  </h3>
                  <span className="text-[13px] text-ink-3 tabular-nums">
                    {selectedStoryIds.length} selected
                  </span>
                </div>
                <div className="flex flex-wrap gap-1.5">
                  {vaultItems.slice(0, 12).map((item) => {
                    const selected = selectedStoryIds.includes(item.id);
                    return (
                      <button
                        key={item.id}
                        type="button"
                        aria-pressed={selected}
                        onClick={() => toggleStory(item.id)}
                        className={`min-h-9 px-3 rounded-full border text-[13px] transition-colors duration-[160ms] ease-[var(--ease-out)] motion-reduce:transition-none cursor-pointer [overflow-wrap:anywhere] ${
                          selected
                            ? "bg-accent-tint border-accent/35 text-accent font-semibold"
                            : "bg-raised border-line text-ink-2 [@media(hover:hover)_and_(pointer:fine)]:hover:text-ink"
                        }`}
                      >
                        {item.title}
                      </button>
                    );
                  })}
                </div>
              </section>
            )}

            <section className="space-y-3" aria-label="Headline drafts">
              <h3 className="text-[13px] font-semibold text-accent">
                Headline options
              </h3>
              <ul className="divide-y divide-line">
                {result.headlines.map((option) => (
                  <li key={option.id} className="py-3 first:pt-0 last:pb-0 space-y-2">
                    <div className="flex flex-wrap items-center justify-between gap-2">
                      <span className="text-[13px] font-semibold text-ink-2">{option.label}</span>
                      <div className="flex items-center gap-2">
                        <span className="text-[13px] text-ink-3 tabular-nums">
                          {formatInt(option.text.length)} / {formatInt(LINKEDIN_HEADLINE_MAX)}
                        </span>
                        <button
                          type="button"
                          onClick={() => void handleCopy(`h-${option.id}`, option.text)}
                          className="btn btn-secondary btn-sm min-h-9"
                        >
                          {copiedKey === `h-${option.id}` ? (
                            <>
                              <Check weight="bold" className="w-3.5 h-3.5" aria-hidden="true" />
                              <span>Copied</span>
                            </>
                          ) : (
                            <>
                              <Copy weight="regular" className="w-3.5 h-3.5" aria-hidden="true" />
                              <span>Copy</span>
                            </>
                          )}
                        </button>
                      </div>
                    </div>
                    <p className="text-[15px] text-ink leading-relaxed max-w-[65ch] [overflow-wrap:anywhere]">
                      {option.text}
                    </p>
                  </li>
                ))}
              </ul>
            </section>

            <section className="pt-5 border-t border-line space-y-3" aria-label="About section draft">
              <div className="flex flex-wrap items-center justify-between gap-2">
                <h3 className="text-[13px] font-semibold text-accent">
                  About section draft
                </h3>
                <div className="flex items-center gap-2">
                  <span className="text-[13px] text-ink-3 tabular-nums">
                    {formatInt(result.aboutDraft.length)} / {formatInt(LINKEDIN_ABOUT_MAX)}
                  </span>
                  <button
                    type="button"
                    onClick={() => void handleCopy("about", result.aboutDraft)}
                    className="btn btn-secondary btn-sm min-h-9"
                  >
                    {copiedKey === "about" ? (
                      <>
                        <Check weight="bold" className="w-3.5 h-3.5" aria-hidden="true" />
                        <span>Copied</span>
                      </>
                    ) : (
                      <>
                        <Copy weight="regular" className="w-3.5 h-3.5" aria-hidden="true" />
                        <span>Copy</span>
                      </>
                    )}
                  </button>
                </div>
              </div>
              <pre className="rounded-md2 border border-line bg-inset p-4 font-sans text-[15px] text-ink leading-relaxed whitespace-pre-wrap max-w-[65ch] [overflow-wrap:anywhere]">
                {result.aboutDraft}
              </pre>
            </section>
        </Tabs.Panel>

        <Tabs.Panel value="audit" className="space-y-5 pt-2 border-t border-line focus-visible:outline-2 focus-visible:outline-offset-2 focus-visible:outline-accent rounded-sm2">
            <section className="space-y-2" aria-label="Title positioning check">
              <h3 className="text-[13px] font-semibold text-ink">Title signal check</h3>
              <p
                className={`text-[15px] leading-relaxed max-w-[65ch] ${
                  result.currentProfileAudit.pigeonholeRisk ? "text-gold font-medium" : "text-ink-2"
                }`}
              >
                {result.currentProfileAudit.pigeonholeNote}
              </p>
            </section>

            <section className="pt-4 border-t border-line space-y-2" aria-label="Generic phrasing check">
              <h3 className="text-[13px] font-semibold text-ink">Cliché &amp; buzzword check</h3>
              {result.currentProfileAudit.flaggedPhrases.length === 0 ? (
                <p className="text-[13px] text-ok">
                  {currentHeadline.trim() || currentAbout.trim()
                    ? "No flagged clichés or generic phrasing found in your current profile text."
                    : "Paste your current headline or About section above to scan for generic phrasing."}
                </p>
              ) : (
                <div className="space-y-2">
                  <p className="text-[13px] text-ink-2 max-w-[65ch]">
                    Remove these generic phrases from your current LinkedIn text and replace them with concrete outcomes:
                  </p>
                  <div className="flex flex-wrap gap-1.5">
                    {result.currentProfileAudit.flaggedPhrases.map((hit) => (
                      <span
                        key={hit}
                        className="px-2.5 py-1 rounded-sm2 border border-danger/30 bg-danger-tint text-[13px] font-medium text-danger [overflow-wrap:anywhere]"
                      >
                        {hit}
                      </span>
                    ))}
                  </div>
                </div>
              )}
            </section>

            <section className="pt-4 border-t border-line space-y-4" aria-label="Keyword alignment">
              <div className="space-y-2">
                <h3 className="text-[13px] font-semibold text-ok">
                  Verified and ready ({result.keywordAlignment.verifiedReady.length})
                </h3>
                {result.keywordAlignment.verifiedReady.length > 0 ? (
                  <div className="flex flex-wrap gap-1.5">
                    {result.keywordAlignment.verifiedReady.map((kw) => (
                      <span
                        key={kw}
                        className="px-2.5 py-1 rounded-sm2 border border-ok/30 bg-ok-tint text-[13px] text-ok font-medium [overflow-wrap:anywhere]"
                      >
                        {kw}
                      </span>
                    ))}
                  </div>
                ) : (
                  <p className="text-[13px] text-ink-3">No verified overlap terms yet.</p>
                )}
              </div>

              {result.keywordAlignment.missingFromCurrentProfile.length > 0 && (
                <div className="space-y-2">
                  <h3 className="text-[13px] font-semibold text-gold">
                    Backed by your proof, missing from current LinkedIn ({result.keywordAlignment.missingFromCurrentProfile.length})
                  </h3>
                  <div className="flex flex-wrap gap-1.5">
                    {result.keywordAlignment.missingFromCurrentProfile.map((kw) => (
                      <span
                        key={kw}
                        className="px-2.5 py-1 rounded-sm2 border border-gold/30 bg-gold-tint text-[13px] text-gold font-medium [overflow-wrap:anywhere]"
                      >
                        {kw}
                      </span>
                    ))}
                  </div>
                </div>
              )}

              {result.keywordAlignment.notInProofYet.length > 0 && (
                <div className="space-y-2">
                  <h3 className="text-[13px] font-semibold text-ink-2">
                    Not in your proof yet ({result.keywordAlignment.notInProofYet.length})
                  </h3>
                  <p className="text-[13px] text-ink-3 max-w-[65ch]">
                    Left out of your drafts on purpose. Only add these after you have real experience or a finished project to cite.
                  </p>
                  <div className="flex flex-wrap gap-1.5">
                    {result.keywordAlignment.notInProofYet.map((kw) => (
                      <span
                        key={kw}
                        className="px-2.5 py-1 rounded-sm2 border border-line bg-inset text-[13px] text-ink-2 [overflow-wrap:anywhere]"
                      >
                        {kw}
                      </span>
                    ))}
                  </div>
                </div>
              )}
            </section>
        </Tabs.Panel>
      </div>
      </Tabs.Root>

      <footer className="shrink-0 flex flex-wrap items-center justify-between gap-2 px-5 py-3.5 border-t border-line bg-surface">
        <div className="min-w-0 flex-1">
          {copyError && (
            <p role="alert" className="inline-flex items-start gap-1.5 text-[13px] text-danger">
              <WarningCircle weight="bold" className="w-4 h-4 shrink-0 mt-0.5" aria-hidden="true" />
              <span>{copyError}</span>
            </p>
          )}
        </div>
        <button type="button" onClick={onClose} className="btn btn-primary min-h-10 px-4">
          Done
        </button>
      </footer>
    </CantoDialog>
  );
};

export default LinkedInPositioningModal;
