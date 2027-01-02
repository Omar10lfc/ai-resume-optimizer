import { useEffect, useId, useMemo, useRef, useState, type FC, type ReactNode, type RefObject } from "react";
import { Tabs } from "@base-ui/react/tabs";
import { m } from "motion/react";
import {
  ArrowLeft,
  ArrowRight,
  Check,
  Copy,
  DownloadSimple,
  Plus,
  Trash,
  Vault,
  X,
} from "@phosphor-icons/react";
import { fetchVaultItems } from "../api";
import { formatInt, plural } from "../lib/format";
import {
  assembleZeroToOneResume,
  buildResumeFilename,
  createEmptyZeroToOneDraft,
  isSafeSingleLineHeadline,
  mergeSkillLists,
  proofItemToZeroToOneEntry,
  validateZeroToOneDraft,
  type RegionalNormPreset,
  type ZeroToOneDraft,
  type ZeroToOneEducation,
  type ZeroToOneEntryKind,
  type ZeroToOneExperienceEntry,
  type ZeroToOneStepId,
  type ZeroToOneValidationIssue,
} from "../lib/zeroToOneResume";
import { scanProseHygiene } from "../lib/proseHygiene";
import type { ProofItem } from "../types";
import { CantoDialog } from "./ui/CantoPrimitives";

export interface ZeroToOneBuilderProps {
  open: boolean;
  onClose: () => void;
  onSaveResume: (markdown: string) => void;
  maxResumeChars?: number;
  hasExistingResume?: boolean;
}

const STEPS: ReadonlyArray<{ id: ZeroToOneStepId; label: string; shortLabel: string }> = [
  { id: "contact", label: "Contact & Region", shortLabel: "Contact" },
  { id: "education", label: "Education", shortLabel: "Education" },
  { id: "entries", label: "Projects & Work", shortLabel: "Projects" },
  { id: "skills", label: "Skills", shortLabel: "Skills" },
  { id: "review", label: "Review & Save", shortLabel: "Review" },
];

const ENTRY_KIND_OPTIONS: ReadonlyArray<{ id: ZeroToOneEntryKind; label: string }> = [
  { id: "project", label: "Project" },
  { id: "internship", label: "Internship" },
  { id: "freelance", label: "Freelance" },
  { id: "volunteering", label: "Volunteering" },
];

const STEP_ENTER_TRANSITION = {
  duration: 0.18,
  ease: [0.23, 1, 0.32, 1] as const,
};

const StepBody: FC<{ className?: string; children: ReactNode }> = ({
  className = "space-y-4",
  children,
}) => (
  <m.div
    initial={{ opacity: 0, y: 6 }}
    animate={{ opacity: 1, y: 0 }}
    transition={STEP_ENTER_TRANSITION}
    className={className}
  >
    {children}
  </m.div>
);

function makeEmptyEducation(id: string): ZeroToOneEducation {
  return {
    id,
    institution: "",
    degree: "",
    location: "",
    dates: "",
    grade: "",
    coursework: "",
  };
}

function makeEmptyEntry(id: string, kind: ZeroToOneEntryKind = "project"): ZeroToOneExperienceEntry {
  return {
    id,
    kind,
    title: "",
    orgOrStack: "",
    location: "",
    dates: "",
    evidenceUrl: "",
    bulletsText: "",
  };
}

interface EducationCardProps {
  item: ZeroToOneEducation;
  index: number;
  preset: RegionalNormPreset;
  canRemove: boolean;
  onChange: (patch: Partial<ZeroToOneEducation>) => void;
  onRemove: () => void;
  institutionRef?: (el: HTMLInputElement | null) => void;
}

const EducationCard: FC<EducationCardProps> = ({
  item,
  index,
  preset,
  canRemove,
  onChange,
  onRemove,
  institutionRef,
}) => {
  const cardId = useId();
  const instId = `${cardId}-inst`;
  const degId = `${cardId}-deg`;
  const locId = `${cardId}-loc`;
  const datesId = `${cardId}-dates`;
  const gradeId = `${cardId}-grade`;
  const courseId = `${cardId}-course`;

  const gradeLabel = preset === "eu_uk_mena" ? "Grade or classification (optional)" : "GPA (optional)";
  const gradePlaceholder = preset === "eu_uk_mena" ? "e.g., 16.5/20 or First Class Honours" : "e.g., 3.8/4.0";

  return (
    <div className="rounded-md2 border border-line bg-inset p-3.5 space-y-3">
      <div className="flex items-center justify-between gap-2">
        <h3 className="text-[13px] font-semibold text-ink">
          Education {index + 1}
        </h3>
        {canRemove && (
          <button
            type="button"
            onClick={onRemove}
            aria-label={`Remove education ${index + 1}`}
            className="btn btn-ghost btn-sm min-h-9 text-danger"
          >
            <Trash weight="bold" className="w-3.5 h-3.5" aria-hidden="true" />
            <span>Remove</span>
          </button>
        )}
      </div>
      <div className="grid grid-cols-1 sm:grid-cols-2 gap-2.5">
        <div className="space-y-1">
          <label htmlFor={instId} className="block text-[13px] font-medium text-ink-2">
            School, university, or bootcamp
          </label>
          <input
            ref={institutionRef}
            id={instId}
            type="text"
            maxLength={120}
            value={item.institution}
            onChange={(e) => onChange({ institution: e.target.value })}
            placeholder="University or program name"
            className="input input-sm"
          />
        </div>
        <div className="space-y-1">
          <label htmlFor={degId} className="block text-[13px] font-medium text-ink-2">
            Degree or certificate
          </label>
          <input
            id={degId}
            type="text"
            maxLength={120}
            value={item.degree}
            onChange={(e) => onChange({ degree: e.target.value })}
            placeholder="e.g., B.S. in Computer Science"
            className="input input-sm"
          />
        </div>
        <div className="space-y-1">
          <label htmlFor={locId} className="block text-[13px] font-medium text-ink-2">
            Location (optional)
          </label>
          <input
            id={locId}
            type="text"
            maxLength={80}
            value={item.location}
            onChange={(e) => onChange({ location: e.target.value })}
            placeholder="City, Country or Remote"
            className="input input-sm"
          />
        </div>
        <div className="space-y-1">
          <label htmlFor={datesId} className="block text-[13px] font-medium text-ink-2">
            Dates
          </label>
          <input
            id={datesId}
            type="text"
            maxLength={60}
            value={item.dates}
            onChange={(e) => onChange({ dates: e.target.value })}
            placeholder="e.g., Aug 2022 - May 2026"
            className="input input-sm"
          />
        </div>
        <div className="space-y-1">
          <label htmlFor={gradeId} className="block text-[13px] font-medium text-ink-2">
            {gradeLabel}
          </label>
          <input
            id={gradeId}
            type="text"
            maxLength={60}
            value={item.grade}
            onChange={(e) => onChange({ grade: e.target.value })}
            placeholder={gradePlaceholder}
            className="input input-sm"
          />
        </div>
        <div className="space-y-1">
          <label htmlFor={courseId} className="block text-[13px] font-medium text-ink-2">
            Relevant coursework (optional)
          </label>
          <input
            id={courseId}
            type="text"
            maxLength={240}
            value={item.coursework}
            onChange={(e) => onChange({ coursework: e.target.value })}
            placeholder="e.g., Data Structures, Databases"
            className="input input-sm"
          />
        </div>
      </div>
    </div>
  );
};

interface EntryCardProps {
  item: ZeroToOneExperienceEntry;
  index: number;
  urlError: string | null;
  onChange: (patch: Partial<ZeroToOneExperienceEntry>) => void;
  onRemove: () => void;
  titleRef?: (el: HTMLInputElement | null) => void;
  urlRef?: (el: HTMLInputElement | null) => void;
}

const EntryCard: FC<EntryCardProps> = ({
  item,
  index,
  urlError,
  onChange,
  onRemove,
  titleRef,
  urlRef,
}) => {
  const cardId = useId();
  const kindId = `${cardId}-kind`;
  const titleId = `${cardId}-title`;
  const orgId = `${cardId}-org`;
  const locId = `${cardId}-loc`;
  const datesId = `${cardId}-dates`;
  const urlId = `${cardId}-url`;
  const urlErrId = `${cardId}-url-err`;
  const bulletsId = `${cardId}-bullets`;

  const isProject = item.kind === "project";
  const titleLabel = isProject ? "Project title" : "Role or title";
  const orgLabel = isProject
    ? "Tech stack or tag (optional)"
    : item.kind === "freelance"
      ? "Client or team (defaults to Freelance)"
      : "Organization";
  const orgPlaceholder = isProject
    ? "e.g., Python, FastAPI, PostgreSQL"
    : "Organization name";

  return (
    <div className="rounded-md2 border border-line bg-inset p-3.5 space-y-3">
      <div className="flex flex-wrap items-center justify-between gap-2">
        <div className="flex items-center gap-2 min-w-0">
          <h3 className="text-[13px] font-semibold text-ink shrink-0">
            Entry {index + 1}
          </h3>
          {item.sourceProofId !== undefined && (
            <span className="px-2 py-0.5 rounded-sm2 bg-accent-tint text-[12px] font-medium text-accent">
              From Vault
            </span>
          )}
        </div>
        <button
          type="button"
          onClick={onRemove}
          aria-label={`Remove entry ${index + 1}`}
          className="btn btn-ghost btn-sm min-h-9 text-danger"
        >
          <Trash weight="bold" className="w-3.5 h-3.5" aria-hidden="true" />
          <span>Remove</span>
        </button>
      </div>

      <div className="grid grid-cols-1 sm:grid-cols-2 gap-2.5">
        <div className="space-y-1">
          <label htmlFor={kindId} className="block text-[13px] font-medium text-ink-2">
            Entry type
          </label>
          <select
            id={kindId}
            value={item.kind}
            onChange={(e) => onChange({ kind: e.target.value as ZeroToOneEntryKind })}
            className="input input-sm"
          >
            {ENTRY_KIND_OPTIONS.map((opt) => (
              <option key={opt.id} value={opt.id}>
                {opt.label}
              </option>
            ))}
          </select>
        </div>
        <div className="space-y-1">
          <label htmlFor={titleId} className="block text-[13px] font-medium text-ink-2">
            {titleLabel}
          </label>
          <input
            ref={titleRef}
            id={titleId}
            type="text"
            maxLength={120}
            value={item.title}
            onChange={(e) => onChange({ title: e.target.value })}
            placeholder={isProject ? "Name of the project" : "Your role title"}
            className="input input-sm"
          />
        </div>
        <div className="space-y-1">
          <label htmlFor={orgId} className="block text-[13px] font-medium text-ink-2">
            {orgLabel}
          </label>
          <input
            id={orgId}
            type="text"
            maxLength={120}
            value={item.orgOrStack}
            onChange={(e) => onChange({ orgOrStack: e.target.value })}
            placeholder={orgPlaceholder}
            className="input input-sm"
          />
        </div>
        <div className="space-y-1">
          <label htmlFor={datesId} className="block text-[13px] font-medium text-ink-2">
            Dates
          </label>
          <input
            id={datesId}
            type="text"
            maxLength={60}
            value={item.dates}
            onChange={(e) => onChange({ dates: e.target.value })}
            placeholder="e.g., Jan 2026 - Apr 2026"
            className="input input-sm"
          />
        </div>
        <div className="space-y-1">
          <label htmlFor={locId} className="block text-[13px] font-medium text-ink-2">
            Location (optional)
          </label>
          <input
            id={locId}
            type="text"
            maxLength={80}
            value={item.location}
            onChange={(e) => onChange({ location: e.target.value })}
            placeholder="City or Remote"
            className="input input-sm"
          />
        </div>
        <div className="space-y-1">
          <label htmlFor={urlId} className="block text-[13px] font-medium text-ink-2">
            HTTPS link (optional)
          </label>
          <input
            ref={urlRef}
            id={urlId}
            type="url"
            maxLength={500}
            value={item.evidenceUrl}
            aria-invalid={Boolean(urlError) || undefined}
            aria-describedby={urlError ? urlErrId : undefined}
            onChange={(e) => onChange({ evidenceUrl: e.target.value })}
            placeholder="https://github.com/..."
            className="input input-sm"
          />
          {urlError && (
            <p id={urlErrId} role="alert" className="text-[12px] text-danger">
              {urlError}
            </p>
          )}
        </div>
      </div>

      <div className="space-y-1">
        <label htmlFor={bulletsId} className="block text-[13px] font-medium text-ink-2">
          What you built or achieved (one bullet per line)
        </label>
        <textarea
          id={bulletsId}
          rows={3}
          maxLength={2000}
          value={item.bulletsText}
          onChange={(e) => onChange({ bulletsText: e.target.value })}
          placeholder="Write only real actions and outcomes you can stand behind in an interview."
          className="input font-sans resize-y text-[14px]"
        />
      </div>
    </div>
  );
};

export const ZeroToOneBuilder: FC<ZeroToOneBuilderProps> = ({
  open,
  onClose,
  onSaveResume,
  maxResumeChars = 12000,
  hasExistingResume = false,
}) => {
  if (!open) return null;
  return (
    <ZeroToOneBuilderDialog
      onClose={onClose}
      onSaveResume={onSaveResume}
      maxResumeChars={maxResumeChars}
      hasExistingResume={hasExistingResume}
    />
  );
};

const ZeroToOneBuilderDialog: FC<Omit<ZeroToOneBuilderProps, "open">> = ({
  onClose,
  onSaveResume,
  maxResumeChars = 12000,
  hasExistingResume = false,
}) => {
  const baseId = useId();
  const dialogTitleId = `${baseId}-title`;
  const fullNameId = `${baseId}-full-name`;
  const fullNameErrId = `${baseId}-full-name-err`;
  const headlineId = `${baseId}-headline`;
  const headlineHintId = `${baseId}-headline-hint`;
  const locationId = `${baseId}-location`;
  const emailId = `${baseId}-email`;
  const phoneId = `${baseId}-phone`;
  const linkedinId = `${baseId}-linkedin`;
  const linkedinErrId = `${baseId}-linkedin-err`;
  const githubId = `${baseId}-github`;
  const githubErrId = `${baseId}-github-err`;
  const portfolioId = `${baseId}-portfolio`;
  const portfolioErrId = `${baseId}-portfolio-err`;
  const summaryId = `${baseId}-summary`;
  const coreSkillsId = `${baseId}-core-skills`;
  const toolsSkillsId = `${baseId}-tools-skills`;
  const languagesId = `${baseId}-languages`;
  const languagesHintId = `${baseId}-languages-hint`;

  const [step, setStep] = useState<ZeroToOneStepId>("contact");
  const [draft, setDraft] = useState<ZeroToOneDraft>(() => {
    const empty = createEmptyZeroToOneDraft("us_ca");
    return {
      ...empty,
      education: [makeEmptyEducation("edu-1")],
      entries: [],
    };
  });
  const [vaultItems, setVaultItems] = useState<ProofItem[]>([]);
  const [vaultLoading, setVaultLoading] = useState(() => typeof document !== "undefined");
  const [vaultError, setVaultError] = useState<string | null>(null);
  const [vaultStatus, setVaultStatus] = useState<string | null>(null);
  const [showAllVault, setShowAllVault] = useState(false);
  const [copied, setCopied] = useState(false);
  const [saveAttempted, setSaveAttempted] = useState(false);
  const [confirmOverwrite, setConfirmOverwrite] = useState(false);

  const fullNameRef = useRef<HTMLInputElement>(null);
  const linkedinRef = useRef<HTMLInputElement>(null);
  const githubRef = useRef<HTMLInputElement>(null);
  const portfolioRef = useRef<HTMLInputElement>(null);
  const closeBtnRef = useRef<HTMLButtonElement>(null);
  const eduRefs = useRef(new Map<string, HTMLInputElement>());
  const entryRefs = useRef(new Map<string, HTMLInputElement>());
  const entryUrlRefs = useRef(new Map<string, HTMLInputElement>());
  const nextEduRef = useRef(2);
  const nextEntryRef = useRef(1);
  const unmountedRef = useRef(false);

  useEffect(() => {
    unmountedRef.current = false;
    return () => {
      unmountedRef.current = true;
    };
  }, []);

  const [vaultReloadTick, setVaultReloadTick] = useState(0);

  useEffect(() => {
    if (typeof document === "undefined") return;
    let cancelled = false;
    void (async () => {
      try {
        const items = await fetchVaultItems();
        if (!cancelled) {
          setVaultItems(items);
          setVaultError(null);
        }
      } catch (err) {
        if (!cancelled) {
          setVaultError(err instanceof Error ? err.message : "Could not load Proof Vault stories.");
        }
      } finally {
        if (!cancelled) setVaultLoading(false);
      }
    })();
    return () => {
      cancelled = true;
    };
  }, [vaultReloadTick]);

  const loadVault = () => {
    setVaultLoading(true);
    setVaultError(null);
    setVaultReloadTick((n) => n + 1);
  };

  const assembled = useMemo(() => assembleZeroToOneResume(draft), [draft]);
  const validation = useMemo(
    () => validateZeroToOneDraft(draft, maxResumeChars),
    [draft, maxResumeChars],
  );
  const summaryProseHits = useMemo(() => scanProseHygiene(draft.summary), [draft.summary]);

  const importedProofIds = useMemo(() => {
    const ids = new Set<number>();
    for (const en of draft.entries) {
      if (typeof en.sourceProofId === "number") ids.add(en.sourceProofId);
    }
    return ids;
  }, [draft.entries]);

  const availableVaultItems = useMemo(
    () => vaultItems.filter((it) => !importedProofIds.has(it.id)),
    [vaultItems, importedProofIds],
  );

  const urlErrorsByField = useMemo(() => {
    const map = new Map<string, string>();
    for (const issue of validation.issues) {
      map.set(issue.field, issue.message);
    }
    return map;
  }, [validation.issues]);

  const fullNameError = saveAttempted ? urlErrorsByField.get("fullName") ?? null : null;
  const linkedinError = saveAttempted ? urlErrorsByField.get("linkedinUrl") ?? null : null;
  const githubError = saveAttempted ? urlErrorsByField.get("githubUrl") ?? null : null;
  const portfolioError = saveAttempted ? urlErrorsByField.get("portfolioUrl") ?? null : null;
  const headlineExcluded = Boolean(
    draft.headline.trim() && !isSafeSingleLineHeadline(draft.headline),
  );

  const currentStepIndex = STEPS.findIndex((s) => s.id === step);
  const isFirstStep = currentStepIndex <= 0;
  const isLastStep = currentStepIndex === STEPS.length - 1;

  const updateDraft = (patch: Partial<ZeroToOneDraft>) => {
    setDraft((prev) => ({ ...prev, ...patch }));
  };

  const updateEducation = (id: string, patch: Partial<ZeroToOneEducation>) => {
    setDraft((prev) => ({
      ...prev,
      education: prev.education.map((ed) => (ed.id === id ? { ...ed, ...patch } : ed)),
    }));
  };

  const addEducation = () => {
    const id = `edu-${nextEduRef.current++}`;
    setDraft((prev) => ({ ...prev, education: [...prev.education, makeEmptyEducation(id)] }));
    window.requestAnimationFrame(() => eduRefs.current.get(id)?.focus());
  };

  const removeEducation = (id: string) => {
    setDraft((prev) => {
      const idx = prev.education.findIndex((ed) => ed.id === id);
      const nextList = prev.education.filter((ed) => ed.id !== id);
      const focusTarget = nextList[Math.max(0, idx - 1)];
      if (focusTarget) {
        window.requestAnimationFrame(() => eduRefs.current.get(focusTarget.id)?.focus());
      }
      return { ...prev, education: nextList };
    });
  };

  const updateEntry = (id: string, patch: Partial<ZeroToOneExperienceEntry>) => {
    setDraft((prev) => ({
      ...prev,
      entries: prev.entries.map((en) => (en.id === id ? { ...en, ...patch } : en)),
    }));
  };

  const addEntry = (kind: ZeroToOneEntryKind = "project") => {
    const id = `ent-${nextEntryRef.current++}`;
    setDraft((prev) => ({ ...prev, entries: [...prev.entries, makeEmptyEntry(id, kind)] }));
    window.requestAnimationFrame(() => entryRefs.current.get(id)?.focus());
  };

  const removeEntry = (id: string) => {
    setDraft((prev) => {
      const idx = prev.entries.findIndex((en) => en.id === id);
      const nextList = prev.entries.filter((en) => en.id !== id);
      const focusTarget = nextList[Math.max(0, idx - 1)];
      if (focusTarget) {
        window.requestAnimationFrame(() => entryRefs.current.get(focusTarget.id)?.focus());
      }
      return { ...prev, entries: nextList };
    });
  };

  const handleImportVaultItem = (item: ProofItem) => {
    const { entry, skills } = proofItemToZeroToOneEntry(item);
    setDraft((prev) => ({
      ...prev,
      entries: [...prev.entries, entry],
      coreSkills: skills.length > 0 ? mergeSkillLists(prev.coreSkills, skills) : prev.coreSkills,
    }));
    setVaultStatus(
      skills.length > 0
        ? `Imported "${item.title}" and merged ${plural(skills.length, "skill")} into Skills.`
        : `Imported "${item.title}".`,
    );
  };

  const jumpToIssue = (issue: ZeroToOneValidationIssue) => {
    setStep(issue.step);
    window.requestAnimationFrame(() => {
      if (issue.field === "fullName") fullNameRef.current?.focus();
      else if (issue.field === "linkedinUrl") linkedinRef.current?.focus();
      else if (issue.field === "githubUrl") githubRef.current?.focus();
      else if (issue.field === "portfolioUrl") portfolioRef.current?.focus();
      else if (issue.field.startsWith("entry-url-")) {
        entryUrlRefs.current.get(issue.field.slice("entry-url-".length))?.focus();
      }
    });
  };

  const handleSave = (confirmedOverwrite = false) => {
    setSaveAttempted(true);
    if (!validation.valid) {
      setConfirmOverwrite(false);
      const firstIssue = validation.issues[0];
      if (firstIssue) jumpToIssue(firstIssue);
      return;
    }
    if (hasExistingResume && !confirmedOverwrite) {
      setConfirmOverwrite(true);
      return;
    }
    setConfirmOverwrite(false);
    onSaveResume(assembled.markdown);
  };

  const handleCopyMarkdown = async () => {
    if (!assembled.markdown) return;
    try {
      await navigator.clipboard.writeText(assembled.markdown);
      setCopied(true);
      window.setTimeout(() => {
        if (!unmountedRef.current) setCopied(false);
      }, 2000);
    } catch {
      // Clipboard may be blocked in restricted contexts.
    }
  };

  const handleDownloadMarkdown = () => {
    if (!assembled.markdown) return;
    const blob = new Blob([assembled.markdown], { type: "text/markdown;charset=utf-8" });
    const url = URL.createObjectURL(blob);
    const a = document.createElement("a");
    a.href = url;
    a.download = buildResumeFilename(draft.fullName);
    document.body.appendChild(a);
    a.click();
    a.remove();
    window.setTimeout(() => URL.revokeObjectURL(url), 1000);
  };

  return (
    <CantoDialog
      open
      onOpenChange={(nextOpen) => {
        if (!nextOpen) onClose();
      }}
      ariaLabelledBy={dialogTitleId}
      initialFocus={closeBtnRef as RefObject<HTMLElement | null>}
      popupClassName="p-0 max-w-3xl w-[min(100vw-1rem,48rem)] max-h-[90dvh] flex flex-col overflow-hidden"
    >
      {/* Header */}
      <div className="px-4 sm:px-5 py-3.5 border-b border-line flex items-start justify-between gap-3 shrink-0">
        <div className="min-w-0 space-y-0.5">
          <h2 id={dialogTitleId} className="canto-h2 text-ink">
            Build your first resume
          </h2>
          <p className="text-[13px] text-ink-2 leading-relaxed">
            Assemble a clean, ATS-safe Markdown resume from real education, projects, volunteering, or your Proof Vault.
          </p>
        </div>
        <button
          ref={closeBtnRef}
          type="button"
          onClick={onClose}
          aria-label="Close resume builder"
          className="w-9 h-9 flex items-center justify-center rounded-sm2 text-ink-3 hover:text-ink hover:bg-raised-hover press-scale cursor-pointer shrink-0"
        >
          <X weight="bold" className="w-4 h-4" aria-hidden="true" />
        </button>
      </div>

      {/* 5-step Tabs */}
      <Tabs.Root
        value={step}
        onValueChange={(next) => setStep(next as ZeroToOneStepId)}
        className="flex flex-col flex-1 min-h-0"
      >
        <div className="px-4 sm:px-5 pt-3 border-b border-line bg-surface shrink-0 overflow-x-auto">
          <Tabs.List
            aria-label="Resume builder steps"
            className="flex items-center gap-1 min-w-max py-2 px-1"
          >
            {STEPS.map((s, idx) => {
              const active = step === s.id;
              return (
                <Tabs.Tab
                  key={s.id}
                  value={s.id}
                  className={`px-3 min-h-9 rounded-md2 text-[13px] font-medium whitespace-nowrap transition-colors cursor-pointer inline-flex items-center gap-1.5 ${
                    active
                      ? "bg-accent-tint text-accent border border-accent/25"
                      : "text-ink-2 hover:text-ink hover:bg-raised-hover border border-transparent"
                  }`}
                >
                  <span className="tabular-nums text-[12px] opacity-80">{idx + 1}.</span>
                  <span className="sm:hidden">{s.shortLabel}</span>
                  <span className="hidden sm:inline">{s.label}</span>
                </Tabs.Tab>
              );
            })}
          </Tabs.List>
        </div>

        {/* Scrollable Step Content */}
        <div className="flex-1 min-h-0 overflow-y-auto px-4 sm:px-5 py-4">
          <Tabs.Panel value="contact">
            <StepBody>
              <div className="space-y-1.5">
                <span className="block text-[13px] font-semibold text-ink">Regional norms</span>
                <div
                  role="group"
                  aria-label="Regional resume preset"
                  className="inline-flex flex-wrap items-center p-0.5 rounded-md2 bg-inset border border-line gap-0.5"
                >
                  <button
                    type="button"
                    aria-pressed={draft.preset === "us_ca"}
                    onClick={() => updateDraft({ preset: "us_ca" })}
                    className={`px-3 min-h-9 rounded-sm2 text-[13px] font-medium transition-colors cursor-pointer ${
                      draft.preset === "us_ca"
                        ? "bg-raised text-ink shadow-card"
                        : "text-ink-2 hover:text-ink"
                    }`}
                  >
                    US / Canada
                  </button>
                  <button
                    type="button"
                    aria-pressed={draft.preset === "eu_uk_mena"}
                    onClick={() => updateDraft({ preset: "eu_uk_mena" })}
                    className={`px-3 min-h-9 rounded-sm2 text-[13px] font-medium transition-colors cursor-pointer ${
                      draft.preset === "eu_uk_mena"
                        ? "bg-raised text-ink shadow-card"
                        : "text-ink-2 hover:text-ink"
                    }`}
                  >
                    EU / UK / MENA
                  </button>
                </div>
                <p className="text-[12px] text-ink-3 leading-relaxed">
                  {draft.preset === "eu_uk_mena"
                    ? "Uses a Grade label for local scales (such as 16/20 or First Class Honours) and highlights spoken languages."
                    : "Uses a GPA label and keeps spoken languages optional."}
                </p>
              </div>

              <div className="grid grid-cols-1 sm:grid-cols-2 gap-3">
                <div className="space-y-1">
                  <label htmlFor={fullNameId} className="block text-[13px] font-medium text-ink-2">
                    Full name
                  </label>
                  <input
                    ref={fullNameRef}
                    id={fullNameId}
                    type="text"
                    maxLength={50}
                    value={draft.fullName}
                    aria-invalid={Boolean(fullNameError) || undefined}
                    aria-describedby={fullNameError ? fullNameErrId : undefined}
                    onChange={(e) => updateDraft({ fullName: e.target.value })}
                    placeholder="Your full name"
                    className="input"
                  />
                  {fullNameError && (
                    <p id={fullNameErrId} role="alert" className="text-[12px] text-danger">
                      {fullNameError}
                    </p>
                  )}
                </div>
                <div className="space-y-1">
                  <label htmlFor={headlineId} className="block text-[13px] font-medium text-ink-2">
                    Target headline (optional)
                  </label>
                  <input
                    id={headlineId}
                    type="text"
                    maxLength={60}
                    value={draft.headline}
                    aria-describedby={headlineHintId}
                    onChange={(e) => updateDraft({ headline: e.target.value })}
                    placeholder="e.g., Junior Backend Engineer"
                    className="input"
                  />
                  <p id={headlineHintId} className="text-[12px] text-ink-3">
                    Up to 6 words, plain title case (no colons or links).
                  </p>
                  {headlineExcluded && (
                    <p role="status" className="text-[12px] text-warn">
                      This headline is excluded from the header because it exceeds 6 words, is all caps, or contains reserved punctuation.
                    </p>
                  )}
                </div>
                <div className="space-y-1">
                  <label htmlFor={locationId} className="block text-[13px] font-medium text-ink-2">
                    Location (optional)
                  </label>
                  <input
                    id={locationId}
                    type="text"
                    maxLength={80}
                    value={draft.location}
                    onChange={(e) => updateDraft({ location: e.target.value })}
                    placeholder="City, Country"
                    className="input"
                  />
                </div>
                <div className="space-y-1">
                  <label htmlFor={emailId} className="block text-[13px] font-medium text-ink-2">
                    Email (optional)
                  </label>
                  <input
                    id={emailId}
                    type="email"
                    maxLength={120}
                    value={draft.email}
                    onChange={(e) => updateDraft({ email: e.target.value })}
                    placeholder="you@domain.com"
                    className="input"
                  />
                </div>
                <div className="space-y-1">
                  <label htmlFor={phoneId} className="block text-[13px] font-medium text-ink-2">
                    Phone (optional)
                  </label>
                  <input
                    id={phoneId}
                    type="tel"
                    maxLength={40}
                    value={draft.phone}
                    onChange={(e) => updateDraft({ phone: e.target.value })}
                    placeholder="+1 555 010 0200"
                    className="input"
                  />
                </div>
                <div className="space-y-1">
                  <label htmlFor={linkedinId} className="block text-[13px] font-medium text-ink-2">
                    LinkedIn URL (optional)
                  </label>
                  <input
                    ref={linkedinRef}
                    id={linkedinId}
                    type="url"
                    maxLength={240}
                    value={draft.linkedinUrl}
                    aria-invalid={Boolean(linkedinError) || undefined}
                    aria-describedby={linkedinError ? linkedinErrId : undefined}
                    onChange={(e) => updateDraft({ linkedinUrl: e.target.value })}
                    placeholder="https://linkedin.com/in/..."
                    className="input"
                  />
                  {linkedinError && (
                    <p id={linkedinErrId} role="alert" className="text-[12px] text-danger">
                      {linkedinError}
                    </p>
                  )}
                </div>
                <div className="space-y-1">
                  <label htmlFor={githubId} className="block text-[13px] font-medium text-ink-2">
                    GitHub URL (optional)
                  </label>
                  <input
                    ref={githubRef}
                    id={githubId}
                    type="url"
                    maxLength={240}
                    value={draft.githubUrl}
                    aria-invalid={Boolean(githubError) || undefined}
                    aria-describedby={githubError ? githubErrId : undefined}
                    onChange={(e) => updateDraft({ githubUrl: e.target.value })}
                    placeholder="https://github.com/..."
                    className="input"
                  />
                  {githubError && (
                    <p id={githubErrId} role="alert" className="text-[12px] text-danger">
                      {githubError}
                    </p>
                  )}
                </div>
                <div className="space-y-1">
                  <label htmlFor={portfolioId} className="block text-[13px] font-medium text-ink-2">
                    Portfolio URL (optional)
                  </label>
                  <input
                    ref={portfolioRef}
                    id={portfolioId}
                    type="url"
                    maxLength={240}
                    value={draft.portfolioUrl}
                    aria-invalid={Boolean(portfolioError) || undefined}
                    aria-describedby={portfolioError ? portfolioErrId : undefined}
                    onChange={(e) => updateDraft({ portfolioUrl: e.target.value })}
                    placeholder="https://..."
                    className="input"
                  />
                  {portfolioError && (
                    <p id={portfolioErrId} role="alert" className="text-[12px] text-danger">
                      {portfolioError}
                    </p>
                  )}
                </div>
              </div>

              <div className="space-y-1">
                <label htmlFor={summaryId} className="block text-[13px] font-medium text-ink-2">
                  Brief summary or return-to-work note (optional)
                </label>
                <textarea
                  id={summaryId}
                  rows={3}
                  maxLength={600}
                  value={draft.summary}
                  onChange={(e) => updateDraft({ summary: e.target.value })}
                  placeholder="Optional 1 to 2 sentences on your focus, training, or return after a career break."
                  className="input font-sans resize-y"
                />
                {summaryProseHits.length > 0 && (
                  <p role="status" className="text-[12px] text-warn">
                    Plain-phrasing tip: consider replacing {summaryProseHits.join(", ")}.
                  </p>
                )}
              </div>
            </StepBody>
          </Tabs.Panel>

          <Tabs.Panel value="education">
            <StepBody className="space-y-3">
              <div className="flex flex-wrap items-center justify-between gap-2">
                <p className="text-[13px] text-ink-2 max-w-[60ch]">
                  Include university degrees, bootcamps, or self-directed study programs with relevant coursework.
                </p>
                <button
                  type="button"
                  onClick={addEducation}
                  className="btn btn-secondary btn-sm min-h-9 shrink-0"
                >
                  <Plus weight="bold" className="w-3.5 h-3.5" aria-hidden="true" />
                  <span>Add education</span>
                </button>
              </div>

              {draft.education.length === 0 ? (
                <div className="rounded-md2 border border-dashed border-line-strong p-5 text-center space-y-2">
                  <p className="text-[13px] text-ink-2">No education rows yet.</p>
                  <button type="button" onClick={addEducation} className="btn btn-secondary btn-sm min-h-9">
                    <Plus weight="bold" className="w-3.5 h-3.5" aria-hidden="true" />
                    <span>Add education</span>
                  </button>
                </div>
              ) : (
                <div className="space-y-3">
                  {draft.education.map((ed, idx) => (
                    <EducationCard
                      key={ed.id}
                      item={ed}
                      index={idx}
                      preset={draft.preset}
                      canRemove={draft.education.length > 1 || draft.entries.length > 0}
                      onChange={(patch) => updateEducation(ed.id, patch)}
                      onRemove={() => removeEducation(ed.id)}
                      institutionRef={(el) => {
                        if (el) eduRefs.current.set(ed.id, el);
                        else eduRefs.current.delete(ed.id);
                      }}
                    />
                  ))}
                </div>
              )}
            </StepBody>
          </Tabs.Panel>

          <Tabs.Panel value="entries">
            <StepBody>
              {/* One-click Proof Vault import */}
              <div className="rounded-md2 border border-line bg-surface p-3.5 space-y-2.5">
                <div className="flex flex-wrap items-center justify-between gap-2">
                  <span className="inline-flex items-center gap-1.5 text-[13px] font-semibold text-ink">
                    <Vault weight="bold" className="w-4 h-4 text-accent" aria-hidden="true" />
                    <span>Import from Proof Vault</span>
                  </span>
                  {vaultError && (
                    <button
                      type="button"
                      onClick={() => void loadVault()}
                      className="btn btn-ghost btn-sm min-h-9"
                    >
                      Retry
                    </button>
                  )}
                </div>
                {vaultLoading ? (
                  <p className="text-[13px] text-ink-3">Checking your saved Vault stories...</p>
                ) : vaultError ? (
                  <p className="text-[13px] text-ink-3">
                    Proof Vault is unavailable right now. You can still add entries manually below.
                  </p>
                ) : availableVaultItems.length === 0 ? (
                  <p className="text-[13px] text-ink-3">
                    {vaultItems.length > 0
                      ? "All saved Proof Vault stories have been imported."
                      : "No Proof Vault stories saved yet. Add your projects, internships, freelance work, or volunteering below."}
                  </p>
                ) : (
                  <div className="space-y-2">
                    <ul className="space-y-1.5">
                      {(showAllVault ? availableVaultItems : availableVaultItems.slice(0, 6)).map((item) => (
                        <li
                          key={item.id}
                          className="flex flex-wrap items-center justify-between gap-2 rounded-sm2 bg-inset border border-line px-3 py-2"
                        >
                          <div className="min-w-0">
                            <p className="text-[13px] font-medium text-ink truncate">{item.title}</p>
                            {item.skills && item.skills.length > 0 && (
                              <p className="text-[12px] text-ink-3 truncate">
                                {item.skills.slice(0, 4).join(", ")}
                              </p>
                            )}
                          </div>
                          <button
                            type="button"
                            onClick={() => handleImportVaultItem(item)}
                            className="btn btn-secondary btn-sm min-h-9 shrink-0"
                          >
                            Import
                          </button>
                        </li>
                      ))}
                    </ul>
                    {availableVaultItems.length > 6 && (
                      <button
                        type="button"
                        onClick={() => setShowAllVault((prev) => !prev)}
                        className="btn btn-ghost btn-sm min-h-9"
                      >
                        {showAllVault
                          ? "Show fewer Vault stories"
                          : `Show all ${availableVaultItems.length} Vault stories`}
                      </button>
                    )}
                  </div>
                )}
                {vaultStatus && (
                  <p role="status" aria-live="polite" className="text-[12px] font-medium text-ok">
                    {vaultStatus}
                  </p>
                )}
              </div>

              <div className="flex flex-wrap items-center justify-between gap-2">
                <p className="text-[13px] text-ink-2">
                  Add academic projects, internships, freelance work, or community volunteering.
                </p>
                <div className="flex flex-wrap items-center gap-1.5">
                  <button
                    type="button"
                    onClick={() => addEntry("project")}
                    className="btn btn-secondary btn-sm min-h-9"
                  >
                    <Plus weight="bold" className="w-3.5 h-3.5" aria-hidden="true" />
                    <span>Add project</span>
                  </button>
                  <button
                    type="button"
                    onClick={() => addEntry("volunteering")}
                    className="btn btn-ghost btn-sm min-h-9"
                  >
                    <Plus weight="bold" className="w-3.5 h-3.5" aria-hidden="true" />
                    <span>Add work or volunteering</span>
                  </button>
                </div>
              </div>

              {draft.entries.length === 0 ? (
                <div className="rounded-md2 border border-dashed border-line-strong p-5 text-center space-y-2">
                  <p className="text-[13px] text-ink-2">
                    No projects or work entries added yet. Zero full-time jobs is completely fine.
                  </p>
                  <button
                    type="button"
                    onClick={() => addEntry("project")}
                    className="btn btn-secondary btn-sm min-h-9"
                  >
                    <Plus weight="bold" className="w-3.5 h-3.5" aria-hidden="true" />
                    <span>Add your first project</span>
                  </button>
                </div>
              ) : (
                <div className="space-y-3">
                  {draft.entries.map((en, idx) => (
                    <EntryCard
                      key={en.id}
                      item={en}
                      index={idx}
                      urlError={urlErrorsByField.get(`entry-url-${en.id}`) ?? null}
                      onChange={(patch) => updateEntry(en.id, patch)}
                      onRemove={() => removeEntry(en.id)}
                      titleRef={(el) => {
                        if (el) entryRefs.current.set(en.id, el);
                        else entryRefs.current.delete(en.id);
                      }}
                      urlRef={(el) => {
                        if (el) entryUrlRefs.current.set(en.id, el);
                        else entryUrlRefs.current.delete(en.id);
                      }}
                    />
                  ))}
                </div>
              )}
            </StepBody>
          </Tabs.Panel>

          <Tabs.Panel value="skills">
            <StepBody>
              <div className="flex flex-wrap items-center justify-between gap-2">
                <p className="text-[13px] text-ink-2 max-w-[60ch]">
                  Separate skills with commas. Duplicates are removed automatically.
                </p>
                <span className="text-[13px] font-medium text-ink tabular-nums">
                  {plural(assembled.stats.skills, "skill")} listed
                </span>
              </div>

              <div className="space-y-1">
                <label htmlFor={coreSkillsId} className="block text-[13px] font-medium text-ink-2">
                  Core technical or domain skills
                </label>
                <textarea
                  id={coreSkillsId}
                  rows={2}
                  maxLength={800}
                  value={draft.coreSkills}
                  onChange={(e) => updateDraft({ coreSkills: e.target.value })}
                  placeholder="e.g., Python, TypeScript, SQL, Data Analysis"
                  className="input font-sans resize-y"
                />
              </div>

              <div className="space-y-1">
                <label htmlFor={toolsSkillsId} className="block text-[13px] font-medium text-ink-2">
                  Frameworks and tools (optional)
                </label>
                <textarea
                  id={toolsSkillsId}
                  rows={2}
                  maxLength={800}
                  value={draft.toolsSkills}
                  onChange={(e) => updateDraft({ toolsSkills: e.target.value })}
                  placeholder="e.g., FastAPI, React, PostgreSQL, Git"
                  className="input font-sans resize-y"
                />
              </div>

              <div className="space-y-1">
                <label htmlFor={languagesId} className="block text-[13px] font-medium text-ink-2">
                  Spoken languages (optional)
                </label>
                <input
                  id={languagesId}
                  type="text"
                  maxLength={300}
                  value={draft.languages}
                  aria-describedby={languagesHintId}
                  onChange={(e) => updateDraft({ languages: e.target.value })}
                  placeholder="e.g., English (Fluent), Arabic (Native)"
                  className="input"
                />
                <p id={languagesHintId} className="text-[12px] text-ink-3">
                  {draft.preset === "eu_uk_mena"
                    ? "Recommended for EU / UK / MENA roles. Saved under a Languages section."
                    : "Optional. Only included when filled in."}
                </p>
              </div>
            </StepBody>
          </Tabs.Panel>

          <Tabs.Panel value="review">
            <StepBody>
              <div className="grid grid-cols-2 sm:grid-cols-4 gap-2.5">
                <div className="rounded-md2 border border-line bg-inset p-3">
                  <p className="text-[12px] text-ink-3">Sections</p>
                  <p className="text-[18px] font-semibold text-ink tabular-nums">
                    {formatInt(assembled.stats.sections)}
                  </p>
                </div>
                <div className="rounded-md2 border border-line bg-inset p-3">
                  <p className="text-[12px] text-ink-3">Entries</p>
                  <p className="text-[18px] font-semibold text-ink tabular-nums">
                    {formatInt(assembled.stats.entries)}
                  </p>
                </div>
                <div className="rounded-md2 border border-line bg-inset p-3">
                  <p className="text-[12px] text-ink-3">Bullets</p>
                  <p className="text-[18px] font-semibold text-ink tabular-nums">
                    {formatInt(assembled.stats.bullets)}
                  </p>
                </div>
                <div className="rounded-md2 border border-line bg-inset p-3">
                  <p className="text-[12px] text-ink-3">Length</p>
                  <p className="text-[18px] font-semibold text-ink tabular-nums">
                    {formatInt(assembled.stats.chars)} / {formatInt(maxResumeChars)}
                  </p>
                </div>
              </div>

              {validation.issues.length > 0 && (
                <div className="space-y-2 rounded-md2 border border-danger/25 bg-danger-tint p-3.5">
                  <p className="text-[13px] font-semibold text-danger">
                    Fix {plural(validation.issues.length, "item")} before saving
                  </p>
                  <ul className="space-y-1.5">
                    {validation.issues.map((issue) => (
                      <li
                        key={`${issue.step}-${issue.field}`}
                        className="flex flex-wrap items-center justify-between gap-2 text-[13px] text-ink"
                      >
                        <span>{issue.message}</span>
                        <button
                          type="button"
                          onClick={() => jumpToIssue(issue)}
                          className="btn btn-secondary btn-sm min-h-9 shrink-0"
                        >
                          Fix
                        </button>
                      </li>
                    ))}
                  </ul>
                </div>
              )}

              {assembled.proseHits.length > 0 ? (
                <p role="status" className="text-[13px] text-warn leading-relaxed">
                  Plain-phrasing tip: consider replacing {assembled.proseHits.join(", ")}. You can still edit after saving.
                </p>
              ) : (
                <p className="inline-flex items-center gap-1.5 text-[13px] text-ok">
                  <Check weight="bold" className="w-4 h-4 shrink-0" aria-hidden="true" />
                  <span>Plain phrasing clean: zero banned terms or em dashes.</span>
                </p>
              )}

              {confirmOverwrite && (
                <div
                  role="status"
                  className="rounded-md2 border border-warn/30 bg-warn-tint p-3.5 flex flex-wrap items-center justify-between gap-2.5"
                >
                  <p className="text-[13px] text-ink max-w-[52ch]">
                    Replace your current Step 1 resume with this draft?
                  </p>
                  <div className="flex items-center gap-2 shrink-0">
                    <button
                      type="button"
                      onClick={() => setConfirmOverwrite(false)}
                      className="btn btn-secondary btn-sm min-h-9"
                    >
                      Cancel
                    </button>
                    <button
                      type="button"
                      onClick={() => handleSave(true)}
                      className="btn btn-primary btn-sm min-h-9"
                    >
                      Replace resume
                    </button>
                  </div>
                </div>
              )}

              <div className="space-y-1.5">
                <div className="flex flex-wrap items-center justify-between gap-2">
                  <h3 className="text-[13px] font-semibold text-ink">Markdown preview</h3>
                  <div className="flex items-center gap-2">
                    <button
                      type="button"
                      disabled={!assembled.markdown}
                      onClick={() => void handleCopyMarkdown()}
                      className="btn btn-secondary btn-sm min-h-9"
                    >
                      {copied ? (
                        <Check weight="bold" className="w-3.5 h-3.5 text-ok" aria-hidden="true" />
                      ) : (
                        <Copy weight="bold" className="w-3.5 h-3.5" aria-hidden="true" />
                      )}
                      <span>{copied ? "Copied" : "Copy Markdown"}</span>
                    </button>
                    <span role="status" aria-live="polite" className="sr-only">
                      {copied ? "Markdown copied to clipboard." : ""}
                    </span>
                    <button
                      type="button"
                      disabled={!assembled.markdown}
                      onClick={handleDownloadMarkdown}
                      className="btn btn-secondary btn-sm min-h-9"
                    >
                      <DownloadSimple weight="bold" className="w-3.5 h-3.5" aria-hidden="true" />
                      <span>Download .md</span>
                    </button>
                  </div>
                </div>
                <pre className="rounded-md2 border border-line bg-inset p-3.5 text-[13px] leading-relaxed font-mono text-ink whitespace-pre-wrap break-words max-h-[18rem] overflow-y-auto overflow-x-auto">
                  {assembled.markdown || "Fill in your contact details, education, or projects to see a live preview."}
                </pre>
              </div>
            </StepBody>
          </Tabs.Panel>
        </div>
      </Tabs.Root>

      {/* Footer nav */}
      <div className="px-4 sm:px-5 py-3 border-t border-line bg-surface flex flex-wrap items-center justify-between gap-2 shrink-0">
        <button
          type="button"
          onClick={() => {
            if (isFirstStep) onClose();
            else setStep(STEPS[currentStepIndex - 1].id);
          }}
          className="btn btn-secondary min-h-10"
        >
          <ArrowLeft weight="bold" className="w-3.5 h-3.5" aria-hidden="true" />
          <span>{isFirstStep ? "Cancel" : "Back"}</span>
        </button>

        <div className="flex items-center gap-2">
          {!isLastStep ? (
            <button
              type="button"
              onClick={() => setStep(STEPS[currentStepIndex + 1].id)}
              className="btn btn-primary min-h-10"
            >
              <span>Next: {STEPS[currentStepIndex + 1].shortLabel}</span>
              <ArrowRight weight="bold" className="w-3.5 h-3.5" aria-hidden="true" />
            </button>
          ) : (
            <button
              type="button"
              onClick={() => handleSave(false)}
              className="btn btn-primary min-h-10"
            >
              <Check weight="bold" className="w-4 h-4" aria-hidden="true" />
              <span>Use as my Step 1 resume</span>
            </button>
          )}
        </div>
      </div>
    </CantoDialog>
  );
};

export default ZeroToOneBuilder;
