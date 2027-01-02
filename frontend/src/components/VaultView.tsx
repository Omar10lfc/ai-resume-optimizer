import { lazy, Suspense, useEffect, useId, useRef, useState, type FC, type FormEvent, type RefObject } from "react";
import { Collapsible } from "@base-ui/react/collapsible";
import { Tabs } from "@base-ui/react/tabs";
import { CaretRight, MagnifyingGlass, NotePencil, Plus, Trash, X } from "@phosphor-icons/react";
import { createVaultItem, deleteVaultItem, fetchVaultItems, updateVaultItem } from "../api";
import {
  MAX_EVIDENCE_URL_LEN,
  MAX_PROJECT_TAG_LEN,
  applyReminderActivity,
  epochToIsoDate,
  formatUtcDateLabel,
  groupItemsByQuarterMonth,
  isoDateToEpoch,
  readCareerLogReminder,
  todayIsoDate,
  validateEvidenceUrl,
  writeCareerLogReminder,
} from "../lib/bragTimeline";
import { formatInt, formatTimestamp, isValidTimestamp, plural } from "../lib/format";
import { dedupeSkillsList } from "../lib/gaps";
import type { InsightsRange, ProofItem, ResumeProfile, StoryLens } from "../types";
import { InlineAlert } from "./InlineAlert";
import { CantoCollapsiblePanel, CantoDialog } from "./ui/CantoPrimitives";

const LinkedInPositioningModal = lazy(() => import("./LinkedInPositioningModal"));
const TrackFitModal = lazy(() => import("./TrackFitModal"));
const ReviewPacketModal = lazy(() => import("./ReviewPacketModal"));
const CaseStudyExportModal = lazy(() => import("./CaseStudyExportModal"));
const PromoteToProfileModal = lazy(() =>
  import("./MasterProfilesPanel").then((m) => ({ default: m.PromoteToProfileModal })),
);

export interface VaultViewProps {
  initialDraftSkill?: string | null;
  onClearInitialDraftSkill?: () => void;
  onVaultChanged?: () => void;
  baseResumeText?: string;
  initialReviewPacketRange?: InsightsRange | null;
  onClearInitialReviewPacketRange?: () => void;
  onProfilesChanged?: (updated?: ResumeProfile) => void;
  onOpenGrowthDiff?: (profileId: number, profile?: ResumeProfile) => void;
}

interface StoryPayload {
  title: string;
  story: string;
  skills: string[];
  story_lens: StoryLens;
  happened_at?: number | null;
  project_tag?: string;
  evidence_url?: string;
}

interface VaultStoryFormProps {
  mode: "create" | "edit";
  initialTitle?: string;
  initialStory?: string;
  initialSkillsText?: string;
  initialStoryLens?: StoryLens;
  initialHappenedAt?: number | null;
  initialProjectTag?: string;
  initialEvidenceUrl?: string;
  draftSkillBadge?: string;
  titleInputRef?: RefObject<HTMLInputElement | null>;
  onDirtyChange?: (dirty: boolean) => void;
  onCancel: () => void;
  onSubmit: (payload: StoryPayload) => Promise<void>;
}

type PendingFocus =
  | { kind: "create-title" | "add-trigger" | "first-trigger" | "edit-title" }
  | { kind: "edit-trigger" | "arm-cancel" | "delete-trigger"; id: number };

const TITLE_MAX = 120;
const STORY_MAX = 4000;
const SKILL_TAG_MAX = 20;

type LensFilter = "all" | Exclude<StoryLens, "">;

const LENS_FILTER_TABS: ReadonlyArray<{ id: LensFilter; label: string }> = [
  { id: "all", label: "All lenses" },
  { id: "brag", label: "Career log" },
  { id: "success", label: "Success" },
  { id: "failure", label: "Failure" },
  { id: "leadership", label: "Leadership" },
];

const STORY_LENS_OPTIONS: ReadonlyArray<{ id: StoryLens; label: string }> = [
  { id: "", label: "General" },
  { id: "brag", label: "Career log" },
  { id: "success", label: "Success" },
  { id: "failure", label: "Failure" },
  { id: "leadership", label: "Leadership" },
];

type VaultDisplayMode = "cards" | "timeline";

const STORY_LENS_LABELS: Record<Exclude<StoryLens, "">, string> = {
  success: "Success",
  failure: "Failure",
  leadership: "Leadership",
  brag: "Career log",
};

const STORY_PROMPTS: ReadonlyArray<{ key: string; label: string; placeholder: string }> = [
  { key: "goal", label: "Goal", placeholder: "What problem or target mattered most?" },
  { key: "collaborators", label: "Collaborators", placeholder: "Who did you work with across teams?" },
  { key: "technical", label: "Technical work", placeholder: "What did you build, test, or change?" },
  { key: "hurdles", label: "Main hurdles", placeholder: "Up to 3 real obstacles you hit" },
  { key: "disagreements", label: "Disagreements", placeholder: "Any pushback and how you resolved it" },
  { key: "decisions", label: "Decisions", placeholder: "Key calls you owned and why" },
  { key: "tradeoffs", label: "Trade-offs", placeholder: "What you chose to skip or defer" },
  { key: "outcome", label: "Outcome", placeholder: "Real metric, result, or team impact" },
];

function parsePromptLinesFromStory(story: string): { lead: string; values: Record<string, string> } {
  const byLabel = new Map<string, string>();
  for (const prompt of STORY_PROMPTS) {
    byLabel.set(prompt.label.toLowerCase(), prompt.key);
  }
  const values: Record<string, string> = {};
  const leadLines: string[] = [];
  for (const rawLine of (story || "").split(/\r?\n/)) {
    const match = /^\s*([^:]{2,24}):\s*(.+)$/.exec(rawLine);
    const key = match ? byLabel.get(match[1].trim().toLowerCase()) : undefined;
    if (key && match) {
      values[key] = match[2].trim();
    } else {
      leadLines.push(rawLine);
    }
  }
  return { lead: leadLines.join("\n").trim(), values };
}

function composeStoryFromPrompts(lead: string, values: Record<string, string>): string {
  const promptLines = STORY_PROMPTS.map((prompt) => {
    const val = (values[prompt.key] ?? "").trim();
    return val ? `${prompt.label}: ${val}` : "";
  }).filter(Boolean);
  if (promptLines.length === 0) return lead.trim().slice(0, STORY_MAX);
  const parts = lead.trim() ? [lead.trim(), ...promptLines] : promptLines;
  return parts.join("\n").slice(0, STORY_MAX);
}

function collectVaultSkills(items: ReadonlyArray<ProofItem>, existing: ReadonlyArray<string> = []): string[] {
  const byKey = new Map<string, string>();
  const candidates = [
    ...existing.map((raw) => raw.trim().slice(0, TITLE_MAX)),
    ...items.flatMap((item) => dedupeSkillsList(item.skills)),
  ];
  for (const skill of candidates) {
    if (!skill) continue;
    const key = skill.toLowerCase();
    if (!byKey.has(key)) byKey.set(key, skill);
  }
  return [...byKey.values()].sort((a, b) => a.localeCompare(b, undefined, { sensitivity: "base" }));
}

function SkillFilterButton({
  label,
  selected,
  compact = false,
  onClick,
}: {
  label: string;
  selected: boolean;
  compact?: boolean;
  onClick: () => void;
}) {
  return (
    <button
      type="button"
      aria-pressed={selected}
      onClick={onClick}
      className={`min-h-9 ${compact ? "px-2.5" : "px-3"} py-1 rounded-full border text-[13px] transition-none cursor-pointer ${
        selected
          ? "bg-accent-tint border-accent/35 text-accent font-semibold"
          : "bg-raised border-line text-ink-2 [@media(hover:hover)_and_(pointer:fine)]:hover:text-ink [@media(hover:hover)_and_(pointer:fine)]:hover:bg-raised-hover"
      }`}
    >
      {label}
    </button>
  );
}

const VaultStoryForm: FC<VaultStoryFormProps> = ({
  mode,
  initialTitle = "",
  initialStory = "",
  initialSkillsText = "",
  initialStoryLens = "",
  initialHappenedAt = null,
  initialProjectTag = "",
  initialEvidenceUrl = "",
  draftSkillBadge = "",
  titleInputRef,
  onDirtyChange,
  onCancel,
  onSubmit,
}) => {
  const baseId = useId();
  const titleId = `${baseId}-title`;
  const storyId = `${baseId}-story`;
  const skillsId = `${baseId}-skills`;
  const dateId = `${baseId}-date`;
  const tagId = `${baseId}-project-tag`;
  const urlId = `${baseId}-evidence-url`;
  const initialDateStr = epochToIsoDate(initialHappenedAt);
  const fallbackTitleRef = useRef<HTMLInputElement>(null);
  const titleRef = titleInputRef ?? fallbackTitleRef;
  const storyRef = useRef<HTMLTextAreaElement>(null);
  const urlRef = useRef<HTMLInputElement>(null);

  const [title, setTitle] = useState(initialTitle);
  const [story, setStory] = useState(initialStory);
  const [skillsText, setSkillsText] = useState(initialSkillsText);
  const [storyLens, setStoryLens] = useState<StoryLens>(initialStoryLens);
  const [happenedDate, setHappenedDate] = useState(initialDateStr);
  const [projectTag, setProjectTag] = useState(initialProjectTag);
  const [evidenceUrl, setEvidenceUrl] = useState(initialEvidenceUrl);
  const [promptsOpen, setPromptsOpen] = useState(false);
  const [promptDrafts, setPromptDrafts] = useState<Record<string, string>>(
    () => parsePromptLinesFromStory(initialStory).values,
  );
  const [saving, setSaving] = useState(false);
  const [error, setError] = useState<string | null>(null);
  const [invalidField, setInvalidField] = useState<"title" | "story" | "evidence_url" | null>(null);

  const rawSkillEntries = skillsText.split(",").map((entry) => entry.trim()).filter(Boolean);
  const uniqueSkillCount = new Set(rawSkillEntries.map((s) => s.slice(0, TITLE_MAX).toLowerCase())).size;
  const parsedSkills = dedupeSkillsList(rawSkillEntries);
  const filledPromptCount = STORY_PROMPTS.filter((p) => Boolean((promptDrafts[p.key] ?? "").trim())).length;
  const isDirty = Boolean(
    title !== initialTitle ||
      story !== initialStory ||
      skillsText !== initialSkillsText ||
      storyLens !== initialStoryLens ||
      happenedDate !== initialDateStr ||
      projectTag !== initialProjectTag ||
      evidenceUrl !== initialEvidenceUrl ||
      filledPromptCount > 0,
  );

  useEffect(() => {
    onDirtyChange?.(isDirty);
  }, [isDirty, onDirtyChange]);

  const clearFieldError = (field: "title" | "story" | "evidence_url") => {
    if (invalidField === field) {
      setInvalidField(null);
      setError(null);
    }
  };

  const handleOpenChangePrompts = (nextOpen: boolean) => {
    setPromptsOpen(nextOpen);
    if (nextOpen) {
      setPromptDrafts((prev) => {
        const parsed = parsePromptLinesFromStory(story).values;
        return Object.keys(parsed).length > 0 ? { ...prev, ...parsed } : prev;
      });
    }
  };

  const handleApplyPrompts = () => {
    const { lead } = parsePromptLinesFromStory(story);
    const composed = composeStoryFromPrompts(lead, promptDrafts);
    if (!composed) return;
    setStory(composed);
    clearFieldError("story");
  };

  const handleSubmit = async (e: FormEvent<HTMLFormElement>) => {
    e.preventDefault();
    if (saving) return;

    const cleanTitle = title.trim().slice(0, TITLE_MAX);
    const cleanStory = story.trim().slice(0, STORY_MAX);
    if (!cleanTitle) {
      setError("Add a short title before saving.");
      setInvalidField("title");
      titleRef.current?.focus();
      return;
    }
    if (!cleanStory) {
      setError("Add your story details before saving.");
      setInvalidField("story");
      storyRef.current?.focus();
      return;
    }
    const urlCheck = validateEvidenceUrl(evidenceUrl);
    if (!urlCheck.ok) {
      setError(urlCheck.error);
      setInvalidField("evidence_url");
      urlRef.current?.focus();
      return;
    }

    setError(null);
    setInvalidField(null);
    setSaving(true);
    try {
      await onSubmit({
        title: cleanTitle,
        story: cleanStory,
        skills: parsedSkills,
        story_lens: storyLens,
        happened_at: happenedDate ? isoDateToEpoch(happenedDate) : null,
        project_tag: projectTag.trim().slice(0, MAX_PROJECT_TAG_LEN),
        evidence_url: urlCheck.url,
      });
    } catch (err) {
      setError(err instanceof Error ? err.message : "Could not save this story.");
      setSaving(false);
    }
  };

  const heading = mode === "edit"
    ? "Edit story"
    : draftSkillBadge ? `Add proof for ${draftSkillBadge}` : "Add a real story";

  return (
    <form onSubmit={(e) => void handleSubmit(e)} noValidate className="space-y-4">
      <div className="flex flex-wrap items-center justify-between gap-2">
        <h2 className="font-serif text-[18px] font-semibold text-ink">{heading}</h2>
        {mode === "create" && draftSkillBadge && (
          <span className="px-2.5 py-0.5 rounded-sm2 bg-accent-tint border border-accent/25 text-[13px] font-medium text-accent">
            Pre-tagged: {draftSkillBadge}
          </span>
        )}
      </div>

      <div className="space-y-1.5">
        <div className="flex items-baseline justify-between gap-2">
          <label htmlFor={titleId} className="field-label mb-0">Title</label>
          <span id={`${baseId}-title-count`} className="text-[13px] text-ink-3 tabular-nums">
            {formatInt(title.length)} / {formatInt(TITLE_MAX)}
          </span>
        </div>
        <input
          ref={titleRef}
          id={titleId}
          name="title"
          type="text"
          required
          maxLength={TITLE_MAX}
          disabled={saving}
          value={title}
          onChange={(e) => {
            setTitle(e.target.value);
            clearFieldError("title");
          }}
          placeholder="e.g., Cut API p95 latency by 42% with Redis"
          aria-describedby={invalidField === "title" && error ? `${baseId}-title-count ${baseId}-error` : `${baseId}-title-count`}
          aria-invalid={invalidField === "title" || undefined}
          className="input"
        />
      </div>

      <div className="space-y-1.5">
        <div className="flex items-baseline justify-between gap-2">
          <label htmlFor={storyId} className="field-label mb-0">
            Story (what you built and measured)
          </label>
          <span id={`${baseId}-story-count`} className="text-[13px] text-ink-3 tabular-nums">
            {formatInt(story.length)} / {formatInt(STORY_MAX)}
          </span>
        </div>
        <textarea
          ref={storyRef}
          id={storyId}
          name="story"
          required
          maxLength={STORY_MAX}
          rows={4}
          disabled={saving}
          value={story}
          onChange={(e) => {
            setStory(e.target.value);
            clearFieldError("story");
          }}
          placeholder="Describe the context, what you built or changed, and any real metrics or outcomes."
          aria-describedby={invalidField === "story" && error ? `${baseId}-story-count ${baseId}-error` : `${baseId}-story-count`}
          aria-invalid={invalidField === "story" || undefined}
          className="input leading-relaxed"
        />
      </div>

      <div className="space-y-2">
        <span className="field-label mb-0 block">Story focus (optional, for interviews)</span>
        <div role="group" aria-label="Story focus" className="flex flex-wrap items-center gap-1.5">
          {STORY_LENS_OPTIONS.map((opt) => (
            <SkillFilterButton
              key={opt.id || "general"}
              label={opt.label}
              selected={storyLens === opt.id}
              compact
              onClick={() => setStoryLens(opt.id)}
            />
          ))}
        </div>
      </div>

      <Collapsible.Root
        open={promptsOpen}
        onOpenChange={handleOpenChangePrompts}
        className="rounded-md2 border border-line bg-inset px-3 py-2"
      >
        <Collapsible.Trigger className="group w-full flex items-center justify-between gap-2 min-h-9 text-left text-[13px] font-medium text-ink cursor-pointer">
          <span className="inline-flex items-center gap-1.5">
            <CaretRight
              weight="bold"
              aria-hidden="true"
              className="w-3.5 h-3.5 text-ink-3 transition-transform duration-[180ms] ease-[var(--ease-out)] motion-reduce:transition-none group-aria-expanded:rotate-90"
            />
            <span>Deepen for interviews (8 prompts)</span>
          </span>
          <span className="text-ink-3 tabular-nums">
            {filledPromptCount > 0 ? `${filledPromptCount}/8 filled` : promptsOpen ? "Hide" : "Optional"}
          </span>
        </Collapsible.Trigger>
        <CantoCollapsiblePanel id={`${baseId}-prompts`}>
          <div className="space-y-3 pt-2.5 mt-2 border-t border-line pb-1">
            <p className="text-[13px] text-ink-2 leading-relaxed">
              Unpack one deep project once so it answers behavioural questions across different roles.
            </p>
            <div className="grid grid-cols-1 sm:grid-cols-2 gap-3">
              {STORY_PROMPTS.map((prompt) => (
                <div key={prompt.key} className="space-y-1">
                  <label htmlFor={`${baseId}-prompt-${prompt.key}`} className="text-[13px] font-medium text-ink-2">
                    {prompt.label}
                  </label>
                  <input
                    id={`${baseId}-prompt-${prompt.key}`}
                    type="text"
                    disabled={saving}
                    value={promptDrafts[prompt.key] ?? ""}
                    onChange={(e) => {
                      const val = e.target.value;
                      setPromptDrafts((prev) => ({ ...prev, [prompt.key]: val }));
                    }}
                    placeholder={prompt.placeholder}
                    className="input"
                  />
                </div>
              ))}
            </div>
            <div className="flex flex-wrap items-center gap-2">
              <button
                type="button"
                disabled={saving || filledPromptCount === 0}
                onClick={handleApplyPrompts}
                className="btn btn-secondary btn-sm min-h-9"
              >
                Apply prompts to story
              </button>
              <span className="text-[13px] text-ink-3">
                Updates the story text above (keeps any leading notes).
              </span>
            </div>
          </div>
        </CantoCollapsiblePanel>
      </Collapsible.Root>

      <div className="grid grid-cols-1 sm:grid-cols-3 gap-3">
        <div className="space-y-1">
          <label htmlFor={dateId} className="field-label mb-0">Date (optional)</label>
          <input
            id={dateId}
            type="date"
            disabled={saving}
            value={happenedDate}
            onChange={(e) => setHappenedDate(e.target.value)}
            className="input tabular-nums"
          />
        </div>
        <div className="space-y-1">
          <label htmlFor={tagId} className="field-label mb-0">Project tag (optional)</label>
          <input
            id={tagId}
            type="text"
            maxLength={MAX_PROJECT_TAG_LEN}
            disabled={saving}
            value={projectTag}
            onChange={(e) => setProjectTag(e.target.value)}
            placeholder="e.g., Checkout API"
            className="input"
          />
        </div>
        <div className="space-y-1">
          <label htmlFor={urlId} className="field-label mb-0">Evidence link (HTTPS)</label>
          <input
            ref={urlRef}
            id={urlId}
            type="url"
            maxLength={MAX_EVIDENCE_URL_LEN}
            disabled={saving}
            value={evidenceUrl}
            aria-invalid={invalidField === "evidence_url" || undefined}
            aria-describedby={invalidField === "evidence_url" && error ? `${baseId}-error` : undefined}
            onChange={(e) => {
              setEvidenceUrl(e.target.value);
              clearFieldError("evidence_url");
            }}
            placeholder="https://github.com/..."
            className="input"
          />
        </div>
      </div>

      <div className="space-y-1.5">
        <div className="flex items-baseline justify-between gap-2">
          <label htmlFor={skillsId} className="field-label mb-0">
            Skills and tools (comma-separated)
          </label>
          <span className="text-[13px] text-ink-3 tabular-nums">
            {formatInt(parsedSkills.length)} / {SKILL_TAG_MAX} tags
          </span>
        </div>
        <input
          id={skillsId}
          name="skills"
          type="text"
          disabled={saving}
          value={skillsText}
          onChange={(e) => setSkillsText(e.target.value)}
          placeholder="e.g., Kubernetes, Docker, PostgreSQL"
          aria-describedby={`${baseId}-skills-help`}
          className="input"
        />
        <p id={`${baseId}-skills-help`} className={`text-[13px] ${uniqueSkillCount > SKILL_TAG_MAX ? "text-warn" : "text-ink-3"}`}>
          {uniqueSkillCount > SKILL_TAG_MAX
            ? "Only the first 20 unique tags will be saved."
            : "Separate skills with commas."}
        </p>
        {parsedSkills.length > 0 && (
          <ul aria-label="Parsed skill tags" className="flex flex-wrap items-center gap-1.5 pt-1">
            {parsedSkills.map((skill) => (
              <li key={skill} className="px-2 py-0.5 rounded-sm2 bg-inset border border-line text-[13px] text-ink-2 [overflow-wrap:anywhere]">
                {skill}
              </li>
            ))}
          </ul>
        )}
      </div>

      {error && <InlineAlert id={`${baseId}-error`} message={error} />}

      <div className="flex flex-wrap items-center gap-2 pt-1">
        <button type="submit" disabled={saving} className="btn btn-primary min-h-9">
          {saving ? "Saving..." : mode === "edit" ? "Save changes" : "Save story"}
        </button>
        <button type="button" disabled={saving} onClick={onCancel} className="btn btn-secondary min-h-9">
          Cancel
        </button>
      </div>
    </form>
  );
};

/**
 * Proof Vault workspace. Stores searchable candidate stories and outcomes
 * matched against role gaps during Craft reviews.
 */
export const VaultView: FC<VaultViewProps> = ({
  initialDraftSkill,
  onClearInitialDraftSkill,
  onVaultChanged,
  baseResumeText = "",
  initialReviewPacketRange = null,
  onClearInitialReviewPacketRange,
  onProfilesChanged,
  onOpenGrowthDiff,
}) => {
  const searchId = useId();
  const normalizedDraftSkill = (initialDraftSkill ?? "").trim().slice(0, TITLE_MAX);

  const [prevDraftSkill, setPrevDraftSkill] = useState(normalizedDraftSkill);
  const [composerOpen, setComposerOpen] = useState(Boolean(normalizedDraftSkill));
  const [composerDirty, setComposerDirty] = useState(false);
  const [draftNotice, setDraftNotice] = useState("");
  const [draftSeedSkill, setDraftSeedSkill] = useState(normalizedDraftSkill);
  const [composerKeySeed, setComposerKeySeed] = useState(0);
  const [editingId, setEditingId] = useState<number | null>(null);
  const [trackFitOpen, setTrackFitOpen] = useState(false);
  const [reviewPacketOpen, setReviewPacketOpen] = useState(Boolean(initialReviewPacketRange));
  const [reviewPacketRange, setReviewPacketRange] = useState<InsightsRange | null>(
    initialReviewPacketRange,
  );
  const [prevReviewPacketRange, setPrevReviewPacketRange] = useState<InsightsRange | null>(
    initialReviewPacketRange,
  );
  if (initialReviewPacketRange !== prevReviewPacketRange) {
    setPrevReviewPacketRange(initialReviewPacketRange);
    if (initialReviewPacketRange) {
      setReviewPacketRange(initialReviewPacketRange);
      setReviewPacketOpen(true);
    }
  }
  const [linkedInOpen, setLinkedInOpen] = useState(false);
  const [caseStudyOpen, setCaseStudyOpen] = useState(false);
  const [promoteItem, setPromoteItem] = useState<ProofItem | null>(null);
  const [linkedInPrefill, setLinkedInPrefill] = useState<{ targetRole: string; targetJd: string }>({
    targetRole: "",
    targetJd: "",
  });

  const [searchInput, setSearchInput] = useState("");
  const [debouncedQuery, setDebouncedQuery] = useState("");
  const [selectedSkill, setSelectedSkill] = useState<string | null>(null);
  const [selectedLens, setSelectedLens] = useState<LensFilter>("all");
  const [displayMode, setDisplayMode] = useState<VaultDisplayMode>("cards");
  const [hasFiltered, setHasFiltered] = useState(false);
  const [reloadTick, setReloadTick] = useState(0);

  const [quickTitle, setQuickTitle] = useState("");
  const [quickImpact, setQuickImpact] = useState("");
  const [quickTag, setQuickTag] = useState("");
  const [quickDate, setQuickDate] = useState(() => todayIsoDate());
  const [quickUrl, setQuickUrl] = useState("");
  const [quickSaving, setQuickSaving] = useState(false);
  const [quickError, setQuickError] = useState<string | null>(null);
  const [quickInvalidField, setQuickInvalidField] = useState<"title" | "evidence_url" | null>(null);
  const [quickStatus, setQuickStatus] = useState<string | null>(null);

  const quickTitleId = `${searchId}-quick-title`;
  const quickImpactId = `${searchId}-quick-impact`;
  const quickTagId = `${searchId}-quick-tag`;
  const quickDateId = `${searchId}-quick-date`;
  const quickUrlId = `${searchId}-quick-url`;
  const quickErrorId = `${searchId}-quick-error`;

  const [armedDeleteId, setArmedDeleteId] = useState<number | null>(null);
  const [deletingIds, setDeletingIds] = useState<ReadonlySet<number>>(() => new Set());
  const [rowErrors, setRowErrors] = useState<Record<number, string>>({});

  const [listState, setListState] = useState<{
    key: string | null;
    items: ProofItem[];
    allItems: ProofItem[];
    allSkills: string[];
    isFiltered: boolean;
    error: string | null;
    initialIds: ReadonlySet<number> | null;
  }>({
    key: null,
    items: [],
    allItems: [],
    allSkills: [],
    isFiltered: false,
    error: null,
    initialIds: null,
  });

  if (normalizedDraftSkill !== prevDraftSkill) {
    setPrevDraftSkill(normalizedDraftSkill);
    if (normalizedDraftSkill) {
      setDraftSeedSkill(normalizedDraftSkill);
      setComposerKeySeed((n) => n + 1);
      setComposerOpen(true);
      setEditingId(null);
      setArmedDeleteId(null);
    }
  }

  const requestKey = `${debouncedQuery}\u0000${selectedSkill ?? ""}\u0000${reloadTick}`;
  const unmountedRef = useRef(false);
  const isCreatingRef = useRef(false);
  const addTriggerRef = useRef<HTMLButtonElement>(null);
  const addFirstTriggerRef = useRef<HTMLButtonElement>(null);
  const createTitleRef = useRef<HTMLInputElement>(null);
  const editTitleRef = useRef<HTMLInputElement>(null);
  const quickTitleRef = useRef<HTMLInputElement>(null);
  const quickUrlRef = useRef<HTMLInputElement>(null);
  const editTriggerRefs = useRef(new Map<number, HTMLButtonElement>());
  const deleteTriggerRefs = useRef(new Map<number, HTMLButtonElement>());
  const armCancelRefs = useRef(new Map<number, HTMLButtonElement>());
  const createOriginRef = useRef<"add" | "first">("add");
  const pendingFocusRef = useRef<PendingFocus | null>(null);

  useEffect(() => {
    unmountedRef.current = false;
    return () => {
      unmountedRef.current = true;
    };
  }, []);

  useEffect(() => {
    const pending = pendingFocusRef.current;
    if (!pending) return;
    pendingFocusRef.current = null;
    let target: HTMLElement | null = null;
    if (pending.kind === "create-title") target = createTitleRef.current;
    else if (pending.kind === "add-trigger") target = addTriggerRef.current;
    else if (pending.kind === "first-trigger") {
      target = (addFirstTriggerRef.current?.isConnected ? addFirstTriggerRef.current : null)
        ?? addTriggerRef.current;
    } else if (pending.kind === "edit-title") target = editTitleRef.current;
    else if (pending.kind === "edit-trigger") target = editTriggerRefs.current.get(pending.id) ?? null;
    else if (pending.kind === "arm-cancel") target = armCancelRefs.current.get(pending.id) ?? null;
    else if (pending.kind === "delete-trigger") target = deleteTriggerRefs.current.get(pending.id) ?? null;
    target?.focus();
  });

  useEffect(() => {
    const trimmed = searchInput.trim();
    const timer = window.setTimeout(() => {
      setDebouncedQuery((prev) => (prev === trimmed ? prev : trimmed));
    }, 200);
    return () => window.clearTimeout(timer);
  }, [searchInput]);

  useEffect(() => {
    let cancelled = false;
    void (async () => {
      try {
        const items = await fetchVaultItems({
          q: debouncedQuery || undefined,
          skill: selectedSkill ?? undefined,
        });
        if (cancelled) return;
        const isUnfiltered = !debouncedQuery && selectedSkill === null;
        setListState((prev) => ({
          key: requestKey,
          items,
          allItems: isUnfiltered
            ? items
            : [
                ...items,
                ...prev.allItems.filter((existing) => !items.some((it) => it.id === existing.id)),
              ],
          allSkills: isUnfiltered ? collectVaultSkills(items) : collectVaultSkills(items, prev.allSkills),
          isFiltered: !isUnfiltered,
          error: null,
          initialIds:
            prev.initialIds !== null
              ? prev.initialIds
              : isUnfiltered && items.length > 0
                ? new Set(items.slice(0, 5).map((item) => item.id))
                : null,
        }));
      } catch (err) {
        if (cancelled) return;
        const msg = err instanceof Error ? err.message : "Could not load your Proof Vault.";
        const filterActive = Boolean(debouncedQuery || selectedSkill !== null);
        setListState((prev) => ({
          ...prev,
          key: requestKey,
          items: prev.key !== null && prev.key !== requestKey ? [] : prev.items,
          isFiltered: filterActive,
          error: msg,
        }));
      }
    })();
    return () => {
      cancelled = true;
    };
  }, [requestKey, debouncedQuery, selectedSkill]);

  const isLoading = listState.key !== requestKey;
  const isInitialLoad = listState.key === null;
  const visibleItems =
    selectedLens === "all"
      ? listState.items
      : listState.items.filter((item) => item.story_lens === selectedLens);
  const hasActiveFilter =
    listState.isFiltered ||
    Boolean(debouncedQuery || selectedSkill !== null || selectedLens !== "all");

  const clearInitialDraft = () => {
    setDraftSeedSkill("");
    onClearInitialDraftSkill?.();
  };

  const openBlankComposer = (origin: "add" | "first") => {
    createOriginRef.current = origin;
    pendingFocusRef.current = { kind: "create-title" };
    setDraftSeedSkill("");
    setComposerKeySeed((n) => n + 1);
    setComposerOpen(true);
    setEditingId(null);
    setArmedDeleteId(null);
  };

  const closeCreateComposer = () => {
    pendingFocusRef.current = { kind: createOriginRef.current === "first" ? "first-trigger" : "add-trigger" };
    setComposerOpen(false);
    setComposerDirty(false);
    setDraftNotice("");
    clearInitialDraft();
  };

  const clearSearch = () => {
    setHasFiltered(true);
    setSearchInput("");
    setDebouncedQuery("");
  };

  const clearFilters = () => {
    clearSearch();
    setSelectedSkill(null);
    setSelectedLens("all");
    setArmedDeleteId(null);
  };

  const selectSkillFilter = (skill: string | null) => {
    setHasFiltered(true);
    setSelectedSkill(skill);
    setArmedDeleteId(null);
  };

  const handleQuickLogSubmit = async (e: FormEvent<HTMLFormElement>) => {
    e.preventDefault();
    if (quickSaving) return;
    setQuickError(null);
    setQuickInvalidField(null);
    setQuickStatus(null);
    const cleanTitle = quickTitle.trim().slice(0, TITLE_MAX);
    if (!cleanTitle) {
      setQuickError("Add one line describing what you shipped or improved.");
      setQuickInvalidField("title");
      quickTitleRef.current?.focus();
      return;
    }
    const urlCheck = validateEvidenceUrl(quickUrl);
    if (!urlCheck.ok) {
      setQuickError(urlCheck.error);
      setQuickInvalidField("evidence_url");
      quickUrlRef.current?.focus();
      return;
    }
    const cleanImpact = quickImpact.trim().slice(0, STORY_MAX);
    const cleanStory = cleanImpact || cleanTitle;
    const cleanTag = quickTag.trim().slice(0, MAX_PROJECT_TAG_LEN);
    const happenedAt = quickDate ? isoDateToEpoch(quickDate) : null;

    setQuickSaving(true);
    try {
      const created = await createVaultItem({
        title: cleanTitle,
        story: cleanStory,
        skills: [],
        story_lens: "brag",
        happened_at: happenedAt,
        project_tag: cleanTag,
        evidence_url: urlCheck.url,
      });
      if (unmountedRef.current) return;
      setListState((prev) => {
        const nextItems = [created, ...prev.items.filter((it) => it.id !== created.id)];
        const nextAllItems = [created, ...prev.allItems.filter((it) => it.id !== created.id)];
        return {
          ...prev,
          items: nextItems,
          allItems: nextAllItems,
          allSkills: collectVaultSkills(nextItems, prev.allSkills),
          error: null,
        };
      });
      setQuickTitle("");
      setQuickImpact("");
      setQuickTag("");
      setQuickDate(todayIsoDate());
      setQuickUrl("");
      setQuickStatus("Saved to Career Log.");
      void readCareerLogReminder()
        .then((cur) => writeCareerLogReminder(applyReminderActivity(cur)))
        .finally(() => onVaultChanged?.());
    } catch (err) {
      if (!unmountedRef.current) {
        setQuickError(err instanceof Error ? err.message : "Could not save this Career Log entry.");
      }
    } finally {
      if (!unmountedRef.current) setQuickSaving(false);
    }
  };

  const handleCreateStory = async (payload: StoryPayload) => {
    const hadFetchError = listState.error !== null;
    isCreatingRef.current = true;
    let created: ProofItem;
    try {
      created = await createVaultItem(payload);
    } finally {
      isCreatingRef.current = false;
    }
    if (unmountedRef.current) return;

    const filterActive = Boolean(
      searchInput.trim() || debouncedQuery || selectedSkill !== null || selectedLens !== "all",
    );
    if (filterActive || hadFetchError) {
      clearSearch();
      setSelectedSkill(null);
      setSelectedLens("all");
    }

    setListState((prev) => {
      const nextItems = [created, ...prev.items.filter((it) => it.id !== created.id)];
      const nextAllItems = [created, ...prev.allItems.filter((it) => it.id !== created.id)];
      return {
        ...prev,
        items: nextItems,
        allItems: nextAllItems,
        allSkills: collectVaultSkills(nextItems, prev.allSkills),
        isFiltered: false,
        error: null,
      };
    });
    if (hadFetchError) {
      setReloadTick((n) => n + 1);
    }
    pendingFocusRef.current = { kind: "add-trigger" };
    setComposerOpen(false);
    setComposerDirty(false);
    setDraftNotice("");
    clearInitialDraft();
    void readCareerLogReminder()
      .then((cur) => writeCareerLogReminder(applyReminderActivity(cur)))
      .finally(() => onVaultChanged?.());
  };

  const handleUpdateStory = async (itemId: number, payload: StoryPayload) => {
    const updated = await updateVaultItem(itemId, payload);
    if (unmountedRef.current) return;

    const isUnfiltered = !debouncedQuery && selectedSkill === null;
    setListState((prev) => {
      const nextItems = prev.items.map((it) => (it.id === updated.id ? updated : it));
      const nextAllItems = prev.allItems.some((it) => it.id === updated.id)
        ? prev.allItems.map((it) => (it.id === updated.id ? updated : it))
        : [updated, ...prev.allItems];
      return {
        ...prev,
        items: nextItems,
        allItems: nextAllItems,
        allSkills: isUnfiltered ? collectVaultSkills(nextItems) : collectVaultSkills(nextItems, prev.allSkills),
        error: null,
      };
    });
    if (!isUnfiltered) {
      setReloadTick((n) => n + 1);
    }
    pendingFocusRef.current = { kind: "edit-trigger", id: itemId };
    setEditingId(null);
    onVaultChanged?.();
  };

  const handleDeleteStory = async (item: ProofItem) => {
    if (deletingIds.has(item.id)) return;
    setRowErrors((prev) => {
      if (!(item.id in prev)) return prev;
      const next = { ...prev };
      delete next[item.id];
      return next;
    });
    setDeletingIds((prev) => new Set(prev).add(item.id));
    try {
      await deleteVaultItem(item.id);
      if (unmountedRef.current) return;
      const isUnfiltered = !debouncedQuery && selectedSkill === null;
      pendingFocusRef.current = { kind: "add-trigger" };
      setHasFiltered(true);
      setArmedDeleteId((cur) => (cur === item.id ? null : cur));
      setEditingId((cur) => (cur === item.id ? null : cur));
      setListState((prev) => {
        const nextItems = prev.items.filter((it) => it.id !== item.id);
        const nextAllItems = prev.allItems.filter((it) => it.id !== item.id);
        return {
          ...prev,
          items: nextItems,
          allItems: nextAllItems,
          allSkills: isUnfiltered ? collectVaultSkills(nextItems) : prev.allSkills,
        };
      });
      onVaultChanged?.();
    } catch (err) {
      if (!unmountedRef.current) {
        const msg = err instanceof Error ? err.message : "Could not delete this story.";
        setRowErrors((prev) => ({ ...prev, [item.id]: msg }));
      }
    } finally {
      if (!unmountedRef.current) {
        setDeletingIds((prev) => {
          if (!prev.has(item.id)) return prev;
          const next = new Set(prev);
          next.delete(item.id);
          return next;
        });
      }
    }
  };

  return (
    <div className="space-y-6 animate-in motion-reduce:animate-none">
      <section className="space-y-4" aria-label="Proof Vault controls">
        <div className="flex flex-col sm:flex-row sm:items-end justify-between gap-4">
          <div className="space-y-1.5">
            <h1 className="canto-h1">Your living proof</h1>
            <p className="max-w-[65ch] text-[15px] leading-relaxed text-ink-2">
              Keep your real stories, measurable outcomes, and skills in one calm place so Canto can match honest proof to future roles.
            </p>
          </div>
          <div className="flex flex-wrap items-center gap-2 shrink-0 self-start sm:self-auto">
            <button
              type="button"
              aria-haspopup="dialog"
              onClick={() => {
                setReviewPacketRange(null);
                setReviewPacketOpen(true);
              }}
              className="btn btn-secondary min-h-10 shrink-0"
            >
              <span>Review packet</span>
            </button>
            <button
              type="button"
              aria-haspopup="dialog"
              onClick={() => setCaseStudyOpen(true)}
              className="btn btn-secondary min-h-10 shrink-0"
            >
              <span>Export case study</span>
            </button>
            <button
              type="button"
              onClick={() => setTrackFitOpen(true)}
              className="btn btn-secondary min-h-10 shrink-0"
            >
              <span>Track fit</span>
            </button>
            <button
              type="button"
              onClick={() => {
                setLinkedInPrefill({ targetRole: "", targetJd: "" });
                setLinkedInOpen(true);
              }}
              className="btn btn-secondary min-h-10 shrink-0"
            >
              <span>LinkedIn positioning</span>
            </button>
            <button
              ref={addTriggerRef}
              type="button"
              onClick={() => openBlankComposer("add")}
              className="btn btn-primary min-h-10 shrink-0"
            >
              <Plus weight="bold" className="w-4 h-4 shrink-0" aria-hidden="true" />
              <span>Add a real story</span>
            </button>
          </div>
        </div>

        <form
          onSubmit={(e) => void handleQuickLogSubmit(e)}
          noValidate
          aria-label="Quick career log"
          className="panel p-4 sm:p-5 space-y-3"
        >
          <div className="flex flex-wrap items-baseline justify-between gap-2">
            <h2 className="text-[13px] font-semibold text-ink">Quick career log</h2>
            <span className="text-[13px] text-ink-3">
              Capture a win in 30 seconds while details are fresh.
            </span>
          </div>
          <div className="grid grid-cols-1 sm:grid-cols-2 gap-2.5">
            <div className="space-y-1">
              <label htmlFor={quickTitleId} className="block text-[13px] font-medium text-ink-2">
                What did you ship or improve?
              </label>
              <input
                ref={quickTitleRef}
                id={quickTitleId}
                type="text"
                maxLength={TITLE_MAX}
                disabled={quickSaving}
                value={quickTitle}
                aria-invalid={quickInvalidField === "title" || undefined}
                aria-describedby={quickError && quickInvalidField === "title" ? quickErrorId : undefined}
                onChange={(e) => {
                  setQuickTitle(e.target.value);
                  if (quickError) setQuickError(null);
                  if (quickInvalidField === "title") setQuickInvalidField(null);
                  if (quickStatus) setQuickStatus(null);
                }}
                placeholder="e.g., Shipped batched webhook retries"
                className="input"
              />
            </div>
            <div className="space-y-1">
              <label htmlFor={quickImpactId} className="block text-[13px] font-medium text-ink-2">
                Impact or metric (optional)
              </label>
              <input
                id={quickImpactId}
                type="text"
                maxLength={400}
                disabled={quickSaving}
                value={quickImpact}
                onChange={(e) => setQuickImpact(e.target.value)}
                placeholder="e.g., Cut retry queue lag 62% at peak"
                className="input"
              />
            </div>
          </div>
          <div className="grid grid-cols-1 sm:grid-cols-[1fr_10.5rem_1.2fr_auto] gap-2.5 items-end">
            <div className="space-y-1">
              <label htmlFor={quickTagId} className="block text-[13px] font-medium text-ink-2">
                Project tag
              </label>
              <input
                id={quickTagId}
                type="text"
                maxLength={MAX_PROJECT_TAG_LEN}
                disabled={quickSaving}
                value={quickTag}
                onChange={(e) => setQuickTag(e.target.value)}
                placeholder="e.g., Platform Core"
                className="input"
              />
            </div>
            <div className="space-y-1">
              <label htmlFor={quickDateId} className="block text-[13px] font-medium text-ink-2">
                Date
              </label>
              <input
                id={quickDateId}
                type="date"
                disabled={quickSaving}
                value={quickDate}
                onChange={(e) => setQuickDate(e.target.value)}
                className="input tabular-nums"
              />
            </div>
            <div className="space-y-1">
              <label htmlFor={quickUrlId} className="block text-[13px] font-medium text-ink-2">
                HTTPS link (optional)
              </label>
              <input
                ref={quickUrlRef}
                id={quickUrlId}
                type="url"
                maxLength={MAX_EVIDENCE_URL_LEN}
                disabled={quickSaving}
                value={quickUrl}
                aria-invalid={quickInvalidField === "evidence_url" || undefined}
                aria-describedby={quickError && quickInvalidField === "evidence_url" ? quickErrorId : undefined}
                onChange={(e) => {
                  setQuickUrl(e.target.value);
                  if (quickError) setQuickError(null);
                  if (quickInvalidField === "evidence_url") setQuickInvalidField(null);
                }}
                placeholder="https://github.com/..."
                className="input"
              />
            </div>
            <button
              type="submit"
              disabled={quickSaving}
              className="btn btn-primary min-h-10 shrink-0"
            >
              {quickSaving ? "Saving..." : "Log win"}
            </button>
          </div>
          {quickError && <InlineAlert id={quickErrorId} message={quickError} />}
          {quickStatus && (
            <p role="status" aria-live="polite" className="text-[13px] font-medium text-ok">
              {quickStatus}
            </p>
          )}
        </form>

        <div className="flex flex-col sm:flex-row sm:items-center justify-between gap-3">
          <div role="search" className="relative flex-1 max-w-md flex items-center">
            <label htmlFor={searchId} className="sr-only">
              Search your proof vault
            </label>
            <MagnifyingGlass weight="regular" className="w-4 h-4 text-ink-3 absolute left-3 pointer-events-none" aria-hidden="true" />
            <input
              id={searchId}
              type="search"
              aria-label="Search your proof vault"
              value={searchInput}
              onChange={(e) => {
                const next = e.target.value;
                if (next.trim()) setHasFiltered(true);
                setSearchInput(next);
              }}
              placeholder="Search stories or skills..."
              className="input pl-9 pr-24 [&::-webkit-search-cancel-button]:appearance-none"
            />
            {searchInput && (
              <button
                type="button"
                onClick={clearSearch}
                aria-label="Clear search"
                className="absolute right-1.5 inline-flex items-center gap-1 min-h-9 px-2.5 rounded-sm2 text-[13px] font-medium text-ink-2 [@media(hover:hover)_and_(pointer:fine)]:hover:text-ink [@media(hover:hover)_and_(pointer:fine)]:hover:bg-raised-hover cursor-pointer"
              >
                <X weight="bold" className="w-3.5 h-3.5" aria-hidden="true" />
                <span>Clear</span>
              </button>
            )}
          </div>

          <div className="flex flex-wrap items-center gap-3">
            <div
              role="group"
              aria-label="Proof Vault display mode"
              className="inline-flex items-center p-0.5 rounded-full border border-line bg-inset"
            >
              <button
                type="button"
                aria-pressed={displayMode === "cards"}
                onClick={() => setDisplayMode("cards")}
                className={`min-h-9 px-3 rounded-full text-[13px] font-medium cursor-pointer ${
                  displayMode === "cards"
                    ? "bg-surface text-ink shadow-xs"
                    : "text-ink-2 [@media(hover:hover)_and_(pointer:fine)]:hover:text-ink"
                }`}
              >
                Cards
              </button>
              <button
                type="button"
                aria-pressed={displayMode === "timeline"}
                onClick={() => setDisplayMode("timeline")}
                className={`min-h-9 px-3 rounded-full text-[13px] font-medium cursor-pointer ${
                  displayMode === "timeline"
                    ? "bg-surface text-ink shadow-xs"
                    : "text-ink-2 [@media(hover:hover)_and_(pointer:fine)]:hover:text-ink"
                }`}
              >
                Timeline
              </button>
            </div>

            {!isInitialLoad && (visibleItems.length > 0 || hasActiveFilter) && (
              <p className="text-[13px] text-ink-3 tabular-nums">
                {plural(visibleItems.length, "story", "stories")}
                {isLoading ? " (updating...)" : ""}
              </p>
            )}
          </div>
        </div>

        {!isInitialLoad && (listState.items.length > 0 || selectedLens !== "all") && (
          <Tabs.Root value={selectedLens} onValueChange={(nextVal) => { setHasFiltered(true); setSelectedLens(nextVal as LensFilter); setArmedDeleteId(null); }}>
            <div className="sm:border-b sm:border-line">
              <Tabs.List
                activateOnFocus
                aria-label="Filter stories by interview lens"
                className="flex flex-wrap items-center gap-1.5 sm:gap-1"
              >
                {LENS_FILTER_TABS.map((tab) => {
                  const isSelected = selectedLens === tab.id;
                  const count =
                    tab.id === "all"
                      ? listState.items.length
                      : listState.items.filter((it) => it.story_lens === tab.id).length;
                  return (
                    <Tabs.Tab
                      key={tab.id}
                      id={`${searchId}-lens-${tab.id}`}
                      value={tab.id}
                      aria-controls={`${searchId}-vault-panel`}
                      className={`min-h-9 px-2.5 sm:px-3 py-1.5 inline-flex items-center gap-1.5 text-[13px] whitespace-nowrap rounded-sm2 sm:rounded-none border sm:border-0 sm:border-b-2 transition-none cursor-pointer shrink-0 ${
                        isSelected
                          ? "bg-accent-tint border-accent/35 sm:bg-transparent sm:border-accent text-accent font-semibold"
                          : "bg-raised border-line sm:bg-transparent sm:border-transparent text-ink-2 font-medium [@media(hover:hover)_and_(pointer:fine)]:hover:text-ink"
                      }`}
                    >
                      <span>{tab.label}</span>
                      <span className={`tabular-nums text-[13px] ${isSelected ? "text-accent sm:text-ink-3" : "text-ink-3"}`}>
                        {formatInt(count)}
                      </span>
                    </Tabs.Tab>
                  );
                })}
              </Tabs.List>
            </div>
          </Tabs.Root>
        )}

        {(listState.allSkills.length > 0 || selectedSkill !== null) && (
          <div role="group" aria-label="Filter stories by skill" className="flex flex-wrap items-center gap-1.5">
            <SkillFilterButton label="All" selected={selectedSkill === null} onClick={() => selectSkillFilter(null)} />
            {listState.allSkills.map((skill) => {
              const isSelected = selectedSkill?.toLowerCase() === skill.toLowerCase();
              return (
                <SkillFilterButton
                  key={skill}
                  label={skill}
                  selected={isSelected}
                  onClick={() => selectSkillFilter(isSelected ? null : skill)}
                />
              );
            })}
          </div>
        )}
      </section>

      <CantoDialog
        open={composerOpen}
        disablePointerDismissal={composerDirty}
        onOpenChange={(nextOpen) => {
          if (!nextOpen && !isCreatingRef.current) {
            if (composerDirty) {
              setDraftNotice("Unsaved story draft. Click Cancel to discard it.");
              return;
            }
            closeCreateComposer();
          }
        }}
        ariaLabel="New proof story"
        initialFocus={createTitleRef}
        popupClassName="p-5 sm:p-6 max-w-2xl w-[min(100vw-1.5rem,42rem)] max-h-[85dvh] overflow-y-auto overscroll-contain"
      >
        {draftNotice && (
          <p role="status" aria-live="polite" className="mb-3 rounded-md2 bg-warn-tint border border-warn/25 px-3 py-2 text-[13px] text-warn">
            {draftNotice}
          </p>
        )}
        <VaultStoryForm
          key={`create-${composerKeySeed}-${draftSeedSkill}`}
          mode="create"
          initialSkillsText={draftSeedSkill}
          draftSkillBadge={draftSeedSkill}
          titleInputRef={createTitleRef}
          onDirtyChange={(dirty) => {
            setComposerDirty(dirty);
            if (!dirty && draftNotice) setDraftNotice("");
          }}
          onCancel={closeCreateComposer}
          onSubmit={handleCreateStory}
        />
      </CantoDialog>

      {!isInitialLoad && !hasActiveFilter && !listState.error && listState.items.length > 0 && (() => {
        const covered = {
          success: listState.items.some((it) => it.story_lens === "success"),
          failure: listState.items.some((it) => it.story_lens === "failure"),
          leadership: listState.items.some((it) => it.story_lens === "leadership"),
        };
        const count = Number(covered.success) + Number(covered.failure) + Number(covered.leadership);
        return (
          <section
            aria-label="Interview story backbone coverage"
            className="panel px-4 py-3 flex flex-wrap items-center justify-between gap-2 text-[13px]"
          >
            <div className="flex flex-wrap items-center gap-x-3 gap-y-1">
              <span className="font-medium text-ink">Interview backbone</span>
              {(["success", "failure", "leadership"] as const).map((lens) => (
                <span
                  key={lens}
                  className={covered[lens] ? "text-ok font-medium" : "text-ink-3"}
                >
                  {STORY_LENS_LABELS[lens]}: {covered[lens] ? "ready" : "add one"}
                </span>
              ))}
            </div>
            <span className="text-ink-3 tabular-nums">{count}/3 covered</span>
          </section>
        );
      })()}

      {listState.error && (
        <InlineAlert
          message={listState.error}
          actionLabel="Retry"
          onAction={() => setReloadTick((n) => n + 1)}
        />
      )}

      {isInitialLoad && !listState.error ? (
        <div
          id={`${searchId}-vault-panel`}
          role="status"
          aria-busy="true"
          aria-label="Loading Proof Vault stories"
          className="panel p-5 sm:p-6 space-y-5"
        >
          {[0, 1, 2].map((row) => (
            <div key={row} className="space-y-2.5">
              <div className="skeleton h-5 w-56" />
              <div className="skeleton h-4 w-full max-w-2xl" />
              <div className="skeleton h-4 w-10/12 max-w-xl" />
            </div>
          ))}
        </div>
      ) : !listState.error && visibleItems.length === 0 ? (
        hasActiveFilter ? (
          <div
            id={`${searchId}-vault-panel`}
            role="tabpanel"
            aria-labelledby={`${searchId}-lens-${selectedLens}`}
            className="panel p-6 sm:p-8 space-y-3"
          >
            <h2 className="font-serif text-[18px] font-semibold text-ink">No stories match your filter.</h2>
            <p className="max-w-[65ch] text-[15px] leading-relaxed text-ink-2">
              Try another search term or clear your active skill or lens filter to see all saved proof.
            </p>
            <button type="button" onClick={clearFilters} className="btn btn-secondary min-h-9">
              Clear filters
            </button>
          </div>
        ) : (
          <div id={`${searchId}-vault-panel`} className="panel p-6 sm:p-8 space-y-4">
            <div className="space-y-2">
              <h2 className="font-serif text-[18px] font-semibold text-ink">No stories in your Vault yet</h2>
              <p className="max-w-[65ch] text-[15px] leading-relaxed text-ink-2">
                Real proof comes from all kinds of hands-on work: class projects, capstones, internships, freelance builds, volunteer work, open-source PRs, and side experiments all belong here.
              </p>
              <p className="max-w-[65ch] text-[15px] leading-relaxed text-ink-2">
                Save one concrete problem you worked on and what changed as a result, even if it was small or early in your career.
              </p>
            </div>
            <button
              ref={addFirstTriggerRef}
              type="button"
              onClick={() => openBlankComposer("first")}
              className="btn btn-primary min-h-10"
            >
              <Plus weight="bold" className="w-4 h-4 shrink-0" aria-hidden="true" />
              <span>Add your first story</span>
            </button>
          </div>
        )
      ) : visibleItems.length > 0 && displayMode === "timeline" ? (
        <div
          id={`${searchId}-vault-panel`}
          role="tabpanel"
          aria-labelledby={`${searchId}-lens-${selectedLens}`}
          className="space-y-6"
          aria-busy={isLoading}
        >
          {groupItemsByQuarterMonth(visibleItems).map((quarter) => (
            <section key={quarter.key} className="space-y-3" aria-label={quarter.label}>
              <h2 className="font-serif text-[18px] font-semibold text-ink border-b border-line pb-1.5">
                {quarter.label}
              </h2>
              <div className="space-y-4">
                {quarter.months.map((month) => (
                  <div key={month.key} className="space-y-2.5">
                    <h3 className="text-[13px] font-semibold text-ink-2">{month.label}</h3>
                    <ul className="border-l-2 border-line pl-4 space-y-3">
                      {month.items.map((item) => {
                        const dateLabel = isValidTimestamp(item.happened_at)
                          ? formatUtcDateLabel(item.happened_at)
                          : isValidTimestamp(item.created_at)
                            ? formatUtcDateLabel(item.created_at)
                            : "";
                        const urlCheck = validateEvidenceUrl(item.evidence_url);
                        const safeUrl = urlCheck.ok ? urlCheck.url : "";
                        return (
                          <li key={item.id} className="panel p-4 space-y-2">
                            <div className="flex flex-wrap items-baseline justify-between gap-2">
                              <h4 className="font-serif text-[16px] font-semibold text-ink [overflow-wrap:anywhere]">
                                {item.title}
                              </h4>
                              <div className="flex flex-wrap items-center gap-1.5">
                                {item.project_tag && (
                                  <span className="px-2 py-0.5 rounded-sm2 bg-accent-tint border border-accent/25 text-[13px] font-medium text-accent">
                                    {item.project_tag}
                                  </span>
                                )}
                                {item.story_lens && (
                                  <span className="px-2 py-0.5 rounded-sm2 bg-gold-tint border border-gold/25 text-[13px] font-medium text-gold">
                                    {STORY_LENS_LABELS[item.story_lens]}
                                  </span>
                                )}
                              </div>
                            </div>
                            <p className="max-w-[65ch] text-[14px] leading-relaxed text-ink-2 whitespace-pre-wrap [overflow-wrap:anywhere]">
                              {item.story}
                            </p>
                            <div className="flex flex-wrap items-center justify-between gap-2 pt-1 text-[13px]">
                              <div className="flex flex-wrap items-center gap-x-3 gap-y-1 text-ink-3 tabular-nums">
                                {dateLabel && <span>{dateLabel}</span>}
                                {safeUrl && (
                                  <a
                                    href={safeUrl}
                                    target="_blank"
                                    rel="noreferrer noopener"
                                    className="text-accent underline underline-offset-2 font-medium"
                                  >
                                    Evidence link
                                    <span className="sr-only"> (opens in a new tab)</span>
                                  </a>
                                )}
                              </div>
                              <div className="flex flex-wrap items-center gap-1.5">
                                <button
                                  type="button"
                                  onClick={() => setPromoteItem(item)}
                                  aria-label={`Promote ${item.title} to Master Resume`}
                                  className="btn btn-secondary btn-sm min-h-9"
                                >
                                  <span>Promote to resume</span>
                                </button>
                                <button
                                  type="button"
                                  onClick={() => {
                                    setDisplayMode("cards");
                                    pendingFocusRef.current = { kind: "edit-title" };
                                    setEditingId(item.id);
                                    setComposerOpen(false);
                                    clearInitialDraft();
                                    setArmedDeleteId(null);
                                  }}
                                  aria-label={`Edit ${item.title}`}
                                  className="btn btn-secondary btn-sm min-h-9"
                                >
                                  <NotePencil weight="regular" className="w-3.5 h-3.5 shrink-0" aria-hidden="true" />
                                  <span>Edit</span>
                                </button>
                              </div>
                            </div>
                          </li>
                        );
                      })}
                    </ul>
                  </div>
                ))}
              </div>
            </section>
          ))}
        </div>
      ) : visibleItems.length > 0 ? (
        <div
          id={`${searchId}-vault-panel`}
          role="tabpanel"
          aria-labelledby={`${searchId}-lens-${selectedLens}`}
          className="panel"
          aria-busy={isLoading}
        >
          <ul className="divide-y divide-line">
            {visibleItems.map((item, idx) => {
              const isEditing = editingId === item.id;
              const isArmedDelete = armedDeleteId === item.id;
              const isDeleting = deletingIds.has(item.id);
              const rowError = rowErrors[item.id] ?? null;
              const updatedLabel = isValidTimestamp(item.updated_at) ? formatTimestamp(item.updated_at) : "";
              const useStagger = !hasFiltered && idx < 5 && Boolean(listState.initialIds?.has(item.id));
              const skills = dedupeSkillsList(item.skills);

              return (
                <li key={item.id} className={`p-5 sm:p-6 ${useStagger ? "stagger-item" : ""}`}>
                  {isEditing ? (
                    <VaultStoryForm
                      key={`edit-${item.id}`}
                      mode="edit"
                      initialTitle={item.title}
                      initialStory={item.story}
                      initialSkillsText={skills.join(", ")}
                      initialStoryLens={item.story_lens ?? ""}
                      initialHappenedAt={item.happened_at ?? null}
                      initialProjectTag={item.project_tag ?? ""}
                      initialEvidenceUrl={item.evidence_url ?? ""}
                      titleInputRef={editTitleRef}
                      onCancel={() => {
                        pendingFocusRef.current = { kind: "edit-trigger", id: item.id };
                        setEditingId(null);
                      }}
                      onSubmit={(payload) => handleUpdateStory(item.id, payload)}
                    />
                  ) : (
                    <div className="space-y-3">
                      <div className="space-y-1.5">
                        <div className="flex flex-wrap items-baseline justify-between gap-2">
                          <h2 className="font-serif text-[18px] font-semibold text-ink leading-snug [overflow-wrap:anywhere]">
                            {item.title}
                          </h2>
                          <div className="flex flex-wrap items-center gap-1.5 shrink-0">
                            {item.project_tag && (
                              <span className="px-2 py-0.5 rounded-sm2 bg-accent-tint border border-accent/25 text-[13px] font-medium text-accent">
                                {item.project_tag}
                              </span>
                            )}
                            {item.story_lens && (
                              <span className="px-2 py-0.5 rounded-sm2 bg-gold-tint border border-gold/25 text-[13px] font-medium text-gold">
                                {STORY_LENS_LABELS[item.story_lens]}
                              </span>
                            )}
                          </div>
                        </div>
                        <p className="max-w-[65ch] text-[15px] leading-relaxed text-ink-2 whitespace-pre-wrap [overflow-wrap:anywhere]">
                          {item.story}
                        </p>
                      </div>

                      {skills.length > 0 && (
                        <div className="flex flex-wrap items-center gap-1.5">
                          {skills.map((skill) => {
                            const isSelected = selectedSkill?.toLowerCase() === skill.toLowerCase();
                            return (
                              <SkillFilterButton
                                key={skill}
                                label={skill}
                                selected={isSelected}
                                compact
                                onClick={() => selectSkillFilter(isSelected ? null : skill)}
                              />
                            );
                          })}
                        </div>
                      )}

                      <div className="flex flex-wrap items-center justify-between gap-3 pt-1">
                        <div className="flex flex-wrap items-center gap-x-3 gap-y-1 text-[13px] text-ink-3 tabular-nums">
                          {isValidTimestamp(item.happened_at) && (
                            <span>{formatUtcDateLabel(item.happened_at)}</span>
                          )}
                          {updatedLabel && <span>Updated {updatedLabel}</span>}
                          {(() => {
                            const checked = validateEvidenceUrl(item.evidence_url);
                            if (!checked.ok || !checked.url) return null;
                            return (
                              <a
                                href={checked.url}
                                target="_blank"
                                rel="noreferrer noopener"
                                className="text-accent underline underline-offset-2 font-medium"
                              >
                                Evidence link
                                <span className="sr-only"> (opens in a new tab)</span>
                              </a>
                            );
                          })()}
                        </div>

                        <div className="flex flex-wrap items-center gap-2">
                          <button
                            type="button"
                            onClick={() => setPromoteItem(item)}
                            aria-label={`Promote ${item.title} to Master Resume`}
                            className="btn btn-secondary btn-sm min-h-9"
                          >
                            <span>Promote to resume</span>
                          </button>
                          <button
                            ref={(el) => {
                              if (el) editTriggerRefs.current.set(item.id, el);
                              else editTriggerRefs.current.delete(item.id);
                            }}
                            type="button"
                            onClick={() => {
                              pendingFocusRef.current = { kind: "edit-title" };
                              setEditingId(item.id);
                              setComposerOpen(false);
                              clearInitialDraft();
                              setArmedDeleteId(null);
                            }}
                            aria-label={`Edit ${item.title}`}
                            className="btn btn-secondary btn-sm min-h-9"
                          >
                            <NotePencil weight="regular" className="w-3.5 h-3.5 shrink-0" aria-hidden="true" />
                            <span>Edit</span>
                          </button>

                          {isArmedDelete ? (
                            <div className="inline-flex items-center gap-1.5">
                              <button
                                type="button"
                                disabled={isDeleting}
                                onClick={() => void handleDeleteStory(item)}
                                aria-label={`Delete ${item.title}?`}
                                className="btn btn-danger-primary btn-sm min-h-9"
                              >
                                {isDeleting ? "Deleting..." : "Delete?"}
                              </button>
                              <button
                                ref={(el) => {
                                  if (el) armCancelRefs.current.set(item.id, el);
                                  else armCancelRefs.current.delete(item.id);
                                }}
                                type="button"
                                disabled={isDeleting}
                                onClick={() => {
                                  pendingFocusRef.current = { kind: "delete-trigger", id: item.id };
                                  setArmedDeleteId(null);
                                }}
                                className="btn btn-ghost btn-sm min-h-9"
                              >
                                Cancel
                              </button>
                            </div>
                          ) : (
                            <button
                              ref={(el) => {
                                if (el) deleteTriggerRefs.current.set(item.id, el);
                                else deleteTriggerRefs.current.delete(item.id);
                              }}
                              type="button"
                              onClick={() => {
                                pendingFocusRef.current = { kind: "arm-cancel", id: item.id };
                                setArmedDeleteId(item.id);
                              }}
                              aria-label={`Delete ${item.title}`}
                              className="btn btn-ghost btn-sm min-h-9 text-ink-3 [@media(hover:hover)_and_(pointer:fine)]:hover:text-danger"
                            >
                              <Trash weight="regular" className="w-3.5 h-3.5 shrink-0" aria-hidden="true" />
                              <span>Delete</span>
                            </button>
                          )}
                        </div>
                      </div>

                      {rowError && <InlineAlert message={rowError} />}
                    </div>
                  )}
                </li>
              );
            })}
          </ul>
        </div>
      ) : null}

      {reviewPacketOpen && (
        <Suspense fallback={null}>
          <ReviewPacketModal
            open={reviewPacketOpen}
            initialRange={reviewPacketRange}
            onClose={() => {
              setReviewPacketOpen(false);
              setReviewPacketRange(null);
              onClearInitialReviewPacketRange?.();
            }}
            vaultItems={listState.allItems}
          />
        </Suspense>
      )}

      {caseStudyOpen && (
        <Suspense fallback={null}>
          <CaseStudyExportModal
            open={caseStudyOpen}
            onClose={() => setCaseStudyOpen(false)}
            vaultItems={listState.allItems}
          />
        </Suspense>
      )}

      {trackFitOpen && (
        <Suspense fallback={null}>
          <TrackFitModal
            open={trackFitOpen}
            onClose={() => setTrackFitOpen(false)}
            vaultItems={listState.allItems}
            baseResumeText={baseResumeText}
            onPositionTrack={(payload) => {
              setTrackFitOpen(false);
              setLinkedInPrefill(payload);
              setLinkedInOpen(true);
            }}
            onAddProofForSkill={(skill) => {
              setTrackFitOpen(false);
              setDraftSeedSkill(skill.slice(0, TITLE_MAX));
              setComposerKeySeed((n) => n + 1);
              setComposerOpen(true);
              setEditingId(null);
              setArmedDeleteId(null);
            }}
          />
        </Suspense>
      )}

      {linkedInOpen && (
        <Suspense fallback={null}>
          <LinkedInPositioningModal
            open={linkedInOpen}
            onClose={() => setLinkedInOpen(false)}
            vaultItems={listState.allItems}
            baseResumeText={baseResumeText}
            initialTargetRole={linkedInPrefill.targetRole}
            initialTargetJd={linkedInPrefill.targetJd}
          />
        </Suspense>
      )}

      {promoteItem && (
        <Suspense fallback={null}>
          <PromoteToProfileModal
            open
            item={promoteItem}
            baseResumeText={baseResumeText}
            onClose={() => setPromoteItem(null)}
            onPromoted={(updated) => onProfilesChanged?.(updated)}
            onOpenGrowthDiff={onOpenGrowthDiff}
          />
        </Suspense>
      )}
    </div>
  );
};

export default VaultView;
