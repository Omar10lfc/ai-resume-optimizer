import {
  Fragment,
  useEffect,
  useId,
  useMemo,
  useRef,
  useState,
  type FC,
} from "react";
import { Collapsible } from "@base-ui/react/collapsible";
import { Tabs } from "@base-ui/react/tabs";
import { CaretRight, Check, Copy, WarningCircle, X } from "@phosphor-icons/react";
import { fetchVaultItems, updateApplication } from "../api";
import {
  parseStarStoryBank,
  stripInlineFormatting,
  type StarStory,
} from "../lib/authorship";
import { clampPercent, formatInt, formatTimestamp, isValidTimestamp } from "../lib/format";
import {
  INTERVIEW_ROUND_TABS,
  ROUND_FOCUS_GUIDES,
  buildCurveballAnchors,
  buildTwoWayQuestions,
  getRoundVisibility,
  prioritizeStoriesForRound,
  type CurveballAnchor,
  type InterviewRound,
  type TwoWayQuestion,
} from "../lib/interviewPocket";
import type { ApplicationDetail, BulletTalkingPoint, ProofItem } from "../types";
import { CantoCollapsiblePanel, CantoDialog } from "./ui/CantoPrimitives";

export interface InterviewPocketModalProps {
  app: ApplicationDetail | null;
  onClose: () => void;
  onApplicationUpdated?: (updated: { id: number; company_values?: string; updated_at: number }) => void;
  onOpenDebrief?: (app: ApplicationDetail) => void;
}

interface WhyAnswerItem {
  question: string;
  answer: string;
}

interface PocketContent {
  pitch: string;
  stories: StarStory[];
  talkingPoints: BulletTalkingPoint[];
  whyAnswers: WhyAnswerItem[];
  plainNotes: string[];
}

const COMPANY_VALUES_MAX = 1500;

function extractSectionBody(
  text: string,
  headingPattern: RegExp,
): { headingTrailing: string; body: string } {
  const match = headingPattern.exec(text);
  if (!match) return { headingTrailing: "", body: "" };
  const headingTrailing = (match[1] ?? "").trim();
  const afterHeading = text.slice(match.index + match[0].length);
  const nextHeading = /^\s*#{1,2}\s+/m.exec(afterHeading);
  const slice = nextHeading ? afterHeading.slice(0, nextHeading.index) : afterHeading;
  return { headingTrailing, body: slice.trim() };
}

function parsePitchSection(text: string): string {
  const { headingTrailing, body } = extractSectionBody(
    text,
    /^\s*#{2,3}\s+["\u201c']?Tell Me About Yourself["\u201d']?(?:\s+Pitch)?(?:\s*\([^)]*\))?(.*)$/im,
  );
  const paragraphs: string[] = [];

  const inlineMatch = /^[:\-\u2013\u2014]+\s*(.+)$/.exec(headingTrailing);
  if (inlineMatch) {
    const lead = stripInlineFormatting(inlineMatch[1]);
    if (lead) paragraphs.push(lead);
  }

  if (body) {
    let buffer: string[] = [];
    const flush = () => {
      if (buffer.length === 0) return;
      const joined = stripInlineFormatting(buffer.join(" "));
      if (joined) paragraphs.push(joined);
      buffer = [];
    };

    for (const rawLine of body.split(/\r?\n/)) {
      const trimmed = rawLine.trim();
      if (!trimmed) {
        flush();
        continue;
      }
      const subHeading = /^#{3,6}\s+(.+)$/.exec(trimmed);
      if (subHeading) {
        flush();
        const headingText = stripInlineFormatting(subHeading[1]);
        if (headingText) paragraphs.push(headingText);
        continue;
      }
      buffer.push(trimmed.replace(/^\s*[-*]\s+/, ""));
    }
    flush();
  }

  return paragraphs.join("\n\n");
}

function parseTalkingPointsSection(text: string): BulletTalkingPoint[] {
  if (!text || !text.trim()) return [];
  const { body } = extractSectionBody(
    text,
    /^\s*#{2,3}\s+Bullet Talking Points\b(.*)$/im,
  );
  if (!body) return [];

  const items: BulletTalkingPoint[] = [];
  const colonInsideBold = /^\s*[-*]\s+\*\*(.+?):\*\*\s+(.+)$/;
  const outsideDelim = /^\s*[-*]\s+\*\*(.+?)\*\*\s*(?::|\u2014|\u2013|-)\s*(.+)$/;

  for (const rawLine of body.split(/\r?\n/)) {
    const line = rawLine.trim();
    if (!line || /^#{3,6}\s+/.test(line)) continue;
    const match = colonInsideBold.exec(line) || outsideDelim.exec(line);
    if (!match) continue;
    const excerpt = stripInlineFormatting(match[1]);
    const answer = stripInlineFormatting(match[2]);
    if (!excerpt || !answer) continue;
    items.push({ bullet_excerpt: excerpt, talking_point: answer });
    if (items.length >= 10) break;
  }

  return items;
}

function parseWhyAnswersSection(text: string): WhyAnswerItem[] {
  if (!text || !text.trim()) return [];
  const { body } = extractSectionBody(
    text,
    /^\s*#{2,3}\s+["\u201c']?Why This Company\s*(?:&|and)\s*Role\??["\u201d']?(?:\s+Answers)?(.*)$/im,
  );
  if (!body) return [];

  const items: WhyAnswerItem[] = [];
  const colonInsideBold = /^\s*[-*]\s+\*\*(.+?):\*\*\s+(.+)$/;
  const outsideDelim = /^\s*[-*]\s+\*\*(.+?)\*\*\s*(?::|\u2014|\u2013|-)\s*(.+)$/;

  for (const rawLine of body.split(/\r?\n/)) {
    const line = rawLine.trim();
    if (!line || /^#{3,6}\s+/.test(line)) continue;
    const match = colonInsideBold.exec(line) || outsideDelim.exec(line);
    if (!match) continue;
    const question = stripInlineFormatting(match[1]);
    const answer = stripInlineFormatting(match[2]);
    if (!question || !answer) continue;
    items.push({ question, answer });
    if (items.length >= 6) break;
  }

  return items;
}

function buildPocketContent(
  interviewText: string,
  structuredTalkingPoints?: BulletTalkingPoint[],
): PocketContent {
  const pitch = parsePitchSection(interviewText);
  const stories = parseStarStoryBank(interviewText);
  const whyAnswers = parseWhyAnswersSection(interviewText);

  const normalizedStructured = (structuredTalkingPoints ?? [])
    .map((tp) => ({
      bullet_excerpt: stripInlineFormatting(tp.bullet_excerpt),
      talking_point: stripInlineFormatting(tp.talking_point),
    }))
    .filter((tp) => tp.bullet_excerpt && tp.talking_point)
    .slice(0, 10);

  const talkingPoints =
    normalizedStructured.length > 0
      ? normalizedStructured
      : parseTalkingPointsSection(interviewText);

  let plainNotes: string[] = [];
  if (
    !pitch &&
    stories.length === 0 &&
    talkingPoints.length === 0 &&
    whyAnswers.length === 0 &&
    interviewText.trim()
  ) {
    plainNotes = interviewText
      .split(/\r?\n/)
      .map((line) => stripInlineFormatting(line.replace(/^\s*#{1,6}\s+/, "")))
      .filter(Boolean);
  }

  return { pitch, stories, talkingPoints, whyAnswers, plainNotes };
}

function formatCopyPayload(options: {
  roleTitle: string;
  round: InterviewRound;
  content: PocketContent;
  visibleStories: StarStory[];
  companyValues: string;
  twoWayQuestions: TwoWayQuestion[];
  askedQuestionIds: ReadonlySet<string>;
  curveballs: CurveballAnchor[];
}): string {
  const {
    roleTitle,
    round,
    content,
    visibleStories,
    companyValues,
    twoWayQuestions,
    askedQuestionIds,
    curveballs,
  } = options;
  const visibility = getRoundVisibility(round);
  const roundLabel = ROUND_FOCUS_GUIDES[round].label;
  const sections: string[] = [`${roleTitle} (${roundLabel})`];

  if (companyValues.trim()) {
    sections.push(`Company values & culture notes\n${companyValues.trim()}`);
  }

  if (visibility.showPitch && content.pitch) {
    sections.push(`60-90s Tell me about yourself pitch\n${content.pitch}`);
  }

  if (visibility.showWhy && content.whyAnswers.length > 0) {
    const whyText = content.whyAnswers
      .map((item) => `- ${item.question}: ${item.answer}`)
      .join("\n");
    sections.push(`Why this company & role?\n${whyText}`);
  }

  if (visibility.showStories && visibleStories.length > 0) {
    const storyText = visibleStories
      .map((story) => {
        const lines = [story.useFor ? `${story.title} (Use for: ${story.useFor})` : story.title];
        if (story.situation) lines.push(`S: ${story.situation}`);
        if (story.task) lines.push(`T: ${story.task}`);
        if (story.action) lines.push(`A: ${story.action}`);
        if (story.result) lines.push(`R: ${story.result}`);
        if (story.reflection) lines.push(`Reflection: ${story.reflection}`);
        if (story.linkBack) lines.push(`Link back: ${story.linkBack}`);
        for (const extra of story.extraNotes) lines.push(extra);
        return lines.join("\n");
      })
      .join("\n\n");
    sections.push(`STAR Story Bank\n${storyText}`);
  }

  if (visibility.showTalkingPoints && content.talkingPoints.length > 0) {
    const tpText = content.talkingPoints
      .map((tp) => `- ${tp.bullet_excerpt}: ${tp.talking_point}`)
      .join("\n");
    sections.push(`Bullet talking points\n${tpText}`);
  }

  if (visibility.showTwoWay && twoWayQuestions.length > 0) {
    const qText = twoWayQuestions
      .map((q) => `- [${askedQuestionIds.has(q.id) ? "x" : " "}] ${q.question}`)
      .join("\n");
    sections.push(`Questions to ask them\n${qText}`);
  }

  if (visibility.showCurveballs && curveballs.length > 0) {
    const cText = curveballs
      .map(
        (c) =>
          `- ${c.prompt}\n  Honest boundary: ${c.honestBoundary}\n  Closest real proof: ${c.proofTitle} (${c.proofSnippet})`,
      )
      .join("\n\n");
    sections.push(`Curveball recovery anchors\n${cText}`);
  }

  if (content.plainNotes.length > 0) {
    sections.push(`Interview notes\n${content.plainNotes.join("\n")}`);
  }

  return sections.join("\n\n");
}

export const InterviewPocketModal: FC<InterviewPocketModalProps> = ({
  app,
  onClose,
  onApplicationUpdated,
  onOpenDebrief,
}) => {
  if (app === null) return null;
  return (
    <InterviewPocketDialog
      key={app.id}
      app={app}
      onClose={onClose}
      onApplicationUpdated={onApplicationUpdated}
      onOpenDebrief={onOpenDebrief}
    />
  );
};

const InterviewPocketDialog: FC<{
  app: ApplicationDetail;
  onClose: () => void;
  onApplicationUpdated?: (updated: { id: number; company_values?: string; updated_at: number }) => void;
  onOpenDebrief?: (app: ApplicationDetail) => void;
}> = ({ app, onClose, onApplicationUpdated, onOpenDebrief }) => {
  const titleId = useId();
  const valuesId = useId();
  const [selectedRound, setSelectedRound] = useState<InterviewRound>("all");
  const [askedIds, setAskedIds] = useState<Set<string>>(() => new Set());
  const [vaultItems, setVaultItems] = useState<ProofItem[]>([]);
  const [copied, setCopied] = useState(false);
  const [copyError, setCopyError] = useState<string | null>(null);
  const [valuesOpen, setValuesOpen] = useState(Boolean((app.company_values ?? "").trim()));
  const [draftValues, setDraftValues] = useState(app.company_values ?? "");
  const [savedValues, setSavedValues] = useState(app.company_values ?? "");
  const [savingValues, setSavingValues] = useState(false);
  const [valuesError, setValuesError] = useState<string | null>(null);
  const [valuesSavedMsg, setValuesSavedMsg] = useState<string | null>(null);

  const closeBtnRef = useRef<HTMLButtonElement>(null);
  const unmountedRef = useRef(false);
  const copyTimerRef = useRef<number | null>(null);

  useEffect(() => {
    unmountedRef.current = false;
    return () => {
      unmountedRef.current = true;
      if (copyTimerRef.current !== null) window.clearTimeout(copyTimerRef.current);
    };
  }, []);

  useEffect(() => {
    let cancelled = false;
    if (typeof fetchVaultItems !== "function") return;
    void fetchVaultItems()
      .then((items) => {
        if (!cancelled && Array.isArray(items)) {
          setVaultItems(items);
        }
      })
      .catch(() => {
        // Offline or disabled store: keep empty fallback without disrupting the card.
      });
    return () => {
      cancelled = true;
    };
  }, []);

  const latestRun = useMemo(
    () => app.runs.find((r) => r.result !== null && r.result !== undefined) ?? app.runs[0] ?? null,
    [app.runs],
  );

  const roleTitle = app.title?.trim() || "Untitled chapter";
  const result = latestRun?.result ?? null;

  const content = useMemo(
    () => buildPocketContent(result?.interview_questions ?? "", result?.bullet_talking_points),
    [result?.interview_questions, result?.bullet_talking_points],
  );

  const hasCraftedNotes = Boolean(
    content.pitch ||
      content.whyAnswers.length > 0 ||
      content.stories.length > 0 ||
      content.talkingPoints.length > 0 ||
      content.plainNotes.length > 0,
  );

  const visibility = getRoundVisibility(selectedRound);
  const roundGuide = ROUND_FOCUS_GUIDES[selectedRound];

  const prioritizedStories = useMemo(
    () => prioritizeStoriesForRound(content.stories, selectedRound),
    [content.stories, selectedRound],
  );

  const visibleStories = useMemo(() => {
    if (!visibility.showStories) return [];
    if (visibility.storyLimit === null) return prioritizedStories;
    return prioritizedStories.slice(0, visibility.storyLimit);
  }, [prioritizedStories, visibility.showStories, visibility.storyLimit]);

  const twoWayQuestions = useMemo(
    () =>
      buildTwoWayQuestions({
        round: selectedRound,
        jobText: app.job_text,
        companyValues: savedValues,
        unfilledGaps: result?.unfilled_gaps,
        requirementMatches: result?.requirement_matches,
      }),
    [selectedRound, app.job_text, savedValues, result?.unfilled_gaps, result?.requirement_matches],
  );

  const curveballs = useMemo(
    () =>
      buildCurveballAnchors({
        unfilledGaps: result?.unfilled_gaps,
        requirementMatches: result?.requirement_matches,
        stories: content.stories,
        vaultItems,
      }),
    [result?.unfilled_gaps, result?.requirement_matches, content.stories, vaultItems],
  );

  const hasJdOrValues = Boolean(app.job_text?.trim() || savedValues.trim());
  const showTwoWaySection = visibility.showTwoWay && (hasCraftedNotes || hasJdOrValues);
  const showCurveballSection = visibility.showCurveballs && (hasCraftedNotes || vaultItems.length > 0);
  const canCopy = hasCraftedNotes;
  const askedVisibleCount = twoWayQuestions.filter((q) => askedIds.has(q.id)).length;
  const valuesDirty = draftValues.trim() !== savedValues.trim();

  const toggleAsked = (questionId: string) => {
    setAskedIds((prev) => {
      const next = new Set(prev);
      if (next.has(questionId)) next.delete(questionId);
      else next.add(questionId);
      return next;
    });
  };

  const handleSaveValues = async () => {
    if (savingValues) return;
    setSavingValues(true);
    setValuesError(null);
    setValuesSavedMsg(null);
    const cleaned = draftValues.trim().slice(0, COMPANY_VALUES_MAX);
    try {
      const updated = await updateApplication(app.id, { company_values: cleaned });
      if (unmountedRef.current) return;
      const committed = updated.company_values ?? cleaned;
      setDraftValues(committed);
      setSavedValues(committed);
      setValuesSavedMsg("Saved. Re-craft this chapter to update value link-backs.");
      onApplicationUpdated?.({
        id: updated.id,
        company_values: committed,
        updated_at: updated.updated_at,
      });
    } catch (err) {
      if (!unmountedRef.current) {
        setValuesError(err instanceof Error ? err.message : "Could not save company values.");
      }
    } finally {
      if (!unmountedRef.current) {
        setSavingValues(false);
      }
    }
  };

  const runScore = clampPercent(latestRun?.score);
  const runTimestamp =
    latestRun && isValidTimestamp(latestRun.created_at) ? latestRun.created_at : null;

  const handleCopy = async () => {
    if (!canCopy) return;
    setCopyError(null);
    if (typeof navigator === "undefined" || !navigator.clipboard?.writeText) {
      setCopyError("Clipboard access is unavailable in this browser view.");
      return;
    }
    try {
      await navigator.clipboard.writeText(
        formatCopyPayload({
          roleTitle,
          round: selectedRound,
          content,
          visibleStories,
          companyValues: savedValues,
          twoWayQuestions,
          askedQuestionIds: askedIds,
          curveballs,
        }),
      );
      if (unmountedRef.current) return;
      setCopied(true);
      if (copyTimerRef.current !== null) {
        window.clearTimeout(copyTimerRef.current);
      }
      copyTimerRef.current = window.setTimeout(() => {
        copyTimerRef.current = null;
        if (!unmountedRef.current) {
          setCopied(false);
        }
      }, 1800);
    } catch {
      if (!unmountedRef.current) {
        setCopyError("Could not copy talking points. Check clipboard permissions.");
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
      popupClassName="p-0 max-w-2xl w-[min(100vw-1.5rem,42rem)] max-h-[85dvh] flex flex-col overflow-hidden"
    >
      <header className="shrink-0 flex items-start justify-between gap-3 px-5 py-4 border-b border-line bg-surface">
        <div className="min-w-0 space-y-1">
          <h2
            id={titleId}
            className="font-serif text-[18px] font-semibold text-ink leading-snug [overflow-wrap:anywhere]"
          >
            {roleTitle}
          </h2>
          <div className="flex flex-wrap items-center gap-x-3 gap-y-1 text-[13px] text-ink-3">
            <span>Interview pocket card</span>
            {runTimestamp !== null && (
              <span className="tabular-nums">Tailored {formatTimestamp(runTimestamp)}</span>
            )}
            {runScore !== null && (
              <span className="tabular-nums">Fit {runScore}/100</span>
            )}
          </div>
        </div>
        <button
          ref={closeBtnRef}
          type="button"
          onClick={onClose}
          aria-label="Close interview pocket card"
          className="w-9 h-9 shrink-0 flex items-center justify-center rounded-sm2 text-ink-3 [@media(hover:hover)_and_(pointer:fine)]:hover:text-ink [@media(hover:hover)_and_(pointer:fine)]:hover:bg-raised-hover press-scale cursor-pointer"
        >
          <X weight="bold" className="w-4 h-4" aria-hidden="true" />
        </button>
      </header>

      <Tabs.Root
        value={selectedRound}
        onValueChange={(val) => setSelectedRound(val as InterviewRound)}
        className="flex-1 min-h-0 flex flex-col overflow-hidden"
      >
        <div className="shrink-0 px-5 py-3 border-b border-line bg-surface">
          <Tabs.List
            aria-label="Interview round focus"
            className="flex flex-wrap items-center gap-1.5"
          >
            {INTERVIEW_ROUND_TABS.map((tab) => (
              <Tabs.Tab
                key={tab.id}
                value={tab.id}
                className="min-h-9 px-3 rounded-full border text-[13px] font-medium whitespace-nowrap transition-colors duration-[160ms] ease-[var(--ease-out)] motion-reduce:transition-none cursor-pointer border-line bg-raised text-ink-2 [@media(hover:hover)_and_(pointer:fine)]:hover:text-ink [@media(hover:hover)_and_(pointer:fine)]:hover:bg-raised-hover aria-selected:bg-accent-tint aria-selected:border-accent/35 aria-selected:text-accent aria-selected:font-semibold"
              >
                {tab.label}
              </Tabs.Tab>
            ))}
          </Tabs.List>
        </div>

        <Tabs.Panel
          value={selectedRound}
          className="flex-1 min-h-0 overflow-y-auto overscroll-contain px-5 py-5 space-y-6 focus-visible:outline-2 focus-visible:outline-offset-[-2px] focus-visible:outline-accent"
        >
        <div className="rounded-md2 bg-inset border border-line px-3.5 py-2.5 space-y-1 max-w-[65ch]">
          <p className="text-[13px] font-semibold text-ink">{roundGuide.summary}</p>
          <p className="text-[13px] text-ink-2 leading-relaxed">{roundGuide.watchFor}</p>
        </div>

        <Collapsible.Root
          open={valuesOpen}
          onOpenChange={setValuesOpen}
          className="rounded-md2 border border-line bg-inset px-3.5 py-2.5"
        >
          <Collapsible.Trigger className="group w-full flex items-center justify-between gap-2 min-h-9 text-left text-[13px] font-semibold text-ink cursor-pointer">
            <span className="inline-flex items-center gap-1.5">
              <CaretRight
                weight="bold"
                aria-hidden="true"
                className="w-3.5 h-3.5 text-ink-3 transition-transform duration-[180ms] ease-[var(--ease-out)] motion-reduce:transition-none group-aria-expanded:rotate-90"
              />
              <span>Company values &amp; culture notes</span>
            </span>
            <span className="text-ink-3 font-normal">
              {savedValues.trim() ? "Saved" : valuesOpen ? "Hide" : "Optional"}
            </span>
          </Collapsible.Trigger>
          <CantoCollapsiblePanel id={`${valuesId}-panel`}>
            <div className="space-y-2.5 pt-2.5 mt-2 border-t border-line">
              <div className="flex items-baseline justify-between gap-2">
                <label htmlFor={valuesId} className="text-[13px] font-medium text-ink-2">
                  Paste this company&apos;s published values or team principles
                </label>
                <span className="text-[13px] text-ink-3 tabular-nums shrink-0">
                  {formatInt(draftValues.length)} / {formatInt(COMPANY_VALUES_MAX)}
                </span>
              </div>
              <textarea
                id={valuesId}
                rows={3}
                maxLength={COMPANY_VALUES_MAX}
                disabled={savingValues}
                value={draftValues}
                onChange={(e) => {
                  setDraftValues(e.target.value);
                  if (valuesSavedMsg) setValuesSavedMsg(null);
                  if (valuesError) setValuesError(null);
                }}
                placeholder="e.g., Ownership, customer focus, low ego, bias to ship small"
                className="input leading-relaxed"
              />
              <div className="flex flex-wrap items-center gap-2">
                <button
                  type="button"
                  disabled={savingValues || !valuesDirty}
                  onClick={() => void handleSaveValues()}
                  className="btn btn-secondary btn-sm min-h-9"
                >
                  {savingValues ? "Saving..." : "Save values"}
                </button>
                <span className="text-[13px] text-ink-3">
                  Saved values carry into link-backs when you re-craft this chapter.
                </span>
              </div>
              {valuesError && (
                <p role="alert" className="text-[13px] text-danger">
                  {valuesError}
                </p>
              )}
              {valuesSavedMsg && (
                <p role="status" className="text-[13px] text-ok">
                  {valuesSavedMsg}
                </p>
              )}
            </div>
          </CantoCollapsiblePanel>
        </Collapsible.Root>

        {!hasCraftedNotes && (
          <div className="py-4 space-y-2 max-w-[65ch]">
            <p className="text-[15px] font-semibold text-ink">
              No interview notes for this chapter yet
            </p>
            <p className="text-[13px] text-ink-2 leading-relaxed">
              Craft this chapter in Craft to prepare your 60-90s pitch, STAR stories, and spoken talking points here.
            </p>
          </div>
        )}

        {visibility.showPitch && content.pitch && (
          <section className="space-y-2">
            <h3 className="text-[13px] font-semibold text-accent">
              60-90s Tell me about yourself pitch
            </h3>
            <div className="space-y-2.5 max-w-[65ch]">
              {content.pitch.split("\n\n").map((paragraph, idx) => (
                <p key={`pitch-${idx}`} className="text-[15px] text-ink leading-relaxed">
                  {paragraph}
                </p>
              ))}
            </div>
          </section>
        )}

        {visibility.showWhy && content.whyAnswers.length > 0 && (
          <section className="pt-5 border-t border-line space-y-3">
            <h3 className="text-[13px] font-semibold text-accent">
              Why this company &amp; role?
            </h3>
            <ul className="divide-y divide-line">
              {content.whyAnswers.map((item, idx) => (
                <li key={`why-${idx}`} className="py-3 first:pt-0 last:pb-0 space-y-1 max-w-[65ch]">
                  <p className="text-[13px] font-semibold text-ink [overflow-wrap:anywhere]">
                    {item.question}
                  </p>
                  <p className="text-[15px] text-ink-2 leading-relaxed [overflow-wrap:anywhere]">
                    {item.answer}
                  </p>
                </li>
              ))}
            </ul>
          </section>
        )}

        {visibility.showStories && visibleStories.length > 0 && (
          <section className="pt-5 border-t border-line space-y-4">
            <div className="flex flex-wrap items-baseline justify-between gap-2">
              <h3 className="text-[13px] font-semibold text-ink-2">
                STAR story bank
              </h3>
              {selectedRound !== "all" && content.stories.length > visibleStories.length && (
                <span className="text-[13px] text-ink-3 tabular-nums">
                  Top {visibleStories.length} of {content.stories.length} for {roundGuide.label.toLowerCase()}
                </span>
              )}
            </div>
            <div className="divide-y divide-line">
              {visibleStories.map((story, idx) => (
                <div key={`story-${idx}`} className="py-5 first:pt-0 last:pb-0 space-y-2.5 max-w-[65ch]">
                  <div className="flex flex-wrap items-baseline justify-between gap-2">
                    <h4 className="text-[15px] font-semibold text-ink [overflow-wrap:anywhere]">
                      {story.title}
                    </h4>
                    {story.useFor && (
                      <span className="text-[13px] text-gold font-medium [overflow-wrap:anywhere]">
                        Use for: {story.useFor}
                      </span>
                    )}
                  </div>
                  {(() => {
                    const labeledRows = (
                      [
                        ["S", story.situation, "neutral"],
                        ["T", story.task, "neutral"],
                        ["A", story.action, "neutral"],
                        ["R", story.result, "ok"],
                        ["Reflection", story.reflection, "neutral"],
                        ["Link back", story.linkBack, "accent"],
                      ] as const
                    ).filter(([, value]) => Boolean(value));
                    return (
                      <>
                        {labeledRows.length > 0 && (
                          <dl className="grid grid-cols-[88px_1fr] gap-x-3 gap-y-2 text-[13px] leading-relaxed">
                            {labeledRows.map(([label, value, tone]) => (
                              <Fragment key={label}>
                                <dt
                                  className={`font-semibold ${
                                    tone === "ok"
                                      ? "text-ok"
                                      : tone === "accent"
                                        ? "text-accent"
                                        : "text-ink-2"
                                  }`}
                                >
                                  {label}
                                </dt>
                                <dd
                                  className={`min-w-0 ${
                                    tone === "ok" || tone === "accent" ? "text-ink" : "text-ink-2"
                                  } [overflow-wrap:anywhere]`}
                                >
                                  {value}
                                </dd>
                              </Fragment>
                            ))}
                          </dl>
                        )}
                        {story.extraNotes.length > 0 && (
                          <div className="space-y-1 text-[13px] leading-relaxed text-ink-2">
                            {story.extraNotes.map((note, noteIdx) => (
                              <p key={`extra-${noteIdx}`} className="[overflow-wrap:anywhere]">
                                {note}
                              </p>
                            ))}
                          </div>
                        )}
                      </>
                    );
                  })()}
                </div>
              ))}
            </div>
          </section>
        )}

        {visibility.showTalkingPoints && content.talkingPoints.length > 0 && (
          <section className="pt-5 border-t border-line space-y-3">
            <h3 className="text-[13px] font-semibold text-ink-2">
              Bullet talking points
            </h3>
            <ul className="divide-y divide-line">
              {content.talkingPoints.map((tp, idx) => (
                <li key={`tp-${idx}`} className="py-3 first:pt-0 last:pb-0 space-y-1 max-w-[65ch]">
                  <p className="text-[13px] font-semibold text-ink [overflow-wrap:anywhere]">
                    {tp.bullet_excerpt}
                  </p>
                  <p className="text-[15px] text-ink-2 leading-relaxed [overflow-wrap:anywhere]">
                    {tp.talking_point}
                  </p>
                </li>
              ))}
            </ul>
          </section>
        )}

        {showTwoWaySection && twoWayQuestions.length > 0 && (
          <section className="pt-5 border-t border-line space-y-3" aria-label="Questions to ask them">
            <div className="flex flex-wrap items-baseline justify-between gap-2">
              <h3 className="text-[13px] font-semibold text-accent">
                Questions to ask them
              </h3>
              <span className="text-[13px] text-ink-3 tabular-nums">
                {askedVisibleCount} / {twoWayQuestions.length} asked
              </span>
            </div>
            <ul className="divide-y divide-line">
              {twoWayQuestions.map((item) => {
                const checked = askedIds.has(item.id);
                return (
                  <li key={item.id} className="py-2 first:pt-0 last:pb-0">
                    <label className="flex items-start gap-3 min-h-10 py-1.5 cursor-pointer">
                      <input
                        type="checkbox"
                        checked={checked}
                        onChange={() => toggleAsked(item.id)}
                        className="mt-1 w-4 h-4 shrink-0 accent-[var(--accent)] rounded-sm cursor-pointer"
                      />
                      <span className="min-w-0 space-y-0.5 max-w-[65ch]">
                        <span
                          className={`block text-[15px] leading-snug [overflow-wrap:anywhere] ${
                            checked ? "text-ink-3 line-through" : "text-ink"
                          }`}
                        >
                          {item.question}
                        </span>
                        <span className="block text-[13px] text-ink-3 leading-snug [overflow-wrap:anywhere]">
                          {item.signal}
                        </span>
                      </span>
                    </label>
                  </li>
                );
              })}
            </ul>
          </section>
        )}

        {showCurveballSection && curveballs.length > 0 && (
          <section className="pt-5 border-t border-line space-y-3" aria-label="Curveball recovery anchors">
            <h3 className="text-[13px] font-semibold text-gold">
              Curveball recovery anchors
            </h3>
            <ul className="divide-y divide-line">
              {curveballs.map((item) => (
                <li key={item.id} className="py-3.5 first:pt-0 last:pb-0 space-y-1.5 max-w-[65ch]">
                  <p className="text-[15px] font-semibold text-ink [overflow-wrap:anywhere]">
                    {item.prompt}
                  </p>
                  <p className="text-[13px] text-ink-2 leading-relaxed [overflow-wrap:anywhere]">
                    <span className="font-semibold text-ink">Honest boundary:</span> {item.honestBoundary}
                  </p>
                  <p className="text-[13px] text-ink-2 leading-relaxed [overflow-wrap:anywhere]">
                    <span className="font-semibold text-accent">Closest real proof:</span> {item.proofTitle}. {item.proofSnippet}
                  </p>
                  <p className="text-[13px] text-ink-3 leading-relaxed [overflow-wrap:anywhere]">
                    {item.bridgeLine}
                  </p>
                </li>
              ))}
            </ul>
          </section>
        )}

        {content.plainNotes.length > 0 && (
          <section className="pt-5 border-t border-line space-y-2.5 max-w-[65ch]">
            <h3 className="text-[13px] font-semibold text-ink-2">Interview notes</h3>
            <div className="space-y-2">
              {content.plainNotes.map((line, idx) => (
                <p key={`plain-${idx}`} className="text-[15px] text-ink-2 leading-relaxed [overflow-wrap:anywhere]">
                  {line}
                </p>
              ))}
            </div>
          </section>
        )}
        </Tabs.Panel>
      </Tabs.Root>

      <footer className="shrink-0 flex flex-wrap items-center justify-between gap-2 px-5 py-3.5 border-t border-line bg-surface">
        <div className="min-w-0 flex-1">
          {copyError && (
            <p role="alert" className="inline-flex items-start gap-1.5 text-[13px] text-danger leading-snug">
              <WarningCircle weight="bold" className="w-4 h-4 shrink-0 mt-0.5" aria-hidden="true" />
              <span>{copyError}</span>
            </p>
          )}
        </div>
        <div className="flex flex-wrap items-center gap-2 ml-auto">
          {onOpenDebrief && (
            <button
              type="button"
              onClick={() => onOpenDebrief(app)}
              className="btn btn-secondary min-h-10 px-3"
            >
              Post-interview notes
            </button>
          )}
          <button type="button" onClick={onClose} className="btn btn-ghost min-h-10 px-3">
            Close
          </button>
          {canCopy && (
            <button
              type="button"
              onClick={() => void handleCopy()}
              className="btn btn-primary min-h-10 px-4"
            >
              {copied ? (
                <>
                  <Check weight="bold" className="w-3.5 h-3.5" aria-hidden="true" />
                  <span>Copied</span>
                </>
              ) : (
                <>
                  <Copy weight="regular" className="w-3.5 h-3.5" aria-hidden="true" />
                  <span>Copy talking points</span>
                </>
              )}
            </button>
          )}
        </div>
      </footer>
    </CantoDialog>
  );
};

export default InterviewPocketModal;
