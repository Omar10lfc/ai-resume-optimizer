import {
  useCallback,
  useEffect,
  useId,
  useMemo,
  useRef,
  useState,
  type FC,
} from "react";
import { Check, Copy, WarningCircle, X } from "@phosphor-icons/react";
import { clampPercent, formatTimestamp } from "../lib/format";
import { useFocusTrap } from "../lib/useFocusTrap";
import type { ApplicationDetail, BulletTalkingPoint } from "../types";

export interface InterviewPocketModalProps {
  app: ApplicationDetail | null;
  onClose: () => void;
}

interface PocketStarStory {
  title: string;
  useFor: string;
  situation: string;
  task: string;
  action: string;
  result: string;
  extraNotes: string[];
}

interface PocketContent {
  pitch: string;
  stories: PocketStarStory[];
  talkingPoints: BulletTalkingPoint[];
  plainNotes: string[];
}

type StarFieldKey = "useFor" | "situation" | "task" | "action" | "result";

const STAR_FIELD_PATTERNS: ReadonlyArray<readonly [StarFieldKey, RegExp]> = [
  ["useFor", /^(?:[-*]\s*)?(?:\*\*Use for:?\*\*\s*(?::|-|\u2013|\u2014)?|Use for:)\s*(.+)$/i],
  ["situation", /^(?:[-*]\s*)?(?:\*\*(?:S|Situation):?\*\*\s*(?::|-|\u2013|\u2014)?|(?:S|Situation):)\s*(.+)$/i],
  ["task", /^(?:[-*]\s*)?(?:\*\*(?:T|Task):?\*\*\s*(?::|-|\u2013|\u2014)?|(?:T|Task):)\s*(.+)$/i],
  ["action", /^(?:[-*]\s*)?(?:\*\*(?:A|Action):?\*\*\s*(?::|-|\u2013|\u2014)?|(?:A|Action):)\s*(.+)$/i],
  ["result", /^(?:[-*]\s*)?(?:\*\*(?:R|Result):?\*\*\s*(?::|-|\u2013|\u2014)?|(?:R|Result):)\s*(.+)$/i],
];

function sanitizePocketText(text: string): string {
  return (text || "")
    .replace(/\u2014/g, ", ")
    .replace(/ \u2013 /g, ", ")
    .replace(/\u2013/g, "-")
    .replace(/\s+/g, " ")
    .trim();
}

function stripInlineFormatting(text: string): string {
  return sanitizePocketText(
    (text || "")
      .replace(/\[([^\]]+)\]\([^)]*\)/g, "$1")
      .replace(/\*\*|__|[*`]/g, ""),
  );
}

function isValidTimestamp(unixSeconds: number | null | undefined): unixSeconds is number {
  return typeof unixSeconds === "number" && Number.isFinite(unixSeconds) && unixSeconds > 86400;
}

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

function parseStarStoryBank(text: string): PocketStarStory[] {
  if (!text || !text.trim()) return [];
  const lines = text.split(/\r?\n/);
  const startIdx = lines.findIndex((line) =>
    /^\s*#{2,3}\s+STAR Story Bank\b/i.test(line),
  );
  if (startIdx < 0) return [];

  const stories: PocketStarStory[] = [];
  let current: PocketStarStory | null = null;

  const flush = () => {
    if (!current) return;
    if (
      current.situation ||
      current.task ||
      current.action ||
      current.result ||
      current.extraNotes.length > 0
    ) {
      stories.push(current);
    }
    current = null;
  };

  for (let i = startIdx + 1; i < lines.length; i++) {
    const raw = lines[i].trim();
    if (/^#{1,2}\s+/.test(raw) && !/STAR Story Bank/i.test(raw)) {
      break;
    }
    if (!raw) continue;

    const boldHeader = raw.match(
      /^(?:[-*]|\d+[.)]|#{3,4})?\s*\*\*Story(?:\s+\d+)?\s*:?\s*(.+?)\*\*(.*)$/i,
    );
    const headingHeader = !boldHeader
      ? raw.match(/^#{3,4}\s+Story(?:\s+\d+)?\s*:?\s*(.+)$/i)
      : null;

    if (boldHeader || headingHeader) {
      flush();
      const rawTitle = (boldHeader ? boldHeader[1] : headingHeader![1])
        .replace(/:\s*$/, "")
        .trim();
      const trailing = (boldHeader ? boldHeader[2] : "")
        .replace(/^[\s:\-\u2013\u2014]+/, "")
        .trim();
      const useMatch = trailing.match(/^use for:\s*(.+)$/i);
      current = {
        title: stripInlineFormatting(rawTitle) || "STAR story",
        useFor: useMatch ? stripInlineFormatting(useMatch[1]) : "",
        situation: "",
        task: "",
        action: "",
        result: "",
        extraNotes: [],
      };
      continue;
    }

    if (!current) continue;

    let matchedField = false;
    for (const [key, pattern] of STAR_FIELD_PATTERNS) {
      const m = pattern.exec(raw);
      if (m) {
        const cleaned = stripInlineFormatting(m[1]);
        if (cleaned) current[key] = cleaned;
        matchedField = true;
        break;
      }
    }
    if (matchedField) continue;

    const plainLine = stripInlineFormatting(raw.replace(/^(?:[-*]|\d+[.)])\s+/, ""));
    if (plainLine) {
      current.extraNotes.push(plainLine);
    }
  }

  flush();
  return stories;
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

function buildPocketContent(
  interviewText: string,
  structuredTalkingPoints?: BulletTalkingPoint[],
): PocketContent {
  const pitch = parsePitchSection(interviewText);
  const stories = parseStarStoryBank(interviewText);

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
  if (!pitch && stories.length === 0 && talkingPoints.length === 0 && interviewText.trim()) {
    plainNotes = interviewText
      .split(/\r?\n/)
      .map((line) => stripInlineFormatting(line.replace(/^\s*#{1,6}\s+/, "")))
      .filter(Boolean);
  }

  return { pitch, stories, talkingPoints, plainNotes };
}

function formatCopyPayload(roleTitle: string, content: PocketContent): string {
  const sections: string[] = [roleTitle];

  if (content.pitch) {
    sections.push(`60-90s Tell me about yourself pitch\n${content.pitch}`);
  }

  if (content.stories.length > 0) {
    const storyText = content.stories
      .map((story) => {
        const lines = [story.useFor ? `${story.title} (Use for: ${story.useFor})` : story.title];
        if (story.situation) lines.push(`S: ${story.situation}`);
        if (story.task) lines.push(`T: ${story.task}`);
        if (story.action) lines.push(`A: ${story.action}`);
        if (story.result) lines.push(`R: ${story.result}`);
        for (const extra of story.extraNotes) lines.push(extra);
        return lines.join("\n");
      })
      .join("\n\n");
    sections.push(`STAR Story Bank\n${storyText}`);
  }

  if (content.talkingPoints.length > 0) {
    const tpText = content.talkingPoints
      .map((tp) => `- ${tp.bullet_excerpt}: ${tp.talking_point}`)
      .join("\n");
    sections.push(`Bullet talking points\n${tpText}`);
  }

  if (content.plainNotes.length > 0) {
    sections.push(`Interview notes\n${content.plainNotes.join("\n")}`);
  }

  return sections.join("\n\n");
}

export const InterviewPocketModal: FC<InterviewPocketModalProps> = ({ app, onClose }) => {
  if (app === null) return null;
  return <InterviewPocketDialog key={app.id} app={app} onClose={onClose} />;
};

const InterviewPocketDialog: FC<{
  app: ApplicationDetail;
  onClose: () => void;
}> = ({ app, onClose }) => {
  const titleId = useId();
  const [leaving, setLeaving] = useState(false);
  const [copied, setCopied] = useState(false);
  const [copyError, setCopyError] = useState<string | null>(null);

  const dialogRef = useRef<HTMLDivElement>(null);
  const closeBtnRef = useRef<HTMLButtonElement>(null);
  const leavingRef = useRef(false);
  const unmountedRef = useRef(false);
  const closeTimerRef = useRef<number | null>(null);
  const copyTimerRef = useRef<number | null>(null);
  const onCloseRef = useRef(onClose);

  useEffect(() => {
    onCloseRef.current = onClose;
  }, [onClose]);

  useEffect(() => {
    unmountedRef.current = false;
    return () => {
      unmountedRef.current = true;
      if (closeTimerRef.current !== null) window.clearTimeout(closeTimerRef.current);
      if (copyTimerRef.current !== null) window.clearTimeout(copyTimerRef.current);
    };
  }, []);

  const requestClose = useCallback(() => {
    if (leavingRef.current) return;
    leavingRef.current = true;
    setLeaving(true);
    if (closeTimerRef.current !== null) {
      window.clearTimeout(closeTimerRef.current);
    }
    closeTimerRef.current = window.setTimeout(() => {
      closeTimerRef.current = null;
      if (!unmountedRef.current) {
        onCloseRef.current();
      }
    }, 160);
  }, []);

  useFocusTrap(true, dialogRef, requestClose, closeBtnRef);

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

  const hasContent = Boolean(
    content.pitch ||
      content.stories.length > 0 ||
      content.talkingPoints.length > 0 ||
      content.plainNotes.length > 0,
  );

  const runScore = clampPercent(latestRun?.score);
  const runTimestamp =
    latestRun && isValidTimestamp(latestRun.created_at) ? latestRun.created_at : null;

  const handleCopy = async () => {
    if (!hasContent) return;
    setCopyError(null);
    if (typeof navigator === "undefined" || !navigator.clipboard?.writeText) {
      setCopyError("Clipboard access is unavailable in this browser view.");
      return;
    }
    try {
      await navigator.clipboard.writeText(formatCopyPayload(roleTitle, content));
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
    <div className="fixed inset-0 z-50 flex items-center justify-center p-3 sm:p-5">
      <div
        aria-hidden="true"
        onClick={requestClose}
        data-leaving={leaving ? "true" : undefined}
        className="modal-backdrop fixed inset-0 bg-black/50 backdrop-blur-[2px]"
      />
      <div
        ref={dialogRef}
        role="dialog"
        aria-modal="true"
        aria-labelledby={titleId}
        tabIndex={-1}
        data-leaving={leaving ? "true" : undefined}
        className="modal-panel relative z-10 max-w-2xl w-full max-h-[85dvh] flex flex-col bg-surface border border-line rounded-lg2 shadow-pop overflow-hidden"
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
            onClick={requestClose}
            aria-label="Close interview pocket card"
            className="w-9 h-9 shrink-0 flex items-center justify-center rounded-sm2 text-ink-3 [@media(hover:hover)_and_(pointer:fine)]:hover:text-ink [@media(hover:hover)_and_(pointer:fine)]:hover:bg-raised-hover press-scale cursor-pointer"
          >
            <X weight="bold" className="w-4 h-4" aria-hidden="true" />
          </button>
        </header>

        <div className="flex-1 min-h-0 overflow-y-auto overscroll-contain px-5 py-5 space-y-6">
          {!hasContent ? (
            <div className="py-6 space-y-2 max-w-[65ch]">
              <p className="text-[15px] font-semibold text-ink">
                No interview notes for this chapter yet
              </p>
              <p className="text-[13px] text-ink-2 leading-relaxed">
                Craft this chapter in Craft to prepare your 60-90s pitch, STAR stories, and spoken talking points here.
              </p>
            </div>
          ) : (
            <>
              {content.pitch && (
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

              {content.stories.length > 0 && (
                <section className={content.pitch ? "pt-5 border-t border-line space-y-4" : "space-y-4"}>
                  <h3 className="text-[13px] font-semibold text-ink-2">
                    STAR story bank
                  </h3>
                  <div className="divide-y divide-line">
                    {content.stories.map((story, idx) => (
                      <div key={`story-${idx}`} className="py-3.5 first:pt-0 last:pb-0 space-y-2 max-w-[65ch]">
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
                        <dl className="space-y-1.5 text-[13px] leading-relaxed">
                          {(
                            [
                              ["S", story.situation, false],
                              ["T", story.task, false],
                              ["A", story.action, false],
                              ["R", story.result, true],
                            ] as const
                          ).map(([label, value, highlight]) =>
                            value ? (
                              <div key={label} className="flex gap-2">
                                <dt
                                  className={`font-semibold shrink-0 ${
                                    highlight ? "text-ok" : "text-ink-2"
                                  }`}
                                >
                                  {label}
                                </dt>
                                <dd
                                  className={`${
                                    highlight ? "text-ink" : "text-ink-2"
                                  } [overflow-wrap:anywhere]`}
                                >
                                  {value}
                                </dd>
                              </div>
                            ) : null,
                          )}
                          {story.extraNotes.map((note, noteIdx) => (
                            <div key={`extra-${noteIdx}`} className="text-ink-2 [overflow-wrap:anywhere]">
                              {note}
                            </div>
                          ))}
                        </dl>
                      </div>
                    ))}
                  </div>
                </section>
              )}

              {content.talkingPoints.length > 0 && (
                <section
                  className={
                    content.pitch || content.stories.length > 0
                      ? "pt-5 border-t border-line space-y-3"
                      : "space-y-3"
                  }
                >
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

              {content.plainNotes.length > 0 && (
                <section className="space-y-2.5 max-w-[65ch]">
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
            </>
          )}
        </div>

        <footer className="shrink-0 flex flex-wrap items-center justify-between gap-2 px-5 py-3.5 border-t border-line bg-surface">
          <div className="min-w-0 flex-1">
            {copyError && (
              <p role="alert" className="inline-flex items-start gap-1.5 text-[13px] text-danger leading-snug">
                <WarningCircle weight="bold" className="w-4 h-4 shrink-0 mt-0.5" aria-hidden="true" />
                <span>{copyError}</span>
              </p>
            )}
          </div>
          <div className="flex items-center gap-2 ml-auto">
            <button type="button" onClick={requestClose} className="btn btn-ghost btn-sm min-h-9">
              Close
            </button>
            {hasContent && (
              <button
                type="button"
                onClick={() => void handleCopy()}
                className="btn btn-primary btn-sm min-h-9"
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
      </div>
    </div>
  );
};

export default InterviewPocketModal;
