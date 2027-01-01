import React, { useCallback, useEffect, useId, useMemo, useRef, useState } from "react";
import { BookmarkSimple, CaretRight, Check, Copy, Lightbulb } from "@phosphor-icons/react";
import { fetchProtectedBlobUrl } from "../api";
import {
  buildBulletAnnotationMap,
  lookupBulletAnnotation,
  parseInlineSegments,
  parseResumeBlocks,
  type BulletAnnotation,
  type InlineSegment,
} from "../lib/authorship";
import type { OptimizationResult } from "../types";

export interface AuthorshipSheetProps {
  result: OptimizationResult;
  resumeHtmlUrl?: string | null;
  useAuthFetch?: boolean;
  /** Optional inline before/after diff panel rendered when the user switches to Diff mode. */
  diffPanel?: React.ReactNode;
}

function renderInlineContent(
  text: string,
  keyPrefix: string,
  options?: { interactiveLinks?: boolean },
): React.ReactNode {
  const interactiveLinks = options?.interactiveLinks ?? true;
  const segments = parseInlineSegments(text);
  return segments.map((seg, idx) => {
    const key = `${keyPrefix}-${idx}`;
    switch (seg.type) {
      case "strong":
        return (
          <strong key={key} className="font-semibold text-ink">
            {seg.text}
          </strong>
        );
      case "em":
        return (
          <em key={key} className="italic">
            {seg.text}
          </em>
        );
      case "code":
        return (
          <code
            key={key}
            className="font-sans text-[13px] px-1.5 py-0.5 rounded-sm2 bg-inset text-ink border border-line [overflow-wrap:anywhere]"
          >
            {seg.text}
          </code>
        );
      case "link":
        if (!interactiveLinks) {
          return (
            <span
              key={key}
              className="text-accent underline underline-offset-2 [overflow-wrap:anywhere]"
            >
              {seg.text}
            </span>
          );
        }
        return (
          <a
            key={key}
            href={seg.href}
            target="_blank"
            rel="noreferrer noopener"
            onClick={(e) => e.stopPropagation()}
            className="text-accent underline underline-offset-2 [@media(hover:hover)_and_(pointer:fine)]:hover:text-accent-strong [overflow-wrap:anywhere]"
          >
            {seg.text}
          </a>
        );
      default:
        return <React.Fragment key={key}>{seg.text}</React.Fragment>;
    }
  });
}

function indicatorToneClass(annotation: BulletAnnotation): string {
  if (annotation.vaultTitle) return "bg-gold-mark";
  if (annotation.status === "unchanged") return "bg-line-strong";
  return "bg-accent";
}

function originToneClass(annotation: BulletAnnotation): string {
  if (annotation.vaultTitle) return "text-gold";
  if (annotation.status === "unchanged") return "text-ink-2";
  return "text-accent";
}

export const AuthorshipSheet: React.FC<AuthorshipSheetProps> = ({
  result,
  resumeHtmlUrl = null,
  useAuthFetch = false,
  diffPanel = null,
}) => {
  const baseId = useId();
  const sessionKey = result.session || "__default__";
  const [viewModeBySession, setViewModeBySession] = useState<
    Record<string, "sheet" | "diff" | "preview">
  >({});
  const [openBulletsBySession, setOpenBulletsBySession] = useState<Record<string, boolean>>({});
  const [copied, setCopied] = useState(false);
  const copyTimerRef = useRef<ReturnType<typeof setTimeout> | null>(null);

  const [authPreview, setAuthPreview] = useState<{ src: string; blobUrl: string } | null>(null);
  const [previewError, setPreviewError] = useState<{ src: string; message: string } | null>(null);

  useEffect(() => {
    return () => {
      if (copyTimerRef.current !== null) {
        clearTimeout(copyTimerRef.current);
      }
    };
  }, []);

  const viewMode = viewModeBySession[sessionKey] ?? "sheet";
  const previewUrl = resumeHtmlUrl && resumeHtmlUrl.trim() ? resumeHtmlUrl.trim() : null;
  const hasDiff = Boolean(diffPanel);
  const showingPreview = viewMode === "preview" && Boolean(previewUrl);
  const showingDiff = viewMode === "diff" && hasDiff;
  const showModeToggle = Boolean(previewUrl || hasDiff);

  const activeAuthPreviewUrl =
    previewUrl && authPreview?.src === previewUrl ? authPreview.blobUrl : null;
  const activePreviewError =
    previewUrl && previewError?.src === previewUrl ? previewError.message : null;

  useEffect(() => {
    if (!showingPreview || !previewUrl || !useAuthFetch) return;
    let revokePreview: (() => void) | null = null;
    let cancelled = false;
    void fetchProtectedBlobUrl(previewUrl)
      .then(({ blobUrl, revoke }) => {
        if (cancelled) {
          revoke();
          return;
        }
        revokePreview = revoke;
        setPreviewError(null);
        setAuthPreview({ src: previewUrl, blobUrl });
      })
      .catch((err) => {
        if (!cancelled) {
          setAuthPreview(null);
          setPreviewError({
            src: previewUrl,
            message: err instanceof Error ? err.message : "Failed to load print preview.",
          });
        }
      });
    return () => {
      cancelled = true;
      revokePreview?.();
    };
  }, [showingPreview, previewUrl, useAuthFetch]);

  const blocks = useMemo(
    () => parseResumeBlocks(result.optimized_resume),
    [result.optimized_resume],
  );
  const annotationMap = useMemo(() => buildBulletAnnotationMap(result), [result]);
  const hasAnnotations = annotationMap.size > 0;

  const handleCopyResume = useCallback(() => {
    if (typeof navigator === "undefined" || !navigator.clipboard) return;
    void navigator.clipboard.writeText(result.optimized_resume).then(
      () => {
        setCopied(true);
        if (copyTimerRef.current !== null) {
          clearTimeout(copyTimerRef.current);
        }
        copyTimerRef.current = setTimeout(() => setCopied(false), 2000);
      },
      () => {
        // Clipboard permission may be restricted in embedded views.
      },
    );
  }, [result.optimized_resume]);

  const toggleBullet = useCallback(
    (bulletKey: string) => {
      const scopedKey = `${sessionKey}:${bulletKey}`;
      setOpenBulletsBySession((prev) => ({
        ...prev,
        [scopedKey]: !prev[scopedKey],
      }));
    },
    [sessionKey],
  );

  return (
    <article className="bg-surface border border-line rounded-lg2 p-5 sm:p-8 font-sans">
      <div className={showingDiff ? "w-full mx-auto" : "max-w-[65ch] mx-auto"}>
        <div className="flex flex-wrap items-center justify-between gap-3 pb-4 mb-6 border-b border-line">
          <p className="text-[13px] text-ink-3 leading-snug">
            {showingPreview
              ? "Print preview matching your exported PDF"
              : showingDiff
                ? "Before and after comparison against your original resume"
                : hasAnnotations
                  ? "Click any marked bullet to see its origin and interview talking point"
                  : "Tailored resume text"}
          </p>

          <div className="flex flex-wrap items-center gap-2 min-w-0 max-w-full">
            {showModeToggle && (
              <div
                className="inline-flex flex-wrap items-center gap-0.5 p-0.5 rounded-sm2 bg-inset border border-line max-w-full"
                role="group"
                aria-label="Resume view mode"
              >
                <button
                  type="button"
                  onClick={() =>
                    setViewModeBySession((prev) => ({ ...prev, [sessionKey]: "sheet" }))
                  }
                  aria-pressed={!showingPreview && !showingDiff}
                  className={`min-h-8 px-2.5 py-1 inline-flex items-center rounded-sm text-[13px] font-medium transition-colors duration-[160ms] ease-[var(--ease-out)] motion-reduce:transition-none cursor-pointer ${
                    !showingPreview && !showingDiff
                      ? "bg-raised text-ink shadow-card"
                      : "text-ink-3 [@media(hover:hover)_and_(pointer:fine)]:hover:text-ink"
                  }`}
                >
                  Sheet
                </button>
                {hasDiff && (
                  <button
                    type="button"
                    onClick={() =>
                      setViewModeBySession((prev) => ({ ...prev, [sessionKey]: "diff" }))
                    }
                    aria-pressed={showingDiff}
                    className={`min-h-8 px-2.5 py-1 inline-flex items-center rounded-sm text-[13px] font-medium transition-colors duration-[160ms] ease-[var(--ease-out)] motion-reduce:transition-none cursor-pointer ${
                      showingDiff
                        ? "bg-raised text-ink shadow-card"
                        : "text-ink-3 [@media(hover:hover)_and_(pointer:fine)]:hover:text-ink"
                    }`}
                  >
                    Authorship diff
                  </button>
                )}
                {previewUrl && (
                  <button
                    type="button"
                    onClick={() =>
                      setViewModeBySession((prev) => ({ ...prev, [sessionKey]: "preview" }))
                    }
                    aria-pressed={showingPreview}
                    className={`min-h-8 px-2.5 py-1 inline-flex items-center rounded-sm text-[13px] font-medium transition-colors duration-[160ms] ease-[var(--ease-out)] motion-reduce:transition-none cursor-pointer ${
                      showingPreview
                        ? "bg-raised text-ink shadow-card"
                        : "text-ink-3 [@media(hover:hover)_and_(pointer:fine)]:hover:text-ink"
                    }`}
                  >
                    Print preview
                  </button>
                )}
              </div>
            )}

            {!showingPreview && !showingDiff && (
              <button
                type="button"
                onClick={handleCopyResume}
                className="btn btn-secondary btn-sm min-h-8"
              >
                {copied ? (
                  <>
                    <Check weight="bold" className="w-3.5 h-3.5 text-ok" aria-hidden="true" />
                    <span className="text-ok">Copied</span>
                  </>
                ) : (
                  <>
                    <Copy weight="regular" className="w-3.5 h-3.5" aria-hidden="true" />
                    <span>Copy text</span>
                  </>
                )}
              </button>
            )}
          </div>
        </div>

        {showingDiff ? (
          <div className="pt-1">{diffPanel}</div>
        ) : showingPreview ? (
          useAuthFetch && activePreviewError ? (
            <p role="alert" className="text-[13px] text-danger py-6 [overflow-wrap:anywhere]">
              {activePreviewError}
            </p>
          ) : useAuthFetch && !activeAuthPreviewUrl ? (
            <p role="status" className="text-[13px] text-ink-3 py-6">
              Loading print preview...
            </p>
          ) : (
            <iframe
              src={useAuthFetch ? activeAuthPreviewUrl! : previewUrl!}
              title="Print preview"
              sandbox=""
              loading="lazy"
              className="block mx-auto w-full max-w-[816px] aspect-[8.5/11] max-h-[80dvh] min-h-[420px] rounded-md2 bg-white border border-line"
            />
          )
        ) : (
          <div className="font-serif text-ink space-y-3.5">
            {blocks.map((block, blockIdx) => {
              if (block.type === "heading") {
                if (block.level === 1) {
                  return (
                    <h2
                      key={`h-${blockIdx}`}
                      className="text-[22px] font-semibold tracking-tight leading-tight text-ink pt-1 pb-2 border-b border-line [overflow-wrap:anywhere]"
                    >
                      {renderInlineContent(block.text, `h1-${blockIdx}`)}
                    </h2>
                  );
                }
                if (block.level === 2) {
                  return (
                    <h3
                      key={`h-${blockIdx}`}
                      className="text-[18px] font-semibold tracking-tight leading-snug text-ink pt-3 pb-1 border-b border-line [overflow-wrap:anywhere]"
                    >
                      {renderInlineContent(block.text, `h2-${blockIdx}`)}
                    </h3>
                  );
                }
                return (
                  <h4
                    key={`h-${blockIdx}`}
                    className="text-[16px] font-semibold leading-snug text-ink pt-2 [overflow-wrap:anywhere]"
                  >
                    {renderInlineContent(block.text, `h3-${blockIdx}`)}
                  </h4>
                );
              }

              if (block.type === "paragraph") {
                return (
                  <p
                    key={`p-${blockIdx}`}
                    className="text-[15px] leading-[1.6] text-ink-2 [overflow-wrap:anywhere]"
                  >
                    {renderInlineContent(block.text, `p-${blockIdx}`)}
                  </p>
                );
              }

              return (
                <ul key={`list-${blockIdx}`} className="space-y-1.5">
                  {block.items.map((itemText, itemIdx) => {
                    const rowKey = `${blockIdx}-${itemIdx}`;
                    const annotation = lookupBulletAnnotation(annotationMap, itemText);
                    if (!annotation) {
                      return (
                        <li
                          key={rowKey}
                          className="relative pl-4 text-[15px] leading-[1.6] text-ink [overflow-wrap:anywhere]"
                        >
                          <span
                            aria-hidden="true"
                            className="absolute left-0.5 top-[0.62em] w-1.5 h-1.5 rounded-full bg-line-strong"
                          />
                          {renderInlineContent(itemText, `plain-${rowKey}`)}
                        </li>
                      );
                    }

                    const isOpen = Boolean(openBulletsBySession[`${sessionKey}:${rowKey}`]);
                    const panelId = `${baseId}-bullet-${rowKey}`;
                    const bulletLinks = parseInlineSegments(itemText).filter(
                      (seg): seg is Extract<InlineSegment, { type: "link" }> => seg.type === "link",
                    );

                    return (
                      <li key={rowKey} className="rounded-md2">
                        <button
                          type="button"
                          aria-expanded={isOpen}
                          aria-controls={panelId}
                          onClick={() => toggleBullet(rowKey)}
                          className={`group w-full text-left flex items-start gap-2.5 px-2.5 py-2 -mx-2.5 rounded-md2 transition-[background-color,border-color,color,transform] duration-[160ms] ease-[var(--ease-out)] motion-reduce:transition-none cursor-pointer press-scale [@media(hover:hover)_and_(pointer:fine)]:hover:bg-raised-hover ${
                            isOpen ? "bg-raised-hover" : ""
                          }`}
                        >
                          <span
                            aria-hidden="true"
                            className={`w-1 self-stretch min-h-[1.25rem] rounded-full shrink-0 mt-0.5 ${indicatorToneClass(annotation)}`}
                          />
                          <CaretRight
                            weight="bold"
                            aria-hidden="true"
                            className={`w-3.5 h-3.5 shrink-0 mt-1 text-ink-3 transition-transform duration-[180ms] ease-[var(--ease-out)] motion-reduce:transition-none ${
                              isOpen ? "rotate-90 text-accent" : ""
                            }`}
                          />
                          <span className="flex-1 min-w-0 font-serif text-[15px] leading-[1.6] text-ink [overflow-wrap:anywhere]">
                            {renderInlineContent(itemText, `ann-${rowKey}`, { interactiveLinks: false })}
                          </span>
                        </button>

                        {isOpen && (
                          <div
                            id={panelId}
                            className="font-sans mt-1.5 ml-3 pl-3.5 pr-3.5 py-3 rounded-md2 bg-inset border border-line space-y-2.5 starting:opacity-0 starting:-translate-y-1 opacity-100 translate-y-0 transition-[opacity,transform] duration-[180ms] ease-[var(--ease-out)] motion-reduce:transition-none motion-reduce:starting:translate-y-0"
                          >
                            {bulletLinks.length > 0 && (
                              <div className="flex flex-wrap items-center gap-x-3 gap-y-1 pb-2 border-b border-line text-[13px]">
                                <span className="font-semibold text-ink">Links</span>
                                {bulletLinks.map((linkSeg, lIdx) => (
                                  <a
                                    key={`${rowKey}-link-${lIdx}`}
                                    href={linkSeg.href}
                                    target="_blank"
                                    rel="noreferrer noopener"
                                    className="text-accent underline underline-offset-2 [@media(hover:hover)_and_(pointer:fine)]:hover:text-accent-strong [overflow-wrap:anywhere]"
                                  >
                                    {linkSeg.text}
                                  </a>
                                ))}
                              </div>
                            )}
                            <div className="space-y-0.5">
                              <div className="flex flex-wrap items-center gap-1.5">
                                <span className="text-[13px] font-semibold text-ink">Origin</span>
                                <span
                                  className={`inline-flex items-center gap-1 text-[13px] font-medium ${originToneClass(annotation)}`}
                                >
                                  {annotation.vaultTitle && (
                                    <BookmarkSimple weight="fill" className="w-3.5 h-3.5 shrink-0" aria-hidden="true" />
                                  )}
                                  {annotation.originLabel}
                                </span>
                              </div>
                              {annotation.originText && (
                                <p className="text-[13px] text-ink-2 leading-relaxed [overflow-wrap:anywhere]">
                                  {annotation.originText}
                                </p>
                              )}
                            </div>

                            <div className="space-y-1 pt-2 border-t border-line">
                              <p className="text-[13px] font-semibold text-ink">
                                Why it&apos;s sharper
                              </p>
                              <p className="text-[13px] text-ink-2 leading-relaxed [overflow-wrap:anywhere]">
                                {annotation.whySharper}
                              </p>
                              {annotation.droppedMetrics.length > 0 && (
                                <div className="flex flex-wrap items-center gap-1.5 pt-1">
                                  <span className="text-[13px] font-medium text-warn">
                                    Dropped metrics to verify:
                                  </span>
                                  {annotation.droppedMetrics.map((metric, mIdx) => (
                                    <span
                                      key={`${rowKey}-drop-${mIdx}`}
                                      className="px-2 py-0.5 rounded-sm2 bg-warn-tint border border-warn/25 text-[13px] text-warn tabular-nums [overflow-wrap:anywhere]"
                                    >
                                      {metric}
                                    </span>
                                  ))}
                                </div>
                              )}
                            </div>

                            <div className="space-y-0.5 pt-2 border-t border-line">
                              <p className="text-[13px] font-semibold text-ink">
                                How to say it in an interview
                              </p>
                              <p className="text-[13px] text-ink-2 leading-relaxed [overflow-wrap:anywhere]">
                                {annotation.talkingPoint ??
                                  "Walk through the context, the specific action you took, and the result stated in this bullet."}
                              </p>
                            </div>
                          </div>
                        )}
                      </li>
                    );
                  })}
                </ul>
              );
            })}
          </div>
        )}

        {result.feedback && (
          <div className="mt-8 pt-5 border-t border-line font-sans space-y-1.5">
            <div className="flex items-center gap-1.5">
              <Lightbulb weight="regular" className="w-4 h-4 text-accent shrink-0" aria-hidden="true" />
              <h3 className="text-[15px] font-semibold text-ink">Reviewer notes</h3>
            </div>
            <p className="text-[14px] text-ink-2 leading-relaxed whitespace-pre-line [overflow-wrap:anywhere]">
              {result.feedback}
            </p>
          </div>
        )}
      </div>
    </article>
  );
};
