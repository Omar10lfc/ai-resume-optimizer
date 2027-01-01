import { useEffect, useMemo, useState, type CSSProperties, type ElementType, type FC } from "react";
import { CheckCircle, Warning, WarningCircle } from "@phosphor-icons/react";
import { clampPercent } from "../lib/format";

/**
 * Score gauge: two facts, one view.
 *  - the ring is the composite score (60% ATS + 40% quality by default, as
 *    weighted serverside) with the pass threshold (80) marked as a notch;
 *  - the two bars beneath split it into the parts the user can influence:
 *    deterministic ATS keyword coverage and LLM presentation quality.
 *
 * The quality component isn't sent by the server; it is derived from
 * composite, ATS% and weights client-side, clamped 0 to 100.
 */

export interface ScoreGaugeProps {
  score: number;
  scoreClass: "good" | "warn" | "bad";
  atsPercentage: number;
  llmQualityScore?: number;
  reviewFailed?: boolean;
  scoreLabel?: string;
  weights: { ats: number; llm: number };
  /** Tracks one-shot entrance fill per result session so revisiting the tab never replays. */
  animateKey?: string;
}

const animatedScoreKeys = new Set<string>();

const R = 34;
const C = 2 * Math.PI * R;

function polarToPoint(cx: number, cy: number, r: number, deg: number): { x: number; y: number } {
  const rad = ((deg - 90) * Math.PI) / 180;
  return { x: cx + r * Math.cos(rad), y: cy + r * Math.sin(rad) };
}

function resolveWeights(weights?: ScoreGaugeProps["weights"]): { ats: number; llm: number } {
  const rawAts = weights?.ats;
  const rawLlm = weights?.llm;
  const ats =
    typeof rawAts === "number" && Number.isFinite(rawAts) && rawAts > 0 && rawAts < 1
      ? rawAts
      : 0.6;
  const llm =
    typeof rawLlm === "number" && Number.isFinite(rawLlm) && rawLlm > 0 && rawLlm < 1
      ? rawLlm
      : 0.4;
  return { ats, llm };
}

function qualityFrom(score: number, ats: number, weights: ScoreGaugeProps["weights"]): number {
  if (!Number.isFinite(score) || !Number.isFinite(ats)) return 0;
  const { ats: wAts, llm: wLlm } = resolveWeights(weights);
  const derived = (score - wAts * ats) / wLlm;
  if (!Number.isFinite(derived)) return 0;
  return Math.min(100, Math.max(0, Math.round(derived)));
}

const CLASS_COLORS: Record<
  ScoreGaugeProps["scoreClass"],
  { varName: string; label: string; icon: ElementType }
> = {
  good: { varName: "var(--ok)", label: "Ready to apply", icon: CheckCircle },
  warn: { varName: "var(--warn)", label: "Moderate match", icon: Warning },
  bad: { varName: "var(--danger)", label: "Needs review", icon: WarningCircle },
};

export const ScoreGauge: FC<ScoreGaugeProps> = ({
  score,
  scoreClass,
  atsPercentage,
  llmQualityScore,
  reviewFailed,
  scoreLabel,
  weights,
  animateKey,
}) => {
  const [shouldAnimate] = useState(
    () =>
      typeof window !== "undefined" &&
      Boolean(animateKey) &&
      !animatedScoreKeys.has(animateKey!),
  );

  useEffect(() => {
    if (shouldAnimate && animateKey) {
      animatedScoreKeys.add(animateKey);
    }
  }, [shouldAnimate, animateKey]);

  const isReviewFailed = Boolean(reviewFailed);
  const safeWeights = resolveWeights(weights);
  const safeAts = clampPercent(atsPercentage);
  const clamped = clampPercent(score);
  const quality =
    clampPercent(llmQualityScore) ??
    (clamped === null || safeAts === null ? null : qualityFrom(clamped, safeAts, safeWeights));
  const displayScore = clamped === null ? "--" : String(clamped);
  const tier = CLASS_COLORS[scoreClass] ?? CLASS_COLORS.bad;
  const TierIcon = tier.icon;
  const ringColor = tier.varName;
  // Dash arcs: fill for score, notch at the pass threshold (80).
  const arc = clamped === null ? 0 : (C * clamped) / 100;

  // Two clearly distinct hues with AA contrast in both themes: the ATS bar
  // owns the accent (emerald; the score's deterministic half), the quality bar
  // owns --info (soft blue in dark / slate blue in light). The previous
  // --line-strong fill was a border token, nearly invisible against the
  // dark inset track.
  const bars = useMemo(
    () => [
      {
        label: "ATS keywords",
        pct: safeAts ?? 0,
        valueText: safeAts === null ? "--" : `${safeAts}%`,
        colorVar: "var(--accent)",
        weightNote: isReviewFailed ? "100% weight (ATS-only)" : `${Math.round(safeWeights.ats * 100)}% weight`,
      },
      {
        label: "Presentation quality",
        pct: isReviewFailed || quality === null ? 0 : quality,
        valueText: isReviewFailed ? "Review unavailable" : quality === null ? "--" : `${quality}%`,
        colorVar: isReviewFailed ? "var(--ink-3)" : "var(--info)",
        weightNote: isReviewFailed ? "unavailable" : `${Math.round(safeWeights.llm * 100)}% weight`,
      },
    ],
    [safeAts, isReviewFailed, quality, safeWeights.ats, safeWeights.llm],
  );

  const threshold = polarToPoint(50, 50, R - 4, (80 / 100) * 360);
  const effectiveLabel = scoreLabel || (isReviewFailed ? "ATS-only (review unavailable)" : "");

  return (
    <div
      role="img"
      aria-label={
        isReviewFailed
          ? `ATS-only score ${displayScore} of 100, ${tier.label}. ATS keyword coverage ${safeAts === null ? "unavailable" : `${safeAts} percent`}, presentation quality Review unavailable.`
          : `Score ${displayScore} of 100, ${tier.label}. ATS keyword coverage ${safeAts === null ? "unavailable" : `${safeAts} percent`}, presentation quality ${quality === null ? "unavailable" : `${quality} percent`}.`
      }
      className="flex flex-wrap sm:flex-nowrap items-center gap-4"
    >
      <div className="relative shrink-0" style={{ width: 80, height: 80 }}>
        <svg viewBox="0 0 100 100" width={80} height={80}>
          <circle cx="50" cy="50" r={R} fill="none" stroke="var(--inset)" strokeWidth="9" />
          <circle
            cx="50"
            cy="50"
            r={R}
            fill="none"
            stroke={ringColor}
            strokeWidth="9"
            strokeLinecap="round"
            strokeLinejoin="round"
            strokeDasharray={`${arc} ${C - arc}`}
            /* rotate dash start from 3 o'clock to 12 o'clock; matches polarToPoint */
            transform="rotate(-90 50 50)"
          />
        </svg>
        {/* threshold notch at 80 (the server's pass mark) */}
        <svg viewBox="0 0 100 100" width={80} height={80} className="absolute inset-0 pointer-events-none">
          <circle cx={threshold.x} cy={threshold.y} r="2.5" fill="var(--ink-3)" />
        </svg>
        <div className="absolute inset-0 flex flex-col items-center justify-center">
          <span className="text-xl font-bold text-ink font-sans tabular-nums leading-none">
            {displayScore}
          </span>
          <span className="text-xs text-ink-3 font-sans tabular-nums leading-none mt-1">/ 100</span>
        </div>
      </div>

      <div className="flex-1 min-w-[200px]">
        <div className="flex items-center flex-wrap gap-2 mb-2.5">
          <span
            className="inline-flex items-center gap-1.5 px-2 py-0.5 rounded-full text-xs font-semibold border"
            style={{
              color: tier.varName,
              borderColor: `color-mix(in srgb, ${tier.varName} 40%, transparent)`,
              background: `color-mix(in srgb, ${tier.varName} 12%, transparent)`,
            }}
          >
            <TierIcon weight="bold" className="w-3 h-3 shrink-0" />
            {tier.label}
          </span>
          {effectiveLabel && (
            <span className="inline-flex items-center px-2 py-0.5 rounded-full text-xs font-sans tabular-nums bg-warn-tint text-warn border border-warn/30">
              {effectiveLabel}
            </span>
          )}
        </div>
        {bars.map((bar) => (
          <div key={bar.label} className="mb-2 last:mb-0">
            <div className="flex items-baseline justify-between gap-2 mb-1">
              <span className="text-[13px] text-ink-2 font-medium">{bar.label}</span>
              <span
                className="text-[13px] font-sans font-semibold tabular-nums shrink-0"
                style={{ color: bar.colorVar }}
              >
                {bar.valueText}
              </span>
            </div>
            <div className="flex flex-wrap items-center gap-x-2 gap-y-1">
              <div className="h-1.5 flex-1 min-w-[96px] rounded-full bg-inset overflow-hidden">
                {(() => {
                  const ratio = Math.max(0, Math.min(1, bar.pct / 100));
                  const barStyle: CSSProperties = {
                    transform: `scaleX(${ratio})`,
                    background: bar.colorVar,
                    ...(shouldAnimate
                      ? ({ "--score-scale": String(ratio) } as CSSProperties)
                      : {}),
                  };
                  return (
                    <div
                      className={`h-full w-full origin-left rounded-full transition-transform duration-[260ms] ease-[var(--ease-out)] motion-reduce:transition-none${shouldAnimate ? " score-bar-animate" : ""}`}
                      style={barStyle}
                    />
                  );
                })()}
              </div>
              <span className="text-xs text-ink-3 font-sans tabular-nums shrink-0">
                {bar.weightNote}
              </span>
            </div>
          </div>
        ))}
      </div>
    </div>
  );
};
