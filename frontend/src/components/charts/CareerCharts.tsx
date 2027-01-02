import { useState, type FC } from "react";
import { formatInt } from "../../lib/format";
import { formatConversionPct } from "../../lib/journeyFollowup";
import type {
  ActivityBucketPoint,
  FunnelStep,
  ScoreTrendPoint,
} from "../../types";

/**
 * Lightweight, accessible custom SVG charts using Canto semantic CSS tokens only.
 * Zero external chart library bloat, keyboard-focusable tooltip points, fixed-height
 * readout strips (zero CLS), and sr-only data tables for screen-reader parity.
 */

function labelStep(count: number, maxTicks = 8): number {
  if (count <= maxTicks) return 1;
  return Math.ceil(count / maxTicks);
}

function formatPctLabel(value: number | null | undefined): string {
  if (value === null || value === undefined || !Number.isFinite(value)) return "No runs";
  return `${Math.round(value)}%`;
}

export interface ActivityBarChartProps {
  data: ActivityBucketPoint[];
}

export const ActivityBarChart: FC<ActivityBarChartProps> = ({ data }) => {
  const [hoverIdx, setHoverIdx] = useState<number | null>(null);
  const [focusedIdx, setFocusedIdx] = useState<number | null>(null);
  const activeIdx = focusedIdx ?? hoverIdx;

  const width = 640;
  const height = 220;
  const padLeft = 36;
  const padRight = 14;
  const padTop = 14;
  const padBottom = 34;
  const innerW = width - padLeft - padRight;
  const innerH = height - padTop - padBottom;

  const totals = data.map((d) => d.tailored + d.applied + d.interviewing + d.brag_entries);
  const maxTotal = Math.max(1, ...totals);
  const yTicks = [0, Math.ceil(maxTotal / 2), maxTotal].filter(
    (v, i, arr) => arr.indexOf(v) === i,
  );
  const stepX = data.length > 0 ? innerW / data.length : innerW;
  const barW = Math.max(4, Math.min(28, stepX * 0.68));
  const xTickStep = labelStep(data.length, 8);

  const activePoint =
    activeIdx !== null && activeIdx >= 0 && activeIdx < data.length
      ? data[activeIdx]
      : data.length > 0
        ? data[data.length - 1]
        : null;

  return (
    <div className="space-y-3">
      {/* Fixed-height pinned readout strip to prevent layout shift */}
      <div
        aria-live="polite"
        className="min-h-12 sm:min-h-6 flex flex-wrap items-center gap-x-4 gap-y-1 text-[13px] text-ink-2 tabular-nums"
      >
        {activePoint ? (
          <>
            <span className="font-semibold text-ink">{activePoint.label}</span>
            <span className="inline-flex items-center gap-1.5">
              <span aria-hidden="true" className="w-2.5 h-2.5 rounded-xs" style={{ background: "var(--accent)" }} />
              Tailored: {formatInt(activePoint.tailored)}
            </span>
            <span className="inline-flex items-center gap-1.5">
              <span aria-hidden="true" className="w-2.5 h-2.5 rounded-xs" style={{ background: "var(--info)" }} />
              Applied: {formatInt(activePoint.applied)}
            </span>
            <span className="inline-flex items-center gap-1.5">
              <span aria-hidden="true" className="w-2.5 h-2.5 rounded-xs" style={{ background: "var(--gold)" }} />
              Interviewing: {formatInt(activePoint.interviewing)}
            </span>
            <span className="inline-flex items-center gap-1.5">
              <span aria-hidden="true" className="w-2.5 h-2.5 rounded-xs" style={{ background: "var(--ink-3)" }} />
              Vault: {formatInt(activePoint.brag_entries)}
            </span>
          </>
        ) : (
          <span className="text-ink-3">No periods in range</span>
        )}
      </div>

      <div className="w-full overflow-hidden">
        <svg
          viewBox={`0 0 ${width} ${height}`}
          role="img"
          aria-label="Activity volume stacked bar chart across tailored, applied, interviewing, and Vault entries"
          className="w-full h-auto block"
        >
          {yTicks.map((tick) => {
            const y = padTop + innerH - (tick / maxTotal) * innerH;
            return (
              <g key={`y-${tick}`}>
                <line
                  x1={padLeft}
                  y1={y}
                  x2={width - padRight}
                  y2={y}
                  stroke="var(--line)"
                  strokeWidth="1"
                  strokeDasharray={tick === 0 ? undefined : "3 3"}
                />
                <text
                  x={padLeft - 6}
                  y={y + 4}
                  textAnchor="end"
                  fill="var(--ink-3)"
                  fontSize="11"
                  className="tabular-nums"
                >
                  {formatInt(tick)}
                </text>
              </g>
            );
          })}

          {data.map((point, idx) => {
            const cx = padLeft + idx * stepX + stepX / 2;
            const x = cx - barW / 2;
            const segments = [
              { key: "tailored", val: point.tailored, fill: "var(--accent)" },
              { key: "applied", val: point.applied, fill: "var(--info)" },
              { key: "interviewing", val: point.interviewing, fill: "var(--gold)" },
              { key: "brag_entries", val: point.brag_entries, fill: "var(--ink-3)" },
            ];
            let accY = padTop + innerH;
            const isActive = activeIdx === idx;
            const showLabel = idx % xTickStep === 0 || idx === data.length - 1;
            const summary = `${point.label}: ${point.tailored} tailored, ${point.applied} applied, ${point.interviewing} interviewing, ${point.brag_entries} Vault entries`;

            return (
              <g
                key={point.key}
                role="button"
                tabIndex={0}
                aria-label={summary}
                onMouseEnter={() => setHoverIdx(idx)}
                onMouseLeave={() => setHoverIdx(null)}
                onFocus={() => setFocusedIdx(idx)}
                onBlur={() => setFocusedIdx((cur) => (cur === idx ? null : cur))}
                onClick={() => setFocusedIdx(idx)}
                onKeyDown={(e) => {
                  if (e.key === "Enter" || e.key === " ") {
                    e.preventDefault();
                    setFocusedIdx(idx);
                  }
                }}
                className="cursor-pointer"
              >
                <rect
                  x={padLeft + idx * stepX}
                  y={padTop}
                  width={Math.max(1, stepX)}
                  height={innerH}
                  fill={isActive ? "var(--raised-hover)" : "transparent"}
                  opacity={isActive ? 0.65 : 1}
                />
                {segments.map((seg) => {
                  if (seg.val <= 0) return null;
                  const h = (seg.val / maxTotal) * innerH;
                  accY -= h;
                  return (
                    <rect
                      key={seg.key}
                      x={x}
                      y={accY}
                      width={barW}
                      height={Math.max(1, h)}
                      rx="2"
                      fill={seg.fill}
                    />
                  );
                })}
                {focusedIdx === idx && (
                  <>
                    <rect
                      x={x - 2.5}
                      y={padTop - 1.5}
                      width={barW + 5}
                      height={innerH + 3}
                      fill="none"
                      stroke="var(--surface)"
                      strokeWidth="3"
                      rx="4"
                    />
                    <rect
                      x={x - 2.5}
                      y={padTop - 1.5}
                      width={barW + 5}
                      height={innerH + 3}
                      fill="none"
                      stroke="var(--accent)"
                      strokeWidth="2"
                      rx="4"
                    />
                  </>
                )}
                {showLabel && (
                  <text
                    x={cx}
                    y={height - 10}
                    textAnchor="middle"
                    fill={isActive ? "var(--ink)" : "var(--ink-3)"}
                    fontSize="11"
                    fontWeight={isActive ? "600" : "400"}
                  >
                    {point.label}
                  </text>
                )}
              </g>
            );
          })}
        </svg>
      </div>

      <div className="sr-only">
        <table>
          <caption>Activity volume by period</caption>
          <thead>
            <tr>
              <th scope="col">Period</th>
              <th scope="col">Tailored</th>
              <th scope="col">Applied</th>
              <th scope="col">Interviewing</th>
              <th scope="col">Vault entries</th>
            </tr>
          </thead>
          <tbody>
            {data.map((point) => (
              <tr key={`sr-act-${point.key}`}>
                <th scope="row">{point.label}</th>
                <td>{point.tailored}</td>
                <td>{point.applied}</td>
                <td>{point.interviewing}</td>
                <td>{point.brag_entries}</td>
              </tr>
            ))}
          </tbody>
        </table>
      </div>
    </div>
  );
};

export interface ScoreTrendChartProps {
  data: ScoreTrendPoint[];
}

function buildPolylinePath(
  points: Array<{ x: number; y: number } | null>,
): string {
  const commands: string[] = [];
  let penDown = false;
  for (const pt of points) {
    if (pt === null) {
      penDown = false;
      continue;
    }
    commands.push(`${penDown ? "L" : "M"} ${pt.x.toFixed(1)} ${pt.y.toFixed(1)}`);
    penDown = true;
  }
  return commands.join(" ");
}

export const ScoreTrendChart: FC<ScoreTrendChartProps> = ({ data }) => {
  const [hoverIdx, setHoverIdx] = useState<number | null>(null);
  const [focusedIdx, setFocusedIdx] = useState<number | null>(null);
  const activeIdx = focusedIdx ?? hoverIdx;

  const width = 640;
  const height = 200;
  const padLeft = 36;
  const padRight = 14;
  const padTop = 14;
  const padBottom = 34;
  const innerW = width - padLeft - padRight;
  const innerH = height - padTop - padBottom;
  const yTicks = [0, 50, 100];
  const stepX = data.length > 1 ? innerW / (data.length - 1) : 0;
  const xTickStep = labelStep(data.length, 8);

  const xFor = (idx: number): number =>
    data.length > 1 ? padLeft + idx * stepX : padLeft + innerW / 2;
  const yFor = (val: number): number =>
    padTop + innerH - (Math.max(0, Math.min(100, val)) / 100) * innerH;

  const atsPath = buildPolylinePath(
    data.map((d, idx) => (d.avg_ats !== null ? { x: xFor(idx), y: yFor(d.avg_ats) } : null)),
  );
  const fitPath = buildPolylinePath(
    data.map((d, idx) => (d.avg_score !== null ? { x: xFor(idx), y: yFor(d.avg_score) } : null)),
  );

  const lastWithRuns = [...data].reverse().find((d) => d.run_count > 0) ?? null;
  const activePoint =
    activeIdx !== null && activeIdx >= 0 && activeIdx < data.length
      ? data[activeIdx]
      : lastWithRuns;

  return (
    <div className="space-y-3">
      <div
        aria-live="polite"
        className="min-h-12 sm:min-h-6 flex flex-wrap items-center gap-x-4 gap-y-1 text-[13px] text-ink-2 tabular-nums"
      >
        {activePoint ? (
          <>
            <span className="font-semibold text-ink">{activePoint.label}</span>
            <span className="inline-flex items-center gap-1.5">
              <span aria-hidden="true" className="w-3 h-0.5 rounded-full" style={{ background: "var(--accent)" }} />
              ATS: {formatPctLabel(activePoint.avg_ats)}
            </span>
            <span className="inline-flex items-center gap-1.5">
              <span aria-hidden="true" className="w-3 h-0.5 border-t-2 border-dashed" style={{ borderColor: "var(--info)" }} />
              Fit: {formatPctLabel(activePoint.avg_score)}
            </span>
            <span className="text-ink-3">
              {formatInt(activePoint.run_count)} {activePoint.run_count === 1 ? "run" : "runs"}
            </span>
          </>
        ) : (
          <span className="text-ink-3">Run an application in Craft to track ATS and fit trends.</span>
        )}
      </div>

      <div className="w-full overflow-hidden">
        <svg
          viewBox={`0 0 ${width} ${height}`}
          role="img"
          aria-label="Average ATS and composite fit score trend chart"
          className="w-full h-auto block"
        >
          {yTicks.map((tick) => {
            const y = yFor(tick);
            return (
              <g key={`sy-${tick}`}>
                <line
                  x1={padLeft}
                  y1={y}
                  x2={width - padRight}
                  y2={y}
                  stroke="var(--line)"
                  strokeWidth="1"
                  strokeDasharray={tick === 0 ? undefined : "3 3"}
                />
                <text
                  x={padLeft - 6}
                  y={y + 4}
                  textAnchor="end"
                  fill="var(--ink-3)"
                  fontSize="11"
                  className="tabular-nums"
                >
                  {tick}%
                </text>
              </g>
            );
          })}

          {atsPath && (
            <path
              d={atsPath}
              fill="none"
              stroke="var(--accent)"
              strokeWidth="2.25"
              strokeLinecap="round"
              strokeLinejoin="round"
            />
          )}
          {fitPath && (
            <path
              d={fitPath}
              fill="none"
              stroke="var(--info)"
              strokeWidth="2"
              strokeDasharray="5 4"
              strokeLinecap="round"
              strokeLinejoin="round"
            />
          )}

          {data.map((point, idx) => {
            const cx = xFor(idx);
            const showLabel = idx % xTickStep === 0 || idx === data.length - 1;
            const isActive = activeIdx === idx;
            const labelText =
              point.run_count > 0
                ? `${point.label}: ATS ${formatPctLabel(point.avg_ats)}, Fit ${formatPctLabel(point.avg_score)} across ${point.run_count} runs`
                : `${point.label}: no runs`;

            return (
              <g key={point.key}>
                {showLabel && (
                  <text
                    x={cx}
                    y={height - 10}
                    textAnchor="middle"
                    fill={isActive ? "var(--ink)" : "var(--ink-3)"}
                    fontSize="11"
                    fontWeight={isActive ? "600" : "400"}
                  >
                    {point.label}
                  </text>
                )}
                {point.run_count > 0 && (
                  <g
                    role="button"
                    tabIndex={0}
                    aria-label={labelText}
                    onMouseEnter={() => setHoverIdx(idx)}
                    onMouseLeave={() => setHoverIdx(null)}
                    onFocus={() => setFocusedIdx(idx)}
                    onBlur={() => setFocusedIdx((cur) => (cur === idx ? null : cur))}
                    onClick={() => setFocusedIdx(idx)}
                    onKeyDown={(e) => {
                      if (e.key === "Enter" || e.key === " ") {
                        e.preventDefault();
                        setFocusedIdx(idx);
                      }
                    }}
                    className="cursor-pointer"
                  >
                    {focusedIdx === idx && (
                      <>
                        <circle
                          cx={cx}
                          cy={yFor(point.avg_ats ?? point.avg_score ?? 50)}
                          r="10"
                          fill="none"
                          stroke="var(--surface)"
                          strokeWidth="3.5"
                        />
                        <circle
                          cx={cx}
                          cy={yFor(point.avg_ats ?? point.avg_score ?? 50)}
                          r="10"
                          fill="none"
                          stroke="var(--accent)"
                          strokeWidth="2"
                        />
                      </>
                    )}
                    {point.avg_ats !== null && (
                      <circle
                        cx={cx}
                        cy={yFor(point.avg_ats)}
                        r={isActive ? 5 : 3.5}
                        fill="var(--surface)"
                        stroke="var(--accent)"
                        strokeWidth="2"
                      />
                    )}
                    {point.avg_score !== null && (
                      <circle
                        cx={cx}
                        cy={yFor(point.avg_score)}
                        r={isActive ? 4.5 : 3}
                        fill="var(--surface)"
                        stroke="var(--info)"
                        strokeWidth="2"
                      />
                    )}
                  </g>
                )}
              </g>
            );
          })}
        </svg>
      </div>

      <div className="sr-only">
        <table>
          <caption>Average ATS and composite fit scores by period</caption>
          <thead>
            <tr>
              <th scope="col">Period</th>
              <th scope="col">Runs</th>
              <th scope="col">Average ATS</th>
              <th scope="col">Average fit</th>
            </tr>
          </thead>
          <tbody>
            {data.map((point) => (
              <tr key={`sr-score-${point.key}`}>
                <th scope="row">{point.label}</th>
                <td>{point.run_count}</td>
                <td>{formatPctLabel(point.avg_ats)}</td>
                <td>{formatPctLabel(point.avg_score)}</td>
              </tr>
            ))}
          </tbody>
        </table>
      </div>
    </div>
  );
};

export interface FunnelChartProps {
  steps: FunnelStep[];
}

export const FunnelChart: FC<FunnelChartProps> = ({ steps }) => {
  const maxCount = Math.max(1, ...steps.map((s) => s.count));
  return (
    <ul className="space-y-3" aria-label="Stage conversion funnel">
      {steps.map((step) => {
        const ratio = Math.max(0, Math.min(1, step.count / maxCount));
        return (
          <li key={step.stage} className="space-y-1.5">
            <div className="flex flex-wrap items-baseline justify-between gap-x-3 gap-y-0.5 text-[13px]">
              <span className="font-semibold text-ink">{step.label}</span>
              <span className="flex items-baseline gap-2.5 tabular-nums">
                {step.conversion_from_prev !== null && (
                  <span className="text-ink-3">
                    {formatConversionPct(step.conversion_from_prev)} from prev
                  </span>
                )}
                <span className="font-semibold text-ink">{formatInt(step.count)}</span>
              </span>
            </div>
            <div className="h-2 w-full rounded-full bg-inset overflow-hidden" aria-hidden="true">
              <div
                className="h-full w-full origin-left rtl:origin-right rounded-full transition-transform duration-[260ms] ease-[var(--ease-out)] motion-reduce:transition-none"
                style={{
                  transform: `scaleX(${ratio})`,
                  background: step.stage === "offer" || step.stage === "interviewing" ? "var(--gold)" : "var(--accent)",
                }}
              />
            </div>
          </li>
        );
      })}
    </ul>
  );
};

export interface BreakdownBarRow {
  key: string;
  label: string;
  count: number;
  note?: string;
  colorVar?: string;
}

export interface BreakdownBarsProps {
  rows: BreakdownBarRow[];
  ariaLabel: string;
}

export const BreakdownBars: FC<BreakdownBarsProps> = ({ rows, ariaLabel }) => {
  const maxCount = Math.max(1, ...rows.map((r) => r.count));
  return (
    <ul className="space-y-2.5" aria-label={ariaLabel}>
      {rows.map((row) => {
        const ratio = Math.max(0, Math.min(1, row.count / maxCount));
        return (
          <li key={row.key} className="space-y-1">
            <div className="flex flex-wrap items-baseline justify-between gap-2 text-[13px]">
              <span className="text-ink font-medium">{row.label}</span>
              <span className="text-ink-3 tabular-nums">
                {row.note ? `${row.note} · ` : ""}
                <strong className="text-ink font-semibold">{formatInt(row.count)}</strong>
              </span>
            </div>
            <div className="h-1.5 w-full rounded-full bg-inset overflow-hidden" aria-hidden="true">
              <div
                className="h-full w-full origin-left rtl:origin-right rounded-full transition-transform duration-[260ms] ease-[var(--ease-out)] motion-reduce:transition-none"
                style={{
                  transform: `scaleX(${ratio})`,
                  background: row.colorVar ?? "var(--accent)",
                }}
              />
            </div>
          </li>
        );
      })}
    </ul>
  );
};
