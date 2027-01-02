import { useEffect, useState, type FC } from "react";
import { Tabs } from "@base-ui/react/tabs";
import { ArrowRight } from "@phosphor-icons/react";
import { fetchInsightsAnalytics } from "../api";
import { formatInt } from "../lib/format";
import { INSIGHTS_BUCKETS, INSIGHTS_RANGES } from "../lib/insightsAnalytics";
import type {
  InsightsAnalyticsResponse,
  InsightsBucket,
  InsightsRange,
  MetricDelta,
  WorkspaceSpace,
} from "../types";
import { InlineAlert } from "./InlineAlert";
import {
  ActivityBarChart,
  BreakdownBars,
  FunnelChart,
  ScoreTrendChart,
} from "./charts/CareerCharts";

export interface InsightsViewProps {
  onNavigateSpace: (space: WorkspaceSpace) => void;
  onOpenReviewPacket?: (range: InsightsRange) => void;
  onOpenQuestionBank?: () => void;
  onOpenSettings?: (section?: "triage") => void;
  refreshToken?: number;
  initialData?: InsightsAnalyticsResponse | null;
}

function formatDeltaText(delta: MetricDelta, suffix = ""): string | null {
  if (delta.diff === null) return null;
  if (delta.diff === 0) return "No change vs prior period";
  const sign = delta.diff > 0 ? "+" : "";
  const pctPart = delta.pct !== null ? ` (${sign}${delta.pct}%)` : "";
  return `${sign}${delta.diff}${suffix}${pctPart} vs prior`;
}

export const InsightsView: FC<InsightsViewProps> = ({
  onNavigateSpace,
  onOpenReviewPacket,
  onOpenQuestionBank,
  onOpenSettings,
  refreshToken = 0,
  initialData = null,
}) => {
  const [range, setRange] = useState<InsightsRange>(initialData?.range ?? "1y");
  const [bucket, setBucket] = useState<InsightsBucket>(initialData?.bucket ?? "month");
  const [retryTick, setRetryTick] = useState(0);

  const [initialRefreshToken] = useState(refreshToken);
  const requestKey = `${range}:${bucket}:${refreshToken}:${retryTick}`;
  const initialKey = initialData ? `${initialData.range}:${initialData.bucket}:${initialRefreshToken}:0` : "";

  const [state, setState] = useState<{
    key: string;
    data: InsightsAnalyticsResponse | null;
    error: string | null;
  }>({
    key: initialKey,
    data: initialData,
    error: null,
  });

  useEffect(() => {
    if (initialData && requestKey === initialKey && retryTick === 0) return;
    let cancelled = false;
    void (async () => {
      try {
        const next = await fetchInsightsAnalytics({ range, bucket });
        if (!cancelled) {
          setState({ key: requestKey, data: next, error: null });
        }
      } catch (err) {
        if (!cancelled) {
          setState((prev) => ({
            key: requestKey,
            data: prev.data,
            error: err instanceof Error ? err.message : "Could not load career insights.",
          }));
        }
      }
    })();
    return () => {
      cancelled = true;
    };
  }, [requestKey, initialKey, initialData, range, bucket, retryTick]);

  const loading = state.key !== requestKey;
  const data = state.data;

  const hasActivity = Boolean(
    data &&
      (data.totals.tailored > 0 ||
        data.totals.applied > 0 ||
        data.totals.interviewing > 0 ||
        data.totals.brag_entries > 0 ||
        data.totals.debriefs_logged > 0),
  );

  const kpis = data
    ? [
        {
          label: "Tailored",
          value: formatInt(data.totals.tailored),
          delta: formatDeltaText(data.totals.deltas.tailored),
        },
        {
          label: "Applied",
          value: formatInt(data.totals.applied),
          delta: formatDeltaText(data.totals.deltas.applied),
        },
        {
          label: "Median ATS",
          value:
            data.totals.median_ats_score !== null
              ? `${Math.round(data.totals.median_ats_score)}%`
              : "--",
          delta: formatDeltaText(data.totals.deltas.median_ats_score, " pts"),
        },
        {
          label: "Career log & Vault",
          value: formatInt(data.totals.brag_entries),
          delta: formatDeltaText(data.totals.deltas.brag_entries),
        },
      ]
    : [];

  const lensRows = data
    ? [
        { key: "brag", label: "Career log", count: data.vault_by_lens.brag, colorVar: "var(--accent)" },
        { key: "success", label: "Success", count: data.vault_by_lens.success, colorVar: "var(--ok)" },
        { key: "leadership", label: "Leadership", count: data.vault_by_lens.leadership, colorVar: "var(--gold)" },
        { key: "failure", label: "Failure & lessons", count: data.vault_by_lens.failure, colorVar: "var(--info)" },
        { key: "general", label: "General", count: data.vault_by_lens.general, colorVar: "var(--ink-3)" },
      ]
    : [];

  return (
    <div className="space-y-6 animate-in motion-reduce:animate-none">
      <section className="space-y-4" aria-label="Career insights controls">
        <div className="space-y-1.5">
          <h1 className="canto-h1">Career insights</h1>
          <p className="max-w-[65ch] text-[15px] leading-relaxed text-ink-2">
            Track your applications, fit score trend, and Proof Vault wins by week, month, quarter, or year.
          </p>
        </div>

        <div className="flex flex-wrap items-center justify-between gap-3">
          <Tabs.Root
            value={range}
            onValueChange={(nextVal) => setRange(nextVal as InsightsRange)}
          >
            <Tabs.List
              activateOnFocus
              aria-label="Date range"
              className="inline-flex flex-wrap items-center gap-0.5 p-0.5 rounded-md2 bg-inset border border-line"
            >
              {INSIGHTS_RANGES.map((item) => {
                const selected = range === item.id;
                return (
                  <Tabs.Tab
                    key={item.id}
                    value={item.id}
                    className={`min-h-9 px-2.5 sm:px-3 rounded-sm2 text-[13px] font-medium whitespace-nowrap transition-colors duration-150 motion-reduce:transition-none cursor-pointer ${
                      selected
                        ? "bg-raised text-ink shadow-card font-semibold"
                        : "text-ink-2 hover:text-ink"
                    }`}
                  >
                    {item.label}
                  </Tabs.Tab>
                );
              })}
            </Tabs.List>
          </Tabs.Root>

          <Tabs.Root
            value={bucket}
            onValueChange={(nextVal) => setBucket(nextVal as InsightsBucket)}
          >
            <Tabs.List
              activateOnFocus
              aria-label="Group by period"
              className="inline-flex flex-wrap items-center gap-0.5 p-0.5 rounded-md2 bg-inset border border-line"
            >
              {INSIGHTS_BUCKETS.map((item) => {
                const selected = bucket === item.id;
                return (
                  <Tabs.Tab
                    key={item.id}
                    value={item.id}
                    className={`min-h-9 px-2.5 sm:px-3 rounded-sm2 text-[13px] font-medium whitespace-nowrap transition-colors duration-150 motion-reduce:transition-none cursor-pointer ${
                      selected
                        ? "bg-raised text-ink shadow-card font-semibold"
                        : "text-ink-2 hover:text-ink"
                    }`}
                  >
                    {item.label}
                  </Tabs.Tab>
                );
              })}
            </Tabs.List>
          </Tabs.Root>
        </div>

        {state.error && (
          <InlineAlert
            message={state.error}
            actionLabel="Retry"
            onAction={() => setRetryTick((n) => n + 1)}
          />
        )}
      </section>

      {!data && loading ? (
        <div className="space-y-6" role="status" aria-busy="true" aria-label="Loading career insights">
          <div className="border-y border-line py-4 grid grid-cols-2 sm:grid-cols-4 gap-4">
            {[0, 1, 2, 3].map((i) => (
              <div key={i} className="space-y-2">
                <div className="skeleton h-4 w-20" />
                <div className="skeleton h-6 w-14" />
              </div>
            ))}
          </div>
          <div className="panel p-5 space-y-3">
            <div className="skeleton h-5 w-40" />
            <div className="skeleton h-48 w-full" />
          </div>
        </div>
      ) : data && !hasActivity ? (
        <section className="panel p-6 sm:p-8 space-y-4">
          <div className="space-y-1.5">
            <h2 className="font-serif text-[18px] font-semibold text-ink">
              No activity in this window yet
            </h2>
            <p className="max-w-[65ch] text-[15px] leading-relaxed text-ink-2">
              Tailor a chapter, apply to a role, or save a win in Proof Vault to populate your graphs and conversion insights.
            </p>
          </div>
          <div className="flex flex-wrap items-center gap-2">
            <button
              type="button"
              onClick={() => onNavigateSpace("craft")}
              className="btn btn-primary min-h-10"
            >
              <span>Tailor a chapter</span>
              <ArrowRight weight="bold" className="w-4 h-4 shrink-0" aria-hidden="true" />
            </button>
            {range !== "all" && (
              <button
                type="button"
                onClick={() => setRange("all")}
                className="btn btn-secondary min-h-10"
              >
                View all time
              </button>
            )}
          </div>
        </section>
      ) : data ? (
        <div className={`space-y-6${loading ? " opacity-70 transition-opacity duration-150" : ""}`} aria-busy={loading}>
          <dl className="border-y border-line py-3 sm:py-4 grid grid-cols-2 sm:grid-cols-4 gap-3 sm:gap-4">
            {kpis.map((kpi) => (
              <div key={kpi.label} className="space-y-1">
                <dt className="text-[13px] text-ink-3">{kpi.label}</dt>
                <dd className="text-[20px] font-semibold text-ink tabular-nums leading-snug">
                  {kpi.value}
                </dd>
                {kpi.delta && (
                  <p className="text-[12.5px] text-ink-3 tabular-nums leading-tight">
                    {kpi.delta}
                  </p>
                )}
              </div>
            ))}
          </dl>

          <section className="panel p-5 space-y-3" aria-labelledby="insights-activity-heading">
            <div className="space-y-0.5">
              <h2 id="insights-activity-heading" className="font-serif text-[18px] font-semibold text-ink">
                Activity volume
              </h2>
              <p className="text-[13px] text-ink-3">
                Tailored runs, applications sent, interviews, and Vault entries over time.
              </p>
            </div>
            <ActivityBarChart data={data.activity_series} />
          </section>

          <section className="panel p-5 space-y-3" aria-labelledby="insights-score-heading">
            <div className="space-y-0.5">
              <h2 id="insights-score-heading" className="font-serif text-[18px] font-semibold text-ink">
                ATS &amp; fit score trend
              </h2>
              <p className="text-[13px] text-ink-3">
                Average ATS coverage and composite fit across completed runs.
              </p>
            </div>
            <ScoreTrendChart data={data.score_trend} />
          </section>

          <section className="panel p-5 space-y-4" aria-labelledby="insights-funnel-heading">
            <div className="space-y-0.5">
              <h2 id="insights-funnel-heading" className="font-serif text-[18px] font-semibold text-ink">
                Funnel conversion &amp; diagnosis
              </h2>
              <p className="text-[13px] text-ink-3">
                Cumulative active chapters reaching each stage in this range.
              </p>
            </div>
            <FunnelChart steps={data.funnel_steps} />
            <div className="pt-3 border-t border-line flex flex-col sm:flex-row sm:items-center justify-between gap-3">
              <div className="space-y-1 max-w-[65ch]">
                <p className="text-[14px] font-semibold text-ink">{data.diagnostic.headline}</p>
                <p className="text-[13px] text-ink-2 leading-relaxed">{data.diagnostic.explanation}</p>
              </div>
              <button
                type="button"
                onClick={() => {
                  const target = data.diagnostic.next_action_target;
                  if (target === "question_bank") {
                    if (onOpenQuestionBank) onOpenQuestionBank();
                    else onNavigateSpace("journey");
                  } else if (target === "triage") {
                    if (onOpenSettings) onOpenSettings("triage");
                    else onNavigateSpace("craft");
                  } else {
                    onNavigateSpace(target);
                  }
                }}
                className="btn btn-secondary min-h-10 shrink-0 self-start sm:self-center"
              >
                <span>{data.diagnostic.next_action_label}</span>
                <ArrowRight weight="bold" className="w-3.5 h-3.5 shrink-0" aria-hidden="true" />
              </button>
            </div>
          </section>

          <div className="grid grid-cols-1 md:grid-cols-2 gap-4">
            <section className="panel p-5 flex flex-col justify-between gap-4" aria-labelledby="insights-vault-heading">
              <div className="space-y-3">
                <div className="space-y-0.5">
                  <h2 id="insights-vault-heading" className="font-serif text-[18px] font-semibold text-ink">
                    Career log &amp; Vault stories
                  </h2>
                  <p className="text-[13px] text-ink-3">
                    Captured wins grouped by interview lens in this period.
                  </p>
                </div>
                <BreakdownBars rows={lensRows} ariaLabel="Vault stories by lens" />
              </div>
              <div>
                <button
                  type="button"
                  onClick={() => {
                    if (onOpenReviewPacket) onOpenReviewPacket(range);
                    else onNavigateSpace("vault");
                  }}
                  className="btn btn-secondary btn-sm min-h-9"
                >
                  <span>Prepare review packet</span>
                  <ArrowRight weight="bold" className="w-3.5 h-3.5 shrink-0" aria-hidden="true" />
                </button>
              </div>
            </section>

            <section className="panel p-5 flex flex-col justify-between gap-4" aria-labelledby="insights-questions-heading">
              <div className="space-y-3">
                <div className="space-y-0.5">
                  <h2 id="insights-questions-heading" className="font-serif text-[18px] font-semibold text-ink">
                    Interview weak spots
                  </h2>
                  <p className="text-[13px] text-ink-3">
                    Questions logged across debriefs, highlighting where you got stumped.
                  </p>
                </div>
                {data.question_breakdown.length > 0 ? (
                  <BreakdownBars
                    rows={data.question_breakdown.map((item) => {
                      const parts: string[] = [];
                      if (item.stumped_count > 0) parts.push(`${formatInt(item.stumped_count)} stumped`);
                      if (item.recovered_count > 0) parts.push(`${formatInt(item.recovered_count)} prepped`);
                      return {
                        key: item.category,
                        label: item.label,
                        count: item.total,
                        note: parts.length > 0 ? parts.join(" · ") : undefined,
                        colorVar: item.stumped_count > 0 ? "var(--gold)" : "var(--info)",
                      };
                    })}
                    ariaLabel="Interview questions by category"
                  />
                ) : (
                  <p className="text-[13px] text-ink-2 leading-relaxed py-2 max-w-[65ch]">
                    No interview debrief questions logged in this range yet. Capture questions and notes right after interviews so your weak spots appear here.
                  </p>
                )}
              </div>
              <div>
                <button
                  type="button"
                  onClick={() => {
                    if (onOpenQuestionBank) onOpenQuestionBank();
                    else onNavigateSpace("journey");
                  }}
                  className="btn btn-secondary btn-sm min-h-9"
                >
                  <span>Open question bank</span>
                  <ArrowRight weight="bold" className="w-3.5 h-3.5 shrink-0" aria-hidden="true" />
                </button>
              </div>
            </section>
          </div>
        </div>
      ) : null}
    </div>
  );
};

export default InsightsView;
