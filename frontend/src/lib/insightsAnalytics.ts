import type {
  ActivityBucketPoint,
  FunnelDiagnostic,
  FunnelStep,
  InsightsAnalyticsResponse,
  InsightsBucket,
  InsightsRange,
  MetricDelta,
  QuestionBreakdownItem,
  ScoreTrendPoint,
  VaultByLensCounts,
} from "../types.ts";

export const INSIGHTS_RANGES: ReadonlyArray<{ id: InsightsRange; label: string }> = [
  { id: "30d", label: "30d" },
  { id: "90d", label: "90d" },
  { id: "6m", label: "6m" },
  { id: "1y", label: "1y" },
  { id: "all", label: "All" },
];

export const INSIGHTS_BUCKETS: ReadonlyArray<{ id: InsightsBucket; label: string }> = [
  { id: "week", label: "Week" },
  { id: "month", label: "Month" },
  { id: "quarter", label: "Quarter" },
  { id: "year", label: "Year" },
];

const RANGE_DAYS: Record<InsightsRange, number | null> = {
  "30d": 30,
  "90d": 90,
  "6m": 182,
  "1y": 365,
  all: null,
};

const MONTH_ABBR = [
  "Jan", "Feb", "Mar", "Apr", "May", "Jun",
  "Jul", "Aug", "Sep", "Oct", "Nov", "Dec",
] as const;

const QUESTION_CATEGORY_LABELS: Record<string, string> = {
  technical: "Technical",
  behavioral: "Behavioral",
  system_design: "System design",
  domain: "Domain & product",
  curveball: "Curveball",
  product: "Product & strategy",
  culture: "Culture & values",
  other: "Other",
};

const MAX_INSIGHTS_BUCKETS = 60;

export interface InsightsSourceRun {
  score?: number | null;
  ats_percentage?: number | null;
  llm_score?: number | null;
  created_at?: number | null;
  updated_at?: number | null;
}

export interface InsightsSourceApp {
  id: number;
  title?: string;
  status: string;
  applied_at?: number | null;
  effective_applied_at?: number | null;
  created_at?: number | null;
  updated_at?: number | null;
  runs?: InsightsSourceRun[];
}

export interface InsightsSourceProof {
  story_lens?: string | null;
  happened_at?: number | null;
  created_at?: number | null;
}

export interface InsightsSourceDebriefQuestion {
  category?: string | null;
  stumped_me?: boolean | null;
  better_answer?: string | null;
  better_next_time?: string | null;
}

export interface InsightsSourceDebrief {
  created_at?: number | null;
  questions?: InsightsSourceDebriefQuestion[];
}

export interface InsightsSourceState {
  applications: InsightsSourceApp[];
  proof_items: InsightsSourceProof[];
  debriefs?: InsightsSourceDebrief[];
}

function round1(value: number): number {
  return Math.round(value * 10) / 10;
}

function round3(value: number): number {
  return Math.round(value * 1000) / 1000;
}

function positiveNum(value: unknown): number | null {
  return typeof value === "number" && Number.isFinite(value) && value > 0
    ? value
    : null;
}

function effectiveAppliedTimestamp(app: InsightsSourceApp): number | null {
  const explicit = positiveNum(app.effective_applied_at) ?? positiveNum(app.applied_at);
  if (explicit !== null) return explicit;
  const historical = positiveNum(app.updated_at) ?? positiveNum(app.created_at);
  if (historical !== null) return historical;
  const runTs = (app.runs ?? [])
    .map((r) => positiveNum(r.updated_at) ?? positiveNum(r.created_at))
    .filter((v): v is number => v !== null);
  return runTs.length > 0 ? Math.max(...runTs) : null;
}

function utcDate(tsSec: number): Date {
  return new Date(tsSec * 1000);
}

function utcBucketStart(d: Date, bucket: InsightsBucket): Date {
  const y = d.getUTCFullYear();
  const m = d.getUTCMonth();
  const day = d.getUTCDate();
  if (bucket === "week") {
    const weekday = (d.getUTCDay() + 6) % 7; // Monday = 0
    return new Date(Date.UTC(y, m, day - weekday));
  }
  if (bucket === "month") {
    return new Date(Date.UTC(y, m, 1));
  }
  if (bucket === "quarter") {
    const qMonth = Math.floor(m / 3) * 3;
    return new Date(Date.UTC(y, qMonth, 1));
  }
  return new Date(Date.UTC(y, 0, 1));
}

function nextUtcBucket(d: Date, bucket: InsightsBucket): Date {
  const y = d.getUTCFullYear();
  const m = d.getUTCMonth();
  const day = d.getUTCDate();
  if (bucket === "week") {
    return new Date(Date.UTC(y, m, day + 7));
  }
  if (bucket === "month") {
    return new Date(Date.UTC(y, m + 1, 1));
  }
  if (bucket === "quarter") {
    return new Date(Date.UTC(y, m + 3, 1));
  }
  return new Date(Date.UTC(y + 1, 0, 1));
}

function pad2(n: number): string {
  return String(n).padStart(2, "0");
}

function bucketKeyAndLabel(
  d: Date,
  bucket: InsightsBucket,
  multiYear: boolean,
): { key: string; label: string } {
  const y = d.getUTCFullYear();
  const m = d.getUTCMonth();
  const day = d.getUTCDate();
  const yy = `'${pad2(y % 100)}`;
  if (bucket === "week") {
    const key = `${y}-${pad2(m + 1)}-${pad2(day)}`;
    const base = `${MONTH_ABBR[m]} ${day}`;
    return { key, label: multiYear ? `${base} ${yy}` : base };
  }
  if (bucket === "month") {
    return { key: `${y}-${pad2(m + 1)}`, label: `${MONTH_ABBR[m]} ${yy}` };
  }
  if (bucket === "quarter") {
    const q = Math.floor(m / 3) + 1;
    return { key: `${y}-Q${q}`, label: `Q${q} ${yy}` };
  }
  return { key: String(y), label: String(y) };
}

function buildBuckets(
  startTs: number,
  endTs: number,
  bucket: InsightsBucket,
): Array<{ key: string; label: string }> {
  const startDt = utcBucketStart(utcDate(startTs), bucket);
  const endDt = utcBucketStart(utcDate(endTs), bucket);
  let raw: Date[] = [];
  let cur = startDt;
  let guard = 0;
  while (cur.getTime() <= endDt.getTime() && guard < 2000) {
    raw.push(cur);
    cur = nextUtcBucket(cur, bucket);
    guard += 1;
  }
  if (raw.length > MAX_INSIGHTS_BUCKETS) {
    raw = raw.slice(raw.length - MAX_INSIGHTS_BUCKETS);
  }
  if (raw.length === 0) {
    raw = [endDt];
  }
  const multiYear = raw[0].getUTCFullYear() !== raw[raw.length - 1].getUTCFullYear();
  return raw.map((d) => bucketKeyAndLabel(d, bucket, multiYear));
}

function medianOrNull(values: number[]): number | null {
  if (values.length === 0) return null;
  const sorted = [...values].sort((a, b) => a - b);
  const mid = Math.floor(sorted.length / 2);
  if (sorted.length % 2 === 1) return round1(sorted[mid]);
  return round1((sorted[mid - 1] + sorted[mid]) / 2);
}

function metricDelta(
  current: number | null,
  previous: number | null,
  isAll: boolean,
): MetricDelta {
  if (isAll || current === null || previous === null) {
    return { diff: null, pct: null };
  }
  const diff = round1(current - previous);
  if (previous === 0) {
    return { diff, pct: null };
  }
  const pct = round1(((current - previous) / Math.abs(previous)) * 100);
  return { diff, pct };
}

export function computeFunnelDiagnostic(counts: {
  tailored: number;
  applied: number;
  interviewing: number;
  offer: number;
}): FunnelDiagnostic {
  const applied = Math.max(0, counts.applied);
  const interviewing = Math.max(0, counts.interviewing);
  const offer = Math.max(0, counts.offer);
  if (applied < 5) {
    return {
      stage: "insufficient_data",
      headline: "Gathering signal",
      explanation:
        "Log at least 5 applied chapters to see reliable conversion bottlenecks and tailored next steps.",
      next_action_label: "Tailor a chapter",
      next_action_target: "craft",
    };
  }
  const appliedToInterviewing = applied > 0 ? interviewing / applied : 0;
  const interviewingToOffer = interviewing > 0 ? offer / interviewing : 0;
  if (appliedToInterviewing < 0.12) {
    return {
      stage: "targeting_or_resume",
      headline: "Applications are stalling before screens",
      explanation:
        "Fewer than 12% of applied chapters reached interviews. Tighten role targeting, review gap triage, and tailor bullet impact closely to each posting.",
      next_action_label: "Refine next resume in Craft",
      next_action_target: "craft",
    };
  }
  if (interviewing >= 4 && interviewingToOffer < 0.2) {
    return {
      stage: "onsite_to_offer",
      headline: "Interviews are stalling before offers",
      explanation:
        "Under 20% of interviewing chapters converted to offers. Strengthen quantified story depth and capture weak spots right after each interview.",
      next_action_label: "Strengthen stories in Vault",
      next_action_target: "vault",
    };
  }
  return {
    stage: "healthy",
    headline: "Conversion looks healthy",
    explanation:
      "Your application-to-interview and interview progression rates are tracking well. Keep capturing fresh wins and tailoring high-fit roles.",
    next_action_label: "Review chapters in Journey",
    next_action_target: "journey",
  };
}

export function computeInsightsAnalytics(
  state: InsightsSourceState,
  range: InsightsRange = "1y",
  bucket: InsightsBucket = "month",
  nowSec: number = Date.now() / 1000,
): InsightsAnalyticsResponse {
  const safeRange: InsightsRange = Object.hasOwn(RANGE_DAYS, range) ? range : "1y";
  const safeBucket: InsightsBucket =
    bucket === "week" || bucket === "month" || bucket === "quarter" || bucket === "year"
      ? bucket
      : "month";
  const days = RANGE_DAYS[safeRange];
  const isAll = days === null;

  const allRuns = state.applications.flatMap((a) => a.runs ?? []);
  const debriefs = state.debriefs ?? [];

  let startTs: number;
  let prevStartTs: number | null;
  if (isAll) {
    const candidates: number[] = [];
    for (const r of allRuns) {
      const t = positiveNum(r.created_at);
      if (t !== null) candidates.push(t);
    }
    for (const a of state.applications) {
      const t1 = effectiveAppliedTimestamp(a);
      const t2 = positiveNum(a.created_at);
      const t3 = positiveNum(a.updated_at);
      if (t1 !== null) candidates.push(t1);
      if (t2 !== null) candidates.push(t2);
      if (t3 !== null) candidates.push(t3);
    }
    for (const p of state.proof_items) {
      const t = positiveNum(p.happened_at) ?? positiveNum(p.created_at);
      if (t !== null) candidates.push(t);
    }
    for (const d of debriefs) {
      const t = positiveNum(d.created_at);
      if (t !== null) candidates.push(t);
    }
    startTs = candidates.length > 0 ? Math.min(...candidates) : nowSec - 90 * 86400;
    prevStartTs = null;
  } else {
    const span = days * 86400;
    startTs = nowSec - span;
    prevStartTs = startTs - span;
  }

  const buckets = buildBuckets(startTs, nowSec, safeBucket);
  const activityMap = new Map<string, ActivityBucketPoint>();
  const scoreAccum = new Map<string, Array<{ ats: number; score: number }>>();
  for (const b of buckets) {
    activityMap.set(b.key, {
      key: b.key,
      label: b.label,
      tailored: 0,
      applied: 0,
      interviewing: 0,
      brag_entries: 0,
    });
    scoreAccum.set(b.key, []);
  }

  const inCur = (ts: number | null): ts is number =>
    ts !== null && ts >= startTs && ts <= nowSec;
  const inPrev = (ts: number | null): boolean =>
    prevStartTs !== null && ts !== null && ts >= prevStartTs && ts < startTs;
  const keyFor = (ts: number): string =>
    bucketKeyAndLabel(utcBucketStart(utcDate(ts), safeBucket), safeBucket, false).key;

  let curTailored = 0;
  let prevTailored = 0;
  let curApplied = 0;
  let prevApplied = 0;
  let curInterviewing = 0;
  let prevInterviewing = 0;
  let curOffers = 0;
  let prevOffers = 0;
  let curBrags = 0;
  let prevBrags = 0;
  const curAtsVals: number[] = [];
  const prevAtsVals: number[] = [];

  for (const r of allRuns) {
    const ts = positiveNum(r.created_at);
    const ats = typeof r.ats_percentage === "number" && Number.isFinite(r.ats_percentage) ? r.ats_percentage : 0;
    const score = typeof r.score === "number" && Number.isFinite(r.score) ? r.score : 0;
    if (inCur(ts)) {
      curTailored += 1;
      if (ats > 0) curAtsVals.push(ats);
      const k = keyFor(ts);
      const act = activityMap.get(k);
      if (act) {
        act.tailored += 1;
        scoreAccum.get(k)?.push({ ats, score });
      }
    } else if (inPrev(ts)) {
      prevTailored += 1;
      if (ats > 0) prevAtsVals.push(ats);
    }
  }

  const stageCounts = {
    saved: 0,
    tailored: 0,
    applied: 0,
    interviewing: 0,
    offer: 0,
    archived: 0,
  };

  for (const a of state.applications) {
    const status = String(a.status || "tailored");
    const effApplied = effectiveAppliedTimestamp(a);
    const activityTs = effApplied ?? positiveNum(a.updated_at) ?? positiveNum(a.created_at);

    if (status === "applied" || status === "interviewing" || status === "offer") {
      if (inCur(effApplied)) {
        curApplied += 1;
        const k = keyFor(effApplied);
        const act = activityMap.get(k);
        if (act) {
          act.applied += 1;
          if (status === "interviewing" || status === "offer") {
            act.interviewing += 1;
          }
        }
        if (status === "interviewing" || status === "offer") curInterviewing += 1;
        if (status === "offer") curOffers += 1;
      } else if (inPrev(effApplied)) {
        prevApplied += 1;
        if (status === "interviewing" || status === "offer") prevInterviewing += 1;
        if (status === "offer") prevOffers += 1;
      }
    }

    if (inCur(activityTs) || isAll) {
      if (status === "archived" || status === "rejected") {
        stageCounts.archived += 1;
      } else if (status === "active") {
        stageCounts.tailored += 1;
      } else if (Object.hasOwn(stageCounts, status)) {
        stageCounts[status as keyof typeof stageCounts] += 1;
      }
    }
  }

  const vaultByLens: VaultByLensCounts = {
    brag: 0,
    success: 0,
    failure: 0,
    leadership: 0,
    general: 0,
  };

  for (const p of state.proof_items) {
    const ts = positiveNum(p.happened_at) ?? positiveNum(p.created_at);
    const rawLens = String(p.story_lens || "").trim().toLowerCase();
    const lensKey: keyof VaultByLensCounts =
      rawLens === "brag" || rawLens === "success" || rawLens === "failure" || rawLens === "leadership"
        ? rawLens
        : "general";
    if (inCur(ts)) {
      curBrags += 1;
      vaultByLens[lensKey] += 1;
      const act = activityMap.get(keyFor(ts));
      if (act) act.brag_entries += 1;
    } else if (inPrev(ts)) {
      prevBrags += 1;
    }
  }

  let curDebriefs = 0;
  const catStats = new Map<string, { total: number; stumped: number; recovered: number }>();
  for (const d of debriefs) {
    const ts = positiveNum(d.created_at);
    if (!inCur(ts)) continue;
    curDebriefs += 1;
    for (const q of d.questions ?? []) {
      const rawCat = String(q.category || "other").trim().toLowerCase();
      const cat = Object.hasOwn(QUESTION_CATEGORY_LABELS, rawCat) ? rawCat : "other";
      const cur = catStats.get(cat) ?? { total: 0, stumped: 0, recovered: 0 };
      cur.total += 1;
      if (q.stumped_me) cur.stumped += 1;
      if (String(q.better_next_time || q.better_answer || "").trim()) cur.recovered += 1;
      catStats.set(cat, cur);
    }
  }

  const questionBreakdown: QuestionBreakdownItem[] = Array.from(catStats.entries())
    .sort((a, b) => b[1].total - a[1].total || a[0].localeCompare(b[0]))
    .map(([category, stats]) => ({
      category,
      label: QUESTION_CATEGORY_LABELS[category] ?? "Other",
      total: stats.total,
      stumped_count: stats.stumped,
      recovered_count: stats.recovered,
    }));

  const offer = stageCounts.offer;
  const interviewing = stageCounts.interviewing + offer;
  const applied = stageCounts.applied + interviewing;
  const tailored = stageCounts.tailored + applied;

  const funnelSteps: FunnelStep[] = [
    { stage: "tailored", label: "Tailored", count: tailored, conversion_from_prev: null },
    {
      stage: "applied",
      label: "Applied",
      count: applied,
      conversion_from_prev: tailored > 0 ? round3(applied / tailored) : null,
    },
    {
      stage: "interviewing",
      label: "Interviewing",
      count: interviewing,
      conversion_from_prev: applied > 0 ? round3(interviewing / applied) : null,
    },
    {
      stage: "offer",
      label: "Offer",
      count: offer,
      conversion_from_prev: interviewing > 0 ? round3(offer / interviewing) : null,
    },
  ];

  const scoreTrend: ScoreTrendPoint[] = buckets.map((b) => {
    const pairs = scoreAccum.get(b.key) ?? [];
    if (pairs.length === 0) {
      return { key: b.key, label: b.label, avg_ats: null, avg_score: null, run_count: 0 };
    }
    const avgAts = round1(pairs.reduce((acc, p) => acc + p.ats, 0) / pairs.length);
    const avgScore = round1(pairs.reduce((acc, p) => acc + p.score, 0) / pairs.length);
    return { key: b.key, label: b.label, avg_ats: avgAts, avg_score: avgScore, run_count: pairs.length };
  });

  const curMedianAts = medianOrNull(curAtsVals);
  const prevMedianAts = medianOrNull(prevAtsVals);

  return {
    range: safeRange,
    bucket: safeBucket,
    period_labels: buckets.map((b) => b.label),
    totals: {
      tailored: curTailored,
      applied: curApplied,
      interviewing: curInterviewing,
      offers: curOffers,
      debriefs_logged: curDebriefs,
      brag_entries: curBrags,
      median_ats_score: curMedianAts,
      deltas: {
        tailored: metricDelta(curTailored, prevTailored, isAll),
        applied: metricDelta(curApplied, prevApplied, isAll),
        interviewing: metricDelta(curInterviewing, prevInterviewing, isAll),
        offers: metricDelta(curOffers, prevOffers, isAll),
        brag_entries: metricDelta(curBrags, prevBrags, isAll),
        median_ats_score: metricDelta(curMedianAts, prevMedianAts, isAll),
      },
    },
    activity_series: buckets.map((b) => activityMap.get(b.key)!),
    score_trend: scoreTrend,
    funnel_steps: funnelSteps,
    diagnostic: computeFunnelDiagnostic({ tailored, applied, interviewing, offer }),
    question_breakdown: questionBreakdown,
    vault_by_lens: vaultByLens,
  };
}
