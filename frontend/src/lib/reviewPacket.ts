import type { InsightsRange, ProofItem } from "../types.ts";
import { validateEvidenceUrl } from "./bragTimeline.ts";
import { scanProseHygiene } from "./proseHygiene.ts";

export type ReviewPacketMode = "self_review" | "promotion_packet" | "quarterly_summary";
export type ReviewPacketPreset = "3m" | "6m" | "12m" | "all" | "custom";

export interface ReviewPacketOptions {
  mode?: ReviewPacketMode;
  dateFrom?: number | null;
  dateTo?: number | null;
  projectTags?: ReadonlyArray<string>;
  authorName?: string;
}

export interface ReviewPacketResult {
  mode: ReviewPacketMode;
  title: string;
  period_label: string;
  markdown: string;
  entry_count: number;
  project_count: number;
  metrics_found: string[];
  zero_metric_titles: string[];
  prose_hits: string[];
  polished: boolean;
  polish_note: string;
}

const MODE_TITLES: Record<ReviewPacketMode, string> = {
  self_review: "Performance Self-Review",
  promotion_packet: "Promotion Packet",
  quarterly_summary: "Quarterly Impact Summary",
};

const MODE_FILE_SLUGS: Record<ReviewPacketMode, string> = {
  self_review: "Review-Packet",
  promotion_packet: "Promotion-Packet",
  quarterly_summary: "Quarterly-Summary",
};

const METRIC_RE =
  /(?<![A-Za-z0-9_])(?:\$\d[\d,.]*(?:\s?[kKmMbB])?\+?|\d+(?:\.\d+)?%|\d+(?:\.\d+)?x\b|\d+(?:\.\d+)?\s?(?:ms|s|min|mins|hr|hrs|hours|days)\b|\d+(?:\.\d+)?\s?[kKmMbB]\+?\b)/gi;

const LEADING_BULLET_RE = /^\s*(?:[-*+\u2022]|\d+[.)])\s+/;

function positiveEpoch(value: number | null | undefined): number | null {
  if (typeof value !== "number" || !Number.isFinite(value) || value <= 0) return null;
  return value;
}

function effectiveTimestamp(item: ProofItem): number | null {
  return positiveEpoch(item.happened_at) ?? positiveEpoch(item.created_at);
}

function formatUtcDate(ts: number | null): string {
  if (ts === null) return "";
  return new Intl.DateTimeFormat("en-US", {
    month: "short",
    day: "2-digit",
    year: "numeric",
    timeZone: "UTC",
  }).format(new Date(ts * 1000));
}

function cleanLine(text: string | null | undefined): string {
  return (text ?? "")
    .replace(/\u2014/g, ", ")
    .replace(/ \u2013 /g, ", ")
    .replace(/\u2013/g, "-")
    .replace(/\s+/g, " ")
    .trim();
}

function safeEvidenceUrl(raw: string | null | undefined): string {
  const checked = validateEvidenceUrl(raw);
  if (!checked.ok || !checked.url) return "";
  if (/[[\]]/.test(checked.url)) return "";
  return checked.url.replace(/\(/g, "%28").replace(/\)/g, "%29");
}

function extractMetrics(text: string, maxItems = 8): string[] {
  const out: string[] = [];
  const seen = new Set<string>();
  for (const match of (text || "").matchAll(METRIC_RE)) {
    const token = match[0].trim();
    if (!token) continue;
    const key = token.toLowerCase();
    if (seen.has(key)) continue;
    seen.add(key);
    out.push(token);
    if (out.length >= maxItems) break;
  }
  return out;
}

export function insightsRangeToPacketPreset(
  range: InsightsRange | null | undefined,
): ReviewPacketPreset {
  if (range === "30d" || range === "90d") return "3m";
  if (range === "6m") return "6m";
  if (range === "1y") return "12m";
  if (range === "all") return "all";
  return "6m";
}

export function computePresetDateBounds(
  preset: ReviewPacketPreset,
  nowSec: number = Date.now() / 1000,
): { dateFrom: number | null; dateTo: number | null } {
  if (preset === "all" || preset === "custom") {
    return { dateFrom: null, dateTo: null };
  }
  const days = preset === "3m" ? 90 : preset === "6m" ? 182 : 365;
  return {
    dateFrom: nowSec - days * 86400,
    dateTo: nowSec + 86400,
  };
}

export function buildReviewPacketFilename(
  authorName: string | null | undefined,
  mode: ReviewPacketMode = "self_review",
  ext: "docx" | "md" = "docx",
): string {
  const slug = MODE_FILE_SLUGS[mode] ?? "Review-Packet";
  const tokens = (authorName ?? "")
    .trim()
    .split(/[^A-Za-z0-9]+/)
    .filter(Boolean);
  if (tokens.length > 0) {
    const prefix = tokens.slice(0, 4).join("-").slice(0, 40).replace(/^-+|-+$/g, "");
    if (prefix) return `${prefix}-${slug}.${ext}`;
  }
  return `${slug}.${ext}`;
}

function periodLabel(
  dateFrom: number | null,
  dateTo: number | null,
  included: ReadonlyArray<ProofItem>,
): string {
  if (dateFrom !== null && dateTo !== null) {
    return `${formatUtcDate(dateFrom)} to ${formatUtcDate(dateTo)}`;
  }
  if (dateFrom !== null) return `Since ${formatUtcDate(dateFrom)}`;
  if (dateTo !== null) return `Through ${formatUtcDate(dateTo)}`;
  const times = included
    .map(effectiveTimestamp)
    .filter((t): t is number => t !== null);
  if (times.length > 0) {
    const lo = Math.min(...times);
    const hi = Math.max(...times);
    const loStr = formatUtcDate(lo);
    const hiStr = formatUtcDate(hi);
    return loStr === hiStr ? loStr : `${loStr} to ${hiStr}`;
  }
  return "All recorded dates";
}

function formatEntryBlock(item: ProofItem, concise: boolean): string[] {
  const title = cleanLine(item.title) || "Untitled entry";
  const ts = effectiveTimestamp(item);
  const dateStr = formatUtcDate(ts);
  const lines = [`### ${title}${dateStr ? ` (${dateStr})` : ""}`];

  const storyLines = (item.story || "")
    .split(/\r?\n/)
    .map((ln) => cleanLine(ln.replace(LEADING_BULLET_RE, "")))
    .filter(Boolean);

  if (concise && storyLines.length > 0) {
    lines.push(`- ${storyLines[0]}`);
  } else {
    for (const sl of storyLines) {
      lines.push(`- ${sl}`);
    }
  }

  const metaParts: string[] = [];
  const skills = (item.skills ?? [])
    .map((s) => cleanLine(s))
    .filter(Boolean)
    .slice(0, 8);
  if (skills.length > 0) {
    metaParts.push(`Skills: ${skills.join(", ")}`);
  }
  const safeUrl = safeEvidenceUrl(item.evidence_url);
  if (safeUrl) {
    metaParts.push(`[Evidence](${safeUrl})`);
  }
  if (metaParts.length > 0) {
    lines.push(`- ${metaParts.join(" | ")}`);
  }
  return lines;
}

function groupByProject(
  items: ReadonlyArray<ProofItem>,
  fallbackLabel: string,
): Array<[string, ProofItem[]]> {
  const map = new Map<string, ProofItem[]>();
  for (const item of items) {
    const tag = cleanLine(item.project_tag) || fallbackLabel;
    const list = map.get(tag) ?? [];
    list.push(item);
    map.set(tag, list);
  }
  return Array.from(map.entries());
}

export function buildReviewPacket(
  items: ReadonlyArray<ProofItem>,
  options: ReviewPacketOptions = {},
): ReviewPacketResult {
  const mode: ReviewPacketMode =
    options.mode && Object.hasOwn(MODE_TITLES, options.mode)
      ? options.mode
      : "self_review";
  const df = positiveEpoch(options.dateFrom);
  const dt = positiveEpoch(options.dateTo);
  const tagFilter = new Set(
    (options.projectTags ?? [])
      .map((t) => cleanLine(t).toLowerCase())
      .filter(Boolean),
  );

  const filtered = items.filter((item) => {
    const ts = effectiveTimestamp(item);
    if (df !== null && (ts === null || ts < df)) return false;
    if (dt !== null && (ts === null || ts > dt)) return false;
    if (tagFilter.size > 0) {
      const tag = cleanLine(item.project_tag).toLowerCase();
      if (!tagFilter.has(tag)) return false;
    }
    return true;
  });

  filtered.sort((a, b) => {
    const ta = effectiveTimestamp(a) ?? 0;
    const tb = effectiveTimestamp(b) ?? 0;
    if (tb !== ta) return tb - ta;
    return cleanLine(a.title).toLowerCase().localeCompare(cleanLine(b.title).toLowerCase());
  });

  const title = MODE_TITLES[mode];
  const cleanAuthor = cleanLine(options.authorName).slice(0, 80);
  const period = periodLabel(df, dt, filtered);

  if (filtered.length === 0) {
    return {
      mode,
      title,
      period_label: period,
      markdown: "",
      entry_count: 0,
      project_count: 0,
      metrics_found: [],
      zero_metric_titles: [],
      prose_hits: [],
      polished: false,
      polish_note: "",
    };
  }

  const metricsFound: string[] = [];
  const seenMetrics = new Set<string>();
  const zeroMetricTitles: string[] = [];
  const projectsSeen = new Set<string>();
  const skillsSeen: string[] = [];
  const seenSkills = new Set<string>();

  for (const it of filtered) {
    const itemTitle = cleanLine(it.title) || "Untitled entry";
    const found = extractMetrics(`${it.title || ""}\n${it.story || ""}`);
    if (found.length > 0) {
      for (const tok of found) {
        const key = tok.toLowerCase();
        if (!seenMetrics.has(key)) {
          seenMetrics.add(key);
          metricsFound.push(tok);
        }
      }
    } else {
      zeroMetricTitles.push(itemTitle);
    }
    const tag = cleanLine(it.project_tag);
    if (tag) projectsSeen.add(tag.toLowerCase());
    for (const rawSk of it.skills ?? []) {
      const sk = cleanLine(rawSk);
      if (sk && !seenSkills.has(sk.toLowerCase())) {
        seenSkills.add(sk.toLowerCase());
        skillsSeen.push(sk);
      }
    }
  }

  const lines: string[] = [`# ${title}`];
  const metaParts: string[] = [];
  if (cleanAuthor) metaParts.push(`**Prepared by**: ${cleanAuthor}`);
  metaParts.push(`**Period**: ${period}`);
  metaParts.push(`**Entries**: ${filtered.length}`);
  lines.push(metaParts.join(" | "));

  lines.push("", "## Summary");
  const summaryParts = [
    `Compiled ${filtered.length} verified ${filtered.length === 1 ? "entry" : "entries"}`,
  ];
  if (projectsSeen.size > 0) {
    summaryParts.push(
      `across ${projectsSeen.size} ${projectsSeen.size === 1 ? "project" : "projects"}`,
    );
  }
  lines.push(`- ${summaryParts.join(" ")}.`);
  if (metricsFound.length > 0) {
    lines.push(`- Highlighted verbatim metrics: ${metricsFound.slice(0, 10).join(", ")}.`);
  }
  if (skillsSeen.length > 0) {
    lines.push(`- Skills demonstrated: ${skillsSeen.slice(0, 12).join(", ")}.`);
  }

  if (mode === "promotion_packet") {
    const leadershipItems = filtered.filter((it) => (it.story_lens || "").toLowerCase() === "leadership");
    const lessonItems = filtered.filter((it) => (it.story_lens || "").toLowerCase() === "failure");
    const deliveryItems = filtered.filter((it) => {
      const lens = (it.story_lens || "").toLowerCase();
      return lens !== "leadership" && lens !== "failure";
    });
    if (leadershipItems.length > 0) {
      lines.push("", "## Leadership & Cross-Team Scope");
      for (const it of leadershipItems) {
        lines.push(...formatEntryBlock(it, false), "");
      }
      if (lines[lines.length - 1] === "") lines.pop();
    }
    if (deliveryItems.length > 0) {
      lines.push("", "## Key Impact & Delivery");
      const groups = groupByProject(deliveryItems, "Core Delivery");
      for (const [proj, group] of groups) {
        if (groups.length > 1) lines.push(`**${proj}**`, "");
        for (const it of group) {
          lines.push(...formatEntryBlock(it, false), "");
        }
      }
      if (lines[lines.length - 1] === "") lines.pop();
    }
    if (lessonItems.length > 0) {
      lines.push("", "## Reliability & Lessons Learned");
      for (const it of lessonItems) {
        lines.push(...formatEntryBlock(it, false), "");
      }
      if (lines[lines.length - 1] === "") lines.pop();
    }
  } else {
    const fallbackGroup = mode === "self_review" ? "Core Contributions" : "General Impact";
    const concise = mode === "quarterly_summary";
    for (const [proj, group] of groupByProject(filtered, fallbackGroup)) {
      lines.push("", `## ${proj}`);
      for (const it of group) {
        lines.push(...formatEntryBlock(it, concise), "");
      }
      if (lines[lines.length - 1] === "") lines.pop();
    }
  }

  const markdown = lines.join("\n").replace(/\n{3,}/g, "\n\n").trim();
  // Match backend exempt_texts discipline: ignore verbatim user titles/stories.
  const userLines = new Set<string>();
  for (const it of filtered) {
    const cleanTitle = cleanLine(it.title);
    if (cleanTitle) userLines.add(cleanTitle);
    for (const ln of (it.story || "").split(/\r?\n/)) {
      const cleaned = cleanLine(ln.replace(LEADING_BULLET_RE, ""));
      if (cleaned) userLines.add(cleaned);
    }
  }
  const wrapperText = markdown
    .split("\n")
    .filter((ln) => {
      const stripped = ln.replace(LEADING_BULLET_RE, "").trim();
      const withoutHeading = stripped.replace(/^###\s+/, "").replace(/\s*\([A-Z][a-z]{2}\s+\d{2},\s+\d{4}\)$/, "").trim();
      return !userLines.has(stripped) && !userLines.has(withoutHeading);
    })
    .join("\n");
  const proseHits = scanProseHygiene(wrapperText);

  return {
    mode,
    title,
    period_label: period,
    markdown,
    entry_count: filtered.length,
    project_count: projectsSeen.size,
    metrics_found: metricsFound.slice(0, 16),
    zero_metric_titles: zeroMetricTitles,
    prose_hits: proseHits,
    polished: false,
    polish_note: "",
  };
}
