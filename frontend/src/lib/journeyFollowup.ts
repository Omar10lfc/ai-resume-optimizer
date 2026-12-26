/**
 * Pure helpers for Journey funnel conversion math and calm, short follow-up
 * check-in drafts. No LLM calls, zero fabricated details.
 */

import type { FunnelConversion, OverdueFollowup, StageCounts } from "../types.ts";

function round3(value: number): number {
  return Math.round(value * 1000) / 1000;
}

export function computeFunnelFromStageCounts(counts: StageCounts): FunnelConversion {
  const offer = Math.max(0, Number(counts.offer || 0));
  const interviewing = Math.max(0, Number(counts.interviewing || 0)) + offer;
  const applied = Math.max(0, Number(counts.applied || 0)) + interviewing;
  const tailored = Math.max(0, Number(counts.tailored || 0)) + applied;

  return {
    tailored,
    applied,
    interviewing,
    offer,
    tailored_to_applied: tailored > 0 ? round3(applied / tailored) : null,
    applied_to_interviewing: applied > 0 ? round3(interviewing / applied) : null,
    interviewing_to_offer: interviewing > 0 ? round3(offer / interviewing) : null,
  };
}

export function formatConversionPct(ratio: number | null | undefined): string {
  if (ratio === null || ratio === undefined || !Number.isFinite(ratio)) {
    return "--";
  }
  const clamped = Math.max(0, Math.min(1, ratio));
  return `${Math.round(clamped * 100)}%`;
}

function formatElapsedPhrase(days: number): string {
  const whole = Math.max(7, Math.floor(Number.isFinite(days) ? days : 7));
  if (whole <= 10) return "a week ago";
  if (whole <= 17) return "two weeks ago";
  return `${whole} days ago`;
}

export interface FollowupDraft {
  subject: string;
  body: string;
  fullText: string;
}

export function restoreOverdueFollowup(
  current: OverdueFollowup[],
  item: OverdueFollowup,
  maxItems = 10,
): OverdueFollowup[] {
  const without = current.filter((row) => row.application_id !== item.application_id);
  return [...without, item]
    .sort((a, b) => a.applied_at - b.applied_at || a.application_id - b.application_id)
    .slice(0, maxItems);
}

export function buildFollowupDraft(item: {
  title: string;
  days_since_applied: number;
}): FollowupDraft {
  const rawTitle = (item.title || "").trim();
  const role = !rawTitle || rawTitle === "(untitled posting)" ? "the open role" : rawTitle;
  const elapsed = formatElapsedPhrase(item.days_since_applied);
  const subject = `Following up: ${role}`;
  const body = [
    "Hi team,",
    "",
    `I applied for ${role} about ${elapsed} and wanted to send a brief note to express continued interest.`,
    "",
    "If there is any update on the timeline or anything else I can share, please let me know. Thank you for your time.",
    "",
    "Best,",
    "[Your name]",
  ].join("\n");

  return {
    subject,
    body,
    fullText: `Subject: ${subject}\n\n${body}`,
  };
}
