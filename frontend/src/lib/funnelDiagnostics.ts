import type { FunnelDiagnostic } from "../types.ts";

export interface DebriefRoundInput {
  application_id?: number | null;
  round_label?: string | null;
  questions?: ReadonlyArray<{ stumped_me?: boolean | null }> | null;
}

export interface DebriefRoundSummary {
  screenApps: number;
  advancedFromScreenApps: number;
  stumpedCount: number;
}

export interface FunnelDiagnosticInput {
  tailored: number;
  applied: number;
  interviewing: number;
  offer: number;
  screenApps?: number;
  advancedFromScreenApps?: number;
  stumpedCount?: number;
}

const RECRUITER_SCREEN_OVERRIDE_RE =
  /\b(?:recruiter\s+tech(?:nical)?\s+screen|tech(?:nical)?\s+recruiter(?:\s+phone)?\s+screen|non-technical\s+screen|final\s+recruiter\s+call|product\s+design\s+recruiter\s+intro)\b/i;

const ONSITE_ROUND_RE =
  /\b(?:technical|tech|onsite|on-site|system\s+design|design|coding|live|pair|case|panel|final|loop|architecture|take-home|take\s+home|bar\s+raiser|executive)\b/i;

const SCREEN_ROUND_RE =
  /\b(?:screen|recruiter|phone|intro|hiring\s+manager|hm)\b/i;

export function isOnsiteRound(label: string | null | undefined): boolean {
  const text = label ?? "";
  if (RECRUITER_SCREEN_OVERRIDE_RE.test(text)) return false;
  return ONSITE_ROUND_RE.test(text);
}

export function isScreenRound(label: string | null | undefined): boolean {
  const text = label ?? "";
  if (RECRUITER_SCREEN_OVERRIDE_RE.test(text)) return true;
  return SCREEN_ROUND_RE.test(text) && !isOnsiteRound(text);
}

export function summarizeDebriefRounds(
  debriefs: ReadonlyArray<DebriefRoundInput>,
  offerAppIds: ReadonlySet<number> = new Set(),
): DebriefRoundSummary {
  const screenAppIds = new Set<number>();
  const onsiteAppIds = new Set<number>();
  let stumpedCount = 0;

  for (const d of debriefs) {
    const appId = d.application_id;
    const label = d.round_label ?? "";
    if (typeof appId === "number" && Number.isInteger(appId) && appId > 0) {
      if (isOnsiteRound(label)) onsiteAppIds.add(appId);
      else if (isScreenRound(label)) screenAppIds.add(appId);
    }
    if (Array.isArray(d.questions)) {
      for (const q of d.questions) {
        if (q && q.stumped_me) stumpedCount += 1;
      }
    }
  }

  let advancedFromScreenApps = 0;
  for (const appId of screenAppIds) {
    if (onsiteAppIds.has(appId) || offerAppIds.has(appId)) {
      advancedFromScreenApps += 1;
    }
  }

  return {
    screenApps: screenAppIds.size,
    advancedFromScreenApps,
    stumpedCount,
  };
}

function clampNonNegInt(value: number | undefined): number {
  if (typeof value !== "number" || !Number.isFinite(value)) return 0;
  return Math.max(0, Math.floor(value));
}

export function computeFunnelDiagnostic(input: FunnelDiagnosticInput): FunnelDiagnostic {
  const applied = clampNonNegInt(input.applied);
  const interviewing = clampNonNegInt(input.interviewing);
  const offer = clampNonNegInt(input.offer);
  const screenApps = clampNonNegInt(input.screenApps);
  const advancedFromScreenApps = Math.min(screenApps, clampNonNegInt(input.advancedFromScreenApps));
  const stumpedCount = clampNonNegInt(input.stumpedCount);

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
  if (Math.max(interviewing, screenApps) * 100 < applied * 12) {
    return {
      stage: "targeting_or_resume",
      headline: "Applications are stalling before screens",
      explanation:
        "Fewer than 12% of applied chapters reached interviews. Tighten role targeting, review gap triage, and tailor bullet impact closely to each posting.",
      next_action_label: "Refine next resume in Craft",
      next_action_target: "craft",
    };
  }
  if (screenApps >= 3 && advancedFromScreenApps * 100 < screenApps * 35) {
    if (stumpedCount > 0) {
      const noun = stumpedCount === 1 ? "question" : "questions";
      return {
        stage: "screen_to_onsite",
        headline: "Screens are stalling before later rounds",
        explanation: `Fewer than 35% of logged screens moved to a technical or onsite round. Sharpen your 60-second pitch, check knockout criteria or comp mismatch, and review ${stumpedCount} stumped ${noun}.`,
        next_action_label: "Review weak spots in Question Bank",
        next_action_target: "question_bank",
      };
    }
    return {
      stage: "screen_to_onsite",
      headline: "Screens are stalling before later rounds",
      explanation:
        "Fewer than 35% of logged screens moved to a technical or onsite round. Sharpen your 60-second pitch and check for knockout criteria or comp mismatch.",
      next_action_label: "Review triage preferences",
      next_action_target: "triage",
    };
  }
  if (interviewing >= 4 && offer * 100 < interviewing * 20) {
    if (stumpedCount > 0) {
      const noun = stumpedCount === 1 ? "question" : "questions";
      return {
        stage: "onsite_to_offer",
        headline: "Interviews are stalling before offers",
        explanation: `Under 20% of interviewing chapters converted to offers. Strengthen quantified story depth and revisit ${stumpedCount} stumped ${noun} from your debriefs.`,
        next_action_label: "Practice weak spots in Question Bank",
        next_action_target: "question_bank",
      };
    }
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
