/**
 * Pure deterministic helpers for Round-Specific Interview Pocket mode,
 * Two-Way Interview Question checklists, and Curveball Recovery anchors.
 * Zero LLM calls and zero fabricated facts.
 */

import type { ProofItem, RequirementMatch } from "../types.ts";
import type { StarStory } from "./authorship.ts";
import {
  cleanProseText,
  containsEvidenceTerm,
  tokenizeForMatching,
  truncateAtWord,
} from "./proseHygiene.ts";

export type InterviewRound =
  | "all"
  | "recruiter"
  | "hiring_manager"
  | "technical"
  | "final";

export interface RoundTabDef {
  id: InterviewRound;
  label: string;
}

export interface RoundFocusGuide {
  label: string;
  summary: string;
  watchFor: string;
}

export interface RoundVisibility {
  showPitch: boolean;
  showWhy: boolean;
  showStories: boolean;
  showTalkingPoints: boolean;
  showCurveballs: boolean;
  showTwoWay: boolean;
  storyLimit: number | null;
}

export interface TwoWayQuestion {
  id: string;
  question: string;
  signal: string;
}

export interface CurveballAnchor {
  id: string;
  prompt: string;
  honestBoundary: string;
  proofTitle: string;
  proofSnippet: string;
  bridgeLine: string;
}

export const INTERVIEW_ROUND_TABS: ReadonlyArray<RoundTabDef> = [
  { id: "all", label: "Full card" },
  { id: "recruiter", label: "Recruiter screen" },
  { id: "hiring_manager", label: "Hiring manager" },
  { id: "technical", label: "Technical / case" },
  { id: "final", label: "Final / leadership" },
];

export const ROUND_FOCUS_GUIDES: Record<InterviewRound, RoundFocusGuide> = {
  all: {
    label: "Full card",
    summary: "Complete prep sheet. Switch to a round above to trim down to what that call actually tests.",
    watchFor: "In the room: rephrase the question aloud first, anchor every result in a real number, and tie back to one company value.",
  },
  recruiter: {
    label: "Recruiter screen",
    summary: "They are checking role fit, timeline, location or work-auth alignment, and whether your pitch matches the seat.",
    watchFor: "Keep answers under 90 seconds. Save deep implementation details for the technical round.",
  },
  hiring_manager: {
    label: "Hiring manager",
    summary: "They are testing ownership, how you pick problems, and whether you have shipped work close to their first 90-day goals.",
    watchFor: "Lead with your decision and trade-off, then give the measurable result.",
  },
  technical: {
    label: "Technical / case",
    summary: "They are testing how you reason through constraints, debug ambiguity, and state limits honestly.",
    watchFor: "Think aloud, name assumptions early, and anchor edge cases in systems you actually built.",
  },
  final: {
    label: "Final / leadership",
    summary: "They are testing cross-team judgment, how you handle disagreement, and whether your values match how they work.",
    watchFor: "Treat the call as a two-way conversation. Ask how decisions, promotion, and trade-offs work in practice.",
  },
};

export function getRoundVisibility(round: InterviewRound): RoundVisibility {
  switch (round) {
    case "recruiter":
      return {
        showPitch: true,
        showWhy: true,
        showStories: false,
        showTalkingPoints: false,
        showCurveballs: true,
        showTwoWay: true,
        storyLimit: 0,
      };
    case "hiring_manager":
      return {
        showPitch: true,
        showWhy: true,
        showStories: true,
        showTalkingPoints: true,
        showCurveballs: true,
        showTwoWay: true,
        storyLimit: 2,
      };
    case "technical":
      return {
        showPitch: false,
        showWhy: false,
        showStories: true,
        showTalkingPoints: true,
        showCurveballs: true,
        showTwoWay: true,
        storyLimit: 4,
      };
    case "final":
      return {
        showPitch: false,
        showWhy: true,
        showStories: true,
        showTalkingPoints: false,
        showCurveballs: true,
        showTwoWay: true,
        storyLimit: 3,
      };
    case "all":
    default:
      return {
        showPitch: true,
        showWhy: true,
        showStories: true,
        showTalkingPoints: true,
        showCurveballs: true,
        showTwoWay: true,
        storyLimit: null,
      };
  }
}

const ROUND_STORY_CUES: Record<Exclude<InterviewRound, "all" | "recruiter">, readonly string[]> = {
  hiring_manager: [
    "ownership", "owned", "product", "goal", "metric", "impact", "revenue",
    "activation", "roadmap", "stakeholder", "cross-team", "priority", "launch",
  ],
  technical: [
    "technical", "architecture", "latency", "runtime", "pipeline", "model",
    "sql", "dbt", "bigquery", "api", "debug", "partition", "migration", "test",
    "trade-off", "tradeoff", "scale", "performance", "cost", "query",
  ],
  final: [
    "leadership", "mentor", "hiring", "conflict", "disagree", "align",
    "alignment", "director", "rfc", "team", "culture", "value", "executive",
    "cross-team", "org", "communication", "ownership",
  ],
};

function scoreStoryForRound(story: StarStory, cues: readonly string[]): number {
  const haystack = [
    story.title,
    story.useFor,
    story.situation,
    story.task,
    story.action,
    story.result,
    story.reflection,
  ]
    .join(" ")
    .toLowerCase();
  let score = 0;
  for (const cue of cues) {
    if (haystack.includes(cue)) score += 1;
  }
  return score;
}

/**
 * Reorder STAR stories so the strongest matches for the active round appear
 * first, keeping the original order as tie-breaker and never dropping stories.
 */
export function prioritizeStoriesForRound(
  stories: ReadonlyArray<StarStory>,
  round: InterviewRound,
): StarStory[] {
  if (stories.length <= 1 || round === "all" || round === "recruiter") {
    return [...stories];
  }
  const cues = ROUND_STORY_CUES[round];
  return stories
    .map((story, idx) => ({ story, idx, score: scoreStoryForRound(story, cues) }))
    .sort((a, b) => b.score - a.score || a.idx - b.idx)
    .map((entry) => entry.story);
}

export interface TwoWayInput {
  round: InterviewRound;
  jobText?: string;
  companyValues?: string;
  unfilledGaps?: ReadonlyArray<string>;
  requirementMatches?: ReadonlyArray<RequirementMatch>;
}

function firstCleanTerm(items: ReadonlyArray<string> | undefined): string {
  for (const raw of items ?? []) {
    const clean = cleanProseText(raw);
    if (clean) return clean;
  }
  return "";
}

/**
 * Generate 4-5 sharp, non-generic questions to ask the interviewer, grounded
 * in real signals from the job description, gaps, and saved company values.
 */
export function buildTwoWayQuestions(input: TwoWayInput): TwoWayQuestion[] {
  const jd = cleanProseText(input.jobText ?? "");
  const values = cleanProseText(input.companyValues ?? "");
  const topGap = firstCleanTerm(input.unfilledGaps);
  const partialReq = (input.requirementMatches ?? []).find(
    (r) => r.status === "partial" || r.status === "gap",
  );
  const firstGapLabel =
    topGap || firstCleanTerm(partialReq?.missing) || "";

  const isRemote = /\b(remote|distributed|async|timezone|time zone)\b/i.test(jd);
  const isCrossFunc = /\b(cross-functional|partner with|stakeholder|product manager|design)\b/i.test(jd);
  const isScaling = /\b(scale|scaling|high-volume|growth|migration|platform)\b/i.test(jd);
  const valueExcerpt = values
    ? values.split(/[,.;\n]/).map((s) => s.trim()).find((s) => s.length >= 3 && s.length <= 45) ?? ""
    : "";

  const questions: TwoWayQuestion[] = [];
  const push = (question: string, signal: string) => {
    const cleanQ = cleanProseText(question);
    if (!cleanQ || !cleanQ.endsWith("?")) return;
    if (questions.some((existing) => existing.question.toLowerCase() === cleanQ.toLowerCase())) {
      return;
    }
    questions.push({
      id: `${input.round}-${questions.length + 1}`,
      question: cleanQ,
      signal: cleanProseText(signal),
    });
  };

  if (input.round === "recruiter") {
    push(
      "What made the team open this role now, and what does the interview loop look like from here?",
      "Clarifies urgency, headcount backing, and round structure.",
    );
    push(
      firstGapLabel
        ? `The posting mentions ${firstGapLabel}. Is that required on day one, or can someone ramp into it after joining?`
        : "Which two requirements are true must-haves on day one versus skills someone can pick up on the team?",
      firstGapLabel ? `Checks flexibility on gap: ${firstGapLabel}.` : "Separates hard gates from nice-to-haves.",
    );
    push(
      "What compensation band and level are budgeted for this opening?",
      "Prevents mismatch before investing in later rounds.",
    );
    if (isRemote) {
      push(
        "Which hours does the team overlap live, and how much work happens asynchronously?",
        "JD references remote or distributed collaboration.",
      );
    } else {
      push(
        "How does the hiring manager describe a strong first 90 days in this seat?",
        "Gives you the exact frame to use in the next round.",
      );
    }
    return questions.slice(0, 5);
  }

  if (input.round === "technical") {
    push(
      firstGapLabel
        ? `How is ${firstGapLabel} set up in production today, and where does it still break or slow the team down?`
        : "What is the biggest bottleneck in your current technical stack or workflow right now?",
      firstGapLabel ? `Surfaces real depth around ${firstGapLabel}.` : "Reveals real technical debt vs. greenfield work.",
    );
    push(
      isScaling
        ? "As usage grew, which technical shortcut stopped holding up first, and how did you decide when to replace it?"
        : "When did you last choose a simpler approach over a heavier system, and how did that play out?",
      "Tests how the team weighs trade-offs and maintenance cost.",
    );
    push(
      "How do design reviews, code reviews, and testing work before a change ships?",
      "Shows engineering rigor and feedback culture.",
    );
    push(
      "What kind of work would land on my plate in the first month versus month three?",
      "Maps onboarding expectations to your actual strengths.",
    );
    return questions.slice(0, 5);
  }

  if (input.round === "final") {
    push(
      valueExcerpt
        ? `You list "${valueExcerpt}" as a team value. What is a recent decision where that principle changed the outcome?`
        : "What is a recent trade-off where leadership chose quality or focus over shipping faster?",
      valueExcerpt ? "Checks how stated values hold up in practice." : "Tests whether stated priorities match behavior.",
    );
    push(
      "When two teams disagree on priority or scope, how does the decision actually get made?",
      "Shows decision authority and conflict norms.",
    );
    push(
      "What has separated people who got promoted or expanded their scope here from those who stalled?",
      "Clarifies growth criteria before you accept.",
    );
    push(
      "Six months from now, what result would make you glad you hired for this role?",
      "Locks in success criteria for the offer conversation.",
    );
    return questions.slice(0, 5);
  }

  // "hiring_manager" and "all"
  push(
    "What problem would you want this hire to solve first in the initial 90 days?",
    "Turns the call into a concrete scope discussion.",
  );
  push(
    firstGapLabel
      ? `How central is ${firstGapLabel} in the first quarter, and who on the team owns it today?`
      : "Which skills from the posting matter most right away versus later in the year?",
    firstGapLabel ? `Checks real weight of gap: ${firstGapLabel}.` : "Prioritizes where to focus your stories.",
  );
  if (isCrossFunc) {
    push(
      "How closely does this role work with product, design, or stakeholders when scoping new projects?",
      "JD highlights cross-functional partnership.",
    );
  }
  push(
    valueExcerpt
      ? `How does "${valueExcerpt}" show up in your weekly reviews or planning?`
      : "What does a healthy week look like on this team, including meetings and uninterrupted work?",
    "Checks operating rhythm before committing.",
  );
  push(
    "What has been the hardest part of filling this role or keeping the previous project moving?",
    "Uncovers hidden constraints or risks early.",
  );
  return questions.slice(0, 5);
}

export interface CurveballInput {
  unfilledGaps?: ReadonlyArray<string>;
  requirementMatches?: ReadonlyArray<RequirementMatch>;
  stories?: ReadonlyArray<StarStory>;
  vaultItems?: ReadonlyArray<ProofItem>;
}

interface ProofCandidate {
  title: string;
  text: string;
  snippet: string;
}

function buildCandidates(
  stories: ReadonlyArray<StarStory>,
  vaultItems: ReadonlyArray<ProofItem>,
): ProofCandidate[] {
  const candidates: ProofCandidate[] = [];
  for (const story of stories) {
    const snippetSource = story.result || story.action || story.situation || "";
    const snippet = truncateAtWord(snippetSource, 180);
    if (!story.title.trim() || !snippet) continue;
    candidates.push({
      title: cleanProseText(story.title),
      text: [story.title, story.useFor, story.situation, story.task, story.action, story.result].join(" "),
      snippet,
    });
  }
  for (const item of vaultItems) {
    const snippet = truncateAtWord(item.story, 180);
    if (!item.title.trim() || !snippet) continue;
    candidates.push({
      title: cleanProseText(item.title),
      text: [item.title, item.story, ...(item.skills ?? [])].join(" "),
      snippet,
    });
  }
  return candidates;
}

function pickClosestCandidate(
  targetText: string,
  candidates: ReadonlyArray<ProofCandidate>,
  usedTitles: Set<string>,
): ProofCandidate | null {
  if (candidates.length === 0) return null;
  const targetTokens = tokenizeForMatching(targetText);
  let best: { candidate: ProofCandidate; score: number } | null = null;
  for (const candidate of candidates) {
    if (usedTitles.has(candidate.title.toLowerCase())) continue;
    const candTokens = tokenizeForMatching(candidate.text);
    let score = 0;
    for (const tok of targetTokens) {
      if (candTokens.has(tok) || containsEvidenceTerm(candidate.text, tok)) {
        score += 1;
      }
    }
    if (!best || score > best.score) {
      best = { candidate, score };
    }
  }
  return best?.candidate ?? candidates[0] ?? null;
}

/**
 * Map real gaps and partial requirements to the closest verified STAR story or
 * Proof Vault entry, paired with an explicit honest boundary line so you never
 * pretend to hold experience you lack.
 */
export function buildCurveballAnchors(input: CurveballInput): CurveballAnchor[] {
  const candidates = buildCandidates(input.stories ?? [], input.vaultItems ?? []);
  const anchors: CurveballAnchor[] = [];
  const usedTitles = new Set<string>();
  const seenTargets = new Set<string>();

  const targets: Array<{ label: string; context: string; isPartial: boolean }> = [];
  for (const rawGap of input.unfilledGaps ?? []) {
    const label = cleanProseText(rawGap);
    if (!label || seenTargets.has(label.toLowerCase())) continue;
    seenTargets.add(label.toLowerCase());
    targets.push({ label, context: label, isPartial: false });
    if (targets.length >= 3) break;
  }

  if (targets.length < 3) {
    for (const req of input.requirementMatches ?? []) {
      if (req.status !== "partial" && req.status !== "gap") continue;
      const missingLabel = firstCleanTerm(req.missing);
      const label = missingLabel || truncateAtWord(req.requirement, 64);
      if (!label || seenTargets.has(label.toLowerCase())) continue;
      seenTargets.add(label.toLowerCase());
      targets.push({
        label,
        context: `${label} ${req.requirement}`,
        isPartial: req.status === "partial" && !missingLabel,
      });
      if (targets.length >= 3) break;
    }
  }

  for (const target of targets) {
    const proof = pickClosestCandidate(target.context, candidates, usedTitles);
    if (proof) usedTitles.add(proof.title.toLowerCase());
    anchors.push({
      id: `curveball-${anchors.length + 1}`,
      prompt: `If asked directly about ${target.label}`,
      honestBoundary: target.isPartial
        ? `Be explicit about which parts of ${target.label} you have and have not owned directly.`
        : `I have not used ${target.label} directly in production yet.`,
      proofTitle: proof ? proof.title : "Add a related story in Proof Vault",
      proofSnippet: proof
        ? proof.snippet
        : "Save your closest real project or learning experiment so you have a grounded comparison ready.",
      bridgeLine: proof
        ? `Bridge directly to "${proof.title}" and explain which problem constraints or trade-offs overlap, plus how you ramp on new tooling.`
        : `State the limit plainly, then walk through how you learned an adjacent tool or concept from scratch.`,
    });
  }

  if (anchors.length === 0) {
    const fallbackProof = pickClosestCandidate("trade-off ambiguous scope deadline", candidates, usedTitles);
    anchors.push({
      id: "curveball-1",
      prompt: "If caught off guard by an unfamiliar scenario or tool",
      honestBoundary: "Pause, name the gap or assumption clearly, and keep the scope honest instead of guessing.",
      proofTitle: fallbackProof ? fallbackProof.title : "Add a real problem-solving story in Proof Vault",
      proofSnippet: fallbackProof
        ? fallbackProof.snippet
        : "Save a project where you worked through ambiguity or missing context.",
      bridgeLine: fallbackProof
        ? `Anchor your reasoning in "${fallbackProof.title}" and describe how you broke the problem down step by step.`
        : "Outline the constraints you would verify first, then share the closest decision you owned.",
    });
  }

  return anchors;
}
