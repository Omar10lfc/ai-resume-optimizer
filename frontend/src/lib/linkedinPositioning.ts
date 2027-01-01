/**
 * Pure deterministic LinkedIn positioning and inbound recruiter audit.
 * Uses only verified Proof Vault stories and base resume facts. Zero LLM calls,
 * zero fabricated skills, and zero generic phrasing.
 */

import type { ProofItem } from "../types.ts";
import {
  cleanProseText,
  containsEvidenceTerm,
  extractEvidenceKeywords,
  extractOutcomeMetrics,
  scanProseHygiene,
  tokenizeForMatching,
  tokenizeRoleTitle,
} from "./proseHygiene.ts";

export const LINKEDIN_HEADLINE_MAX = 220;
export const LINKEDIN_ABOUT_MAX = 2600;

export interface LinkedInHeadlineOption {
  id: string;
  label: string;
  text: string;
}

export interface KeywordAlignment {
  verifiedReady: string[];
  missingFromCurrentProfile: string[];
  notInProofYet: string[];
}

export interface CurrentProfileAudit {
  flaggedPhrases: string[];
  pigeonholeRisk: boolean;
  pigeonholeNote: string;
}

export interface LinkedInPositioningResult {
  headlines: LinkedInHeadlineOption[];
  aboutDraft: string;
  verifiedSkills: string[];
  selectedStories: ProofItem[];
  keywordAlignment: KeywordAlignment;
  currentProfileAudit: CurrentProfileAudit;
}

export interface LinkedInPositioningInput {
  targetRole: string;
  targetJd?: string;
  currentHeadline?: string;
  currentAbout?: string;
  vaultItems: ReadonlyArray<ProofItem>;
  baseResumeText?: string;
  selectedVaultIds?: ReadonlyArray<number>;
}

function clampPreservingNewlines(text: string, maxLen: number): string {
  const normalized = text.replace(/\r\n/g, "\n").trim();
  if (normalized.length <= maxLen) return normalized;
  const sliced = normalized.slice(0, maxLen - 1);
  const lastBreak = Math.max(sliced.lastIndexOf("\n"), sliced.lastIndexOf(" "));
  const cut = lastBreak > maxLen * 0.6 ? sliced.slice(0, lastBreak) : sliced;
  return cut.trim().replace(/[|,;/]+$/, "");
}

function isLikelyContactOrHeaderLine(raw: string): boolean {
  const line = raw.trim();
  if (!line) return true;
  if (/[@]|\bhttps?:\/\/|\bwww\.|\blinkedin\.com|\bgithub\.com/i.test(line)) return true;
  if (/\b\d{3}[-.\s)]\s?\d{3}[-.\s]\d{4}\b|\+\d[\d\s()-]{7,}/.test(line)) return true;
  if ((line.match(/\|/g) ?? []).length >= 2) return true;
  return false;
}

function pickDefaultStories(
  vaultItems: ReadonlyArray<ProofItem>,
  targetContext: string,
  selectedVaultIds?: ReadonlyArray<number>,
): ProofItem[] {
  if (selectedVaultIds && selectedVaultIds.length > 0) {
    const idSet = new Set(selectedVaultIds);
    const chosen = vaultItems.filter((item) => idSet.has(item.id));
    if (chosen.length > 0) return chosen.slice(0, 3);
  }
  const targetTokens = tokenizeForMatching(targetContext);
  return [...vaultItems]
    .map((item, idx) => {
      const hay = [item.title, item.story, ...(item.skills ?? [])].join(" ");
      let score = 0;
      for (const tok of targetTokens) {
        if (containsEvidenceTerm(hay, tok)) score += 1;
      }
      if (extractOutcomeMetrics(item.story, 2).length > 0) score += 0.5;
      return { item, idx, score };
    })
    .sort((a, b) => b.score - a.score || a.idx - b.idx)
    .slice(0, 3)
    .map((entry) => entry.item);
}

function collectVerifiedEvidenceText(
  vaultItems: ReadonlyArray<ProofItem>,
  baseResumeText: string,
): string {
  const vaultPart = vaultItems
    .map((item) => [item.title, item.story, ...(item.skills ?? [])].join(" "))
    .join("\n");
  return `${vaultPart}\n${baseResumeText}`.trim();
}

function collectVerifiedSkills(
  vaultItems: ReadonlyArray<ProofItem>,
  baseResumeText: string,
  targetKeywords: ReadonlyArray<string>,
): string[] {
  const evidenceText = collectVerifiedEvidenceText(vaultItems, baseResumeText);
  const out: string[] = [];
  const seen = new Set<string>();

  const addIfNew = (raw: string) => {
    const clean = cleanProseText(raw);
    if (!clean) return;
    const key = clean.toLowerCase();
    if (seen.has(key)) return;
    if (scanProseHygiene(clean).length > 0) return;
    seen.add(key);
    out.push(clean);
  };

  // Prioritize verified skills that also appear in the target JD.
  for (const kw of targetKeywords) {
    if (containsEvidenceTerm(evidenceText, kw)) addIfNew(kw);
  }
  // Then include explicit Proof Vault skill tags.
  for (const item of vaultItems) {
    for (const skill of item.skills ?? []) {
      addIfNew(skill);
    }
  }
  // Finally pull evidence keywords from resume + vault stories.
  for (const kw of extractEvidenceKeywords(evidenceText, 16)) {
    addIfNew(kw);
  }

  return out.slice(0, 12);
}

function summarizeStoryForAbout(item: ProofItem): { line: string; flaggedTitleHits: string[] } {
  const raw = cleanProseText(item.story);
  const safeSentence = raw
    .split(/(?<=[.!?])\s+/)
    .map((s) => s.trim())
    .filter((s) => s.length > 0 && scanProseHygiene(s).length === 0)
    .slice(0, 2)
    .join(" ");
  const title = cleanProseText(item.title);
  const flaggedTitleHits = scanProseHygiene(title);
  if (safeSentence) {
    return {
      line: flaggedTitleHits.length > 0 ? `- ${safeSentence}` : `- ${title}: ${safeSentence}`,
      flaggedTitleHits,
    };
  }
  return {
    line: flaggedTitleHits.length > 0 ? "" : `- ${title}`,
    flaggedTitleHits,
  };
}

function cleanRoleLabel(rawRole: string): string {
  return cleanProseText(rawRole).slice(0, 80);
}

/**
 * Build plain-English LinkedIn headlines, an About draft, a keyword alignment
 * checklist, and an audit of the user's current pasted profile text.
 */
export function buildLinkedInPositioning(
  input: LinkedInPositioningInput,
): LinkedInPositioningResult {
  const role = cleanRoleLabel(input.targetRole);
  const targetJd = cleanProseText(input.targetJd ?? "");
  const currentHeadline = cleanProseText(input.currentHeadline ?? "");
  const currentAbout = cleanProseText(input.currentAbout ?? "");
  const baseResumeText = input.baseResumeText ?? "";
  const evidenceText = collectVerifiedEvidenceText(input.vaultItems, baseResumeText);

  const targetKeywords = targetJd ? extractEvidenceKeywords(targetJd, 20) : [];
  const verifiedSkills = collectVerifiedSkills(input.vaultItems, baseResumeText, targetKeywords);
  const selectedStories = pickDefaultStories(
    input.vaultItems,
    `${role} ${targetJd}`,
    input.selectedVaultIds,
  );

  // Extract one real outcome metric ($, %, x) from selected Proof Vault stories only.
  const firstRealMetric = extractOutcomeMetrics(
    selectedStories.map((s) => s.story).join("\n"),
    2,
  )[0];

  const topSkills3 = verifiedSkills.slice(0, 3);
  const topSkills5 = verifiedSkills.slice(0, 5);
  const prefix = role ? `${role} | ` : "";

  const headline1 = clampPreservingNewlines(
    topSkills3.length > 0
      ? `${prefix}${topSkills3.join(", ")}`
      : role || "Add a Proof Vault story to sharpen this headline",
    LINKEDIN_HEADLINE_MAX,
  );

  const headline2 = clampPreservingNewlines(
    topSkills3.length >= 2 && firstRealMetric
      ? `${prefix}${topSkills3.slice(0, 2).join(" & ")} | Delivered ${firstRealMetric} impact in past work`
      : topSkills5.length > 0
        ? `${prefix}Hands-on work with ${topSkills5.slice(0, 4).join(", ")}`
        : role
          ? `${role} | Add a Proof Vault metric to personalize this line`
          : "Add a Proof Vault story to personalize this headline",
    LINKEDIN_HEADLINE_MAX,
  );

  const firstStoryTitle = selectedStories[0] ? cleanProseText(selectedStories[0].title) : "";
  const safeStoryTitle =
    firstStoryTitle && scanProseHygiene(firstStoryTitle).length === 0 ? firstStoryTitle : "";
  const headline3 = clampPreservingNewlines(
    safeStoryTitle
      ? `${prefix}${safeStoryTitle}${topSkills3[0] ? ` (${topSkills3[0]})` : ""}`
      : topSkills3.length > 0
        ? `${topSkills3.join(" | ")}${role ? ` | Targeting ${role} roles` : ""}`
        : role
          ? `Open to ${role} roles`
          : "Add a Proof Vault story to highlight real work",
    LINKEDIN_HEADLINE_MAX,
  );

  const headlines: LinkedInHeadlineOption[] = [
    { id: "direct", label: "Direct search match", text: headline1 },
    { id: "outcome", label: "Skills and outcome", text: headline2 },
    { id: "project", label: "Lead with real work", text: headline3 },
  ];

  // Compose About draft from real evidence only.
  const aboutParagraphs: string[] = [];
  if (role && topSkills3.length > 0) {
    aboutParagraphs.push(
      `I am targeting ${role} roles where I can apply real experience in ${topSkills3.join(", ")}.`,
    );
  } else if (role) {
    aboutParagraphs.push(`I am targeting ${role} roles and sharing concrete work below.`);
  } else if (topSkills3.length > 0) {
    aboutParagraphs.push(`My recent work centers on ${topSkills3.join(", ")}.`);
  }

  const storyTitleFlaggedPhrases: string[] = [];
  if (selectedStories.length > 0) {
    const summarized = selectedStories.map(summarizeStoryForAbout);
    for (const s of summarized) storyTitleFlaggedPhrases.push(...s.flaggedTitleHits);
    const safeLines = summarized.map((s) => s.line).filter(Boolean);
    if (safeLines.length > 0) {
      aboutParagraphs.push("Recent work I can talk through in detail:");
      aboutParagraphs.push(safeLines.join("\n"));
    }
  } else if (baseResumeText.trim()) {
    const candidateLines = baseResumeText
      .split(/\r?\n/)
      .filter((raw) => !isLikelyContactOrHeaderLine(raw));
    const bulletLines = candidateLines
      .filter((raw) => /^\s*[-*•]\s+/.test(raw))
      .map((raw) => cleanProseText(raw.replace(/^\s*[-*•]\s+/, "")))
      .filter((l) => l.length >= 20 && scanProseHygiene(l).length === 0);
    const fallbackLines = (bulletLines.length > 0
      ? bulletLines
      : candidateLines
          .map((raw) => cleanProseText(raw))
          .filter((l) => l.length >= 25 && /\s/.test(l) && scanProseHygiene(l).length === 0)
    ).slice(0, 2);
    if (fallbackLines.length > 0) {
      aboutParagraphs.push(
        `Selected work from my background:\n${fallbackLines.map((l) => `- ${l}`).join("\n")}`,
      );
    }
  }

  if (topSkills5.length > 0) {
    aboutParagraphs.push(`Core tools and methods I use: ${topSkills5.join(", ")}.`);
  }

  aboutParagraphs.push(
    role
      ? `Open to conversations about ${role} teams and concrete problems you are hiring to solve.`
      : "Open to conversations about teams hiring for this skill set.",
  );

  let aboutDraft = aboutParagraphs.join("\n\n").trim();
  if (aboutDraft.length > LINKEDIN_ABOUT_MAX) {
    aboutDraft = clampPreservingNewlines(aboutDraft, LINKEDIN_ABOUT_MAX);
  }

  // Partition target JD keywords against real evidence and current LinkedIn text.
  const currentProfileText = `${currentHeadline}\n${currentAbout}`.trim();
  const keywordPool = targetKeywords.length > 0 ? targetKeywords : verifiedSkills;
  const verifiedReady: string[] = [];
  const missingFromCurrentProfile: string[] = [];
  const notInProofYet: string[] = [];

  for (const kw of keywordPool) {
    const inEvidence = containsEvidenceTerm(evidenceText, kw);
    if (!inEvidence) {
      notInProofYet.push(kw);
      continue;
    }
    if (currentProfileText && !containsEvidenceTerm(currentProfileText, kw)) {
      missingFromCurrentProfile.push(kw);
    } else {
      verifiedReady.push(kw);
    }
  }

  // Audit current pasted profile for generic phrasing and title pigeonholing.
  const flaggedPhrases = [...new Set([...scanProseHygiene(currentProfileText), ...storyTitleFlaggedPhrases])];
  let pigeonholeRisk = false;
  let pigeonholeNote = "Add your current headline to check for title mismatch.";

  if (currentHeadline && role) {
    const roleTokens = tokenizeRoleTitle(role);
    const headlineTokens = tokenizeRoleTitle(currentHeadline);
    let overlap = 0;
    for (const tok of roleTokens) {
      if (headlineTokens.has(tok)) overlap += 1;
    }
    if (roleTokens.size > 0 && overlap < Math.min(2, roleTokens.size)) {
      pigeonholeRisk = true;
      pigeonholeNote = `Your current headline does not clearly signal "${role}". Recruiters scanning titles may keep routing you toward your previous role.`;
    } else {
      pigeonholeNote = `Your current headline already includes terms matching "${role}".`;
    }
  } else if (currentHeadline) {
    pigeonholeNote = "Enter a target role to check whether your headline points recruiters to the right track.";
  }

  return {
    headlines,
    aboutDraft,
    verifiedSkills,
    selectedStories,
    keywordAlignment: {
      verifiedReady,
      missingFromCurrentProfile,
      notInProofYet,
    },
    currentProfileAudit: {
      flaggedPhrases,
      pigeonholeRisk,
      pigeonholeNote,
    },
  };
}
