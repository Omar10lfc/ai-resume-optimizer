/**
 * Deterministic knockout classification and grounded, draft-only answer helper
 * for the Chrome extension side panel. Never invents salary numbers, legal
 * work-authorization status, or unsupported credentials.
 */

import type { ProofItem } from "../types.ts";

export type AtsFormSite = "Greenhouse" | "Lever" | "Ashby" | "Workday" | "LinkedIn";
export type FormFieldKind = "text" | "select" | "choice";
export type KnockoutCategory = "years" | "degree" | "visa" | "salary";

export const KNOCKOUT_LABELS: Record<KnockoutCategory, string> = {
  years: "Years",
  degree: "Degree",
  visa: "Visa",
  salary: "Salary floor",
};

export interface ScannedFormQuestion {
  id: string;
  label: string;
  fieldKind: FormFieldKind;
  required: boolean;
}

export type FormScanResult =
  | {
      ok: true;
      site: AtsFormSite;
      url: string;
      questions: ScannedFormQuestion[];
    }
  | {
      ok: false;
      reason: "unsupported_page";
      message: string;
    };

export interface DraftedFormAnswer {
  id: string;
  label: string;
  fieldKind: FormFieldKind;
  required: boolean;
  knockout: KnockoutCategory | null;
  draft: string;
  source: string;
  needsUserInput: boolean;
  manualOnly: boolean;
  guidance: string;
}

export interface DraftAnswerContext {
  resumeText: string;
  coverLetter?: string;
  vaultItems?: ProofItem[];
}

const VISA_RE =
  /\b(?:visa|sponsorship|sponsor|work\s+authori[sz]ation|authori[sz]ed\s+to\s+work|legally\s+eligible|citizenship|right\s+to\s+work|immigration|h-?1b|green\s+card|(?:f-?1|stem)\s+(?:opt|cpt))\b/i;

const VISA_ACRONYM_RE = /\b(?:OPT|CPT)\b/;

const SALARY_RE =
  /\b(?:salary|compensation|pay\s+(?:range|expectation)|expected\s+pay|desired\s+pay|hourly\s+rate|total\s+comp|base\s+pay|wage|ote|remuneration)\b/i;

const DEGREE_RE =
  /\b(?:degree|bachelor|master|phd|doctorate|diploma|gpa|university|college|education|graduat(?:e|ion)|(?:academic|college|university)\s+major|field\s+of\s+study)\b/i;

const YEARS_RE =
  /\b(?:years?\s+of\s+(?:experience|exp)|how\s+many\s+years|\byoe\b|years?\s+(?:working|building|leading|managing|with))\b/i;

const MOTIVATION_RE =
  /\b(?:why\s+(?:do\s+you\s+want|are\s+you\s+interested|join|apply|us|this\s+role)|cover\s+letter|interest(?:ed)?\s+in|what\s+excites|about\s+yourself|additional\s+information|anything\s+else)\b/i;

// Case-sensitive fallback so ", MA" state codes and "380 ms" latency never match.
const STRICT_DEGREE_LINE_RE =
  /\b(?:B\.?\s?Sc?\.|B\.?\s?A\.|M\.?\s?Sc?\.|M\.?\s?A\.|Ph\.?\s?D\.|Bachelor(?:'s)?|Master(?:'s)?\s+(?:of|in)|Doctorate|University|College)\b/;

const YEARS_COUNT_RE = /\b\d+\+?\s*years?\b/i;

const ALLOWED_TWO_CHAR_SKILLS = new Set([
  "go", "ai", "ml", "ui", "ux", "ts", "js", "qa", "ci", "cd", "db", "c#", "c+",
]);

const STOPWORDS = new Set([
  "the", "and", "for", "are", "you", "how", "why", "can", "not", "any", "all",
  "has", "had", "was", "our", "out", "who", "may", "one", "two", "use", "did",
  "get", "got", "own", "now", "new", "its", "per", "via", "etc", "yes",
  "what", "when", "where", "which", "your", "with", "that", "this", "have",
  "from", "about", "tell", "describe", "share", "experience", "work", "years",
  "year", "many", "does", "will", "would", "could", "should", "please", "into",
  "more", "some", "most", "want", "join", "role", "company", "team", "here",
  "list", "give", "using", "used", "highest", "completed", "currently", "been",
  "open", "start", "date", "preferred", "location", "relocation", "apply",
  "applying", "position", "job", "candidate",
]);

export function classifyKnockoutQuestion(label: string): KnockoutCategory | null {
  if (!label) return null;
  if (VISA_RE.test(label) || VISA_ACRONYM_RE.test(label)) return "visa";
  if (SALARY_RE.test(label)) return "salary";
  if (DEGREE_RE.test(label)) return "degree";
  if (YEARS_RE.test(label)) return "years";
  return null;
}

function tokenize(text: string): string[] {
  const raw = text.toLowerCase().match(/[a-z0-9+#.]{2,}/g) ?? [];
  const out: string[] = [];
  for (const token of raw) {
    const cleaned = token.replace(/^\.+|\.+$/g, "");
    if (!cleaned || STOPWORDS.has(cleaned)) continue;
    if (cleaned.length >= 3 || ALLOWED_TWO_CHAR_SKILLS.has(cleaned)) {
      out.push(cleaned);
    }
  }
  return out;
}

function overlapScore(queryTokens: Set<string>, candidateText: string): number {
  if (queryTokens.size === 0 || !candidateText) return 0;
  const candidateTokens = new Set(tokenize(candidateText));
  let score = 0;
  for (const token of queryTokens) {
    if (candidateTokens.has(token)) score += 1;
  }
  return score;
}

function clipText(text: string, maxChars: number): string {
  const clean = text.trim();
  if (clean.length <= maxChars) return clean;
  return `${clean.slice(0, maxChars - 3).trimEnd()}...`;
}

function isEducationHeading(rawLine: string): boolean {
  const trimmed = rawLine.trim();
  if (/^#+\s*education\b/i.test(trimmed)) return true;
  return /^education\s*:?$/i.test(trimmed);
}

function isAnyHeading(rawLine: string): boolean {
  const trimmed = rawLine.trim();
  return /^#+\s+/.test(trimmed);
}

function findEducationLine(resumeText: string): string {
  const lines = resumeText.split(/\r?\n/);

  // Pass 1: Strictly inspect an explicit Education section when present.
  let hasEducationSection = false;
  let inEducation = false;
  for (const raw of lines) {
    const trimmed = raw.trim();
    if (!trimmed) continue;
    if (isEducationHeading(trimmed)) {
      hasEducationSection = true;
      inEducation = true;
      continue;
    }
    if (inEducation && isAnyHeading(trimmed)) {
      inEducation = false;
      continue;
    }
    if (inEducation) {
      return clipText(trimmed.replace(/^[-*\u2022]\s+/, ""), 240);
    }
  }
  if (hasEducationSection) return "";

  // Pass 2: Fall back to strict, case-aware credential patterns only without an Education heading.
  for (const raw of lines) {
    const line = raw.trim().replace(/^[-*\u2022]\s+/, "");
    if (!line || isAnyHeading(raw)) continue;
    if (STRICT_DEGREE_LINE_RE.test(line)) return clipText(line, 240);
  }
  return "";
}

function extractResumeLines(resumeText: string): string[] {
  const out: string[] = [];
  let inEducation = false;
  for (const raw of resumeText.split(/\r?\n/)) {
    const rawTrimmed = raw.trim();
    if (isEducationHeading(rawTrimmed)) {
      inEducation = true;
      continue;
    }
    if (isAnyHeading(rawTrimmed)) {
      inEducation = false;
      continue;
    }
    if (inEducation) continue;
    const line = rawTrimmed.replace(/^[-*\u2022]\s+/, "");
    if (!line || line.length < 12) continue;
    out.push(line);
  }
  return out;
}

function findBestVaultItem(tokens: Set<string>, items: ProofItem[]): ProofItem | null {
  let best: ProofItem | null = null;
  let bestScore = 0;
  for (const item of items) {
    const hay = `${item.title} ${item.skills.join(" ")} ${item.story}`;
    const score = overlapScore(tokens, hay);
    if (score > bestScore) {
      bestScore = score;
      best = item;
    }
  }
  return bestScore > 0 ? best : null;
}

function findBestResumeLine(
  tokens: Set<string>,
  lines: string[],
  preferYearsCount: boolean,
): { line: string; fallback: boolean } {
  let best = "";
  let bestScore = 0;
  for (const line of lines) {
    let score = overlapScore(tokens, line);
    if (preferYearsCount && YEARS_COUNT_RE.test(line) && score > 0) {
      score += 2;
    }
    if (score > bestScore) {
      bestScore = score;
      best = line;
    }
  }
  if (bestScore > 0) return { line: clipText(best, 500), fallback: false };
  // Only fall back to total-years line when the question names no specific skill/topic.
  if (preferYearsCount && tokens.size === 0) {
    const yearLine = lines.find((line) => YEARS_COUNT_RE.test(line));
    if (yearLine) return { line: clipText(yearLine, 500), fallback: true };
  }
  return { line: "", fallback: false };
}

function excerptCoverLetter(coverLetter: string): string {
  const paragraphs = coverLetter
    .split(/\r?\n\s*\r?\n/)
    .map((p) => p.trim())
    .filter(Boolean);
  if (paragraphs.length === 0) return "";
  return clipText(paragraphs.slice(0, 2).join("\n\n"), 600);
}

export function draftFormAnswers(
  questions: ScannedFormQuestion[],
  ctx: DraftAnswerContext,
): DraftedFormAnswer[] {
  const resumeText = ctx.resumeText || "";
  const coverLetter = ctx.coverLetter || "";
  const vaultItems = ctx.vaultItems ?? [];
  const resumeLines = extractResumeLines(resumeText);

  return questions.map((q): DraftedFormAnswer => {
    const knockout = classifyKnockoutQuestion(q.label);
    const manualOnly = q.fieldKind === "choice" || q.fieldKind === "select";
    const manualHint = manualOnly ? " Select the matching option manually on the page." : "";

    if (knockout === "salary") {
      return {
        ...q,
        knockout,
        draft: "",
        source: "Needs your input",
        needsUserInput: true,
        manualOnly,
        guidance: `Enter your own target compensation. Canto never invents salary numbers.${manualHint}`,
      };
    }

    if (knockout === "visa") {
      return {
        ...q,
        knockout,
        draft: "",
        source: "Needs your input",
        needsUserInput: true,
        manualOnly,
        guidance: `Answer work authorization and sponsorship questions directly from your legal status.${manualHint}`,
      };
    }

    if (knockout === "degree") {
      const eduLine = findEducationLine(resumeText);
      if (eduLine) {
        return {
          ...q,
          knockout,
          draft: eduLine,
          source: "Resume education",
          needsUserInput: false,
          manualOnly,
          guidance: manualOnly
            ? "Use this education line as a reference and select the matching option manually."
            : "Grounded in your active resume education section.",
        };
      }
      return {
        ...q,
        knockout,
        draft: "",
        source: "Needs your input",
        needsUserInput: true,
        manualOnly,
        guidance: `No matching degree line found in your active resume. Enter your education details directly.${manualHint}`,
      };
    }

    if (MOTIVATION_RE.test(q.label)) {
      const letterDraft = excerptCoverLetter(coverLetter);
      if (letterDraft) {
        return {
          ...q,
          knockout,
          draft: letterDraft,
          source: "Active cover letter",
          needsUserInput: false,
          manualOnly,
          guidance: `Drafted from your active cover letter. Review for tone before pasting.${manualHint}`,
        };
      }
    }

    const tokens = new Set(tokenize(q.label));
    const preferYears = knockout === "years";

    const vaultHit = findBestVaultItem(tokens, vaultItems);
    if (vaultHit) {
      const draft = clipText(vaultHit.story, 500);
      const needsConfirm = preferYears && !YEARS_COUNT_RE.test(draft);
      return {
        ...q,
        knockout,
        draft,
        source: `Proof Vault: ${vaultHit.title}`,
        needsUserInput: needsConfirm,
        manualOnly,
        guidance: needsConfirm
          ? `Confirm your exact year count before pasting.${manualHint}`
          : `Grounded in your Proof Vault.${manualHint}`,
      };
    }

    const resumeHit = findBestResumeLine(tokens, resumeLines, preferYears);
    if (resumeHit.line) {
      const needsConfirm = resumeHit.fallback || (preferYears && !YEARS_COUNT_RE.test(resumeHit.line));
      return {
        ...q,
        knockout,
        draft: resumeHit.line,
        source: "Active resume",
        needsUserInput: needsConfirm,
        manualOnly,
        guidance: needsConfirm
          ? `Confirm your exact year count before pasting.${manualHint}`
          : `Grounded in your active resume.${manualHint}`,
      };
    }

    return {
      ...q,
      knockout,
      draft: "",
      source: "Needs your input",
      needsUserInput: true,
      manualOnly,
      guidance: `No matching evidence found in your active chapter or Proof Vault. Write this answer directly.${manualHint}`,
    };
  });
}
