import type { ProofItem } from "../types.ts";
import { scanProseHygiene } from "./proseHygiene.ts";

export const MAX_SNAPSHOT_LABEL_LEN = 80;
const MAX_BULLET_SKILLS = 3;

export interface ResumeSectionTarget {
  id: string;
  label: string;
  lineIndex: number;
}

export interface VaultBulletDraft {
  bullet: string;
  label: string;
  proseHits: string[];
}

const OUTCOME_LINE_RE = /^\s*Outcome:\s*(.+)$/im;
const BULLET_PREFIX_RE = /^\s*(?:[-*•·]|\d+[.)])\s*/;
const MD_HEADING_RE = /^#{1,3}\s+(.+?)\s*#*$/;
const KNOWN_PLAIN_HEADINGS = new Set<string>([
  "experience",
  "work experience",
  "professional experience",
  "employment",
  "projects",
  "selected projects",
  "key projects",
  "achievements",
  "key achievements",
  "leadership",
  "education",
  "skills",
  "technical skills",
  "summary",
  "volunteer",
  "volunteering",
  "open source",
]);

function normalizeDashesAndSpace(text: string): string {
  return (text || "")
    .replace(/\s*\u2014\s*/g, ", ")
    .replace(/\s+\u2013\s+/g, ", ")
    .replace(/[ \t]+/g, " ")
    .replace(/,\s*,+/g, ",")
    .replace(/\s+([,.;:])/g, "$1")
    .trim();
}

function stripTrailingPeriod(text: string): string {
  return text.replace(/\.+$/, "").trim();
}

function firstSentence(text: string): string {
  const clean = normalizeDashesAndSpace(text.replace(/\r?\n+/g, " "));
  if (!clean) return "";
  const match = /^(.+?[.!?])(?:\s+|$)/.exec(clean);
  return (match ? match[1] : clean).trim();
}

function normalizeForCompare(text: string): string {
  return normalizeDashesAndSpace(text)
    .replace(BULLET_PREFIX_RE, "")
    .toLowerCase()
    .replace(/[^\p{L}\p{N}]+/gu, " ")
    .trim();
}

export function buildSnapshotLabelFromProof(item: Pick<ProofItem, "title">): string {
  const cleanTitle = normalizeDashesAndSpace(item.title || "Vault entry");
  const base = `Promoted: ${cleanTitle || "Vault entry"}`;
  return base.length <= MAX_SNAPSHOT_LABEL_LEN
    ? base
    : `${base.slice(0, MAX_SNAPSHOT_LABEL_LEN - 3).trimEnd()}...`;
}

/**
 * Build an editable resume bullet strictly from a verified Proof Vault item.
 * Never fabricates metrics or claims; cleans Unicode dashes and surfaces any
 * prose-hygiene hits present in the user's raw text.
 */
export function formatVaultBulletDraft(item: ProofItem): VaultBulletDraft {
  const title = stripTrailingPeriod(normalizeDashesAndSpace(item.title || ""));
  const rawStory = String(item.story || "");
  const outcomeMatch = OUTCOME_LINE_RE.exec(rawStory);
  const candidateBody = outcomeMatch
    ? normalizeDashesAndSpace(outcomeMatch[1])
    : firstSentence(rawStory.replace(/^\s*(?:Goal|Collaborators|Technical work|Main hurdles|Disagreements|Decisions|Trade-offs|Context):\s*.*$/gim, ""));

  let body = "";
  if (title && candidateBody) {
    const titleNorm = normalizeForCompare(title);
    const bodyNorm = normalizeForCompare(candidateBody);
    if (bodyNorm === titleNorm || bodyNorm.startsWith(`${titleNorm} `)) {
      body = candidateBody;
    } else if (titleNorm.startsWith(`${bodyNorm} `)) {
      body = title;
    } else {
      body = `${title}: ${candidateBody}`;
    }
  } else {
    body = title || candidateBody;
  }

  const bodyLower = body.toLowerCase();
  const extraSkills: string[] = [];
  const seenSkills = new Set<string>();
  for (const rawSkill of Array.isArray(item.skills) ? item.skills : []) {
    const skill = normalizeDashesAndSpace(rawSkill);
    if (!skill) continue;
    const key = skill.toLowerCase();
    if (seenSkills.has(key) || bodyLower.includes(key)) continue;
    seenSkills.add(key);
    extraSkills.push(skill);
    if (extraSkills.length >= MAX_BULLET_SKILLS) break;
  }

  const bodyClean = stripTrailingPeriod(body);
  const endsWithPunct = /[.!?]$/.test(bodyClean);
  const skillSuffix = extraSkills.length > 0 ? ` (${extraSkills.join(", ")})` : "";
  const bulletText = bodyClean
    ? skillSuffix
      ? `- ${bodyClean.replace(/[.!?]+$/, "")}${skillSuffix}${endsWithPunct && !bodyClean.endsWith(".") ? bodyClean.slice(-1) : "."}`
      : `- ${bodyClean}${endsWithPunct ? "" : "."}`
    : skillSuffix
      ? `- ${extraSkills.join(", ")}.`
      : "- ";

  const bullet = normalizeDashesAndSpace(bulletText);
  return {
    bullet: bullet.startsWith("- ") ? bullet : `- ${bullet}`,
    label: buildSnapshotLabelFromProof(item),
    proseHits: scanProseHygiene(bullet),
  };
}

function isPlainSectionHeading(line: string, prevBlank: boolean): boolean {
  const trimmed = line.trim();
  if (!trimmed || trimmed.length > 48 || BULLET_PREFIX_RE.test(trimmed)) return false;
  const cleaned = trimmed.replace(/:$/, "").trim();
  const lower = cleaned.toLowerCase();
  if (KNOWN_PLAIN_HEADINGS.has(lower)) return true;
  if (prevBlank && /^[A-Z][A-Z0-9 &/-]{2,40}$/.test(cleaned)) return true;
  return false;
}

export function detectResumeSections(resumeText: string): ResumeSectionTarget[] {
  const lines = (resumeText || "").split(/\r?\n/);
  const found: ResumeSectionTarget[] = [];

  for (let i = 0; i < lines.length; i += 1) {
    const trimmed = lines[i].trim();
    if (!trimmed) continue;
    const mdMatch = MD_HEADING_RE.exec(trimmed);
    if (mdMatch) {
      const label = mdMatch[1].trim();
      // Skip the top H1 candidate name line when Markdown headings include "## "
      if (trimmed.startsWith("# ") && lines.some((l) => /^##\s+/.test(l.trim()))) {
        continue;
      }
      found.push({ id: `line:${i}`, label, lineIndex: i });
      continue;
    }
    const prevBlank = i === 0 || !lines[i - 1].trim();
    if (isPlainSectionHeading(trimmed, prevBlank)) {
      found.push({ id: `line:${i}`, label: trimmed.replace(/:$/, "").trim(), lineIndex: i });
    }
  }

  found.push({ id: "__end__", label: "End of resume", lineIndex: lines.length });
  return found;
}

export function hasMatchingBullet(resumeText: string, bullet: string): boolean {
  const needle = normalizeForCompare(bullet);
  if (!needle) return false;
  const lines = (resumeText || "").split(/\r?\n/);
  return lines.some((line) => {
    const norm = normalizeForCompare(line);
    return norm.length > 0 && norm === needle;
  });
}

export function insertBulletIntoResume(
  resumeText: string,
  sectionId: string,
  rawBullet: string,
): string {
  const singleLine = rawBullet.replace(/\r?\n+/g, " ");
  const cleanText = normalizeDashesAndSpace(singleLine).replace(BULLET_PREFIX_RE, "");
  const bulletLine = `- ${cleanText}`;
  const normalizedResume = (resumeText || "").replace(/\r\n/g, "\n").trimEnd();
  if (!normalizedResume) return bulletLine;

  if (!sectionId || sectionId === "__end__") {
    return `${normalizedResume}\n${bulletLine}`;
  }

  const sections = detectResumeSections(normalizedResume);
  const targetIdx = sections.findIndex((s) => s.id === sectionId);
  if (targetIdx < 0 || sections[targetIdx].id === "__end__") {
    return `${normalizedResume}\n${bulletLine}`;
  }

  const lines = normalizedResume.split("\n");
  const startLine = sections[targetIdx].lineIndex;
  const nextSection = sections[targetIdx + 1];
  const boundary = nextSection && nextSection.id !== "__end__" ? nextSection.lineIndex : lines.length;

  let insertAt = startLine + 1;
  for (let i = boundary - 1; i > startLine; i -= 1) {
    if (lines[i].trim().length > 0) {
      insertAt = i + 1;
      break;
    }
  }

  lines.splice(insertAt, 0, bulletLine);
  return lines.join("\n");
}
