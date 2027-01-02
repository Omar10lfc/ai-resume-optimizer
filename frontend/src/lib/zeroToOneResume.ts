import type { ProofItem } from "../types.ts";
import { validateEvidenceUrl } from "./bragTimeline.ts";
import { cleanProseText, scanProseHygiene } from "./proseHygiene.ts";

export type RegionalNormPreset = "us_ca" | "eu_uk_mena";
export type ZeroToOneEntryKind = "project" | "internship" | "freelance" | "volunteering";
export type ZeroToOneStepId = "contact" | "education" | "entries" | "skills" | "review";

export interface ZeroToOneEducation {
  id: string;
  institution: string;
  degree: string;
  location: string;
  dates: string;
  grade: string;
  coursework: string;
}

export interface ZeroToOneExperienceEntry {
  id: string;
  kind: ZeroToOneEntryKind;
  title: string;
  orgOrStack: string;
  location: string;
  dates: string;
  evidenceUrl: string;
  bulletsText: string;
  sourceProofId?: number;
}

export interface ZeroToOneDraft {
  preset: RegionalNormPreset;
  fullName: string;
  headline: string;
  email: string;
  phone: string;
  location: string;
  linkedinUrl: string;
  githubUrl: string;
  portfolioUrl: string;
  summary: string;
  education: ZeroToOneEducation[];
  entries: ZeroToOneExperienceEntry[];
  coreSkills: string;
  toolsSkills: string;
  languages: string;
}

export interface ZeroToOneValidationIssue {
  step: ZeroToOneStepId;
  field: string;
  message: string;
}

export interface ZeroToOneValidationResult {
  valid: boolean;
  issues: ZeroToOneValidationIssue[];
}

export interface ZeroToOneAssemblyResult {
  markdown: string;
  proseHits: string[];
  stats: {
    sections: number;
    entries: number;
    bullets: number;
    skills: number;
    chars: number;
  };
}

const UNICODE_DASH_RE = /[\u2010\u2011\u2012\u2013\u2014\u2015\u2212]/g;
const LEADING_BULLET_RE = /^\s*(?:[-*+\u2022]|\d+[.)])\s+/;
const MAX_DEFAULT_RESUME_CHARS = 12000;

function sanitizePipeField(raw: string | null | undefined): string {
  return (raw ?? "")
    .replace(/\[([^\]]+)\]\([^)]*\)/g, "$1")
    .replace(/[[\]*|]/g, (ch) => (ch === "|" ? "/" : ""))
    .replace(/\u2014/g, ", ")
    .replace(/ \u2013 /g, ", ")
    .replace(/\u2013/g, "-")
    .replace(/\s+/g, " ")
    .trim();
}

function sanitizeLineText(raw: string | null | undefined): string {
  return (raw ?? "")
    .replace(/\u2014/g, ", ")
    .replace(/ \u2013 /g, ", ")
    .replace(/\u2013/g, "-")
    .replace(/\s+/g, " ")
    .trim();
}

export function validateBuilderUrl(
  raw: string | null | undefined,
): { ok: true; url: string } | { ok: false; error: string } {
  const checked = validateEvidenceUrl(raw);
  if (!checked.ok || !checked.url) return checked;
  if (/[[\]]/.test(checked.url)) {
    return { ok: false, error: "Link must not contain square brackets." };
  }
  const encoded = checked.url.replace(/\(/g, "%28").replace(/\)/g, "%29");
  return { ok: true, url: encoded };
}

function displayContactUrl(raw: string | null | undefined): string {
  const checked = validateBuilderUrl(raw);
  if (!checked.ok || !checked.url) return "";
  return checked.url.replace(/^https:\/\//i, "").replace(/\/+$/, "");
}

function safeHttpsLink(raw: string | null | undefined): string {
  const checked = validateBuilderUrl(raw);
  return checked.ok ? checked.url : "";
}

function linkLabelForUrl(url: string): string {
  try {
    const host = new URL(url).hostname.toLowerCase();
    if (host === "github.com" || host.endsWith(".github.com")) return "GitHub";
  } catch {
    // Fallback below if malformed
  }
  return "Project Link";
}

function dedupeCsvSkills(raw: string): string[] {
  const out: string[] = [];
  const seen = new Set<string>();
  for (const part of (raw || "").split(/[,;\n]+/)) {
    const cleaned = sanitizePipeField(part).replace(/^[*`]+|[*`]+$/g, "").trim();
    if (!cleaned) continue;
    const key = cleaned.toLowerCase();
    if (seen.has(key)) continue;
    seen.add(key);
    out.push(cleaned);
  }
  return out;
}

export function mergeSkillLists(
  existingCsv: string,
  incoming: ReadonlyArray<string>,
): string {
  const combined = [...dedupeCsvSkills(existingCsv)];
  const seen = new Set(combined.map((s) => s.toLowerCase()));
  for (const raw of incoming) {
    const cleaned = sanitizePipeField(raw).trim();
    if (!cleaned) continue;
    const key = cleaned.toLowerCase();
    if (seen.has(key)) continue;
    seen.add(key);
    combined.push(cleaned);
  }
  return combined.join(", ");
}

export function normalizeAsciiDateRange(raw: string | null | undefined): string {
  const base = (raw ?? "").replace(UNICODE_DASH_RE, "-").replace(/\s+/g, " ").trim();
  if (!base) return "";
  // Collapse repeated separators ("--", "---") and space-pad single hyphens only between
  // year/month/Present endpoints so "Self-paced", "Co-op", and "2025-01" stay intact.
  return base
    .replace(/\s*-{2,}\s*/g, " - ")
    .replace(
      /(\b(?:\d{4}|(?:Jan|Feb|Mar|Apr|May|Jun|Jul|Aug|Sep|Oct|Nov|Dec)[a-z]*\.?))\s*-\s*(?=(?:\d{4}|(?:Jan|Feb|Mar|Apr|May|Jun|Jul|Aug|Sep|Oct|Nov|Dec)[a-z]*\.?\b|Present\b))/gi,
      "$1 - ",
    )
    .trim();
}

export function createEmptyZeroToOneDraft(
  preset: RegionalNormPreset = "us_ca",
): ZeroToOneDraft {
  return {
    preset,
    fullName: "",
    headline: "",
    email: "",
    phone: "",
    location: "",
    linkedinUrl: "",
    githubUrl: "",
    portfolioUrl: "",
    summary: "",
    education: [],
    entries: [],
    coreSkills: "",
    toolsSkills: "",
    languages: "",
  };
}

function formatEnglishMonthYear(epoch: number | null | undefined): string {
  if (typeof epoch !== "number" || !Number.isFinite(epoch) || epoch <= 0) {
    return "";
  }
  return new Intl.DateTimeFormat("en-US", {
    month: "short",
    year: "numeric",
    timeZone: "UTC",
  }).format(new Date(epoch * 1000));
}

export function proofItemToZeroToOneEntry(item: ProofItem): {
  entry: ZeroToOneExperienceEntry;
  skills: string[];
} {
  const dateLabel = formatEnglishMonthYear(item.happened_at ?? item.created_at ?? null);
  const safeUrl = safeHttpsLink(item.evidence_url ?? "");
  const bullets = (item.story || "")
    .split(/\r?\n/)
    .map((line) => line.replace(LEADING_BULLET_RE, "").trim())
    .filter(Boolean)
    .join("\n");
  const dedupedSkills = dedupeCsvSkills((item.skills ?? []).join(", "));

  return {
    entry: {
      id: `vault-${item.id}`,
      kind: "project",
      title: sanitizePipeField(item.title),
      orgOrStack: sanitizePipeField(item.project_tag ?? ""),
      location: "",
      dates: normalizeAsciiDateRange(dateLabel),
      evidenceUrl: safeUrl,
      bulletsText: bullets,
      sourceProofId: item.id,
    },
    skills: dedupedSkills,
  };
}

function parseBulletLines(bulletsText: string): string[] {
  return (bulletsText || "")
    .split(/\r?\n/)
    .map((line) => sanitizeLineText(line.replace(LEADING_BULLET_RE, "")))
    .filter(Boolean);
}

export function isSafeSingleLineHeadline(raw: string): boolean {
  const clean = cleanProseText(raw).replace(/^#+\s*/, "").replace(/\*/g, "").trim();
  if (!clean || clean.length > 60) return false;
  if (/[@|\u2022;:]|(:\/\/)/.test(clean)) return false;
  if (clean === clean.toUpperCase() && /[A-Z]{2,}/.test(clean)) return false;
  return clean.split(/\s+/).length <= 6;
}

export function buildResumeFilename(fullName: string | null | undefined): string {
  const slug = (fullName ?? "")
    .toLowerCase()
    .replace(/[^a-z0-9]+/g, "-")
    .replace(/^-+|-+$/g, "")
    .slice(0, 48);
  return slug ? `${slug}-resume.md` : "first-resume.md";
}

function formatEntryHeader(parts: ReadonlyArray<string>, boldFirst = true): string {
  const cleaned = parts.map(sanitizePipeField).filter(Boolean);
  if (cleaned.length === 0) return "";
  // Avoid emitting a standalone "**Title**" line, which resume_parser treats as a section heading.
  if (boldFirst && cleaned.length >= 2) {
    return [`**${cleaned[0]}**`, ...cleaned.slice(1)].join(" | ");
  }
  return cleaned.join(" | ");
}

export function assembleZeroToOneResume(draft: ZeroToOneDraft): ZeroToOneAssemblyResult {
  const lines: string[] = [];
  let sectionCount = 0;
  let entryCount = 0;
  let bulletCount = 0;

  // Contact header (matches agent/resume_parser.py extract_contact rules)
  const cleanName = sanitizePipeField(draft.fullName).replace(/^#+\s*/, "").replace(/:/g, "").trim();
  if (cleanName) {
    lines.push(`# ${cleanName}`);
  }
  const cleanHeadline = sanitizeLineText(draft.headline);
  if (cleanHeadline && isSafeSingleLineHeadline(cleanHeadline)) {
    lines.push(cleanHeadline);
  }
  const contactParts = [
    sanitizePipeField(draft.location),
    sanitizePipeField(draft.email),
    sanitizePipeField(draft.phone),
    displayContactUrl(draft.linkedinUrl),
    displayContactUrl(draft.githubUrl),
    displayContactUrl(draft.portfolioUrl),
  ].filter(Boolean);
  if (contactParts.length > 0) {
    lines.push(contactParts.join(" | "));
  }

  // Optional user-authored Summary (stays in section.simple_lines)
  const cleanSummary = (draft.summary || "")
    .split(/\r?\n/)
    .map((ln) => sanitizeLineText(ln))
    .filter(Boolean)
    .join(" ");
  if (cleanSummary) {
    lines.push("", "## Summary", cleanSummary);
    sectionCount += 1;
  }

  const pushEntrySection = (
    heading: string,
    items: ZeroToOneExperienceEntry[],
    fallbackOrg?: string,
  ) => {
    const valid = items.filter((it) => sanitizePipeField(it.title));
    if (valid.length === 0) return;
    lines.push("", `## ${heading}`);
    sectionCount += 1;
    for (const item of valid) {
      const org = sanitizePipeField(item.orgOrStack) || (fallbackOrg ?? "");
      const header = formatEntryHeader([
        item.title,
        org,
        item.location,
        normalizeAsciiDateRange(item.dates),
      ]);
      if (!header) continue;
      lines.push(header);
      entryCount += 1;

      const safeUrl = safeHttpsLink(item.evidenceUrl);
      if (safeUrl) {
        lines.push(`- [${linkLabelForUrl(safeUrl)}](${safeUrl})`);
      }
      const bullets = parseBulletLines(item.bulletsText);
      for (const bullet of bullets) {
        lines.push(`- ${bullet}`);
        bulletCount += 1;
      }
      lines.push("");
    }
    if (lines[lines.length - 1] === "") lines.pop();
  };

  const workEntries = draft.entries.filter(
    (e) => e.kind === "internship" || e.kind === "freelance",
  );
  const volunteerEntries = draft.entries.filter((e) => e.kind === "volunteering");
  const projectEntries = draft.entries.filter((e) => e.kind === "project");

  // Experience (Internships & Freelance)
  const normalizedWork = workEntries.map((e) =>
    e.kind === "freelance" && !sanitizePipeField(e.orgOrStack)
      ? { ...e, orgOrStack: "Freelance" }
      : e,
  );
  pushEntrySection("Experience", normalizedWork);

  // Volunteering
  pushEntrySection("Volunteering", volunteerEntries);

  // Education (single-line pipe header avoids 2-line sub_right overwrite bug in resume_parser.py)
  const validEdu = draft.education.filter(
    (ed) => sanitizePipeField(ed.institution) || sanitizePipeField(ed.degree),
  );
  if (validEdu.length > 0) {
    lines.push("", "## Education");
    sectionCount += 1;
    const gradeLabel = draft.preset === "eu_uk_mena" ? "Grade" : "GPA";
    for (const ed of validEdu) {
      const inst = sanitizePipeField(ed.institution);
      const deg = sanitizePipeField(ed.degree);
      const loc = sanitizePipeField(ed.location);
      const dates = normalizeAsciiDateRange(ed.dates);
      const headerParts: string[] = [];
      if (inst) headerParts.push(inst);
      if (deg) headerParts.push(deg);
      if (loc) headerParts.push(loc);
      if (dates) headerParts.push(dates);
      if (headerParts.length === 0) continue;
      // Only wrap in bold/italic when >= 2 columns exist so parser never mistakes a solo line for a section heading.
      if (headerParts.length >= 2) {
        const styled: string[] = [];
        if (inst) styled.push(`**${inst}**`);
        if (deg) styled.push(`*${deg}*`);
        if (loc) styled.push(loc);
        if (dates) styled.push(dates);
        lines.push(styled.join(" | "));
      } else {
        lines.push(headerParts[0]);
      }
      entryCount += 1;

      const grade = sanitizeLineText(ed.grade);
      if (grade) {
        lines.push(`- ${gradeLabel}: ${grade}`);
      }
      const coursework = sanitizeLineText(ed.coursework);
      if (coursework) {
        lines.push(`- Relevant Coursework: ${coursework}`);
      }
      lines.push("");
    }
    if (lines[lines.length - 1] === "") lines.pop();
  }

  // Projects
  pushEntrySection("Projects", projectEntries);

  // Skills (bold-label rows stay intact in section.simple_lines)
  const coreSkills = dedupeCsvSkills(draft.coreSkills);
  const coreSet = new Set(coreSkills.map((s) => s.toLowerCase()));
  const toolsSkills = dedupeCsvSkills(draft.toolsSkills).filter(
    (s) => !coreSet.has(s.toLowerCase()),
  );
  const totalSkills = coreSkills.length + toolsSkills.length;
  if (coreSkills.length > 0 || toolsSkills.length > 0) {
    lines.push("", "## Skills");
    sectionCount += 1;
    if (coreSkills.length > 0) {
      lines.push(`**Technical Skills**: ${coreSkills.join(", ")}`);
    }
    if (toolsSkills.length > 0) {
      lines.push(`**Frameworks & Tools**: ${toolsSkills.join(", ")}`);
    }
  }

  // Spoken Languages (bold-label row prevents comma-splitting in section parser)
  const spokenLanguages = dedupeCsvSkills(draft.languages);
  if (spokenLanguages.length > 0) {
    lines.push("", "## Languages", `**Spoken Languages**: ${spokenLanguages.join(", ")}`);
    sectionCount += 1;
  }

  const markdown = lines.join("\n").replace(/\n{3,}/g, "\n\n").trim();
  const proseHits = scanProseHygiene(markdown);

  return {
    markdown,
    proseHits,
    stats: {
      sections: sectionCount,
      entries: entryCount,
      bullets: bulletCount,
      skills: totalSkills,
      chars: markdown.length,
    },
  };
}

export function validateZeroToOneDraft(
  draft: ZeroToOneDraft,
  maxChars = MAX_DEFAULT_RESUME_CHARS,
): ZeroToOneValidationResult {
  const issues: ZeroToOneValidationIssue[] = [];

  const cleanName = sanitizePipeField(draft.fullName);
  if (!cleanName) {
    issues.push({
      step: "contact",
      field: "fullName",
      message: "Add your full name before saving.",
    });
  } else if (cleanName.length > 50) {
    issues.push({
      step: "contact",
      field: "fullName",
      message: "Keep your full name to 50 characters or fewer so resume headers parse cleanly.",
    });
  }

  for (const [field, value, label] of [
    ["linkedinUrl", draft.linkedinUrl, "LinkedIn URL"],
    ["githubUrl", draft.githubUrl, "GitHub URL"],
    ["portfolioUrl", draft.portfolioUrl, "Portfolio URL"],
  ] as const) {
    const checked = validateBuilderUrl(value);
    if (!checked.ok) {
      issues.push({
        step: "contact",
        field,
        message: `${label}: ${checked.error}`,
      });
    }
  }

  for (const entry of draft.entries) {
    const checked = validateBuilderUrl(entry.evidenceUrl);
    if (!checked.ok) {
      issues.push({
        step: "entries",
        field: `entry-url-${entry.id}`,
        message: `${entry.title.trim() || "Project"} link: ${checked.error}`,
      });
    }
  }

  const hasEducation = draft.education.some(
    (ed) => Boolean(sanitizePipeField(ed.institution) || sanitizePipeField(ed.degree)),
  );
  const hasEntries = draft.entries.some((en) => Boolean(sanitizePipeField(en.title)));
  const hasSkills =
    dedupeCsvSkills(draft.coreSkills).length > 0 ||
    dedupeCsvSkills(draft.toolsSkills).length > 0;

  if (!hasEducation && !hasEntries && !hasSkills) {
    issues.push({
      step: "education",
      field: "content",
      message: "Add at least one education row, project or work entry, or skill before saving.",
    });
  }

  const assembled = assembleZeroToOneResume(draft);
  if (assembled.markdown.length > maxChars) {
    issues.push({
      step: "review",
      field: "length",
      message: `Generated resume is ${assembled.markdown.length} characters, over the ${maxChars} character limit.`,
    });
  }

  return {
    valid: issues.length === 0,
    issues,
  };
}
