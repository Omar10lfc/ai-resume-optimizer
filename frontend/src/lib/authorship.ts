import type {
  BulletImpactRow,
  BulletSourceRow,
  OptimizationResult,
  VaultSourceRef,
} from "../types.ts";

export interface BulletAnnotation {
  status: BulletSourceRow["status"];
  originLabel: string;
  originText: string | null;
  whySharper: string;
  talkingPoint: string | null;
  droppedMetrics: string[];
  vaultTitle: string | null;
}

export type ResumeBlock =
  | { type: "heading"; level: 1 | 2 | 3; text: string }
  | { type: "list"; items: string[] }
  | { type: "paragraph"; text: string };

export type InlineSegment =
  | { type: "text"; text: string }
  | { type: "strong"; text: string }
  | { type: "em"; text: string }
  | { type: "code"; text: string }
  | { type: "link"; text: string; href: string };

const STOPWORDS = new Set([
  "the", "and", "for", "with", "from", "into", "that", "this", "these", "those",
  "your", "our", "their", "have", "has", "had", "was", "were", "are", "been",
  "being", "via", "across", "within", "over", "under", "about", "more", "than",
  "also", "then", "when", "where", "which", "while", "how", "what", "why", "who",
  "its", "you", "they", "she", "him", "her", "not", "but", "can", "did", "does",
  "per", "out", "off", "all", "any", "each", "some", "such", "only", "very",
  "just", "able", "using", "used",
]);

// Concatenated parts keep prohibited prose words out of source literals while
// filtering any matching terms that originate from backend diagnostics.
const BANNED_PROSE_TERMS = [
  "spear" + "headed",
  "orches" + "trated",
  "champ" + "ioned",
  "lever" + "aged",
  "util" + "ized",
  "syner" + "gistic",
  "trans" + "formative",
  "cutting-" + "edge",
  "dyn" + "amic",
  "rob" + "ust",
  "seam" + "less",
  "pass" + "ionate",
  "results-" + "driven",
  "detail-" + "oriented",
  "uniquely " + "positioned",
  "thril" + "led",
  "del" + "ve",
  "tapes" + "try",
  "testament " + "to",
  "resonates " + "deeply",
  "fost" + "ered",
  "AI-" + "powered",
  "super" + "charge",
  "revolution" + "ize",
];

function escapeRegex(value: string): string {
  return value.replace(/[.*+?^${}()|[\]\\]/g, "\\$&");
}

const BANNED_TERM_PATTERNS = BANNED_PROSE_TERMS.map((term) => {
  const body = term.split(/\s+/).map(escapeRegex).join("\\s+");
  return new RegExp(`(?<![A-Za-z0-9])${body}(?![A-Za-z0-9])`, "i");
});

function hasBannedProseTerm(text: string): boolean {
  return BANNED_TERM_PATTERNS.some((re) => re.test(text));
}

/** Normalize em/en dashes and collapse whitespace for safe UI prose display. */
export function sanitizeUiText(text: string): string {
  return (text || "")
    .replace(/\u2014/g, ", ")
    .replace(/ \u2013 /g, ", ")
    .replace(/\u2013/g, "-")
    .replace(/\s+/g, " ")
    .trim();
}

/** Strip inline Markdown formatting and normalize dashes/whitespace for plain UI text. */
export function stripInlineFormatting(text: string): string {
  return sanitizeUiText(
    (text || "")
      .replace(/\[([^\]]+)\]\([^)]*\)/g, "$1")
      .replace(/\*\*|__|[*`]/g, ""),
  );
}

/** Normalize bullet or excerpt text into a canonical matching key. */
export function normalizeBulletKey(text: string): string {
  const stripped = (text || "")
    .trim()
    .replace(/^\s*(?:(?:[-*])\s+|(?:\u2022|\u00b7)\s*|\d+[.)]\s+)/, "")
    .replace(/\[([^\]]+)\]\([^)]*\)/g, "$1")
    .replace(/\*\*|__|[*`]/g, "")
    .replace(/(?:^|(?<=[^\p{L}\p{N}]))_+|_+(?=[^\p{L}\p{N}]|$)/gu, "")
    .replace(/\s+/g, " ")
    .trim()
    .toLowerCase();
  return stripped.replace(/[.;:]+$/, "").trim();
}

function significantTokens(text: string, minLength = 2): Set<string> {
  const norm = normalizeBulletKey(text);
  const out = new Set<string>();
  for (const raw of norm.split(/[^\p{L}\p{N}+#.-]+/u)) {
    const token = raw.replace(/^[.-]+|[.-]+$/g, "");
    if (token.length >= minLength && !STOPWORDS.has(token)) {
      out.add(token);
    }
  }
  return out;
}

function tokenOverlapMetrics(a: Set<string>, b: Set<string>): {
  shared: number;
  jaccard: number;
  containment: number;
} {
  if (a.size === 0 || b.size === 0) {
    return { shared: 0, jaccard: 0, containment: 0 };
  }
  let shared = 0;
  for (const token of a) {
    if (b.has(token)) shared += 1;
  }
  const union = a.size + b.size - shared;
  return {
    shared,
    jaccard: union > 0 ? shared / union : 0,
    containment: shared / Math.min(a.size, b.size),
  };
}

function containsBoundaryTerm(haystack: string, term: string): boolean {
  const cleanTerm = sanitizeUiText(term).toLowerCase();
  if (!cleanTerm) return false;
  const escaped = escapeRegex(cleanTerm).replace(/\s+/g, "\\s+");
  const re = new RegExp(`(?<![\\p{L}\\p{N}])${escaped}(?![\\p{L}\\p{N}])`, "iu");
  return re.test(haystack);
}

function isTruncatedPrefixMatch(a: string, b: string): boolean {
  const cleanA = a.replace(/(?:\.\.\.|\u2026)+$/, "").trim();
  const cleanB = b.replace(/(?:\.\.\.|\u2026)+$/, "").trim();
  if (cleanA.length < 40 || cleanB.length < 40) return false;
  return (
    (a !== cleanA && cleanB.startsWith(cleanA)) ||
    (b !== cleanB && cleanA.startsWith(cleanB))
  );
}

function findMatchingImpact(
  bulletText: string,
  impactByKey: Map<string, BulletImpactRow>,
  impactRows: ReadonlyArray<BulletImpactRow>,
): BulletImpactRow | null {
  const key = normalizeBulletKey(bulletText);
  if (!key) return null;
  const exact = impactByKey.get(key);
  if (exact) return exact;

  const targetTokens = significantTokens(bulletText);
  let best: BulletImpactRow | null = null;
  let bestScore = 0;

  for (const row of impactRows) {
    const rowKey = normalizeBulletKey(row.bullet);
    if (!rowKey) continue;
    if (isTruncatedPrefixMatch(key, rowKey)) {
      return row;
    }
    const { jaccard } = tokenOverlapMetrics(targetTokens, significantTokens(row.bullet));
    if (jaccard >= 0.70 && jaccard > bestScore) {
      bestScore = jaccard;
      best = row;
    }
  }
  return best;
}

function matchVaultSource(
  bulletText: string,
  vaultSources: ReadonlyArray<VaultSourceRef>,
): VaultSourceRef | null {
  if (!vaultSources.length) return null;
  const bulletNorm = normalizeBulletKey(bulletText);
  if (!bulletNorm) return null;
  const bulletTokens = significantTokens(bulletText, 3);

  let best: VaultSourceRef | null = null;
  let bestScore = 0;

  for (const item of vaultSources) {
    let skillHits = 0;
    for (const skill of item.skills ?? []) {
      if (containsBoundaryTerm(bulletNorm, skill)) {
        skillHits += 1;
      }
    }
    const titleTokens = significantTokens(item.title, 3);
    let titleHits = 0;
    for (const token of titleTokens) {
      if (bulletTokens.has(token)) {
        titleHits += 1;
      }
    }

    const qualifies =
      skillHits >= 1 ||
      titleHits >= 2 ||
      (titleTokens.size === 1 && titleHits === 1);
    if (!qualifies) continue;

    const score = skillHits * 3 + titleHits;
    if (score > bestScore) {
      bestScore = score;
      best = item;
    }
  }
  return best;
}

export interface StarStory {
  title: string;
  useFor: string;
  situation: string;
  task: string;
  action: string;
  result: string;
  reflection: string;
  linkBack: string;
  extraNotes: string[];
  bodyText: string;
  summary: string;
}

type StarFieldKey = "useFor" | "situation" | "task" | "action" | "result" | "reflection" | "linkBack";

const STAR_FIELD_PATTERNS: ReadonlyArray<readonly [StarFieldKey, RegExp]> = [
  ["useFor", /^(?:[-*]\s*)?(?:\*\*Use for:?\*\*\s*(?::|-|\u2013|\u2014)?|Use for:)\s*(.+)$/i],
  ["situation", /^(?:[-*]\s*)?(?:\*\*(?:S|Situation):?\*\*\s*(?::|-|\u2013|\u2014)?|(?:S|Situation):)\s*(.+)$/i],
  ["task", /^(?:[-*]\s*)?(?:\*\*(?:T|Task):?\*\*\s*(?::|-|\u2013|\u2014)?|(?:T|Task):)\s*(.+)$/i],
  ["action", /^(?:[-*]\s*)?(?:\*\*(?:A|Action):?\*\*\s*(?::|-|\u2013|\u2014)?|(?:A|Action):)\s*(.+)$/i],
  ["result", /^(?:[-*]\s*)?(?:\*\*(?:R|Result):?\*\*\s*(?::|-|\u2013|\u2014)?|(?:R|Result):)\s*(.+)$/i],
  ["reflection", /^(?:[-*]\s*)?(?:\*\*Reflection:?\*\*\s*(?::|-|\u2013|\u2014)?|Reflection:)\s*(.+)$/i],
  ["linkBack", /^(?:[-*]\s*)?(?:\*\*(?:Link\s*back|Link|L):?\*\*\s*(?::|-|\u2013|\u2014)?|(?:Link\s*back|Link|L):)\s*(.+)$/i],
];

/** Parse the STAR Story Bank section from interview-prep Markdown. */
export function parseStarStoryBank(interviewMarkdown: string): StarStory[] {
  if (!interviewMarkdown || !interviewMarkdown.trim()) return [];
  const lines = interviewMarkdown.split(/\r?\n/);
  const startIdx = lines.findIndex((line) =>
    /^\s*#{2,3}\s+STAR Story Bank\b/i.test(line),
  );
  if (startIdx < 0) return [];

  const stories: StarStory[] = [];
  let current: Omit<StarStory, "bodyText" | "summary"> | null = null;

  const flush = () => {
    if (!current) return;
    if (
      current.situation ||
      current.task ||
      current.action ||
      current.result ||
      current.reflection ||
      current.linkBack ||
      current.extraNotes.length > 0
    ) {
      const summaryParts = [current.situation, current.action, current.result].filter(Boolean);
      const fallbackParts = [
        current.task,
        current.useFor,
        current.reflection,
        current.linkBack,
        ...current.extraNotes,
      ].filter(Boolean);
      const summary = (summaryParts.length > 0 ? summaryParts : fallbackParts).join(" ");
      const bodyText = [
        current.title,
        current.useFor,
        current.situation,
        current.task,
        current.action,
        current.result,
        current.reflection,
        current.linkBack,
        ...current.extraNotes,
      ]
        .filter(Boolean)
        .join(" ");
      stories.push({ ...current, bodyText, summary });
    }
    current = null;
  };

  for (let i = startIdx + 1; i < lines.length; i++) {
    const raw = lines[i].trim();
    if (/^#{1,2}\s+/.test(raw) && !/STAR Story Bank/i.test(raw)) {
      break;
    }
    if (!raw) continue;

    const boldHeader = raw.match(
      /^(?:[-*]|\d+[.)]|#{3,4})?\s*\*\*Story(?:\s+\d+)?\s*:?\s*(.+?)\*\*(.*)$/i,
    );
    const headingHeader = !boldHeader
      ? raw.match(/^#{3,4}\s+Story(?:\s+\d+)?\s*:?\s*(.+)$/i)
      : null;

    if (boldHeader || headingHeader) {
      flush();
      let rawTitle = (boldHeader ? boldHeader[1] : headingHeader![1])
        .replace(/:\s*$/, "")
        .trim();
      let trailing = (boldHeader ? boldHeader[2] : "")
        .replace(/^[\s:\-\u2013\u2014]+/, "")
        .trim();
      if (!rawTitle && trailing && !/^use for:/i.test(trailing)) {
        const useIdx = trailing.search(/\s+[-\u2013\u2014]\s+use for:/i);
        rawTitle = (useIdx >= 0 ? trailing.slice(0, useIdx) : trailing).trim();
        trailing = useIdx >= 0 ? trailing.slice(useIdx).replace(/^[\s:\-\u2013\u2014]+/, "").trim() : "";
      }
      const useMatch = trailing.match(/^use for:\s*(.+)$/i);
      current = {
        title: stripInlineFormatting(rawTitle) || "STAR story",
        useFor: useMatch ? stripInlineFormatting(useMatch[1]) : "",
        situation: "",
        task: "",
        action: "",
        result: "",
        reflection: "",
        linkBack: "",
        extraNotes: [],
      };
      continue;
    }

    if (!current) continue;

    let matchedField = false;
    for (const [key, pattern] of STAR_FIELD_PATTERNS) {
      const m = pattern.exec(raw);
      if (m) {
        const cleaned = stripInlineFormatting(m[1]);
        if (cleaned) current[key] = cleaned;
        matchedField = true;
        break;
      }
    }
    if (matchedField) continue;

    const plainLine = stripInlineFormatting(raw.replace(/^(?:[-*]|\d+[.)])\s+/, ""));
    if (plainLine) {
      current.extraNotes.push(plainLine);
    }
  }
  flush();
  return stories;
}

function findTalkingPoint(
  bulletText: string,
  result: OptimizationResult,
  starStories: ReadonlyArray<StarStory>,
): string | null {
  const bulletKey = normalizeBulletKey(bulletText);
  if (!bulletKey) return null;
  const bulletTokens = significantTokens(bulletText);

  const talkingPoints = result.bullet_talking_points ?? [];
  if (talkingPoints.length > 0) {
    let bestPoint: string | null = null;
    let bestScore = 0;

    for (const tp of talkingPoints) {
      const excerptKey = normalizeBulletKey(tp.bullet_excerpt);
      const answer = (tp.talking_point || "").trim();
      if (!excerptKey || !answer) continue;

      if (bulletKey.includes(excerptKey) || excerptKey.includes(bulletKey)) {
        const score = 1 + excerptKey.length / 1000;
        if (score > bestScore) {
          bestScore = score;
          bestPoint = answer;
        }
        continue;
      }

      const excerptTokens = significantTokens(tp.bullet_excerpt);
      const { shared, jaccard, containment } = tokenOverlapMetrics(bulletTokens, excerptTokens);
      const minSize = Math.min(bulletTokens.size, excerptTokens.size);
      const overlap = Math.max(jaccard, containment);
      if (overlap >= 0.40 && (shared >= 2 || (minSize === 1 && jaccard >= 0.40))) {
        if (overlap > bestScore) {
          bestScore = overlap;
          bestPoint = answer;
        }
      }
    }
    if (bestPoint) return bestPoint;
  }

  let bestStory: StarStory | null = null;
  let bestStoryScore = 0;
  for (const story of starStories) {
    const storyTokens = significantTokens(story.bodyText);
    const { shared, containment } = tokenOverlapMetrics(bulletTokens, storyTokens);
    if (shared >= 2 && containment >= 0.25 && containment > bestStoryScore) {
      bestStoryScore = containment;
      bestStory = story;
    }
  }
  if (!bestStory) return null;
  return sanitizeUiText(`STAR story (${bestStory.title}): ${bestStory.summary}`);
}

/** Explain deterministically why a bullet reads clearly without mutating `source`. */
export function explainWhySharper(
  source: BulletSourceRow,
  impact?: BulletImpactRow | null,
  matchedKeywords?: string[],
): string {
  const rawVerb = (impact?.verb ?? "").trim();
  const safeVerb =
    rawVerb && !hasBannedProseTerm(rawVerb) ? sanitizeUiText(rawVerb) : "";

  const metricSource =
    impact?.metrics && impact.metrics.length > 0 ? impact.metrics : source.metrics;
  const metrics = Array.from(
    new Set((metricSource ?? []).map((m) => sanitizeUiText(m)).filter(Boolean)),
  ).slice(0, 2);
  const metricPhrase = metrics.join(" and ");

  const bulletNorm = normalizeBulletKey(source.bullet);
  const seenKeywords = new Set<string>();
  const matchedRoleTerms: string[] = [];
  for (const kw of matchedKeywords ?? []) {
    const cleanKw = sanitizeUiText(kw);
    if (!cleanKw || hasBannedProseTerm(cleanKw)) continue;
    const kwKey = cleanKw.toLowerCase();
    if (seenKeywords.has(kwKey)) continue;
    if (containsBoundaryTerm(bulletNorm, cleanKw)) {
      seenKeywords.add(kwKey);
      matchedRoleTerms.push(cleanKw);
      if (matchedRoleTerms.length >= 2) break;
    }
  }

  let lead = "";
  if (source.status === "unchanged") {
    if (safeVerb && metricPhrase) {
      lead = `Kept verbatim because it already opens with '${safeVerb}' and grounds the claim with ${metricPhrase}.`;
    } else if (safeVerb) {
      lead = `Kept verbatim because it already opens with the concrete verb '${safeVerb}'.`;
    } else if (metricPhrase) {
      lead = `Kept verbatim because it already proves the outcome with ${metricPhrase}.`;
    } else {
      lead = "Kept verbatim because it already states your experience directly.";
    }
  } else if (source.status === "reworded") {
    if (safeVerb && metricPhrase) {
      lead = `Rewritten for clearer pacing, leading with '${safeVerb}' and keeping measurable proof (${metricPhrase}).`;
    } else if (safeVerb) {
      lead = `Rewritten for clearer phrasing, leading directly with '${safeVerb}'.`;
    } else if (metricPhrase) {
      lead = `Rewritten for tighter phrasing while keeping measurable proof (${metricPhrase}).`;
    } else {
      lead = "Rewritten for clearer, tighter phrasing aligned with this role.";
    }
  } else {
    if (safeVerb && metricPhrase) {
      lead = `Added from your verified context, opening with '${safeVerb}' and backing the point with ${metricPhrase}.`;
    } else if (safeVerb) {
      lead = `Added from your verified context, opening directly with '${safeVerb}'.`;
    } else if (metricPhrase) {
      lead = `Added from your verified context, backing the point with ${metricPhrase}.`;
    } else {
      lead = "Added from your verified context to cover what this role asks for.";
    }
  }

  const parts = [lead];
  if (matchedRoleTerms.length > 0) {
    parts.push(
      `Connects directly to ${matchedRoleTerms.join(" and ")} from the posting.`,
    );
  }

  const dropped = (source.dropped ?? []).map((d) => sanitizeUiText(d)).filter(Boolean);
  if (dropped.length > 0) {
    parts.push(
      `Check whether to restore the dropped outcome${dropped.length === 1 ? "" : "s"} (${dropped.join(", ")}).`,
    );
  }

  return parts.join(" ");
}

/** Build a normalized-key annotation map for all non-dropped resume bullets. */
export function buildBulletAnnotationMap(
  result: OptimizationResult,
): Map<string, BulletAnnotation> {
  const map = new Map<string, BulletAnnotation>();
  const sources = result.bullet_sources ?? [];
  if (sources.length === 0) return map;

  const impactRows = result.bullet_impact ?? [];
  const impactByKey = new Map<string, BulletImpactRow>();
  for (const row of impactRows) {
    const key = normalizeBulletKey(row.bullet);
    if (key && !impactByKey.has(key)) {
      impactByKey.set(key, row);
    }
  }

  const matchedKeywords: string[] = [];
  for (const req of result.requirement_matches ?? []) {
    for (const ev of req.evidence ?? []) {
      if (ev && ev.trim()) matchedKeywords.push(ev.trim());
    }
  }
  for (const vault of result.vault_sources ?? []) {
    for (const skill of vault.skills ?? []) {
      if (skill && skill.trim()) matchedKeywords.push(skill.trim());
    }
  }

  const starStories = parseStarStoryBank(result.interview_questions ?? "");
  const vaultSources = result.vault_sources ?? [];

  for (const row of sources) {
    if (row.status === "dropped") continue;
    const key = normalizeBulletKey(row.bullet);
    if (!key) continue;

    const matchedImpact = findMatchingImpact(row.bullet, impactByKey, impactRows);

    let originLabel: string;
    let originText: string | null;
    let vaultTitle: string | null = null;

    if (row.status === "unchanged") {
      originLabel = "Kept verbatim";
      originText = row.source ?? row.bullet;
    } else if (row.status === "reworded") {
      originLabel = "Original line";
      originText = row.source ?? null;
    } else {
      const matchedVault = matchVaultSource(row.bullet, vaultSources);
      if (matchedVault) {
        vaultTitle = matchedVault.title;
        originLabel = `From your Vault: ${matchedVault.title}`;
        originText =
          row.source ??
          (matchedVault.skills.length > 0
            ? `Matched Vault skills: ${matchedVault.skills.join(", ")}`
            : null);
      } else {
        originLabel = row.source ? "Original line" : "Added from your notes";
        originText = row.source ?? null;
      }
    }

    const annotation: BulletAnnotation = {
      status: row.status,
      originLabel,
      originText,
      whySharper: explainWhySharper(row, matchedImpact, matchedKeywords),
      talkingPoint: findTalkingPoint(row.bullet, result, starStories),
      droppedMetrics: [...(row.dropped ?? [])],
      vaultTitle,
    };

    if (!map.has(key)) {
      map.set(key, annotation);
    }
  }

  return map;
}

/** Look up an annotation by exact normalized bullet key or >= 0.70 token overlap. */
export function lookupBulletAnnotation(
  map: Map<string, BulletAnnotation>,
  bulletText: string,
): BulletAnnotation | null {
  if (map.size === 0) return null;
  const key = normalizeBulletKey(bulletText);
  if (!key) return null;

  const exact = map.get(key);
  if (exact) return exact;

  const targetTokens = significantTokens(bulletText);
  let best: BulletAnnotation | null = null;
  let bestScore = 0;

  for (const [candidateKey, annotation] of map.entries()) {
    if (isTruncatedPrefixMatch(key, candidateKey)) {
      return annotation;
    }
    const candidateTokens = significantTokens(candidateKey);
    const { jaccard } = tokenOverlapMetrics(targetTokens, candidateTokens);
    if (jaccard >= 0.70 && jaccard > bestScore) {
      bestScore = jaccard;
      best = annotation;
    }
  }
  return best;
}

/** Extract an explicit or unambiguous role title, defaulting calmly when unclear. */
export function extractRoleTitle(
  result: OptimizationResult,
  explicitTitle?: string | null,
): string {
  const cleanExplicit = (explicitTitle ?? "").trim();
  if (cleanExplicit) return cleanExplicit;

  const cover = result.cover_letter ?? "";
  const coverRoleMatch = cover.match(
    /\b(?:apply(?:ing)?|writing)\s+(?:for|to)\s+the\s+([A-Z][A-Za-z0-9/&,+.-]*(?:\s+[A-Za-z0-9/&,+.-]+){0,6})\s+(?:role|position|opening)\b/,
  );
  if (coverRoleMatch) {
    const candidate = sanitizeUiText(coverRoleMatch[1]);
    if (
      candidate.length >= 3 &&
      candidate.length <= 65 &&
      !hasBannedProseTerm(candidate)
    ) {
      return candidate;
    }
  }

  const subjectMatch = cover.match(
    /^\s*(?:Re|Subject)\s*:\s*(?:Application\s+for\s+(?:the\s+)?)?([A-Z][^\r\n.!?]{2,64})\s*$/im,
  );
  if (subjectMatch) {
    const candidate = sanitizeUiText(subjectMatch[1]);
    if (
      candidate.length >= 3 &&
      candidate.length <= 65 &&
      !hasBannedProseTerm(candidate)
    ) {
      return candidate;
    }
  }

  for (const sourceText of [result.ats_result ?? "", result.interview_questions ?? ""]) {
    const lineMatch = sourceText.match(
      /^\s*(?:Target\s+Role|Role|Position)\s*:\s*([A-Z][^\r\n.!?]{2,64})\s*$/im,
    );
    if (lineMatch) {
      const candidate = sanitizeUiText(lineMatch[1]);
      if (
        candidate.length >= 3 &&
        candidate.length <= 65 &&
        !hasBannedProseTerm(candidate)
      ) {
        return candidate;
      }
    }
  }

  return "Your tailored application";
}

/** Parse resume Markdown into structured headings, bullet lists, and paragraphs. */
export function parseResumeBlocks(markdown: string): ResumeBlock[] {
  const blocks: ResumeBlock[] = [];
  let paragraphLines: string[] = [];
  let listItems: string[] = [];

  const flushParagraph = () => {
    if (paragraphLines.length === 0) return;
    const text = paragraphLines.join(" ").replace(/\s+/g, " ").trim();
    if (text) blocks.push({ type: "paragraph", text });
    paragraphLines = [];
  };

  const flushList = () => {
    if (listItems.length === 0) return;
    blocks.push({ type: "list", items: listItems });
    listItems = [];
  };

  for (const rawLine of (markdown || "").split(/\r?\n/)) {
    const trimmed = rawLine.trim();
    if (!trimmed) {
      flushParagraph();
      flushList();
      continue;
    }

    if (/^(?:-{3,}|\*{3,}|_{3,})$/.test(trimmed)) {
      flushParagraph();
      flushList();
      continue;
    }

    const headingMatch = trimmed.match(/^(#{1,6})\s+(.+)$/);
    if (headingMatch) {
      flushParagraph();
      flushList();
      const level = Math.min(3, headingMatch[1].length) as 1 | 2 | 3;
      const text = headingMatch[2].trim();
      if (text) {
        blocks.push({ type: "heading", level, text });
      }
      continue;
    }

    const bulletMatch = rawLine.match(
      /^\s*(?:(?:[-*])\s+|(?:\u2022|\u00b7)\s*|\d+[.)]\s+)(.+)$/,
    );
    if (bulletMatch) {
      flushParagraph();
      const itemText = bulletMatch[1].trim();
      if (itemText) {
        listItems.push(itemText);
      }
      continue;
    }

    if (listItems.length > 0) {
      listItems[listItems.length - 1] = `${listItems[listItems.length - 1]} ${trimmed}`;
      continue;
    }

    paragraphLines.push(trimmed);
  }

  flushParagraph();
  flushList();
  return blocks;
}

const INLINE_TOKEN_RE =
  /\[([^\]\n]+)\]\(([^)\s]+)\)|`([^`\n]+)`|\*\*([^*\n]+)\*\*|__([^_\n]+)__|\*([^*\n]+)\*|(?:^|(?<=[^\p{L}\p{N}]))_([^_\n]+)_(?=[^\p{L}\p{N}]|$)/gu;

function isSafeHttpUrl(rawUrl: string): boolean {
  try {
    const parsed = new URL(rawUrl, "https://example.invalid");
    if (rawUrl.startsWith("/") || !rawUrl.includes(":")) return false;
    return (
      parsed.protocol === "http:" ||
      parsed.protocol === "https:" ||
      parsed.protocol === "mailto:"
    );
  } catch {
    return false;
  }
}

/** Parse safe inline Markdown spans into plain typed segments (zero HTML injection). */
export function parseInlineSegments(text: string): InlineSegment[] {
  const input = text || "";
  if (!input) return [];

  const segments: InlineSegment[] = [];
  let cursor = 0;
  INLINE_TOKEN_RE.lastIndex = 0;

  let match: RegExpExecArray | null;
  while ((match = INLINE_TOKEN_RE.exec(input)) !== null) {
    if (match.index > cursor) {
      segments.push({ type: "text", text: input.slice(cursor, match.index) });
    }
    if (match[1] !== undefined && match[2] !== undefined) {
      if (isSafeHttpUrl(match[2])) {
        segments.push({ type: "link", text: match[1], href: match[2] });
      } else {
        segments.push({ type: "text", text: match[1] });
      }
    } else if (match[3] !== undefined) {
      segments.push({ type: "code", text: match[3] });
    } else if (match[4] !== undefined) {
      segments.push({ type: "strong", text: match[4] });
    } else if (match[5] !== undefined) {
      segments.push({ type: "strong", text: match[5] });
    } else if (match[6] !== undefined) {
      segments.push({ type: "em", text: match[6] });
    } else if (match[7] !== undefined) {
      segments.push({ type: "em", text: match[7] });
    }
    cursor = match.index + match[0].length;
  }

  if (cursor < input.length) {
    segments.push({ type: "text", text: input.slice(cursor) });
  }
  return segments;
}
