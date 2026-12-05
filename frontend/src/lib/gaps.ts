/**
 * Gap editor logic.
 *
 * The scanner sends missing skills as plain text (one bullet per line). The
 * step-2 endpoint consumes a single free-text `notes` field — it has no
 * structured field for accepted/rejected skills, and the backend's improver
 * prompt (agent/nodes/improver.py) incorporates notes as guidance context.
 *
 * Compose happens at submit time, so the UI can offer chips, notes, and
 * delete-undo freely while the payload phase stays one deterministic string:
 *
 *   1. Whatever free-text the user already typed (always preserved).
 *   2. Kept chips with context:          "- Docker: ran containers in coursework"
 *   3. Kept chips without context:       "- Terraform"
 *   4. Removed chips (single line):      "Do NOT feature: X, Y" — the improver
 *      is instructed by the server prompt to keep claims truthful, so this
 *      explicit instruction is how a "delete" is honored without API changes.
 */

export type GapGroup = "tool" | "concept" | "general";

export interface GapItem {
  id: string;
  label: string;
  group: GapGroup;
  note?: string;
}

const TOOL_KEYWORDS = [
  "docker", "kubernetes", "k8s", "terraform", "ansible", "jenkins", "gitlab",
  "github", "git", "jira", "confluence", "excel", "powerpoint", "word",
  "linux", "unix", "bash", "shell", "sql", "postgresql", "postgres",
  "mysql", "mongo", "mongodb", "snowflake", "bigquery", "redshift",
  "spark", "hadoop", "kafka", "airflow", "dbt", "fivetran", "tableau",
  "power bi", "powerbi", "looker", "metabase", "superset",
  "python", "java", "javascript", "typescript", "node", "react", "vue",
  "angular", "next.js", "django", "flask", "fastapi", "spring", "go", "golang",
  "rust", "c++", "c#", ".net", "php", "ruby", "scala", "swift", "kotlin",
  "aws", "azure", "gcp", "cloud", "lambda", "s3", "ec2", "glue", "athena",
  "langchain", "langgraph", "openai", "groq", "pytorch", "tensorflow",
  "keras", "scikit", "sklearn", "pandas", "numpy", "hugging face",
  "transformers", "ollama", "vllm", "prompt", "rag", "vector",
  "figma", "sketch", "adobe", "photoshop", "illustrator", "xd",
  "salesforce", "crm", "hubspot", "google analytics", "ga4", "webflow",
];

const CONCEPT_KEYWORDS = [
  "machine learning", "deep learning", "neural", "reinforcement learning",
  "supervised", "unsupervised", "nlp", "natural language", "computer vision",
  "llm", "agent", "generative", "classification", "regression", "clustering",
  "forecasting", "time series", "statistics", "statistical", "probability",
  "a/b", "ab testing", "experimentation", "hypothesis", "causal",
  "data pipeline", "etl", "elt", "data modeling", "data warehouse", "data lake",
  "mlops", "devops", "ci/cd", "continuous integration", "deployment",
  "monitoring", "observability", "scalability", "performance optimization",
  "agile", "scrum", "kanban", "sprint", "stakeholder", "cross-functional",
  "microservices", "distributed systems", "architecture", "system design",
  "rest", "graphql", "api design", "unit testing", "test automation", "tdd",
  "security", "compliance", "gdpr", "hipaa", "accessibility", "wcag",
  "roadmap", "product strategy", "user research", "wireframe", "prototype",
  "financial modeling", "budget", "risk", "audit", "kpi", "okr", "metric",
];

function normalize(label: string): string {
  return label.toLowerCase().trim();
}

function classifyGap(label: string): GapGroup {
  const l = normalize(label);
  if (TOOL_KEYWORDS.some((k) => l.includes(k))) return "tool";
  if (CONCEPT_KEYWORDS.some((k) => l.includes(k))) return "concept";
  return "general";
}

/** Sentinel prefix avoids id collisions across re-runs (React keys). */
let idCounter = 0;
function nextId(): string {
  idCounter = (idCounter + 1) % 1_000_000;
  return "gap-" + idCounter;
}

export const GROUP_ORDER: GapGroup[] = ["tool", "concept", "general"];

export const GROUP_LABELS: Record<GapGroup, string> = {
  tool: "Tools and platforms",
  concept: "Concepts and methods",
  general: "General skills",
};

/**
 * Parses the raw scanner output into unique, usable chips.
 * - splits on newlines (scanner emits one bullet per line)
 * - trims bullets markers like "- ", "• ", "1. "
 * - dedupes case-insensitively
 * - drops stray headings ("Missing Skills:") and overlong fragments
 */
export function parseGapSkills(raw: string): GapItem[] {
  const seen = new Set<string>();
  const items: GapItem[] = [];
  for (const line of (raw || "").split(/\r?\n/)) {
    const label = line
      // Bullet markers: "- ", "• ", "*", "1. " / "1)"
      .replace(/^\s*(?:[-•*·]|\d+[.)])\s*/, "")
      // Exotic whitespace/hyphens the LLM inherits from scraped JD text
      // (live-run evidence: "Claude\u202fCode", "Hands\u2011on").
      .replace(/[\u00a0\u2007\u202f]/g, " ")
      .replace(/[\u2010\u2011\u2012\ufe63]/g, "-")
      .trim();
    if (!label || label.length < 2 || label.length > 120) continue;
    if (/^(missing|skills?)\s*:?$/i.test(label)) continue;
    const key = normalize(label);
    if (seen.has(key)) continue;
    seen.add(key);
    items.push({ id: nextId(), label, group: classifyGap(label) });
  }
  return items;
}

export type NoteLineClass = "experience" | "gap";

export interface ClassifiedNoteLine {
  index: number;
  raw: string;
  defaultClass: NoteLineClass;
  effectiveClass: NoteLineClass;
  overridden: boolean;
  matchedGapTools: string[];
  requiresTruthConfirmation: boolean;
}

const CHIP_OPENERS = [
  "experience working with", "direct experience", "hands-on",
  "hands on", "experience with", "experience in", "experience of",
  "familiarity with", "familiar with", "working knowledge",
  "knowledge of", "comfortable with", "proficient in", "proficient with",
  "proficiency in", "proficiency with", "exposure to", "understanding of",
  "awareness of",
];

const EVIDENCE_FIRST_PERSON_RE = /\b(?:i|i['’]m|i['’]ve|ive|i['’]d|we|we['’]ve|we['’]re|my|our)\b/;
const FRENCH_FIRST_PERSON_RE = /(?:^|[\s'’])(?:je\b|j['’]|nous\b|mon\b|ma\b|mes\b|notre\b|nos\b)/;
const ARABIC_FIRST_PERSON_RE = /(?:^|\s)(?:أنا|نحن|إنني|إني|أنني|إننا|لدي|عندي|استخدمت|بنيت|عملت|قمت|طورت|صممت|نفذت|أدرت|كتبت|شغلت|أنشأت|دمجت|نشرت|اعتمدت|برمجت|هندست|اختبرت|حللت|ربطت|استخدمنا|بنينا|عملنا|قمنا|طورنا|صممنا|نفذنا|أدرنا|كتبنا|شغلنا|أنشأنا|دمجنا|نشرنا|أستخدم|أبني|أطور|أعمل)(?=\s|$)/;
const EVIDENCE_ACTION_RE = /^(?:built|used|implemented|deployed|engineered|led|managed|created|designed|developed|maintained|wrote|migrated|operated|automated|integrated|shipped|configured|administered|ran|refactored|architected|launched|reduced|improved|optimized|trained|tested|analyzed|handled|worked)\b/;
const EVIDENCE_DURATION_RE = /^\d+\+?\s*(?:years?|yrs?|months?|mos?|weeks?|wks?|años|ans|jahre|années)\b/i;
const EVIDENCE_METRIC_RE = /\b\d+(?:\.\d+)?\s*%|\$\d+/;

export function normalizeNoteLine(s: string): string {
  return (s || "")
    .replace(/[\u00a0\u2007\u202f]/g, " ")
    .replace(/[\u2010-\u2012\u2212]/g, "-")
    .trim()
    .toLowerCase()
    .replace(/^[-*+•]\s*/, "")
    .replace(/\s+/g, " ");
}

const GAP_TOOL_VOCAB = [
  "n8n", "zapier", "make.com", "claude code", "cursor", "codex", "mcp",
  "model context protocol", "llamaindex", "or-tools",
  "docker", "kubernetes", "k8s", "terraform", "ansible", "jenkins", "gitlab",
  "github actions", "github", "git", "jira", "confluence", "excel", "powerpoint",
  "linux", "unix", "bash", "shell", "sql", "postgresql", "postgres",
  "mysql", "mongo", "mongodb", "snowflake", "bigquery", "redshift",
  "spark", "hadoop", "kafka", "airflow", "dbt", "fivetran", "tableau",
  "power bi", "powerbi", "looker", "metabase", "superset",
  "python", "java", "javascript", "typescript", "node", "react", "vue",
  "angular", "next.js", "django", "flask", "fastapi", "spring", "golang",
  "rust", "c++", "c#", ".net", "php", "ruby", "scala", "swift", "kotlin",
  "aws", "azure", "gcp", "lambda", "s3", "ec2", "glue", "athena",
  "langchain", "langgraph", "openai", "groq", "pytorch", "tensorflow",
  "keras", "scikit", "sklearn", "pandas", "numpy", "hugging face",
  "transformers", "ollama", "vllm", "rag", "faiss", "redis",
  "figma", "sketch", "photoshop", "illustrator",
  "salesforce", "hubspot", "google analytics", "ga4", "webflow",
  "cpa", "pmp", "rn license",
];

function escapeRegExp(s: string): string {
  return s.replace(/[.*+?^${}()|[\]\\]/g, "\\$&");
}

function wordBoundedIn(term: string, text: string): boolean {
  const re = new RegExp(`(?<![a-z0-9])${escapeRegExp(term)}(?![a-z0-9])`);
  return re.test(text);
}

function extractGapListTools(chipLabels: string[]): Set<string> {
  const tools = new Set<string>();
  for (const lbl of chipLabels) {
    const t = normalizeNoteLine(lbl);
    if (!t) continue;
    if (/^do\s*n[o']?t\s+feature\b|^dont\s+feature\b/.test(t)) continue;
    for (const vocab of GAP_TOOL_VOCAB) {
      if (wordBoundedIn(vocab, t)) {
        tools.add(vocab);
      }
    }
    const head = t.split(":", 1)[0].replace(/\s*\([^)]*\)\s*$/, "").trim();
    const headWords = head.split(/\s+/).filter(Boolean);
    if (
      headWords.length >= 1 &&
      headWords.length <= 2 &&
      head.length >= 2 &&
      !CHIP_OPENERS.some((op) => head.startsWith(op))
    ) {
      tools.add(head);
    }
  }
  return tools;
}

function noteWordCount(norm: string): number {
  const cleaned = (norm || "").replace(/^(?:\d+[.)]\s*)+/, "").trim();
  return cleaned.split(/\s+/).filter(Boolean).length;
}

function looksLikeEvidenceBullet(norm: string): boolean {
  if (!norm || noteWordCount(norm) <= 2) return false;
  if ([...norm].some((ch) => ch.charCodeAt(0) > 127 && /\p{L}/u.test(ch))) {
    return true;
  }
  if (EVIDENCE_DURATION_RE.test(norm) || EVIDENCE_METRIC_RE.test(norm)) {
    return true;
  }
  return EVIDENCE_FIRST_PERSON_RE.test(norm) || EVIDENCE_ACTION_RE.test(norm);
}

function isFirstPersonSentence(norm: string): boolean {
  if (!norm || noteWordCount(norm) < 3) return false;
  return (
    EVIDENCE_FIRST_PERSON_RE.test(norm) ||
    FRENCH_FIRST_PERSON_RE.test(norm) ||
    ARABIC_FIRST_PERSON_RE.test(norm)
  );
}

/** Mirrors server/runners.py `_split_composed_notes` line classification live in UI. */
export function classifyFreeNoteLines(
  freeText: string,
  chipLabels: string[],
  overrides: Record<number, NoteLineClass> = {}
): ClassifiedNoteLine[] {
  const chipKeys = new Set<string>();
  for (const lbl of chipLabels) {
    const n = normalizeNoteLine(lbl);
    if (!n) continue;
    chipKeys.add(n);
    const beforeColon = n.split(":", 1)[0].trim();
    if (beforeColon.length >= 3) chipKeys.add(beforeColon);
  }
  const gapTools = extractGapListTools(chipLabels);

  const out: ClassifiedNoteLine[] = [];
  const rawLines = (freeText || "").split(/\r?\n/);
  rawLines.forEach((rawLine, index) => {
    const s = rawLine.trim();
    if (!s) return;
    let defaultClass: NoteLineClass = "experience";
    const n = normalizeNoteLine(s);
    const matchedGapTools = gapTools.size > 0
      ? [...gapTools].filter((tool) => wordBoundedIn(tool, n))
      : [];
    if (/^do\s*n[o']?t\s+feature\b|^dont\s+feature\b/.test(n)) {
      defaultClass = "gap";
    } else if (chipKeys.has(n) || chipKeys.has(n.split(":", 1)[0].trim())) {
      defaultClass = "gap";
    } else if (CHIP_OPENERS.some((op) => n.startsWith(op))) {
      defaultClass = "gap";
    } else if (noteWordCount(n) <= 2) {
      defaultClass = "gap";
    } else if (matchedGapTools.length > 0) {
      defaultClass = isFirstPersonSentence(n) ? "experience" : "gap";
    } else if (s.startsWith("- ") || s.startsWith("* ")) {
      defaultClass = looksLikeEvidenceBullet(n) ? "experience" : "gap";
    }
    const override = overrides[index];
    const effectiveClass = override ?? defaultClass;
    out.push({
      index,
      raw: s,
      defaultClass,
      effectiveClass,
      overridden: override !== undefined && override !== defaultClass,
      matchedGapTools,
      requiresTruthConfirmation: effectiveClass === "experience" && matchedGapTools.length > 0,
    });
  });
  return out;
}

export interface ComposedNotes {
  notes: string;
  /** true when nothing was typed and no gaps survived → user skipped curation */
  isDefault: boolean;
}

/** Builds the notes string sent to step 2 (fp-changing composition ONLY here). */
export function composeStep2Notes(
  freeText: string,
  items: GapItem[],
  removedLabels: string[],
  lineOverrides: Record<number, NoteLineClass> = {},
  truthConfirmations: Record<number, boolean> = {}
): ComposedNotes {
  const lines: string[] = [];
  const rawLines = (freeText || "").split(/\r?\n/);
  const chipLabels = [...items.map((i) => i.label), ...removedLabels];
  const classified = classifyFreeNoteLines(freeText, chipLabels, lineOverrides);
  const byIdx = new Map<number, ClassifiedNoteLine>(classified.map((c) => [c.index, c]));

  const textLines: string[] = [];
  rawLines.forEach((rawLine, idx) => {
    const s = rawLine.trim();
    if (!s) return;
    const entry = byIdx.get(idx);
    if (entry && entry.requiresTruthConfirmation && !truthConfirmations[idx]) {
      textLines.push(`[gap] ${s}`);
    } else if (entry && entry.overridden) {
      const prefix = entry.effectiveClass === "experience" ? "[confirmed]" : "[gap]";
      textLines.push(`${prefix} ${s}`);
    } else {
      textLines.push(s);
    }
  });
  const text = textLines.join("\n").trim();
  if (text) lines.push(text);

  const kept = items.filter((i) => (i.note || "").trim());
  const bare = items.filter((i) => !(i.note || "").trim());

  for (const item of kept) {
    lines.push(`- ${item.label}: ${(item.note || "").trim()}`);
  }
  for (const item of bare) {
    lines.push(`- ${item.label}`);
  }
  if (removedLabels.length > 0) {
    lines.push(`Do NOT feature: ${removedLabels.join(", ")}.`);
  }
  return { notes: lines.join("\n"), isDefault: text === "" && items.length === 0 && removedLabels.length === 0 };
}
