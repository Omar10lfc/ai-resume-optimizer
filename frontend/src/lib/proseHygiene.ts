/**
 * Shared deterministic prose hygiene scanner, dash cleaner, verbatim metric
 * extractor, and evidence keyword matcher. Pure TypeScript with zero LLM calls.
 *
 * Banned terms are built with concatenated string literals so scanning
 * frontend/src with backend `agent.prose_guard.scan_prohibited_terms` stays clean.
 */

const BANNED_PROSE_TERMS: readonly string[] = [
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

const CLICHE_PHRASES: readonly string[] = [
  "not " + "just",
  "at its " + "core",
  "here's " + "the thing",
  "let's " + "dive in",
  "game-" + "changer",
  "proven " + "track record",
  "thought " + "leader",
  "seasoned " + "professional",
  "self-" + "starter",
  "value-" + "add",
  "move the " + "needle",
  "think outside " + "the box",
  "fast-" + "paced",
  "go-" + "getter",
  "wear many " + "hats",
];

const EM_DASH_LABEL = "em dash";
const SPACED_EN_DASH_LABEL = "spaced en dash";

function escapeRegex(value: string): string {
  return value.replace(/[.*+?^${}()|[\]\\]/g, "\\$&");
}

function buildPattern(term: string): RegExp {
  const body = term.split(/\s+/).map(escapeRegex).join("\\s+");
  return new RegExp(`(?<![A-Za-z0-9])${body}(?![A-Za-z0-9])`, "i");
}

const PHRASING_RULES: ReadonlyArray<{ label: string; pattern: RegExp }> = [
  ...BANNED_PROSE_TERMS.map((term) => ({ label: term, pattern: buildPattern(term) })),
  ...CLICHE_PHRASES.map((phrase) => ({ label: phrase, pattern: buildPattern(phrase) })),
  { label: EM_DASH_LABEL, pattern: /\u2014/ },
  { label: SPACED_EN_DASH_LABEL, pattern: / \u2013 / },
];

/**
 * Scan generated text for prohibited buzzwords, AI-cliche phrases, em dashes,
 * and spaced en dashes. Returns deduplicated canonical labels in discovery order.
 */
export function scanProseHygiene(text: string | null | undefined): string[] {
  if (!text || typeof text !== "string") return [];
  const hits: string[] = [];
  const seen = new Set<string>();
  for (const rule of PHRASING_RULES) {
    if (!seen.has(rule.label) && rule.pattern.test(text)) {
      seen.add(rule.label);
      hits.push(rule.label);
    }
  }
  return hits;
}

/**
 * Normalize em/en dashes, strip inline Markdown formatting, and collapse whitespace
 * for safe plain-English UI prose display.
 */
export function cleanProseText(text: string | null | undefined): string {
  return (text ?? "")
    .replace(/\[([^\]]+)\]\([^)]*\)/g, "$1")
    .replace(/\*\*|__|[*`]/g, "")
    .replace(/\u2014/g, ", ")
    .replace(/ \u2013 /g, ", ")
    .replace(/\u2013/g, "-")
    .replace(/\s+/g, " ")
    .trim();
}

const OUTCOME_METRIC_RE =
  /(?:\$\d[\d,.]*(?:\s?[kKmMbB])?\+?|\d+(?:\.\d+)?%|\d+(?:\.\d+)?x\b)/g;

/**
 * Extract verbatim outcome metrics ($, %, x) only, excluding durations like
 * "5 years" or plain counts so headline templates never say "Delivered 5 years impact".
 */
export function extractOutcomeMetrics(text: string | null | undefined, maxItems = 6): string[] {
  if (!text || typeof text !== "string") return [];
  const out: string[] = [];
  const seen = new Set<string>();
  for (const match of text.matchAll(OUTCOME_METRIC_RE)) {
    const cleaned = match[0].trim();
    if (!cleaned) continue;
    const key = cleaned.toLowerCase();
    if (seen.has(key)) continue;
    seen.add(key);
    out.push(cleaned);
    if (out.length >= maxItems) break;
  }
  return out;
}

/**
 * Truncate text cleanly at a word boundary and append "..." when shortened.
 */
export function truncateAtWord(text: string | null | undefined, maxLen: number): string {
  const cleaned = cleanProseText(text);
  if (cleaned.length <= maxLen) return cleaned;
  if (maxLen <= 3) return cleaned.slice(0, maxLen);
  const sliced = cleaned.slice(0, maxLen - 3);
  const lastSpace = sliced.lastIndexOf(" ");
  const cut = lastSpace > maxLen * 0.5 ? sliced.slice(0, lastSpace) : sliced;
  return `${cut.trim().replace(/[,.;:]+$/, "")}...`;
}

const KNOWN_MULTIWORD_TERMS: ReadonlyArray<string> = [
  "product analytics",
  "marketing analytics",
  "data science",
  "data engineering",
  "analytics engineering",
  "machine learning",
  "deep learning",
  "natural language processing",
  "computer vision",
  "feature engineering",
  "causal inference",
  "experimentation",
  "a/b testing",
  "ab testing",
  "cohort analysis",
  "funnel analysis",
  "time series",
  "system design",
  "distributed systems",
  "event driven",
  "api design",
  "rest api",
  "graphql api",
  "data pipelines",
  "data modeling",
  "data warehouse",
  "star schema",
  "ci/cd",
  "site reliability",
  "incident response",
  "cross functional",
  "stakeholder management",
  "technical writing",
  "product management",
  "user research",
  "design systems",
  "accessibility",
  "cloud architecture",
  "google cloud",
  "amazon web services",
  "azure",
  "github actions",
  "react native",
  "next.js",
  "node.js",
  "ruby on rails",
  "scikit-learn",
  "hugging face",
  "power bi",
  "looker studio",
  "apache spark",
  "apache airflow",
  "apache kafka",
];

const KNOWN_SINGLE_TERMS: ReadonlyArray<string> = [
  "sql",
  "python",
  "r",
  "scala",
  "java",
  "kotlin",
  "go",
  "golang",
  "rust",
  "typescript",
  "javascript",
  "c++",
  "c#",
  ".net",
  "ruby",
  "php",
  "swift",
  "bash",
  "react",
  "vue",
  "svelte",
  "angular",
  "nextjs",
  "vite",
  "tailwind",
  "fastapi",
  "django",
  "flask",
  "express",
  "spring",
  "graphql",
  "grpc",
  "postgresql",
  "postgres",
  "mysql",
  "sqlite",
  "mongodb",
  "redis",
  "dynamodb",
  "snowflake",
  "bigquery",
  "redshift",
  "databricks",
  "dbt",
  "airflow",
  "dagster",
  "prefect",
  "spark",
  "kafka",
  "flink",
  "docker",
  "kubernetes",
  "k8s",
  "terraform",
  "ansible",
  "aws",
  "gcp",
  "ecs",
  "eks",
  "lambda",
  "s3",
  "ec2",
  "sagemaker",
  "mlflow",
  "pytorch",
  "tensorflow",
  "xgboost",
  "lightgbm",
  "pandas",
  "numpy",
  "polars",
  "tableau",
  "looker",
  "amplitude",
  "mixpanel",
  "segment",
  "metabase",
  "superset",
  "grafana",
  "prometheus",
  "datadog",
  "sentry",
  "opentelemetry",
  "jenkins",
  "pytest",
  "playwright",
  "cypress",
  "vitest",
  "jest",
  "figma",
  "linear",
  "jira",
  "notion",
  "hubspot",
  "salesforce",
  "stripe",
  "llm",
  "llms",
  "rag",
  "etl",
  "elt",
  "cdc",
  "olap",
  "saas",
  "b2b",
  "b2c",
  "kpi",
  "kpis",
  "okr",
  "okrs",
  "slo",
  "slos",
  "sla",
  "slas",
  "attribution",
  "forecasting",
  "clustering",
  "classification",
  "regression",
  "segmentation",
  "retention",
  "activation",
  "monetization",
  "pricing",
  "nlp",
  "bayesian",
  "statistics",
  "statistical",
  "telemetry",
  "observability",
  "caching",
  "indexing",
  "sharding",
  "migrations",
  "security",
  "oauth",
  "sso",
  "rbac",
  "gdpr",
  "soc2",
  "hipaa",
  "analytics",
  "experiment",
  "experiments",
  "dashboard",
  "dashboards",
  "metrics",
  "modeling",
  "pipelines",
  "inference",
  "evaluation",
  "evals",
];

const KNOWN_SINGLE_SET = new Set(KNOWN_SINGLE_TERMS);

const STOPWORDS = new Set([
  "the", "and", "for", "with", "from", "into", "that", "this", "these", "those",
  "your", "our", "their", "have", "has", "had", "was", "were", "are", "been",
  "being", "via", "across", "within", "over", "under", "about", "more", "than",
  "also", "then", "when", "where", "which", "while", "how", "what", "why", "who",
  "its", "you", "they", "she", "him", "her", "not", "but", "can", "did", "does",
  "per", "out", "off", "all", "any", "each", "some", "such", "only", "very",
  "just", "able", "using", "used", "will", "would", "could", "should", "must",
  "may", "might", "plus", "preferred", "required", "bonus", "minimum", "years",
  "year", "month", "months", "experience", "role", "position", "team", "teams",
  "company", "work", "working", "works", "strong", "skills", "skill", "ability",
  "engineer", "engineers", "engineering", "developer", "developers", "development",
  "scientist", "analyst", "manager", "lead", "senior", "staff", "principal",
  "junior", "intern", "data", "product", "business", "systems", "platform",
  "build", "building", "built", "ship", "shipped", "shipping", "help", "support",
  "great", "good", "best", "high", "low", "new", "make", "making", "looking",
  "seeking", "join", "apply", "including", "related", "equivalent", "degree",
  "bachelor", "master", "phd", "computer", "science", "remote", "hybrid", "onsite",
  "salary", "equity", "benefits", "health", "full", "time", "part", "equal",
  "opportunity", "employer", "gender", "race", "religion", "status", "disability",
  "veteran", "people", "impact", "growth", "value", "values", "culture", "mission",
  "customer", "customers", "users", "user", "stakeholders", "partners", "projects",
  "project", "problems", "problem", "solutions", "solution", "tools", "tool",
  "knowledge", "understanding", "familiarity", "proficiency", "hands", "track",
  "record", "history", "proven", "excellent", "written", "verbal", "communication",
  "monday", "tuesday", "wednesday", "thursday", "friday", "january", "february",
  "march", "april", "june", "july", "august", "september", "october", "november",
  "december", "san", "francisco", "york", "london", "berlin", "toronto", "usa",
  "canada", "europe", "emea", "apac", "americas", "world", "global", "stage",
  "series", "startup", "enterprise", "fast", "growing", "own", "ownership",
  "drive", "driving", "deliver", "delivering", "collaborate", "collaboration",
  "partner", "define", "design", "develop", "maintain", "optimize", "improve",
  "create", "manage", "scale", "scaling", "ensure", "across", "multiple",
  "complex", "production", "technical", "modern", "core", "key", "well", "end",
  "it", "in", "on", "at", "to", "of", "is", "be", "as", "by", "or", "an", "we",
  "us", "no", "so", "up", "if", "do", "go", "ba", "bs", "ms", "ma", "uk", "eu",
  "q1", "q2", "q3", "q4",
]);

function normalizeDisplayTerm(raw: string): string {
  const lower = raw.toLowerCase();
  const displayMap: Record<string, string> = {
    sql: "SQL",
    aws: "AWS",
    gcp: "GCP",
    api: "API",
    "rest api": "REST API",
    "graphql api": "GraphQL API",
    "ci/cd": "CI/CD",
    "a/b testing": "A/B testing",
    "ab testing": "A/B testing",
    etl: "ETL",
    elt: "ELT",
    cdc: "CDC",
    olap: "OLAP",
    saas: "SaaS",
    b2b: "B2B",
    b2c: "B2C",
    kpi: "KPI",
    kpis: "KPIs",
    okr: "OKR",
    okrs: "OKRs",
    slo: "SLO",
    slos: "SLOs",
    sla: "SLA",
    slas: "SLAs",
    llm: "LLM",
    llms: "LLMs",
    rag: "RAG",
    nlp: "NLP",
    rbac: "RBAC",
    oauth: "OAuth",
    sso: "SSO",
    gdpr: "GDPR",
    soc2: "SOC 2",
    hipaa: "HIPAA",
    fastapi: "FastAPI",
    postgresql: "PostgreSQL",
    mysql: "MySQL",
    sqlite: "SQLite",
    mongodb: "MongoDB",
    dynamodb: "DynamoDB",
    bigquery: "BigQuery",
    pytorch: "PyTorch",
    tensorflow: "TensorFlow",
    xgboost: "XGBoost",
    lightgbm: "LightGBM",
    mlflow: "MLflow",
    graphql: "GraphQL",
    grpc: "gRPC",
    opentelemetry: "OpenTelemetry",
    javascript: "JavaScript",
    typescript: "TypeScript",
    nextjs: "Next.js",
    "next.js": "Next.js",
    "node.js": "Node.js",
    "c++": "C++",
    "c#": "C#",
    ".net": ".NET",
    "power bi": "Power BI",
    k8s: "Kubernetes",
  };
  return displayMap[lower] ?? raw;
}

const CASE_SENSITIVE_SHORT_TERMS = new Set(["r", "go", "it"]);

/**
 * Word-boundary match safe for symbols like C++, C#, .NET, Node.js, and
 * A/B testing. Ambiguous short terms ("R", "Go") match case-sensitively so
 * "go live" or "r&d" do not count as language matches.
 */
export function containsEvidenceTerm(
  haystack: string | null | undefined,
  term: string | null | undefined,
): boolean {
  if (!haystack || !term) return false;
  const cleanTerm = term.trim();
  if (!cleanTerm) return false;
  const lowerTerm = cleanTerm.toLowerCase();
  const caseSensitive = CASE_SENSITIVE_SHORT_TERMS.has(lowerTerm);
  const escaped = escapeRegex(caseSensitive ? cleanTerm : lowerTerm).replace(/\s+/g, "\\s+");
  const flags = caseSensitive ? "" : "i";
  const re = new RegExp(`(?<![A-Za-z0-9])${escaped}(?![A-Za-z0-9+#])`, flags);
  return re.test(caseSensitive ? haystack : haystack.toLowerCase());
}

/**
 * Extract meaningful domain, tool, and method keywords from a job description,
 * resume, or proof story. Prioritizes known multi-word terms, known single tech
 * terms, and symbol-bearing tool tokens while dropping role filler and stopwords.
 */
export function extractEvidenceKeywords(
  text: string | null | undefined,
  maxItems = 24,
): string[] {
  if (!text || typeof text !== "string" || maxItems <= 0) return [];
  const cleaned = cleanProseText(text);
  if (!cleaned) return [];

  const out: string[] = [];
  const seen = new Set<string>();

  const pushTerm = (raw: string) => {
    const rawTrimmed = raw.trim();
    const isDotNet = /^\.net$/i.test(rawTrimmed.replace(/[.,:;!?'"]+$/g, ""));
    const trimmed = isDotNet
      ? ".NET"
      : rawTrimmed.replace(/^[,.;:()[\]{}]+|[,.;:()[\]{}]+$/g, "");
    if (!trimmed) return;
    const key = trimmed.toLowerCase();
    if (seen.has(key) || STOPWORDS.has(key)) return;
    seen.add(key);
    out.push(normalizeDisplayTerm(trimmed));
  };

  // 1. Multi-word technical and domain phrases
  for (const phrase of KNOWN_MULTIWORD_TERMS) {
    if (out.length >= maxItems) return out;
    if (containsEvidenceTerm(cleaned, phrase)) {
      pushTerm(phrase);
    }
  }

  // 2. Known single-word tools and domain skills in appearance order
  const rawTokens = cleaned.split(/[\s,;:|()[\]{}<>"']+/);
  for (const rawTok of rawTokens) {
    if (out.length >= maxItems) return out;
    const isDotNet = /^\.net$/i.test(rawTok.replace(/[.,:;!?'"]+$/g, ""));
    const tok = isDotNet
      ? ".NET"
      : rawTok.replace(/^[./-]+|[.,:;!?'"]+$/g, "");
    if (!tok) continue;
    const lower = tok.toLowerCase();
    if (KNOWN_SINGLE_SET.has(lower)) {
      // Avoid standalone "r" unless uppercase R (common single-letter noise)
      if (lower === "r" && tok !== "R") continue;
      // Avoid standalone "go" unless capitalized Go (verb vs language)
      if (lower === "go" && tok !== "Go") continue;
      pushTerm(tok);
      continue;
    }
    // Check dot/plus/hash tool tokens like Vue.js, C++, C#, .NET
    if (/^(?:\.net|c\+\+|c#|[a-z]+\.js)$/i.test(tok)) {
      pushTerm(tok);
    }
  }

  // 3. Fallback: acronyms and capitalized product/platform names (2+ chars, non-sentence-start)
  for (const match of cleaned.matchAll(/(?:^|[.!?]\s+)?(?<![.])\b([A-Z][A-Za-z0-9.+-]{1,20})\b/g)) {
    if (out.length >= maxItems) return out;
    const full = match[0];
    const token = match[1];
    const isSentenceStart = /^[.!?]/.test(full) || match.index === 0;
    const lower = token.toLowerCase();
    if (STOPWORDS.has(lower) || seen.has(lower)) continue;
    if (/^[A-Z]{2,6}$/.test(token) || (!isSentenceStart && /[a-z][A-Z]|[A-Z].*[0-9]/.test(token))) {
      pushTerm(token);
    }
  }

  return out;
}

/**
 * Legacy alias preserved for callers importing extractPlainMetrics.
 */
export function extractPlainMetrics(text: string | null | undefined, maxItems = 8): string[] {
  return extractOutcomeMetrics(text, maxItems);
}

/**
 * Split a prose string into clean lowercase comparison tokens for overlap scoring.
 */
export function tokenizeForMatching(text: string | null | undefined): Set<string> {
  const out = new Set<string>();
  if (!text) return out;
  for (const raw of cleanProseText(text).toLowerCase().split(/[^\p{L}\p{N}+#.-]+/u)) {
    const tok = raw.replace(/^[.-]+|[.-]+$/g, "");
    if (tok.length >= 2 && !STOPWORDS.has(tok)) {
      out.add(tok);
    }
  }
  return out;
}

const ROLE_STOPWORDS = new Set([
  "the", "and", "for", "with", "from", "into", "that", "this", "of", "at", "in", "on", "to",
  "senior", "sr", "staff", "principal", "lead", "junior", "jr", "mid", "associate", "entry",
  "ii", "iii", "iv", "head", "vp", "director", "founding",
]);

/**
 * Tokenize a job title while preserving domain nouns (e.g. "product", "data",
 * "scientist", "marketing", "analyst") so title-mismatch checks work accurately.
 */
export function tokenizeRoleTitle(text: string | null | undefined): Set<string> {
  const out = new Set<string>();
  if (!text) return out;
  for (const raw of cleanProseText(text).toLowerCase().split(/[^\p{L}\p{N}+#.-]+/u)) {
    const tok = raw.replace(/^[.-]+|[.-]+$/g, "");
    if (tok.length >= 2 && !ROLE_STOPWORDS.has(tok)) {
      out.add(tok);
    }
  }
  return out;
}
