import type { ProofItem } from "../types.ts";
import { formatUtcDateLabel, validateEvidenceUrl } from "./bragTimeline.ts";
import { scanProseHygiene } from "./proseHygiene.ts";

export type CaseStudyExportTheme = "auto" | "light" | "dark";

export interface ConfidentialityChecks {
  noEmployerSecrets: boolean;
  noPrivateUrls: boolean;
  noCustomerPii: boolean;
  noInternalRevenue: boolean;
}

export interface ConfidentialityHint {
  kind: "email" | "financial" | "internal_url" | "secret";
  message: string;
}

export interface CaseStudyExportOptions {
  title?: string;
  author?: string;
  theme?: CaseStudyExportTheme;
  includeLinks?: boolean;
}

const STRUCTURED_LABELS = new Set<string>([
  "goal",
  "collaborators",
  "technical work",
  "main hurdles",
  "disagreements",
  "decisions",
  "trade-offs",
  "outcome",
  "context",
]);

const BIDI_ZERO_WIDTH_RE = /[\u200B-\u200F\u202A-\u202E\u2060\u2066-\u2069\uFEFF]/g;
const EMAIL_RE = /[A-Z0-9._%+-]+@[A-Z0-9.-]+\.[A-Z]{2,}/i;
const FINANCIAL_RE =
  /(?:[$€£¥₹]\s*\d|\b(?:USD|EUR|GBP|CAD|AUD)\s*\d|\b\d+(?:\.\d+)?\s*[kKmMbBtT]?\s*(?:arr|mrr|gmv|acv|tcv|revenue|ebitda|bookings|valuation|margin|pricing)\b|\b(?:arr|mrr|gmv|acv|tcv|revenue|ebitda|bookings|valuation|margin|pricing)\s+(?:of|was|at|hit|reached)?\s*[$€£¥₹]?\s*\d)/i;
const SECRET_RE =
  /\b(?:sk-(?:proj-|live-|test-)?[A-Za-z0-9_-]{16,}|sk_live_[A-Za-z0-9]{16,}|gh[pousr]_[A-Za-z0-9]{20,}|github_pat_[A-Za-z0-9_]{20,}|(?:AKIA|ASIA)[0-9A-Z]{16}|AIza[0-9A-Za-z_-]{20,}|xox[baprs]-[0-9A-Za-z-]{16,}|eyJ[A-Za-z0-9_-]{10,}\.[A-Za-z0-9_-]{10,}\.[A-Za-z0-9_-]{10,}|Bearer\s+[A-Za-z0-9._-]{16,}|(?:api[_-]?key|secret|password|access[_-]?token)\s*[:=]\s*['"]?[A-Za-z0-9_./+=-]{16,})/i;
const INLINE_URL_RE = /https?:\/\/[^\s<>"')\]]+/gi;
const INTERNAL_SUFFIX_RE =
  /(?:^|\.)(?:docs\.google\.com|drive\.google\.com|notion\.so|notion\.site|linear\.app|atlassian\.net|slack\.com|figma\.com|sharepoint\.com|airtable\.com|coda\.io|dropbox\.com|box\.com|miro\.com|localhost|internal|local|lan|corp|intranet)$/i;
const INTERNAL_SEGMENT_RE =
  /(?:^|\.)(?:confluence|jira|gitlab|bitbucket|internal|intranet|corp|wiki|staging|vpn|admin)\./i;
const PRIVATE_IPV4_RE =
  /^(?:10\.\d{1,3}\.\d{1,3}\.\d{1,3}|127\.\d{1,3}\.\d{1,3}\.\d{1,3}|169\.254\.\d{1,3}\.\d{1,3}|192\.168\.\d{1,3}\.\d{1,3}|172\.(?:1[6-9]|2\d|3[01])\.\d{1,3}\.\d{1,3})$/;
const RESERVED_WIN_NAME_RE = /^(?:con|prn|aux|nul|com[1-9]|lpt[1-9])$/i;

export function defaultConfidentialityChecks(): ConfidentialityChecks {
  return {
    noEmployerSecrets: false,
    noPrivateUrls: false,
    noCustomerPii: false,
    noInternalRevenue: false,
  };
}

export function isConfidentialityComplete(checks: ConfidentialityChecks): boolean {
  return Boolean(
    checks.noEmployerSecrets &&
      checks.noPrivateUrls &&
      checks.noCustomerPii &&
      checks.noInternalRevenue,
  );
}

function stripInvisibleChars(raw: string): string {
  return raw.replace(BIDI_ZERO_WIDTH_RE, "");
}

/** Escape untrusted text strictly for HTML text nodes and double/single-quoted attributes. */
export function escapeHtml(raw: string | null | undefined): string {
  const input = stripInvisibleChars(String(raw ?? ""));
  let out = "";
  for (let i = 0; i < input.length; i += 1) {
    const code = input.charCodeAt(i);
    if (
      code === 0 ||
      (code < 32 && code !== 9 && code !== 10 && code !== 13) ||
      (code >= 127 && code <= 159)
    ) {
      continue;
    }
    const ch = input[i];
    if (ch === "&") out += "&amp;";
    else if (ch === "<") out += "&lt;";
    else if (ch === ">") out += "&gt;";
    else if (ch === '"') out += "&quot;";
    else if (ch === "'") out += "&#39;";
    else out += ch;
  }
  return out;
}

function normalizeDashes(text: string): string {
  return stripInvisibleChars(String(text ?? ""))
    .replace(/\s*\u2014\s*/g, ", ")
    .replace(/\s+\u2013\s+/g, ", ")
    .replace(/[ \t]+/g, " ")
    .replace(/,\s*,+/g, ",")
    .replace(/\s+([,.;:])/g, "$1")
    .trim();
}

function normalizeSingleLine(text: string): string {
  return normalizeDashes(String(text ?? "").replace(/[\r\n\u2028\u2029]+/g, " "));
}

function escapeMarkdownRawHtml(text: string): string {
  return text
    .replace(/!\[([^\]]*)\]\([^)]*\)/g, "[image: $1]")
    .replace(/<(?=[/!?a-zA-Z])/g, "&lt;");
}

function escapeMarkdownMeta(text: string): string {
  return escapeMarkdownRawHtml(text).replace(/([[\]_])/g, "\\$1");
}

function safeHttpsLink(raw: string | null | undefined): string {
  const checked = validateEvidenceUrl(raw);
  if (!checked.ok || !checked.url) return "";
  try {
    return new URL(checked.url).href;
  } catch {
    return "";
  }
}

function encodeMarkdownUrl(url: string): string {
  return url.replace(/\(/g, "%28").replace(/\)/g, "%29");
}

function isInternalHostname(rawHostname: string): boolean {
  const host = rawHostname.toLowerCase().replace(/\.+$/, "");
  if (!host) return false;
  if (INTERNAL_SUFFIX_RE.test(host) || INTERNAL_SEGMENT_RE.test(host)) return true;
  if (PRIVATE_IPV4_RE.test(host)) return true;
  if (host === "[::1]" || /^\[f[cd][0-9a-f]{0,2}:/i.test(host)) return true;
  return false;
}

function isInternalUrlString(rawUrl: string): boolean {
  try {
    const parsed = new URL(rawUrl);
    if (isInternalHostname(parsed.hostname)) return true;
    const qp = parsed.search.toLowerCase();
    if (/[?&](?:token|sig|signature|key|auth|email|api_key)=/i.test(qp)) return true;
    return false;
  } catch {
    return false;
  }
}

function parseStoryBlocks(story: string): Array<{ label: string | null; text: string }> {
  const blocks: Array<{ label: string | null; text: string }> = [];
  for (const rawLine of String(story ?? "").split(/\r?\n/)) {
    const line = normalizeDashes(rawLine);
    if (!line) continue;
    const match = /^([A-Za-z][A-Za-z -]{1,24}):\s*(.+)$/.exec(line);
    if (match && STRUCTURED_LABELS.has(match[1].trim().toLowerCase())) {
      blocks.push({ label: match[1].trim(), text: match[2].trim() });
    } else {
      blocks.push({ label: null, text: line });
    }
  }
  return blocks;
}

function itemDateText(item: ProofItem): string {
  const ts =
    typeof item.happened_at === "number" && Number.isFinite(item.happened_at) && item.happened_at > 0
      ? item.happened_at
      : typeof item.created_at === "number" && Number.isFinite(item.created_at) && item.created_at > 0
        ? item.created_at
        : null;
  return ts ? formatUtcDateLabel(ts) : "";
}

export function scanConfidentialityHints(
  items: ReadonlyArray<ProofItem>,
  includeLinks = false,
  meta: { title?: string; author?: string } = {},
): ConfidentialityHint[] {
  let hasEmail = false;
  let hasFinancial = false;
  let hasInternalUrl = false;
  let hasSecret = false;

  const inspectText = (raw: string) => {
    const clean = stripInvisibleChars(raw);
    if (!hasEmail && EMAIL_RE.test(clean)) hasEmail = true;
    if (!hasFinancial && FINANCIAL_RE.test(clean)) hasFinancial = true;
    if (!hasSecret && SECRET_RE.test(clean)) hasSecret = true;
    if (!hasInternalUrl) {
      const urls = clean.match(INLINE_URL_RE) ?? [];
      for (const u of urls) {
        if (isInternalUrlString(u)) {
          hasInternalUrl = true;
          break;
        }
      }
    }
  };

  inspectText(`${meta.title || ""}\n${meta.author || ""}`);

  for (const item of items) {
    inspectText(
      `${item.title || ""}\n${item.story || ""}\n${item.project_tag || ""}\n${(item.skills ?? []).join(" ")}`,
    );
    if (includeLinks && !hasInternalUrl) {
      const safe = safeHttpsLink(item.evidence_url);
      if (safe && isInternalUrlString(safe)) {
        hasInternalUrl = true;
      }
    }
  }

  const hints: ConfidentialityHint[] = [];
  if (hasSecret) {
    hints.push({
      kind: "secret",
      message: "Text appears to contain a token, API key, or secret assignment. Remove credentials before exporting.",
    });
  }
  if (hasEmail) {
    hints.push({
      kind: "email",
      message: "One or more selected entries include an email address. Confirm it is safe to publish.",
    });
  }
  if (hasFinancial) {
    hints.push({
      kind: "financial",
      message: "One or more entries cite financial, currency, or revenue figures. Make sure they are public or redacted.",
    });
  }
  if (hasInternalUrl) {
    hints.push({
      kind: "internal_url",
      message: "A selected link points to an internal, workspace, localhost, or tokenized URL.",
    });
  }
  return hints;
}

export function scanCaseStudyProseHits(items: ReadonlyArray<ProofItem>): string[] {
  const seen = new Set<string>();
  const hits: string[] = [];
  for (const item of items) {
    for (const h of scanProseHygiene(`${item.title}\n${item.story}`)) {
      if (!seen.has(h)) {
        seen.add(h);
        hits.push(h);
      }
    }
  }
  return hits;
}

export function buildCaseStudyFilename(title: string | null | undefined, ext: "md" | "html"): string {
  const base = stripInvisibleChars(String(title ?? ""))
    .toLowerCase()
    .replace(/['\u2019]/g, "")
    .replace(/[^a-z0-9]+/g, "-")
    .replace(/^-+|-+$/g, "")
    .slice(0, 60)
    .replace(/-+$/g, "");
  const slug = !base || RESERVED_WIN_NAME_RE.test(base) ? "canto-case-studies" : base;
  return `${slug}.${ext}`;
}

export function buildCaseStudyMarkdown(
  items: ReadonlyArray<ProofItem>,
  options: CaseStudyExportOptions = {},
): string {
  const title = escapeMarkdownRawHtml(normalizeSingleLine(options.title || "")) || "Selected Case Studies";
  const author = escapeMarkdownRawHtml(normalizeSingleLine(options.author || ""));
  const includeLinks = options.includeLinks === true;

  const lines: string[] = [`# ${title}`];
  if (author) {
    lines.push("", `By ${author}`);
  }

  if (items.length === 0) {
    lines.push("", "_No entries selected._");
    return `${lines.join("\n")}\n`;
  }

  for (const item of items) {
    const itemTitle = escapeMarkdownRawHtml(normalizeSingleLine(item.title || "Untitled case study"));
    const dateLabel = itemDateText(item);
    const tag = escapeMarkdownMeta(normalizeSingleLine(item.project_tag || ""));
    const metaParts: string[] = [];
    if (dateLabel) metaParts.push(dateLabel);
    if (tag) metaParts.push(tag);

    lines.push("", `## ${itemTitle}`);
    if (metaParts.length > 0) {
      lines.push("", `_${metaParts.join(" · ")}_`);
    }

    for (const block of parseStoryBlocks(item.story)) {
      const safeText = escapeMarkdownRawHtml(block.text);
      lines.push(
        "",
        block.label ? `**${escapeMarkdownMeta(block.label)}:** ${safeText}` : safeText,
      );
    }

    const skills = (Array.isArray(item.skills) ? item.skills : [])
      .map((s) => escapeMarkdownRawHtml(normalizeSingleLine(s)))
      .filter(Boolean);
    if (skills.length > 0) {
      lines.push("", `**Skills:** ${skills.join(", ")}`);
    }

    if (includeLinks) {
      const safe = safeHttpsLink(item.evidence_url);
      if (safe) {
        lines.push("", `[Evidence link](${encodeMarkdownUrl(safe)})`);
      }
    }
  }

  return `${lines.join("\n")}\n`;
}

export function buildCaseStudyHtml(
  items: ReadonlyArray<ProofItem>,
  options: CaseStudyExportOptions = {},
): string {
  const title = normalizeSingleLine(options.title || "") || "Selected Case Studies";
  const author = normalizeSingleLine(options.author || "");
  const theme: CaseStudyExportTheme =
    options.theme === "light" || options.theme === "dark" ? options.theme : "auto";
  const includeLinks = options.includeLinks === true;
  const htmlThemeAttr = theme === "auto" ? "" : ` data-theme="${theme}"`;

  const cardsHtml =
    items.length === 0
      ? `<p class="empty">No entries selected.</p>`
      : items
          .map((item) => {
            const itemTitle = escapeHtml(normalizeSingleLine(item.title || "Untitled case study"));
            const dateLabel = escapeHtml(itemDateText(item));
            const tag = escapeHtml(normalizeSingleLine(item.project_tag || ""));
            const metaBadges: string[] = [];
            if (tag) metaBadges.push(`<span class="badge">${tag}</span>`);
            if (dateLabel) metaBadges.push(`<span class="date">${dateLabel}</span>`);

            const bodyHtml = parseStoryBlocks(item.story)
              .map((block) =>
                block.label
                  ? `<p><strong>${escapeHtml(block.label)}:</strong> ${escapeHtml(block.text)}</p>`
                  : `<p>${escapeHtml(block.text)}</p>`,
              )
              .join("\n      ");

            const skills = (Array.isArray(item.skills) ? item.skills : [])
              .map((s) => normalizeSingleLine(s))
              .filter(Boolean);
            const skillsHtml =
              skills.length > 0
                ? `<ul class="skills" aria-label="Skills">${skills
                    .map((s) => `<li>${escapeHtml(s)}</li>`)
                    .join("")}</ul>`
                : "";

            const safe = includeLinks ? safeHttpsLink(item.evidence_url) : "";
            const linkHtml = safe
              ? `<p class="evidence"><a href="${escapeHtml(safe)}" target="_blank" rel="noopener noreferrer">Evidence link</a></p>`
              : "";

            return `    <article class="case-study">
      <header class="case-header">
        <h2>${itemTitle}</h2>
        ${metaBadges.length > 0 ? `<div class="meta">${metaBadges.join("")}</div>` : ""}
      </header>
      <div class="prose">
      ${bodyHtml}
      </div>
      ${skillsHtml}
      ${linkHtml}
    </article>`;
          })
          .join("\n");

  const authorHtml = author ? `\n      <p class="byline">By ${escapeHtml(author)}</p>` : "";

  return `<!doctype html>
<html lang="en"${htmlThemeAttr}>
<head>
  <meta charset="utf-8">
  <meta name="viewport" content="width=device-width, initial-scale=1">
  <meta name="referrer" content="no-referrer">
  <meta http-equiv="Content-Security-Policy" content="default-src 'none'; style-src 'unsafe-inline'; base-uri 'none'; form-action 'none';">
  <title>${escapeHtml(title)}</title>
  <style>
    :root {
      color-scheme: light;
      --canvas: #F6F8F5;
      --surface: #FFFFFF;
      --inset: #EDF2EE;
      --line: #DDE5DF;
      --ink: #13221C;
      --ink-2: #3A5046;
      --ink-3: #526A60;
      --accent: #1B6B50;
      --accent-tint: rgba(27, 107, 80, 0.10);
      --font-serif: Georgia, "Iowan Old Style", "Palatino Linotype", serif;
      --font-sans: system-ui, -apple-system, "Segoe UI", sans-serif;
    }
    @media (prefers-color-scheme: dark) {
      :root:not([data-theme="light"]) {
        color-scheme: dark;
        --canvas: #0F1714;
        --surface: #15201B;
        --inset: #0C1310;
        --line: #25372F;
        --ink: #EDF2EF;
        --ink-2: #B2C5BC;
        --ink-3: #8EA69B;
        --accent: #4EC498;
        --accent-tint: rgba(78, 196, 152, 0.14);
      }
    }
    :root[data-theme="dark"] {
      color-scheme: dark;
      --canvas: #0F1714;
      --surface: #15201B;
      --inset: #0C1310;
      --line: #25372F;
      --ink: #EDF2EF;
      --ink-2: #B2C5BC;
      --ink-3: #8EA69B;
      --accent: #4EC498;
      --accent-tint: rgba(78, 196, 152, 0.14);
    }
    * { box-sizing: border-box; }
    body {
      margin: 0;
      background: var(--canvas);
      color: var(--ink);
      font-family: var(--font-sans);
      font-size: 15px;
      line-height: 1.6;
      -webkit-font-smoothing: antialiased;
    }
    main {
      max-width: 720px;
      margin: 0 auto;
      padding: 40px 20px 64px;
    }
    .page-header {
      border-bottom: 1px solid var(--line);
      padding-bottom: 20px;
      margin-bottom: 28px;
    }
    h1 {
      margin: 0;
      font-family: var(--font-serif);
      font-size: 32px;
      line-height: 1.2;
      letter-spacing: -0.02em;
    }
    .byline {
      margin: 8px 0 0;
      color: var(--ink-2);
      font-size: 15px;
    }
    .case-study {
      background: var(--surface);
      border: 1px solid var(--line);
      border-radius: 12px;
      padding: 22px 24px;
      margin-bottom: 20px;
      overflow-wrap: anywhere;
    }
    .case-header {
      display: flex;
      flex-wrap: wrap;
      align-items: baseline;
      justify-content: space-between;
      gap: 8px 16px;
      margin-bottom: 12px;
    }
    h2 {
      margin: 0;
      font-family: var(--font-serif);
      font-size: 20px;
      line-height: 1.3;
      letter-spacing: -0.015em;
    }
    .meta {
      display: flex;
      flex-wrap: wrap;
      align-items: center;
      gap: 8px;
      font-size: 13px;
    }
    .badge {
      display: inline-block;
      padding: 2px 8px;
      border-radius: 6px;
      background: var(--accent-tint);
      color: var(--accent);
      font-weight: 600;
    }
    .date {
      color: var(--ink-3);
      font-variant-numeric: tabular-nums;
    }
    .prose {
      max-width: 65ch;
      color: var(--ink-2);
    }
    .prose p {
      margin: 0 0 10px;
    }
    .prose p:last-child {
      margin-bottom: 0;
    }
    .prose strong {
      color: var(--ink);
    }
    .skills {
      display: flex;
      flex-wrap: wrap;
      gap: 6px;
      list-style: none;
      padding: 0;
      margin: 14px 0 0;
    }
    .skills li {
      font-size: 13px;
      color: var(--ink-2);
      background: var(--inset);
      border: 1px solid var(--line);
      border-radius: 999px;
      padding: 2px 10px;
    }
    .evidence {
      margin: 14px 0 0;
      font-size: 13px;
    }
    .evidence a {
      color: var(--accent);
      font-weight: 600;
      text-underline-offset: 2px;
    }
    .evidence a:focus-visible {
      outline: 2px solid var(--accent);
      outline-offset: 2px;
      border-radius: 3px;
    }
    .empty {
      color: var(--ink-3);
    }
    @media print {
      :root, :root[data-theme="dark"] {
        color-scheme: light;
        --canvas: #FFFFFF;
        --surface: #FFFFFF;
        --inset: #EDF2EE;
        --line: #DDE5DF;
        --ink: #13221C;
        --ink-2: #3A5046;
        --ink-3: #526A60;
        --accent: #1B6B50;
        --accent-tint: rgba(27, 107, 80, 0.10);
      }
      .case-study { break-inside: avoid; }
    }
  </style>
</head>
<body>
  <main>
    <header class="page-header">
      <h1>${escapeHtml(title)}</h1>${authorHtml}
    </header>
${cardsHtml}
  </main>
</body>
</html>
`;
}
