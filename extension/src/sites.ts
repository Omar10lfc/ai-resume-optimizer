/**
 * Site-specific selectors and DOM extraction rules for popular job boards.
 */

export interface ScrapedJob {
  title: string;
  company: string;
  location?: string;
  description: string;
  url: string;
  source: string;
}

export interface SiteRule {
  name: string;
  matches: (url: string) => boolean;
  extract: () => ScrapedJob | null;
}

function cleanText(text: string | null | undefined): string {
  if (!text) return "";
  return text
    .replace(/\r\n/g, "\n")
    .replace(/\t/g, " ")
    .replace(/[ \u00a0]+/g, " ")
    .replace(/\n\s*\n\s*\n+/g, "\n\n")
    .trim();
}

const KNOWN_BOARD_HOSTS = [
  "linkedin.com",
  "indeed.com",
  "greenhouse.io",
  "lever.co",
  "workday.com",
  "myworkdayjobs.com",
  "ashbyhq.com",
] as const;

const TITLE_SPLIT_RE = /\s+[-|–@]\s+/;

function parseUrl(url: string): URL | null {
  try {
    return new URL(url);
  } catch {
    return null;
  }
}

function isHost(hostname: string, domain: string): boolean {
  const host = hostname.toLowerCase();
  return host === domain || host.endsWith(`.${domain}`);
}

function hostMatches(url: string, domain: string): boolean {
  const parsed = parseUrl(url);
  return parsed !== null && isHost(parsed.hostname, domain);
}

function isKnownBoardHost(url: string): boolean {
  const parsed = parseUrl(url);
  if (!parsed) return false;
  return KNOWN_BOARD_HOSTS.some((board) => isHost(parsed.hostname, board));
}

function splitTitleParts(): string[] {
  return document.title.split(TITLE_SPLIT_RE).map(cleanText).filter(Boolean);
}

const DROP_TAGS = new Set(["SCRIPT", "STYLE", "NOSCRIPT", "SVG", "TEMPLATE"]);
const BLOCK_TAGS = new Set([
  "P", "DIV", "LI", "UL", "OL", "H1", "H2", "H3", "H4", "H5", "H6",
  "SECTION", "ARTICLE", "HEADER", "FOOTER", "TR", "BLOCKQUOTE", "PRE", "DD", "DT",
]);
const CSS_COMMENT_RE = /\/\*[\s\S]*?\*\//g;
const HIDDEN_INLINE_STYLE_RE =
  /(?:^|;)\s*(?:display\s*:\s*none|visibility\s*:\s*(?:hidden|collapse)|opacity\s*:\s*0(?![.\d]*[1-9])|font-size\s*:\s*(?:0(?:\.0+)?(?:px|pt|em|rem|%)?|(?:0?\.\d+|1(?:\.0+)?)(?:px|pt))(?![\d.])|color\s*:\s*(?:transparent|rgba\(\s*\d+\s*,\s*\d+\s*,\s*\d+\s*,\s*0(?:\.0+)?\s*\))|clip\s*:\s*rect\(\s*0|clip-path\s*:\s*inset\(\s*100%|(?:(?:margin-)?(?:left|top)|text-indent)\s*:\s*-\d{4,}px)/i;
const COLLAPSED_BOX_RE =
  /\b(?:max-)?(?:height|width)\s*:\s*0(?:\.0+)?(?:px|em|rem|%|pt)?(?![\d.])/i;
const TINY_HEIGHT_RE =
  /\b(?:max-)?height\s*:\s*(?:0(?:\.\d+)?|1(?:\.0+)?)(?:px|pt)(?![\d.])/i;
const TINY_WIDTH_RE =
  /\b(?:max-)?width\s*:\s*(?:0(?:\.\d+)?|1(?:\.0+)?)(?:px|pt)(?![\d.])/i;
const CLIPPED_RE = /\boverflow(?:-[xy])?\s*:\s*(?:hidden|clip)\b/i;
const ZERO_LENGTH_RE = /^0(?:\.0+)?(?:px|em|rem|%|pt)?$/i;
const TINY_LENGTH_RE = /^(?:0(?:\.\d+)?|1(?:\.0+)?)(?:px|pt)$/i;
const TRANSPARENT_COLOR_RE =
  /^(?:transparent|rgba\(\s*\d+\s*,\s*\d+\s*,\s*\d+\s*,\s*0(?:\.0+)?\s*\))$/i;

function isHiddenByInlineStyle(style: string | null | undefined): boolean {
  if (!style) return false;
  const cleaned = style.replace(CSS_COMMENT_RE, "");
  if (HIDDEN_INLINE_STYLE_RE.test(cleaned)) return true;
  if (
    (COLLAPSED_BOX_RE.test(cleaned) || (TINY_HEIGHT_RE.test(cleaned) && TINY_WIDTH_RE.test(cleaned))) &&
    CLIPPED_RE.test(cleaned)
  ) {
    return true;
  }
  return false;
}

function isHiddenByComputedStyle(elem: Element): boolean {
  if (typeof window === "undefined" || typeof window.getComputedStyle !== "function") {
    return false;
  }
  let cs: CSSStyleDeclaration;
  try {
    cs = window.getComputedStyle(elem);
  } catch {
    return false;
  }
  if (!cs) return false;
  const display = (cs.display || "").trim().toLowerCase();
  if (display === "none") return true;
  const visibility = (cs.visibility || "").trim().toLowerCase();
  if (visibility === "hidden" || visibility === "collapse") return true;
  const opacity = (cs.opacity || "").trim();
  if (opacity !== "" && Number(opacity) === 0) return true;
  const fontSize = (cs.fontSize || "").trim();
  if (ZERO_LENGTH_RE.test(fontSize) || TINY_LENGTH_RE.test(fontSize)) return true;
  const color = (cs.color || "").trim();
  if (TRANSPARENT_COLOR_RE.test(color)) return true;
  const clip = (cs.clip || "").trim().toLowerCase();
  if (/^rect\(\s*0/.test(clip)) return true;
  const clipPath = (cs.clipPath || "").trim().toLowerCase();
  if (/^inset\(\s*100%/.test(clipPath)) return true;
  const overflow = [cs.overflow, cs.overflowX, cs.overflowY].some((v) =>
    /^(?:hidden|clip)$/i.test((v || "").trim()),
  );
  if (overflow) {
    const h = (cs.height || "").trim();
    const w = (cs.width || "").trim();
    if (ZERO_LENGTH_RE.test(h) || ZERO_LENGTH_RE.test(w)) return true;
    if (TINY_LENGTH_RE.test(h) && TINY_LENGTH_RE.test(w)) return true;
  }
  return false;
}

export function isHiddenElement(elem: Element): boolean {
  const tag = (elem.tagName || "").toUpperCase();
  if (tag && DROP_TAGS.has(tag)) return true;
  if ((elem as { hidden?: unknown }).hidden === true) return true;
  const hiddenAttr = elem.getAttribute?.("hidden");
  if (hiddenAttr !== null && hiddenAttr !== undefined && hiddenAttr.toLowerCase() !== "false") {
    return true;
  }
  const ariaHidden = elem.getAttribute?.("aria-hidden");
  if (ariaHidden && ariaHidden.trim().toLowerCase() === "true") return true;
  if (isHiddenByInlineStyle(elem.getAttribute?.("style"))) return true;
  if (isHiddenByComputedStyle(elem)) return true;
  return false;
}

/** Extract visible text from an element while skipping hidden/non-content nodes. */
export function extractVisibleText(elem: Element | null): string {
  if (!elem || isHiddenElement(elem)) return "";
  const children = (elem as { childNodes?: ArrayLike<Node> }).childNodes;
  if (!children) {
    return elem.textContent ?? "";
  }
  let out = "";
  for (let i = 0; i < children.length; i += 1) {
    const child = children[i] as {
      nodeType?: number;
      nodeValue?: string | null;
      textContent?: string | null;
      tagName?: string;
      childNodes?: ArrayLike<Node>;
    };
    if (!child) continue;
    if (child.nodeType === 8) continue;
    if (child.nodeType === 3 || (!child.tagName && !child.childNodes)) {
      out += child.nodeValue ?? child.textContent ?? "";
      continue;
    }
    const childEl = child as unknown as Element;
    if (isHiddenElement(childEl)) continue;
    const tag = (child.tagName || "").toUpperCase();
    if (tag === "BR") {
      out += "\n";
      continue;
    }
    const inner = extractVisibleText(childEl);
    if (!inner) continue;
    if (BLOCK_TAGS.has(tag)) {
      out += `\n${inner}\n`;
    } else {
      out += inner;
    }
  }
  return out;
}

function visibleText(elem: Element | null): string {
  return cleanText(extractVisibleText(elem));
}

function extractDescription(elem: Element | null): string | null {
  // Strip LinkedIn upsell / promotional footers before treating empty text as missing.
  const description = cleanText(extractVisibleText(elem))
    .replace(/Job search faster with Premium[\s\S]*/i, "")
    .replace(/Access company insights like strategic priorities[\s\S]*/i, "")
    .trim();
  return description || null;
}

export const SITE_RULES: SiteRule[] = [
  // 1. LinkedIn
  {
    name: "LinkedIn",
    matches: (url) => {
      const parsed = parseUrl(url);
      return Boolean(
        parsed && isHost(parsed.hostname, "linkedin.com") && /^\/jobs(?:\/|$)/i.test(parsed.pathname),
      );
    },
    extract: () => {
      const titleElem =
        document.querySelector(".job-details-jobs-unified-top-card__job-title") ||
        document.querySelector("h1.t-24") ||
        document.querySelector(".jobs-unified-top-card__job-title") ||
        document.querySelector("h1");

      const companyElem =
        document.querySelector(".job-details-jobs-unified-top-card__company-name") ||
        document.querySelector(".jobs-unified-top-card__company-name") ||
        document.querySelector(".artdeco-entity-lockup__subtitle");

      const descElem =
        document.querySelector(".jobs-description__content") ||
        document.querySelector("#job-details") ||
        document.querySelector(".jobs-box__html-content") ||
        document.querySelector(".jobs-description");

      const locationElem =
        document.querySelector(".job-details-jobs-unified-top-card__bullet") ||
        document.querySelector(".jobs-unified-top-card__bullet");

      const description = extractDescription(descElem);
      if (!description) return null;

      return {
        title: visibleText(titleElem) || "Target Role",
        company: visibleText(companyElem) || "Hiring Company",
        location: visibleText(locationElem),
        description,
        url: window.location.href,
        source: "LinkedIn",
      };
    },
  },

  // 2. Greenhouse
  {
    name: "Greenhouse",
    matches: (url) => hostMatches(url, "greenhouse.io"),
    extract: () => {
      const titleElem =
        document.querySelector("h1.app-title") ||
        document.querySelector(".job-name") ||
        document.querySelector("h1");

      const companyElem =
        document.querySelector(".company-name") ||
        document.querySelector(".sub-header");

      const descElem =
        document.querySelector("#content") ||
        document.querySelector(".body") ||
        document.querySelector("#app-body");

      const description = extractDescription(descElem);
      if (!description) return null;

      return {
        title: visibleText(titleElem) || "Target Role",
        company: visibleText(companyElem) || "Company",
        description,
        url: window.location.href,
        source: "Greenhouse",
      };
    },
  },

  // 3. Lever
  {
    name: "Lever",
    matches: (url) => hostMatches(url, "jobs.lever.co"),
    extract: () => {
      const titleElem =
        document.querySelector(".posting-headline h2") ||
        document.querySelector("h2");

      const companyElem = document.querySelector(".main-header-logo img");

      const descElem =
        document.querySelector(".posting-page") ||
        document.querySelector(".section-page") ||
        document.querySelector(".content");

      const description = extractDescription(descElem);
      if (!description) return null;

      return {
        title: visibleText(titleElem) || "Target Role",
        company: cleanText(companyElem?.getAttribute("alt")) || "Company",
        description,
        url: window.location.href,
        source: "Lever",
      };
    },
  },

  // 4. Indeed
  {
    name: "Indeed",
    matches: (url) => {
      const parsed = parseUrl(url);
      if (!parsed || !isHost(parsed.hostname, "indeed.com")) return false;
      return (
        /^\/(?:m\/)?(?:viewjob|jobs|rc\/clk|cmp\/[^/]+\/jobs)(?:\/|$)/i.test(parsed.pathname) ||
        parsed.searchParams.has("jk")
      );
    },
    extract: () => {
      const titleElem =
        document.querySelector("h1.jobsearch-JobInfoHeader-title") ||
        document.querySelector("h1");

      const companyElem =
        document.querySelector('[data-testid="inlineHeader-companyName"]') ||
        document.querySelector(".jobsearch-CompanyInfoContainer");

      const descElem =
        document.querySelector("#jobDescriptionText") ||
        document.querySelector(".jobsearch-jobDescriptionText");

      const description = extractDescription(descElem);
      if (!description) return null;

      return {
        title: visibleText(titleElem) || "Target Role",
        company: visibleText(companyElem) || "Company",
        description,
        url: window.location.href,
        source: "Indeed",
      };
    },
  },

  // 5. Workday
  {
    name: "Workday",
    matches: (url) => {
      const parsed = parseUrl(url);
      if (!parsed) return false;
      return (
        isHost(parsed.hostname, "myworkdayjobs.com") ||
        (isHost(parsed.hostname, "workday.com") && /\/jobs?(?:\/|$)/i.test(parsed.pathname))
      );
    },
    extract: () => {
      const titleElem =
        document.querySelector('[data-automation-id="jobPostingHeader"]') ||
        document.querySelector("h1");

      const descElem =
        document.querySelector('[data-automation-id="jobPostingDescription"]') ||
        document.querySelector(".GWTCKEditor-Disabled");

      const description = extractDescription(descElem);
      if (!description) return null;

      const titleParts = splitTitleParts();
      const host = parseUrl(window.location.href)?.hostname.toLowerCase() ?? "";
      const rawTenant = host.endsWith(".myworkdayjobs.com") ? host.split(".")[0] : "";
      const tenant = /^wd\d+$/i.test(rawTenant) ? "" : rawTenant;
      const company = (titleParts.length > 1 ? titleParts[0] : tenant || titleParts[0]) || "Company";

      return {
        title: visibleText(titleElem) || "Target Role",
        company,
        description,
        url: window.location.href,
        source: "Workday",
      };
    },
  },

  // 6. Ashby
  {
    name: "Ashby",
    matches: (url) => hostMatches(url, "ashbyhq.com"),
    extract: () => {
      const titleElem = document.querySelector("h1");
      const descElem =
        document.querySelector("div._description_") ||
        document.querySelector("div[class*='description']");

      const description = extractDescription(descElem);
      if (!description) return null;

      const titleParts = splitTitleParts();
      const company = (titleParts.length > 1 ? titleParts.at(-1) : "") || "Company";

      return {
        title: visibleText(titleElem) || "Target Role",
        company,
        description,
        url: window.location.href,
        source: "Ashby",
      };
    },
  },
];

/**
 * Fallback heuristic extractor when no specific site rule matches.
 * Looks for common container IDs/classes or the largest meaningful text block.
 */
export function extractGenericJob(): ScrapedJob | null {
  const candidates = [
    document.querySelector("article"),
    document.querySelector("[class*='job-description']"),
    document.querySelector("[id*='job-description']"),
    document.querySelector("[class*='description']"),
    document.querySelector("main"),
  ];

  for (const candidate of candidates) {
    if (candidate) {
      const text = extractDescription(candidate);
      // Meaningful job description threshold (at least 300 characters)
      if (text && text.length > 300) {
        const titleElem = document.querySelector("h1") || document.querySelector("h2");
        return {
          title: visibleText(titleElem) || cleanText(document.title),
          company: splitTitleParts()[0] || "Hiring Company",
          description: text,
          url: window.location.href,
          source: "Generic Web Scraper",
        };
      }
    }
  }

  return null;
}

/**
 * Main scraping entrypoint.
 */
export function scrapeCurrentPage(): ScrapedJob | null {
  const currentUrl = window.location.href;
  let matchedRule = false;
  for (const rule of SITE_RULES) {
    if (rule.matches(currentUrl)) {
      matchedRule = true;
      const job = rule.extract();
      if (job) return job;
    }
  }
  if (!matchedRule && isKnownBoardHost(currentUrl)) {
    return null;
  }
  return extractGenericJob();
}

