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

function extractDescription(elem: Element | null): string | null {
  // Strip LinkedIn upsell / promotional footers before treating empty text as missing.
  const description = cleanText(elem?.textContent)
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
        title: cleanText(titleElem?.textContent) || "Target Role",
        company: cleanText(companyElem?.textContent) || "Hiring Company",
        location: cleanText(locationElem?.textContent),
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
        title: cleanText(titleElem?.textContent) || "Target Role",
        company: cleanText(companyElem?.textContent) || "Company",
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
        title: cleanText(titleElem?.textContent) || "Target Role",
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
        title: cleanText(titleElem?.textContent) || "Target Role",
        company: cleanText(companyElem?.textContent) || "Company",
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
        title: cleanText(titleElem?.textContent) || "Target Role",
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
        title: cleanText(titleElem?.textContent) || "Target Role",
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
          title: cleanText(titleElem?.textContent) || cleanText(document.title),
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

