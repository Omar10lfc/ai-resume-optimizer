export const SITE_URL = "https://canto-app.pages.dev";

export const POLAR_CHECKOUT_URL =
  "https://buy.polar.sh/polar_cl_9NlxZJ24hglWKsOSPYBEMREliHrTzPNmFPxvo07tbto";

export const SUPPORT_EMAIL = "cantoapp.support@gmail.com";
export const PRIMARY_CTA_LABEL = "Get Canto for $10";
export const FOUNDING_PRICE = "$10";
export const STANDARD_PRICE = "$15";

export type BulletKind = "refined" | "vault";

export interface SampleBullet {
  id: string;
  kind: BulletKind;
  text: string;
  originLabel: string;
  originText: string;
  whyClearer: string;
  talkingPoint: string;
  reflection: string;
  linkBack: string;
}

export const SAMPLE_CANDIDATE = {
  name: "Nadia Haddad",
  role: "Senior Backend Engineer",
  company: "Northline Freight",
  summaryLine: "Sample Authorship Sheet for a dispatch API application",
};

export const SAMPLE_BULLETS: readonly SampleBullet[] = [
  {
    id: "latency",
    kind: "refined",
    text: "Cut dispatch webhook p95 latency from 420ms to 165ms by adding composite PostgreSQL indexes and Redis response caching.",
    originLabel: "Original draft line",
    originText: "Improved backend API speed by optimizing database queries and adding caching.",
    whyClearer:
      "Replaced a vague phrasing with your exact service, baseline latency, final latency, and concrete tools from your draft.",
    talkingPoint:
      "Peak shipping windows pushed our dispatch webhook past 420ms. I traced the slow join in PostgreSQL, added a composite index, cached hot lookups in Redis, and brought p95 down to 165ms.",
    reflection:
      "Next time I would record query-plan regressions in CI so slow joins fail before release.",
    linkBack:
      "That connects to your team focus on predictable delivery during peak freight hours.",
  },
  {
    id: "vault-retries",
    kind: "vault",
    text: "Added idempotent webhook retries with dead-letter alerts across 14 carrier integrations, ending duplicate shipment notices.",
    originLabel: "Proof Vault story (Failure lens)",
    originText:
      "During a winter carrier outage, retried webhooks sent duplicate updates to freight brokers. I added per-event idempotency keys, exponential backoff, and dead-letter Slack alerts across 14 carriers.",
    whyClearer:
      "Pulled verified incident evidence you saved in your Vault to close the reliability gap listed in the posting.",
    talkingPoint:
      "A carrier outage caused duplicate broker notices, so I built event-level idempotency keys and dead-letter alerts across all 14 integrations. Support stopped fielding repeat-status tickets the same week.",
    reflection:
      "I should have shipped replay tooling alongside the dead-letter queue on day one.",
    linkBack:
      "That fits a team that owns production bugs through to the root cause.",
  },
  {
    id: "migrations",
    kind: "refined",
    text: "Moved 9 nightly billing scripts onto one monitored Python worker queue with zero dropped invoices during cutover.",
    originLabel: "Original draft line",
    originText: "Responsible for maintaining nightly cron scripts and moving them to a worker setup.",
    whyClearer:
      "Swapped passive ownership language for a direct verb and surfaced the exact script count and cutover outcome you already stated.",
    talkingPoint:
      "Nine cron jobs failed quietly whenever a host restarted. Consolidating them into one Python worker queue gave us retries, clear logs, and a clean cutover with zero dropped invoices.",
    reflection:
      "Running both pipelines in shadow mode for a full billing cycle caught one timezone bug early.",
    linkBack:
      "That matches your priority on reliable billing automation without adding team toil.",
  },
  {
    id: "vault-review",
    kind: "vault",
    text: "Resolved a schema split disagreement between analytics and API leads by piloting a read replica view before full migration.",
    originLabel: "Proof Vault story (Leadership lens)",
    originText:
      "Analytics wanted flattened billing tables while backend needed normalized writes. We tested a read-only view against production load for one sprint, proving both teams could keep speed without duplicating writes.",
    whyClearer:
      "Brought forward cross-team judgment from your Vault that rarely fits on a one-page resume draft.",
    talkingPoint:
      "I proposed a one-sprint read-view pilot so both teams could test real query times without slowing writes or delaying analytics.",
    reflection:
      "Sharing query benchmarks before the design meeting would have saved two debate rounds.",
    linkBack:
      "That aligns with working openly across engineering and operations teams.",
  },
];

export const WORKFLOW_STAGES = [
  {
    title: "Clip and check fit",
    body: "Open the Chrome side panel beside any LinkedIn, Indeed, Greenhouse, Lever, Workday, or Ashby posting. Canto captures visible text on click only and compares it against your baseline resume.",
  },
  {
    title: "Confirm what is true",
    body: "Every missing requirement becomes a clear chip. Edit notes, attach real stories from your Proof Vault, and reject any tool you have not actually used so nothing invented reaches your page.",
  },
  {
    title: "Export and prepare for interviews",
    body: "Download print-ready PDF, DOCX, and LaTeX files alongside an Authorship Sheet, spoken talking points, and R-STAR-L behavioral stories tied to your own notes and the company values you paste.",
  },
] as const;

export const INCLUDED_FEATURES = [
  "Chrome side panel and web workspace",
  "Truth-checked resume, cover letter, and fit breakdown",
  "Interactive Authorship Sheet on every tailored bullet",
  "Behavioral Proof Vault with 8-prompt story builder",
  "R-STAR-L Interview Pocket Card with company values",
  "Print-ready PDF, DOCX, and LaTeX exports",
  "2 free trial runs with your own API key before buying",
  "All future v2 updates with no recurring fees",
] as const;

export const FAQ_ITEMS = [
  {
    id: "pricing",
    question: "Why is Canto a one-time payment instead of a subscription?",
    answer:
      "Job searches come in bursts, and paying $20 to $39 every month while you look for work adds up fast. Because you bring your own model API key (or run a local model), Canto has zero ongoing token costs per customer, so a single $10 Founding license ($15 standard after launch) works long term.",
  },
  {
    id: "byok",
    question: "Which API keys work, and do I have to pay for one?",
    answer:
      "Pick Groq or Gemini (both offer free keys), OpenAI, Anthropic, or OpenRouter directly in Settings, or run local models through Ollama or LM Studio with no API key on a local backend.",
  },
  {
    id: "privacy",
    question: "Where do my resume, Vault stories, and API key live?",
    answer:
      "In your browser or local backend storage, never in a tracking database. The Canto workspace and Chrome extension have no analytics, no ads, and no background scraping (this public website uses cookieless Cloudflare Web Analytics for aggregate page views only). Your resume is only sent to the backend URL and model provider you configure when you start a run.",
  },
  {
    id: "trial",
    question: "Can I test Canto on my own resume before paying?",
    answer:
      "Yes. Clipping jobs, saving chapters in Journey, and building your Proof Vault are free, and every new user gets 2 full tailored runs with their own API key so you can inspect the output quality first.",
  },
  {
    id: "refunds",
    question: "What is your refund policy?",
    answer:
      "If Canto does not help your job search, email cantoapp.support@gmail.com within 14 days of purchase for a full refund through Polar. Include the checkout email or Polar order ID so we can locate your order quickly.",
  },
] as const;
