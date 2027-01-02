import test from "node:test";
import assert from "node:assert/strict";
import path from "node:path";
import React from "react";
import { renderToStaticMarkup } from "react-dom/server";
import { createServer } from "vite";

import {
  buildCaseStudyFilename,
  buildCaseStudyHtml,
  buildCaseStudyMarkdown,
  defaultConfidentialityChecks,
  escapeHtml,
  isConfidentialityComplete,
  scanConfidentialityHints,
} from "../src/lib/caseStudyExport.ts";

const XSS_ITEM = {
  id: 1,
  title: 'Caching <script>alert(1)</script> "rollout"',
  story: "Goal: Lower latency.\nOutcome: Cut p99 by 42% \u2014 saved resources 'cleanly' <img src=x onerror=alert(2)>.",
  skills: ["Redis", '<svg onload="x()">'],
  story_lens: "brag",
  happened_at: 1767225600,
  project_tag: 'Checkout "v2"',
  evidence_url: "javascript:alert(1)",
  source_app_id: null,
  created_at: 1767225600,
  updated_at: 1767225600,
};

const SAFE_ITEM = {
  id: 2,
  title: "Webhook reliability upgrade",
  story: "Moved 18 handlers to idempotent queues with zero missed events.",
  skills: ["Queues", "Postgres"],
  story_lens: "success",
  happened_at: 1767225600,
  project_tag: "Billing",
  evidence_url: "https://github.com/example/webhooks/pull/12",
  source_app_id: null,
  created_at: 1767225600,
  updated_at: 1767225600,
};

test("escapeHtml escapes dangerous HTML characters and strips NUL/control bytes", () => {
  assert.equal(
    escapeHtml(`<script attr="a" 'b'>&</script>\u0000\u0007`),
    "&lt;script attr=&quot;a&quot; &#39;b&#39;&gt;&amp;&lt;/script&gt;",
  );
});

test("buildCaseStudyHtml escapes XSS, rejects unsafe URLs, enforces CSP, and stays 100% self-contained", () => {
  const html = buildCaseStudyHtml([XSS_ITEM, SAFE_ITEM], {
    title: 'Maya <script>alert(9)</script> "Portfolio"',
    author: "Maya 'Lin'",
    theme: "auto",
    includeLinks: true,
  });

  // Zero script tags or remote assets
  assert.equal(/<script\b/i.test(html), false);
  assert.equal(/<img\b/i.test(html), false);
  assert.equal(/<svg\b/i.test(html), false);
  assert.equal(/fonts\.googleapis|fonts\.gstatic|@import/i.test(html), false);
  assert.equal(/url\(\s*['"]?https?:/i.test(html), false);

  // Strict CSP meta tag
  assert.ok(html.includes('http-equiv="Content-Security-Policy"'));
  assert.ok(html.includes("default-src 'none'"));

  // Escaped payloads appear as safe entities
  assert.ok(html.includes("&lt;script&gt;alert(1)&lt;/script&gt;"));
  assert.ok(html.includes("&lt;script&gt;alert(9)&lt;/script&gt;"));
  assert.ok(html.includes("&lt;img src=x onerror=alert(2)&gt;"));
  assert.ok(html.includes("&lt;svg onload=&quot;x()&quot;&gt;"));
  assert.ok(html.includes("Maya &#39;Lin&#39;"));

  // Unsafe URLs dropped; valid HTTPS link kept safely
  assert.equal(/href\s*=\s*["']javascript:/i.test(html), false);
  assert.ok(html.includes('href="https://github.com/example/webhooks/pull/12"'));
  assert.ok(html.includes('rel="noopener noreferrer"'));
  assert.ok(html.includes('target="_blank"'));

  // Theme tokens present
  assert.ok(html.includes("--canvas: #F6F8F5"));
  assert.ok(html.includes("--canvas: #0F1714"));
  assert.ok(html.includes("prefers-color-scheme: dark"));

  // Dash hygiene
  assert.equal(html.includes("\u2014"), false);
  assert.equal(html.includes(" \u2013 "), false);

  // includeLinks: false strips valid URLs too
  const noLinks = buildCaseStudyHtml([SAFE_ITEM], {
    title: "Portfolio",
    includeLinks: false,
  });
  assert.equal(noLinks.includes("https://github.com/example/webhooks/pull/12"), false);

  // Rejects empty userinfo https://@example.com and http://
  const badUrlHtml = buildCaseStudyHtml(
    [
      { ...SAFE_ITEM, id: 3, evidence_url: "https://@example.com" },
      { ...SAFE_ITEM, id: 4, evidence_url: "http://insecure.example/doc" },
      { ...SAFE_ITEM, id: 5, evidence_url: "data:text/html,hi" },
    ],
    { title: "Test", includeLinks: true },
  );
  assert.equal(/<a\b/i.test(badUrlHtml), false);

  // Explicit light/dark theme attribute
  assert.ok(buildCaseStudyHtml([SAFE_ITEM], { theme: "dark" }).includes('data-theme="dark"'));
  assert.ok(buildCaseStudyHtml([SAFE_ITEM], { theme: "light" }).includes('data-theme="light"'));
});

test("buildCaseStudyMarkdown formats cleanly, escapes links, and cleans dashes", () => {
  const md = buildCaseStudyMarkdown(
    [
      {
        ...SAFE_ITEM,
        project_tag: "Billing [Internal]",
        evidence_url: "https://example.com/a(1)/b",
        story: "Goal: Stop dupes.\nOutcome: Cut duplicate invoices 100% \u2014 saved ops hours.",
      },
    ],
    { title: "Selected Case Studies", author: "Maya Lin", includeLinks: true },
  );
  assert.ok(md.startsWith("# Selected Case Studies"));
  assert.ok(md.includes("By Maya Lin"));
  assert.ok(md.includes("**Goal:** Stop dupes."));
  assert.ok(md.includes("**Outcome:** Cut duplicate invoices 100%, saved ops hours."));
  assert.ok(md.includes("https://example.com/a%281%29/b"));
  assert.equal(md.includes("\u2014"), false);
  assert.equal(md.includes(" \u2013 "), false);

  const noLinksMd = buildCaseStudyMarkdown([SAFE_ITEM], { includeLinks: false });
  assert.equal(noLinksMd.includes("https://github.com/example/webhooks/pull/12"), false);
});

test("confidentiality checklist gate, risk hints, and filename sanitizer", () => {
  const checks = defaultConfidentialityChecks();
  assert.equal(isConfidentialityComplete(checks), false);
  assert.equal(isConfidentialityComplete({ ...checks, noEmployerSecrets: true }), false);
  assert.equal(
    isConfidentialityComplete({
      noEmployerSecrets: true,
      noPrivateUrls: true,
      noCustomerPii: true,
      noInternalRevenue: true,
    }),
    true,
  );

  const hints = scanConfidentialityHints(
    [
      {
        ...SAFE_ITEM,
        story: "Emailed bob@acme.com after saving $120k ARR.",
        evidence_url: "https://docs.google.com/document/d/123",
      },
    ],
    true,
  );
  assert.ok(hints.some((h) => h.kind === "email"));
  assert.ok(hints.some((h) => h.kind === "financial"));
  assert.ok(hints.some((h) => h.kind === "internal_url"));

  // Suppresses internal URL hint when includeLinks is false, catches it when true
  const noLinkHints = scanConfidentialityHints(
    [{ ...SAFE_ITEM, evidence_url: "https://internal.corp/rfc/9" }],
    false,
  );
  assert.equal(noLinkHints.some((h) => h.kind === "internal_url"), false);
  const internalHints = scanConfidentialityHints(
    [{ ...SAFE_ITEM, evidence_url: "https://internal.corp/rfc/9" }],
    true,
  );
  assert.ok(internalHints.some((h) => h.kind === "internal_url"));
  assert.ok(
    scanConfidentialityHints([{ ...SAFE_ITEM, evidence_url: "https://confluence.acme.com/x" }], true).some(
      (h) => h.kind === "internal_url",
    ),
  );
  // Secret detection never leaks the matched value
  const secretHints = scanConfidentialityHints(
    [{ ...SAFE_ITEM, story: "Rotated key sk_live_1234567890abcdef123456." }],
    false,
  );
  assert.ok(secretHints.some((h) => h.kind === "secret"));
  assert.equal(secretHints[0].message.includes("sk_live_"), false);

  // Markdown escapes raw HTML & collapses newlines in single-line headers
  const mdXss = buildCaseStudyMarkdown(
    [
      {
        ...SAFE_ITEM,
        title: "Title\n# Injected Heading <script>alert(1)</script>",
        story: "Look ![tracker](https://evil.example/p.gif) and <img src=x onerror=alert(1)>.",
      },
    ],
    { title: "Case\nStudies", includeLinks: false },
  );
  assert.equal(/^# Injected/m.test(mdXss), false);
  assert.equal(/<script\b|<img\b/i.test(mdXss), false);
  assert.equal(/!\[tracker\]/i.test(mdXss), false);

  assert.equal(buildCaseStudyFilename("Maya's Case Studies! ../etc", "html"), "mayas-case-studies-etc.html");
  assert.equal(buildCaseStudyFilename("CON", "html"), "canto-case-studies.html");
  assert.equal(buildCaseStudyFilename("", "md"), "canto-case-studies.md");
});

test("SSR contracts for CaseStudyExportModal and VaultView Export case study button", async () => {
  const vite = await createServer({
    root: path.resolve("."),
    logLevel: "silent",
    server: { middlewareMode: true },
    appType: "custom",
  });
  try {
    const { VaultView } = await vite.ssrLoadModule("/src/components/VaultView.tsx");
    const vaultHtml = renderToStaticMarkup(React.createElement(VaultView, {}));
    assert.ok(vaultHtml.includes("Export case study"));

    const { CaseStudyExportModal } = await vite.ssrLoadModule("/src/components/CaseStudyExportModal.tsx");
    const modalHtml = renderToStaticMarkup(
      React.createElement(CaseStudyExportModal, {
        open: true,
        onClose() {},
        vaultItems: [SAFE_ITEM],
      }),
    );
    assert.ok(modalHtml.includes("Export case study") || modalHtml.includes("case-study"));
    assert.ok(modalHtml.includes("Confidentiality check") || modalHtml.includes("No employer secrets"));
  } finally {
    await vite.close();
  }
});
