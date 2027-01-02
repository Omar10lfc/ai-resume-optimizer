import test from "node:test";
import assert from "node:assert/strict";
import path from "node:path";
import React from "react";
import { renderToStaticMarkup } from "react-dom/server";
import { createServer } from "vite";

import {
  buildReviewPacket,
  buildReviewPacketFilename,
  computePresetDateBounds,
  insightsRangeToPacketPreset,
} from "../src/lib/reviewPacket.ts";
import { scanProseHygiene } from "../src/lib/proseHygiene.ts";

const SAMPLE_ITEMS = [
  {
    id: 1,
    title: "Shipped batched webhook retries",
    story: "Cut retry queue lag by 62% during peak traffic.",
    skills: ["Python", "Redis"],
    story_lens: "brag",
    happened_at: 1767225600,
    project_tag: "Platform Core",
    evidence_url: "https://github.com/org/repo/pull/42",
    created_at: 1767225600,
    updated_at: 1767225600,
  },
  {
    id: 2,
    title: "Mentored two interns through onboarding",
    story: "Paired weekly on code reviews and design docs.",
    skills: ["Mentoring"],
    story_lens: "leadership",
    happened_at: 1772323200,
    project_tag: "Team Growth",
    evidence_url: "javascript:alert(1)",
    created_at: 1772323200,
    updated_at: 1772323200,
  },
  {
    id: 3,
    title: "Resolved staging DNS outage",
    story: "Added health checks after an expired TTL slowed deploys by 15 min.",
    skills: ["DNS"],
    story_lens: "failure",
    happened_at: 1775001600,
    project_tag: "Platform Core",
    evidence_url: "https://example.com/a](https://evil.invalid)",
    created_at: 1775001600,
    updated_at: 1775001600,
  },
];

test("buildReviewPacket compiles all 3 modes, filters dates/tags, flags zero-metric honesty, and sanitizes URLs", () => {
  const sr = buildReviewPacket(SAMPLE_ITEMS, { mode: "self_review", authorName: "Maya Lin" });
  assert.equal(sr.entry_count, 3);
  assert.ok(sr.markdown.includes("Performance Self-Review"));
  assert.ok(sr.markdown.includes("Maya Lin"));
  assert.ok(sr.markdown.includes("https://github.com/org/repo/pull/42"));
  assert.equal(sr.markdown.includes("javascript:alert(1)"), false);
  assert.equal(sr.markdown.includes("evil.invalid"), false);
  assert.deepEqual(sr.zero_metric_titles, ["Mentored two interns through onboarding"]);
  assert.deepEqual(scanProseHygiene(sr.markdown), []);
  assert.equal(sr.markdown.includes("\u2014"), false);
  assert.equal(sr.markdown.includes(" \u2013 "), false);

  const promo = buildReviewPacket(SAMPLE_ITEMS, { mode: "promotion_packet" });
  assert.ok(promo.markdown.indexOf("Leadership & Cross-Team Scope") < promo.markdown.indexOf("Key Impact & Delivery"));
  assert.ok(promo.markdown.includes("Reliability & Lessons Learned"));
  assert.deepEqual(scanProseHygiene(promo.markdown), []);

  const filtered = buildReviewPacket(SAMPLE_ITEMS, {
    mode: "quarterly_summary",
    dateFrom: 1767225600,
    dateTo: 1772400000,
    projectTags: ["platform core"],
  });
  assert.equal(filtered.entry_count, 1);
  assert.ok(filtered.markdown.includes("Shipped batched webhook retries"));
  assert.equal(filtered.markdown.includes("Mentored two interns"), false);

  const empty = buildReviewPacket(SAMPLE_ITEMS, {
    mode: "self_review",
    dateFrom: 1893456000,
    dateTo: 1900000000,
  });
  assert.equal(empty.entry_count, 0);
  assert.equal(empty.markdown, "");

  assert.equal(insightsRangeToPacketPreset("90d"), "3m");
  assert.equal(insightsRangeToPacketPreset("6m"), "6m");
  assert.equal(insightsRangeToPacketPreset("1y"), "12m");
  assert.equal(insightsRangeToPacketPreset("all"), "all");
  assert.equal(buildReviewPacketFilename("Maya Lin", "self_review", "docx"), "Maya-Lin-Review-Packet.docx");
  assert.equal(buildReviewPacketFilename("Maya Lin", "promotion_packet", "md"), "Maya-Lin-Promotion-Packet.md");
  const bounds = computePresetDateBounds("3m", 1775001600);
  assert.ok(bounds.dateFrom !== null && bounds.dateTo !== null && bounds.dateFrom < bounds.dateTo);
});

test("SSR contracts for ReviewPacketModal and VaultView trigger button", async () => {
  const vite = await createServer({
    root: path.resolve("."),
    logLevel: "silent",
    server: { middlewareMode: true },
    appType: "custom",
  });
  try {
    const { ReviewPacketModal } = await vite.ssrLoadModule("/src/components/ReviewPacketModal.tsx");
    const { VaultView } = await vite.ssrLoadModule("/src/components/VaultView.tsx");

    const modalHtml = renderToStaticMarkup(
      React.createElement(ReviewPacketModal, {
        open: true,
        onClose() {},
        vaultItems: SAMPLE_ITEMS,
      }),
    );
    assert.ok(modalHtml.includes('role="dialog"'));
    assert.ok(modalHtml.includes("Self-Review"));
    assert.ok(modalHtml.includes("Promotion Packet"));
    assert.ok(modalHtml.includes("Quarterly Summary"));
    assert.ok(modalHtml.includes("Download .docx"));
    assert.ok(modalHtml.includes("Download .md"));
    assert.ok(modalHtml.includes("Copy Markdown"));

    const vaultHtml = renderToStaticMarkup(
      React.createElement(VaultView, {}),
    );
    assert.ok(vaultHtml.includes("Review packet"));
  } finally {
    await vite.close();
  }
});
