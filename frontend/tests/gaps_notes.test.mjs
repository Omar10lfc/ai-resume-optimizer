import test from "node:test";
import assert from "node:assert/strict";
import fs from "node:fs";
import path from "node:path";
import React from "react";
import { renderToStaticMarkup } from "react-dom/server";
import { createServer } from "vite";
import * as gapsModule from "../src/lib/gaps.ts";
import {
  parseGapSkills,
  applyLineOverrides,
  fallbackClassifyLines,
  buildReviewDecisions,
  appendConfirmedGapEvidence,
} from "../src/lib/gaps.ts";

test("parseGapSkills uses backend gap_items groups directly and falls back cleanly", () => {
  const serverItems = [
    { label: "Experience with n8n", group: "tool" },
    { label: "Distributed systems", group: "concept" },
    { label: "Client presentations", group: "general" },
  ];
  const parsed = parseGapSkills("- Experience with n8n\n- Distributed systems", serverItems);
  assert.deepEqual(
    parsed.map((item) => [item.label, item.group]),
    [
      ["Experience with n8n", "tool"],
      ["Distributed systems", "concept"],
      ["Client presentations", "general"],
    ],
  );

  const fallback = parseGapSkills("Missing Skills:\n- Custom topic\n- custom topic\n- C\n- R\n- -\n");
  assert.deepEqual(
    fallback.map((item) => [item.label, item.group]),
    [
      ["Custom topic", "general"],
      ["C", "general"],
      ["R", "general"],
    ],
  );
});

test("applyLineOverrides updates effectiveClass and truth-confirmation gate cleanly", () => {
  const backendLines = [
    {
      index: 0,
      raw: "- 2 years of AWS",
      defaultClass: "experience",
      effectiveClass: "experience",
      overridden: false,
      matchedGapTools: [],
      requiresTruthConfirmation: false,
    },
    {
      index: 1,
      raw: "- Docker",
      defaultClass: "gap",
      effectiveClass: "gap",
      overridden: false,
      matchedGapTools: ["docker"],
      requiresTruthConfirmation: false,
    },
    {
      index: 2,
      raw: "I explored MCP servers in a sandbox",
      defaultClass: "experience",
      effectiveClass: "experience",
      overridden: false,
      matchedGapTools: ["mcp"],
      requiresTruthConfirmation: true,
    },
  ];

  // Switching '- Docker' -> experience requires truth confirmation because matchedGapTools=['docker'].
  // Switching 'I explored MCP...' -> gap clears truth confirmation.
  const toggled = applyLineOverrides(backendLines, { 1: "experience", 2: "gap" });
  assert.equal(toggled[0].overridden, false);
  assert.equal(toggled[1].effectiveClass, "experience");
  assert.equal(toggled[1].overridden, true);
  assert.equal(toggled[1].requiresTruthConfirmation, true);
  assert.equal(toggled[2].effectiveClass, "gap");
  assert.equal(toggled[2].overridden, true);
  assert.equal(toggled[2].requiresTruthConfirmation, false);
});

test("fallbackClassifyLines fails closed by defaulting every line to gap", () => {
  const offline = fallbackClassifyLines("I explored MCP servers\n\n- 2 years of Docker");
  assert.equal(offline.length, 2);
  assert.deepEqual(
    offline.map((l) => [l.index, l.defaultClass, l.effectiveClass, l.requiresTruthConfirmation]),
    [
      [0, "gap", "gap", false],
      [2, "gap", "gap", false],
    ],
  );
});

test("buildReviewDecisions enforces 'I confirm this is true' gate and structures Step 2 payload", () => {
  const freeText = [
    "I explored MCP servers in a weekend sandbox",
    "- 2 years of AWS",
    "- Docker",
  ].join("\n");

  const classified = [
    {
      index: 0,
      raw: "I explored MCP servers in a weekend sandbox",
      defaultClass: "experience",
      effectiveClass: "experience",
      overridden: false,
      matchedGapTools: ["mcp"],
      requiresTruthConfirmation: true,
    },
    {
      index: 1,
      raw: "- 2 years of AWS",
      defaultClass: "experience",
      effectiveClass: "experience",
      overridden: false,
      matchedGapTools: [],
      requiresTruthConfirmation: false,
    },
    {
      index: 2,
      raw: "- Docker",
      defaultClass: "gap",
      effectiveClass: "gap",
      overridden: false,
      matchedGapTools: ["docker"],
      requiresTruthConfirmation: false,
    },
  ];

  const chips = [
    { id: "g1", label: "Kubernetes", group: "tool", note: "Used in home lab" },
    { id: "g2", label: "Terraform", group: "tool" },
  ];

  // Without checking 'I confirm this is true', MCP line is held back as gap!
  const unconfirmed = buildReviewDecisions(freeText, chips, ["n8n"], classified, {});
  assert.deepEqual(unconfirmed.decisions, {
    confirmed_evidence: ["- 2 years of AWS"],
    kept_gaps: [
      "I explored MCP servers in a weekend sandbox",
      "- Docker",
      "- Kubernetes: Used in home lab",
      "- Terraform",
    ],
    declined_gaps: ["n8n"],
  });
  assert.ok(unconfirmed.notes.includes("[gap] I explored MCP servers in a weekend sandbox"));
  assert.ok(unconfirmed.notes.includes("Do NOT feature: n8n."));

  // Once checked, MCP unlocks into confirmed_evidence cleanly.
  const confirmed = buildReviewDecisions(freeText, chips, ["n8n"], classified, { 0: true });
  assert.deepEqual(confirmed.decisions.confirmed_evidence, [
    "I explored MCP servers in a weekend sandbox",
    "- 2 years of AWS",
  ]);
  assert.deepEqual(confirmed.decisions.kept_gaps, [
    "- Docker",
    "- Kubernetes: Used in home lab",
    "- Terraform",
  ]);
  assert.ok(!confirmed.notes.includes("[gap] I explored MCP servers in a weekend sandbox"));
});

test("appendConfirmedGapEvidence routes post-run confirmations to confirmed_evidence and clears prior gap entry", () => {
  const prev = {
    confirmed_evidence: ["Built FastAPI service"],
    kept_gaps: ["- Direct experience working with MCP servers", "- Docker"],
    declined_gaps: ["Terraform"],
  };

  const updated = appendConfirmedGapEvidence(
    prev,
    "Built FastAPI service\n- Direct experience working with MCP servers\n- Docker",
    "Direct experience working with MCP servers",
    "I built an MCP server at work",
  );

  assert.deepEqual(updated.decisions, {
    confirmed_evidence: [
      "Built FastAPI service",
      "Direct experience working with MCP servers: I built an MCP server at work",
    ],
    kept_gaps: ["- Docker"],
    declined_gaps: ["Terraform"],
  });
  assert.ok(
    updated.notes.includes("[confirmed] Direct experience working with MCP servers: I built an MCP server at work"),
  );

  // Also preserves free-text raw_notes when invoked on a straight-through run (prev === null).
  const straightThrough = appendConfirmedGapEvidence(
    null,
    "Built analytics dashboards.",
    "Docker",
    "Containerized FastAPI app",
  );
  assert.deepEqual(straightThrough.decisions, {
    confirmed_evidence: ["Docker: Containerized FastAPI app"],
    kept_gaps: [],
    declined_gaps: [],
    raw_notes: "Built analytics dashboards.",
  });
});

test("frontend gaps module has no regex/vocab mirrors and UI retains truth-confirmation checkboxes", () => {
  const gapsSrc = fs.readFileSync(path.resolve("src/lib/gaps.ts"), "utf-8");
  for (const forbidden of [
    "TOOL_KEYWORDS",
    "CONCEPT_KEYWORDS",
    "GAP_TOOL_VOCAB",
    "CHIP_OPENERS",
    "ARABIC_FIRST_PERSON_RE",
    "FRENCH_FIRST_PERSON_RE",
    "EVIDENCE_FIRST_PERSON_RE",
  ]) {
    assert.equal(gapsSrc.includes(forbidden), false, `Found removed mirror symbol: ${forbidden}`);
  }

  const modalSrc = fs.readFileSync(path.resolve("src/components/HumanReviewModal.tsx"), "utf-8");
  const dashboardSrc = fs.readFileSync(path.resolve("src/components/ResultsDashboard.tsx"), "utf-8");
  assert.ok(modalSrc.includes("I confirm this is true"));
  assert.ok(dashboardSrc.includes("I confirm this is true"));
});

test("computeCombinedNotesLength tracks combined character budget and buildReviewDecisions routes selected Vault stories", () => {
  assert.equal(typeof gapsModule.computeCombinedNotesLength, "function");

  const selectedVault = [
    {
      title: "Kubernetes migration",
      story: "Migrated 6 production microservices onto EKS with zero downtime.",
    },
  ];
  const len = gapsModule.computeCombinedNotesLength(
    "  Led CI/CD rollout  ",
    ["  Built Terraform modules  ", "   "],
    selectedVault,
  );
  const expectedCombined = [
    "Led CI/CD rollout",
    "Built Terraform modules",
    "Kubernetes migration: Migrated 6 production microservices onto EKS with zero downtime.",
  ].join("\n");
  assert.equal(len, expectedCombined.length);

  const longStory = "A".repeat(3970);
  const overLen = gapsModule.computeCombinedNotesLength(
    "Short free note",
    ["Short chip note"],
    [{ title: "Long story", story: longStory }],
  );
  assert.ok(overLen > 4000, `Expected combined length > 4000, got ${overLen}`);

  const payload = buildReviewDecisions(
    "Built Python APIs",
    [{ id: "g1", label: "Kubernetes", group: "tool" }],
    [],
    [
      {
        index: 0,
        raw: "Built Python APIs",
        defaultClass: "experience",
        effectiveClass: "experience",
        overridden: false,
        matchedGapTools: [],
        requiresTruthConfirmation: false,
      },
    ],
    {},
    selectedVault,
  );
  assert.deepEqual(payload.decisions.confirmed_evidence, [
    "Built Python APIs",
    "Kubernetes migration: Migrated 6 production microservices onto EKS with zero downtime.",
  ]);
  assert.ok(
    payload.notes.includes(
      "[confirmed] Kubernetes migration: Migrated 6 production microservices onto EKS with zero downtime.",
    ),
  );
  assert.equal(payload.isDefault, false);

  const deduped = buildReviewDecisions(
    "Kubernetes migration: Migrated 6 production microservices onto EKS with zero downtime.",
    [],
    [],
    [
      {
        index: 0,
        raw: "Kubernetes migration: Migrated 6 production microservices onto EKS with zero downtime.",
        defaultClass: "experience",
        effectiveClass: "experience",
        overridden: false,
        matchedGapTools: [],
        requiresTruthConfirmation: false,
      },
    ],
    {},
    selectedVault,
  );
  assert.equal(deduped.decisions.confirmed_evidence.length, 1);

  const vaultOnly = buildReviewDecisions("", [], [], [], {}, selectedVault);
  assert.equal(vaultOnly.isDefault, false);
});

test("deriveDefaultVaultDraft ignores bare gap chips, prefills from noted chips, and falls back to confirmed lines", () => {
  assert.equal(typeof gapsModule.deriveDefaultVaultDraft, "function");

  assert.equal(
    gapsModule.deriveDefaultVaultDraft(
      [
        { label: "Docker" },
        { label: "Kubernetes", note: "   " },
      ],
      [],
    ),
    null,
  );

  const fromChips = gapsModule.deriveDefaultVaultDraft(
    [
      { label: "Bare Gap" },
      { label: "Kubernetes", note: "Deployed 4 services on EKS" },
      { label: "kubernetes", note: "Managed Helm charts" },
      { label: "Terraform", note: "Authored VPC and RDS modules" },
    ],
    ["Also automated canary rollbacks"],
  );
  assert.deepEqual(fromChips, {
    title: "Kubernetes",
    skills: ["Kubernetes", "Terraform"],
    story: [
      "Kubernetes: Deployed 4 services on EKS",
      "kubernetes: Managed Helm charts",
      "Terraform: Authored VPC and RDS modules",
      "Also automated canary rollbacks",
    ].join("\n"),
  });

  const fromLinesOnly = gapsModule.deriveDefaultVaultDraft(
    [{ label: "Docker" }],
    ["- Built a real-time FastAPI pipeline for customer alerts", "Reduced p95 latency by 35%"],
  );
  assert.deepEqual(fromLinesOnly, {
    title: "Built a real-time FastAPI pipeline for",
    skills: [],
    story: "- Built a real-time FastAPI pipeline for customer alerts\nReduced p95 latency by 35%",
  });

  const fromShortLine = gapsModule.deriveDefaultVaultDraft(
    [],
    ["* Shipped n8n sync"],
  );
  assert.deepEqual(fromShortLine, {
    title: "Shipped n8n sync",
    skills: [],
    story: "* Shipped n8n sync",
  });
});

test("resolveVaultDraftAction creates once, reuses on retry when title/story match, and recreates if edited", () => {
  assert.equal(typeof gapsModule.resolveVaultDraftAction, "function");

  assert.deepEqual(gapsModule.resolveVaultDraftAction(null, null), { action: "none" });
  assert.deepEqual(
    gapsModule.resolveVaultDraftAction({ title: "  ", story: "Valid story", skills: [] }, null),
    { action: "none" },
  );

  const initial = gapsModule.resolveVaultDraftAction(
    {
      title: "  FastAPI caching  ",
      story: "  Added Redis caching layer cutting latency 40%.  ",
      skills: ["FastAPI", "Redis", "fastapi", "  "],
    },
    null,
  );
  assert.equal(initial.action, "create");
  assert.deepEqual(initial.draft, {
    title: "FastAPI caching",
    story: "Added Redis caching layer cutting latency 40%.",
    skills: ["FastAPI", "Redis"],
  });

  const existingRef = { id: 42, key: initial.key };
  const retrySame = gapsModule.resolveVaultDraftAction(
    {
      title: "FastAPI caching",
      story: "Added Redis caching layer cutting latency 40%.",
      skills: ["FastAPI", "Redis", "Python"],
    },
    existingRef,
  );
  assert.deepEqual(retrySame, { action: "reuse", id: 42 });

  const editedTitle = gapsModule.resolveVaultDraftAction(
    {
      title: "FastAPI + Redis caching",
      story: "Added Redis caching layer cutting latency 40%.",
      skills: ["FastAPI", "Redis"],
    },
    existingRef,
  );
  assert.equal(editedTitle.action, "create");
  assert.notEqual(editedTitle.key, initial.key);

  const editedStory = gapsModule.resolveVaultDraftAction(
    {
      title: "FastAPI caching",
      story: "Added Redis caching layer cutting latency 45%.",
      skills: ["FastAPI", "Redis"],
    },
    existingRef,
  );
  assert.equal(editedStory.action, "create");
  assert.notEqual(editedStory.key, initial.key);
});

test("VaultMatchStrip renders title and full untruncated story inside each checkbox row", async () => {
  const vite = await createServer({
    root: path.resolve("."),
    server: { middlewareMode: true },
    appType: "custom",
    logLevel: "silent",
  });
  try {
    const mod = await vite.ssrLoadModule("/src/components/HumanReviewModal.tsx");
    assert.equal(
      typeof mod.VaultMatchStrip,
      "function",
      "HumanReviewModal.tsx must export VaultMatchStrip",
    );

    const longStoryA =
      "Designed and operated a multi-region Kubernetes cluster running 14 microservices across AWS EKS, reducing deployment rollback time from 45 minutes to 3 minutes while maintaining 99.98 percent uptime during quarterly traffic spikes and zero data-loss schema migrations.";
    const longStoryB =
      "Built an automated Terraform and GitHub Actions provisioning pipeline for isolated staging environments so every pull request received ephemeral Postgres and Redis instances within 90 seconds, cutting QA environment wait times across four product squads.";

    const matches = [
      {
        item: {
          id: 101,
          title: "Multi-region EKS migration",
          story: longStoryA,
          skills: ["Kubernetes", "AWS"],
          source_app_id: null,
          created_at: 1700000000,
          updated_at: 1700000000,
        },
        matched_gaps: ["Kubernetes"],
      },
      {
        item: {
          id: 102,
          title: "Ephemeral Terraform staging",
          story: longStoryB,
          skills: ["Terraform"],
          source_app_id: 4,
          created_at: 1700000100,
          updated_at: 1700000100,
        },
        matched_gaps: ["Terraform"],
      },
    ];

    const html = renderToStaticMarkup(
      React.createElement(mod.VaultMatchStrip, {
        matches,
        selectedIds: [101],
        onToggle: () => {},
      }),
    );

    const rowMatches = [...html.matchAll(/<li\b[^>]*>([\s\S]*?)<\/li>/g)];
    assert.equal(rowMatches.length, 2, `Expected 2 VaultMatchStrip list rows, got ${rowMatches.length}`);

    for (let i = 0; i < matches.length; i++) {
      const rowHtml = rowMatches[i][1];
      const labelMatch = rowHtml.match(/<label\b[^>]*>([\s\S]*?)<\/label>/);
      assert.ok(labelMatch, `Row ${i} must wrap the checkbox and story inside a <label>`);
      const labelHtml = labelMatch[1];
      assert.ok(
        /<input[^>]*type="checkbox"/.test(labelHtml),
        `Row ${i} <label> must contain <input type="checkbox">`,
      );
      assert.ok(
        labelHtml.includes(matches[i].item.title),
        `Row ${i} checkbox <label> must include full item.title`,
      );
      assert.ok(
        labelHtml.includes(matches[i].item.story),
        `Row ${i} checkbox <label> must include complete untruncated item.story`,
      );
      assert.equal(
        /(?:truncate|line-clamp-)/.test(labelHtml),
        false,
        `Row ${i} must never truncate or line-clamp Vault story text`,
      );
    }
  } finally {
    await vite.close();
  }
});

test("dedupeSkillsList trims, clamps to 120 chars, dedupes case-insensitively, and caps at 20", () => {
  assert.equal(typeof gapsModule.dedupeSkillsList, "function");
  const overlong = `  ${"K".repeat(140)}  `;
  const list = [
    "  React  ",
    "react",
    "",
    "   ",
    "TypeScript",
    overlong,
    ...Array.from({ length: 25 }, (_, i) => `Skill-${i}`),
  ];
  const result = gapsModule.dedupeSkillsList(list);
  assert.equal(result.length, 20);
  assert.equal(result[0], "React");
  assert.equal(result[1], "TypeScript");
  assert.equal(result[2].length, 120);
  assert.equal(result[result.length - 1], "Skill-16");
});

test("VaultMatchStrip disabled rows and HumanReviewModal budget & Vault gates hold in SSR", async () => {
  const vite = await createServer({
    root: path.resolve("."),
    server: { middlewareMode: true },
    appType: "custom",
    logLevel: "silent",
  });
  try {
    const mod = await vite.ssrLoadModule("/src/components/HumanReviewModal.tsx");
    const matches = [
      {
        item: {
          id: 101,
          title: "Selected API story",
          story: "Built FastAPI service handling 500 req/s.",
          skills: ["FastAPI"],
          source_app_id: null,
          created_at: 1700000000,
          updated_at: 1700000000,
        },
        matched_gaps: ["FastAPI"],
      },
      {
        item: {
          id: 102,
          title: "Overflowing Docker story",
          story: "Containerized multi-stage Python builds reducing image size by 60%.",
          skills: ["Docker"],
          source_app_id: null,
          created_at: 1700000100,
          updated_at: 1700000100,
        },
        matched_gaps: ["Docker"],
      },
    ];

    const stripHtml = renderToStaticMarkup(
      React.createElement(mod.VaultMatchStrip, {
        matches,
        selectedIds: [101],
        onToggle: () => {},
        isItemDisabled: (hit) => hit.item.id === 102,
      }),
    );
    const stripRows = [...stripHtml.matchAll(/<li\b[^>]*>([\s\S]*?)<\/li>/g)];
    assert.equal(stripRows.length, 2);
    assert.match(stripRows[0][1], /<input[^>]*type="checkbox"[^>]*checked=""/);
    assert.equal(/<input[^>]*disabled/.test(stripRows[0][1]), false);
    assert.match(stripRows[1][1], /<input[^>]*type="checkbox"[^>]*disabled=""/);
    assert.ok(stripRows[1][1].includes("Context budget full"));
    assert.ok(stripRows[1][1].includes(matches[1].item.title));
    assert.ok(stripRows[1][1].includes(matches[1].item.story));

    const overBudgetHtml = renderToStaticMarkup(
      React.createElement(mod.HumanReviewModal, {
        missingSkills: "- Kubernetes",
        userNotes: "x".repeat(120),
        setUserNotes: () => {},
        maxNotesChars: 100,
        onSubmit: () => {},
        isProcessing: false,
      }),
    );
    assert.ok(overBudgetHtml.includes("139 / 100 characters"));
    assert.match(overBudgetHtml, /role="alert"[^>]*>[\s\S]*100 character limit/);
    assert.match(
      overBudgetHtml,
      /<button[^>]*disabled=""[^>]*>[\s\S]*Craft my application/,
    );

    const bareChipHtml = renderToStaticMarkup(
      React.createElement(mod.HumanReviewModal, {
        missingSkills: "- Kubernetes",
        userNotes: "",
        setUserNotes: () => {},
        maxNotesChars: 4000,
        onSubmit: () => {},
        isProcessing: false,
      }),
    );
    assert.equal(bareChipHtml.includes("Save new story to my Vault"), false);
    assert.equal(bareChipHtml.includes("character limit. Uncheck a story"), false);
    const submitBtnMatch = bareChipHtml.match(/<button\b([^>]*)>[\s\S]*?Craft my application/);
    assert.ok(submitBtnMatch, "Submit button must render");
    assert.equal(/\bdisabled\b/.test(submitBtnMatch[1]), false);
  } finally {
    await vite.close();
  }
});

test("HumanReviewModal prevents Step 1 re-run submit deadlock and App keeps Craft mounted cleanly", () => {
  const modalSrc = fs.readFileSync(path.resolve("src/components/HumanReviewModal.tsx"), "utf-8");
  assert.ok(modalSrc.includes("resetTick"), "HumanReviewModal must track resetTick for same-label re-runs");
  assert.match(modalSrc, /classifyNotes,\s*resetTick/);
  assert.match(modalSrc, /matchVault,\s*resetTick/);

  const appSrc = fs.readFileSync(path.resolve("src/App.tsx"), "utf-8");
  assert.ok(appSrc.includes('hidden={activeSpace !== "craft"}'));
  assert.match(appSrc, /<HumanReviewModal[\s\S]*key=\{session \|\| "new"\}/);
});
