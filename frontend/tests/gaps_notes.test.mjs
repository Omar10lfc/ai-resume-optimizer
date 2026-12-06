import test from "node:test";
import assert from "node:assert/strict";
import fs from "node:fs";
import path from "node:path";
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

  const fallback = parseGapSkills("Missing Skills:\n- Custom topic\n- custom topic\n");
  assert.deepEqual(
    fallback.map((item) => [item.label, item.group]),
    [["Custom topic", "general"]],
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
