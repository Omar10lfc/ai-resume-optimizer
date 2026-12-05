import test from "node:test";
import assert from "node:assert/strict";
import { classifyFreeNoteLines, composeStep2Notes } from "../src/lib/gaps.ts";

test("classifyFreeNoteLines matches backend rules for noun phrases, non-English, and overrides", () => {
  const freeText = [
    "- 2 years of AWS",
    "- Déployé des API Python sur AWS",
    "خبرة سنتين في بناء تطبيقات بايثون",
    "- Docker",
    "- Experience with n8n",
    "Built RAG pipelines in Python",
  ].join("\n");

  const classified = classifyFreeNoteLines(freeText, ["Docker", "Experience with n8n"]);
  assert.deepEqual(
    classified.map((c) => c.effectiveClass),
    ["experience", "experience", "experience", "gap", "gap", "experience"],
  );

  // One-click switch: flip line 3 ('- Docker') -> experience and line 5 ('Built RAG...') -> gap
  const toggled = classifyFreeNoteLines(freeText, ["Docker", "Experience with n8n"], {
    3: "experience",
    5: "gap",
  });
  assert.equal(toggled[3].effectiveClass, "experience");
  assert.equal(toggled[3].overridden, true);
  assert.equal(toggled[5].effectiveClass, "gap");
  assert.equal(toggled[5].overridden, true);

  // Unlocking '- Docker' (a gap tool) requires truth confirmation ('I confirm this is true')
  assert.equal(toggled[3].requiresTruthConfirmation, true);
  assert.equal(toggled[0].requiresTruthConfirmation, false);

  // Without truth confirmation, composeStep2Notes holds '- Docker' back as [gap]
  const unconfirmedComposed = composeStep2Notes(
    freeText,
    [{ id: "g1", label: "Docker", group: "tool" }],
    [],
    { 3: "experience", 5: "gap" },
    {},
  );
  assert.ok(unconfirmedComposed.notes.includes("[gap] - Docker"));

  // Once 'I confirm this is true' is checked for index 3, it ships as [confirmed]
  const composed = composeStep2Notes(
    freeText,
    [{ id: "g1", label: "Docker", group: "tool" }],
    [],
    { 3: "experience", 5: "gap" },
    { 3: true },
  );
  assert.ok(composed.notes.includes("[confirmed] - Docker"));
  assert.ok(composed.notes.includes("[gap] Built RAG pipelines in Python"));
});

test("bare/1-2 word lines default to gap, full first-person sentences (EN/FR/AR) naming gap tools count as experience, and unlocking gap tools requires truth confirmation", async () => {
  const fs = await import("node:fs");
  const path = await import("node:path");
  const chipLabels = [
    "Experience with n8n (or similar workflow automation platform)",
    "Docker",
    "Direct experience working with MCP servers",
  ];
  const freeText = [
    "Docker",
    "Python",
    "Kubernetes basics",
    "خبرة بايثون",
    "API Python",
    "- 2 years",
    "- 2 years of Docker",
    "Déployé des conteneurs Docker en production",
    "خبرة سنتين في أتمتة n8n",
    "I explored MCP servers in a sandbox",
    "J'ai déployé des conteneurs Docker en production",
    "استخدمت n8n في أتمتة سير العمل بالشركة",
    "- 2 years of AWS",
    "- Déployé des API Python sur AWS",
    "خبرة سنتين في بناء واجهات البرمجة",
  ].join("\n");

  const classified = classifyFreeNoteLines(freeText, chipLabels);
  assert.deepEqual(
    classified.map((c) => c.effectiveClass),
    [
      "gap",        // Docker (bare name)
      "gap",        // Python (1 word)
      "gap",        // Kubernetes basics (2 words)
      "gap",        // خبرة بايثون (2 Arabic words)
      "gap",        // API Python (2 French words)
      "gap",        // - 2 years (2 words)
      "gap",        // - 2 years of Docker (non-first-person naming gap tool Docker)
      "gap",        // Déployé des conteneurs Docker... (non-first-person French naming Docker)
      "gap",        // خبرة سنتين في أتمتة n8n (non-first-person Arabic naming n8n)
      "experience", // I explored MCP servers in a sandbox (EN first-person sentence naming MCP)
      "experience", // J'ai déployé des conteneurs Docker en production (FR first-person naming Docker)
      "experience", // استخدمت n8n في أتمتة سير العمل بالشركة (AR first-person naming n8n)
      "experience", // - 2 years of AWS (noun phrase, AWS not in gap list)
      "experience", // - Déployé des API Python sur AWS (French, AWS not in gap list)
      "experience", // خبرة سنتين في بناء واجهات البرمجة (Arabic, not in gap list)
    ],
  );

  // First-person sentences unlocking gap tools (indices 9, 10, 11) require 'I confirm this is true'
  for (const idx of [9, 10, 11]) {
    assert.equal(classified[idx].requiresTruthConfirmation, true);
  }
  // Non-gap-tool experience lines (indices 12, 13, 14) do NOT require gap-tool confirmation
  for (const idx of [12, 13, 14]) {
    assert.equal(classified[idx].requiresTruthConfirmation, false);
  }

  // Without checking 'I confirm this is true', gap-unlocking lines are held back as [gap]
  const heldBack = composeStep2Notes(
    freeText,
    [
      { id: "g1", label: "Docker", group: "tool" },
      { id: "g2", label: "Direct experience working with MCP servers", group: "tool" },
    ],
    ["Experience with n8n (or similar workflow automation platform)"],
    { 6: "experience" }, // also toggled '- 2 years of Docker' to experience without truth check
    {},
  );
  assert.ok(heldBack.notes.includes("[gap] I explored MCP servers in a sandbox"));
  assert.ok(heldBack.notes.includes("[gap] J'ai déployé des conteneurs Docker en production"));
  assert.ok(heldBack.notes.includes("[gap] استخدمت n8n في أتمتة سير العمل بالشركة"));
  assert.ok(heldBack.notes.includes("[gap] - 2 years of Docker"));

  // With truth confirmations checked, all four unlock cleanly
  const unlocked = composeStep2Notes(
    freeText,
    [
      { id: "g1", label: "Docker", group: "tool" },
      { id: "g2", label: "Direct experience working with MCP servers", group: "tool" },
    ],
    ["Experience with n8n (or similar workflow automation platform)"],
    { 1: "experience", 6: "experience" },
    { 6: true, 9: true, 10: true, 11: true },
  );
  assert.ok(unlocked.notes.includes("[confirmed] Python"));
  assert.ok(unlocked.notes.includes("[confirmed] - 2 years of Docker"));
  assert.ok(!unlocked.notes.includes("[gap] I explored MCP servers in a sandbox"));
  assert.ok(!unlocked.notes.includes("[gap] J'ai déployé des conteneurs Docker en production"));
  assert.ok(!unlocked.notes.includes("[gap] استخدمت n8n في أتمتة سير العمل بالشركة"));

  // HumanReviewModal renders the 'I confirm this is true' checkbox
  const modalSrc = fs.readFileSync(
    path.resolve("src/components/HumanReviewModal.tsx"),
    "utf-8",
  );
  assert.ok(modalSrc.includes("I confirm this is true"));
});
