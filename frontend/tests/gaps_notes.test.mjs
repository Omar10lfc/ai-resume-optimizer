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

  const composed = composeStep2Notes(
    freeText,
    [{ id: "g1", label: "Docker", group: "tool" }],
    [],
    { 3: "experience", 5: "gap" },
  );
  assert.ok(composed.notes.includes("[confirmed] - Docker"));
  assert.ok(composed.notes.includes("[gap] Built RAG pipelines in Python"));
});

test("1-2 word lines and gap-list tool lines default to gap across Arabic, French, and noun phrases with one-click confirm", () => {
  const chipLabels = [
    "Experience with n8n (or similar workflow automation platform)",
    "Docker",
    "Direct experience working with MCP servers",
  ];
  const freeText = [
    "Python",
    "Kubernetes basics",
    "خبرة بايثون",
    "API Python",
    "- 2 years",
    "- 2 years of Docker",
    "Déployé des conteneurs Docker en production",
    "خبرة سنتين في أتمتة n8n",
    "I explored MCP servers in a sandbox",
    "- 2 years of AWS",
    "- Déployé des API Python sur AWS",
    "خبرة سنتين في بناء واجهات البرمجة",
  ].join("\n");

  const classified = classifyFreeNoteLines(freeText, chipLabels);
  assert.deepEqual(
    classified.map((c) => c.effectiveClass),
    [
      "gap",        // Python (1 word)
      "gap",        // Kubernetes basics (2 words)
      "gap",        // خبرة بايثون (2 Arabic words)
      "gap",        // API Python (2 French words)
      "gap",        // - 2 years (2 words)
      "gap",        // - 2 years of Docker (names gap tool Docker)
      "gap",        // Déployé des conteneurs Docker... (French naming gap tool Docker)
      "gap",        // خبرة سنتين في أتمتة n8n (Arabic naming gap tool n8n)
      "gap",        // I explored MCP servers... (names gap tool MCP)
      "experience", // - 2 years of AWS (noun phrase, AWS not in gap list)
      "experience", // - Déployé des API Python sur AWS (French, not in gap list)
      "experience", // خبرة سنتين في بناء واجهات البرمجة (Arabic, not in gap list)
    ],
  );

  // One-click confirm switches default-gap lines to experience and serializes [confirmed]
  const overrides = {
    0: "experience", // Python
    5: "experience", // - 2 years of Docker
    6: "experience", // French Docker line
    7: "experience", // Arabic n8n line
  };
  const confirmed = classifyFreeNoteLines(freeText, chipLabels, overrides);
  for (const idx of [0, 5, 6, 7]) {
    assert.equal(confirmed[idx].effectiveClass, "experience");
    assert.equal(confirmed[idx].overridden, true);
  }
  const composed = composeStep2Notes(
    freeText,
    [
      { id: "g1", label: "Docker", group: "tool" },
      { id: "g2", label: "Direct experience working with MCP servers", group: "tool" },
    ],
    ["Experience with n8n (or similar workflow automation platform)"],
    overrides,
  );
  assert.ok(composed.notes.includes("[confirmed] Python"));
  assert.ok(composed.notes.includes("[confirmed] - 2 years of Docker"));
  assert.ok(composed.notes.includes("[confirmed] Déployé des conteneurs Docker en production"));
  assert.ok(composed.notes.includes("[confirmed] خبرة سنتين في أتمتة n8n"));
});
