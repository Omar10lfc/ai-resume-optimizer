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
