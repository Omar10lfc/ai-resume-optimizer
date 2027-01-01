import test from "node:test";
import assert from "node:assert/strict";

import { scanClientProseSlop } from "../src/lib/proseHygiene.ts";
import { buildLinkedInPositioning } from "../src/lib/linkedinPositioning.ts";

const VAULT_ITEMS = [
  {
    id: 1,
    title: "Checkout funnel experiment",
    story: "Designed A/B testing in SQL and Amplitude to streamline trial onboarding. Activation increased from 34% to 47% across 12,000 signups.",
    skills: ["SQL", "A/B testing", "Amplitude", "Product analytics"],
    story_lens: "success",
    source_app_id: null,
    created_at: 1700000000,
    updated_at: 1700000000,
  },
  {
    id: 2,
    title: "Incremental dbt migration",
    story: "Refactored nightly BigQuery pipelines with dbt incremental models. Cut runtime from 4 hours to 38 minutes and reduced query spend by 62%.",
    skills: ["dbt", "BigQuery", "Python"],
    story_lens: "success",
    source_app_id: null,
    created_at: 1700000100,
    updated_at: 1700000100,
  },
];

const BASE_RESUME = `
Senior Marketing Analyst
- Built weekly cohort dashboards in SQL and Tableau covering 40,000 active accounts.
- Partnered with product teams on pricing analysis using Python and regression models.
`;

test("headlines stay <= 220 chars and exclude unverified target JD skills", () => {
  const result = buildLinkedInPositioning({
    targetRole: "Product Data Scientist",
    targetJd:
      "We need a Product Data Scientist fluent in SQL, Python, A/B testing, Kafka, Kubernetes, and Rust.",
    currentHeadline: "Marketing Analyst | Helping brands grow | Results-driven self-starter",
    currentAbout: "I am a passionate thought leader who spearheaded seamless dashboards.",
    vaultItems: VAULT_ITEMS,
    baseResumeText: BASE_RESUME,
    selectedVaultIds: [1, 2],
  });

  assert.equal(result.headlines.length, 3);
  for (const h of result.headlines) {
    assert.ok(h.text.length > 0 && h.text.length <= 220, `headline too long: ${h.text.length}`);
    assert.deepEqual(scanClientProseSlop(h.text), [], `slop found in headline: ${h.text}`);
    assert.doesNotMatch(h.text, /\b(kafka|kubernetes|rust)\b/i, "must not claim unverified target JD skills");
  }
});

test("about draft stays <= 2600 chars, cites real stories/metrics, and has zero slop", () => {
  const result = buildLinkedInPositioning({
    targetRole: "Product Data Scientist",
    targetJd: "Looking for SQL, Python, A/B testing, dbt, and Kafka experience.",
    currentHeadline: "Marketing Analyst at Acme",
    currentAbout: "Passionate and results-driven analyst — ready to delve into data.",
    vaultItems: VAULT_ITEMS,
    baseResumeText: BASE_RESUME,
    selectedVaultIds: [1, 2],
  });

  assert.ok(result.aboutDraft.length > 40 && result.aboutDraft.length <= 2600);
  assert.deepEqual(scanClientProseSlop(result.aboutDraft), []);
  assert.match(result.aboutDraft, /47%|62%/);
  assert.doesNotMatch(result.aboutDraft, /\bkafka\b/i);
});

test("keyword alignment accurately partitions verifiedReady, missingFromCurrentProfile, and notInProofYet", () => {
  const result = buildLinkedInPositioning({
    targetRole: "Product Data Scientist",
    targetJd: "Skills: SQL, Python, A/B testing, dbt, BigQuery, Kafka, Kubernetes.",
    currentHeadline: "Marketing Analyst | SQL",
    currentAbout: "I work with SQL daily on marketing attribution.",
    vaultItems: VAULT_ITEMS,
    baseResumeText: BASE_RESUME,
  });

  const lower = (arr) => arr.map((x) => x.toLowerCase());
  assert.ok(lower(result.keywordAlignment.verifiedReady).includes("sql"));
  assert.ok(lower(result.keywordAlignment.missingFromCurrentProfile).includes("python"));
  assert.ok(lower(result.keywordAlignment.missingFromCurrentProfile).includes("a/b testing"));
  assert.ok(lower(result.keywordAlignment.missingFromCurrentProfile).includes("dbt"));
  assert.ok(lower(result.keywordAlignment.notInProofYet).includes("kafka"));
  assert.ok(lower(result.keywordAlignment.notInProofYet).includes("kubernetes"));
});

test("current profile audit flags AI slop clichés and title pigeonholing", () => {
  const result = buildLinkedInPositioning({
    targetRole: "Product Data Scientist",
    targetJd: "Product Data Scientist working on experimentation and SQL.",
    currentHeadline: "Senior Marketing Analyst",
    currentAbout: "Results-driven, passionate leader who leveraged cutting-edge tools.",
    vaultItems: VAULT_ITEMS,
    baseResumeText: BASE_RESUME,
  });

  assert.ok(result.currentProfileAudit.slopHits.length >= 2);
  assert.equal(result.currentProfileAudit.pigeonholeRisk, true);
  assert.deepEqual(scanClientProseSlop(result.currentProfileAudit.pigeonholeNote), []);
});

test("excludes durations from headline impact and skips resume contact lines in empty-Vault fallback", () => {
  const result = buildLinkedInPositioning({
    targetRole: "Backend Engineer",
    targetJd: "Looking for Python and PostgreSQL.",
    vaultItems: [],
    baseResumeText: [
      "Jane Doe | jane.doe@example.com | (555) 123-4567 | github.com/janedoe",
      "5 years building backend APIs with Python and PostgreSQL.",
      "- Migrated billing worker to PostgreSQL queues.",
    ].join("\n"),
  });

  for (const h of result.headlines) {
    assert.doesNotMatch(h.text, /delivered 5 years/i);
    assert.doesNotMatch(h.text, /^Target Role\s*\|/i);
  }
  assert.doesNotMatch(result.aboutDraft, /jane\.doe@example\.com|555|github\.com/i);
  assert.match(result.aboutDraft, /Migrated billing worker to PostgreSQL queues/);
});
