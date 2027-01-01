import test from "node:test";
import assert from "node:assert/strict";

import { scanClientProseSlop } from "../src/lib/proseHygiene.ts";
import { evaluateTrackFit } from "../src/lib/trackFit.ts";

const VAULT_ITEMS = [
  {
    id: 1,
    title: "Onboarding A/B experiment",
    story: "Ran A/B testing with SQL and Amplitude. Lifted activation from 34% to 47%.",
    skills: ["SQL", "A/B testing", "Amplitude"],
    story_lens: "success",
    source_app_id: null,
    created_at: 1700000000,
    updated_at: 1700000000,
  },
  {
    id: 2,
    title: "dbt incremental warehouse",
    story: "Rebuilt BigQuery tables with dbt and Python. Cut runtime by 62%.",
    skills: ["dbt", "BigQuery", "Python"],
    story_lens: "success",
    source_app_id: null,
    created_at: 1700000100,
    updated_at: 1700000100,
  },
];

const RESUME_TEXT = "Experience with SQL, Python, cohort analysis, and Tableau dashboards.";

test("ranks 2-4 tracks deterministically by verified evidence overlap", () => {
  const results = evaluateTrackFit({
    tracks: [
      {
        id: "ml",
        name: "ML Infrastructure",
        jdText: "Requires Kubernetes, Rust, PyTorch, Terraform, Kafka, and Python.",
      },
      {
        id: "pds",
        name: "Product Data Scientist",
        jdText: "Requires SQL, Python, A/B testing, Amplitude, cohort analysis, and dbt.",
      },
      {
        id: "ae",
        name: "Analytics Engineer",
        jdText: "Requires SQL, dbt, BigQuery, Python, Airflow, and Snowflake.",
      },
    ],
    vaultItems: VAULT_ITEMS,
    baseResumeText: RESUME_TEXT,
  });

  assert.equal(results.length, 3);
  assert.equal(results[0].id, "pds");
  assert.equal(results[0].isTopFit, true);
  assert.equal(results[1].id, "ae");
  assert.equal(results[1].isTopFit, false);
  assert.equal(results[2].id, "ml");
  assert.equal(results[2].isTopFit, false);
  assert.ok(results[0].overlapPct > results[1].overlapPct);
  assert.ok(results[1].overlapPct > results[2].overlapPct);

  for (const r of results) {
    assert.deepEqual(scanClientProseSlop(r.positioningNote), []);
  }
});

test("uses word-boundary verification and attributes matched Vault stories", () => {
  const results = evaluateTrackFit({
    tracks: [
      {
        id: "c",
        name: "Backend Systems",
        jdText: "Build services in C++, Rust, and JavaScript using PostgreSQL.",
      },
      {
        id: "analytics",
        name: "Product Analytics",
        jdText: "Use SQL, A/B testing, and Amplitude to measure retention.",
      },
    ],
    vaultItems: [
      {
        id: 7,
        title: "C onboarding script",
        story: "Wrote Java scripts and SQL reports for analytics.",
        skills: ["Java", "SQL"],
        story_lens: "",
        source_app_id: null,
        created_at: 1700000000,
        updated_at: 1700000000,
      },
    ],
    baseResumeText: "",
  });

  const backend = results.find((r) => r.id === "c");
  assert.ok(backend);
  // Must NOT match "Java" inside "JavaScript" or match "C++" when only "C" exists
  const matchedLower = backend.matchedTerms.map((t) => t.toLowerCase());
  assert.equal(matchedLower.includes("javascript"), false);
  assert.equal(matchedLower.includes("c++"), false);

  const analytics = results.find((r) => r.id === "analytics");
  assert.ok(analytics);
  assert.equal(analytics.matchedVaultStories.length, 1);
  assert.equal(analytics.matchedVaultStories[0].id, 7);
});

test("handles single track, empty evidence, and zero matches without setting isTopFit falsely", () => {
  const single = evaluateTrackFit({
    tracks: [{ id: "only", name: "Only Track", jdText: "SQL and Python" }],
    vaultItems: VAULT_ITEMS,
    baseResumeText: RESUME_TEXT,
  });
  assert.equal(single[0].isTopFit, false);

  const zeroMatch = evaluateTrackFit({
    tracks: [
      { id: "a", name: "Track A", jdText: "Kubernetes and Rust" },
      { id: "b", name: "Track B", jdText: "Terraform and Golang" },
    ],
    vaultItems: [],
    baseResumeText: "",
  });
  assert.equal(zeroMatch[0].overlapPct, 0);
  assert.equal(zeroMatch[0].isTopFit, false);
  assert.equal(zeroMatch[1].isTopFit, false);
});

test("blocks false positives for Go, R, .NET, and 2-letter stopwords", () => {
  const results = evaluateTrackFit({
    tracks: [
      {
        id: "backend",
        name: "Go & .NET Services",
        jdText: "Build Go and .NET APIs with US, IT, OR, and Q1 planning.",
      },
    ],
    vaultItems: [
      {
        id: 21,
        title: "Net revenue dashboard",
        story: "Helped the product go live in US markets with net revenue tracking in Q1.",
        skills: ["SQL"],
        story_lens: "",
        source_app_id: null,
        created_at: 1700000000,
        updated_at: 1700000000,
      },
    ],
    baseResumeText: "We use SQL to go back and review net loss metrics.",
  });

  const matchedLower = results[0].matchedTerms.map((t) => t.toLowerCase());
  assert.equal(matchedLower.includes("go"), false);
  assert.equal(matchedLower.includes("net"), false);
  assert.equal(matchedLower.includes(".net"), false);
  assert.equal(matchedLower.includes("us"), false);
  assert.equal(matchedLower.includes("it"), false);
  assert.equal(matchedLower.includes("or"), false);
  assert.equal(matchedLower.includes("q1"), false);
});
