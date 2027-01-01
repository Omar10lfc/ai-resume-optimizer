import test from "node:test";
import assert from "node:assert/strict";

import { scanClientProseSlop } from "../src/lib/proseHygiene.ts";
import {
  INTERVIEW_ROUND_TABS,
  ROUND_FOCUS_GUIDES,
  buildCurveballAnchors,
  buildTwoWayQuestions,
  getRoundVisibility,
  prioritizeStoriesForRound,
} from "../src/lib/interviewPocket.ts";

const SAMPLE_STORIES = [
  {
    title: "Self-serve onboarding redesign",
    useFor: "Product impact and cross-team alignment",
    situation: "Activation stalled at 34% across new SMB signups.",
    task: "Lead product analytics diagnosis with design and engineering.",
    action: "Ran A/B testing on checklist order and shipped cohort funnels in SQL and Amplitude.",
    result: "Lifted 14-day activation from 34% to 47% in six weeks.",
    reflection: "Validating drop-off steps before coding saved two sprints.",
    linkBack: "Matches the team's focus on activation metrics.",
    extraNotes: [],
  },
  {
    title: "Warehouse latency fix",
    useFor: "Technical debugging and architecture trade-offs",
    situation: "Nightly dbt models took 4 hours and delayed morning dashboards.",
    task: "Cut runtime without increasing BigQuery spend.",
    action: "Converted full refreshes to incremental partitioning in dbt and BigQuery.",
    result: "Dropped runtime from 4 hours to 38 minutes and cut query bytes by 62%.",
    reflection: "Partition keys mattered more than adding bigger slots.",
    linkBack: "Shows cost-aware SQL and data modeling.",
    extraNotes: [],
  },
  {
    title: "Hiring and mentoring analysts",
    useFor: "Leadership, conflict resolution, and stakeholder alignment",
    situation: "Marketing and product disagreed on attribution definitions.",
    task: "Align both directors on one shared revenue metric and mentor two junior analysts.",
    action: "Documented trade-offs in a short RFC and ran weekly SQL review sessions.",
    result: "Eliminated duplicate weekly reporting and cut ad-hoc metric requests by 40%.",
    reflection: "Clear ownership rules prevent repeat dashboard disputes.",
    linkBack: "Fits leadership expectations for a senior seat.",
    extraNotes: [],
  },
];

const SAMPLE_VAULT_ITEMS = [
  {
    id: 10,
    title: "Pricing test readout",
    story: "Analyzed 18,000 trial users with Python and causal inference to evaluate annual tier discounting. Revenue per visitor rose 9%.",
    skills: ["Python", "Causal inference", "Pricing"],
    story_lens: "success",
    source_app_id: null,
    created_at: 1700000000,
    updated_at: 1700000000,
  },
];

test("round visibility tailors sections for each interview round", () => {
  const full = getRoundVisibility("all");
  assert.equal(full.showPitch, true);
  assert.equal(full.showWhy, true);
  assert.equal(full.showStories, true);
  assert.equal(full.showTalkingPoints, true);
  assert.equal(full.showCurveballs, true);
  assert.equal(full.showTwoWay, true);

  const recruiter = getRoundVisibility("recruiter");
  assert.equal(recruiter.showPitch, true);
  assert.equal(recruiter.showWhy, true);
  assert.equal(recruiter.showStories, false);
  assert.equal(recruiter.showTalkingPoints, false);

  const hm = getRoundVisibility("hiring_manager");
  assert.equal(hm.showPitch, true);
  assert.equal(hm.showStories, true);
  assert.equal(hm.storyLimit, 2);

  const tech = getRoundVisibility("technical");
  assert.equal(tech.showPitch, false);
  assert.equal(tech.showStories, true);
  assert.equal(tech.showTalkingPoints, true);
  assert.equal(tech.showCurveballs, true);

  const finalRound = getRoundVisibility("final");
  assert.equal(finalRound.showWhy, true);
  assert.equal(finalRound.showStories, true);
  assert.equal(finalRound.showTwoWay, true);
});

test("prioritizeStoriesForRound reorders stories without dropping data", () => {
  const techSorted = prioritizeStoriesForRound(SAMPLE_STORIES, "technical");
  assert.equal(techSorted[0].title, "Warehouse latency fix");
  assert.equal(techSorted.length, SAMPLE_STORIES.length);

  const finalSorted = prioritizeStoriesForRound(SAMPLE_STORIES, "final");
  assert.equal(finalSorted[0].title, "Hiring and mentoring analysts");
  assert.equal(finalSorted.length, SAMPLE_STORIES.length);

  const allSorted = prioritizeStoriesForRound(SAMPLE_STORIES, "all");
  assert.deepEqual(
    allSorted.map((s) => s.title),
    SAMPLE_STORIES.map((s) => s.title),
  );
});

test("buildTwoWayQuestions grounds questions in real JD signals and returns 4-5 items", () => {
  for (const tab of INTERVIEW_ROUND_TABS) {
    const questions = buildTwoWayQuestions({
      round: tab.id,
      jobText:
        "We are a remote-first team scaling our experimentation platform. You will partner with product managers on A/B testing, Kafka event streams, and quarterly planning.",
      companyValues: "Written clarity and low-ego technical reviews",
      unfilledGaps: ["Kafka"],
      requirementMatches: [
        {
          requirement: "Own product experimentation roadmap",
          status: "covered",
          evidence: ["A/B testing"],
          missing: [],
          reason: "Direct evidence",
        },
        {
          requirement: "Stream clickstream events with Kafka",
          status: "gap",
          evidence: [],
          missing: ["Kafka"],
          reason: "Not present",
        },
      ],
    });
    assert.ok(questions.length >= 4 && questions.length <= 5, `round=${tab.id} count=${questions.length}`);
    for (const q of questions) {
      assert.ok(q.question.endsWith("?"), `expected question mark: ${q.question}`);
      assert.deepEqual(scanClientProseSlop(q.question), []);
      assert.deepEqual(scanClientProseSlop(q.signal), []);
    }
  }

  const techQuestions = buildTwoWayQuestions({
    round: "technical",
    jobText: "We use Kafka and Snowflake to process events.",
    unfilledGaps: ["Kafka"],
  });
  assert.ok(
    techQuestions.some((q) => /kafka/i.test(q.question) || /kafka/i.test(q.signal)),
    "expected technical questions to reference unfilled gap Kafka",
  );
});

test("buildCurveballAnchors states honest boundaries and maps closest real proof", () => {
  const anchors = buildCurveballAnchors({
    unfilledGaps: ["Kafka"],
    requirementMatches: [
      {
        requirement: "Design causal inference experiments",
        status: "partial",
        evidence: ["SQL"],
        missing: ["Bayesian modeling"],
        reason: "Partial match",
      },
    ],
    stories: SAMPLE_STORIES,
    vaultItems: SAMPLE_VAULT_ITEMS,
  });

  assert.ok(anchors.length >= 2);
  const kafkaAnchor = anchors.find((a) => /kafka/i.test(a.prompt));
  assert.ok(kafkaAnchor, "expected Kafka curveball anchor");
  assert.match(kafkaAnchor.honestBoundary, /have not/i);
  assert.ok(kafkaAnchor.proofTitle.length > 0);
  assert.ok(kafkaAnchor.proofSnippet.length > 0);

  for (const anchor of anchors) {
    assert.deepEqual(scanClientProseSlop(anchor.prompt), []);
    assert.deepEqual(scanClientProseSlop(anchor.honestBoundary), []);
    assert.deepEqual(scanClientProseSlop(anchor.bridgeLine), []);
  }
});

test("buildCurveballAnchors falls back cleanly when unfilledGaps is empty", () => {
  const anchors = buildCurveballAnchors({
    unfilledGaps: [],
    requirementMatches: [],
    stories: SAMPLE_STORIES,
    vaultItems: [],
  });
  assert.ok(anchors.length >= 1);
  assert.match(anchors[0].honestBoundary, /name the gap|honest|scope/i);
  for (const anchor of anchors) {
    assert.deepEqual(scanClientProseSlop(anchor.prompt), []);
    assert.deepEqual(scanClientProseSlop(anchor.honestBoundary), []);
    assert.deepEqual(scanClientProseSlop(anchor.bridgeLine), []);
  }
});

test("all ROUND_FOCUS_GUIDES pass client prose slop scan", () => {
  for (const tab of INTERVIEW_ROUND_TABS) {
    const guide = ROUND_FOCUS_GUIDES[tab.id];
    assert.ok(guide, `missing guide for ${tab.id}`);
    assert.deepEqual(scanClientProseSlop(guide.summary), []);
    assert.deepEqual(scanClientProseSlop(guide.watchFor), []);
  }
});
