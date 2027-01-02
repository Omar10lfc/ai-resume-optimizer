import test from "node:test";
import assert from "node:assert/strict";
import path from "node:path";
import React from "react";
import { renderToStaticMarkup } from "react-dom/server";
import { createServer } from "vite";

import {
  assembleZeroToOneResume,
  buildResumeFilename,
  createEmptyZeroToOneDraft,
  normalizeAsciiDateRange,
  proofItemToZeroToOneEntry,
  validateZeroToOneDraft,
} from "../src/lib/zeroToOneResume.ts";

test("new-grad minimal draft assembles ATS-safe Markdown with zero prose hits or Unicode dashes", () => {
  const draft = createEmptyZeroToOneDraft("us_ca");
  draft.fullName = "Maya Lin";
  draft.headline = "Junior Software Engineer";
  draft.email = "maya.lin@university.edu";
  draft.location = "Austin, TX";
  draft.linkedinUrl = "https://linkedin.com/in/mayalin-dev";
  draft.education = [
    {
      id: "edu-1",
      institution: "University of Texas at Austin",
      degree: "B.S. in Computer Science",
      location: "Austin, TX",
      dates: "Aug 2022 \u2013 May 2026",
      grade: "3.8/4.0",
      coursework: "Data Structures, Databases",
    },
  ];
  draft.entries = [
    {
      id: "ent-1",
      kind: "project",
      title: "Course Scheduler API",
      orgOrStack: "Python, FastAPI, PostgreSQL",
      location: "",
      dates: "Jan 2026 \u2014 Apr 2026",
      evidenceUrl: "https://github.com/mayalin-dev/course-scheduler",
      bulletsText:
        "Built conflict detection endpoints serving 120 student test schedules.\n- Reduced lookup time from 410ms to 45ms.",
    },
  ];
  draft.coreSkills = "Python, python, TypeScript";
  draft.toolsSkills = "FastAPI, PostgreSQL, Git";

  const result = assembleZeroToOneResume(draft);
  assert.ok(result.markdown.startsWith("# Maya Lin\n"));
  assert.ok(result.markdown.includes("\nJunior Software Engineer\n"));
  assert.ok(result.markdown.includes("## Education"));
  assert.ok(result.markdown.includes("**University of Texas at Austin** | *B.S. in Computer Science* | Austin, TX | Aug 2022 - May 2026"));
  assert.ok(result.markdown.includes("- GPA: 3.8/4.0"));
  assert.ok(result.markdown.includes("- Relevant Coursework: Data Structures, Databases"));
  assert.ok(result.markdown.includes("## Projects"));
  assert.ok(result.markdown.includes("- [GitHub](https://github.com/mayalin-dev/course-scheduler)"));
  assert.ok(result.markdown.includes("## Skills"));
  assert.ok(result.markdown.includes("**Technical Skills**: Python, TypeScript"));
  assert.ok(result.markdown.includes("**Frameworks & Tools**: FastAPI, PostgreSQL, Git"));
  assert.equal(result.markdown.includes("\u2014"), false);
  assert.equal(result.markdown.includes(" \u2013 "), false);
  assert.deepEqual(result.proseHits, []);
  assert.equal(result.stats.sections, 3);
  assert.equal(result.stats.bullets, 2);
});

test("career-gap returner draft emits Summary, Experience (Freelance fallback), Volunteering, Education, Skills", () => {
  const draft = createEmptyZeroToOneDraft("us_ca");
  draft.fullName = "Devon Brooks";
  draft.headline = "Operations Analyst";
  draft.summary = "Returning after a family caregiving break with recent SQL freelance work.";
  draft.education = [
    {
      id: "edu-1",
      institution: "DePaul University",
      degree: "B.A. in Economics",
      location: "Chicago, IL",
      dates: "2014 - 2018",
      grade: "",
      coursework: "",
    },
  ];
  draft.entries = [
    {
      id: "ent-1",
      kind: "freelance",
      title: "Reporting Consultant",
      orgOrStack: "",
      location: "Remote",
      dates: "Mar 2025 - Present",
      evidenceUrl: "",
      bulletsText: "Rebuilt monthly inventory sheets in SQL.",
    },
    {
      id: "ent-2",
      kind: "volunteering",
      title: "Data Coordinator",
      orgOrStack: "Food Pantry",
      location: "Chicago, IL",
      dates: "2024 - 2025",
      evidenceUrl: "",
      bulletsText: "Cut weekly spoilage by 18%.",
    },
  ];
  draft.coreSkills = "SQL, Excel";

  const { markdown } = assembleZeroToOneResume(draft);
  const order = ["## Summary", "## Experience", "## Volunteering", "## Education", "## Skills"];
  let lastIdx = -1;
  for (const heading of order) {
    const idx = markdown.indexOf(heading);
    assert.ok(idx > lastIdx, `Expected ${heading} after index ${lastIdx}, got ${idx}`);
    lastIdx = idx;
  }
  assert.ok(markdown.includes("**Reporting Consultant** | Freelance | Remote | Mar 2025 - Present"));
});

test("eu_uk_mena preset preserves local grade label and emits bold-labeled Spoken Languages", () => {
  const draft = createEmptyZeroToOneDraft("eu_uk_mena");
  draft.fullName = "Nadia Hassan";
  draft.education = [
    {
      id: "edu-1",
      institution: "Cairo University",
      degree: "B.Sc. in Engineering",
      location: "Giza, Egypt",
      dates: "2021 - 2026",
      grade: "16.5/20",
      coursework: "Networks",
    },
  ];
  draft.languages = "English (Fluent), Arabic (Native)";
  const { markdown } = assembleZeroToOneResume(draft);
  assert.ok(markdown.includes("- Grade: 16.5/20"));
  assert.ok(markdown.includes("## Languages\n**Spoken Languages**: English (Fluent), Arabic (Native)"));
});

test("proofItemToZeroToOneEntry maps Vault story verbatim, filters unsafe URLs, and returns skills", () => {
  const mapped = proofItemToZeroToOneEntry({
    id: 42,
    title: "Batch Retry Queue",
    story: "Moved webhook retries to Redis queues.\nCut timeout errors by 62%.",
    skills: ["Redis", "Python", "redis"],
    story_lens: "brag",
    happened_at: 1767225600,
    project_tag: "Platform Core",
    evidence_url: "javascript:alert(1)",
    source_app_id: null,
    created_at: 1767225600,
    updated_at: 1767225600,
  });
  assert.equal(mapped.entry.kind, "project");
  assert.equal(mapped.entry.title, "Batch Retry Queue");
  assert.equal(mapped.entry.orgOrStack, "Platform Core");
  assert.equal(mapped.entry.evidenceUrl, "");
  assert.ok(mapped.entry.dates.includes("2026"));
  assert.equal(mapped.entry.bulletsText, "Moved webhook retries to Redis queues.\nCut timeout errors by 62%.");
  assert.deepEqual(mapped.skills, ["Redis", "Python"]);

  const safeMapped = proofItemToZeroToOneEntry({
    id: 43,
    title: "Safe Link",
    story: "Built CLI tool.",
    skills: ["Go"],
    evidence_url: "https://github.com/org/cli",
    created_at: 1767225600,
    updated_at: 1767225600,
  });
  assert.equal(safeMapped.entry.evidenceUrl, "https://github.com/org/cli");
});

test("sanitization replaces pipes, normalizes dashes, validates required fields, and caps filename", () => {
  assert.equal(normalizeAsciiDateRange("2022\u20132026"), "2022 - 2026");
  assert.equal(normalizeAsciiDateRange("Jan 2025 \u2014 Present"), "Jan 2025 - Present");
  assert.equal(normalizeAsciiDateRange("2023\u22122024"), "2023 - 2024");
  assert.equal(normalizeAsciiDateRange("Self-paced"), "Self-paced");
  assert.equal(normalizeAsciiDateRange("Co-op 2025"), "Co-op 2025");
  assert.equal(normalizeAsciiDateRange("2025-01 - 2025-06"), "2025-01 - 2025-06");
  assert.equal(buildResumeFilename("Maya Lin!!"), "maya-lin-resume.md");
  assert.equal(buildResumeFilename("   "), "first-resume.md");

  const empty = createEmptyZeroToOneDraft("us_ca");
  const invalidEmpty = validateZeroToOneDraft(empty, 12000);
  assert.equal(invalidEmpty.valid, false);
  assert.ok(invalidEmpty.issues.some((i) => i.step === "contact" && i.field === "fullName"));
  assert.ok(invalidEmpty.issues.some((i) => i.step === "education" || i.step === "entries"));

  // Full name > 50 chars fails validation to match extract_contact cap.
  const longName = createEmptyZeroToOneDraft("us_ca");
  longName.fullName = "A".repeat(51);
  longName.coreSkills = "Python";
  assert.ok(validateZeroToOneDraft(longName, 12000).issues.some((i) => i.field === "fullName"));

  // Bracket-based markdown link injection is rejected cleanly; parens are percent-encoded.
  const injectDraft = createEmptyZeroToOneDraft("us_ca");
  injectDraft.fullName = "Safe User";
  injectDraft.linkedinUrl = "https://example.com/a](https://evil.com)";
  injectDraft.entries = [
    {
      id: "ent-inj",
      kind: "project",
      title: "Tool [Fake](https://phish.example)",
      orgOrStack: "Node",
      location: "",
      dates: "2026",
      evidenceUrl: "https://en.wikipedia.org/wiki/Foo_(bar)",
      bulletsText: "Built parser.",
    },
  ];
  const injectIssues = validateZeroToOneDraft(injectDraft, 12000).issues;
  assert.ok(injectIssues.some((i) => i.field === "linkedinUrl"));
  const injectMd = assembleZeroToOneResume(injectDraft).markdown;
  assert.equal(injectMd.includes("phish.example"), false);
  assert.equal(injectMd.includes("evil.com"), false);
  assert.ok(injectMd.includes("https://en.wikipedia.org/wiki/Foo_%28bar%29"));

  // Single-field entry does not emit standalone **Title** line (avoids bold heading collision).
  const soloDraft = createEmptyZeroToOneDraft("us_ca");
  soloDraft.fullName = "Solo User";
  soloDraft.entries = [
    {
      id: "ent-solo",
      kind: "project",
      title: "Tiny Tool",
      orgOrStack: "",
      location: "",
      dates: "",
      evidenceUrl: "",
      bulletsText: "Built a small CLI.",
    },
  ];
  const soloMd = assembleZeroToOneResume(soloDraft).markdown;
  assert.equal(soloMd.includes("**Tiny Tool**"), false);
  assert.ok(soloMd.includes("\nTiny Tool\n- Built a small CLI."));

  // ALL-CAPS or colon headlines are excluded so extract_contact cannot spawn spurious sections.
  const badHeadline = createEmptyZeroToOneDraft("us_ca");
  badHeadline.fullName = "Head User";
  badHeadline.headline = "PROJECTS:";
  badHeadline.coreSkills = "SQL";
  assert.equal(assembleZeroToOneResume(badHeadline).markdown.includes("PROJECTS:"), false);

  empty.fullName = "Sam | Taylor";
  empty.headline = "Senior engineer building distributed platforms across many cloud systems worldwide";
  empty.education = [
    {
      id: "edu-1",
      institution: "State | Univ",
      degree: "B.S. | CS",
      location: "City",
      dates: "2022 - 2026",
      grade: "",
      coursework: "",
    },
  ];
  const pipeRes = assembleZeroToOneResume(empty);
  assert.ok(pipeRes.markdown.startsWith("# Sam / Taylor\n"));
  assert.ok(pipeRes.markdown.includes("**State / Univ** | *B.S. / CS*"));
  // Headline > 6 words is omitted from contact.title line so parser never spills it.
  assert.equal(pipeRes.markdown.includes("Senior engineer building distributed"), false);

  const overCap = validateZeroToOneDraft(empty, 10);
  assert.equal(overCap.valid, false);
  assert.ok(overCap.issues.some((i) => i.step === "review"));
});

test("SSR contracts for ZeroToOneBuilder, InputSection trigger, and Onboarding action", async () => {
  const vite = await createServer({
    root: path.resolve("."),
    logLevel: "silent",
    server: { middlewareMode: true },
    appType: "custom",
  });
  try {
    const { ZeroToOneBuilder } = await vite.ssrLoadModule("/src/components/ZeroToOneBuilder.tsx");
    const { InputSection } = await vite.ssrLoadModule("/src/components/InputSection.tsx");
    const { Onboarding } = await vite.ssrLoadModule("/src/components/Onboarding.tsx");

    const builderHtml = renderToStaticMarkup(
      React.createElement(ZeroToOneBuilder, {
        open: true,
        onClose() {},
        onSaveResume() {},
        maxResumeChars: 12000,
      }),
    );
    assert.ok(builderHtml.includes('role="dialog"'));
    assert.ok(builderHtml.includes("Build your first resume"));
    assert.ok(builderHtml.includes("Contact"));
    assert.ok(builderHtml.includes("Education"));
    assert.ok(builderHtml.includes("Projects"));
    assert.ok(builderHtml.includes("Skills"));
    assert.ok(builderHtml.includes("Review"));

    const inputHtml = renderToStaticMarkup(
      React.createElement(InputSection, {
        jobText: "",
        setJobText() {},
        jobUrl: "",
        setJobUrl() {},
        jobMode: "text",
        setJobMode() {},
        jobMeta: null,
        setJobMeta() {},
        resumeText: "",
        setResumeText() {},
        resumeFile: null,
        setResumeFile() {},
        resumeMode: "upload",
        setResumeMode() {},
        urlImportEnabled: false,
        allowedJobUrlDomains: [],
        onAnalyze() {},
        isProcessing: false,
        disabled: false,
        onOpenZeroToOneBuilder() {},
      }),
    );
    assert.ok(inputHtml.includes("No resume yet? Build your first"));

    const onboardingHtml = renderToStaticMarkup(
      React.createElement(Onboarding, {
        open: true,
        onDone() {},
        storageMode: "local_sqlite",
        onOpenZeroToOneBuilder() {},
      }),
    );
    assert.ok(onboardingHtml.includes('role="dialog"'));
  } finally {
    await vite.close();
  }
});
