import React, { useCallback, useLayoutEffect, useRef, useState } from "react";
import App from "../App";
import { createApplicationBookmark } from "../api";
import { Header } from "../components/Header";
import { StepTimeline } from "../components/StepTimeline";
import { InputSection, type JobMeta } from "../components/InputSection";
import { HumanReviewModal } from "../components/HumanReviewModal";
import { ResultsDashboard } from "../components/ResultsDashboard";
import { JourneyView } from "../components/JourneyView";
import { VaultView } from "../components/VaultView";
import { InsightsView } from "../components/InsightsView";
import { SettingsModal } from "../components/SettingsModal";
import { computeInsightsAnalytics } from "../lib/insightsAnalytics";
import { ToastStack } from "../components/ToastStack";
import type { Toast, ToastTone } from "../lib/useToasts";
import type {
  ApplicationDetail,
  ApplicationSummary,
  ClassifiedNoteLine,
  InsightsBucket,
  InsightsRange,
  JourneyInsights,
  ProofItem,
  StageCounts,
  VaultMatchHit,
  WorkspaceSpace,
} from "../types";
import {
  BREAK_FIXTURES,
  BREAK_MODES,
  type BreakFixture,
  type BreakMode,
} from "./breakFixtures";

const VALID_MODES = new Set<string>(BREAK_MODES.map((m) => m.id));
const VALID_SPACES = new Set<string>(["craft", "journey", "vault", "insights"]);

function readInitialUrlState(): {
  mode: BreakMode;
  space: WorkspaceSpace;
  dir: "rtl" | undefined;
  settingsOpen: boolean;
} {
  if (typeof window === "undefined") {
    return { mode: "live", space: "craft", dir: undefined, settingsOpen: false };
  }
  const params = new URLSearchParams(window.location.search);
  const rawMode = params.get("data") ?? "live";
  const rawSpace = params.get("space") ?? "craft";
  const mode: BreakMode = VALID_MODES.has(rawMode) ? (rawMode as BreakMode) : "live";
  const space: WorkspaceSpace = VALID_SPACES.has(rawSpace)
    ? (rawSpace as WorkspaceSpace)
    : "craft";
  const dir = params.get("dir") === "rtl" ? "rtl" : undefined;
  const settingsOpen = params.get("settings") === "1";
  return { mode, space, dir, settingsOpen };
}

function writeUrlParam(
  key: "data" | "space" | "settings",
  value: string,
  defaultValue: string,
) {
  if (typeof window === "undefined") return;
  const url = new URL(window.location.href);
  if (value === defaultValue) {
    url.searchParams.delete(key);
  } else {
    url.searchParams.set(key, value);
  }
  window.history.replaceState(null, "", url.toString());
}

function urlOfFetchInput(input: RequestInfo | URL): string {
  if (typeof input === "string") return input;
  if (input instanceof URL) return input.toString();
  return input.url;
}

function jsonResponse(payload: unknown, status = 200): Response {
  return new Response(JSON.stringify(payload), {
    status,
    headers: { "Content-Type": "application/json" },
  });
}

function parseJsonBody(init?: RequestInit): Record<string, unknown> {
  if (!init || typeof init.body !== "string" || !init.body.trim()) return {};
  try {
    const parsed: unknown = JSON.parse(init.body);
    return parsed && typeof parsed === "object" && !Array.isArray(parsed)
      ? (parsed as Record<string, unknown>)
      : {};
  } catch {
    return {};
  }
}

function computeStageCounts(apps: ApplicationSummary[]): StageCounts {
  const counts: StageCounts = {
    saved: 0,
    tailored: 0,
    applied: 0,
    interviewing: 0,
    offer: 0,
    archived: 0,
  };
  for (const app of apps) {
    const bucket = app.status === "active" ? "tailored" : app.status;
    if (bucket in counts) {
      counts[bucket as keyof StageCounts] += 1;
    }
  }
  return counts;
}

function countActiveChapters(apps: ApplicationSummary[]): number {
  return apps.filter((a) => a.status !== "archived" && a.status !== "rejected").length;
}

function normalizeText(value: string): string {
  return value.trim().replace(/\s+/g, " ").toLowerCase();
}

const FixtureView: React.FC<{
  mode: Exclude<BreakMode, "live">;
  fixture: BreakFixture;
  space: WorkspaceSpace;
  onSelectSpace: (space: WorkspaceSpace) => void;
  dir: "rtl" | undefined;
  settingsOpen: boolean;
  onSetSettingsOpen: (open: boolean) => void;
}> = ({ mode, fixture, space, onSelectSpace, dir, settingsOpen, onSetSettingsOpen }) => {
  const [jobMode, setJobMode] = useState<"text" | "url">(fixture.jobMode);
  const [jobText, setJobText] = useState<string>(fixture.jobText);
  const [jobUrl, setJobUrl] = useState<string>(fixture.jobUrl);
  const [jobMeta, setJobMeta] = useState<JobMeta | null>(fixture.jobMeta);
  const [resumeMode, setResumeMode] = useState<"upload" | "paste">(fixture.resumeMode);
  const [resumeText, setResumeText] = useState<string>(fixture.resumeText);
  const [resumeFile, setResumeFile] = useState<File | null>(fixture.resumeFile);
  const [userNotes, setUserNotes] = useState<string>(fixture.userNotes);
  const [toasts, setToasts] = useState<Toast[]>(fixture.toasts);
  const [lastEventAt] = useState<number>(() => Date.now());
  const [vaultDraftSkill, setVaultDraftSkill] = useState<string | null>(null);
  const [journeyRefreshToken, setJourneyRefreshToken] = useState<number>(0);
  const [isSavingBookmark, setIsSavingBookmark] = useState(false);

  const [activeChapterCount, setActiveChapterCount] = useState<number>(() =>
    countActiveChapters(fixture.applications),
  );
  const [vaultCount, setVaultCount] = useState<number>(() => fixture.vaultItems.length);

  const appsRef = useRef<ApplicationSummary[]>([...fixture.applications]);
  const detailsRef = useRef<Record<number, ApplicationDetail>>({
    ...fixture.applicationDetails,
  });
  const vaultRef = useRef<ProofItem[]>([...fixture.vaultItems]);
  const nextIdRef = useRef<number>(
    Math.max(
      1000,
      ...fixture.applications.map((a) => a.id),
      ...fixture.vaultItems.map((v) => v.id),
    ) + 1,
  );
  const nextToastIdRef = useRef<number>(10000);

  useLayoutEffect(() => {
    const origFetch = window.fetch.bind(window);
    window.fetch = async (input: RequestInfo | URL, init?: RequestInit): Promise<Response> => {
      const url = urlOfFetchInput(input);
      const method = (init?.method ?? "GET").toUpperCase();
      const parsed = new URL(url, window.location.origin);
      const pathname = parsed.pathname;

      if (pathname === "/api/v1/health") {
        return jsonResponse(fixture.health);
      }

      if (pathname === "/api/v1/insights/analytics") {
        const qRange = (parsed.searchParams.get("range") || "1y") as InsightsRange;
        const qBucket = (parsed.searchParams.get("bucket") || "month") as InsightsBucket;
        const appsWithRuns = appsRef.current.map((a) => ({
          ...a,
          runs: detailsRef.current[a.id]?.runs ?? [],
        }));
        return jsonResponse(
          computeInsightsAnalytics(
            {
              applications: appsWithRuns,
              proof_items: vaultRef.current,
            },
            qRange,
            qBucket,
          ),
        );
      }

      if (pathname === "/api/v1/journey/insights") {
        const stageCounts = computeStageCounts(appsRef.current);
        const vaultBlob = vaultRef.current
          .map((item) => `${item.title} ${item.story} ${item.skills.join(" ")}`)
          .join(" ")
          .toLowerCase();
        const insights: JourneyInsights = {
          weekly_effort: {
            crafted_7d: fixture.journeyInsights.weekly_effort.crafted_7d,
            applied_7d: fixture.journeyInsights.weekly_effort.applied_7d,
            stories_total: vaultRef.current.length,
            active_chapters: countActiveChapters(appsRef.current),
          },
          stage_counts: stageCounts,
          field_gaps: fixture.journeyInsights.field_gaps.map((gap) => ({
            ...gap,
            covered_in_vault:
              gap.covered_in_vault ||
              (vaultBlob.length > 0 && vaultBlob.includes(gap.skill.toLowerCase())),
          })),
        };
        return jsonResponse(insights);
      }

      const artifactMatch = pathname.match(
        /^\/api\/v1\/applications\/(\d+)\/runs\/(\d+)\/artifacts\/(resume-pdf|cover-pdf)$/,
      );
      if (artifactMatch) {
        return new Response(new Blob(["%PDF-1.4\n% fixture artifact\n"], { type: "application/pdf" }), {
          status: 200,
          headers: { "Content-Type": "application/pdf" },
        });
      }

      const appDetailMatch = pathname.match(/^\/api\/v1\/applications\/(\d+)$/);
      if (appDetailMatch) {
        const appId = Number(appDetailMatch[1]);
        if (method === "DELETE") {
          appsRef.current = appsRef.current.filter((a) => a.id !== appId);
          delete detailsRef.current[appId];
          setActiveChapterCount(countActiveChapters(appsRef.current));
          return jsonResponse({ deleted: appId });
        }
        if (method === "PATCH") {
          const patch = parseJsonBody(init);
          const idx = appsRef.current.findIndex((a) => a.id === appId);
          if (idx < 0) {
            return jsonResponse(
              { error: { code: "UNKNOWN_APPLICATION", message: "Unknown application." } },
              404,
            );
          }
          const now = Math.floor(Date.now() / 1000);
          const cur = appsRef.current[idx];
          const nextStatus =
            typeof patch.status === "string" ? patch.status : cur.status;
          const isMilestone =
            nextStatus === "applied" ||
            nextStatus === "interviewing" ||
            nextStatus === "offer";
          const nextAppliedAt =
            isMilestone && (!cur.applied_at || !Number.isFinite(cur.applied_at))
              ? now
              : cur.applied_at;
          const nextNote = typeof patch.note === "string" ? patch.note : cur.note;
          const updated: ApplicationSummary = {
            ...cur,
            status: nextStatus,
            note: nextNote,
            applied_at: nextAppliedAt,
            updated_at: now,
          };
          appsRef.current[idx] = updated;
          if (detailsRef.current[appId]) {
            detailsRef.current[appId] = {
              ...detailsRef.current[appId],
              status: updated.status,
              note: updated.note,
              applied_at: updated.applied_at,
              updated_at: updated.updated_at,
            };
          }
          setActiveChapterCount(countActiveChapters(appsRef.current));
          return jsonResponse(updated);
        }
        const preset = detailsRef.current[appId];
        if (preset) return jsonResponse(preset);
        const summary = appsRef.current.find((a) => a.id === appId);
        if (!summary) {
          return jsonResponse(
            { error: { code: "UNKNOWN_APPLICATION", message: "Unknown application." } },
            404,
          );
        }
        const synthetic: ApplicationDetail = {
          ...summary,
          job_text: summary.title || "Saved posting",
          resume_text: fixture.originalResume,
          runs: [],
        };
        return jsonResponse(synthetic);
      }

      if (pathname === "/api/v1/applications") {
        if (method === "POST") {
          const body = parseJsonBody(init);
          const postedJobText = typeof body.job_text === "string" ? body.job_text : "";
          const normJob = normalizeText(postedJobText);
          const existing = appsRef.current.find((a) => {
            const d = detailsRef.current[a.id];
            return a.attempts === 0 && d && normalizeText(d.job_text) === normJob;
          });
          if (existing) {
            return jsonResponse(existing, 200);
          }
          const newId = nextIdRef.current++;
          const now = Math.floor(Date.now() / 1000);
          const firstLine =
            postedJobText
              .split(/\r?\n/)
              .map((l) => l.trim())
              .find(Boolean) ?? "(untitled posting)";
          const title =
            typeof body.title === "string" && body.title.trim()
              ? body.title.trim().slice(0, 120)
              : firstLine.slice(0, 120);
          const note = typeof body.note === "string" ? body.note : "";
          const summary: ApplicationSummary = {
            id: newId,
            title,
            status: "saved",
            note,
            applied_at: null,
            created_at: now,
            updated_at: now,
            attempts: 0,
            best_score: null,
            last_run_at: null,
          };
          appsRef.current = [summary, ...appsRef.current];
          detailsRef.current[newId] = {
            ...summary,
            job_text: postedJobText,
            resume_text: "",
            runs: [],
          };
          setActiveChapterCount(countActiveChapters(appsRef.current));
          return jsonResponse(summary, 201);
        }

        const limit = Math.max(1, Math.min(200, Number(parsed.searchParams.get("limit") ?? 50)));
        const offset = Math.max(0, Number(parsed.searchParams.get("offset") ?? 0));
        const statusFilter = parsed.searchParams.get("status");
        const filtered = statusFilter
          ? appsRef.current.filter((a) =>
              statusFilter === "tailored" || statusFilter === "active"
                ? a.status === "tailored" || a.status === "active"
                : a.status === statusFilter,
            )
          : appsRef.current;
        const pageItems = filtered.slice(offset, offset + limit);
        return jsonResponse({
          applications: pageItems,
          pagination: {
            limit,
            offset,
            total_items: filtered.length,
            has_more: offset + pageItems.length < filtered.length,
          },
        });
      }

      if (pathname === "/api/v1/vault/match" && method === "POST") {
        const body = parseJsonBody(init);
        const gapLabels = Array.isArray(body.gap_labels)
          ? body.gap_labels.filter((g): g is string => typeof g === "string" && g.trim().length > 0)
          : [];
        const matches: VaultMatchHit[] = [];
        for (const item of vaultRef.current) {
          const blob = `${item.title} ${item.story} ${item.skills.join(" ")}`.toLowerCase();
          const matched = gapLabels.filter((g) => blob.includes(g.toLowerCase()));
          if (matched.length > 0) {
            matches.push({ item, matched_gaps: matched });
          }
        }
        return jsonResponse({ matches });
      }

      const vaultItemMatch = pathname.match(/^\/api\/v1\/vault\/(\d+)$/);
      if (vaultItemMatch) {
        const itemId = Number(vaultItemMatch[1]);
        if (method === "DELETE") {
          vaultRef.current = vaultRef.current.filter((item) => item.id !== itemId);
          setVaultCount(vaultRef.current.length);
          return jsonResponse({ deleted: itemId });
        }
        if (method === "PATCH") {
          const body = parseJsonBody(init);
          const idx = vaultRef.current.findIndex((item) => item.id === itemId);
          if (idx < 0) {
            return jsonResponse(
              { error: { code: "UNKNOWN_PROOF_ITEM", message: "Unknown proof item." } },
              404,
            );
          }
          const prev = vaultRef.current[idx];
          const updated: ProofItem = {
            ...prev,
            title: typeof body.title === "string" ? body.title.trim() : prev.title,
            story: typeof body.story === "string" ? body.story.trim() : prev.story,
            skills: Array.isArray(body.skills)
              ? body.skills.filter((s): s is string => typeof s === "string" && s.trim().length > 0)
              : prev.skills,
            updated_at: Math.floor(Date.now() / 1000),
          };
          vaultRef.current[idx] = updated;
          return jsonResponse(updated);
        }
      }

      if (pathname === "/api/v1/vault") {
        if (method === "POST") {
          const body = parseJsonBody(init);
          const now = Math.floor(Date.now() / 1000);
          const created: ProofItem = {
            id: nextIdRef.current++,
            title: typeof body.title === "string" ? body.title.trim() : "Untitled story",
            story: typeof body.story === "string" ? body.story.trim() : "",
            skills: Array.isArray(body.skills)
              ? body.skills.filter((s): s is string => typeof s === "string" && s.trim().length > 0)
              : [],
            source_app_id: typeof body.source_app_id === "number" ? body.source_app_id : null,
            created_at: now,
            updated_at: now,
          };
          vaultRef.current = [created, ...vaultRef.current];
          setVaultCount(vaultRef.current.length);
          return jsonResponse(created, 201);
        }

        const q = (parsed.searchParams.get("q") ?? "").trim().toLowerCase();
        const skill = (parsed.searchParams.get("skill") ?? "").trim().toLowerCase();
        let items = vaultRef.current;
        if (skill) {
          items = items.filter((it) => it.skills.some((s) => s.toLowerCase() === skill));
        }
        if (q) {
          items = items.filter(
            (it) =>
              it.title.toLowerCase().includes(q) ||
              it.story.toLowerCase().includes(q) ||
              it.skills.some((s) => s.toLowerCase().includes(q)),
          );
        }
        return jsonResponse({ items });
      }

      if (pathname === "/api/v1/review/classify") {
        return jsonResponse({ lines: fixture.classifiedLines });
      }

      if (pathname === "/api/v1/license/status") {
        return jsonResponse({
          required: false,
          environment: "production",
          organization_id: "org_fixture",
          unlocked: true,
          status: "open",
          message: "",
          trial_runs_used: 0,
          trial_runs_limit: 2,
          trial_runs_remaining: 2,
          expires_at: null,
          checkout_url: "https://buy.polar.sh/polar_cl_9NlxZJ24hglWKsOSPYBEMREliHrTzPNmFPxvo07tbto",
        });
      }

      return origFetch(input, init);
    };

    return () => {
      window.fetch = origFetch;
    };
  }, [fixture]);

  const classifyFromFixture = useCallback(
    async (freeText: string): Promise<ClassifiedNoteLine[]> => {
      const presetByRaw = new Map<string, ClassifiedNoteLine>(
        fixture.classifiedLines.map((line) => [line.raw.trim(), line]),
      );
      const out: ClassifiedNoteLine[] = [];
      freeText.split(/\r?\n/).forEach((rawLine, index) => {
        const raw = rawLine.trim();
        if (!raw) return;
        const matched = presetByRaw.get(raw);
        if (matched) {
          out.push({ ...matched, index });
        } else {
          out.push({
            index,
            raw,
            defaultClass: "gap",
            effectiveClass: "gap",
            overridden: false,
            matchedGapTools: [],
            requiresTruthConfirmation: false,
          });
        }
      });
      return out;
    },
    [fixture.classifiedLines],
  );

  const pushToast = useCallback((tone: ToastTone, message: string, ttlMs = 5000) => {
    const id = nextToastIdRef.current++;
    setToasts((prev) => [...prev.slice(-3), { id, tone, message, ttlMs }]);
  }, []);

  const dismissToast = useCallback((id: number) => {
    setToasts((prev) => prev.filter((t) => t.id !== id));
  }, []);

  const handleSaveForLater = async () => {
    const trimmed = jobText.trim();
    if (jobMode !== "text" || trimmed.length <= 20 || isSavingBookmark) return;
    setIsSavingBookmark(true);
    try {
      const title = jobMeta?.title?.trim().slice(0, 120);
      const res = await createApplicationBookmark({
        ...(title ? { title } : {}),
        job_text: trimmed,
      });
      setJourneyRefreshToken((n) => n + 1);
      pushToast(
        res.created ? "success" : "info",
        res.created ? "Saved to your Journey" : "Already saved in your Journey",
      );
    } catch (err) {
      pushToast("danger", err instanceof Error ? err.message : "Could not save bookmark.");
    } finally {
      setIsSavingBookmark(false);
    }
  };

  const noop = useCallback(() => {}, []);

  return (
    <div
      dir={dir}
      className="min-h-[100dvh] bg-canvas text-ink flex flex-col font-sans selection:bg-accent-tint"
    >
      <Header
        activeSpace={space}
        onSelectSpace={onSelectSpace}
        onReset={space === "craft" ? noop : undefined}
        onOpenSettings={() => onSetSettingsOpen(true)}
        isProcessing={false}
        journeyCount={activeChapterCount}
        vaultCount={vaultCount}
      />

      <main className="flex-1 max-w-5xl w-full mx-auto px-3 sm:px-6 pt-5 pb-20">
        <section
          id="workspace-tabpanel"
          role="tabpanel"
          aria-labelledby={`space-tab-${space}`}
        >
        {space === "craft" && (
          <>
            <StepTimeline
              stage={fixture.stage}
              statusMessage={fixture.statusMessage}
              nodeLog={fixture.nodeLog}
              lastEventAt={lastEventAt}
              failedNode={fixture.failedNode}
            />

            <InputSection
              jobText={jobText}
              setJobText={setJobText}
              jobUrl={jobUrl}
              setJobUrl={setJobUrl}
              jobMode={jobMode}
              setJobMode={setJobMode}
              jobMeta={jobMeta}
              setJobMeta={setJobMeta}
              resumeText={resumeText}
              setResumeText={setResumeText}
              resumeFile={resumeFile}
              setResumeFile={setResumeFile}
              resumeMode={resumeMode}
              setResumeMode={setResumeMode}
              urlImportEnabled={fixture.health.url_import?.enabled ?? null}
              allowedJobUrlDomains={fixture.health.url_import?.allowed_domains ?? []}
              limits={fixture.health.limits}
              onAnalyze={noop}
              onSaveForLater={() => void handleSaveForLater()}
              isSavingBookmark={isSavingBookmark}
              isProcessing={false}
              disabled={false}
            />

            <HumanReviewModal
              missingSkills={fixture.missingSkills}
              userNotes={userNotes}
              setUserNotes={setUserNotes}
              gapTriage={fixture.gapTriage}
              gapItems={fixture.gapItems}
              classifyNotes={classifyFromFixture}
              onSubmit={noop}
              isProcessing={false}
            />

            <ResultsDashboard
              result={fixture.result}
              originalResume={fixture.originalResume}
              isRerunning={false}
              roleTitle={fixture.jobMeta?.title ?? null}
              onStageUpdated={() => setJourneyRefreshToken((n) => n + 1)}
              onConfirmGapNote={noop}
            />
          </>
        )}

        {space === "journey" && (
          <JourneyView
            key={`journey-${mode}`}
            onCraftSavedChapter={(app) => {
              setJobText(app.job_text);
              setJobMode("text");
              setJobMeta({ title: app.title, company: "" });
              onSelectSpace("craft");
            }}
            onAddProofForSkill={(skill) => {
              setVaultDraftSkill(skill);
              onSelectSpace("vault");
            }}
            onNotify={pushToast}
            onJourneyChanged={() => setJourneyRefreshToken((n) => n + 1)}
            refreshToken={journeyRefreshToken}
          />
        )}

        {space === "vault" && (
          <VaultView
            key={`vault-${mode}`}
            initialDraftSkill={vaultDraftSkill}
            onClearInitialDraftSkill={() => setVaultDraftSkill(null)}
            onVaultChanged={() => setJourneyRefreshToken((n) => n + 1)}
          />
        )}

        {space === "insights" && (
          <InsightsView
            key={`insights-${mode}`}
            onNavigateSpace={onSelectSpace}
            refreshToken={journeyRefreshToken}
          />
        )}
        </section>
      </main>

      <ToastStack toasts={toasts} onDismiss={dismissToast} />
      <SettingsModal
        isOpen={settingsOpen}
        onClose={() => onSetSettingsOpen(false)}
        onSettingsSaved={noop}
      />
    </div>
  );
};

export const BreakUiHarness: React.FC = () => {
  const [initial] = useState(readInitialUrlState);
  const [mode, setMode] = useState<BreakMode>(initial.mode);
  const [space, setSpace] = useState<WorkspaceSpace>(initial.space);
  const [settingsOpen, setSettingsOpen] = useState<boolean>(initial.settingsOpen);

  const selectMode = (next: BreakMode) => {
    setMode(next);
    writeUrlParam("data", next, "live");
  };

  const selectSpace = useCallback((next: WorkspaceSpace) => {
    setSpace(next);
    writeUrlParam("space", next, "craft");
  }, []);

  const selectSettingsOpen = useCallback((next: boolean) => {
    setSettingsOpen(next);
    writeUrlParam("settings", next ? "1" : "0", "0");
  }, []);

  return (
    <>
      {mode === "live" ? (
        <App />
      ) : (
        <FixtureView
          key={mode}
          mode={mode}
          fixture={BREAK_FIXTURES[mode]}
          space={space}
          onSelectSpace={selectSpace}
          dir={initial.dir}
          settingsOpen={settingsOpen}
          onSetSettingsOpen={selectSettingsOpen}
        />
      )}

      <div
        role="group"
        aria-label="Break UI data fixture"
        style={{
          position: "fixed",
          bottom: "10px",
          left: "50%",
          transform: "translateX(-50%)",
          zIndex: 90,
          display: "flex",
          alignItems: "center",
          gap: "2px",
          padding: "3px",
          borderRadius: "9999px",
          backgroundColor: "#e5e7eb",
          border: "1px solid #d1d5db",
          boxShadow: "0 4px 12px rgba(0, 0, 0, 0.14)",
          fontFamily: "system-ui, -apple-system, BlinkMacSystemFont, 'Segoe UI', sans-serif",
          fontSize: "12px",
          lineHeight: 1.2,
          maxWidth: "calc(100vw - 16px)",
          overflowX: "auto",
          whiteSpace: "nowrap",
        }}
      >
        {BREAK_MODES.map((item) => {
          const active = mode === item.id;
          return (
            <button
              key={item.id}
              type="button"
              aria-pressed={active}
              onClick={() => selectMode(item.id)}
              style={{
                border: "none",
                borderRadius: "9999px",
                padding: "5px 10px",
                fontSize: "12px",
                fontWeight: active ? 600 : 500,
                color: active ? "#111827" : "#4b5563",
                backgroundColor: active ? "#ffffff" : "transparent",
                boxShadow: active ? "0 1px 2px rgba(0, 0, 0, 0.12)" : "none",
                cursor: "pointer",
                flexShrink: 0,
              }}
            >
              {item.label}
            </button>
          );
        })}
      </div>
    </>
  );
};

export default BreakUiHarness;
