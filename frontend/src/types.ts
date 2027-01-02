export type ApiErrorCode =
  | "INVALID_INPUT"
  | "UNAUTHORIZED"
  | "FORBIDDEN"
  | "NOT_FOUND"
  | "CONFLICT"
  | "PAYLOAD_TOO_LARGE"
  | "VALIDATION_ERROR"
  | "RATE_LIMITED"
  | "INTERNAL_ERROR"
  | "QUEUE_FULL"
  | "PIPELINE_TIMEOUT"
  | "URL_IMPORT_BLOCKED"
  | "PIPELINE_ERROR"
  | "UNSUPPORTED_FILE_TYPE"
  | "MISSING_JOB_DESCRIPTION"
  | "MISSING_RESUME"
  | "INVALID_SESSION_ID"
  | "INVALID_REVIEW_DECISIONS"
  | "INVALID_IDEMPOTENCY_KEY"
  | "IDEMPOTENCY_KEY_REUSED"
  | "IDEMPOTENCY_KEY_IN_FLIGHT"
  | "IDEMPOTENCY_OUTCOME_UNKNOWN"
  | "IDEMPOTENCY_PREVIOUSLY_FAILED"
  | "UNKNOWN_SESSION"
  | "UNKNOWN_ARTIFACT_KIND"
  | "ARTIFACT_NOT_AVAILABLE"
  | "UNKNOWN_APPLICATION"
  | "UNKNOWN_RUN"
  | "UNKNOWN_PROOF_ITEM"
  | "UNKNOWN_DEBRIEF"
  | "REGENERATE_RATE_LIMITED"
  | "ARTIFACT_REGEN_UNAVAILABLE"
  | "LICENSE_REQUIRED"
  | "LICENSE_INVALID"
  | "LICENSE_VERIFICATION_UNAVAILABLE"
  | "INVALID_LLM_PROVIDER"
  | "LLM_BASE_URL_BLOCKED";

export type LlmProviderId =
  | ""
  | "groq"
  | "gemini"
  | "openai"
  | "anthropic"
  | "openrouter"
  | "ollama"
  | "lmstudio";

export interface LicenseStatus {
  required: boolean;
  environment: "production" | "sandbox";
  organization_id: string;
  unlocked: boolean;
  status: string;
  message: string;
  display_key?: string | null;
  expires_at?: string | null;
  trial_runs_used: number;
  trial_runs_limit: number;
  trial_runs_remaining: number;
  checkout_url?: string | null;
}

export interface ApiErrorDetail {
  code: ApiErrorCode | string;
  message: string;
  details?: unknown;
}

export interface ApiErrorEnvelope {
  error: ApiErrorDetail;
  detail?: unknown;
}

export interface PaginationMeta {
  limit: number;
  offset: number;
  total_items: number;
  has_more: boolean;
}

export interface PaginatedApplicationsResponse {
  applications: ApplicationSummary[];
  pagination: PaginationMeta;
}

export type GapImportance = "critical" | "high" | "meaningful" | "preferred";
export type GapEvidenceTier = "stated" | "structural" | "inferred";
export type RemotePreference = "any" | "remote_only" | "hybrid_ok" | "onsite_ok";
export type TriageFlagKind = "no_sponsorship" | "geo_mismatch" | "blacklist_match";

export interface TriagePreferences {
  authorizedCountries: string[];
  needsSponsorship: boolean;
  remotePreference: RemotePreference;
  companyBlacklist: string[];
}

export interface TriageFlag {
  kind: TriageFlagKind;
  label: string;
  quote: string;
  detail: string;
}

export interface Step1DonePayload {
  session: string;
  missing_skills: string;
  gap_triage?: GapTriageItem[];
  triage_flags?: TriageFlag[];
  gap_items?: ServerGapItem[];
  posting_integrity?: PostingIntegrity;
}

export type PaperSize = "letter" | "a4";
export type LatexTemplate = "jake" | "r3sume-modern" | "r3sume-classic";

export interface Artifact {
  kind: "resume-pdf" | "cover-pdf" | "cover-tex" | "resume-docx" | "resume-tex" | "resume-html";
  filename: string;
  url: string;
}

/** MR2: one row of the deterministic requirement fit table (explained in code, never by a model). */
export interface RequirementMatch {
  requirement: string;
  status: "covered" | "partial" | "gap";
  evidence: string[];
  missing: string[];
  reason: string;
}

/** Round 13 (roadmap 12): one row of the deterministic Google XYZ bullet-impact audit (graded in code, never by a model). */
export interface BulletImpactRow {
  bullet: string;
  section: string;
  grade: "high" | "medium" | "low";
  verb: string | null;
  metrics: string[];
  reason: string;
}

/** Round 16: one row of the per-bullet provenance table (computed in code,
 *  never by a model) - which original bullet the optimized bullet came from
 *  and which measured outcomes a rewrite dropped. */
export interface BulletSourceRow {
  bullet: string;
  section: string;
  status: "unchanged" | "reworded" | "new" | "dropped";
  source: string | null;
  similarity: number;
  metrics: string[];
  dropped: string[];
  reason: string;
}

/** Posting integrity gate: one deterministic finding from the fetched or
 *  pasted job posting. The posting text was cleaned before any node read it;
 *  these rows are advisory evidence of what was removed or flagged. */
export interface PostingFinding {
  kind:
    | "hidden_html"
    | "invisible_unicode"
    | "instruction_line"
    | "hidden_url"
    | "homoglyph";
  detail: string;
  excerpt: string;
}

export interface PostingIntegrity {
  verdict: "clean" | "flagged";
  summary?: string;
  flags: PostingFinding[];
}

/** PDF text-layer gate: one deterministic check on a shipped PDF. */
export interface PdfCheck {
  target: "resume" | "cover";
  name: string;
  ok: boolean;
  detail: string;
}

/** Relevance-weighted trim suggestion: one line safe to cut on overflow. */
export interface TrimSuggestion {
  section: string;
  excerpt: string;
  reason: string;
}

export type CraftHintCategory =
  | "emoji"
  | "header_link"
  | "page_length"
  | "metric_coverage"
  | "jd_copy"
  | "vague_outcome"
  | "filler_trait"
  | "canonical_skill"
  | "filler_skill"
  | "unmirrored_skill"
  | "language_count"
  | "hygiene";

/** Deterministic resume craft coaching hint computed with zero LLM calls. */
export interface CraftHint {
  category: CraftHintCategory | string;
  label: string;
  detail: string;
  excerpt?: string;
}

/** Step 5: conservative classification of scanned job gaps. */
export interface GapTriageItem {
  skill: string;
  status: "rephrasable" | "needs_user_input";
  reason: string;
  importance?: GapImportance;
  evidence_tier?: GapEvidenceTier;
}

export type GapGroup = "tool" | "concept" | "general";

export interface ServerGapItem {
  label: string;
  group: GapGroup;
}

export type NoteLineClass = "experience" | "gap";

export interface ClassifiedNoteLine {
  index: number;
  raw: string;
  defaultClass: NoteLineClass;
  effectiveClass: NoteLineClass;
  overridden: boolean;
  matchedGapTools: string[];
  requiresTruthConfirmation: boolean;
}

export interface ReviewDecisions {
  confirmed_evidence: string[];
  kept_gaps: string[];
  declined_gaps: string[];
  raw_notes?: string;
}

export interface GapPotentialItem {
  skill: string;
  label: string;
  points: number;
  display: string;
  keywords?: string[];
}

export interface OptimizationResult {
  session: string;
  optimized_resume: string;
  cover_letter: string;
  interview_questions: string;
  ats_result: string;
  feedback: string;
  ats_percentage: number;
  llm_quality_score?: number;
  review_failed?: boolean;
  score_label?: string;
  polish_decision?: string;
  best_of_decision?: string;
  gap_triage?: GapTriageItem[];
  triage_flags?: TriageFlag[];
  unfilled_gaps?: string[];
  ats_ceiling?: number;
  ats_potential?: number;
  gap_potentials?: GapPotentialItem[];
  low_fit_warning?: boolean;
  prompt_prevention_failures?: { stage: string; terms: string[] }[];
  score: number;
  score_class: "good" | "warn" | "bad";
  weights: {
    ats: number;
    llm: number;
  };
  artifacts: Artifact[];
  status: string;
  /** QW3: what the deterministic integrity scrubber removed, with reasons. */
  removals?: string[];
  /** QW3: metric-shaped numbers still in the draft that the evidence lacks. */
  unevidenced_metrics?: string[];
  /** Live run 22e943c6: the same scan for the COVER letter - fabricated
   *  numbers the letter coined that no input contains. */
  cover_letter_metrics?: string[];
  /** Unevidenced tool names removed from the cover letter (run 4afa44cb). */
  cover_letter_unevidenced_tools?: string[];
  /** QW2: requests the writer declined because the evidence doesn't back them. */
  declined_requests?: string[];
  /** Posting integrity gate: hidden/invisible/instruction-shaped content found
   *  in the job posting and removed before analysis. */
  job_posting_findings?: PostingFinding[];
  posting_integrity?: PostingIntegrity;
  /** 1-page containment: set when the resume still exceeds one page after
   *  every compaction tier. */
  page_overflow_warning?: string;
  target_pages?: number;
  input_pages?: number;
  page_target_expanded?: boolean;
  /** PDF text-layer gate: what an ATS parser reads back from the shipped
   *  resume + cover letter (empty pages, CID damage, ASCII dates, literals). */
  pdf_checks?: PdfCheck[];
  /** Relevance-weighted trim suggestions: the five cheapest lines to cut when
   *  the resume still overflows one page, each with a deterministic reason. */
  trim_suggestions?: TrimSuggestion[];
  /** QW1: per-node prompt fingerprints (e.g. { improver: "improver@2" }). */
  prompt_versions?: Record<string, string>;
  /** MR2: deterministic requirement fit rows (covered/partial/gap + reasons). */
  requirement_matches?: RequirementMatch[];
  /** Round 13: deterministic Google XYZ bullet-impact audit rows (high/medium/low + reasons). */
  bullet_impact?: BulletImpactRow[];
  /** Round 16: per-bullet provenance rows (unchanged/reworded/new/dropped + dropped metrics). */
  bullet_sources?: BulletSourceRow[];
  /** Round 14: the resolved resume look (classic | serif | modern) the
   *  shipped PDF was rendered with. The LaTeX/xhtml2pdf paths ignore it
   *  and print the classic look (render_engine disambiguates). */
  resume_theme?: string;
  paper_size?: PaperSize;
  latex_template?: LatexTemplate;
  /** BB1 Phase B (PB3): the PARSED original resume, echoed server-side when
   *  the request opts in (include_diff=original) - powers DiffView for
   *  uploads; paste mode falls back to the client-held text. */
  original_resume?: string;
  /** MR5: per-task token accounting, keys matching the prompt_versions
   *  stamps (scanner/improver/reviewer/ats-semantic/polisher/cover-letter/
   *  interview-prep). Empty when the run produced no per-task attribution
   *  (fakes that bypass the callback layer). */
  task_usage?: Record<
    string,
    { prompt_tokens: number; completion_tokens: number; total_tokens: number; llm_calls: number }
  >;
  application_id?: number | null;
  vault_sources?: VaultSourceRef[];
  bullet_talking_points?: BulletTalkingPoint[];
  prose_guard_hits?: ProseGuardHit[];
  craft_hints?: CraftHint[];
}

export type PipelineStage =
  | "idle"
  | "step1_running"
  | "step1_review"
  | "step2_running"
  | "step2_done";

/** BB1: one application in the persistent profile store (summary shape). */
export interface ApplicationSummary {
  id: number;
  title: string;
  status: string;
  note?: string;
  company_values?: string;
  applied_at?: number | null;
  created_at: number;
  updated_at: number;
  attempts: number;
  best_score: number | null;
  last_run_at: number | null;
}

/** BB1: one recorded optimization attempt under an application. */
export interface ApplicationRun {
  id: number;
  session: string;
  score: number;
  ats_percentage: number;
  llm_score: number;
  review_failed: number;
  created_at: number;
  result: OptimizationResult | null;
}

/** BB1: an application with all of its runs (detail shape). */
export interface ApplicationDetail {
  id: number;
  title: string;
  status: string;
  note?: string;
  company_values?: string;
  applied_at?: number | null;
  created_at: number;
  updated_at: number;
  attempts?: number;
  best_score?: number | null;
  last_run_at?: number | null;
  job_text: string;
  resume_text: string;
  cover_letter_text?: string;
  artifact_paths?: Artifact[];
  runs: ApplicationRun[];
}

export type StoryLens = "" | "success" | "failure" | "leadership" | "brag";

export type DebriefQuestionCategory =
  | "technical"
  | "behavioral"
  | "system_design"
  | "domain"
  | "curveball";

export interface DebriefQuestionEntry {
  id: string;
  prompt: string;
  category: DebriefQuestionCategory;
  stumped_me: boolean;
  my_answer: string;
  better_next_time: string;
  tags: string[];
}

export interface InterviewDebrief {
  id: number;
  application_id: number;
  round_label: string;
  interviewed_at: number | null;
  interviewer_names: string;
  raw_thoughts: string;
  questions: DebriefQuestionEntry[];
  landed_vault_ids: number[];
  flat_vault_ids: number[];
  next_step_note: string;
  created_at: number;
  updated_at: number;
}

export interface DebriefCreatePayload {
  round_label?: string;
  interviewed_at?: number | null;
  interviewer_names?: string;
  raw_thoughts?: string;
  questions?: DebriefQuestionEntry[];
  landed_vault_ids?: number[];
  flat_vault_ids?: number[];
  next_step_note?: string;
}

export type DebriefUpdatePayload = Partial<DebriefCreatePayload>;

export interface QuestionBankItem extends DebriefQuestionEntry {
  debrief_id: number;
  application_id: number;
  application_title: string;
  round_label: string;
  interviewed_at: number | null;
  updated_at: number;
}

export interface QuestionBankResponse {
  questions: QuestionBankItem[];
}

export type WorkspaceSpace = "craft" | "journey" | "vault" | "insights";

export type InsightsRange = "30d" | "90d" | "6m" | "1y" | "all";
export type InsightsBucket = "week" | "month" | "quarter" | "year";

export interface MetricDelta {
  diff: number | null;
  pct: number | null;
}

export type FunnelDiagnosticStage =
  | "insufficient_data"
  | "targeting_or_resume"
  | "screen_to_onsite"
  | "onsite_to_offer"
  | "healthy";

export interface FunnelDiagnostic {
  stage: FunnelDiagnosticStage;
  headline: string;
  explanation: string;
  next_action_label: string;
  next_action_target: "craft" | "triage" | "question_bank" | "vault" | "journey";
}

export interface InsightsDeltas {
  tailored: MetricDelta;
  applied: MetricDelta;
  interviewing: MetricDelta;
  offers: MetricDelta;
  brag_entries: MetricDelta;
  median_ats_score: MetricDelta;
}

export interface InsightsTotals {
  tailored: number;
  applied: number;
  interviewing: number;
  offers: number;
  debriefs_logged: number;
  brag_entries: number;
  median_ats_score: number | null;
  deltas: InsightsDeltas;
}

export interface ActivityBucketPoint {
  key: string;
  label: string;
  tailored: number;
  applied: number;
  interviewing: number;
  brag_entries: number;
}

export interface ScoreTrendPoint {
  key: string;
  label: string;
  avg_ats: number | null;
  avg_score: number | null;
  run_count: number;
}

export interface FunnelStep {
  stage: "tailored" | "applied" | "interviewing" | "offer";
  label: string;
  count: number;
  conversion_from_prev: number | null;
}

export interface QuestionBreakdownItem {
  category: string;
  label: string;
  total: number;
  stumped_count: number;
  recovered_count: number;
}

export interface VaultByLensCounts {
  brag: number;
  success: number;
  failure: number;
  leadership: number;
  general: number;
}

export interface InsightsAnalyticsResponse {
  range: InsightsRange;
  bucket: InsightsBucket;
  period_labels: string[];
  totals: InsightsTotals;
  activity_series: ActivityBucketPoint[];
  score_trend: ScoreTrendPoint[];
  funnel_steps: FunnelStep[];
  diagnostic: FunnelDiagnostic;
  question_breakdown: QuestionBreakdownItem[];
  vault_by_lens: VaultByLensCounts;
}

export type ChapterStage =
  | "saved"
  | "tailored"
  | "applied"
  | "interviewing"
  | "offer"
  | "archived";

export interface ProofItem {
  id: number;
  title: string;
  story: string;
  skills: string[];
  story_lens?: StoryLens;
  happened_at?: number | null;
  project_tag?: string;
  evidence_url?: string;
  source_app_id: number | null;
  created_at: number;
  updated_at: number;
}

export interface VaultMatchHit {
  item: ProofItem;
  matched_gaps: string[];
}

export interface WeeklyEffort {
  crafted_7d: number;
  applied_7d: number;
  stories_total: number;
  active_chapters: number;
}

export interface StageCounts {
  saved: number;
  tailored: number;
  applied: number;
  interviewing: number;
  offer: number;
  archived: number;
}

export interface FieldGapInsight {
  skill: string;
  role_count: number;
  example_roles: string[];
  covered_in_vault: boolean;
}

export interface OverdueFollowup {
  application_id: number;
  title: string;
  applied_at: number;
  days_since_applied: number;
  note: string;
}

export interface FunnelConversion {
  tailored: number;
  applied: number;
  interviewing: number;
  offer: number;
  tailored_to_applied: number | null;
  applied_to_interviewing: number | null;
  interviewing_to_offer: number | null;
}

export interface JourneyInsights {
  weekly_effort: WeeklyEffort;
  stage_counts: StageCounts;
  field_gaps: FieldGapInsight[];
  overdue_followups?: OverdueFollowup[];
  funnel?: FunnelConversion;
  diagnostic?: FunnelDiagnostic;
}

export interface BulletTalkingPoint {
  bullet_excerpt: string;
  talking_point: string;
}

export interface VaultSourceRef {
  id: number;
  title: string;
  skills: string[];
}

export interface ProseGuardHit {
  stage: string;
  terms: string[];
}

export interface RunStatusSnapshot {
  session: string;
  status: string;
  step: string;
  error: string;
  missing_skills: string;
  result: OptimizationResult | null;
  created_at: number;
  updated_at: number;
}

export interface ResumeProfile {
  id: number;
  name: string;
  target_role: string;
  resume_text: string;
  is_default: boolean;
  snapshot_count: number;
  created_at: number;
  updated_at: number;
}

export interface ResumeProfileCreatePayload {
  name: string;
  target_role?: string;
  resume_text: string;
  is_default?: boolean;
  snapshot_label?: string;
}

export interface ResumeProfileUpdatePayload {
  name?: string;
  target_role?: string;
  resume_text?: string;
  is_default?: boolean;
  create_snapshot?: boolean;
  snapshot_label?: string;
}

export interface ResumeProfileSnapshot {
  id: number;
  profile_id: number;
  label: string;
  resume_text: string;
  created_at: number;
}

export interface ResumeProfileSnapshotCreatePayload {
  label?: string;
  resume_text?: string;
}

export type GapPlanStatus = "planned" | "in_progress" | "completed";

export interface GapMilestone {
  id: string;
  label: string;
  done: boolean;
}

export interface GapPlan {
  id: number;
  skill: string;
  project_title: string;
  milestones: GapMilestone[];
  status: GapPlanStatus;
  graduated_proof_id: number | null;
  evidence_url: string;
  created_at: number;
  updated_at: number;
}

export interface GapPlanCreatePayload {
  skill: string;
  project_title: string;
  milestones?: GapMilestone[];
  status?: GapPlanStatus;
  evidence_url?: string;
}

export interface GapPlanUpdatePayload {
  skill?: string;
  project_title?: string;
  milestones?: GapMilestone[];
  status?: GapPlanStatus;
  evidence_url?: string;
}

export interface GapPlanGraduatePayload {
  title?: string;
  story?: string;
  project_tag?: string;
  evidence_url?: string;
}

export interface GapPlanGraduateResult {
  plan: GapPlan;
  proof_item: ProofItem;
  created: boolean;
}
