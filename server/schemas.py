"""Typed HTTP/SSE API contracts for the Canto server boundary.

Imports only stdlib and ``pydantic`` so boundary validation and response serialization
stay independent of LangGraph/FastAPI internals.
"""

from __future__ import annotations

from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, Field, field_validator


ErrorCode = Literal[
    "INVALID_INPUT",
    "UNAUTHORIZED",
    "FORBIDDEN",
    "NOT_FOUND",
    "CONFLICT",
    "PAYLOAD_TOO_LARGE",
    "VALIDATION_ERROR",
    "RATE_LIMITED",
    "INTERNAL_ERROR",
    "QUEUE_FULL",
    "PIPELINE_TIMEOUT",
    "URL_IMPORT_BLOCKED",
    "PIPELINE_ERROR",
    "UNSUPPORTED_FILE_TYPE",
    "MISSING_JOB_DESCRIPTION",
    "MISSING_RESUME",
    "INVALID_SESSION_ID",
    "INVALID_REVIEW_DECISIONS",
    "INVALID_IDEMPOTENCY_KEY",
    "IDEMPOTENCY_KEY_REUSED",
    "IDEMPOTENCY_KEY_IN_FLIGHT",
    "IDEMPOTENCY_OUTCOME_UNKNOWN",
    "IDEMPOTENCY_PREVIOUSLY_FAILED",
    "UNKNOWN_SESSION",
    "UNKNOWN_ARTIFACT_KIND",
    "ARTIFACT_NOT_AVAILABLE",
    "UNKNOWN_APPLICATION",
    "UNKNOWN_RUN",
    "UNKNOWN_PROOF_ITEM",
    "UNKNOWN_DEBRIEF",
    "UNKNOWN_PROFILE",
    "UNKNOWN_GAP_PLAN",
    "REGENERATE_RATE_LIMITED",
    "ARTIFACT_REGEN_UNAVAILABLE",
    "LICENSE_REQUIRED",
    "LICENSE_INVALID",
    "LICENSE_VERIFICATION_UNAVAILABLE",
    "INVALID_LLM_PROVIDER",
    "LLM_BASE_URL_BLOCKED",
]

ApplicationStatusFilter = Literal[
    "saved",
    "tailored",
    "applied",
    "interviewing",
    "offer",
    "archived",
    "active",
    "rejected",
]

StoryLens = Literal["", "success", "failure", "leadership", "brag"]
PaperSize = Literal["letter", "a4"]
LatexTemplate = Literal["jake", "r3sume-modern", "r3sume-classic"]
RemotePreference = Literal["any", "remote_only", "hybrid_ok", "onsite_ok"]


class TriagePreferencesModel(BaseModel):
    """Optional local pre-craft triage preferences forwarded on Step 1."""

    authorized_countries: list[str] = Field(default_factory=list, max_length=30)
    needs_sponsorship: bool = False
    remote_preference: RemotePreference = "any"
    company_blacklist: list[str] = Field(default_factory=list, max_length=50)

    @field_validator("authorized_countries")
    @classmethod
    def _validate_countries(cls, items: list[str]) -> list[str]:
        for idx, val in enumerate(items):
            if len((val or "").strip()) > 60:
                raise ValueError(f"authorized_countries[{idx}] exceeds the 60 character limit.")
        return items

    @field_validator("company_blacklist")
    @classmethod
    def _validate_blacklist(cls, items: list[str]) -> list[str]:
        for idx, val in enumerate(items):
            if len((val or "").strip()) > 80:
                raise ValueError(f"company_blacklist[{idx}] exceeds the 80 character limit.")
        return items


class APIErrorDetail(BaseModel):
    """Machine-readable error object carried inside every JSON error response."""

    code: str
    message: str
    details: Any = None


class APIErrorEnvelope(BaseModel):
    """Unified JSON error envelope; keeps ``detail`` for FastAPI client compatibility."""

    error: APIErrorDetail
    detail: Any = None


class UrlImportConfig(BaseModel):
    model_config = ConfigDict(extra="ignore")

    enabled: bool
    allowed_domains: list[str]


class EdgeLimits(BaseModel):
    model_config = ConfigDict(extra="ignore")

    resume_chars: int
    job_chars: int
    notes_chars: int
    pipeline_timeout_seconds: int


class LicenseHealthSummary(BaseModel):
    model_config = ConfigDict(extra="ignore")

    required: bool
    trial_runs_limit: int
    checkout_url: str | None = None
    organization_id: str
    environment: Literal["production", "sandbox"]


class LlmHealthSummary(BaseModel):
    model_config = ConfigDict(extra="ignore")

    default_provider: str
    local_providers_enabled: bool
    supported_providers: list[str]


class StorageHealthSummary(BaseModel):
    model_config = ConfigDict(extra="ignore")

    profile_enabled: bool
    mode: Literal["local_sqlite", "stateless"]


class HealthResponse(BaseModel):
    model_config = ConfigDict(extra="ignore")

    ok: bool | None
    message: str
    url_import: UrlImportConfig
    limits: EdgeLimits
    license: LicenseHealthSummary | None = None
    llm: LlmHealthSummary | None = None
    storage: StorageHealthSummary | None = None


class LicenseValidateRequest(BaseModel):
    license_key: str = Field(..., min_length=1, max_length=256)

    @field_validator("license_key")
    @classmethod
    def _strip_license_key(cls, value: str) -> str:
        trimmed = value.strip()
        if not trimmed:
            raise ValueError("license_key must not be empty.")
        return trimmed


class LicenseStatusResponse(BaseModel):
    model_config = ConfigDict(extra="ignore")

    required: bool
    environment: Literal["production", "sandbox"]
    organization_id: str
    unlocked: bool
    status: str
    message: str
    display_key: str | None = None
    expires_at: str | None = None
    trial_runs_used: int
    trial_runs_limit: int
    trial_runs_remaining: int
    checkout_url: str | None = None


class ClassifyNotesRequest(BaseModel):
    free_text: str = ""
    chip_labels: list[str] = Field(default_factory=list)
    overrides: dict[str, Literal["experience", "gap"]] = Field(default_factory=dict)

    @field_validator("chip_labels")
    @classmethod
    def _validate_chip_labels(cls, labels: list[str]) -> list[str]:
        for idx, item in enumerate(labels):
            if len(item) > 300:
                raise ValueError(
                    f"chip_labels[{idx}] exceeds the 300 character limit."
                )
        return labels

    @field_validator("overrides")
    @classmethod
    def _validate_override_keys(
        cls, overrides: dict[str, Literal["experience", "gap"]]
    ) -> dict[str, Literal["experience", "gap"]]:
        for key in overrides:
            if not (key.isascii() and key.isdigit()):
                raise ValueError(
                    f"Invalid override index {key!r}: must be a non-negative integer."
                )
        return overrides


class ClassifiedNoteLineModel(BaseModel):
    model_config = ConfigDict(extra="ignore")

    index: int
    raw: str
    defaultClass: Literal["experience", "gap"]
    effectiveClass: Literal["experience", "gap"]
    overridden: bool
    matchedGapTools: list[str]
    requiresTruthConfirmation: bool


class ClassifyNotesResponse(BaseModel):
    model_config = ConfigDict(extra="ignore")

    lines: list[ClassifiedNoteLineModel]


class RunStatusResponse(BaseModel):
    model_config = ConfigDict(extra="ignore")

    session: str
    status: str
    step: str = ""
    error: str = ""
    missing_skills: str = ""
    result: dict[str, Any] | None = None
    created_at: float
    updated_at: float


class PaginationMeta(BaseModel):
    model_config = ConfigDict(extra="ignore")

    limit: int
    offset: int
    total_items: int
    has_more: bool


class ApplicationSummaryResponse(BaseModel):
    model_config = ConfigDict(extra="ignore")

    id: int
    title: str
    status: str
    note: str = ""
    company_values: str = ""
    applied_at: float | None = None
    created_at: float
    updated_at: float
    attempts: int
    best_score: float | None = None
    last_run_at: float | None = None


class ApplicationListResponse(BaseModel):
    model_config = ConfigDict(extra="ignore")

    applications: list[ApplicationSummaryResponse]
    pagination: PaginationMeta


class ArtifactRefResponse(BaseModel):
    model_config = ConfigDict(extra="ignore")

    kind: str
    filename: str = ""
    url: str = ""


class ApplicationRunResponse(BaseModel):
    model_config = ConfigDict(extra="ignore")

    id: int
    application_id: int | None = None
    session: str
    score: float
    ats_percentage: float
    llm_score: float
    review_failed: int
    result: dict[str, Any] | None = None
    created_at: float
    updated_at: float | None = None


class ApplicationDetailResponse(BaseModel):
    """Public application detail view; strips internal ``jd_hash`` and ``resume_hash``."""

    model_config = ConfigDict(extra="ignore")

    id: int
    title: str
    status: str
    note: str = ""
    company_values: str = ""
    applied_at: float | None = None
    job_text: str
    resume_text: str
    cover_letter_text: str = ""
    artifact_paths: list[ArtifactRefResponse] = Field(default_factory=list)
    created_at: float
    updated_at: float
    runs: list[ApplicationRunResponse] = Field(default_factory=list)


class CreateApplicationRequest(BaseModel):
    """Bookmark-first application creation payload."""

    title: str | None = Field(default=None, max_length=120)
    job_text: str
    note: str = Field(default="", max_length=1000)

    @field_validator("job_text")
    @classmethod
    def _validate_job_text(cls, value: str) -> str:
        if not (value or "").strip():
            raise ValueError("job_text cannot be empty.")
        return value


class UpdateApplicationRequest(BaseModel):
    """Partial application stage, personal note, and/or company values update."""

    status: ApplicationStatusFilter | None = None
    note: str | None = Field(default=None, max_length=1000)
    company_values: str | None = Field(default=None, max_length=1500)


class DeleteApplicationResponse(BaseModel):
    model_config = ConfigDict(extra="ignore")

    deleted: int


class DeleteAllDataResponse(BaseModel):
    model_config = ConfigDict(extra="ignore")

    applications: int
    proof_items: int = 0
    ledger_rows: int
    checkpoint_threads: int
    artifact_dirs: int


class WeeklyEffortResponse(BaseModel):
    model_config = ConfigDict(extra="ignore")

    crafted_7d: int
    applied_7d: int
    stories_total: int
    active_chapters: int


class StageCountsResponse(BaseModel):
    model_config = ConfigDict(extra="ignore")

    saved: int
    tailored: int
    applied: int
    interviewing: int
    offer: int
    archived: int


class FieldGapInsightResponse(BaseModel):
    model_config = ConfigDict(extra="ignore")

    skill: str
    role_count: int
    example_roles: list[str] = Field(default_factory=list)
    covered_in_vault: bool


class OverdueFollowupResponse(BaseModel):
    model_config = ConfigDict(extra="ignore")

    application_id: int
    title: str
    applied_at: float
    days_since_applied: int
    note: str = ""


class FunnelConversionResponse(BaseModel):
    model_config = ConfigDict(extra="ignore")

    tailored: int = 0
    applied: int = 0
    interviewing: int = 0
    offer: int = 0
    tailored_to_applied: float | None = None
    applied_to_interviewing: float | None = None
    interviewing_to_offer: float | None = None


class JourneyInsightsResponse(BaseModel):
    model_config = ConfigDict(extra="ignore")

    weekly_effort: WeeklyEffortResponse
    stage_counts: StageCountsResponse
    field_gaps: list[FieldGapInsightResponse] = Field(default_factory=list)
    overdue_followups: list[OverdueFollowupResponse] = Field(default_factory=list)
    funnel: FunnelConversionResponse = Field(default_factory=FunnelConversionResponse)
    diagnostic: FunnelDiagnosticResponse | None = None


def _validate_trimmed_text(value: str, field_name: str, *, max_length: int) -> str:
    cleaned = (value or "").strip()
    if not cleaned:
        raise ValueError(f"{field_name} cannot be empty.")
    if len(cleaned) > max_length:
        raise ValueError(f"{field_name} exceeds the {max_length} character limit.")
    return cleaned


def _validate_skills_list(skills: list[str]) -> list[str]:
    for idx, item in enumerate(skills):
        if len((item or "").strip()) > 120:
            raise ValueError(f"skills[{idx}] exceeds the 120 character limit.")
    return skills


_MAX_SQLITE_INT = (1 << 63) - 1


def _validate_evidence_url(value: str | None) -> str:
    if value is None:
        return ""
    trimmed = value.strip()
    if not trimmed:
        return ""
    if len(trimmed) > 500:
        raise ValueError("evidence_url must be 500 characters or fewer.")
    if "\\" in trimmed or any(ch.isspace() or ord(ch) < 32 or (127 <= ord(ch) <= 159) for ch in trimmed):
        raise ValueError("evidence_url must not contain whitespace, backslashes, or control characters.")
    from urllib.parse import urlsplit
    parts = urlsplit(trimmed)
    if parts.scheme.lower() != "https" or not parts.hostname:
        raise ValueError("evidence_url must be a valid https:// URL.")
    if parts.username is not None or parts.password is not None:
        raise ValueError("evidence_url must not include embedded credentials.")
    try:
        _ = parts.port
    except ValueError:
        raise ValueError("evidence_url contains an invalid port.") from None
    return trimmed


class ProofItemCreateRequest(BaseModel):
    """Create a reusable Proof Vault story."""

    title: str
    story: str
    skills: list[str] = Field(default_factory=list, max_length=20)
    story_lens: StoryLens = ""
    happened_at: float | None = Field(default=None, gt=0)
    project_tag: str = Field(default="", max_length=60)
    evidence_url: str = Field(default="", max_length=500)
    source_app_id: int | None = Field(default=None, ge=1, le=_MAX_SQLITE_INT)

    @field_validator("title")
    @classmethod
    def _validate_title(cls, value: str) -> str:
        return _validate_trimmed_text(value, "title", max_length=120)

    @field_validator("story")
    @classmethod
    def _validate_story(cls, value: str) -> str:
        return _validate_trimmed_text(value, "story", max_length=4000)

    @field_validator("skills")
    @classmethod
    def _validate_skills(cls, skills: list[str]) -> list[str]:
        return _validate_skills_list(skills)

    @field_validator("project_tag", mode="before")
    @classmethod
    def _validate_project_tag(cls, value: object) -> object:
        if isinstance(value, str):
            return value.strip()
        return value

    @field_validator("evidence_url")
    @classmethod
    def _validate_url(cls, value: str) -> str:
        return _validate_evidence_url(value)


class ProofItemUpdateRequest(BaseModel):
    """Partially update an existing Proof Vault story."""

    title: str | None = None
    story: str | None = None
    skills: list[str] | None = Field(default=None, max_length=20)
    story_lens: StoryLens | None = None
    happened_at: float | None = Field(default=None, gt=0)
    project_tag: str | None = Field(default=None, max_length=60)
    evidence_url: str | None = Field(default=None, max_length=500)
    source_app_id: int | None = Field(default=None, ge=1, le=_MAX_SQLITE_INT)

    @field_validator("title")
    @classmethod
    def _validate_title(cls, value: str | None) -> str | None:
        if value is None:
            return None
        return _validate_trimmed_text(value, "title", max_length=120)

    @field_validator("story")
    @classmethod
    def _validate_story(cls, value: str | None) -> str | None:
        if value is None:
            return None
        return _validate_trimmed_text(value, "story", max_length=4000)

    @field_validator("skills")
    @classmethod
    def _validate_skills(cls, skills: list[str] | None) -> list[str] | None:
        if skills is None:
            return None
        return _validate_skills_list(skills)

    @field_validator("project_tag", mode="before")
    @classmethod
    def _validate_project_tag(cls, value: object) -> object:
        if isinstance(value, str):
            return value.strip()
        return value

    @field_validator("evidence_url")
    @classmethod
    def _validate_url(cls, value: str | None) -> str | None:
        if value is None:
            return None
        return _validate_evidence_url(value)


class ProofItemResponse(BaseModel):
    model_config = ConfigDict(extra="ignore")

    id: int
    title: str
    story: str
    skills: list[str] = Field(default_factory=list)
    story_lens: StoryLens = ""
    happened_at: float | None = None
    project_tag: str = ""
    evidence_url: str = ""
    source_app_id: int | None = None
    created_at: float
    updated_at: float


class ProofItemListResponse(BaseModel):
    model_config = ConfigDict(extra="ignore")

    items: list[ProofItemResponse]


class DeleteProofItemResponse(BaseModel):
    model_config = ConfigDict(extra="ignore")

    deleted: int


DebriefQuestionCategory = Literal[
    "technical",
    "behavioral",
    "system_design",
    "domain",
    "curveball",
]


class DebriefQuestionEntryModel(BaseModel):
    model_config = ConfigDict(extra="ignore")

    id: str = Field(default="", max_length=64)
    prompt: str = Field(..., min_length=1, max_length=500)
    category: DebriefQuestionCategory = "technical"
    stumped_me: bool = False
    my_answer: str = Field(default="", max_length=2000)
    better_next_time: str = Field(default="", max_length=2000)
    tags: list[str] = Field(default_factory=list, max_length=8)

    @field_validator("prompt")
    @classmethod
    def _strip_prompt(cls, value: str) -> str:
        trimmed = value.strip()
        if not trimmed:
            raise ValueError("Question prompt must not be empty.")
        return trimmed


class DebriefCreateRequest(BaseModel):
    round_label: str = Field(default="", max_length=80)
    interviewed_at: float | None = None
    interviewer_names: str = Field(default="", max_length=200)
    raw_thoughts: str = Field(default="", max_length=6000)
    questions: list[DebriefQuestionEntryModel] = Field(default_factory=list, max_length=30)
    landed_vault_ids: list[int] = Field(default_factory=list, max_length=30)
    flat_vault_ids: list[int] = Field(default_factory=list, max_length=30)
    next_step_note: str = Field(default="", max_length=600)


class DebriefUpdateRequest(BaseModel):
    round_label: str | None = Field(default=None, max_length=80)
    interviewed_at: float | None = None
    interviewer_names: str | None = Field(default=None, max_length=200)
    raw_thoughts: str | None = Field(default=None, max_length=6000)
    questions: list[DebriefQuestionEntryModel] | None = Field(default=None, max_length=30)
    landed_vault_ids: list[int] | None = Field(default=None, max_length=30)
    flat_vault_ids: list[int] | None = Field(default=None, max_length=30)
    next_step_note: str | None = Field(default=None, max_length=600)


class InterviewDebriefResponse(BaseModel):
    model_config = ConfigDict(extra="ignore")

    id: int
    application_id: int
    round_label: str
    interviewed_at: float | None = None
    interviewer_names: str
    raw_thoughts: str
    questions: list[DebriefQuestionEntryModel] = Field(default_factory=list)
    landed_vault_ids: list[int] = Field(default_factory=list)
    flat_vault_ids: list[int] = Field(default_factory=list)
    next_step_note: str
    created_at: float
    updated_at: float


class DebriefListResponse(BaseModel):
    model_config = ConfigDict(extra="ignore")

    debriefs: list[InterviewDebriefResponse]


class DeleteDebriefResponse(BaseModel):
    model_config = ConfigDict(extra="ignore")

    deleted: bool


class QuestionBankItemResponse(BaseModel):
    model_config = ConfigDict(extra="ignore")

    debrief_id: int
    application_id: int
    application_title: str
    round_label: str
    interviewed_at: float | None = None
    updated_at: float
    id: str
    prompt: str
    category: DebriefQuestionCategory
    stumped_me: bool
    my_answer: str
    better_next_time: str
    tags: list[str] = Field(default_factory=list)


class QuestionBankResponse(BaseModel):
    model_config = ConfigDict(extra="ignore")

    questions: list[QuestionBankItemResponse]


class WorkspaceBackupImportSummaryResponse(BaseModel):
    model_config = ConfigDict(extra="ignore")

    applications_added: int
    proof_items_added: int
    debriefs_added: int


class VaultMatchRequest(BaseModel):
    gap_labels: list[str] = Field(default_factory=list, max_length=100)

    @field_validator("gap_labels")
    @classmethod
    def _validate_gap_labels(cls, labels: list[str]) -> list[str]:
        for idx, item in enumerate(labels):
            if len(item) > 300:
                raise ValueError(
                    f"gap_labels[{idx}] exceeds the 300 character limit."
                )
        return labels


class VaultMatchItemResponse(BaseModel):
    model_config = ConfigDict(extra="ignore")

    item: ProofItemResponse
    matched_gaps: list[str] = Field(default_factory=list)


class VaultMatchResponse(BaseModel):
    model_config = ConfigDict(extra="ignore")

    matches: list[VaultMatchItemResponse]


InsightsRange = Literal["30d", "90d", "6m", "1y", "all"]
InsightsBucket = Literal["week", "month", "quarter", "year"]
FunnelDiagnosticStage = Literal[
    "insufficient_data",
    "targeting_or_resume",
    "screen_to_onsite",
    "onsite_to_offer",
    "healthy",
]


class MetricDeltaResponse(BaseModel):
    model_config = ConfigDict(extra="ignore")

    diff: float | None = None
    pct: float | None = None


class InsightsDeltasResponse(BaseModel):
    model_config = ConfigDict(extra="ignore")

    tailored: MetricDeltaResponse
    applied: MetricDeltaResponse
    interviewing: MetricDeltaResponse
    offers: MetricDeltaResponse
    brag_entries: MetricDeltaResponse
    median_ats_score: MetricDeltaResponse


class InsightsTotalsResponse(BaseModel):
    model_config = ConfigDict(extra="ignore")

    tailored: int = 0
    applied: int = 0
    interviewing: int = 0
    offers: int = 0
    debriefs_logged: int = 0
    brag_entries: int = 0
    median_ats_score: float | None = None
    deltas: InsightsDeltasResponse


class ActivityBucketPointResponse(BaseModel):
    model_config = ConfigDict(extra="ignore")

    key: str
    label: str
    tailored: int = 0
    applied: int = 0
    interviewing: int = 0
    brag_entries: int = 0


class ScoreTrendPointResponse(BaseModel):
    model_config = ConfigDict(extra="ignore")

    key: str
    label: str
    avg_ats: float | None = None
    avg_score: float | None = None
    run_count: int = 0


class FunnelStepResponse(BaseModel):
    model_config = ConfigDict(extra="ignore")

    stage: Literal["tailored", "applied", "interviewing", "offer"]
    label: str
    count: int = 0
    conversion_from_prev: float | None = None


class FunnelDiagnosticResponse(BaseModel):
    model_config = ConfigDict(extra="ignore")

    stage: FunnelDiagnosticStage
    headline: str
    explanation: str
    next_action_label: str
    next_action_target: Literal["craft", "triage", "question_bank", "vault", "journey"]


class QuestionBreakdownItemResponse(BaseModel):
    model_config = ConfigDict(extra="ignore")

    category: str
    label: str
    total: int = 0
    stumped_count: int = 0
    recovered_count: int = 0


class VaultByLensCountsResponse(BaseModel):
    model_config = ConfigDict(extra="ignore")

    brag: int = 0
    success: int = 0
    failure: int = 0
    leadership: int = 0
    general: int = 0


class InsightsAnalyticsResponse(BaseModel):
    model_config = ConfigDict(extra="ignore")

    range: InsightsRange
    bucket: InsightsBucket
    period_labels: list[str] = Field(default_factory=list)
    totals: InsightsTotalsResponse
    activity_series: list[ActivityBucketPointResponse] = Field(default_factory=list)
    score_trend: list[ScoreTrendPointResponse] = Field(default_factory=list)
    funnel_steps: list[FunnelStepResponse] = Field(default_factory=list)
    diagnostic: FunnelDiagnosticResponse
    question_breakdown: list[QuestionBreakdownItemResponse] = Field(default_factory=list)
    vault_by_lens: VaultByLensCountsResponse


ReviewPacketMode = Literal["self_review", "promotion_packet", "quarterly_summary"]


class ReviewPacketProofItemInput(BaseModel):
    model_config = ConfigDict(extra="ignore")

    id: int | None = None
    title: str = Field(default="", max_length=120)
    story: str = Field(default="", max_length=4000)
    skills: list[str] = Field(default_factory=list, max_length=20)
    story_lens: StoryLens = ""
    happened_at: float | None = Field(default=None, gt=0)
    project_tag: str = Field(default="", max_length=60)
    evidence_url: str = Field(default="", max_length=500)
    created_at: float | None = Field(default=None, ge=0)


class ReviewPacketRequest(BaseModel):
    model_config = ConfigDict(extra="ignore")

    mode: ReviewPacketMode = "self_review"
    date_from: float | None = Field(default=None, gt=0)
    date_to: float | None = Field(default=None, gt=0)
    project_tags: list[str] = Field(default_factory=list, max_length=20)
    author_name: str = Field(default="", max_length=80)
    polish: bool = False
    items: list[ReviewPacketProofItemInput] | None = Field(default=None, max_length=500)
    markdown: str | None = Field(default=None, max_length=60000)
    paper_size: Literal["letter", "a4"] = "letter"
    latex_template: Literal["jake", "r3sume-classic", "r3sume-modern"] = "jake"


class ReviewPacketResponse(BaseModel):
    model_config = ConfigDict(extra="ignore")

    mode: ReviewPacketMode
    title: str
    period_label: str
    markdown: str
    entry_count: int = 0
    project_count: int = 0
    metrics_found: list[str] = Field(default_factory=list)
    zero_metric_titles: list[str] = Field(default_factory=list)
    prose_hits: list[str] = Field(default_factory=list)
    polished: bool = False
    polish_note: str = ""


MAX_PROFILE_NAME_LEN = 60
MAX_PROFILE_TARGET_ROLE_LEN = 100
MAX_PROFILE_RESUME_CHARS = 50_000
MAX_SNAPSHOT_LABEL_LEN = 80


class ResumeProfileCreateRequest(BaseModel):
    model_config = ConfigDict(extra="ignore")

    name: str
    target_role: str = ""
    resume_text: str
    is_default: bool | None = None
    snapshot_label: str = ""

    @field_validator("name")
    @classmethod
    def _validate_name(cls, v: str) -> str:
        clean = (v or "").strip()
        if not clean:
            raise ValueError("Profile name is required.")
        if len(clean) > MAX_PROFILE_NAME_LEN:
            raise ValueError(f"Profile name must be {MAX_PROFILE_NAME_LEN} characters or fewer.")
        return clean

    @field_validator("target_role")
    @classmethod
    def _validate_target_role(cls, v: str) -> str:
        clean = (v or "").strip()
        if len(clean) > MAX_PROFILE_TARGET_ROLE_LEN:
            raise ValueError(f"Target role must be {MAX_PROFILE_TARGET_ROLE_LEN} characters or fewer.")
        return clean

    @field_validator("resume_text")
    @classmethod
    def _validate_resume_text(cls, v: str) -> str:
        clean = (v or "").strip()
        if not clean:
            raise ValueError("Resume text is required.")
        if len(clean) > MAX_PROFILE_RESUME_CHARS:
            raise ValueError(f"Resume text must be {MAX_PROFILE_RESUME_CHARS} characters or fewer.")
        return clean

    @field_validator("snapshot_label")
    @classmethod
    def _validate_snapshot_label(cls, v: str) -> str:
        clean = (v or "").strip()
        if len(clean) > MAX_SNAPSHOT_LABEL_LEN:
            raise ValueError(f"Snapshot label must be {MAX_SNAPSHOT_LABEL_LEN} characters or fewer.")
        return clean


class ResumeProfileUpdateRequest(BaseModel):
    model_config = ConfigDict(extra="ignore")

    name: str | None = None
    target_role: str | None = None
    resume_text: str | None = None
    is_default: bool | None = None
    create_snapshot: bool = False
    snapshot_label: str = ""

    @field_validator("name")
    @classmethod
    def _validate_name(cls, v: str | None) -> str | None:
        if v is None:
            return None
        clean = v.strip()
        if not clean:
            raise ValueError("Profile name cannot be blank.")
        if len(clean) > MAX_PROFILE_NAME_LEN:
            raise ValueError(f"Profile name must be {MAX_PROFILE_NAME_LEN} characters or fewer.")
        return clean

    @field_validator("target_role")
    @classmethod
    def _validate_target_role(cls, v: str | None) -> str | None:
        if v is None:
            return None
        clean = v.strip()
        if len(clean) > MAX_PROFILE_TARGET_ROLE_LEN:
            raise ValueError(f"Target role must be {MAX_PROFILE_TARGET_ROLE_LEN} characters or fewer.")
        return clean

    @field_validator("resume_text")
    @classmethod
    def _validate_resume_text(cls, v: str | None) -> str | None:
        if v is None:
            return None
        clean = v.strip()
        if not clean:
            raise ValueError("Resume text cannot be blank.")
        if len(clean) > MAX_PROFILE_RESUME_CHARS:
            raise ValueError(f"Resume text must be {MAX_PROFILE_RESUME_CHARS} characters or fewer.")
        return clean

    @field_validator("snapshot_label")
    @classmethod
    def _validate_snapshot_label(cls, v: str) -> str:
        clean = (v or "").strip()
        if len(clean) > MAX_SNAPSHOT_LABEL_LEN:
            raise ValueError(f"Snapshot label must be {MAX_SNAPSHOT_LABEL_LEN} characters or fewer.")
        return clean


class ResumeProfileResponse(BaseModel):
    model_config = ConfigDict(extra="ignore")

    id: int
    name: str
    target_role: str = ""
    resume_text: str
    is_default: bool = False
    snapshot_count: int = 0
    created_at: float
    updated_at: float


class ResumeProfileListResponse(BaseModel):
    model_config = ConfigDict(extra="ignore")

    profiles: list[ResumeProfileResponse] = Field(default_factory=list)


class DeleteResumeProfileResponse(BaseModel):
    model_config = ConfigDict(extra="ignore")

    deleted: int


class ResumeProfileSnapshotCreateRequest(BaseModel):
    model_config = ConfigDict(extra="ignore")

    label: str = ""
    resume_text: str | None = None

    @field_validator("label")
    @classmethod
    def _validate_label(cls, v: str) -> str:
        clean = (v or "").strip()
        if len(clean) > MAX_SNAPSHOT_LABEL_LEN:
            raise ValueError(f"Snapshot label must be {MAX_SNAPSHOT_LABEL_LEN} characters or fewer.")
        return clean

    @field_validator("resume_text")
    @classmethod
    def _validate_resume_text(cls, v: str | None) -> str | None:
        if v is None:
            return None
        clean = v.strip()
        if not clean:
            raise ValueError("Snapshot resume text cannot be blank.")
        if len(clean) > MAX_PROFILE_RESUME_CHARS:
            raise ValueError(f"Resume text must be {MAX_PROFILE_RESUME_CHARS} characters or fewer.")
        return clean


class ResumeProfileSnapshotResponse(BaseModel):
    model_config = ConfigDict(extra="ignore")

    id: int
    profile_id: int
    label: str
    resume_text: str
    created_at: float


class ResumeProfileSnapshotListResponse(BaseModel):
    model_config = ConfigDict(extra="ignore")

    snapshots: list[ResumeProfileSnapshotResponse] = Field(default_factory=list)


GapPlanStatus = Literal["planned", "in_progress", "completed"]

MAX_GAP_SKILL_LEN = 80
MAX_GAP_PROJECT_TITLE_LEN = 120
MAX_GAP_MILESTONES = 12
MAX_GAP_MILESTONE_ID_LEN = 64
MAX_GAP_MILESTONE_LABEL_LEN = 160
MAX_GAP_EVIDENCE_URL_LEN = 500
MAX_GAP_GRADUATE_STORY_LEN = 4000


class GapMilestoneModel(BaseModel):
    model_config = ConfigDict(extra="ignore")

    id: str = Field(default="", max_length=MAX_GAP_MILESTONE_ID_LEN)
    label: str
    done: bool = False

    @field_validator("id")
    @classmethod
    def _validate_id(cls, v: str) -> str:
        return (v or "").strip()[:MAX_GAP_MILESTONE_ID_LEN]

    @field_validator("label")
    @classmethod
    def _validate_label(cls, v: str) -> str:
        clean = (v or "").strip()
        if not clean:
            raise ValueError("Milestone label is required.")
        if len(clean) > MAX_GAP_MILESTONE_LABEL_LEN:
            raise ValueError(f"Milestone label must be {MAX_GAP_MILESTONE_LABEL_LEN} characters or fewer.")
        return clean


class GapPlanCreateRequest(BaseModel):
    model_config = ConfigDict(extra="ignore")

    skill: str
    project_title: str
    milestones: list[GapMilestoneModel] = Field(default_factory=list, max_length=MAX_GAP_MILESTONES)
    status: GapPlanStatus | None = None
    evidence_url: str = Field(default="", max_length=MAX_GAP_EVIDENCE_URL_LEN)

    @field_validator("skill")
    @classmethod
    def _validate_skill(cls, v: str) -> str:
        clean = (v or "").strip()
        if not clean:
            raise ValueError("Skill name is required.")
        if len(clean) > MAX_GAP_SKILL_LEN:
            raise ValueError(f"Skill must be {MAX_GAP_SKILL_LEN} characters or fewer.")
        return clean

    @field_validator("project_title")
    @classmethod
    def _validate_title(cls, v: str) -> str:
        clean = (v or "").strip()
        if not clean:
            raise ValueError("Project title is required.")
        if len(clean) > MAX_GAP_PROJECT_TITLE_LEN:
            raise ValueError(f"Project title must be {MAX_GAP_PROJECT_TITLE_LEN} characters or fewer.")
        return clean

    @field_validator("evidence_url")
    @classmethod
    def _validate_evidence_url(cls, v: str) -> str:
        clean = (v or "").strip()
        if len(clean) > MAX_GAP_EVIDENCE_URL_LEN:
            raise ValueError(f"Evidence link must be {MAX_GAP_EVIDENCE_URL_LEN} characters or fewer.")
        return clean


class GapPlanUpdateRequest(BaseModel):
    model_config = ConfigDict(extra="ignore")

    skill: str | None = None
    project_title: str | None = None
    milestones: list[GapMilestoneModel] | None = Field(default=None, max_length=MAX_GAP_MILESTONES)
    status: GapPlanStatus | None = None
    evidence_url: str | None = Field(default=None, max_length=MAX_GAP_EVIDENCE_URL_LEN)

    @field_validator("skill")
    @classmethod
    def _validate_skill(cls, v: str | None) -> str | None:
        if v is None:
            return None
        clean = v.strip()
        if not clean:
            raise ValueError("Skill name cannot be blank.")
        if len(clean) > MAX_GAP_SKILL_LEN:
            raise ValueError(f"Skill must be {MAX_GAP_SKILL_LEN} characters or fewer.")
        return clean

    @field_validator("project_title")
    @classmethod
    def _validate_title(cls, v: str | None) -> str | None:
        if v is None:
            return None
        clean = v.strip()
        if not clean:
            raise ValueError("Project title cannot be blank.")
        if len(clean) > MAX_GAP_PROJECT_TITLE_LEN:
            raise ValueError(f"Project title must be {MAX_GAP_PROJECT_TITLE_LEN} characters or fewer.")
        return clean

    @field_validator("evidence_url")
    @classmethod
    def _validate_evidence_url(cls, v: str | None) -> str | None:
        if v is None:
            return None
        clean = v.strip()
        if len(clean) > MAX_GAP_EVIDENCE_URL_LEN:
            raise ValueError(f"Evidence link must be {MAX_GAP_EVIDENCE_URL_LEN} characters or fewer.")
        return clean


class GapPlanResponse(BaseModel):
    model_config = ConfigDict(extra="ignore")

    id: int
    skill: str
    project_title: str
    milestones: list[GapMilestoneModel] = Field(default_factory=list)
    status: GapPlanStatus = "planned"
    graduated_proof_id: int | None = None
    evidence_url: str = ""
    created_at: float
    updated_at: float


class GapPlanListResponse(BaseModel):
    model_config = ConfigDict(extra="ignore")

    plans: list[GapPlanResponse] = Field(default_factory=list)


class DeleteGapPlanResponse(BaseModel):
    model_config = ConfigDict(extra="ignore")

    deleted: int


class GapPlanGraduateRequest(BaseModel):
    model_config = ConfigDict(extra="ignore")

    title: str = Field(default="", max_length=120)
    story: str = Field(default="", max_length=MAX_GAP_GRADUATE_STORY_LEN)
    project_tag: str = Field(default="", max_length=60)
    evidence_url: str | None = Field(default=None, max_length=MAX_GAP_EVIDENCE_URL_LEN)


class GapPlanGraduateResponse(BaseModel):
    model_config = ConfigDict(extra="ignore")

    plan: GapPlanResponse
    proof_item: ProofItemResponse
    created: bool

