# Canto: HTTP & SSE API Contract (`/api/v1`)

All JSON request/response schemas are enforced at the FastAPI boundary and defined in `server/schemas.py`, with matching TypeScript definitions in `frontend/src/types.ts` and client helpers in `frontend/src/api.ts`.

Runtime schema routes (`/openapi.json`, `/docs`, `/redoc`) are intentionally disabled (`404`) because FastAPI's built-in docs routes do not inherit app-level Basic Auth dependencies (`tests/test_server.py:test_api_documentation_not_exposed`). This document and `server/schemas.py` serve as the authoritative contract.

---

## Authentication, Headers & CORS

| Header | Direction | Purpose |
|---|---|---|
| `Authorization: Basic ...` | Request | Required on every `/api/v1/*` route when both `APP_AUTH_USERNAME` and `APP_AUTH_PASSWORD` are set. Missing/invalid credentials return `401 Unauthorized` (`UNAUTHORIZED`) with `WWW-Authenticate: Basic realm=canto`. |
| `X-Groq-Api-Key` | Request | Legacy optional client-supplied (BYOK) Groq API key (`<= 512` chars trimmed). Never persisted server-side. |
| `X-LLM-Provider` | Request | Optional per-request BYOK provider: `groq \| gemini \| openai \| anthropic \| openrouter \| ollama \| lmstudio`. |
| `X-LLM-Api-Key` | Request | Optional per-request BYOK API key (`<= 512` chars trimmed); supersedes `X-Groq-Api-Key` when present. Never persisted or hashed in `idempotency_keys`. |
| `X-LLM-Model` | Request | Optional per-request model override matching `[A-Za-z0-9._:/-]{1,128}`. |
| `X-LLM-Base-Url` | Request | Optional loopback endpoint URL (`localhost`/`127.0.0.1`, port `1024..65535`) accepted only for `ollama` or `lmstudio` when local providers are enabled. Blocked on cloud providers and hosted servers. |
| `X-Canto-License-Key` | Request | Optional Polar license key (`<= 256` chars trimmed) validated statelessly when `POLAR_LICENSE_REQUIRED=true` or via `POST /api/v1/license/validate`. Never persisted server-side. |
| `X-Canto-Client-Id` | Request | Optional anonymous client identifier (`<= 128` chars) used with a SHA-256 digest to count free Step 2 trial runs (`POLAR_FREE_TRIAL_RUNS`, default `2`). |
| `Idempotency-Key` | Request | Optional unique per-intent key (`1..255` non-whitespace chars) on `POST /api/v1/step1` and `POST /api/v1/step2`. |
| `Idempotency-Replayed` | Response (CORS exposed) | Set to `true` when an SSE response is replayed from a completed idempotent run without re-invoking the pipeline. |
| `Retry-After` | Response (CORS exposed) | Present in seconds on `409 IDEMPOTENCY_KEY_IN_FLIGHT` (`5`), `429 RATE_LIMITED` (sliding-window reset seconds), and `429 REGENERATE_RATE_LIMITED` (remaining cooldown seconds). |
| `Content-Disposition` | Response (CORS exposed) | Safe ASCII `attachment; filename="..."` carrying recruiter-ready `First-Last-Role-Company` download names (fallback `Resume` / `Cover-Letter`). |

CORS admits `http://localhost:3000`, `http://127.0.0.1:3000`, the `EXTENSION_ORIGINS` regex (default `^chrome-extension://[a-p]{32}$`), and any valid explicit `http://` or `https://` origin configured in `ALLOWED_ORIGINS` (comma-separated, trailing `/` stripped). Wildcards (`*`) and entries containing paths, queries, fragments, credentials, or whitespace are rejected with a warning.

---

## Unified Error Envelope

Every non-2xx JSON error (`400`, `401`, `402`, `403`, `404`, `409`, `413`, `422`, `429`, `500`, `503`) uses one structure (`APIErrorEnvelope` in `server/schemas.py`), preserving `detail` for FastAPI compatibility alongside structured `error`:

```json
{
  "error": {
    "code": "VALIDATION_ERROR",
    "message": "query.offset: Input should be greater than or equal to 0",
    "details": [...]
  },
  "detail": [...]
}
```

Unhandled server exceptions (`500 INTERNAL_ERROR`) log stack traces server-side only and return a generic message without internal details.

### Error Codes (HTTP & SSE)

| Code | Transport | Meaning |
|---|---|---|
| `UNAUTHORIZED` | HTTP `401` | Missing or invalid Basic Auth credentials |
| `MISSING_JOB_DESCRIPTION` | HTTP `400` | `job_description` missing/blank |
| `API_KEY_REQUIRED` | HTTP `400` | Request omitted a client BYOK key on a server without a configured server LLM key |
| `INVALID_LLM_PROVIDER` | HTTP `400` | `X-LLM-Provider` is not in the supported provider allowlist |
| `LLM_BASE_URL_BLOCKED` | HTTP `400` | Custom `X-LLM-Base-Url` supplied for a cloud provider, non-loopback/privileged URL rejected, or local provider used on a hosted server |
| `MISSING_RESUME` | HTTP `400` | Neither `resume_file` nor non-empty `resume_text` provided |
| `UNSUPPORTED_FILE_TYPE` | HTTP `400` | Uploaded file extension is not `.pdf` or `.docx` |
| `INVALID_SESSION_ID` | HTTP `400` | `session` is not a valid UUID |
| `INVALID_REVIEW_DECISIONS` | HTTP `400` | `review_decisions` is malformed JSON or wrong shape |
| `INVALID_IDEMPOTENCY_KEY` | HTTP `400` | `Idempotency-Key` header is blank or `> 255` chars |
| `PAYLOAD_TOO_LARGE` | HTTP `413` | File (`> MAX_PDF_BYTES`), JD (`> MAX_JOB_CHARS`), resume (`> MAX_RESUME_CHARS`), `triage_prefs` (`> 8192` chars), or notes/decisions exceeded limits |
| `VALIDATION_ERROR` | HTTP `422` / SSE | Schema/parameter validation failed |
| `IDEMPOTENCY_KEY_REUSED` | HTTP `422` | Same `Idempotency-Key` reused with a different endpoint or payload SHA-256 |
| `IDEMPOTENCY_KEY_IN_FLIGHT` | HTTP `409` | Concurrent duplicate request is still running (`Retry-After: 5`) |
| `IDEMPOTENCY_PREVIOUSLY_FAILED` | HTTP `409` | Earlier request for this key ended in error; use a new key to retry |
| `IDEMPOTENCY_OUTCOME_UNKNOWN` | HTTP `409` | Earlier request disconnected or server restarted mid-stream; inspect history or retry with a fresh key |
| `CONFLICT` | HTTP `409` | Local profile storage is disabled (`PROFILE_DB_PATH=off`) |
| `LICENSE_REQUIRED` | HTTP `402` | Free trial runs exhausted and no `X-Canto-License-Key` provided (`details.checkout_url` included when configured) |
| `LICENSE_INVALID` | HTTP `403` | Provided Polar license key is invalid, expired, revoked, or belongs to a different organization |
| `LICENSE_VERIFICATION_UNAVAILABLE` | HTTP `503` | Polar license verification endpoint could not be reached or returned `429`/`5xx` |
| `UNKNOWN_SESSION` | HTTP `404` | Session UUID invalid or not present on disk/ledger |
| `UNKNOWN_APPLICATION` | HTTP `404` | Application id does not exist |
| `UNKNOWN_RUN` | HTTP `404` | Run id does not belong to the specified application |
| `UNKNOWN_PROOF_ITEM` | HTTP `404` | Proof Vault item id does not exist |
| `UNKNOWN_DEBRIEF` | HTTP `404` | Interview debrief id does not exist |
| `UNKNOWN_PROFILE` | HTTP `404` | Master Resume profile id does not exist |
| `UNKNOWN_GAP_PLAN` | HTTP `404` | Close-the-Gap skill plan id does not exist |
| `UNKNOWN_ARTIFACT_KIND` | HTTP `404` | Unsupported artifact kind |
| `ARTIFACT_NOT_AVAILABLE` | HTTP `404` | Artifact file missing or path traversal rejected |
| `ARTIFACT_REGEN_UNAVAILABLE` | HTTP `404` | Stored run has no exportable text for the requested artifact |
| `RATE_LIMITED` | HTTP `429` | Per-IP sliding-window limit exceeded (`Retry-After` set; defaults: health `60/min`, license validate `20/min`, classify `60/min`, step1 `20/min`, step2 `15/min`, overridable via `RATE_LIMIT_*_PER_MIN`; client IP reads the rightmost trusted `X-Forwarded-For` hop via `TRUSTED_PROXY_HOPS`, defaulting to `1` when `K_SERVICE` is set, else `0`) |
| `REGENERATE_RATE_LIMITED` | HTTP `429` | Per-application 60s regeneration cooldown active (`Retry-After` set) |
| `QUEUE_FULL` | SSE `error` | Pipeline queue (`max 5` waiters) full |
| `URL_IMPORT_BLOCKED` | SSE `error` | Non-HTTPS URL, disabled URL import, or host off `ALLOWED_JOB_URL_DOMAINS` |
| `PIPELINE_TIMEOUT` | SSE `error` | Total run exceeded `MAX_PIPELINE_TIMEOUT_SECONDS` |
| `PIPELINE_ERROR` | SSE `error` | Unhandled graph execution failure |
| `INTERNAL_ERROR` | HTTP `500` | Unexpected unhandled server exception |

---

## Endpoints Overview (`/api/v1`)

| Method & Path | Idempotent / Retry Safe | Request | Response (`200`) |
|---|---|---|---|
| `GET /api/v1/health` | Yes (`GET`) | Optional `X-Groq-Api-Key` or `X-LLM-*` | `HealthResponse`: `{ ok, message, url_import: { enabled, allowed_domains }, limits: { resume_chars, job_chars, notes_chars, pipeline_timeout_seconds }, license?: { required, trial_runs_limit, checkout_url, organization_id, environment }, llm?: { default_provider, local_providers_enabled, supported_providers }, storage?: { profile_enabled, mode: "local_sqlite" \| "stateless" } }` (hosted BYOK-only servers return `ok: null` with `"BYOK server ready. Add your model API key in Settings to run."` when no key header is passed) |
| `GET /api/v1/license/status` | Yes (`GET`) | Optional `X-Canto-License-Key`, `X-Canto-Client-Id` | `LicenseStatusResponse`: `{ required, environment, organization_id, unlocked, status, message, display_key, expires_at, trial_runs_used, trial_runs_limit, trial_runs_remaining, checkout_url }` |
| `POST /api/v1/license/validate` | Yes (stateless validate) | `LicenseValidateRequest`: `{ license_key: string (1..256 trimmed) }` | `LicenseStatusResponse` (validates directly against Polar even when `POLAR_LICENSE_REQUIRED=false`; no local billing DB or webhooks required) |
| `POST /api/v1/review/classify` | Yes (pure function) | `ClassifyNotesRequest`: `{ free_text, chip_labels, overrides }` (`chip_labels <= 200`, each `<= 300` chars; `overrides` keys are non-negative integers, values `"experience" \| "gap"`) | `ClassifyNotesResponse`: `{ lines: ClassifiedNoteLineModel[] }` |
| `POST /api/v1/step1` | Safe with `Idempotency-Key` | `multipart/form-data`: `job_description`, optional `resume_text` / `resume_file`, optional `session` (UUID), optional `triage_prefs` (JSON, `<= 8192` chars: `{ authorized_countries?: string[] (<= 30, each <= 60 chars), needs_sponsorship?: bool, remote_preference?: "any" \| "remote_only" \| "hybrid_ok" \| "onsite_ok", company_blacklist?: string[] (<= 50, each <= 80 chars) }`; non-default values join the idempotency hash); optional `X-Canto-License-Key` (forwarded when present; pre-checks server-key access/license/trial without consuming trial quota, releasing `Idempotency-Key` if rejected with `400 API_KEY_REQUIRED`, `402 LICENSE_REQUIRED`, `403 LICENSE_INVALID`, or `503 LICENSE_VERIFICATION_UNAVAILABLE`); header `Idempotency-Key` | SSE (`text/event-stream`): `status`, `warning`, `error` (`{ type, code, message }`), `done` (`{ type: "done", session, missing_skills, gap_items, gap_triage (includes importance: "critical" \| "high" \| "meaningful" \| "preferred" & evidence_tier: "stated" \| "structural" \| "inferred"), triage_flags: [{ kind: "no_sponsorship" \| "geo_mismatch" \| "blacklist_match", label, quote, detail }], posting_integrity, ... }`) |
| `POST /api/v1/step2` | Safe with `Idempotency-Key` | `multipart/form-data`: `job_description`, optional `resume_text` / `resume_file`, `notes`, `review_decisions` (JSON), `session`, `resume_theme`, `paper_size` (`"" \| "letter" \| "a4"`, default `"letter"`), `latex_template` (`"" \| "jake" \| "r3sume-modern" \| "r3sume-classic"`, default `"jake"`; non-default values join the idempotency hash), `target_pages` (`0..2`), `include_diff` (`""` or `"original"`, accepted via query `?include_diff=original` or form field), optional `vault_item_ids` (JSON int array, `<= 50` items, `<= 4096` chars, each `1..9223372036854775807`), optional `application_id` (`1..9223372036854775807`), and optional `company_values` (`<= 1500` chars; non-empty values join the idempotency hash), and optional `weak_spot_questions_json` (JSON string array, `<= 5` entries, each `<= 240` chars; rejects non-string items with `422 VALIDATION_ERROR`; forwarded into `interview_prep` as untrusted data); header `Idempotency-Key` | SSE (`text/event-stream`): `status`, `warning`, `session`, `error` (`{ type, code, message }`), `result` (`{ type: "result", session, application_id, score, optimized_resume, cover_letter, paper_size, latex_template, posting_integrity, prose_guard_hits, craft_hints, bullet_talking_points, vault_sources, ... }`) |
| `GET /api/v1/runs/{session}` | Yes (`GET`) | Path `session` (UUID) | `RunStatusResponse`: durable run status & step-1/result snapshot (`runs.sqlite3`) |
| `GET /api/v1/artifacts/{session}/{kind}?file=...` | Yes (`GET`) | Path `session` (UUID), `kind`, query `file` (basename) | Binary `FileResponse` (`application/pdf`, `.docx`, `.tex`, `.html`) |
| `GET /api/v1/applications` | Yes (`GET`) | Query `limit` (`1..200`, default `50`), `offset` (`>= 0`, default `0`), `status` (`saved \| tailored \| applied \| interviewing \| offer \| archived \| active \| rejected`; `tailored` and `active` both match `tailored` and legacy `active` rows) | `ApplicationListResponse`: `{ applications: ApplicationSummaryResponse[], pagination: { limit, offset, total_items, has_more } }` (`ApplicationSummaryResponse` includes `note`, `company_values`, `applied_at`) |
| `POST /api/v1/applications` | Deduped by normalized JD | `CreateApplicationRequest`: `{ title?: string (<= 120), job_text: string (non-blank, <= MAX_JOB_CHARS), note?: string (<= 1000) }` | `ApplicationSummaryResponse`: `201` when created as `saved`, `200` with existing `saved` row when normalized JD already exists (`409 CONFLICT` if profile storage is disabled) |
| `GET /api/v1/applications/{app_id}` | Yes (`GET`) | Path `app_id` (`1..9223372036854775807`, SQLite signed 64-bit max) | `ApplicationDetailResponse` (strips internal `jd_hash` and `resume_hash`; includes `note`, `company_values`, `applied_at`, and `runs` newest-first) |
| `PATCH /api/v1/applications/{app_id}` | Yes (partial update) | Path `app_id` (`1..9223372036854775807`); `UpdateApplicationRequest`: `{ status?: saved \| tailored \| applied \| interviewing \| offer \| archived \| active \| rejected, note?: string (<= 1000), company_values?: string (<= 1500) }` | `ApplicationSummaryResponse` (stamps `applied_at` once on first move to `applied`, `interviewing`, or `offer`; legacy milestone rows with null `applied_at` freeze it from positive `updated_at`/`created_at` or latest run timestamp before edits or transitions; `404 UNKNOWN_APPLICATION` if missing; `409 CONFLICT` if profile storage is disabled) |
| `DELETE /api/v1/applications/{app_id}` | Fails `404` on second delete | Path `app_id` (`1..9223372036854775807`) | `DeleteApplicationResponse`: `{ deleted: app_id }` (wipes profile row + runs + matching `idempotency_keys` + checkpoints + artifact dirs; `404 UNKNOWN_APPLICATION` if missing; `409 CONFLICT` if profile storage is disabled) |
| `GET /api/v1/journey/insights` | Yes (`GET`) | None | `JourneyInsightsResponse`: `{ weekly_effort: { crafted_7d, applied_7d, stories_total, active_chapters }, stage_counts: { saved, tailored, applied, interviewing, offer, archived }, field_gaps: [{ skill, role_count, example_roles, covered_in_vault }], overdue_followups: [{ application_id, title, applied_at, days_since_applied, note }] (applied >= 7d ago, falling back to positive updated_at/created_at or latest run timestamp when applied_at is null on legacy rows; oldest first, max 10), funnel: { tailored, applied, interviewing, offer, tailored_to_applied, applied_to_interviewing, interviewing_to_offer } (cumulative active chapters, excluding archived/rejected; ratios float \| null, null when denom is 0, rounded to 3 decimals) }` |
| `GET /api/v1/insights/analytics` | Yes (`GET`) | Query `range` (`30d \| 90d \| 6m \| 1y \| all`, default `1y`), `bucket` (`week \| month \| quarter \| year`, default `month`) | `InsightsAnalyticsResponse`: `{ range, bucket, period_labels, totals: { tailored, applied, interviewing, offers, debriefs_logged, brag_entries, median_ats_score, deltas }, activity_series: [{ key, label, tailored, applied, interviewing, brag_entries }], score_trend: [{ key, label, avg_ats, avg_score, run_count }], funnel_steps: [{ stage, label, count, conversion_from_prev }], diagnostic: { stage, headline, explanation, next_action_label, next_action_target }, question_breakdown: [{ category, label, total, stumped_count, recovered_count }], vault_by_lens: { brag, success, failure, leadership, general } }` (`422` on invalid query values; capped at 60 contiguous UTC buckets) |
| `GET /api/v1/vault` | Yes (`GET`) | Query `q` (`<= 200` chars), `skill` (`<= 120` chars) | `ProofItemListResponse`: `{ items: ProofItemResponse[] }` (newest-first) |
| `POST /api/v1/vault` | Safe retry for identical `(title, story)` | `ProofItemCreateRequest`: `{ title: string (1..120 trimmed), story: string (1..4000 trimmed), skills?: string[] (<= 20, each <= 120 trimmed chars), story_lens?: "" \| "success" \| "failure" \| "leadership" \| "brag", happened_at?: float (>0), project_tag?: string (<= 60), evidence_url?: string (HTTPS-only, <= 500), source_app_id?: int (1..9223372036854775807) }` | `ProofItemResponse` (`201`; dedups exact stripped `(title, story)` pairs and returns existing row; `404 UNKNOWN_APPLICATION` if `source_app_id` missing; `422` on non-HTTPS `evidence_url`; `409 CONFLICT` if profile storage is disabled) |
| `POST /api/v1/vault/match` | Yes (deterministic) | `VaultMatchRequest`: `{ gap_labels: string[] (<= 100, each <= 300 chars) }` | `VaultMatchResponse`: `{ matches: [{ item: ProofItemResponse, matched_gaps: string[] }] }` |
| `POST /api/v1/vault/review-packet` | Yes (deterministic by default) | `ReviewPacketRequest`: `{ mode: "self_review" \| "promotion_packet" \| "quarterly_summary", date_from?, date_to?, project_tags? (<= 20), author_name? (<= 80), polish? (bool, default false), items? (<= 500, stateless mode) }` | `ReviewPacketResponse`: `{ mode, title, period_label, markdown, entry_count, project_count, metrics_found, zero_metric_titles, prose_hits, polished, polish_note }`. When `polish: true`, validates BYOK/server key (`400 API_KEY_REQUIRED` if missing) and runs fail-closed `prose_guard` + `find_unevidenced_metric_claims` gate, reverting to deterministic draft on failure. |
| `POST /api/v1/vault/review-packet/docx` | Yes (pure-Python DOCX) | `ReviewPacketRequest` (accepts optional pre-compiled `markdown <= 60000` or compiles from `items` / SQLite) | Binary `.docx` generated by `python-docx` only (zero `pandoc`, zero persistence) with `Content-Disposition` filename (`First-Last-Review-Packet.docx`). |
| `PATCH /api/v1/vault/{item_id}` | Yes (partial update) | Path `item_id` (`1..9223372036854775807`); `ProofItemUpdateRequest`: `{ title?: string (1..120 trimmed), story?: string (1..4000 trimmed), skills?: string[] (<= 20, each <= 120 trimmed chars), story_lens?: "" \| "success" \| "failure" \| "leadership" \| "brag", happened_at?: float \| null (explicit `null` clears), project_tag?: string (<= 60), evidence_url?: string (HTTPS-only, <= 500), source_app_id?: int (1..9223372036854775807) }` | `ProofItemResponse` (`404 UNKNOWN_PROOF_ITEM` if missing; `404 UNKNOWN_APPLICATION` if `source_app_id` missing; `422` on non-HTTPS `evidence_url`; `409 CONFLICT` if profile storage is disabled) |
| `DELETE /api/v1/vault/{item_id}` | Fails `404` on second delete | Path `item_id` (`1..9223372036854775807`) | `DeleteProofItemResponse`: `{ deleted: item_id }` (`404 UNKNOWN_PROOF_ITEM` if missing; `409 CONFLICT` if profile storage is disabled) |
| `GET /api/v1/profiles` | Yes (`GET`) | None | `ResumeProfileListResponse`: `{ profiles: ResumeProfileResponse[] }` (default first, then most recently updated; includes `snapshot_count`) |
| `POST /api/v1/profiles` | No | `ResumeProfileCreateRequest`: `{ name (1..60 trimmed), target_role? (<=100 trimmed), resume_text (1..50000 trimmed), is_default?, snapshot_label? (<=80) }` | `ResumeProfileResponse` (`201`; first profile auto-defaults; saves snapshot #1; max `10` profiles; `422 VALIDATION_ERROR` above cap; `409 CONFLICT` if profile storage is disabled) |
| `PATCH /api/v1/profiles/{profile_id}` | Yes (partial update) | Path `profile_id`; `ResumeProfileUpdateRequest`: `{ name?, target_role?, resume_text?, is_default?, create_snapshot?, snapshot_label? }` | `ResumeProfileResponse` (clears other defaults atomically when `is_default: true`; prunes snapshots above `20` when `create_snapshot: true`; `404 UNKNOWN_PROFILE` if missing) |
| `DELETE /api/v1/profiles/{profile_id}` | Fails `404` on second delete | Path `profile_id` | `DeleteResumeProfileResponse`: `{ deleted: profile_id }` (cascades snapshots; promotes next most recent profile if default deleted; `404 UNKNOWN_PROFILE` if missing) |
| `GET /api/v1/profiles/{profile_id}/snapshots` | Yes (`GET`) | Path `profile_id` | `ResumeProfileSnapshotListResponse`: `{ snapshots: ResumeProfileSnapshotResponse[] }` (newest-first; `404 UNKNOWN_PROFILE` if missing) |
| `POST /api/v1/profiles/{profile_id}/snapshots` | No | Path `profile_id`; `ResumeProfileSnapshotCreateRequest`: `{ label? (<=80), resume_text? (1..50000 trimmed) }` | `ResumeProfileSnapshotResponse` (`201`; defaults `resume_text` to current profile body; prunes oldest above `20`; `404 UNKNOWN_PROFILE` if missing) |
| `GET /api/v1/gap-plans` | Yes (`GET`) | Query `skill?` (`<= 80` chars) | `GapPlanListResponse`: `{ plans: GapPlanResponse[] }` (newest-first) |
| `POST /api/v1/gap-plans` | No | `GapPlanCreateRequest`: `{ skill (1..80 trimmed), project_title (1..120 trimmed), milestones? (<=12 `{ id, label, done }`), status?, evidence_url? (HTTPS-only, <=500) }` | `GapPlanResponse` (`201`; max `50` plans; auto-derives status from milestones when omitted; `409 CONFLICT` if profile storage is disabled) |
| `PATCH /api/v1/gap-plans/{plan_id}` | Yes (partial update) | Path `plan_id`; `GapPlanUpdateRequest` | `GapPlanResponse` (`404 UNKNOWN_GAP_PLAN` if missing) |
| `DELETE /api/v1/gap-plans/{plan_id}` | Fails `404` on second delete | Path `plan_id` | `DeleteGapPlanResponse`: `{ deleted: plan_id }` (`404 UNKNOWN_GAP_PLAN` if missing) |
| `POST /api/v1/gap-plans/{plan_id}/graduate` | Yes (idempotent while proof exists) | Path `plan_id`; `GapPlanGraduateRequest`: `{ title?, story?, project_tag?, evidence_url? }` | `GapPlanGraduateResponse`: `{ plan, proof_item, created }` (creates `brag` Proof Vault item tagged with `skill`, links `graduated_proof_id`, sets `status: "completed"`; returns `created: false` on repeat calls) |
| `GET /api/v1/applications/{app_id}/debriefs` | Yes (`GET`) | Path `app_id` (`1..9223372036854775807`) | `DebriefListResponse`: `{ debriefs: InterviewDebriefResponse[] }` (newest-first; `404 UNKNOWN_APPLICATION` if missing; `409 CONFLICT` if profile storage is disabled) |
| `POST /api/v1/applications/{app_id}/debriefs` | No | `DebriefCreateRequest`: `{ round_label (<=80), interviewed_at?, interviewer_names (<=200), raw_thoughts (<=6000), questions (<=30), landed_vault_ids (<=30), flat_vault_ids (<=30), next_step_note (<=600) }` | `InterviewDebriefResponse` (`201`; `404 UNKNOWN_APPLICATION` if missing; `409 CONFLICT` if profile storage is disabled) |
| `PATCH /api/v1/debriefs/{debrief_id}` | Yes (partial update) | Path `debrief_id`; `DebriefUpdateRequest` | `InterviewDebriefResponse` (`404 UNKNOWN_DEBRIEF` if missing; `409 CONFLICT` if profile storage is disabled) |
| `DELETE /api/v1/debriefs/{debrief_id}` | Fails `404` on second delete | Path `debrief_id` | `DeleteDebriefResponse`: `{ deleted: true }` (`404 UNKNOWN_DEBRIEF` if missing; `409 CONFLICT` if profile storage is disabled) |
| `GET /api/v1/debriefs/questions` | Yes (`GET`) | Query `stumped_only` (bool), `category` (`"" \| technical \| behavioral \| system_design \| domain \| curveball`), `q` (`<= 200` chars) | `QuestionBankResponse`: `{ questions: QuestionBankItemResponse[] }` (`409 CONFLICT` if profile storage is disabled) |
| `GET /api/v1/backup/export` | Yes (`GET`) | None | Schema v2 JSON envelope (`format: "canto-workspace-backup"`, `schema_version: 2`, `exported_at`, `applications` with `runs`, `proof_items`, `interview_debriefs`; `409 CONFLICT` if profile storage is disabled). Browser encrypts/decrypts `.canto` files client-side so passphrases never hit the server. |
| `POST /api/v1/backup/import` | Yes (deduped) | JSON backup envelope (`schema_version` `1` or `2`, max `15 MB`) | `WorkspaceBackupImportSummaryResponse`: `{ applications_added, proof_items_added, debriefs_added }` (atomic SQLite write transaction; sanitizes artifact URLs; remaps `source_app_id`, `application_id`, `landed_vault_ids`, `flat_vault_ids`; `400 INVALID_INPUT` / `413 PAYLOAD_TOO_LARGE` / `409 CONFLICT`) |
| `DELETE /api/v1/data` | Yes (idempotent `DELETE`) | None | `DeleteAllDataResponse`: `{ applications, proof_items, ledger_rows, checkpoint_threads, artifact_dirs }` (also clears `idempotency_keys`; `409 CONFLICT` when profile storage is disabled on a shared stateless server) |
| `GET /api/v1/applications/{app_id}/runs/{run_id}/artifacts/{kind}` | Rate-limited (`1 / 60s / app`) | Path `app_id` (`1..9223372036854775807`), `run_id` (`1..9223372036854775807`), `kind` (`resume-pdf \| resume-docx \| resume-tex \| cover-pdf \| cover-tex`) | Binary `FileResponse` regenerated from stored text with safe `Content-Disposition` |

---

## `Idempotency-Key` Protocol (`POST /api/v1/step1` & `POST /api/v1/step2`)

1. **Key Ownership:** Clients derive one key per user submission intent (for example via `crypto.randomUUID()`), reuse it on double-clicks or network retries of that exact submission, and mint a new key when inputs change or when explicitly retrying after a failure.
2. **Atomic Claim:** Claims execute inside a SQLite `BEGIN IMMEDIATE` transaction inserting into `idempotency_keys(key PRIMARY KEY, ...)` (`state = 'in_progress'`). `IntegrityError` deterministically resolves duplicates without check-then-act races.
3. **Payload Guard:** Request fields plus a streamed SHA-256 digest of any uploaded `resume_file` are hashed into `request_hash`. Reusing a key with a different endpoint or payload fails loudly with `422 IDEMPOTENCY_KEY_REUSED`.
4. **Three Outcomes (Success, Failure, Unknown):**
   - Terminal `"done"` / `"result"` transitions the row to `state = 'succeeded'` and caches the terminal event JSON so retries replay it with `Idempotency-Replayed: true` and zero additional LLM calls.
   - Terminal `"error"` transitions the row to `state = 'failed'` (`409 IDEMPOTENCY_PREVIOUSLY_FAILED`).
   - Mid-stream disconnects (`GeneratorExit`), unexpected crashes, or server restarts (`recover_interrupted_runs()`) transition `in_progress` rows to `state = 'unknown'` (`409 IDEMPOTENCY_OUTCOME_UNKNOWN`).
5. **Retention & Privacy Wipe:** Keys default to `IDEMPOTENCY_RETENTION_HOURS = 168` (7 days), are pruned alongside expired runs, and are purged immediately by `DELETE /api/v1/data` and per-session by `DELETE /api/v1/applications/{app_id}`.
