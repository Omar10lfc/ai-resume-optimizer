"""Agent package: public API exports for server/ and tests (lazy-loaded)."""
import importlib

_EXPORT_GROUPS = {
    ".state": (
        "AgentState", "ReviewOutput", "SemanticVerdict", "SemanticReview",
        "SYSTEM_GUARDRAIL", "_untrusted",
        "StateFieldSpec", "STATE_FIELDS",
        "ARTIFACT_KIND_STATE_KEYS", "RESULT_PLACEHOLDERS",
        "initial_state", "recovery_reset_state",
        "merge_step2_snapshot", "project_result_fields",
    ),
    ".helpers": (
        "_force_ascii", "_strip_emoji_for_pdf", "_strip_emoji_from_html",
        "_strip_code_fences", "_tame_unicode_bullets", "normalize_resume_typography",
    ),
    ".fallback_pdf": ("_sanitize_html_for_pdf", "_html_to_pdf"),
    ".resume_integrity": (
        "ResumeIntegrityResult", "apply_resume_integrity",
        "METRIC_TOKEN_RE", "metric_matches_evidence", "tidy_removal_residue",
        "filter_hallucinated_sections", "_filter_hallucinated_sections",
        "find_unevidenced_metric_claims", "find_dropped_source_metrics",
        "find_unused_context_terms", "scrub_unsupported_content",
        "preserve_contact_links", "extract_declined_requests",
        "strip_placeholder_text",
    ),
    ".resume_normalization": (
        "normalize_markdown_links", "markdown_link_targets",
        "split_markdown_sections", "canonical_feedback_section",
        "merge_rewritten_sections",
    ),
    ".ats": (
        "_extract_keywords", "_simple_stem", "_keyword_found_in_text",
        "compute_ats_match", "apply_semantic_matches", "_job_brief",
        "_boundary_contains", "freq_ok",
    ),
    ".ats_assessment": (
        "AtsAssessment", "LOW_FIT_ATS_THRESHOLD",
        "assess_ats", "project_ats_metrics", "evaluate_polish_gate",
    ),
    ".review_intake": (
        "ReviewDecisions", "ClassifiedNoteLine",
        "CANONICAL_TOOL_VOCAB", "CHIP_OPENERS",
        "parse_gap_items", "classify_note_lines", "split_composed_notes",
        "parse_review_decisions", "resolve_review_intake",
    ),
    ".match": ("compute_requirement_match_table",),
    ".bullet_impact": ("compute_bullet_impact", "grade_bullet"),
    ".bullet_sources": ("compute_bullet_sources",),
    ".url_fetch": (
        "_validate_job_url", "_is_public_host", "_fetch_job_description",
        "_load_resume_pdf", "_load_resume_docx", "MAX_RESUME_FILE_BYTES",
    ),
    ".latex_render": (
        "render_resume_tex", "latex_to_pdf", "HAVE_PDFLATEX",
    ),
    ".docx_render": ("export_resume_docx_python",),
    ".pdf_verify": (
        "pdf_page_count", "pdf_last_baseline", "verify_pdf",
        "check_pdf_geometry", "run_compaction_tiers",
    ),
    ".document_export": (
        "PdfGeometryError", "EngineRender", "RenderEngine",
        "LatexRenderEngine", "ChromiumRenderEngine", "Xhtml2PdfFallbackEngine",
        "export_documents", "resume_required_literals", "verify_exported_pdfs",
    ),
    ".resume_parser": ("parse_markdown_resume",),
    ".html_render": (
        "render_resume_html", "html_to_pdf", "render_density_tiers",
        "HTML_RENDERER_VERSION", "HAVE_BROWSER", "BROWSER_PATH",
    ),
    ".config": (
        "SCORE_THRESHOLD", "MAX_ITERATIONS", "MAX_PDF_PAGES",
        "MAX_RESUME_CHARS", "MAX_JOB_CHARS", "MAX_PDF_BYTES",
        "ATS_SCORE_WEIGHT", "LLM_SCORE_WEIGHT", "OUTPUT_ROOT",
        "FETCH_TIMEOUT_SECONDS", "ALLOWED_JOB_URL_DOMAINS",
        "MAX_FETCH_BYTES", "_EMERGENCY_MODEL", "_cleanup_stale_request_dirs",
        "init_output_dirs", "start_background_cleanup", "CHECKPOINTER_DB_PATH",
    ),
    ".tracing": (
        "TRACE_CALLBACKS", "log_feedback", "log_pipeline_feedback",
        "register_known_name", "candidate_name_hint", "_redact_pii",
    ),
    ".llm_gateway": (
        "LLMGateway", "LiveProviderAdapter", "FakeProviderAdapter",
        "ProviderAdapter", "TextCallResult", "StructuredCallResult",
        "TokenBreakdown", "default_gateway", "use_gateway",
        "groq_key_override", "active_groq_key",
        "ProviderOverride", "ProviderValidationError",
        "SUPPORTED_CLIENT_PROVIDERS", "CLOUD_CLIENT_PROVIDERS",
        "LOCAL_CLIENT_PROVIDERS", "validate_client_provider_override",
        "provider_override", "active_provider_override",
        "check_provider_health", "check_models_status",
        "resolve_model_name", "extract_call_token_usage",
        "instrument_rate_limit_hooks", "_RETRYABLE_EXCEPTIONS",
        "TokenUsageTracker", "RateLimitTracker", "ProactiveTokenLimiter",
        "GLOBAL_TOKEN_LIMITER", "extract_failed_generation",
        "extract_structured_candidate", "invoke_structured_with_repair",
    ),
    ".nodes": (
        "loader_node", "scanner_node", "improver_node", "polisher_node",
        "reviewer_node", "ats_check_node", "cover_letter_node",
        "interview_prep_node", "pdf_exporter_node",
    ),
    ".nodes.reviewer": ("_salvage_review_output",),
    ".resume_units": (
        "ImproverOutput", "ImproverSection", "ResumeUnits", "SourceUnit",
        "assemble_resume_units", "improver_output_from_markdown",
        "parse_resume_units",
    ),
    ".graphs": ("agent_app", "should_continue"),
}

_LAZY_EXPORTS = {
    name: mod_path
    for mod_path, names in _EXPORT_GROUPS.items()
    for name in names
}

_SUBMODULES = frozenset({
    "state", "helpers", "resume_integrity", "resume_normalization", "ats", "ats_assessment", "review_intake", "match", "bullet_impact", "bullet_sources",
    "url_fetch", "latex_render", "resume_parser", "html_render", "document_export", "config",
    "tracing", "llm_gateway", "nodes", "resume_units", "graphs",
    "tool_claims", "pdf_verify", "trim", "db_utils", "fallback_pdf",
})

__all__ = [
    # State & models
    "AgentState", "ReviewOutput", "SemanticVerdict", "SemanticReview",
    "ImproverOutput", "ImproverSection",
    "SYSTEM_GUARDRAIL", "_untrusted",
    "StateFieldSpec", "STATE_FIELDS",
    "ARTIFACT_KIND_STATE_KEYS", "RESULT_PLACEHOLDERS",
    "initial_state", "recovery_reset_state",
    "merge_step2_snapshot", "project_result_fields",
    # BB1 Phase B resume units
    "ResumeUnits", "SourceUnit", "parse_resume_units",
    "assemble_resume_units", "improver_output_from_markdown",
    # Helpers, resume integrity, normalization & PDF fallback
    "_force_ascii", "_strip_emoji_for_pdf", "_strip_emoji_from_html", "_strip_code_fences",
    "_tame_unicode_bullets", "normalize_resume_typography",
    "_sanitize_html_for_pdf", "_html_to_pdf",
    "ResumeIntegrityResult", "apply_resume_integrity", "METRIC_TOKEN_RE",
    "metric_matches_evidence", "tidy_removal_residue",
    "filter_hallucinated_sections", "_filter_hallucinated_sections",
    "find_unevidenced_metric_claims", "find_dropped_source_metrics",
    "find_unused_context_terms", "scrub_unsupported_content",
    "preserve_contact_links", "strip_placeholder_text",
    "extract_declined_requests", "normalize_markdown_links",
    "markdown_link_targets", "split_markdown_sections",
    "canonical_feedback_section", "merge_rewritten_sections",
    # BB2 HTML/CSS renderer (headless Chromium)
    "render_resume_html", "html_to_pdf", "render_density_tiers",
    "HTML_RENDERER_VERSION", "HAVE_BROWSER", "BROWSER_PATH",
    # ATS engine
    "_extract_keywords", "_simple_stem", "compute_ats_match", "apply_semantic_matches", "_job_brief",
    "_boundary_contains", "freq_ok",
    # Deep ATS assessment & polish-gate module
    "AtsAssessment", "LOW_FIT_ATS_THRESHOLD", "assess_ats", "project_ats_metrics",
    "evaluate_polish_gate",
    # Deep review-intake & single-source note classification module
    "ReviewDecisions", "ClassifiedNoteLine", "CANONICAL_TOOL_VOCAB", "CHIP_OPENERS",
    "parse_gap_items", "classify_note_lines", "split_composed_notes",
    "parse_review_decisions", "resolve_review_intake",
    # MR2 requirement match table
    "compute_requirement_match_table",
    "compute_bullet_impact",
    "grade_bullet",
    "compute_bullet_sources",
    # Config
    "SCORE_THRESHOLD", "MAX_ITERATIONS", "MAX_PDF_PAGES", "MAX_RESUME_CHARS",
    "MAX_JOB_CHARS", "MAX_PDF_BYTES", "ATS_SCORE_WEIGHT", "LLM_SCORE_WEIGHT",
    "OUTPUT_ROOT", "FETCH_TIMEOUT_SECONDS", "ALLOWED_JOB_URL_DOMAINS", "MAX_FETCH_BYTES",
    "_EMERGENCY_MODEL", "init_output_dirs", "start_background_cleanup", "CHECKPOINTER_DB_PATH",
    # Tracing
    "TRACE_CALLBACKS", "log_feedback", "log_pipeline_feedback",
    "register_known_name", "candidate_name_hint", "_redact_pii",
    # Reviewer salvage
    "_salvage_review_output",
    # LLM gateway & telemetry
    "LLMGateway", "LiveProviderAdapter", "FakeProviderAdapter", "ProviderAdapter",
    "TextCallResult", "StructuredCallResult", "TokenBreakdown",
    "default_gateway", "use_gateway", "groq_key_override", "active_groq_key",
    "ProviderOverride", "ProviderValidationError",
    "SUPPORTED_CLIENT_PROVIDERS", "CLOUD_CLIENT_PROVIDERS",
    "LOCAL_CLIENT_PROVIDERS", "validate_client_provider_override",
    "provider_override", "active_provider_override",
    "check_provider_health", "check_models_status",
    "resolve_model_name", "extract_call_token_usage",
    "instrument_rate_limit_hooks", "_RETRYABLE_EXCEPTIONS",
    "TokenUsageTracker", "RateLimitTracker", "ProactiveTokenLimiter",
    "GLOBAL_TOKEN_LIMITER", "extract_failed_generation",
    "extract_structured_candidate", "invoke_structured_with_repair",
    # Nodes
    "loader_node", "scanner_node", "improver_node", "polisher_node",
    "reviewer_node", "ats_check_node", "cover_letter_node",
    "interview_prep_node", "pdf_exporter_node",
    # LaTeX rendering, DOCX rendering & document export
    "parse_markdown_resume", "render_resume_tex", "latex_to_pdf", "HAVE_PDFLATEX",
    "export_resume_docx_python",
    "pdf_page_count", "pdf_last_baseline", "verify_pdf",
    "check_pdf_geometry", "run_compaction_tiers",
    "PdfGeometryError", "EngineRender", "RenderEngine",
    "LatexRenderEngine", "ChromiumRenderEngine", "Xhtml2PdfFallbackEngine",
    "export_documents", "resume_required_literals", "verify_exported_pdfs",
    # Graphs
    "agent_app", "should_continue",
]


def __getattr__(name: str):
    if name in _LAZY_EXPORTS:
        mod = importlib.import_module(_LAZY_EXPORTS[name], __name__)
        val = getattr(mod, name)
        globals()[name] = val
        return val
    if name in _SUBMODULES:
        mod = importlib.import_module(f".{name}", __name__)
        globals()[name] = mod
        return mod
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")


def __dir__():
    return sorted(set(globals()) | set(__all__) | set(_LAZY_EXPORTS) | _SUBMODULES)
