"""Tests for the FastAPI server layer (server/).

Covers input validation (400/413), the SSE streaming contract of both pipeline
steps against the REAL graphs wired with fake LLMs (no network, no API cost),
pipeline queue/concurrency semantics, artifact download
guards, app-wide basic auth, and health reporting.

Run with: venv\\Scripts\\python.exe -m pytest tests/test_server.py -v
"""

import concurrent.futures
import io
import json
import logging
import os
import sys
import threading
import time
import uuid
from pathlib import Path

import pytest

os.environ["LANGCHAIN_TRACING_V2"] = "false"
os.environ.setdefault("GROQ_API_KEY", "gsk_test_dummy_key_for_tests")

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from fastapi.testclient import TestClient  # noqa: E402
from langchain_core.messages import AIMessage  # noqa: E402

import agent  # noqa: E402
import agent.config  # noqa: E402
from agent.llm_gateway import (  # noqa: E402
    FakeProviderAdapter,
    LLMGateway,
    LiveProviderAdapter,
    active_groq_key,
    use_gateway,
)
import agent.nodes.loader  # noqa: E402
import agent.review_intake as review_intake  # noqa: E402
import agent.tracing  # noqa: E402
import server.app as server_app  # noqa: E402
import server.runners as runners  # noqa: E402
from server.workspace_store import (  # noqa: E402
    NullCheckpointDeleter,
    WorkspaceStore,
    default_workspace_store,
    use_workspace_store,
)

JD = "Python engineer with Docker and Kubernetes experience."
RESUME_TEXT = "Jane Roe\nPython developer with cloud exposure."


# ==========================================
# Shared fakes (same shape as test_resume_agent)
# ==========================================

class FakeStrictLLM:
    def invoke(self, messages):
        return AIMessage(content="- Kubernetes\n- Terraform")

    def with_structured_output(self, schema):
        class Structured:
            def invoke(self, messages):
                return agent.ReviewOutput(score=85, feedback="Add metrics to bullets.")
        return Structured()


class _CreativeStructuredMixin:
    """BB1 Phase B: the improver (and the polisher's full-rewrite fallback)
    now call with_structured_output(ImproverOutput) through the MR5 ladder.
    The fakes answer from their own invoke() markdown - the same seam as
    before - switching to the whole-document unit when the prompt offers
    only "[id=\"Resume\"]" (a heading-less source)."""

    def with_structured_output(self, schema):
        if schema is not agent.ImproverOutput:
            raise NotImplementedError(
                "creative-profile fakes only serve ImproverOutput")
        outer = self

        class Structured:
            def invoke(self, messages):
                prompt = messages[-1].content
                markdown = outer.invoke(messages).content
                return agent.improver_output_from_markdown(
                    markdown, whole_document='[id="Resume"]' in prompt)

        return Structured()


class FakeCreativeLLM(_CreativeStructuredMixin):
    def invoke(self, messages):
        return AIMessage(content="## Skills\nPython, Docker\n## Experience\nBuilt ML pipelines.")


class FakeFastLLM:
    def invoke(self, messages):
        prompt = messages[-1].content
        if "Cover Letter" in prompt:
            content = "Dear Hiring Team,\nI am excited to apply.\nSincerely, Candidate"
        else:
            content = "1. Sample question?\n\n## Preparation Tips\n- Tip one\n- Tip two"
        return AIMessage(content=content)

    def with_structured_output(self, schema):
        class Structured:
            def invoke(self, messages):
                return agent.SemanticReview(verdicts=[])
        return Structured()


@pytest.fixture
def fake_llms():
    adapter = FakeProviderAdapter(
        strict=FakeStrictLLM(),
        creative=FakeCreativeLLM(),
        fast=FakeFastLLM(),
    )
    with use_gateway(LLMGateway(adapter=adapter)):
        yield adapter


@pytest.fixture
def clean_name_register(monkeypatch):
    monkeypatch.setattr(agent.tracing, "_KNOWN_NAMES", [])
    monkeypatch.setattr(agent.tracing, "_NAME_MASKS", None)


@pytest.fixture
def client():
    # Without a context manager, lifespan does NOT run: app.state.health stays
    # untouched and the cleanup daemon and startup health check are skipped.
    return TestClient(server_app.app)


def parse_sse(text: str) -> list[tuple[str, dict]]:
    """Parses the text/event-stream protocol into (event, payload) pairs."""
    events = []
    for block in text.split("\n\n"):
        block = block.strip("\r\n")
        if not block:
            continue
        event, data = None, None
        for line in block.splitlines():
            if line.startswith("event: "):
                event = line[len("event: "):].strip()
            elif line.startswith("data: "):
                data = json.loads(line[len("data: "):])
        if event and data is not None:
            events.append((event, data))
    return events


def _statuses(events) -> list[str]:
    return [e.get("message", "") for kind, e in events if kind == "status"]


# ==========================================
# Health
# ==========================================

def test_health_reports_skipped_without_startup_check(client, monkeypatch):
    monkeypatch.setattr(server_app.agent_config, "ALLOWED_JOB_URL_DOMAINS",
                        set())
    body = client.get("/api/v1/health").json()
    assert body["ok"] is None
    assert "Server ready" in body["message"]
    assert "SKIP_STARTUP_HEALTHCHECK" not in body["message"]
    assert body["url_import"] == {"enabled": False, "allowed_domains": []}


def test_health_hosted_byok_mode_without_server_key(monkeypatch):
    monkeypatch.setenv("POLAR_LICENSE_REQUIRED", "1")
    monkeypatch.setenv("GROQ_API_KEY", "")
    monkeypatch.setattr(server_app.agent_config, "LLM_BASE_URL", "")
    monkeypatch.setattr(server_app.agent_config, "LLM_PROVIDER", "groq")
    monkeypatch.setattr(server_app.agent_config, "ALLOWED_JOB_URL_DOMAINS", set())
    app_instance = server_app.create_app()
    with TestClient(app_instance) as c:
        body = c.get("/api/v1/health").json()
    assert body["ok"] is None
    assert "BYOK server ready" in body["message"]
    assert ".env" not in body["message"]
    assert "SKIP_STARTUP_HEALTHCHECK" not in body["message"]


def test_allowed_origins_cors_validates_and_rejects_wildcard(monkeypatch, caplog):
    monkeypatch.setenv(
        "ALLOWED_ORIGINS",
        "HTTPS://Canto-App.Pages.Dev, https://canto-app.pages.dev/, *, https://*.evil.test, http://bad/path, https://example.com?, https://example.com#",
    )
    assert server_app.agent_config.parse_allowed_origins() == ["https://canto-app.pages.dev"]
    assert server_app.agent_config.parse_allowed_origins("HTTPS://[::1]:8443/") == ["https://[::1]:8443"]
    with caplog.at_level(logging.WARNING):
        app_instance = server_app.create_app()
    c = TestClient(app_instance)
    ok_resp = c.options(
        "/api/v1/health",
        headers={
            "Origin": "https://canto-app.pages.dev",
            "Access-Control-Request-Method": "GET",
        },
    )
    assert ok_resp.headers.get("access-control-allow-origin") == "https://canto-app.pages.dev"
    bad_resp = c.options(
        "/api/v1/health",
        headers={
            "Origin": "https://attacker.example",
            "Access-Control-Request-Method": "GET",
        },
    )
    assert bad_resp.headers.get("access-control-allow-origin") is None
    assert any("ALLOWED_ORIGINS" in rec.message for rec in caplog.records)


def test_health_reports_url_import_allowlist(client, monkeypatch):
    monkeypatch.setattr(server_app.agent_config, "ALLOWED_JOB_URL_DOMAINS",
                        {"jobs.lever.co", "boards.greenhouse.io"})
    body = client.get("/api/v1/health").json()
    assert body["url_import"] == {
        "enabled": True,
        "allowed_domains": ["boards.greenhouse.io", "jobs.lever.co"],
    }


def test_health_reflects_startup_check_when_lifespan_ran(monkeypatch):
    monkeypatch.setattr(server_app.agent_config, "ALLOWED_JOB_URL_DOMAINS",
                        set())
    adapter = FakeProviderAdapter(health_fn=lambda: (False, "groq is down"))
    with use_gateway(LLMGateway(adapter=adapter)):
        with TestClient(server_app.app) as c:
            body = c.get("/api/v1/health").json()
    assert set(body.keys()) == {"ok", "message", "url_import", "limits", "license", "llm", "storage"}
    assert body["ok"] is False
    assert body["message"] == "groq is down"
    assert body["url_import"] == {"enabled": False, "allowed_domains": []}
    # Item 8: health is the limits surface (resume/job/notes chars + timeout).
    assert body["limits"] == server_app._edge_limits()
    assert isinstance(body["license"], dict)
    assert body["llm"] == {
        "default_provider": server_app.agent_config.LLM_PROVIDER,
        "local_providers_enabled": server_app.agent_config.local_llm_providers_allowed(),
        "supported_providers": list(server_app.SUPPORTED_CLIENT_PROVIDERS),
    }


def test_startup_warning_when_auth_unset_and_nonlocal_bind(monkeypatch, capsys):
    """Item 9: the lifespan prints the startup warning when APP_AUTH_* is
    unset and APP_BIND_HOST is non-local with PROFILE_DB_ENABLED=False
    or explicit ALLOW_SHARED_LOCAL_PROFILE_DB=1/on."""
    monkeypatch.setattr(server_app, "AUTH_CREDENTIALS", None)
    monkeypatch.setenv("APP_BIND_HOST", "0.0.0.0")
    monkeypatch.setattr(server_app.agent_config, "PROFILE_DB_ENABLED", False)
    with TestClient(server_app.app) as c:
        assert c.get("/api/v1/health").status_code == 200
    assert ("APP_AUTH_USERNAME/APP_AUTH_PASSWORD are not set"
            in capsys.readouterr().out)

    monkeypatch.setattr(server_app.agent_config, "PROFILE_DB_ENABLED", True)
    monkeypatch.setenv("ALLOW_SHARED_LOCAL_PROFILE_DB", "1")
    with TestClient(server_app.app) as c:
        assert c.get("/api/v1/health").status_code == 200
    assert ("APP_AUTH_USERNAME/APP_AUTH_PASSWORD are not set"
            in capsys.readouterr().out)

    monkeypatch.setenv("ALLOW_SHARED_LOCAL_PROFILE_DB", "on")
    with TestClient(server_app.app) as c:
        assert c.get("/api/v1/health").status_code == 200
    assert ("APP_AUTH_USERNAME/APP_AUTH_PASSWORD are not set"
            in capsys.readouterr().out)


def test_startup_refuses_unauthenticated_nonlocal_bind_with_profile_db(monkeypatch):
    monkeypatch.setattr(server_app, "AUTH_CREDENTIALS", None)
    monkeypatch.setenv("APP_BIND_HOST", "0.0.0.0")
    monkeypatch.setattr(server_app.agent_config, "PROFILE_DB_ENABLED", True)
    monkeypatch.delenv("ALLOW_SHARED_LOCAL_PROFILE_DB", raising=False)
    monkeypatch.delenv("PROFILE_DB_PATH", raising=False)
    with pytest.raises(RuntimeError, match="PROFILE_DB_PATH=off"):
        with TestClient(server_app.app):
            pass

    # Setting PROFILE_DB_PATH=off in env after import must NOT bypass the guard
    # while PROFILE_DB_ENABLED stays True on the store.
    monkeypatch.setenv("PROFILE_DB_PATH", "off")
    with pytest.raises(RuntimeError, match="PROFILE_DB_PATH=off"):
        with TestClient(server_app.app):
            pass


def test_no_startup_warning_when_local_bind_or_auth_set(monkeypatch, capsys):
    """Item 9: no startup warning when the bind is local, or APP_AUTH_* is
    set (even on a non-local bind)."""
    # Local bind: no warning.
    monkeypatch.setattr(server_app, "AUTH_CREDENTIALS", None)
    monkeypatch.setenv("APP_BIND_HOST", "127.0.0.1")
    with TestClient(server_app.app) as c:
        assert c.get("/api/v1/health").status_code == 200
    assert ("APP_AUTH_USERNAME/APP_AUTH_PASSWORD are not set"
            not in capsys.readouterr().out)
    # Auth set: no warning even on a non-local bind.
    monkeypatch.setattr(server_app, "AUTH_CREDENTIALS", ("u", "p"))
    monkeypatch.setenv("APP_BIND_HOST", "0.0.0.0")
    with TestClient(server_app.app) as c:
        assert c.get("/api/v1/health", auth=("u", "p")).status_code == 200
    assert ("APP_AUTH_USERNAME/APP_AUTH_PASSWORD are not set"
            not in capsys.readouterr().out)


def test_step1_rejects_disabled_url_import_before_recording(client, monkeypatch):
    import agent.url_fetch as url_fetch

    monkeypatch.setattr(url_fetch, "ALLOWED_JOB_URL_DOMAINS", set())
    monkeypatch.setattr(agent.nodes.loader, "_fetch_job_description",
                        lambda url: (_ for _ in ()).throw(
                            AssertionError("URL fetch must not run")))
    started = []

    class _RecordingStore(WorkspaceStore):
        def start_run(self, session_arg, step_arg):
            started.append((session_arg, step_arg))

    session = "77777777-7777-7777-7777-777777777777"
    with use_workspace_store(_RecordingStore()):
        r = client.post("/api/v1/step1",
                        data={"job_description": "https://www.linkedin.com/jobs/view/123",
                              "resume_text": RESUME_TEXT, "session": session})
    events = parse_sse(r.text)
    assert [kind for kind, _ in events] == ["error"]
    assert "disabled" in events[0][1]["message"]
    assert started == []  # rejected before the runs ledger starts a row
    assert client.get(f"/api/v1/runs/{session}").status_code == 404


def test_step2_rejects_disabled_url_import_before_recording(client, monkeypatch):
    import agent.url_fetch as url_fetch

    monkeypatch.setattr(url_fetch, "ALLOWED_JOB_URL_DOMAINS", set())
    started = []

    class _RecordingStore(WorkspaceStore):
        def start_run(self, session_arg, step_arg):
            started.append((session_arg, step_arg))

    with use_workspace_store(_RecordingStore()):
        r = client.post("/api/v1/step2",
                        data={"job_description": "https://www.linkedin.com/jobs/view/123",
                              "resume_text": RESUME_TEXT, "notes": ""})
    events = parse_sse(r.text)
    assert [kind for kind, _ in events] == ["error"]
    assert "disabled" in events[0][1]["message"]
    assert started == []


# ==========================================
# Runners: config + resolution primitives
# ==========================================

def test_thread_config_pins_thread_and_run_id():
    cfg = runners._thread_config("t1", run_id="rid-123")
    assert cfg["configurable"]["thread_id"] == "t1"
    assert cfg["run_id"] == "rid-123"
    assert "callbacks" in cfg

    cfg = runners._thread_config("t2")
    assert "run_id" not in cfg


def test_resolve_resume_source_file_wins_over_text():
    assert runners.resolve_resume_source("p.pdf", "text") == "p.pdf"
    assert runners.resolve_resume_source(None, "  text  ") == "text"
    assert runners.resolve_resume_source(None, "   ") is None


# ==========================================
# Round 8: pasted-JD input cap (Dossier steal - MAX_POSTING_CHARACTERS)
# ==========================================

def test_capped_job_description_passthrough_and_cap(monkeypatch):
    """URL fetches were already capped in agent.url_fetch; PASTED job
    descriptions now hit the same cap at the stream entry. Under the cap the
    text is byte-identical; the cut is at a word boundary."""
    monkeypatch.setattr(agent.config, "MAX_JOB_CHARS", 50)
    assert runners._capped_job_description("short jd") == "short jd"
    long_text = "word " * 40          # 200 chars
    capped = runners._capped_job_description(long_text)
    assert len(capped) <= 50 and capped != long_text
    assert capped.endswith("word")   # word-boundary cut, no mid-word slice


def test_capped_job_description_uses_configured_limit(monkeypatch):
    """The cap reads agent.config.MAX_JOB_CHARS (env-overridable), not a
    runners-local constant."""
    monkeypatch.setattr(agent.config, "MAX_JOB_CHARS", 10)
    assert len(runners._capped_job_description("a" * 200)) <= 10


# ==========================================
# Validation (HTTP level, before streaming)
# ==========================================

def test_step1_requires_job_description(client):
    r = client.post("/api/v1/step1",
                    data={"job_description": "   ", "resume_text": RESUME_TEXT})
    assert r.status_code == 400
    assert "Job Description" in r.json()["detail"]


def test_step1_requires_resume(client):
    r = client.post("/api/v1/step1",
                    data={"job_description": JD, "resume_text": "  "})
    assert r.status_code == 400
    assert "resume" in r.json()["detail"].lower()


def test_step1_rejects_unsupported_file_type(client):
    r = client.post("/api/v1/step1",
                    data={"job_description": JD, "resume_text": ""},
                    files={"resume_file": ("resume.txt", b"plain text", "text/plain")})
    assert r.status_code == 400
    assert "PDF or DOCX" in r.json()["detail"]


def test_step1_rejects_oversized_upload(client, monkeypatch):
    monkeypatch.setattr(agent.config, "MAX_PDF_BYTES", 64)
    r = client.post("/api/v1/step1",
                    data={"job_description": JD, "resume_text": ""},
                    files={"resume_file": ("resume.pdf", b"A" * 100, "application/pdf")})
    assert r.status_code == 413


def test_step2_rejects_invalid_session(client):
    r = client.post("/api/v1/step2",
                    data={"job_description": JD, "resume_text": RESUME_TEXT,
                          "session": "not-a-uuid"})
    assert r.status_code == 400
    assert "session" in r.json()["detail"].lower()


# ==========================================
# Step 1: SSE stream over the real graph
# ==========================================

def test_step1_stream_premasks_name_and_returns_gaps(client, fake_llms, clean_name_register):
    r = client.post("/api/v1/step1",
                    data={"job_description": JD, "resume_text": RESUME_TEXT})
    assert r.status_code == 200
    events = parse_sse(r.text)
    kinds = [kind for kind, _ in events]
    assert kinds[-1] == "done"
    assert "error" not in kinds

    done = events[-1][1]
    uuid.UUID(done["session"])  # well-formed uuid
    assert "Kubernetes" in done["missing_skills"]
    assert any("(step 1 of 2)" in s for s in _statuses(events))
    assert any("Loading documents..." in s for s in _statuses(events))
    # node-aware statuses: every tagged event carries a node id + running state
    tagged = [e for kind, e in events if kind == "status" and e.get("node")]
    assert tagged and all(e["node_state"] == "running" for e in tagged)
    tagged_nodes = {e["node"] for e in tagged}
    assert {"loader", "scanner"} <= tagged_nodes or tagged_nodes == {"loader"}
    assert "Jane Roe" in agent.tracing._KNOWN_NAMES  # pasted resume pre-masked


def test_step1_accepts_docx_upload(client, fake_llms, clean_name_register):
    import io
    from docx import Document

    buf = io.BytesIO()
    doc = Document()
    doc.add_paragraph("Jane Roe")
    doc.add_paragraph("Python developer")
    doc.save(buf)
    r = client.post("/api/v1/step1",
                    data={"job_description": JD, "resume_text": ""},
                    files={"resume_file": ("resume.docx", buf.getvalue(),
                                           "application/vnd.openxmlformats-officedocument.wordprocessingml.document")})
    assert r.status_code == 200
    events = parse_sse(r.text)
    assert events[-1][0] == "done"
    # the loader registers the candidate name parsed from the document
    assert "Jane Roe" in agent.tracing._KNOWN_NAMES


# ==========================================
# Step 2: SSE stream - fresh / resume / reuse flows
# ==========================================

def _spy_feedback(monkeypatch) -> list:
    calls = []
    monkeypatch.setattr(runners, "log_pipeline_feedback",
                        lambda state, run_id: calls.append((state, run_id)))
    return calls


def test_step2_from_scratch_warns_and_returns_full_result(client, fake_llms, monkeypatch):
    feedback_calls = _spy_feedback(monkeypatch)
    r = client.post("/api/v1/step2",
                    data={"job_description": JD, "resume_text": RESUME_TEXT, "notes": ""})
    assert r.status_code == 200
    events = parse_sse(r.text)
    kinds = [kind for kind, _ in events]
    assert kinds[-1] == "result"
    assert "error" not in kinds

    warnings = [e for kind, e in events if kind == "warning"]
    assert warnings and "auto-detected" in warnings[0]["message"]

    result = events[-1][1]
    assert result["optimized_resume"].strip()
    assert result["cover_letter"].startswith("Dear")
    assert "Preparation Tips" in result["interview_questions"]
    assert result["ats_result"].strip()

    expected = round(agent.config.ATS_SCORE_WEIGHT * result["ats_percentage"]
                     + agent.config.LLM_SCORE_WEIGHT * 85)
    assert result["score"] == expected
    assert result["score_class"] == ("good" if expected >= agent.config.SCORE_THRESHOLD
                                     else "warn" if expected >= 60 else "bad")
    assert result["weights"] == {"ats": agent.config.ATS_SCORE_WEIGHT,
                                 "llm": agent.config.LLM_SCORE_WEIGHT}
    assert "composite score" in result["status"]

    artifact_kinds = {a["kind"] for a in result["artifacts"]}
    assert {"resume-pdf", "cover-pdf"} <= artifact_kinds
    for artifact in result["artifacts"]:
        dl = client.get("/" + artifact["url"])
        assert dl.status_code == 200
        assert len(dl.content) > 0

    assert len(feedback_calls) == 1
    state_sent, run_id_sent = feedback_calls[0]
    uuid.UUID(run_id_sent)
    assert state_sent.get("score") == expected

    statuses = _statuses(events)
    assert any("(1/2)" in s for s in statuses)
    assert any("(2/2)" in s for s in statuses)

    # node ids accompany the per-node statuses across the whole run incl. fan-out
    tagged = [e for kind, e in events if kind == "status" and e.get("node")]
    assert tagged and all(e["node_state"] == "running" for e in tagged)
    tagged_nodes = {e["node"] for e in tagged}
    # "polisher" is skipped cleanly under Part D when notes="" leaves every
    # gap as needs_user_input while reviewer quality >= 80.
    assert {"loader", "scanner", "improver", "reviewer", "ats_check",
            "cover_letter", "interview_prep", "pdf_exporter"} <= tagged_nodes
    assert "polisher" not in tagged_nodes
    assert result["polish_decision"].startswith("skipped:")


def test_step2_resumes_interrupted_session_from_step1(client, fake_llms, clean_name_register):
    r1 = client.post("/api/v1/step1",
                     data={"job_description": JD, "resume_text": RESUME_TEXT})
    session = parse_sse(r1.text)[-1][1]["session"]

    r2 = client.post("/api/v1/step2",
                     data={"job_description": JD, "resume_text": RESUME_TEXT,
                           "notes": "I used k8s at work", "session": session})
    events = parse_sse(r2.text)
    assert events[-1][0] == "result"
    result = events[-1][1]
    assert result["session"] == session
    statuses = _statuses(events)
    # checkpoint interruption: segment 1 (loader/scanner) is NOT re-run
    assert not any("(1/2)" in s for s in statuses)
    assert any("(2/2)" in s for s in statuses)
    tagged_nodes = {e["node"] for kind, e in events
                    if kind == "status" and e.get("node")}
    assert "improver" in tagged_nodes
    assert not {"loader", "scanner"} & tagged_nodes

    # the user's edited notes were injected at the human-review checkpoint
    snapshot = agent.agent_app.get_state({"configurable": {"thread_id": session}})
    assert snapshot.values.get("human_notes") == "I used k8s at work"


# ==========================================
# Composed-notes split (runs a32f30fc / 868e406d)
# ==========================================
# The frontend composes ONE string: typed free text, then kept chip lines,
# then "Do NOT feature: ...". Stamping that whole string into BOTH
# human_notes and missing_skills made the model fold kept chips under the
# pasted project text into fake "user-confirmed" bullets ("Gained
# experience with n8n (or similar ...)").

def test_split_composed_notes_separates_chips_and_typed_evidence():
    composed = (
        "Aegis: built a 4-node LangGraph agent with FastAPI and OpenRouter.\n"
        "- Experience with n8n (or similar workflow automation platform)\n"
        "- Hands-on work with Claude Code, Cursor, or Codex\n"
        "- Direct experience working with MCP servers (FortyGuard Temperature MCP)\n"
        "Do NOT feature: Terraform, Airflow.\n"
    )
    pristine = (
        "- Experience with n8n (or similar workflow automation platform)\n"
        "- Hands-on work with Claude Code, Cursor, or Codex\n"
        "- Direct experience working with MCP servers (FortyGuard Temperature MCP)\n"
        "- Terraform\nAirflow\n"
    )
    gaps, evidence = review_intake.split_composed_notes(composed, pristine)

    # GAP channel: chips (kept as annotated) + the removal directive
    assert "Experience with n8n (or similar workflow automation platform)" in gaps
    assert "Hands-on work with Claude Code, Cursor, or Codex" in gaps
    assert "Direct experience working with MCP servers (FortyGuard Temperature MCP)" in gaps
    assert "Do NOT feature: Terraform, Airflow." in gaps

    # EVIDENCE channel: ONLY the typed project text
    assert evidence == "Aegis: built a 4-node LangGraph agent with FastAPI and OpenRouter."

    # chips must never leak into the evidence channel again
    assert "n8n" not in evidence and "Claude Code" not in evidence


def test_split_composed_notes_ascii_chip_without_snapshot_routes_to_gap():
    """Stale-chip hardening (request 539f7c1d, Nov 8 2026): without a step-1
    snapshot AND with one, an ASCII-bullet line is chip serialization, not
    typed evidence - routing it to the gap channel means the writer merely
    omits that topic (safe), while routing it to evidence launders stale
    gap chips into user-confirmed claims (the 75/100% incident). Prose and
    '•'-bulleted lines are still typed evidence even without a snapshot."""
    composed = "Built dashboards with Grafana.\n- Experience with n8n\n"
    gaps, evidence = review_intake.split_composed_notes(composed, "")
    assert gaps == "- Experience with n8n"
    assert evidence == "Built dashboards with Grafana."


def test_split_composed_notes_stale_chips_under_pasted_evidence():
    """The exact 539f7c1d composition: the user pasted Aegis evidence with
    '•' bullets, then STALE chip lines from the previous session (wording
    drifted from the fresh scanner snapshot). None of the chip lines match
    the pristine chips, yet every ASCII-bullet line must land in the GAP
    channel while the '•'-bulleted project evidence stays in human_notes."""
    composed = (
        "here is a project that i built:\n"
        "Aegis: Autonomous Heat-Risk Operations Agent Aug-Sep 2026\n"
        "• Engineered a FastAPI service around a 4-node LangGraph agent\n"
        "  with bounded LLM timeouts and deterministic fallbacks.\n"
        "- Experience with n8n (or similar workflow-automation platform) and building automations using it\n"
        "- Hands-on work with Claude Code, Cursor, Codex or comparable LLM-code generation tools\n"
        "- Direct experience working with MCP servers (FortyGuard Temperature MCP)\n"
    )
    # TODAY's snapshot wording (deliberately different from the stale lines)
    pristine = (
        "- Experience with n8n (or similar workflow automation platform)\n"
        "- Hands-on work with Claude Code, Cursor, or Codex for building AI agents and demos\n"
        "- Experience working with MCP servers (FortyGuard Temperature MCP)\n"
    )
    gaps, evidence = review_intake.split_composed_notes(composed, pristine)
    assert gaps.count("n8n") == 1 and gaps.count("FortyGuard") == 1
    assert "workflow-automation" in gaps          # stale wording kept verbatim
    assert "here is a project that i built:" in evidence
    assert "Aegis: Autonomous Heat-Risk Operations Agent" in evidence
    assert "• Engineered a FastAPI service around a 4-node LangGraph agent" in evidence
    # nothing chip-shaped leaks into the evidence channel
    for tool in ("n8n", "Claude Code", "Codex", "MCP"):
        assert tool not in evidence


def test_split_composed_notes_bare_chip_openers_route_to_gap():
    """Round 7 (runs 25ff4ae5 / 1a8125f0, Nov 12 2026): the pasted context
    carried the scanner's MCP gap phrasings BARE (no '- ' bullet). Each
    run's snapshot matched one variant - the scanner words chips slightly
    differently per run - so that one went to the gap channel and was
    declined on-record, while the OTHER variant missed the snapshot, had
    no ASCII bullet, and fell into the evidence channel as user-confirmed
    experience. Opener-shaped lines are gap topics whatever the snapshot
    says; prose and '•' evidence still survive."""
    composed = (
        "Aegis: built a heat-risk agent with FastAPI.\n"
        "Experience working with MCP servers (FortyGuard Temperature MCP)\n"
        "Direct experience with MCP servers (FortyGuard Temperature MCP)\n"
        "• Built dashboards for the ops team\n"
    )
    pristine = ("- Experience with n8n\n"
                "- Experience working with MCP servers "
                "(FortyGuard Temperature MCP)\n")
    gaps, evidence = review_intake.split_composed_notes(composed, pristine)
    assert "Experience working with MCP servers" in gaps
    assert "Direct experience with MCP servers" in gaps
    assert evidence == ("Aegis: built a heat-risk agent with FastAPI.\n"
                        "• Built dashboards for the ops team")
    assert "MCP" not in evidence and "FortyGuard" not in evidence


def test_split_composed_notes_tolerates_chip_annotations_and_blank_lines():
    """'- Docker: ran containers in coursework' matches the pristine chip by
    its LABEL (text before the first colon)."""
    composed = "My project text about CI.\n\n- Docker: ran containers in coursework\n"
    pristine = "- Docker\n"
    gaps, evidence = review_intake.split_composed_notes(composed, pristine)
    assert gaps == "- Docker: ran containers in coursework"
    assert evidence == "My project text about CI."


def test_split_composed_notes_without_pristine_typed_evidence_survives():
    """No step-1 snapshot (fresh step-2 entry): prose and '•'-bulleted
    context must still survive verbatim - the no-vanish spirit of the old
    fallback now applies to typed evidence only, while ASCII-bullet lines
    (the extension's chip serialization) still route to the gap channel
    regardless of the snapshot (stale-chip hardening, request 539f7c1d)."""
    composed = ("Refactored the deploy pipeline on a home lab.\n"
                "• Ran container basics on a home lab cluster\n"
                "- Docker\n")
    gaps, evidence = review_intake.split_composed_notes(composed, "")
    assert gaps == "- Docker"
    assert evidence == ("Refactored the deploy pipeline on a home lab.\n"
                        "• Ran container basics on a home lab cluster")


def test_split_composed_notes_bullet_marker_equivalence():
    """Pristine chips may come with or without '- ' bullets; labels match
    either way (front-end compose always uses '- ')."""
    gaps, evidence = review_intake.split_composed_notes(
        "Typed context line.\n- Kubernetes basics",
        "Kubernetes basics\nTerraform")
    assert gaps == "- Kubernetes basics"
    assert evidence == "Typed context line."


def test_split_composed_notes_preserves_bulleted_numbered_and_plain_evidence():
    """Item 6: user-typed confirmed experience as a bullet list, numbered list,
    or plain sentence must land in evidence, while stale/opener gap chips stay in gaps."""
    pristine = "- Experience with n8n\n- Docker\n"

    # Bulleted user evidence ('- ' and '* ') alongside stale/bare gap chips
    composed_bullets = (
        "- I used k8s at work\n"
        "* We deployed FastAPI services in production\n"
        "- Built RAG pipelines in Python\n"
        "- Experience with n8n\n"
        "- Stale chip topic\n"
    )
    gaps_b, ev_b = review_intake.split_composed_notes(composed_bullets, pristine)
    assert "- I used k8s at work" in ev_b
    assert "* We deployed FastAPI services in production" in ev_b
    assert "- Built RAG pipelines in Python" in ev_b
    assert "- Experience with n8n" in gaps_b
    assert "- Stale chip topic" in gaps_b
    assert "k8s" not in gaps_b

    # Numbered evidence
    composed_num = (
        "1. I used k8s at work\n"
        "2. Migrated 12 FastAPI endpoints.\n"
        "- Docker\n"
    )
    gaps_n, ev_n = review_intake.split_composed_notes(composed_num, pristine)
    assert "1. I used k8s at work" in ev_n
    assert "2. Migrated 12 FastAPI endpoints." in ev_n
    assert gaps_n == "- Docker"

    # Plain-sentence evidence
    composed_plain = (
        "I used k8s at work for container orchestration.\n"
        "Direct experience with n8n\n"
    )
    gaps_p, ev_p = review_intake.split_composed_notes(composed_plain, pristine)
    assert ev_p == "I used k8s at work for container orchestration."
    assert gaps_p == "Direct experience with n8n"


def test_split_composed_notes_noun_phrase_non_english_and_ui_overrides():
    """Item 5: duration/quantified noun-phrase bullets ('- 2 years of AWS'),
    non-English lines (plain and bulleted), and UI one-click overrides work cleanly."""
    pristine = "- Experience with n8n\n- Docker\n"
    composed = (
        "- 2 years of AWS\n"
        "- 3+ yrs Python and Kubernetes\n"
        "- Déployé des API Python sur AWS\n"
        "خبرة سنتين في بناء واجهات البرمجة\n"
        "- 2 años de experiencia con Kubernetes\n"
        "[confirmed] - Docker in CI pipelines\n"
        "[gap] Built internal Python tools\n"
        "- Experience with n8n\n"
    )
    gaps, ev = review_intake.split_composed_notes(composed, pristine)
    assert "- 2 years of AWS" in ev
    assert "- 3+ yrs Python and Kubernetes" in ev
    assert "- Déployé des API Python sur AWS" in ev
    assert "خبرة سنتين في بناء واجهات البرمجة" in ev
    assert "- 2 años de experiencia con Kubernetes" in ev
    assert "- Docker in CI pipelines" in ev
    assert "[confirmed]" not in ev
    assert "Built internal Python tools" in gaps
    assert "[gap]" not in gaps
    assert "- Experience with n8n" in gaps


def test_split_composed_notes_defaults_short_and_gap_tool_lines_to_gap():
    """Follow-up Item 4: bare names and 1-2 word lines default to 'gap',
    non-first-person lines naming a gap tool default to 'gap', while full
    first-person sentences (>= 3 words) naming a gap tool count as 'experience'
    across English, French, and Arabic."""
    pristine = (
        "- Experience with n8n (or similar workflow automation platform)\n"
        "- Docker\n"
        "- Direct experience working with MCP servers\n"
    )
    composed = "\n".join([
        # Bare names and 1-2 word lines -> default to gap (even with first-person pronoun)
        "Docker",
        "- n8n",
        "Python",
        "Kubernetes basics",
        "خبرة بايثون",
        "API Python",
        "- 2 years",
        "I Docker",
        "أنا Docker",
        # Multi-word NON-first-person lines naming a gap tool -> default to gap
        "- 2 years of Docker",
        "Déployé des conteneurs Docker en production",
        "خبرة سنتين في أتمتة n8n",
        # Full first-person sentences naming a gap tool -> count as experience (EN / FR / AR)
        "I explored MCP servers in a weekend sandbox",
        "- We deployed Docker microservices across three services",
        "J'ai déployé des conteneurs Docker en production",
        "Nous avons intégré des serveurs MCP dans notre plateforme",
        "استخدمت n8n في أتمتة سير العمل بالشركة",
        "أنا بنيت حاويات Docker في بيئة الإنتاج",
        # Unconfirmed gap-tool line explicitly held back as [gap] by UI truth gate -> gap
        "[gap] I built n8n workflows last summer",
        # Multi-word Arabic, French, and noun-phrase lines NOT naming gap-list tools -> experience
        "- 2 years of AWS",
        "- Déployé des API Python sur AWS",
        "خبرة سنتين في بناء واجهات البرمجة",
        # Explicit [confirmed] override promotes non-first-person gap-tool line -> experience
        "[confirmed] - 2 years of Docker",
        "[confirmed] Python",
    ])
    gaps, ev = review_intake.split_composed_notes(composed, pristine)
    gap_set = set(gaps.splitlines())
    ev_set = set(ev.splitlines())

    for expected_gap in (
        "Docker",
        "- n8n",
        "Python",
        "Kubernetes basics",
        "خبرة بايثون",
        "API Python",
        "- 2 years",
        "I Docker",
        "أنا Docker",
        "- 2 years of Docker",
        "Déployé des conteneurs Docker en production",
        "خبرة سنتين في أتمتة n8n",
        "I built n8n workflows last summer",
    ):
        assert expected_gap in gap_set, f"Expected {expected_gap!r} in gaps, got ev={ev_set}"

    for must_not_leak in (
        "Docker",
        "- n8n",
        "Kubernetes basics",
        "خبرة بايثون",
        "API Python",
        "- 2 years",
        "I Docker",
        "أنا Docker",
        "Déployé des conteneurs Docker en production",
        "خبرة سنتين في أتمتة n8n",
        "I built n8n workflows last summer",
    ):
        assert must_not_leak not in ev_set

    for expected_ev in (
        "I explored MCP servers in a weekend sandbox",
        "- We deployed Docker microservices across three services",
        "J'ai déployé des conteneurs Docker en production",
        "Nous avons intégré des serveurs MCP dans notre plateforme",
        "استخدمت n8n في أتمتة سير العمل بالشركة",
        "أنا بنيت حاويات Docker في بيئة الإنتاج",
        "- 2 years of AWS",
        "- Déployé des API Python sur AWS",
        "خبرة سنتين في بناء واجهات البرمجة",
        "- 2 years of Docker",
        "Python",
    ):
        assert expected_ev in ev_set, f"Expected {expected_ev!r} in evidence, got ev={ev_set}"


def test_confirmed_bullet_evidence_dropped_emits_warning(client, fake_llms, monkeypatch):
    """Item 5: when confirmed bullet experience ('- I used k8s at work') is
    omitted from the final draft, the dropped-user-context integrity warning fires."""
    r = client.post(
        "/api/v1/step2",
        data={
            "job_description": JD,
            "resume_text": RESUME_TEXT,
            "notes": "- I used k8s at work",
        },
    )
    events = parse_sse(r.text)
    assert events[-1][0] == "result"
    warnings = [e for kind, e in events if kind == "warning"]
    assert any(
        "user-context term not in the final resume" in w["message"] and "k8s" in w["message"]
        for w in warnings
    ), f"Expected dropped-bullet-evidence warning for k8s, got {warnings}"


def test_step2_reuses_completed_session_by_starting_fresh(client, fake_llms, monkeypatch):
    _spy_feedback(monkeypatch)
    r1 = client.post("/api/v1/step2",
                     data={"job_description": JD, "resume_text": RESUME_TEXT,
                           "notes": "some notes"})
    first_session = parse_sse(r1.text)[-1][1]["session"]

    r2 = client.post("/api/v1/step2",
                     data={"job_description": JD, "resume_text": RESUME_TEXT,
                           "notes": "some notes", "session": first_session})
    events = parse_sse(r2.text)
    fresh_events = [e for kind, e in events if kind == "session"]
    assert fresh_events and fresh_events[0]["session"] != first_session
    assert any("fresh run" in s for s in _statuses(events))
    assert events[-1][1]["session"] != first_session


def test_step2_writer_outage_falls_back_to_source_verbatim(client, fake_llms,
                                                           monkeypatch,
                                                           clean_name_register):
    """BB1 Phase B: a total writer failure no longer kills the run. The
    Dossier-style fallback ships the source resume verbatim with a loud
    integrity warning - the outage is never silent, but the user still
    gets a complete (untailored) result to retry from."""
    class BrokenImproverLLM:
        def invoke(self, messages):
            raise RuntimeError("provider outage")

        def with_structured_output(self, schema):
            # Raises from inside the structured chain: every ladder rung
            # (direct/repair/retry) re-raises this, and the text surfaces in
            # the integrity warning after the fallback ships the source.
            raise RuntimeError("provider outage")

    fake_llms.set("creative", BrokenImproverLLM())
    r = client.post("/api/v1/step2",
                    data={"job_description": JD, "resume_text": RESUME_TEXT,
                          "notes": "notes"})
    events = parse_sse(r.text)
    assert events[-1][0] == "result"
    assert "error" not in [kind for kind, _ in events]
    result = events[-1][1]
    assert result["optimized_resume"].strip() == RESUME_TEXT.strip()
    warnings = [e["message"] for kind, e in events if kind == "warning"]
    assert any("provider outage" in w for w in warnings)
    assert any("shipped the source resume verbatim" in w for w in warnings)


def test_step2_emits_integrity_warning_before_result(client, fake_llms, monkeypatch):
    """Run 14751ff9 (Nov 6 2026): with EMPTY user notes the model invented
    'cut manual data-ingestion effort by 40%'. The integrity tripwire must
    now surface such claims as a warning event immediately before the
    result, so the user reviews the drafted numbers."""
    class InventingCreativeLLM(FakeCreativeLLM):
        def invoke(self, messages):
            return AIMessage(content="## Skills\nPython, Docker\n## Experience\n"
                                     "Built ML pipelines. Cut manual data-ingestion effort by 40%.")

    fake_llms.set("creative", InventingCreativeLLM())
    r = client.post("/api/v1/step2",
                    data={"job_description": JD, "resume_text": RESUME_TEXT,
                          "notes": "- Built ML pipelines with Docker"})
    events = parse_sse(r.text)
    kinds = [kind for kind, _ in events]
    assert kinds[-1] == "result"
    assert "error" not in kinds

    warnings = [e for kind, e in events if kind == "warning"]
    # Non-empty notes suppress the auto-detected-gaps warning, so the only
    # warning in this stream must be the integrity one.
    assert len(warnings) == 1
    assert "Integrity check" in warnings[0]["message"]
    assert "40%" in warnings[0]["message"]
    assert kinds.index("warning") == len(kinds) - 2      # directly precedes result


def test_step2_result_payload_carries_integrity_and_versions(client, fake_llms, monkeypatch):
    """QW1/QW2/QW3: the final result payload carries the forensic prompt
    stamps, the scrubber's removal list, and the writer's declined requests
    (the ResultsDashboard renders them as the Integrity tab)."""
    from agent.nodes.improver import IMPROVER_PROMPT_VERSION
    from agent.nodes.cover_letter import COVER_LETTER_PROMPT_VERSION
    from agent.nodes.interview_prep import INTERVIEW_PREP_PROMPT_VERSION

    class InventingDecliningLLM(FakeCreativeLLM):
        def invoke(self, messages):
            return AIMessage(content="## Skills\nPython, Docker\n## Experience\n"
                                     "Built ML pipelines. Cut manual data-ingestion effort by 40%.\n\n"
                                     "DECLINED: Experience with n8n")

    fake_llms.set("creative", InventingDecliningLLM())
    r = client.post("/api/v1/step2",
                    data={"job_description": JD, "resume_text": RESUME_TEXT,
                          "notes": "I used k8s at work"})
    events = parse_sse(r.text)
    assert events[-1][0] == "result"
    payload = events[-1][1]

    assert payload["declined_requests"] == ["Experience with n8n"]
    # The fabricated 40% was deterministically scrubbed -> it lands in the
    # removals list ("what we removed & why"), not silently in the resume.
    assert any("40%" in m for m in payload["removals"])
    assert "40%" not in payload["optimized_resume"]

    pv = payload["prompt_versions"]
    assert pv["improver"] == IMPROVER_PROMPT_VERSION
    assert pv["cover-letter"] == COVER_LETTER_PROMPT_VERSION
    assert pv["interview-prep"] == INTERVIEW_PREP_PROMPT_VERSION
    # Both fan-out siblings ship their own stamp (reducer merge, not clobber).
    assert pv["polisher"]

    # MR5: per-task token accounting always rides the result payload. The
    # fake-invoke harness bypasses the callback layer (fakes replace whole
    # chains), so the totals are zeroed here - the exact numbers are
    # asserted in the WIRE tests, which run real chat-model calls.
    usage = payload["token_usage"]
    assert set(usage) == {"prompt_tokens", "completion_tokens",
                          "total_tokens", "llm_calls"}
    assert usage["llm_calls"] == 0 and usage["total_tokens"] == 0
    # The per-task view follows the same rule: no callbacks fire, so there
    # is nothing to attribute - an EMPTY map, not zeroed buckets.
    assert payload["task_usage"] == {}


def test_cover_letter_fabricated_metrics_are_flagged(client, fake_llms,
                                                    monkeypatch):
    """Live run 22e943c6 (Nov 11 2026): the cover letter fabricated "70%"
    and "45%" - numbers absent from every input - because the resume
    path's unevidenced-metric tripwire never watched the letter. The
    letter now gets the same scan (evidence = source resume + user notes)
    surfaced as its own warning event + payload key."""
    class FabricatingLetterLLM:
        def invoke(self, messages):
            return AIMessage(content=(
                "Dear Hiring Manager,\n\n"
                "I reduced manual processing time by 70% for a climate-data "
                "client and increased user engagement by 45%.\n\n"
                "Sincerely, Jane Roe"))

    fake_llms.set("fast", FabricatingLetterLLM())
    r = client.post("/api/v1/step2",
                    data={"job_description": JD, "resume_text": RESUME_TEXT,
                          "notes": "- Built ML pipelines with Docker"})
    events = parse_sse(r.text)
    kinds = [kind for kind, _ in events]
    assert kinds[-1] == "result"

    payload = events[-1][1]
    assert payload["cover_letter_metrics"] == ["70%", "45%"]
    # no cross-contamination: the letter's findings live in their own
    # channel - the resume path's accumulator is untouched
    assert payload["unevidenced_metrics"] == []

    warnings = [e for kind, e in events if kind == "warning"]
    # clean resume draft + non-empty notes -> the letter's warning is the
    # only one, and it lands directly before the result like the resume's
    assert len(warnings) == 1
    assert "cover letter" in warnings[0]["message"]
    assert "70%" in warnings[0]["message"] and "45%" in warnings[0]["message"]
    assert kinds.index("warning") == len(kinds) - 2


def test_cover_letter_unevidenced_tools_shipped_and_warned(client, fake_llms,
                                                           monkeypatch):
    """Run 4afa44cb: the letter shipped 'n8n-style automation' and tool
    name-drops the resume scrubber caught. The node now removes those
    sentences, ships the tool names in their own payload channel, and emits
    a dedicated SSE warning beside the metric one."""
    class ToolClaimingLetterLLM:
        def invoke(self, messages):
            return AIMessage(content=(
                "Dear Hiring Manager,\n\n"
                "I have led n8n-style automation programs and built Cursor-based "
                "demos for internal teams. I would bring that rigor to your role.\n\n"
                "Sincerely, Jane Roe"))

    fake_llms.set("fast", ToolClaimingLetterLLM())
    r = client.post("/api/v1/step2",
                    data={"job_description": JD, "resume_text": RESUME_TEXT,
                          "notes": ""})
    events = parse_sse(r.text)
    payload = events[-1][1]
    assert {"n8n", "Cursor"} <= set(payload["cover_letter_unevidenced_tools"])
    assert "n8n" not in payload["cover_letter"].lower()
    assert "Cursor" not in payload["cover_letter"]
    assert payload["cover_letter_metrics"] == []
    warnings = [e for kind, e in events if kind == "warning"]
    assert any("tool name" in w["message"] and "n8n" in w["message"]
               for w in warnings)


def test_cover_letter_evidenced_metrics_pass_clean(client, fake_llms,
                                                  monkeypatch):
    """The scan's positive control: numbers the USER NOTES evidence are
    legitimate letter content and raise no cover-letter warning."""
    class EvidencedLetterLLM:
        def invoke(self, messages):
            return AIMessage(content=(
                "Dear Hiring Manager,\n\n"
                "At work I reduced manual processing time by 70% and would "
                "bring the same rigor to your team.\n\n"
                "Sincerely, Jane Roe"))

    fake_llms.set("fast", EvidencedLetterLLM())
    r = client.post("/api/v1/step2",
                    data={"job_description": JD, "resume_text": RESUME_TEXT,
                          "notes": "I reduced manual processing time by 70% at work"})
    events = parse_sse(r.text)
    assert events[-1][0] == "result"

    payload = events[-1][1]
    assert payload["cover_letter_metrics"] == []
    warnings = [e for kind, e in events if kind == "warning"]
    assert not any("cover letter" in w["message"] for w in warnings)


def test_step2_result_payload_carries_requirement_table(client, fake_llms):
    """MR2: the SSE result payload ships the deterministic requirement-fit
    table (covered/partial/gap rows with evidence terms and human reasons),
    which the ResultsDashboard renders as its Fit tab."""
    r = client.post("/api/v1/step2",
                    data={"job_description": JD, "resume_text": RESUME_TEXT,
                          "notes": ""})
    events = parse_sse(r.text)
    assert events[-1][0] == "result"
    payload = events[-1][1]

    rows = payload["requirement_matches"]
    assert len(rows) == 1
    row = rows[0]
    assert row["requirement"] == "Python engineer with Docker and Kubernetes experience."
    assert row["status"] == "partial"
    assert row["evidence"] == ["python", "docker"]
    assert row["missing"] == ["kubernetes"]
    assert row["reason"] == "Covers python, docker; missing kubernetes."


# ==========================================
# Queue and concurrency semantics
# ==========================================

def test_queue_full_emits_error_event_not_http(client, fake_llms, monkeypatch):
    monkeypatch.setattr(server_app, "_QUEUE_MAX", 0)
    r = client.post("/api/v1/step1",
                    data={"job_description": JD, "resume_text": RESUME_TEXT})
    events = parse_sse(r.text)
    assert len(events) == 1
    kind, payload = events[0]
    assert kind == "error"
    assert "queue is full" in payload["message"]


def test_run_waits_for_free_slot_when_pipeline_busy(client, fake_llms):
    assert server_app._RUN_LOCK.acquire(blocking=False)
    timer = threading.Timer(0.6, server_app._RUN_LOCK.release)
    timer.start()
    try:
        r = client.post("/api/v1/step1",
                        data={"job_description": JD, "resume_text": RESUME_TEXT})
    finally:
        timer.cancel()
    events = parse_sse(r.text)
    assert any(s.startswith("Waiting for a free pipeline slot")
               for s in _statuses(events))
    assert events[-1][0] == "done"  # completed after the slot freed


def test_max_concurrent_runs_env_parsing_and_clamping(monkeypatch):
    monkeypatch.delenv("MAX_CONCURRENT_RUNS", raising=False)
    assert server_app._max_concurrent_runs_from_env() == 1
    for bad in ("0", "-1", "abc", ""):
        monkeypatch.setenv("MAX_CONCURRENT_RUNS", bad)
        assert server_app._max_concurrent_runs_from_env() == 1, bad
    monkeypatch.setenv("MAX_CONCURRENT_RUNS", "4")
    assert server_app._max_concurrent_runs_from_env() == 4
    monkeypatch.setenv("MAX_CONCURRENT_RUNS", "99")
    assert server_app._max_concurrent_runs_from_env() == 16


def test_max_concurrent_runs_two_isolates_byok_and_queues_third(client, fake_llms, monkeypatch):
    from types import SimpleNamespace
    from fastapi.testclient import TestClient

    monkeypatch.setenv("MAX_CONCURRENT_RUNS", "2")
    monkeypatch.setattr(server_app, "_QUEUE_MAX", 5)

    barrier = threading.Barrier(2, timeout=5.0)
    both_active = threading.Event()
    release_gate = threading.Event()
    state_lock = threading.Lock()
    active_count = {"n": 0}
    seen_keys: dict[str, str] = {}

    class _ConcurrentFakeGraph:
        def stream(self, state, config=None, stream_mode="updates", subgraphs=False):
            tid = config["configurable"]["thread_id"]
            with state_lock:
                active_count["n"] += 1
                is_first_wave = active_count["n"] <= 2 and not both_active.is_set()
            yield {"loader": {"resume_text": RESUME_TEXT}}
            if is_first_wave:
                barrier.wait()
                both_active.set()
                release_gate.wait(timeout=5.0)
            key_after_yield = active_groq_key() or ""
            with state_lock:
                seen_keys[tid] = key_after_yield
            yield {"scanner": {"missing_skills": key_after_yield}}

        def get_state(self, config):
            tid = config["configurable"]["thread_id"]
            with state_lock:
                key_val = seen_keys.get(tid, "")
            return SimpleNamespace(values={"missing_skills": key_val, "job_posting_findings": []})

    monkeypatch.setattr(runners, "agent_app", _ConcurrentFakeGraph())

    responses: dict[str, list[tuple[str, dict]]] = {}
    errors: list[BaseException] = []

    def _post_step1(label: str, api_key: str) -> None:
        try:
            tc = TestClient(server_app.app)
            r = tc.post(
                "/api/v1/step1",
                data={"job_description": JD, "resume_text": RESUME_TEXT},
                headers={"X-Groq-Api-Key": api_key},
            )
            assert r.status_code == 200
            responses[label] = parse_sse(r.text)
        except BaseException as exc:
            errors.append(exc)

    ta = threading.Thread(target=_post_step1, args=("A", "gsk-conc-key-A"))
    tb = threading.Thread(target=_post_step1, args=("B", "gsk-conc-key-B"))
    tc = threading.Thread(target=_post_step1, args=("C", "gsk-conc-key-C"))
    started: list[threading.Thread] = []
    try:
        ta.start()
        started.append(ta)
        tb.start()
        started.append(tb)
        assert both_active.wait(timeout=5.0), "Two concurrent runs did not enter together!"

        tc.start()
        started.append(tc)
        deadline = time.monotonic() + 5.0
        while time.monotonic() < deadline:
            with server_app._QUEUE_LOCK:
                if server_app._QUEUE_LEN >= 1:
                    break
            time.sleep(0.01)
        assert server_app._QUEUE_LEN >= 1, "Third request never queued behind the two active slots!"
    finally:
        release_gate.set()
        for t in started:
            t.join(timeout=10)

    assert errors == [], errors
    for label, expected_key in (("A", "gsk-conc-key-A"), ("B", "gsk-conc-key-B"), ("C", "gsk-conc-key-C")):
        evs = responses[label]
        assert evs[-1][0] == "done", (label, evs)
        assert evs[-1][1]["missing_skills"] == expected_key
    assert any(s.startswith("Waiting for a free pipeline slot") for s in _statuses(responses["C"]))
    assert server_app._QUEUE_LEN == 0
    assert server_app._RUN_LOCK._active == 0
    assert not server_app._RUN_LOCK.locked()


def test_max_concurrent_runs_two_with_queue_one_rejects_fourth(client, fake_llms, monkeypatch):
    from types import SimpleNamespace
    from fastapi.testclient import TestClient

    monkeypatch.setenv("MAX_CONCURRENT_RUNS", "2")
    monkeypatch.setattr(server_app, "_QUEUE_MAX", 1)

    active_cond = threading.Condition()
    active_count = {"n": 0}
    release_gate = threading.Event()

    class _HoldingGraph:
        def stream(self, state, config=None, stream_mode="updates", subgraphs=False):
            with active_cond:
                active_count["n"] += 1
                active_cond.notify_all()
            yield {"loader": {"resume_text": RESUME_TEXT}}
            release_gate.wait(timeout=5.0)
            yield {"scanner": {"missing_skills": active_groq_key() or ""}}

        def get_state(self, config):
            return SimpleNamespace(values={"missing_skills": "", "job_posting_findings": []})

    monkeypatch.setattr(runners, "agent_app", _HoldingGraph())

    responses: dict[str, list[tuple[str, dict]]] = {}
    errors: list[BaseException] = []

    def _run_req(label: str, key: str) -> None:
        try:
            tc = TestClient(server_app.app)
            r = tc.post(
                "/api/v1/step1",
                data={"job_description": JD, "resume_text": RESUME_TEXT},
                headers={"X-Groq-Api-Key": key},
            )
            responses[label] = parse_sse(r.text)
        except BaseException as exc:
            errors.append(exc)

    t1 = threading.Thread(target=_run_req, args=("1", "gsk-q-1"))
    t2 = threading.Thread(target=_run_req, args=("2", "gsk-q-2"))
    t3 = threading.Thread(target=_run_req, args=("3", "gsk-q-3"))
    started: list[threading.Thread] = []
    try:
        t1.start()
        started.append(t1)
        t2.start()
        started.append(t2)
        with active_cond:
            assert active_cond.wait_for(lambda: active_count["n"] == 2, timeout=5.0)

        t3.start()
        started.append(t3)
        deadline = time.monotonic() + 5.0
        while time.monotonic() < deadline:
            with server_app._QUEUE_LOCK:
                if server_app._QUEUE_LEN == 1:
                    break
            time.sleep(0.01)
        assert server_app._QUEUE_LEN == 1

        r4 = TestClient(server_app.app).post(
            "/api/v1/step1",
            data={"job_description": JD, "resume_text": RESUME_TEXT},
            headers={"X-Groq-Api-Key": "gsk-q-4"},
        )
        ev4 = parse_sse(r4.text)
        assert len(ev4) == 1
        assert ev4[0][0] == "error"
        assert ev4[0][1]["code"] == "QUEUE_FULL"
    finally:
        release_gate.set()
        for t in started:
            t.join(timeout=10)

    assert errors == [], errors
    for lbl in ("1", "2", "3"):
        assert responses[lbl][-1][0] == "done", (lbl, responses[lbl])
    assert any(s.startswith("Waiting for a free pipeline slot") for s in _statuses(responses["3"]))
    assert server_app._QUEUE_LEN == 0
    assert server_app._RUN_LOCK._active == 0
    assert not server_app._RUN_LOCK.locked()


def test_pipeline_slot_pool_wakes_all_waiters_on_capacity_increase(monkeypatch):
    monkeypatch.setenv("MAX_CONCURRENT_RUNS", "1")
    assert server_app._RUN_LOCK.acquire(blocking=False)

    entered_lock = threading.Lock()
    entered = 0
    all_entered = threading.Event()
    barrier = threading.Barrier(2, timeout=3.0)
    passed_lock = threading.Lock()
    barrier_passed = 0
    errors: list[BaseException] = []

    def _waiter() -> None:
        nonlocal entered, barrier_passed
        acquired_slot = False
        try:
            with entered_lock:
                entered += 1
                if entered == 2:
                    all_entered.set()
            acquired_slot = server_app._RUN_LOCK.acquire()
            assert acquired_slot, "waiter failed to acquire slot"
            barrier.wait()
            with passed_lock:
                barrier_passed += 1
        except BaseException as exc:
            errors.append(exc)
        finally:
            if acquired_slot:
                server_app._RUN_LOCK.release()

    t1 = threading.Thread(target=_waiter)
    t2 = threading.Thread(target=_waiter)
    released_initial = False
    try:
        t1.start()
        t2.start()
        assert all_entered.wait(timeout=3.0)
        wait_deadline = time.monotonic() + 3.0
        while time.monotonic() < wait_deadline:
            with server_app._RUN_LOCK._cond:
                waiters = getattr(server_app._RUN_LOCK._cond, "_waiters", None)
                if waiters is None or len(waiters) >= 2:
                    break
            time.sleep(0.01)
        time.sleep(0.05)

        monkeypatch.setenv("MAX_CONCURRENT_RUNS", "3")
        server_app._RUN_LOCK.release()
        released_initial = True

        t1.join(timeout=5.0)
        t2.join(timeout=5.0)
    finally:
        barrier.abort()
        with server_app._RUN_LOCK._cond:
            should_release = not released_initial and server_app._RUN_LOCK._active > 0
        if should_release:
            server_app._RUN_LOCK.release()
        for t in (t1, t2):
            if t.ident is not None:
                t.join(timeout=5.0)

    assert not t1.is_alive() and not t2.is_alive()
    assert errors == [], errors
    assert barrier_passed == 2
    with server_app._RUN_LOCK._cond:
        assert server_app._RUN_LOCK._active == 0


# ==========================================
# Artifact downloads
# ==========================================

def test_artifact_download_roundtrip(client, monkeypatch, tmp_path):
    monkeypatch.setattr(agent.config, "OUTPUT_ROOT", tmp_path)
    session = str(uuid.uuid4())
    session_dir = tmp_path / session
    session_dir.mkdir()
    (session_dir / "resume_optimized.pdf").write_bytes(b"%PDF-1.4 resume")
    (session_dir / "cover_letter.pdf").write_bytes(b"%PDF-1.4 cover")
    (session_dir / "resume.docx").write_bytes(b"PK\x03\x04 docx bytes")
    (session_dir / "resume.tex").write_text("\\documentclass{article}")

    pdf = client.get(f"/api/v1/artifacts/{session}/resume-pdf",
                     params={"file": "resume_optimized.pdf"})
    assert pdf.status_code == 200
    assert pdf.headers["content-type"].startswith("application/pdf")
    assert "resume_optimized.pdf" in pdf.headers["content-disposition"]
    assert pdf.content.startswith(b"%PDF")

    cover = client.get(f"/api/v1/artifacts/{session}/cover-pdf",
                       params={"file": "cover_letter.pdf"})
    assert cover.status_code == 200

    docx = client.get(f"/api/v1/artifacts/{session}/resume-docx",
                      params={"file": "resume.docx"})
    assert docx.status_code == 200
    assert docx.headers["content-type"].startswith(
        "application/vnd.openxmlformats-officedocument.wordprocessingml.document")

    tex = client.get(f"/api/v1/artifacts/{session}/resume-tex",
                     params={"file": "resume.tex"})
    assert tex.status_code == 200
    assert tex.headers["content-type"].startswith("text/x-tex")


def test_artifact_unknown_session_or_kind_is_404(client, monkeypatch, tmp_path):
    monkeypatch.setattr(agent.config, "OUTPUT_ROOT", tmp_path)
    session = str(uuid.uuid4())
    (tmp_path / session).mkdir()

    assert client.get(f"/api/v1/artifacts/{session}/resume-pdf",
                      params={"file": "missing.pdf"}).status_code == 404
    assert client.get(f"/api/v1/artifacts/not-a-uuid/resume-pdf",
                      params={"file": "x.pdf"}).status_code == 404
    assert client.get(f"/api/v1/artifacts/{session}/resume-xls",
                      params={"file": "resume.pdf"}).status_code == 404


def test_artifact_traversal_is_contained(client, monkeypatch, tmp_path):
    monkeypatch.setattr(agent.config, "OUTPUT_ROOT", tmp_path)
    session = str(uuid.uuid4())
    (tmp_path / session).mkdir()
    (tmp_path / "outside_secret.pdf").write_bytes(b"%PDF")

    # Path.name strips the '../' component, so the probe looks for a
    # non-existent file inside the session dir and is contained by construction.
    r = client.get(f"/api/v1/artifacts/{session}/resume-pdf",
                   params={"file": "../outside_secret.pdf"})
    assert r.status_code == 404


# ==========================================
# App-wide basic auth
# ==========================================

def test_auth_required_when_configured(client, monkeypatch):
    monkeypatch.setattr(server_app, "AUTH_CREDENTIALS", ("admin", "s3cret"))
    r = client.get("/api/v1/health")
    assert r.status_code == 401
    assert "basic" in r.headers["www-authenticate"].lower()

    r_wrong = client.get("/api/v1/health", auth=("admin", "nope"))
    assert r_wrong.status_code == 401

    r_ok = client.get("/api/v1/health", auth=("admin", "s3cret"))
    assert r_ok.status_code == 200


def test_api_documentation_not_exposed(client, monkeypatch):
    # FastAPI's built-in docs don't inherit app-level auth dependencies, so
    # the schema routes are disabled entirely (internal API; the BFF owns
    # the public contract).
    assert client.get("/openapi.json").status_code == 404
    assert client.get("/docs").status_code == 404


def test_open_access_when_auth_not_configured(client):
    assert client.get("/api/v1/health").status_code == 200


# ==========================================
# BYO Groq key (browser-extension BYOK support)
# ==========================================

BYO_KEY = "gsk_client_supplied_for_tests"


class _FakeChain:
    def with_fallbacks(self, fallbacks, **kwargs):
        return self

    def invoke(self, messages):  # duck-typed delegate for Easy stubbing
        return "invoked"


def test_groq_key_override_rebinds_and_restores():
    recorded: list[tuple[str, str | None]] = []

    def fake_model_factory(*, provider, model, temperature, reasoning_effort=None,
                           api_key=None, timeout_seconds=None, max_retries=None,
                           base_url=""):
        recorded.append((model, api_key))
        return _FakeChain()

    adapter = LiveProviderAdapter(model_factory=fake_model_factory)
    gw = LLMGateway(adapter=adapter)

    assert gw.active_api_key() is None
    with gw.key_override(BYO_KEY):
        assert gw.active_api_key() == BYO_KEY

        # First lookup lazily builds and caches the 3-tier strict chain
        assert gw.get_model("strict").invoke([]) == "invoked"
        assert len(recorded) == 3
        assert all(key == BYO_KEY for _, key in recorded)
        assert not any(BYO_KEY in str(k) for k in adapter._cache)
        assert any(
            k[0] == agent.llm_gateway._hash_api_key(BYO_KEY) and k[3] == "strict"
            for k in adapter._cache
        )

        # Subsequent lookups reuse the cached strict chain without rebuilding
        assert gw.get_model("strict").invoke([]) == "invoked"
        assert len(recorded) == 3

        # Fast builds lazily on first demand (2 tiers), then caches too
        assert gw.get_model("fast").invoke([]) == "invoked"
        assert len(recorded) == 5
        assert all(key == BYO_KEY for _, key in recorded)
        assert gw.get_model("fast").invoke([]) == "invoked"
        assert len(recorded) == 5

        with pytest.raises(RuntimeError):
            with gw.key_override("gsk_nested_key"):
                assert gw.active_api_key() == "gsk_nested_key"
                raise RuntimeError("boom")
        assert gw.active_api_key() == BYO_KEY

    assert gw.active_api_key() is None


def test_stream_step1_clears_groq_key_after_run(fake_llms, clean_name_register):
    events = list(runners.stream_step1(JD, RESUME_TEXT, None, groq_api_key=BYO_KEY))
    assert active_groq_key() is None
    assert events[-1]["type"] == "done"


def test_step_passes_client_groq_key_header_to_runner(client, fake_llms,
                                                      clean_name_register, monkeypatch):
    captured: dict[str, str | None] = {}
    original_step1, original_step2 = runners.stream_step1, runners.stream_step2

    def spy_step1(job_description, resume_source, session, groq_api_key=None):
        captured["step1"] = groq_api_key
        return original_step1(job_description, resume_source, session, groq_api_key)

    def spy_step2(job_description, resume_source, notes, session,
                  groq_api_key=None, **kwargs):
        captured["step2"] = groq_api_key
        return original_step2(job_description, resume_source, notes, session,
                              groq_api_key, **kwargs)

    monkeypatch.setattr(runners, "stream_step1", spy_step1)
    monkeypatch.setattr(runners, "stream_step2", spy_step2)

    # step1 carries the header; step2 intentionally does not
    r1 = client.post("/api/v1/step1",
                     data={"job_description": JD, "resume_text": RESUME_TEXT},
                     headers={server_app._CLIENT_GROQ_KEY_HEADER: BYO_KEY})
    _ = parse_sse(r1.text)
    assert captured["step1"] == BYO_KEY

    r2 = client.post("/api/v1/step2",
                     data={"job_description": JD, "resume_text": RESUME_TEXT})
    _ = parse_sse(r2.text)
    assert captured["step2"] is None


def test_step2_forwards_resume_theme_and_resolves_the_look(
        client, fake_llms, monkeypatch):
    """Round 14: the step-2 Form field reaches the runner and the look is
    resolved ONCE (per-request wins -> env knob -> default); the endpoint
    passes the raw value through - downstream owns the fallbacks."""
    from server.runners import _resolve_theme

    # resolution unit contract
    assert _resolve_theme("serif") == "serif"
    assert _resolve_theme("bogus") == "classic"
    monkeypatch.setattr(agent.config, "RESUME_THEME", "modern")
    assert _resolve_theme("") == "modern"
    assert _resolve_theme("hacker-green") == "modern"  # env fallback
    monkeypatch.setattr(agent.config, "RESUME_THEME", "bogus-env")
    assert _resolve_theme("") == "classic"  # bogus env falls back too
    monkeypatch.setattr(agent.config, "RESUME_THEME", "")
    assert _resolve_theme("serif") == "serif"  # request still wins

    # the endpoint forwards the raw form value to the runner
    received: dict = {}

    def fake_stream(job_description, resume_source, notes, session,
                    groq_api_key=None, include_original=False,
                    resume_theme=""):
        received["resume_theme"] = resume_theme
        yield {"type": "result", "session": session or "stub",
               "artifacts": [], "score": 0, "score_class": "bad",
               "resume_theme": resume_theme, "status": "done"}

    monkeypatch.setattr(runners, "stream_step2", fake_stream)
    r = client.post("/api/v1/step2",
                    data={"job_description": JD, "resume_text": RESUME_TEXT,
                          "resume_theme": "modern"})
    assert r.status_code == 200
    _ = parse_sse(r.text)
    assert received["resume_theme"] == "modern"


def test_health_with_user_key_validates_that_key(client, monkeypatch):
    seen: dict[str, str] = {}

    def fake_status(key, *args, **kwargs):
        seen["key"] = key
        return True, "API reachable (99 models)."

    adapter = FakeProviderAdapter(models_status_fn=fake_status)
    monkeypatch.setattr(server_app.agent_config, "ALLOWED_JOB_URL_DOMAINS",
                        set())
    with use_gateway(LLMGateway(adapter=adapter)):
        body = client.get("/api/v1/health",
                          headers={server_app._CLIENT_GROQ_KEY_HEADER: BYO_KEY}).json()
    assert seen["key"] == BYO_KEY
    assert set(body.keys()) == {"ok", "message", "url_import", "limits", "license", "llm", "storage"}
    assert body["ok"] is True
    assert body["message"] == "API reachable (99 models)."
    assert body["url_import"] == {"enabled": False, "allowed_domains": []}
    assert body["limits"] == server_app._edge_limits()
    assert isinstance(body["license"], dict)
    assert body["llm"] == {
        "default_provider": server_app.agent_config.LLM_PROVIDER,
        "local_providers_enabled": server_app.agent_config.local_llm_providers_allowed(),
        "supported_providers": list(server_app.SUPPORTED_CLIENT_PROVIDERS),
    }

    # no header -> unchanged behavior (pre-parse comes from startup state)
    assert client.get("/api/v1/health").status_code == 200


def test_client_groq_key_header_is_sanitized():
    from fastapi import Request as _Request  # local import keeps the test lint-clean

    req = _Request({"type": "http", "query_string": b"", "headers": [(b"x-groq-api-key", b"  gsk_x  ")]})
    assert server_app._client_groq_key(req) == "gsk_x"

    req_empty = _Request({"type": "http", "query_string": b"", "headers": []})
    assert server_app._client_groq_key(req_empty) is None


# ==========================================
# MR3: durable, reattachable runs (run_store + recovery)
# ==========================================
# Live defects this round closes (Nov 11 2026): a crashed attempt's scoring
# snapshot (best_result / score / ats) leaked into the next attempt on the
# same thread - live runs 29afd91b / 62725081 shipped ATS 56.2 while the
# SHIPPED resume recomputed to 37.5 / 43.8, and the 7.4s score-59
# "recovery" was a band-aid stitch of half-completed checkpoints. The
# notes injection was also invisible on every resumed invoke's trace
# (untraced update_state).

@pytest.fixture(autouse=True)
def runs_db(tmp_path, monkeypatch):
    """Hermetic runs ledger + profile store per test (both read their
    config paths dynamically, so the monkeypatch is enough)."""
    path = tmp_path / "runs.sqlite3"
    monkeypatch.setattr(agent.config, "RUNS_DB_PATH", str(path))
    monkeypatch.setattr(agent.config, "PROFILE_DB_PATH",
                        str(tmp_path / "profile.sqlite3"))
    monkeypatch.setattr(agent.config, "PROFILE_DB_ENABLED", True)
    return path


def test_save_upload_saves_into_app_owned_upload_dir(tmp_path, monkeypatch):
    from fastapi import UploadFile

    upload_dir = tmp_path / "app_owned_uploads"
    monkeypatch.setattr(agent.config, "OUTPUT_UPLOAD_DIR", upload_dir)
    upload = UploadFile(file=io.BytesIO(b"fake-pdf-bytes"),
                        filename="Resume.pdf")
    path = Path(server_app._save_upload(upload))
    assert path.parent.resolve() == upload_dir.resolve()
    assert path.name.startswith("resume_upload_")
    assert path.suffix == ".pdf"
    assert path.exists() and path.stat().st_size > 0
    path.unlink()


def test_sweep_orphaned_uploads_removes_only_stale_app_files(tmp_path, monkeypatch):
    upload_dir = tmp_path / "app_owned_uploads"
    upload_dir.mkdir()
    monkeypatch.setattr(agent.config, "OUTPUT_UPLOAD_DIR", upload_dir)
    old_mtime = time.time() - (agent.config.OUTPUT_RETENTION_HOURS + 1) * 3600
    stale = upload_dir / "resume_upload_stale.pdf"
    stale.write_bytes(b"stale")
    os.utime(stale, (old_mtime, old_mtime))
    fresh = upload_dir / "resume_upload_fresh.pdf"
    fresh.write_bytes(b"fresh")
    unrelated = upload_dir / "unrelated.txt"
    unrelated.write_bytes(b"unrelated")
    os.utime(unrelated, (old_mtime, old_mtime))

    removed = agent.config._sweep_orphaned_uploads()

    assert removed == 1
    assert not stale.exists()
    assert fresh.exists()
    assert unrelated.exists()


def test_runs_endpoint_roundtrips_step1_and_step2(client, fake_llms):
    r1 = client.post("/api/v1/step1",
                     data={"job_description": JD, "resume_text": RESUME_TEXT})
    session = parse_sse(r1.text)[-1][1]["session"]

    row = client.get(f"/api/v1/runs/{session}").json()
    assert row["status"] == "awaiting_notes"   # durable review checkpoint
    assert row["step"] == "step1"
    assert "Kubernetes" in row["missing_skills"]
    assert row["result"] is None

    r2 = client.post("/api/v1/step2",
                     data={"job_description": JD, "resume_text": RESUME_TEXT,
                           "notes": "I used k8s at work", "session": session})
    assert parse_sse(r2.text)[-1][0] == "result"

    row = client.get(f"/api/v1/runs/{session}").json()
    assert row["status"] == "done"
    assert row["result"]["optimized_resume"].strip()
    assert row["session"] == session


def test_runs_ledger_records_failures_with_reason(client, fake_llms,
                                                  monkeypatch):
    import agent.url_fetch as url_fetch

    def _boom(url):
        raise ValueError("provider exploded")

    # the loader is the graph entry point -> fails the run (BB1 Phase B
    # made the writer failure degrade to a fallback, so the ledger-failure
    # vehicle moved to the loader's URL fetch, which stays a hard error).
    # The URL must pass the static preflight (allowlisted HTTPS) so the
    # fetch-time failure reaches the ledger.
    monkeypatch.setattr(url_fetch, "ALLOWED_JOB_URL_DOMAINS", {"example.com"})
    monkeypatch.setattr(agent.nodes.loader, "_fetch_job_description", _boom)
    known = "66666666-6666-6666-6666-666666666666"
    r = client.post("/api/v1/step2",
                    data={"job_description": "https://example.com/job",
                          "resume_text": RESUME_TEXT,
                          "notes": "", "session": known})
    events = parse_sse(r.text)
    assert events[-1][0] == "error"

    row = client.get(f"/api/v1/runs/{known}").json()
    assert row["status"] == "failed"
    assert "provider exploded" in row["error"]


def test_runs_endpoint_unknown_or_invalid_session_is_404(client):
    assert client.get(
        f"/api/v1/runs/{uuid.uuid4()}").status_code == 404
    assert client.get("/api/v1/runs/not-a-uuid").status_code == 404


def test_recover_interrupted_marks_running_rows_failed(runs_db):
    import sqlite3

    store = default_workspace_store()
    store.start_run("11111111-1111-1111-1111-111111111111", "step2")
    store.finish_scan("22222222-2222-2222-2222-222222222222",
                      "- Kubernetes")
    store.supersede_run("33333333-3333-3333-3333-333333333333", "done elsewhere")

    recovered = store.recover_interrupted_runs()
    assert recovered == 1
    dead = store.get_run("11111111-1111-1111-1111-111111111111")
    assert dead["status"] == "failed"
    assert "backend restart" in dead["error"]

    # the durable review checkpoint survives a restart UNtouched
    alive = store.get_run("22222222-2222-2222-2222-222222222222")
    assert alive["status"] == "awaiting_notes"
    assert alive["missing_skills"] == "- Kubernetes"
    # superseded rows are never mistaken for interrupted work
    assert store.get_run("33333333-3333-3333-3333-333333333333")["status"] \
        == "superseded"

    # second recovery is a no-op
    assert store.recover_interrupted_runs() == 0
    with sqlite3.connect(str(runs_db)) as conn:
        assert conn.execute("SELECT COUNT(*) FROM runs WHERE status='running'"
                            ).fetchone()[0] == 0


def test_run_store_purges_expired_rows(runs_db):
    import sqlite3

    store = default_workspace_store()
    store.start_run("44444444-4444-4444-4444-444444444444", "step1")
    with sqlite3.connect(str(runs_db)) as conn:
        conn.execute("UPDATE runs SET created_at = 0, updated_at = 0"
                     " WHERE session = '44444444-4444-4444-4444-444444444444'")

    store.start_run("55555555-5555-5555-5555-555555555555", "step2")

    assert store.get_run("44444444-4444-4444-4444-444444444444") is None
    assert store.get_run("55555555-5555-5555-5555-555555555555") is not None


def test_run_store_concurrent_writes_all_rows(runs_db):
    """WAL + busy_timeout let several ledger connections write one SQLite file
    without losing a row to `database is locked`."""
    sessions = [f"concurrent-session-{i:02d}" for i in range(12)]
    store = default_workspace_store()

    def write(session):
        store.write_run(session, "done")

    with concurrent.futures.ThreadPoolExecutor(max_workers=6) as pool:
        list(pool.map(write, sessions))

    for session in sessions:
        row = store.get_run(session)
        assert row is not None, session
        assert row["status"] == "done"


def test_step2_recovery_recomputes_stale_ats_snapshot(client, fake_llms,
                                                      clean_name_register):
    """THE defect: mid-pipeline leftovers + a stale best_result snapshot on
    the thread must never leak into the recovery attempt."""
    r1 = client.post("/api/v1/step1",
                     data={"job_description": JD, "resume_text": RESUME_TEXT})
    session = parse_sse(r1.text)[-1][1]["session"]
    config = {"configurable": {"thread_id": session}}

    # Fabricate the crashed-attempt shape: past ats_check (best snapshot
    # written), died in the polisher/reviewer loop.
    agent.agent_app.update_state(
        config,
        {"optimized_resume": "STALE DRAFT", "score": 59,
         "ats_percentage": 56.2, "iteration": 1, "ats_result": "STALE",
         "llm_quality_score": 85,
         "best_result": {"score": 59, "optimized_resume": "STALE DRAFT",
                         "ats_percentage": 56.2, "ats_result": "STALE",
                         "llm_quality_score": 85, "requirement_matches": []}},
        as_node="polisher")
    assert agent.agent_app.get_state(config).next == ("reviewer",)

    r2 = client.post("/api/v1/step2",
                     data={"job_description": JD, "resume_text": RESUME_TEXT,
                           "notes": "I used k8s at work", "session": session})
    events = parse_sse(r2.text)
    kinds = [kind for kind, _ in events]
    assert kinds[-1] == "result"
    warnings = [e for kind, e in events if kind == "warning"]
    assert any("Recovered an interrupted run" in w["message"] for w in warnings)

    result = events[-1][1]
    # the stale snapshot is gone: fresh score from the fresh draft
    assert result["optimized_resume"] != "STALE DRAFT"
    assert result["ats_percentage"] != 56.2
    expected = round(agent.config.ATS_SCORE_WEIGHT * result["ats_percentage"]
                     + agent.config.LLM_SCORE_WEIGHT * 85)
    assert result["score"] == expected

    # the recovery redid the model segment WITHOUT re-running the loader
    statuses = _statuses(events)
    assert not any("(1/2)" in s for s in statuses)
    tagged_nodes = {e["node"] for kind, e in events
                    if kind == "status" and e.get("node")}
    assert {"improver", "reviewer", "ats_check", "cover_letter",
            "pdf_exporter"} <= tagged_nodes
    assert not {"loader", "scanner"} & tagged_nodes

    snapshot = agent.agent_app.get_state(config)
    values = snapshot.values or {}
    assert values.get("human_notes") == "I used k8s at work"
    assert values.get("best_result", {}).get("score") == expected

    # and the ledger shows the recovery attempt as done
    row = client.get(f"/api/v1/runs/{session}").json()
    assert row["status"] == "done"


def test_step2_recovery_after_real_midnode_crash_redoes_model_segment(
        client, clean_name_register, monkeypatch):
    """THE regression (live run 22e943c6, Nov 11 2026): a REAL mid-node
    crash - the polisher's 3rd targeted rewrite raising, not a fabricated
    update_state - leaves an INTERRUPTED polisher task in the checkpoint.
    The recovery's notes injection (``update_state`` without as_node) was
    then re-anchored onto that task by LangGraph's versions_seen inference,
    which advanced ``next`` past the improver to the fan-out: the
    "recovered" segment only re-ran cover_letter / interview_prep /
    pdf_exporter and shipped score 0 with "No resume generated." The
    rewound path must write reset + notes as ONE ``update_state`` anchored
    with ``as_node="scanner"`` (probe-reproduced and probe-verified)."""

    class CrashyCreative(_CreativeStructuredMixin):
        """Mirrors the live incident: invoke 1 = the improver's full
        draft, invokes 2-4 = the polisher's targeted section rewrites,
        invoke 4 RAISES mid-node (the live APIConnectionError)."""

        DRAFT = ("## Professional Summary\n"
                 "Python developer with cloud exposure.\n\n"
                 "## Technical Skills\n- Python, Docker\n\n"
                 "## Experience\n- Built ML pipelines.\n")

        def __init__(self):
            self.calls = 0

        def invoke(self, messages):
            self.calls += 1
            if self.calls == 4:
                raise RuntimeError(
                    "Simulated APIConnectionError('Connection error.')")
            prompt = messages[-1].content
            if "SURGICAL REVISION" in prompt:
                lines = prompt.splitlines()
                header = "## Technical Skills"
                for i, line in enumerate(lines):
                    if line.strip().startswith(
                            "REVISION TARGET (return the full replacement"):
                        header = lines[i + 1].strip()
                        break
                return AIMessage(content=f"{header}\n- Rewritten: {header}")
            return AIMessage(content=self.DRAFT)

    class StrictWithSections:
        def invoke(self, messages):
            return AIMessage(content="- Kubernetes\n- Terraform")

        def with_structured_output(self, schema):
            class Structured:
                def invoke(self, messages):
                    return agent.ReviewOutput(
                        score=62,
                        feedback="Rewrite the summary to target the role "
                                 "and reorder skills.",
                        sections=["Professional Summary", "Technical Skills",
                                  "Experience"])
            return Structured()

    crashy = CrashyCreative()
    adapter = FakeProviderAdapter(
        strict=StrictWithSections(),
        creative=crashy,
        fast=FakeFastLLM(),
    )
    with use_gateway(LLMGateway(adapter=adapter)):
        r1 = client.post("/api/v1/step1",
                         data={"job_description": JD, "resume_text": RESUME_TEXT})
        session = parse_sse(r1.text)[-1][1]["session"]
        config = {"configurable": {"thread_id": session}}

        # attempt 1 dies mid-polisher (creative invoke #4)
        r2 = client.post("/api/v1/step2",
                         data={"job_description": JD, "resume_text": RESUME_TEXT,
                               "notes": "I used k8s at work", "session": session})
        assert parse_sse(r2.text)[-1][0] == "error"
        # the crash left an INTERRUPTED task - not a fabricated snapshot
        assert agent.agent_app.get_state(config).next == ("polisher",)

        r3 = client.post("/api/v1/step2",
                         data={"job_description": JD, "resume_text": RESUME_TEXT,
                               "notes": "I used k8s at work", "session": session})
        events = parse_sse(r3.text)
    assert [kind for kind, _ in events][-1] == "result"
    warnings = [e for kind, e in events if kind == "warning"]
    assert any("Recovered an interrupted run" in w["message"] for w in warnings)

    # the model segment redid its work: the improver re-ran (calls 5+,
    # one per recovery improver entry) and every loop node re-executed
    assert crashy.calls >= 5
    tagged_nodes = {e["node"] for kind, e in events
                    if kind == "status" and e.get("node")}
    assert {"improver", "reviewer", "ats_check", "polisher",
            "cover_letter", "pdf_exporter"} <= tagged_nodes

    result = events[-1][1]
    assert result["optimized_resume"].strip()
    assert "No resume generated" not in result["optimized_resume"]
    assert result["score"] > 0

    snapshot = agent.agent_app.get_state(config)
    values = snapshot.values or {}
    assert values.get("human_notes") == "I used k8s at work"
    assert snapshot.next == ()

    # and the ledger shows the recovery attempt as done with a real score
    row = client.get(f"/api/v1/runs/{session}").json()
    assert row["status"] == "done"
    assert row["result"]["score"] > 0


def test_split_composed_notes_dedupes_exact_gap_lines():
    """Live run 22e943c6: a crash retry re-carried chip lines the crashed
    attempt had already injected into the checkpoint, doubling the gap
    channel the improver reads as research topics. Identical (normalized)
    gap lines collapse - first occurrence wins - while wording variants
    and distinct chip annotations stay; user evidence is never deduped."""
    gaps, evidence = review_intake.split_composed_notes(
        "- Kubernetes\n"
        "- Kubernetes\n"
        "- Docker: used it in coursework\n"
        "- Kubernetes: used k8s at work\n"
        "I also led the migration\n"
        "I also led the migration",
        "- Kubernetes\n- Terraform")
    assert gaps == ("- Kubernetes\n"
                    "- Docker: used it in coursework\n"
                    "- Kubernetes: used k8s at work")
    # evidence is user prose - untouched by the gap-channel dedupe
    assert evidence == "I also led the migration\nI also led the migration"


def test_step2_resume_writes_notes_without_reentering_the_graph(client,
                                                                fake_llms,
                                                                monkeypatch,
                                                                clean_name_register):
    """MR3 + probe-calibrated Nov 11: providing the notes as graph INPUT
    re-enters the graph from the entry point (loader+scanner re-run: one
    extra fast-model call, and the fresh scanner chips CLOBBER the user's
    edited gap lines - caught by the MR4 wire tests). The write must be
    ``update_state``, with the ``notes_injection`` side run restoring trace
    visibility of the injected payload."""
    streams = []
    updates = []
    original_stream = agent.agent_app.stream
    original_update = agent.agent_app.update_state

    def spy_stream(graph_input, config, **kwargs):
        streams.append(graph_input)
        return original_stream(graph_input, config, **kwargs)

    def spy_update(config, values, as_node=None):
        updates.append(dict(values))
        return original_update(config, values, as_node=as_node)

    monkeypatch.setattr(agent.agent_app, "stream", spy_stream)
    monkeypatch.setattr(agent.agent_app, "update_state", spy_update)

    traced = []
    monkeypatch.setattr(runners, "_trace_notes_injection",
                        lambda session, notes, gaps: traced.append((notes, gaps)))

    r1 = client.post("/api/v1/step1",
                     data={"job_description": JD, "resume_text": RESUME_TEXT})
    session = parse_sse(r1.text)[-1][1]["session"]
    streams.clear()  # only the step-2 segment is under test

    r2 = client.post("/api/v1/step2",
                     data={"job_description": JD, "resume_text": RESUME_TEXT,
                           "notes": "- Kubernetes: used at work\nI also led the migration",
                           "session": session})
    assert parse_sse(r2.text)[-1][0] == "result"

    # the ONLY graph stream in the resume segment is the None-resume: an
    # input-provided stream would re-run loader/scanner (re-entry bug)
    assert streams == [None]
    # the write is update_state, exactly once, with the SPLIT payloads:
    # the kept chip line (matches the step-1 snapshot) -> gap channel, the
    # typed prose -> evidence channel
    assert len(updates) == 1
    assert updates[0]["human_notes"] == "I also led the migration"
    assert updates[0]["missing_skills"] == "- Kubernetes: used at work"
    # the traced side run carries the same split payload for LangSmith
    assert traced == [("I also led the migration", "- Kubernetes: used at work")]

    snapshot = agent.agent_app.get_state({"configurable": {"thread_id": session}})
    values = snapshot.values or {}
    assert values.get("human_notes") == "I also led the migration"
    assert values.get("missing_skills") == "- Kubernetes: used at work"


# ==========================================
# BB1 Phase A: persistent profile store (application history)
# ==========================================


def test_profile_store_archives_submitted_materials(runs_db):
    store = default_workspace_store()

    artifacts = [
        {"kind": "resume_pdf", "filename": "Optimized_Resume.pdf",
         "url": "api/v1/artifacts/uuid1/resume_pdf?file=Optimized_Resume.pdf"},
        {"kind": "resume_docx", "filename": "Optimized_Resume.docx",
         "url": "api/v1/artifacts/uuid1/resume_docx?file=Optimized_Resume.docx"},
    ]
    store.record_application_run(JD, RESUME_TEXT, "sess-9", {
        "score": 71,
        "cover_letter": "Dear Hiring Manager, I write to apply...",
        "artifacts": artifacts})

    apps = store.list_applications()
    assert len(apps) == 1

    detail = store.get_application(apps[0]["id"])
    assert detail["cover_letter_text"] == "Dear Hiring Manager, I write to apply..."
    assert [a["kind"] for a in detail["artifact_paths"]] == ["resume_pdf", "resume_docx"]
    assert detail["artifact_paths"][0]["url"] == artifacts[0]["url"]
    assert detail["artifact_paths"][0]["filename"] == "Optimized_Resume.pdf"

    # A repeat attempt on the same pair refreshes the archive with the latest materials.
    store.record_application_run(JD, RESUME_TEXT, "sess-10",
                                 {"cover_letter": "Second letter", "artifacts": []})
    detail2 = store.get_application(apps[0]["id"])
    assert detail2["cover_letter_text"] == "Second letter"
    assert detail2["artifact_paths"] == []


def test_profile_store_migrates_archive_columns(runs_db):
    import sqlite3
    from agent import config

    # A pre-archive database: the old applications schema without
    # cover_letter_text / artifact_paths (and a row written under it).
    path = config.PROFILE_DB_PATH
    conn = sqlite3.connect(path)
    conn.execute("""CREATE TABLE applications (
        id INTEGER PRIMARY KEY AUTOINCREMENT,
        jd_hash TEXT NOT NULL,
        resume_hash TEXT NOT NULL,
        title TEXT NOT NULL DEFAULT '',
        job_text TEXT NOT NULL DEFAULT '',
        resume_text TEXT NOT NULL DEFAULT '',
        status TEXT NOT NULL DEFAULT 'active',
        created_at REAL NOT NULL,
        updated_at REAL NOT NULL)""")
    conn.execute("INSERT INTO applications(jd_hash, resume_hash, status,"
                 " created_at, updated_at)"
                 " VALUES('a', 'b', 'active', 1.0, 1.0)")
    conn.commit()
    conn.close()

    conn2 = default_workspace_store().connect_profile()
    try:
        cols = {row[1] for row in
                conn2.execute("PRAGMA table_info(applications)")}
        assert {"cover_letter_text", "artifact_paths"} <= cols
        row = conn2.execute(
            "SELECT cover_letter_text, artifact_paths FROM applications"
            " WHERE id = 1").fetchone()
        assert row["cover_letter_text"] == ""
        assert row["artifact_paths"] == "[]"
    finally:
        conn2.close()


def test_profile_store_records_and_dedupes_by_pair(runs_db):
    store = default_workspace_store()

    rid1 = store.record_application_run(JD, RESUME_TEXT, "sess-1",
                                        {"score": 71, "ats_percentage": 44.0,
                                         "llm_quality_score": 85,
                                         "review_failed": False,
                                         "optimized_resume": "R1",
                                         "requirement_matches": []})
    assert rid1 is not None
    # Same (JD, resume) pair -> the SAME application, a second attempt.
    rid2 = store.record_application_run(JD, RESUME_TEXT, "sess-2",
                                        {"score": 76, "ats_percentage": 50.0,
                                         "llm_quality_score": 88,
                                         "review_failed": False,
                                         "optimized_resume": "R2"})
    apps = store.list_applications()
    assert len(apps) == 1
    assert apps[0]["attempts"] == 2
    assert apps[0]["best_score"] == 76
    assert apps[0]["title"].startswith("Python engineer")
    assert "resume_text" not in apps[0]  # summaries stay cheap

    detail = store.get_application(apps[0]["id"])
    assert detail["job_text"] == JD
    assert detail["resume_text"] == RESUME_TEXT
    assert [r["id"] for r in detail["runs"]] == [rid2, rid1]  # newest first
    assert detail["runs"][0]["result"]["optimized_resume"] == "R2"
    assert detail["runs"][-1]["result"]["optimized_resume"] == "R1"

    # A different resume is a different application (same posting).
    store.record_application_run(JD, RESUME_TEXT + "\nMore experience.", "sess-3",
                                 {"score": 60})
    assert len(store.list_applications()) == 2


def test_profile_store_nonfatal_and_disabled(runs_db, capsys):
    # Store failure is non-fatal: warn + continue, never raise.
    class _BrokenStore(WorkspaceStore):
        def connect_profile(self):
            raise RuntimeError("disk full")

    broken = _BrokenStore(profile_enabled=True)
    assert broken.record_application_run(JD, RESUME_TEXT, "s", {"score": 1}) is None
    assert broken.list_applications() == []
    assert broken.get_application(1) is None
    assert broken.delete_application(1) is False
    assert "recording failed" in capsys.readouterr().out

    # Disabled posture (PROFILE_DB_PATH=off): nothing recorded, empty reads.
    class _DisabledMustNotOpen(WorkspaceStore):
        def connect_profile(self):
            raise AssertionError("must not open when disabled")

    disabled = _DisabledMustNotOpen(profile_enabled=False)
    assert disabled.record_application_run(JD, RESUME_TEXT, "s", {"score": 1}) is None
    assert disabled.list_applications() == []
    assert disabled.get_application(1) is None
    assert disabled.delete_application(1) is False


def test_applications_endpoints_roundtrip(client, fake_llms):
    r = client.post("/api/v1/step2",
                    data={"job_description": JD, "resume_text": RESUME_TEXT,
                          "notes": ""})
    assert parse_sse(r.text)[-1][0] == "result"

    listing = client.get("/api/v1/applications").json()["applications"]
    assert len(listing) == 1
    row = listing[0]
    assert row["attempts"] == 1
    assert row["best_score"] is not None
    assert "Python engineer" in row["title"]
    assert "resume_text" not in row

    detail = client.get(f"/api/v1/applications/{row['id']}").json()
    assert detail["job_text"].strip() == JD
    assert detail["runs"][0]["session"]
    assert detail["runs"][0]["result"]["optimized_resume"].strip()

    # Re-running the same pair attaches a second attempt - no duplicate app.
    r2 = client.post("/api/v1/step2",
                     data={"job_description": JD, "resume_text": RESUME_TEXT,
                           "notes": "I used k8s at work"})
    assert parse_sse(r2.text)[-1][0] == "result"
    listing = client.get("/api/v1/applications").json()["applications"]
    assert len(listing) == 1
    assert listing[0]["attempts"] == 2

    assert client.delete(f"/api/v1/applications/{row['id']}").status_code == 200
    assert client.get("/api/v1/applications").json()["applications"] == []
    assert client.get(f"/api/v1/applications/{row['id']}").status_code == 404


def test_applications_endpoint_validation(client):
    assert client.get("/api/v1/applications/999999").status_code == 404
    assert client.delete("/api/v1/applications/999999").status_code == 404
    assert client.get("/api/v1/applications?limit=0").status_code == 422
    assert client.get("/api/v1/applications?limit=500").status_code == 422


# ==========================================
# BB1 Phase B: workspace artifacts + history re-download + server-side diff
# ==========================================

def test_output_root_default_is_project_local():
    """PB1: artifacts default into the workspace's gitignored data/ dir
    (was %TEMP%/resume_optimizer_output - OS temp cleaners could vanish
    files mid-retention-window). The OUTPUT_ROOT env knob stays available
    for overrides; tests monkeypatch the attribute directly."""
    if os.environ.get("OUTPUT_ROOT", "").strip():
        pytest.skip("OUTPUT_ROOT explicitly set in this environment")
    project_root = Path(agent.__file__).resolve().parents[1]
    assert agent.config.OUTPUT_ROOT == project_root / "data" / "artifacts"


def test_regenerate_run_artifacts_from_stored_text(client, fake_llms, monkeypatch, tmp_path):
    """PB2: a past run's artifacts are re-created from the STORED text after
    the originals hit the 24h sweep. Regeneration goes through the CURRENT
    template; with LaTeX absent the resume still degrades to HTML->PDF."""
    # Item 8: disable the per-app regenerate rate guard for this multi-call test.
    monkeypatch.setattr(server_app, "_REGEN_LIMIT_PER_APP_SECONDS", 0.0)
    monkeypatch.setattr(agent.config, "OUTPUT_ROOT", tmp_path)
    r = client.post("/api/v1/step2",
                    data={"job_description": JD, "resume_text": RESUME_TEXT, "notes": ""})
    assert parse_sse(r.text)[-1][0] == "result"

    detail = client.get("/api/v1/applications/1").json()
    run_id = detail["runs"][0]["id"]

    def regen(kind):
        return client.get(f"/api/v1/applications/1/runs/{run_id}/artifacts/{kind}")

    resume_pdf = regen("resume-pdf")
    assert resume_pdf.status_code == 200
    assert resume_pdf.headers["content-type"].startswith("application/pdf")
    assert resume_pdf.content[:4] == b"%PDF"

    cover_pdf = regen("cover-pdf")
    assert cover_pdf.status_code == 200
    assert cover_pdf.headers["content-type"].startswith("application/pdf")
    assert cover_pdf.content[:4] == b"%PDF"

    # The .tex source is written before compilation (pure Python render),
    # so it regenerates regardless of pdflatex availability.
    tex = regen("resume-tex")
    assert tex.status_code == 200
    assert tex.headers["content-type"].startswith("text/x-tex")
    assert b"documentclass" in tex.content

    # DOCX is rendered in pure Python via python-docx (no external pandoc).
    docx = regen("resume-docx")
    assert docx.status_code == 200
    assert docx.headers["content-type"].startswith(
        "application/vnd.openxmlformats-officedocument.wordprocessingml.document"
    )
    assert docx.content[:2] == b"PK"

    # Regeneration writes into FRESH request dirs under OUTPUT_ROOT, left
    # behind for the regular 24h sweep (pipeline dir + regenerated dirs).
    assert len([p for p in tmp_path.iterdir() if p.is_dir()]) >= 2


def test_regenerate_run_artifact_validation(client, monkeypatch, tmp_path):
    store = default_workspace_store()

    # Item 8: disable the per-app regenerate rate guard for this multi-call test.
    monkeypatch.setattr(server_app, "_REGEN_LIMIT_PER_APP_SECONDS", 0.0)
    monkeypatch.setattr(agent.config, "OUTPUT_ROOT", tmp_path)
    assert client.get(
        "/api/v1/applications/1/runs/1/artifacts/resume-xls").status_code == 404
    assert client.get(
        "/api/v1/applications/999/runs/1/artifacts/resume-pdf").status_code == 404

    rid = store.record_application_run(
        JD, RESUME_TEXT, "sess-x",
        {"score": 60, "ats_percentage": 40.0, "llm_quality_score": 70,
         "review_failed": False,
         "optimized_resume": "No resume generated.",
         "cover_letter": "No cover letter generated."})
    assert rid is not None
    # _extract_results' placeholder strings are not exportable content.
    assert client.get(
        f"/api/v1/applications/1/runs/{rid}/artifacts/resume-pdf").status_code == 404
    assert client.get(
        f"/api/v1/applications/1/runs/{rid}/artifacts/cover-pdf").status_code == 404

    # A run id from a DIFFERENT application is unknown (no cross-app leaks).
    store.record_application_run(JD, RESUME_TEXT + "\nMore experience.", "sess-y",
                                 {"score": 50})
    assert client.get(
        f"/api/v1/applications/2/runs/{rid}/artifacts/resume-pdf").status_code == 404


def test_step2_include_diff_original_echoes_parsed_resume(client, fake_llms):
    """PB3: include_diff=original echoes the PARSED original resume so
    DiffView works for uploads too (the SPA never parses PDFs client-side)."""
    r = client.post("/api/v1/step2",
                    data={"job_description": JD, "resume_text": RESUME_TEXT,
                          "notes": ""},
                    params={"include_diff": "original"})
    assert parse_sse(r.text)[-1][0] == "result"
    result = parse_sse(r.text)[-1][1]
    # Pasted text passes through the loader unmodified -> exact echo.
    assert result["original_resume"] == RESUME_TEXT

    # Stored history: the echo is NOT duplicated at rest - resume_text is
    # already the application's evidence column.
    detail = client.get("/api/v1/applications/1").json()
    assert "original_resume" not in detail["runs"][0]["result"]
    assert detail["resume_text"] == RESUME_TEXT


def test_step2_without_include_diff_omits_original(client, fake_llms):
    r = client.post("/api/v1/step2",
                    data={"job_description": JD, "resume_text": RESUME_TEXT,
                          "notes": ""})
    assert parse_sse(r.text)[-1][0] == "result"
    assert "original_resume" not in parse_sse(r.text)[-1][1]


def test_logs_omit_resume_and_job_text(client, fake_llms, caplog):
    """Item 10: resume/job text stays out of logs even at INFO.

    Drives a real step-2 pipeline run with fake LLMs; every log record at
    INFO+ must not contain the resume, the job description, or the other
    candidate PII the pre-Item-10 prints used to echo (contact fragments,
    unredacted feedback, semantic matches, ...)."""
    resume = (RESUME_TEXT + "\nEmail: jane.roe@example.com"
              + "\nPhone: +1-555-123-4567")
    jd = JD + "\nLocation: Remote - must have Python and Docker experience."
    with caplog.at_level(logging.INFO):
        r = client.post("/api/v1/step2",
                        data={"job_description": jd, "resume_text": resume,
                              "notes": "Led the gating team."})
        assert r.status_code == 200
        assert parse_sse(r.text)[-1][0] == "result"
    joined = "\n".join(rec.getMessage() for rec in caplog.records)
    for needle in (resume, jd, "jane.roe@example.com", "+1-555-123-4567",
                   "Led the gating team."):
        assert needle not in joined


def test_step2_edge_caps_413(client, fake_llms):
    """Item 8: HTTP-edge size caps on job_description/resume_text/notes -> 413."""
    r = client.post("/api/v1/step2",
                    data={"job_description": "x" * (agent.config.MAX_JOB_CHARS + 1),
                          "resume_text": RESUME_TEXT})
    assert r.status_code == 413
    assert "character limit" in r.json()["detail"]
    r = client.post("/api/v1/step2",
                    data={"job_description": JD,
                          "resume_text": "y" * (agent.config.MAX_RESUME_CHARS + 1)})
    assert r.status_code == 413
    r = client.post("/api/v1/step2",
                    data={"job_description": JD, "resume_text": RESUME_TEXT,
                          "notes": "z" * (agent.config.MAX_NOTES_CHARS + 1)})
    assert r.status_code == 413


def test_step2_pipeline_timeout_error_and_releases_lock(client, fake_llms,
                                                        monkeypatch):
    """Item 8: the pipeline-level timeout yields an error event; the run
    lock is released (a timed-out run must not deadlock the queue)."""
    import server.app as server_app
    monkeypatch.setattr(agent.config, "MAX_PIPELINE_TIMEOUT_SECONDS", 0)
    r = client.post("/api/v1/step2",
                    data={"job_description": JD, "resume_text": RESUME_TEXT,
                          "notes": ""})
    events = parse_sse(r.text)
    assert any(e[0] == "error" and "timed out" in e[1].get("message", "")
               for e in events), events
    assert not server_app._RUN_LOCK.locked()


def test_regenerate_run_artifact_rate_guard(client):
    """Item 8: the regenerate endpoint has a per-app rate guard (429)."""
    store = default_workspace_store()
    run_id = store.record_application_run("JD", "Resume", "regen-guard-1",
                                          {"type": "done",
                                           "optimized_resume": "Draft text"})
    assert run_id is not None
    app_id = store.list_applications()[0]["id"]
    url = f"/api/v1/applications/{app_id}/runs/{run_id}/artifacts/resume-pdf"
    client.get(url)  # first attempt - sets the per-app timestamp
    r2 = client.get(url)  # rapid repeat - rate guard
    assert r2.status_code == 429


def test_remove_wal_residue(tmp_path):
    """Item 7: remove_wal_residue unlinks -wal/-shm residue best-effort."""
    from agent.db_utils import remove_wal_residue
    db = tmp_path / "store.sqlite3"
    wal = Path(str(db) + "-wal")
    shm = Path(str(db) + "-shm")
    wal.write_text("x", encoding="utf-8")
    shm.write_text("x", encoding="utf-8")
    removed = remove_wal_residue(db)
    assert not wal.exists() and not shm.exists()
    assert sorted(p.name for p in removed) == ["store.sqlite3-shm", "store.sqlite3-wal"]


def test_delete_application_is_complete(client, fake_llms):
    """Item 7: deleting an application removes the profile row + cascade,
    the runs.sqlite3 ledger row, the checkpointer thread and the artifact
    directories named in the app row."""
    store = default_workspace_store()
    r = client.post("/api/v1/step2",
                    data={"job_description": JD, "resume_text": RESUME_TEXT,
                          "notes": ""})
    assert parse_sse(r.text)[-1][0] == "result"
    session = parse_sse(r.text)[-1][1]["session"]
    apps = store.list_applications()
    assert apps
    app_id = apps[0]["id"]
    detail = store.get_application(app_id)
    # Pre-delete: ledger row + checkpointer thread + artifact dirs exist.
    assert store.get_run(session) is not None
    checkpointer = agent.agent_app.checkpointer
    conn = getattr(checkpointer, "conn", None)
    if conn is not None:
        assert conn.execute(
            "SELECT COUNT(*) FROM checkpoints WHERE thread_id = ?",
            (session,)).fetchone()[0] > 0
    artifact_dirs = set()
    for row in (detail or {}).get("artifact_paths") or []:
        url = str(row.get("url") or "")
        parts = url.split("/")
        if "artifacts" in parts:
            artifact_dirs.add(parts[parts.index("artifacts") + 1])
    artifact_dirs.add(session)
    assert any((agent.config.OUTPUT_ROOT / d).is_dir() for d in artifact_dirs)
    r = client.delete(f"/api/v1/applications/{app_id}")
    assert r.status_code == 200
    # Post-delete: everything gone.
    assert store.get_application(app_id) is None
    assert store.get_run(session) is None
    if conn is not None:
        assert conn.execute(
            "SELECT COUNT(*) FROM checkpoints WHERE thread_id = ?",
            (session,)).fetchone()[0] == 0
        assert conn.execute(
            "SELECT COUNT(*) FROM writes WHERE thread_id = ?",
            (session,)).fetchone()[0] == 0
    assert not any((agent.config.OUTPUT_ROOT / d).exists()
                   for d in artifact_dirs)
    # Item 3 (gap): the profile.runs cascade is gone as well (SQL count).
    conn = store.connect_profile()
    try:
        assert conn.execute(
            "SELECT COUNT(*) FROM runs WHERE application_id = ?",
            (app_id,)).fetchone()[0] == 0
    finally:
        conn.close()
    # Item 3 (gap): WAL/SHM residue of the stores is cleaned up.
    for p in (agent.config.PROFILE_DB_PATH, agent.config.RUNS_DB_PATH):
        assert not Path(str(p) + "-wal").exists(), p
        assert not Path(str(p) + "-shm").exists(), p


def test_delete_all_data(client, monkeypatch, tmp_path):
    """Item 7: DELETE /api/v1/data wipes applications, runs ledger,
    checkpointer threads and artifact dirs."""
    monkeypatch.setattr(agent.config, "PROFILE_DB_PATH",
                        str(tmp_path / "profile.sqlite3"))
    monkeypatch.setattr(agent.config, "RUNS_DB_PATH",
                        str(tmp_path / "runs.sqlite3"))
    monkeypatch.setattr(agent.config, "OUTPUT_ROOT", tmp_path)
    store = default_workspace_store()
    run_id = store.record_application_run("JD", "Resume", "del-all-1",
                                          {"type": "done",
                                           "optimized_resume": "X"})
    assert run_id is not None
    store.start_run("del-all-1", "step2")
    assert store.get_run("del-all-1") is not None
    (tmp_path / "artifact-dir-1").mkdir()
    r = client.delete("/api/v1/data")
    assert r.status_code == 200
    body = r.json()
    assert body["applications"] == 1
    assert body["ledger_rows"] >= 1
    assert body["artifact_dirs"] == 1
    assert store.list_applications() == []
    assert store.get_run("del-all-1") is None
    assert not (tmp_path / "artifact-dir-1").exists()
    # Idempotent on a second call.
    r = client.delete("/api/v1/data")
    assert r.status_code == 200
    assert r.json()["applications"] == 0
    # Item 3 (gap): no -wal/-shm residue on the wiped stores.
    for p in (agent.config.PROFILE_DB_PATH, agent.config.RUNS_DB_PATH):
        assert not Path(str(p) + "-wal").exists(), p
        assert not Path(str(p) + "-shm").exists(), p


def test_delete_all_data_requires_auth_when_enabled(client, monkeypatch, tmp_path):
    """Item 3 (gap): DELETE /api/v1/data returns 401 without credentials
    when APP_AUTH_* is enabled (and succeeds with them)."""
    profile = tmp_path / "profile.sqlite3"
    runs = tmp_path / "runs.sqlite3"
    store = WorkspaceStore(
        profile_db_path=profile,
        runs_db_path=runs,
        output_root=tmp_path,
        checkpoint_deleter=NullCheckpointDeleter(),
    )
    monkeypatch.setattr(server_app, "AUTH_CREDENTIALS", ("user", "pass"))
    with use_workspace_store(store):
        assert client.delete("/api/v1/data").status_code == 401
        assert client.delete("/api/v1/data",
                             auth=("user", "pass")).status_code == 200


def test_step1_state_keys_and_gap_triage_survive_into_step2_payload(
        client, fake_llms, clean_name_register):
    """Issue 1 regression: Step 1 snapshot keys (gap_triage, input_pages,
    target_pages, prompt_versions) must survive into Step 2's result payload."""
    r1 = client.post("/api/v1/step1",
                     data={"job_description": JD, "resume_text": RESUME_TEXT})
    assert r1.status_code == 200
    done_ev = parse_sse(r1.text)[-1][1]
    session = done_ev["session"]
    assert len(done_ev["gap_triage"]) == 2

    r2 = client.post(
        "/api/v1/step2",
        data={
            "job_description": JD,
            "resume_text": RESUME_TEXT,
            "notes": "- Kubernetes\nDo NOT feature: Terraform.",
            "session": session,
        },
        params={"include_diff": "original"},
    )
    assert r2.status_code == 200
    payload = parse_sse(r2.text)[-1][1]
    assert len(payload["gap_triage"]) == 2
    assert set(payload["unfilled_gaps"]) >= {"Kubernetes", "Terraform"}
    assert payload["ats_ceiling"] < 100
    assert payload["target_pages"] >= 1
    assert "input_pages" in payload
    assert payload["original_resume"] == RESUME_TEXT
    assert "scanner" in payload["prompt_versions"]


def test_ats_ceiling_drops_below_100_for_needs_user_input_and_declined_tools():
    """Issue 1: ats_ceiling < 100 whenever needs_user_input gaps or declined_requests exist."""
    base = {
        "optimized_resume": "Jane Roe\nPython",
        "score": 62,
        "ats_percentage": 62.5,
        "requirement_matches": [
            {"status": "partial", "requirement": "APIs and webhooks", "missing": ["webhooks"]},
        ],
    }
    res_needs = runners._extract_results({
        **base,
        "gap_triage": [{"skill": "Workflow platform", "status": "needs_user_input", "reason": "missing"}],
    })
    assert res_needs["ats_ceiling"] < 100

    res_declined = runners._extract_results({
        **base,
        "declined_requests": ["Direct experience with tool X"],
    })
    assert res_declined["ats_ceiling"] < 100

    res_clean = runners._extract_results({
        "optimized_resume": "Jane Roe\nPython",
        "score": 90,
        "ats_percentage": 100.0,
        "gap_triage": [{"skill": "Python", "status": "rephrasable", "reason": "in resume"}],
        "requirement_matches": [{"status": "covered", "requirement": "Python", "missing": []}],
    })
    assert res_clean["ats_ceiling"] == 100


def test_ats_ceiling_computed_dynamically_without_fixed_95_cap():
    """Item 4: ats_ceiling reflects unfilled requirements and needs_user_input gaps
    proportionally without an arbitrary <= 95 fixed clamp."""
    # 1 unfilled requirement out of 25 -> 96% (must NOT be clamped to 95).
    reqs_25 = [{"status": "covered", "requirement": f"Req {i}", "missing": []} for i in range(24)]
    reqs_25.append({"status": "gap", "requirement": "Req 24", "missing": ["n8n"]})
    res_96 = runners._extract_results({
        "optimized_resume": "Jane Roe\nPython",
        "score": 92,
        "ats_percentage": 96.0,
        "requirement_matches": reqs_25,
        "gap_triage": [{"skill": "n8n", "status": "needs_user_input", "reason": "missing"}],
    })
    assert res_96["ats_ceiling"] == 96

    # 3 unfilled requirements out of 12 -> 75%.
    reqs_12 = [{"status": "covered", "requirement": f"Req {i}", "missing": []} for i in range(9)]
    reqs_12.extend(
        {"status": "gap", "requirement": f"Gap {i}", "missing": [f"tool{i}"]} for i in range(3)
    )
    res_75 = runners._extract_results({
        "optimized_resume": "Jane Roe\nPython",
        "score": 70,
        "ats_percentage": 75.0,
        "requirement_matches": reqs_12,
        "gap_triage": [{"skill": f"tool{i}", "status": "needs_user_input", "reason": "missing"} for i in range(3)],
    })
    assert res_75["ats_ceiling"] == 75

    # Only partial req + 1 needs_user_input gap across 20 reqs -> 95% (or >95 for 25 reqs).
    reqs_only_partial_25 = [
        {"status": "covered", "requirement": f"Req {i}", "missing": []} for i in range(24)
    ] + [{"status": "partial", "requirement": "Req 24", "missing": ["PMP"]}]
    res_partial_25 = runners._extract_results({
        "optimized_resume": "Jane Roe\nPython",
        "score": 90,
        "ats_percentage": 96.0,
        "requirement_matches": reqs_only_partial_25,
        "gap_triage": [{"skill": "PMP", "status": "needs_user_input", "reason": "missing"}],
    })
    assert res_partial_25["ats_ceiling"] == 96


def test_blocker_keys_dedupes_bold_markdown_markers():
    """Item 1: **bold** markers in unfilled_gaps vs unbolded declined_requests
    must normalize so identical blockers dedupe instead of double-counting."""
    res = runners._extract_results({
        "optimized_resume": "Jane Roe\nPython",
        "score": 60,
        "ats_percentage": 30.0,
        "ats_keywords": [
            {"keyword": "python", "found": True, "weight": 3},
            {"keyword": "n8n", "found": False, "weight": 3},
            {"keyword": "mcp", "found": False, "weight": 3},
            {"keyword": "claude", "found": False, "weight": 1},
        ],
        "gap_triage": [
            {"skill": "Experience with **n8n**", "status": "needs_user_input", "reason": "missing"},
            {"skill": "**MCP** servers", "status": "needs_user_input", "reason": "missing"},
            {"skill": "Hands-on work with **Claude Code**", "status": "needs_user_input", "reason": "missing"},
        ],
        "declined_requests": [
            "Experience with n8n",
            "MCP servers",
            "Hands-on work with Claude Code",
        ],
    })
    # Blocked = 3+3+1 = 7/10 -> ceiling 30 (exact point-model deduction, no duplicate subtraction).
    assert res["ats_ceiling"] == 30


def test_ats_ceiling_uses_ats_point_model():
    """Item 2: ats_ceiling = (total keyword points - blocked keyword points) / total points,
    NOT the old requirement-ratio / fixed-10 blocker blend."""
    # Total points = 20:
    #   found: python(3) + docker(3) + testing(2) = 8 pts (40.0% ATS)
    #   missing & blocked: n8n(3) + mcp(3) + claude(1) = 7 pts
    #   missing & NOT blocked: graphql(3) + webhooks(2) = 5 pts
    # Point-model ceiling = (20 - 7) / 20 = 65%.
    # (Old formula would compute req/blocker blend with denom=10 -> 70 or 50.)
    ats_keywords = [
        {"keyword": "python", "found": True, "weight": 3},
        {"keyword": "docker", "found": True, "weight": 3},
        {"keyword": "testing", "found": True, "weight": 2},
        {"keyword": "n8n", "found": False, "weight": 3},
        {"keyword": "mcp", "found": False, "weight": 3},
        {"keyword": "claude", "found": False, "weight": 1},
        {"keyword": "graphql", "found": False, "weight": 3},
        {"keyword": "webhooks", "found": False, "weight": 2},
    ]
    res = runners._extract_results({
        "resume_text": "Jane Roe\nPython Docker testing",
        "human_notes": "Implemented GraphQL endpoints and webhooks.",
        "optimized_resume": "Jane Roe\nPython Docker testing",
        "score": 55,
        "ats_percentage": 40.0,
        "ats_keywords": ats_keywords,
        "gap_triage": [
            {"skill": "Experience with **n8n**", "status": "needs_user_input", "reason": "missing"},
            {"skill": "Hands-on with Claude Code", "status": "needs_user_input", "reason": "missing"},
        ],
        "declined_requests": ["Direct experience with MCP servers"],
        # Intentionally include only 1 requirement gap out of 2 (old ratio would say 50%)
        "requirement_matches": [
            {"status": "covered", "requirement": "Python and Docker", "missing": []},
            {"status": "gap", "requirement": "n8n and MCP", "missing": ["n8n", "mcp"]},
        ],
    })
    assert res["ats_ceiling"] == 65


def test_ats_ceiling_point_model_falls_back_to_job_text_when_ats_keywords_absent():
    """When legacy/partial state omits ats_keywords, recompute from job_text + optimized_resume."""
    res = runners._extract_results({
        "job_text": "Requirements:\n- Python, Docker, GraphQL, n8n",
        "resume_text": "Jane Roe\nBuilt services with Python and Docker.",
        "human_notes": "Built GraphQL schemas.",
        "optimized_resume": "Jane Roe\nBuilt services with Python and Docker.",
        "score": 60,
        "ats_percentage": 50.0,
        "gap_triage": [
            {"skill": "Experience with **n8n**", "status": "needs_user_input", "reason": "missing"},
        ],
    })
    # n8n (weight 3) is blocked; Python (3) + Docker (3) + GraphQL (1) = 7/10 -> 70%
    assert res["ats_ceiling"] == 70


def test_ats_ceiling_counts_unevidenced_missing_keywords_as_blocked():
    """Follow-up Item 2: only earned keywords + missing keywords evidenced in
    resume_text or human_notes (and not declined) are reachable; every other
    missing required keyword is blocked even if absent from scanner chips."""
    # Total = 20 pts:
    #   found: python(3) -> 3 pts (15.0% ATS)
    #   missing WITH evidence in human_notes: docker(3) -> +3 reachable (6/20 = 30%)
    #   missing WITHOUT evidence (even though only 'swift' is in gap_triage):
    #     swift(3) + kotlin(3) + xcode(3) + coredata(3) + graphql(1) + figma(1) = 14 blocked
    # Notice swift(3) + n8n(0): neighbor words ('automations') never reach n8n either.
    res = runners._extract_results({
        "resume_text": "Jane Roe\nPython backend developer building automation scripts.",
        "optimized_resume": "Jane Roe\nPython backend developer.",
        "human_notes": "Built local Docker development stacks.",
        "score": 40,
        "ats_percentage": 15.0,
        "ats_keywords": [
            {"keyword": "python", "found": True, "weight": 3},
            {"keyword": "docker", "found": False, "weight": 3},
            {"keyword": "swift", "found": False, "weight": 3},
            {"keyword": "kotlin", "found": False, "weight": 3},
            {"keyword": "xcode", "found": False, "weight": 3},
            {"keyword": "coredata", "found": False, "weight": 3},
            {"keyword": "graphql", "found": False, "weight": 1},
            {"keyword": "figma", "found": False, "weight": 1},
        ],
        "gap_triage": [
            {"skill": "Swift iOS development", "status": "needs_user_input", "reason": "missing"},
        ],
    })
    assert res["ats_ceiling"] == 30

    # When NO missing keyword has evidence in resume or notes, ceiling stays at earned ATS%.
    res_none = runners._extract_results({
        "resume_text": "Jane Roe\nPython developer.",
        "optimized_resume": "Jane Roe\nPython developer.",
        "human_notes": "",
        "score": 25,
        "ats_percentage": 15.0,
        "ats_keywords": [
            {"keyword": "python", "found": True, "weight": 3},
            {"keyword": "docker", "found": False, "weight": 3},
            {"keyword": "swift", "found": False, "weight": 3},
            {"keyword": "kotlin", "found": False, "weight": 3},
            {"keyword": "xcode", "found": False, "weight": 3},
            {"keyword": "coredata", "found": False, "weight": 3},
            {"keyword": "graphql", "found": False, "weight": 1},
            {"keyword": "figma", "found": False, "weight": 1},
        ],
    })
    assert res_none["ats_ceiling"] == 15


def test_ats_potential_counts_non_declined_non_optional_missing_as_reachable():
    """Follow-up Item 1: payload exposes both current ats_percentage and
    ats_potential ('potential if you confirm these gaps'), counting all
    non-declined, non-optional missing keywords as reachable while keeping
    declined tools blocked."""
    # Total = 20 pts:
    #   found: python(3) -> 15.0% current ATS
    #   non-declined, non-optional missing: docker(3) + graphql(3) + webhooks(2) = +8 pts -> 11/20 = 55%
    #   declined tools (must stay blocked): n8n(3) + mcp(3) = 6 pts blocked
    #   optional-only missing ('Nice to have'): redis(1) + kafka(1) + terraform(1) = 3 pts not counted as reachable
    res = runners._extract_results({
        "job_text": (
            "Requirements:\n"
            "- Python, Docker, GraphQL, webhooks, n8n, MCP\n"
            "- Nice to have: Redis, Kafka, Terraform.\n"
        ),
        "resume_text": "Jane Roe\nPython developer.",
        "optimized_resume": "Jane Roe\nPython developer.",
        "human_notes": "Implemented GraphQL endpoints.",
        "score": 40,
        "ats_percentage": 15.0,
        "ats_keywords": [
            {"keyword": "python", "found": True, "weight": 3},
            {"keyword": "docker", "found": False, "weight": 3},
            {"keyword": "graphql", "found": False, "weight": 3},
            {"keyword": "webhooks", "found": False, "weight": 2},
            {"keyword": "n8n", "found": False, "weight": 3},
            {"keyword": "mcp", "found": False, "weight": 3},
            {"keyword": "redis", "found": False, "weight": 1},
            {"keyword": "kafka", "found": False, "weight": 1},
            {"keyword": "terraform", "found": False, "weight": 1},
        ],
        "requirement_matches": [
            {"status": "partial", "optional": False, "requirement": "Python, Docker, GraphQL, webhooks, n8n, MCP", "missing": ["docker", "graphql", "webhooks", "n8n", "mcp"]},
            {"status": "gap", "optional": True, "requirement": "Nice to have: Redis, Kafka, Terraform.", "missing": ["redis", "kafka", "terraform"]},
        ],
        "gap_triage": [
            {"skill": "Docker containerization", "status": "needs_user_input", "reason": "missing"},
            {"skill": "Webhook integrations", "status": "needs_user_input", "reason": "missing"},
        ],
        "declined_requests": [
            "Do NOT feature n8n",
            "Direct experience with **MCP** servers",
        ],
    })
    assert res["ats_percentage"] == 15.0
    assert res["ats_potential"] == 55

    # When no tools are declined and no optional-only missing terms exist, confirming all gaps reaches 100%.
    res_all_reachable = runners._extract_results({
        "resume_text": "Jane Roe\nPython developer.",
        "optimized_resume": "Jane Roe\nPython developer.",
        "human_notes": "",
        "score": 30,
        "ats_percentage": 25.0,
        "ats_keywords": [
            {"keyword": "python", "found": True, "weight": 3},
            {"keyword": "docker", "found": False, "weight": 3},
            {"keyword": "kubernetes", "found": False, "weight": 3},
            {"keyword": "fastapi", "found": False, "weight": 3},
        ],
        "gap_triage": [
            {"skill": "Docker & Kubernetes", "status": "needs_user_input", "reason": "missing"},
        ],
    })
    assert res_all_reachable["ats_percentage"] == 25.0
    assert res_all_reachable["ats_potential"] == 100


def test_live_uvicorn_tcp_disconnect_closes_generator_and_releases_slot(
    runs_db, tmp_path, monkeypatch
):
    import contextlib
    import contextvars
    import socket
    import sqlite3
    import uvicorn
    from agent.llm_gateway import ProviderOverride, RateLimitTracker, provider_override

    monkeypatch.setattr(agent.config, "OUTPUT_ROOT", tmp_path / "output")
    monkeypatch.setattr(agent.config, "OUTPUT_UPLOAD_DIR", tmp_path / "uploads")
    monkeypatch.setenv("MAX_CONCURRENT_RUNS", "1")
    monkeypatch.setattr(server_app, "_QUEUE_MAX", 5)

    cleaned_paths: list[str] = []
    orig_cleanup = server_app._cleanup_paths

    def _tracking_cleanup(paths: list[str]) -> None:
        cleaned_paths.extend(paths)
        orig_cleanup(paths)

    monkeypatch.setattr(server_app, "_cleanup_paths", _tracking_cleanup)

    closed_event = threading.Event()
    teardown_errors: list[BaseException] = []
    bound_key_seen: list[str | None] = []
    key_after: list[str | None] = []
    active_ctx_holder: list[contextvars.Context] = []

    @runners._bind_context
    def _fake_step1(job_description, resume_source, session, groq_api_key=None, **kwargs):
        ov = ProviderOverride(api_key=groq_api_key) if groq_api_key else None
        try:
            with provider_override(ov), RateLimitTracker():
                bound_key_seen.append(active_groq_key())
                yield {"type": "status", "message": "started"}
                while True:
                    time.sleep(0.05)
                    yield {"type": "status", "message": "tick"}
        except GeneratorExit:
            raise
        except BaseException as exc:
            teardown_errors.append(exc)
            raise
        finally:
            key_after.append(active_groq_key())
            active_ctx_holder.append(contextvars.copy_context())
            closed_event.set()

    monkeypatch.setattr(runners, "stream_step1", _fake_step1)

    probe = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
    probe.bind(("127.0.0.1", 0))
    port = probe.getsockname()[1]
    probe.close()

    server = uvicorn.Server(
        uvicorn.Config(
            server_app.app,
            host="127.0.0.1",
            port=port,
            lifespan="off",
            log_level="warning",
            timeout_graceful_shutdown=2,
        )
    )
    server.install_signal_handlers = lambda: None
    srv_thread = threading.Thread(target=server.run, daemon=True)
    srv_thread.start()

    idem_key = f"idem-tcp-drop-{uuid.uuid4()}"
    boundary = "----CantoTcpDropBoundary"
    body = (
        f"--{boundary}\r\n"
        f'Content-Disposition: form-data; name="job_description"\r\n\r\n'
        f"{JD}\r\n"
        f"--{boundary}\r\n"
        f'Content-Disposition: form-data; name="resume_file"; filename="resume.pdf"\r\n'
        f"Content-Type: application/pdf\r\n\r\n"
        f"%PDF-1.4\nMinimal test resume\n\r\n"
        f"--{boundary}--\r\n"
    ).encode("utf-8")
    raw_req = (
        f"POST /api/v1/step1 HTTP/1.1\r\n"
        f"Host: 127.0.0.1:{port}\r\n"
        f"X-Groq-Api-Key: gsk_live_tcp_drop_test\r\n"
        f"Idempotency-Key: {idem_key}\r\n"
        f"Content-Type: multipart/form-data; boundary={boundary}\r\n"
        f"Content-Length: {len(body)}\r\n"
        f"Connection: close\r\n\r\n"
    ).encode("utf-8") + body

    sock: socket.socket | None = None
    try:
        start_deadline = time.monotonic() + 5.0
        while not server.started and time.monotonic() < start_deadline:
            time.sleep(0.02)
        assert server.started, "uvicorn failed to start"

        sock = socket.create_connection(("127.0.0.1", port), timeout=5.0)
        sock.sendall(raw_req)

        received = b""
        read_deadline = time.monotonic() + 5.0
        while b"started" not in received and time.monotonic() < read_deadline:
            chunk = sock.recv(4096)
            if not chunk:
                break
            received += chunk
        assert b"200 OK" in received, received
        assert b"event: status" in received, received

        sock.close()
        sock = None

        assert closed_event.wait(timeout=3.0), "generator was not closed after TCP disconnect"

        settle_deadline = time.monotonic() + 3.0
        idem_state = None
        while time.monotonic() < settle_deadline:
            with contextlib.closing(sqlite3.connect(str(runs_db))) as conn:
                row = conn.execute(
                    "SELECT state FROM idempotency_keys WHERE key = ?",
                    (idem_key,),
                ).fetchone()
            idem_state = row[0] if row is not None else None
            with server_app._RUN_LOCK._cond:
                active_now = server_app._RUN_LOCK._active
            if (
                active_now == 0
                and server_app._QUEUE_LEN == 0
                and cleaned_paths
                and idem_state == "unknown"
            ):
                break
            time.sleep(0.02)

        assert teardown_errors == [], teardown_errors
        assert bound_key_seen == ["gsk_live_tcp_drop_test"]
        assert key_after == [None]
        assert len(active_ctx_holder) == 1
        assert active_ctx_holder[0].run(active_groq_key) is None
        with server_app._RUN_LOCK._cond:
            assert server_app._RUN_LOCK._active == 0
        assert server_app._QUEUE_LEN == 0
        assert cleaned_paths, "expected uploaded temp file path to be cleaned"
        assert all(not Path(p).exists() for p in cleaned_paths), cleaned_paths
        assert idem_state == "unknown"
    finally:
        if sock is not None:
            sock.close()
        server.should_exit = True
        srv_thread.join(timeout=5)
        if not srv_thread.is_alive():
            while True:
                with server_app._RUN_LOCK._cond:
                    if server_app._RUN_LOCK._active <= 0:
                        break
                    server_app._RUN_LOCK.release()
        assert not srv_thread.is_alive(), "uvicorn server thread did not exit"


def test_asgi_24_pre_iteration_oserror_runs_cleanup_once(runs_db, tmp_path):
    """ASGI 2.4 raises ClientDisconnect and skips self.background on OSError
    during http.response.start; _ClosingStreamingResponse must still finalize."""
    import contextlib
    import sqlite3
    import anyio
    from starlette.requests import ClientDisconnect

    idem_key = f"idem-asgi24-pre-{uuid.uuid4()}"
    store = default_workspace_store()
    claim = store.claim_idempotency_key(idem_key, "step1", "hash-pre")
    assert claim.status == "acquired"

    temp_file = tmp_path / "upload.pdf"
    temp_file.write_bytes(b"%PDF-1.4\nMinimal test upload\n")
    release_calls = 0

    def _on_release() -> None:
        nonlocal release_calls
        release_calls += 1

    gen_started = False

    @runners._bind_context
    def _gen():
        nonlocal gen_started
        gen_started = True
        yield {"type": "status", "message": "never sent"}

    resp = server_app._pipeline_streaming_response(
        _gen(),
        [str(temp_file)],
        idempotency_key=idem_key,
        terminal_event="done",
        on_release=_on_release,
    )
    scope = {"type": "http", "asgi": {"version": "3.0", "spec_version": "2.4"}}

    async def _receive():
        return {"type": "http.request", "body": b"", "more_body": False}

    async def _send(message):
        if message["type"] == "http.response.start":
            raise OSError("broken pipe")

    async def _run():
        with pytest.raises(ClientDisconnect):
            await resp(scope, _receive, _send)

        # Assert cleanup happened from _ClosingStreamingResponse itself (before background()).
        with contextlib.closing(sqlite3.connect(str(runs_db))) as conn:
            row = conn.execute(
                "SELECT state FROM idempotency_keys WHERE key = ?",
                (idem_key,),
            ).fetchone()
        assert gen_started is False
        assert release_calls == 1
        assert not temp_file.exists()
        assert row is not None and row[0] == "unknown"
        with server_app._RUN_LOCK._cond:
            assert server_app._RUN_LOCK._active == 0
        with server_app._QUEUE_LOCK:
            assert server_app._QUEUE_LEN == 0

        # Subsequent background() call must be an idempotent no-op.
        assert resp.background is not None
        await resp.background()

    anyio.run(_run)

    with contextlib.closing(sqlite3.connect(str(runs_db))) as conn:
        row = conn.execute(
            "SELECT state FROM idempotency_keys WHERE key = ?",
            (idem_key,),
        ).fetchone()
    assert release_calls == 1
    assert row is not None and row[0] == "unknown"


def test_asgi_24_midstream_oserror_closes_generator_and_resets_context(
    runs_db, tmp_path
):
    """ASGI 2.4 mid-stream OSError must close the generator inside its bound
    Context, release the pipeline slot, and run cleanup exactly once."""
    import contextlib
    import contextvars
    import sqlite3
    import anyio
    from starlette.requests import ClientDisconnect
    from agent.llm_gateway import (
        ProviderOverride,
        RateLimitTracker,
        active_provider_override,
        default_gateway,
        provider_override,
    )

    idem_key = f"idem-asgi24-mid-{uuid.uuid4()}"
    store = default_workspace_store()
    claim = store.claim_idempotency_key(idem_key, "step1", "hash-mid")
    assert claim.status == "acquired"

    temp_file = tmp_path / "upload.pdf"
    temp_file.write_bytes(b"%PDF-1.4\nMinimal test upload\n")
    release_calls = 0

    def _on_release() -> None:
        nonlocal release_calls
        release_calls += 1

    closed_event = threading.Event()
    teardown_errors: list[BaseException] = []
    bound_key_seen: list[str | None] = []
    key_after: list[str | None] = []
    active_ctx_holder: list[contextvars.Context] = []

    @runners._bind_context
    def _gen():
        ov = ProviderOverride(api_key="gsk_asgi24_mid_drop")
        try:
            with provider_override(ov), RateLimitTracker():
                bound_key_seen.append(active_groq_key())
                yield {"type": "status", "message": "chunk-1"}
                yield {"type": "status", "message": "chunk-2"}
        except GeneratorExit:
            raise
        except BaseException as exc:
            teardown_errors.append(exc)
            raise
        finally:
            key_after.append(active_groq_key())
            active_ctx_holder.append(contextvars.copy_context())
            closed_event.set()

    resp = server_app._pipeline_streaming_response(
        _gen(),
        [str(temp_file)],
        idempotency_key=idem_key,
        terminal_event="done",
        on_release=_on_release,
    )
    scope = {"type": "http", "asgi": {"version": "3.0", "spec_version": "2.4"}}
    body_sends = 0

    async def _receive():
        return {"type": "http.request", "body": b"", "more_body": False}

    async def _send(message):
        nonlocal body_sends
        if message["type"] == "http.response.body":
            body_sends += 1
            if body_sends == 2:
                raise OSError("connection reset")

    async def _run():
        with pytest.raises(ClientDisconnect):
            await resp(scope, _receive, _send)

        # Assert cleanup happened from _ClosingStreamingResponse itself (before background()).
        with contextlib.closing(sqlite3.connect(str(runs_db))) as conn:
            row = conn.execute(
                "SELECT state FROM idempotency_keys WHERE key = ?",
                (idem_key,),
            ).fetchone()
        assert closed_event.is_set()
        assert teardown_errors == []
        assert bound_key_seen == ["gsk_asgi24_mid_drop"]
        assert key_after == [None]
        assert len(active_ctx_holder) == 1
        assert active_ctx_holder[0].run(active_groq_key) is None
        assert active_ctx_holder[0].run(active_provider_override) is None
        assert active_ctx_holder[0].run(default_gateway().current_rl_tracker) is None
        assert release_calls == 1
        assert not temp_file.exists()
        assert row is not None and row[0] == "unknown"
        with server_app._RUN_LOCK._cond:
            assert server_app._RUN_LOCK._active == 0
        with server_app._QUEUE_LOCK:
            assert server_app._QUEUE_LEN == 0

        # Subsequent background() call must be an idempotent no-op.
        assert resp.background is not None
        await resp.background()

    anyio.run(_run)

    with contextlib.closing(sqlite3.connect(str(runs_db))) as conn:
        row = conn.execute(
            "SELECT state FROM idempotency_keys WHERE key = ?",
            (idem_key,),
        ).fetchone()
    assert release_calls == 1
    assert len(active_ctx_holder) == 1
    assert teardown_errors == []
    assert row is not None and row[0] == "unknown"
