from __future__ import annotations

import io
import time
from pathlib import Path

from docx import Document
from docx.opc.constants import RELATIONSHIP_TYPE as RT
from fastapi.testclient import TestClient

from agent.docx_render import export_review_packet_docx, render_review_packet_docx_bytes
from agent.llm_gateway import TextCallResult, TokenBreakdown, use_gateway
from agent.prose_guard import scan_prohibited_terms
from agent.review_packet import (
    build_review_packet,
    build_review_packet_filename,
    polish_review_packet_with_llm,
)
from server import app as server_app
from server.workspace_store import NullCheckpointDeleter, WorkspaceStore, use_workspace_store


SAMPLE_ITEMS = [
    {
        "id": 1,
        "title": "Shipped batched webhook retries",
        "story": "Cut retry queue lag by 62% during peak traffic.",
        "skills": ["Python", "Redis"],
        "story_lens": "brag",
        "happened_at": 1767225600.0,  # 2026-01-01 UTC
        "project_tag": "Platform Core",
        "evidence_url": "https://github.com/org/repo/pull/42",
        "created_at": 1767225600.0,
    },
    {
        "id": 2,
        "title": "Mentored two interns through onboarding",
        "story": "Paired weekly on code reviews and design docs.",
        "skills": ["Mentoring", "Code Review"],
        "story_lens": "leadership",
        "happened_at": 1772323200.0,  # 2026-03-01 UTC
        "project_tag": "Team Growth",
        "evidence_url": "javascript:alert(1)",
        "created_at": 1772323200.0,
    },
    {
        "id": 3,
        "title": "Resolved staging DNS outage",
        "story": "Added health checks after an expired TTL slowed deploys by 15 min.",
        "skills": ["DNS", "Monitoring"],
        "story_lens": "failure",
        "happened_at": 1775001600.0,  # 2026-04-01 UTC
        "project_tag": "Platform Core",
        "evidence_url": "http://insecure.example/postmortem",
        "created_at": 1775001600.0,
    },
]


def _make_store(tmp_path: Path) -> WorkspaceStore:
    return WorkspaceStore(
        profile_db_path=tmp_path / "profile.sqlite3",
        runs_db_path=tmp_path / "runs.sqlite3",
        profile_enabled=True,
        output_root=tmp_path / "artifacts",
        checkpoint_deleter=NullCheckpointDeleter(),
    )


def _assert_clean_copy(md: str) -> None:
    assert scan_prohibited_terms(md) == []
    assert "\u2014" not in md
    assert " \u2013 " not in md


def test_build_review_packet_modes_filters_metrics_and_urls():
    # Self-review over all items
    sr = build_review_packet(SAMPLE_ITEMS, mode="self_review", author_name="Maya Lin")
    assert sr["entry_count"] == 3
    assert "Performance Self-Review" in sr["markdown"]
    assert "Maya Lin" in sr["markdown"]
    assert "Platform Core" in sr["markdown"]
    assert "https://github.com/org/repo/pull/42" in sr["markdown"]
    assert "javascript:alert(1)" not in sr["markdown"]
    assert "http://insecure.example" not in sr["markdown"]
    assert "62%" in sr["markdown"]
    assert sr["zero_metric_titles"] == ["Mentored two interns through onboarding"]
    _assert_clean_copy(sr["markdown"])

    # Promotion packet leads with leadership and puts failure in lessons section
    promo = build_review_packet(SAMPLE_ITEMS, mode="promotion_packet")
    assert "Leadership & Cross-Team Scope" in promo["markdown"]
    assert promo["markdown"].index("Leadership & Cross-Team Scope") < promo["markdown"].index("Key Impact & Delivery")
    assert "Reliability & Lessons Learned" in promo["markdown"]
    _assert_clean_copy(promo["markdown"])

    # Quarterly summary filtered by date range & project tag
    q_filtered = build_review_packet(
        SAMPLE_ITEMS,
        mode="quarterly_summary",
        date_from=1767225600.0,
        date_to=1772400000.0,
        project_tags=["platform core"],
    )
    assert q_filtered["entry_count"] == 1
    assert "Shipped batched webhook retries" in q_filtered["markdown"]
    assert "Mentored two interns" not in q_filtered["markdown"]
    assert "Resolved staging DNS outage" not in q_filtered["markdown"]
    _assert_clean_copy(q_filtered["markdown"])

    # Empty range returns empty markdown calmly
    empty = build_review_packet(
        SAMPLE_ITEMS,
        mode="self_review",
        date_from=1893456000.0,
        date_to=1900000000.0,
    )
    assert empty["entry_count"] == 0
    assert empty["markdown"] == ""
    assert empty["zero_metric_titles"] == []


class _FakeGateway:
    def __init__(self, responses: list[str]) -> None:
        self._responses = list(responses)
        self.calls: list[list] = []

    def invoke_text(self, profile: str, messages: list, *, label: str = "") -> TextCallResult:
        self.calls.append(messages)
        text = self._responses.pop(0) if self._responses else ""
        return TextCallResult(text=text, raw=None, model="fake-model", latency_s=0.1, tokens=TokenBreakdown())


def test_polish_review_packet_gate_retries_and_fails_closed():
    packet = build_review_packet(SAMPLE_ITEMS[:2], mode="self_review")

    # 1. Clean polish with grounded metric succeeds
    clean_gw = _FakeGateway([
        "# Performance Self-Review\n\n## Platform Core\n- Shipped batched webhook retries, cutting retry queue lag by 62% during peak traffic.\n\n## Team Growth\n- Mentored two interns through onboarding with weekly code reviews and design docs."
    ])
    with use_gateway(clean_gw):  # type: ignore[arg-type]
        ok = polish_review_packet_with_llm(packet, SAMPLE_ITEMS[:2], mode="self_review")
    assert ok["polished"] is True
    assert len(clean_gw.calls) == 1
    _assert_clean_copy(ok["markdown"])

    # 2. Banned term triggers 1 retry; clean retry succeeds
    banned_word = "Spear" + "headed"
    retry_gw = _FakeGateway([
        f"# Performance Self-Review\n\n- {banned_word} batched webhook retries, cutting lag by 62%.",
        "# Performance Self-Review\n\n- Built batched webhook retries, cutting lag by 62%.",
    ])
    with use_gateway(retry_gw):  # type: ignore[arg-type]
        recovered = polish_review_packet_with_llm(packet, SAMPLE_ITEMS[:2], mode="self_review")
    assert recovered["polished"] is True
    assert len(retry_gw.calls) == 2

    # 3. Fabricated % metric fails closed to deterministic draft
    fab_gw = _FakeGateway([
        "# Performance Self-Review\n\n- Built batched webhook retries, cutting lag by 99%."
    ])
    with use_gateway(fab_gw):  # type: ignore[arg-type]
        blocked = polish_review_packet_with_llm(packet, SAMPLE_ITEMS[:2], mode="self_review")
    assert blocked["polished"] is False
    assert blocked["markdown"] == packet["markdown"]
    assert "metric" in blocked["polish_note"].lower()

    # 4. Fabricated dollar/scale/duration metric & injected URL fail closed
    fab_dollar_gw = _FakeGateway([
        "# Performance Self-Review\n\n- Built retries saving $500k per year."
    ])
    with use_gateway(fab_dollar_gw):  # type: ignore[arg-type]
        blocked_dollar = polish_review_packet_with_llm(packet, SAMPLE_ITEMS[:2], mode="self_review")
    assert blocked_dollar["polished"] is False
    assert "metric" in blocked_dollar["polish_note"].lower()

    bad_url_gw = _FakeGateway([
        "# Performance Self-Review\n\n- Built retries. [Link](http://phish.invalid)"
    ])
    with use_gateway(bad_url_gw):  # type: ignore[arg-type]
        blocked_url = polish_review_packet_with_llm(packet, SAMPLE_ITEMS[:2], mode="self_review")
    assert blocked_url["polished"] is False
    assert "link" in blocked_url["polish_note"].lower()

    # 5. Missing-H1 DOCX places title at TOP and strips unsafe links
    no_h1_raw = render_review_packet_docx_bytes(
        "- Delivered retry queue. [Bad](http://insecure.invalid)",
        title="Quarterly Impact Summary",
        author_name="Maya Lin",
        period_label="Q1 2026",
    )
    no_h1_doc = Document(io.BytesIO(no_h1_raw))
    assert no_h1_doc.paragraphs[0].text == "Quarterly Impact Summary"
    assert not any(r.reltype == RT.HYPERLINK for r in no_h1_doc.part.rels.values())


def test_render_and_export_review_packet_docx_pure_python(tmp_path: Path):
    packet = build_review_packet(SAMPLE_ITEMS, mode="self_review", author_name="Maya Lin")
    raw = render_review_packet_docx_bytes(
        packet["markdown"],
        title=packet["title"],
        author_name="Maya Lin",
        period_label=packet["period_label"],
    )
    assert raw[:2] == b"PK"  # valid OOXML zip
    doc = Document(io.BytesIO(raw))
    assert len(doc.tables) == 0
    full_text = "\n".join(p.text for p in doc.paragraphs)
    assert "Performance Self-Review" in full_text
    assert "Shipped batched webhook retries" in full_text
    assert "62%" in full_text
    rels = [r for r in doc.part.rels.values() if r.reltype == RT.HYPERLINK]
    assert any("https://github.com/org/repo/pull/42" in r.target_ref for r in rels)

    fname = build_review_packet_filename("Maya Lin", "self_review", "docx")
    assert fname == "Maya-Lin-Review-Packet.docx"
    out_path = export_review_packet_docx(packet["markdown"], tmp_path, filename=fname, title=packet["title"])
    assert out_path is not None
    assert Path(out_path).is_file()


def test_review_packet_endpoints_local_and_stateless(tmp_path: Path):
    store = _make_store(tmp_path)
    store.create_proof_item(
        "Shipped batched webhook retries",
        "Cut retry queue lag by 62% during peak traffic.",
        ["Python", "Redis"],
        story_lens="brag",
        happened_at=time.time() - 10 * 86400,
        project_tag="Platform Core",
        evidence_url="https://github.com/org/repo/pull/42",
    )

    with use_workspace_store(store):
        client = TestClient(server_app.create_app())
        resp = client.post(
            "/api/v1/vault/review-packet",
            json={"mode": "self_review", "author_name": "Maya Lin", "polish": False},
        )
        assert resp.status_code == 200
        body = resp.json()
        assert body["entry_count"] == 1
        assert body["polished"] is False
        assert "62%" in body["markdown"]

        docx_resp = client.post(
            "/api/v1/vault/review-packet/docx",
            json={"mode": "self_review", "author_name": "Maya Lin"},
        )
        assert docx_resp.status_code == 200
        assert docx_resp.headers["content-type"].startswith(
            "application/vnd.openxmlformats-officedocument.wordprocessingml.document"
        )
        assert "Maya-Lin-Review-Packet.docx" in docx_resp.headers["content-disposition"]
        assert docx_resp.content[:2] == b"PK"

        # Stateless items payload works without persisting to SQLite
        stateless_resp = client.post(
            "/api/v1/vault/review-packet",
            json={"mode": "promotion_packet", "author_name": "Alex Chen", "items": SAMPLE_ITEMS},
        )
        assert stateless_resp.status_code == 200
        assert stateless_resp.json()["entry_count"] == 3
        assert len(store.list_proof_items()) == 1
