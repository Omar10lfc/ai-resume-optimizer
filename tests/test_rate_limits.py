"""Tests for HTTP 429 rate-limit counting, retry-backoff timing in trace
metadata, and interview_prep model separation (Follow-up Item 3)."""
import json
import httpx
from langchain_core.messages import HumanMessage
from langchain_core.runnables import RunnableLambda
from langchain_groq import ChatGroq


def test_rate_limit_tracker_counts_429s_and_backoff_in_trace_metadata(monkeypatch):
    """HTTP 429 responses and SDK retry-backoff sleep time are counted per run
    and stamped into the root run's trace metadata."""
    from agent import tracing as agent_tracing
    from agent.llms import _instrument_rate_limit_hooks
    from agent.provider import RateLimitTracker

    attempts = {"n": 0}

    def handler(request: httpx.Request) -> httpx.Response:
        attempts["n"] += 1
        if attempts["n"] <= 2:
            return httpx.Response(
                429,
                headers={"retry-after": "0.05", "content-type": "application/json"},
                json={"error": {"message": "Rate limit reached", "type": "tokens"}},
            )
        return httpx.Response(
            200,
            headers={"content-type": "application/json"},
            content=json.dumps({
                "id": "chatcmpl-test",
                "object": "chat.completion",
                "created": 1700000000,
                "model": "openai/gpt-oss-20b",
                "choices": [{
                    "index": 0,
                    "message": {"role": "assistant", "content": "ok"},
                    "finish_reason": "stop",
                }],
                "usage": {"prompt_tokens": 10, "completion_tokens": 2, "total_tokens": 12},
            }).encode("utf-8"),
        )

    http_client = httpx.Client(transport=httpx.MockTransport(handler))
    model = ChatGroq(
        model="openai/gpt-oss-20b",
        groq_api_key="gsk_test_key",
        max_retries=3,
        http_client=http_client,
    )
    _instrument_rate_limit_hooks(model)

    class DummyRun:
        def __init__(self, rid: str):
            self.id = rid
            self.extra: dict = {"metadata": {}}

    class DummyTracer:
        def __init__(self):
            self.run_map: dict[str, DummyRun] = {}
            self.flushed_metadata: dict = {}

    dummy_tracer = DummyTracer()
    monkeypatch.setattr(agent_tracing, "TRACE_CALLBACKS", [dummy_tracer])

    root_id = "11111111-2222-3333-4444-555555555555"
    dummy_tracer.run_map[root_id] = DummyRun(root_id)

    rl_tracker = RateLimitTracker()
    chain = RunnableLambda(lambda x: model.invoke([HumanMessage(content=x)]).content)
    with rl_tracker:
        out = chain.invoke(
            "ping",
            config={"run_id": root_id, "callbacks": [rl_tracker]},
        )

    assert out == "ok"
    assert attempts["n"] == 3
    stats = rl_tracker.totals()
    assert stats["rate_limit_429_count"] == 2
    assert stats["retry_backoff_seconds"] >= 0.08

    meta = dummy_tracer.run_map[root_id].extra["metadata"]
    assert meta["rate_limit_429_count"] == 2
    assert meta["retry_backoff_seconds"] >= 0.08
