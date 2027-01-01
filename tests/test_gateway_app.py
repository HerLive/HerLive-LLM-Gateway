"""End-to-end ASGI tests for HerLive LLM Gateway across SGLang, vLLM, and Strata backends."""

from __future__ import annotations

import gzip
import json
from typing import Any

import httpx
import pytest

from herlive_gateway.app import create_app
from herlive_gateway.config import GatewayConfig
from herlive_gateway.conformance import run_conformance_suite
from herlive_gateway.protocol import SPEC_HEADER, SPEC_ID


def _make_mock_chat_client(captured: list[dict[str, Any]]) -> httpx.AsyncClient:
    def _handler(request: httpx.Request) -> httpx.Response:
        if request.url.path.endswith("/models"):
            return httpx.Response(
                200,
                json={"object": "list", "data": [{"id": "qwen4-35b-a3b", "object": "model"}]},
            )
        body = json.loads(request.content.decode("utf-8"))
        captured.append(body)
        chunk_1 = {
            "choices": [
                {
                    "delta": {
                        "tool_calls": [
                            {
                                "index": 0,
                                "id": "call_1",
                                "function": {
                                    "name": "report_color",
                                    "arguments": '{"color":"red"}',
                                },
                            }
                        ]
                    },
                    "finish_reason": "tool_calls",
                }
            ]
        }
        chunk_2 = {
            "choices": [],
            "usage": {
                "prompt_tokens": 1200,
                "completion_tokens": 12,
                "total_tokens": 1212,
                "prompt_tokens_details": {"cached_tokens": 1000},
            },
        }
        sse_lines = [
            f"data: {json.dumps(chunk_1)}\n\n",
            f"data: {json.dumps(chunk_2)}\n\n",
            "data: [DONE]\n\n",
        ]
        return httpx.Response(
            200,
            headers={"Content-Type": "text/event-stream"},
            content="".join(sse_lines).encode("utf-8"),
        )

    return httpx.AsyncClient(transport=httpx.MockTransport(_handler))


def _make_mock_strata_client(captured: list[dict[str, Any]]) -> httpx.AsyncClient:
    def _handler(request: httpx.Request) -> httpx.Response:
        body = json.loads(request.content.decode("utf-8"))
        captured.append(body)
        resp_obj = {
            "id": "resp_upstream",
            "object": "response",
            "status": "completed",
            "model": body.get("model"),
            "store": False,
            "output": [
                {
                    "id": "fc_1",
                    "type": "function_call",
                    "status": "completed",
                    "call_id": "call_1",
                    "name": "speak",
                    "arguments": '{"text":"hi"}',
                }
            ],
            "usage": {
                "input_tokens": 500,
                "input_tokens_details": {"cached_tokens": 450},
                "output_tokens": 10,
                "total_tokens": 510,
            },
        }
        if body.get("stream"):
            evt_json = json.dumps({"type": "response.completed", "response": resp_obj})
            evts = [f"event: response.completed\ndata: {evt_json}\n\n"]
            return httpx.Response(
                200,
                headers={"Content-Type": "text/event-stream"},
                content="".join(evts).encode("utf-8"),
            )
        return httpx.Response(200, json=resp_obj)

    return httpx.AsyncClient(transport=httpx.MockTransport(_handler))


@pytest.mark.asyncio
async def test_sglang_gateway_passes_full_conformance_suite() -> None:
    captured: list[dict[str, Any]] = []
    upstream = _make_mock_chat_client(captured)
    cfg = GatewayConfig(
        backend="sglang",
        upstream_url="http://127.0.0.1:30000/v1",
        api_key="secret-token",
        model="qwen4-35b-a3b",
        vram_tier="32gb+",
    )
    app = create_app(cfg, http_client=upstream)

    async with httpx.AsyncClient(
        transport=httpx.ASGITransport(app=app),
        base_url="http://gateway.local",
    ) as client:
        # Unauthenticated request rejected
        unauth = await client.get("/v1/capabilities")
        assert unauth.status_code == 401

        results = await run_conformance_suite(
            base_url="http://gateway.local/v1",
            model="qwen4-35b-a3b",
            api_key="secret-token",
            client=client,
        )
        assert len(results) == 7
        assert all(r.passed for r in results), [(r.name, r.passed, r.detail) for r in results]
        assert {r.name for r in results} == {
            "capabilities",
            "root_prefix_store",
            "tool_call_vision",
            "delta_gzip_chain",
            "slow_reasoning_delta",
            "multi_anchor_fork",
            "stale_anchor_404",
        }

    # Turn 2 (delta) expanded full history (system + Frame 1 + Committed delta + Volatile L3)
    assert len(captured) == 4
    turn1_msgs = captured[0]["messages"]
    turn2_msgs = captured[1]["messages"]
    assert turn1_msgs[0] == turn2_msgs[0]  # byte-identical system prompt
    assert turn1_msgs[1] == turn2_msgs[1]  # byte-identical Frame 1 image message
    assert len(turn2_msgs) == 4
    # Turn 3 (slow reasoning from Turn 1) enabled thinking and reused root prefix
    assert captured[2].get("chat_template_kwargs") == {"enable_thinking": True}
    assert len(captured[2]["messages"]) == 3
    # Turn 4 (fork from Turn 1) reconstructed only system + Frame 1 + Branch L3
    assert len(captured[3]["messages"]) == 3
    await upstream.aclose()


@pytest.mark.asyncio
async def test_strata_backend_forwards_canonical_and_legacy_wire() -> None:
    for legacy_wire in (False, True):
        captured: list[dict[str, Any]] = []
        upstream = _make_mock_strata_client(captured)
        cfg = GatewayConfig(
            backend="strata",
            upstream_url="http://127.0.0.1:8081/v1",
            model="qwen4-35b-a3b",
            strata_legacy_wire=legacy_wire,
        )
        app = create_app(cfg, http_client=upstream)

        async with httpx.AsyncClient(
            transport=httpx.ASGITransport(app=app),
            base_url="http://gateway.local",
        ) as client:
            caps = await client.get("/v1/capabilities")
            assert caps.status_code == 200
            assert caps.headers[SPEC_HEADER] == "1"
            cap_data = caps.json()
            assert cap_data["spec"] == SPEC_ID
            assert cap_data["capabilities"]["kv_compression"] is True
            assert cap_data["recommended_context"]["eviction_mode"] == "engine_managed"

            resp = await client.post(
                "/v1/responses",
                json={
                    "model": "qwen4-35b-a3b",
                    "store": True,
                    "stream": False,
                    "instructions": "Sys",
                    "input": [
                        {"type": "message", "role": "user", "content": "Frozen 1"},
                        {"type": "message", "role": "user", "content": "L3"},
                    ],
                    "prompt_cache": {"prefix_items": 1, "store_scope": "prefix_only"},
                    "kv_compression": {
                        "policy": "visual_priority",
                        "keep_recent_images": 1,
                        "keep_recent_tokens": 2048,
                        "retain_ratio": 0.15,
                        "preserve_coherence": True,
                    },
                },
            )
            assert resp.status_code == 200
            data = resp.json()
            assert data["store"] is True
            assert data["prompt_cache_status"]["kv_compression_applied"] is True
            assert len(captured) == 1
            if legacy_wire:
                assert captured[0]["strata_prefix"] == {"input_items": 1}
                assert captured[0]["strata_evict"]["mode"] == "vis_qsa_snap"
                assert "prompt_cache" not in captured[0]
            else:
                assert captured[0]["prompt_cache"] == {
                    "prefix_items": 1,
                    "store_scope": "prefix_only",
                }
                assert captured[0]["kv_compression"]["policy"] == "visual_priority"
                assert "strata_prefix" not in captured[0]
        await upstream.aclose()


@pytest.mark.asyncio
async def test_gzip_bomb_rejected_with_413() -> None:
    captured: list[dict[str, Any]] = []
    upstream = _make_mock_chat_client(captured)
    cfg = GatewayConfig(backend="vllm", max_request_bytes=1024)
    app = create_app(cfg, http_client=upstream)

    async with httpx.AsyncClient(
        transport=httpx.ASGITransport(app=app),
        base_url="http://gateway.local",
    ) as client:
        huge = gzip.compress(b'{"input":"' + b"A" * 5000 + b'"}')
        resp = await client.post(
            "/v1/responses",
            content=huge,
            headers={"Content-Type": "application/json", "Content-Encoding": "gzip"},
        )
        assert resp.status_code == 413
        assert resp.json()["error"]["code"] == "payload_too_large"
    await upstream.aclose()


@pytest.mark.asyncio
async def test_truncated_upstream_stream_emits_failed_and_does_not_commit_anchor() -> None:
    def _truncated_handler(_request: httpx.Request) -> httpx.Response:
        # Upstream drops mid-stream without finish_reason or [DONE].
        partial = 'data: {"choices":[{"delta":{"content":"hel"},"finish_reason":null}]}\n\n'
        return httpx.Response(
            200,
            headers={"Content-Type": "text/event-stream"},
            content=partial.encode("utf-8"),
        )

    upstream = httpx.AsyncClient(transport=httpx.MockTransport(_truncated_handler))
    cfg = GatewayConfig(backend="sglang", model="qwen4-35b-a3b")
    app = create_app(cfg, http_client=upstream)

    async with httpx.AsyncClient(
        transport=httpx.ASGITransport(app=app),
        base_url="http://gateway.local",
    ) as client:
        resp = await client.post(
            "/v1/responses",
            json={
                "model": "qwen4-35b-a3b",
                "store": True,
                "stream": True,
                "instructions": "Sys",
                "input": [
                    {"type": "message", "role": "user", "content": "Frozen"},
                    {"type": "message", "role": "user", "content": "L3"},
                ],
                "prompt_cache": {"prefix_items": 1, "store_scope": "prefix_only"},
            },
        )
        assert resp.status_code == 200
        assert "response.failed" in resp.text
        assert "upstream_truncated" in resp.text
        assert len(app.state.prefix_store) == 0
    await upstream.aclose()


@pytest.mark.asyncio
async def test_openai_responses_backend_strips_extensions_and_keeps_edge_store() -> None:
    captured: list[dict[str, Any]] = []
    upstream = _make_mock_strata_client(captured)
    cfg = GatewayConfig(
        backend="openai_responses",
        upstream_url="http://127.0.0.1:8000/v1",
        model="gpt-5.4",
    )
    app = create_app(cfg, http_client=upstream)

    async with httpx.AsyncClient(
        transport=httpx.ASGITransport(app=app),
        base_url="http://gateway.local",
    ) as client:
        r1 = await client.post(
            "/v1/responses",
            json={
                "model": "gpt-5.4",
                "store": True,
                "stream": False,
                "instructions": "Sys",
                "input": [
                    {"type": "message", "role": "user", "content": "Frozen 1"},
                    {"type": "message", "role": "user", "content": "L3"},
                ],
                "prompt_cache": {"prefix_items": 1, "store_scope": "prefix_only"},
                "kv_compression": {"policy": "visual_priority", "keep_recent_images": 1},
            },
        )
        assert r1.status_code == 200
        d1 = r1.json()
        assert d1["store"] is True
        assert "prompt_cache" not in captured[0]
        assert "kv_compression" not in captured[0]
        assert "strata_prefix" not in captured[0]
        assert d1["prompt_cache_status"]["kv_compression_applied"] is False
    await upstream.aclose()
