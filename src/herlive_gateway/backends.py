"""Thin upstream backend adapters (SGLang, vLLM, Strata)."""

from __future__ import annotations

import json
from collections.abc import AsyncIterator
from typing import Any

import httpx

from herlive_gateway.config import GatewayConfig
from herlive_gateway.prefix_store import PrefixResolution
from herlive_gateway.protocol import (
    KvCompressionSpec,
    ResponsesError,
    parse_kv_compression,
)
from herlive_gateway.translator import (
    ResponsesStreamAssembler,
    build_chat_payload,
    format_sse,
)


def _upstream_headers(cfg: GatewayConfig) -> dict[str, str]:
    headers = {"Content-Type": "application/json"}
    if cfg.upstream_api_key:
        headers["Authorization"] = f"Bearer {cfg.upstream_api_key}"
    return headers


def _join_url(base: str, suffix: str) -> str:
    clean = base.rstrip("/")
    if clean.endswith(suffix):
        return clean
    if clean.endswith("/v1") and suffix.startswith("/v1/"):
        return clean + suffix[len("/v1") :]
    return clean + suffix


async def stream_chat_backend_as_responses(
    *,
    client: httpx.AsyncClient,
    cfg: GatewayConfig,
    resolution: PrefixResolution,
    response_id: str,
    will_store: bool,
    on_complete: Any,
) -> AsyncIterator[bytes]:
    """Forward resolved Responses request to SGLang/vLLM Chat API and emit Responses SSE."""
    req = resolution.req
    model = str(req.get("model") or cfg.model or "").strip()
    chat_body = build_chat_payload(
        {**req, "stream": True},
        backend=cfg.backend,
        model_override=cfg.model,
        thinking_dialect=cfg.thinking_dialect,
        tool_choice_when_thinking=cfg.tool_choice_when_thinking,
        tool_image_mode=cfg.tool_image_mode,
        upstream_extra_body=cfg.upstream_extra_body,
    )
    prompt_cache_status = None
    if resolution.abs_prefix_items is not None or resolution.inherited_items > 0:
        prompt_cache_status = {
            "store_scope": "prefix_only" if will_store else "full",
            "stored_prefix_items": resolution.abs_prefix_items if will_store else 0,
            "inherited_items": resolution.inherited_items,
            "kv_compression_applied": False,
        }

    asm = ResponsesStreamAssembler(
        req=req,
        model=model,
        response_id=response_id,
        store=will_store,
        previous_response_id=resolution.parent_id,
        prompt_cache_status=prompt_cache_status,
    )
    for evt in asm.start_events():
        yield format_sse(evt)

    url = _join_url(cfg.upstream_url, "/v1/chat/completions")
    async with client.stream(
        "POST",
        url,
        json=chat_body,
        headers=_upstream_headers(cfg),
        timeout=cfg.upstream_timeout_s,
    ) as resp:
        if resp.status_code >= 400:
            raw = (await resp.aread()).decode("utf-8", errors="replace")[:400]
            fail_evt = asm._event(
                "response.failed",
                response={
                    **asm.response,
                    "status": "failed",
                    "error": {
                        "code": "upstream_error",
                        "message": f"upstream HTTP {resp.status_code}: {raw}",
                    },
                },
            )
            yield format_sse(fail_evt)
            return

        saw_done = False
        async for line in resp.aiter_lines():
            if not line or not line.startswith("data:"):
                continue
            data_str = line[5:].strip()
            if data_str == "[DONE]":
                saw_done = True
                break
            try:
                chunk = json.loads(data_str)
            except ValueError:
                continue
            if not isinstance(chunk, dict):
                continue
            for evt in asm.feed_chat_chunk(chunk):
                yield format_sse(evt)

    if not saw_done and asm._finish_reason is None:
        fail_evt = asm._event(
            "response.failed",
            response={
                **asm.response,
                "status": "failed",
                "error": {
                    "code": "upstream_truncated",
                    "message": "upstream chat stream ended before completion",
                },
            },
        )
        yield format_sse(fail_evt)
        return

    if on_complete is not None:
        on_complete()
    for evt in asm.finish_events():
        yield format_sse(evt)


async def complete_chat_backend_as_responses(
    *,
    client: httpx.AsyncClient,
    cfg: GatewayConfig,
    resolution: PrefixResolution,
    response_id: str,
    will_store: bool,
    on_complete: Any,
) -> dict[str, Any]:
    """Non-streaming Responses execution over SGLang/vLLM `/v1/chat/completions`."""
    req = resolution.req
    model = str(req.get("model") or cfg.model or "").strip()
    chat_body = build_chat_payload(
        {**req, "stream": True},
        backend=cfg.backend,
        model_override=cfg.model,
        thinking_dialect=cfg.thinking_dialect,
        tool_choice_when_thinking=cfg.tool_choice_when_thinking,
        tool_image_mode=cfg.tool_image_mode,
        upstream_extra_body=cfg.upstream_extra_body,
    )
    prompt_cache_status = None
    if resolution.abs_prefix_items is not None or resolution.inherited_items > 0:
        prompt_cache_status = {
            "store_scope": "prefix_only" if will_store else "full",
            "stored_prefix_items": resolution.abs_prefix_items if will_store else 0,
            "inherited_items": resolution.inherited_items,
            "kv_compression_applied": False,
        }
    asm = ResponsesStreamAssembler(
        req=req,
        model=model,
        response_id=response_id,
        store=will_store,
        previous_response_id=resolution.parent_id,
        prompt_cache_status=prompt_cache_status,
    )
    asm.start_events()
    url = _join_url(cfg.upstream_url, "/v1/chat/completions")
    async with client.stream(
        "POST",
        url,
        json=chat_body,
        headers=_upstream_headers(cfg),
        timeout=cfg.upstream_timeout_s,
    ) as resp:
        if resp.status_code >= 400:
            raw = (await resp.aread()).decode("utf-8", errors="replace")[:400]
            raise ResponsesError(
                f"upstream HTTP {resp.status_code}: {raw}",
                status=resp.status_code if 400 <= resp.status_code < 600 else 502,
                kind="server_error",
            )
        saw_done = False
        async for line in resp.aiter_lines():
            if not line or not line.startswith("data:"):
                continue
            data_str = line[5:].strip()
            if data_str == "[DONE]":
                saw_done = True
                break
            try:
                chunk = json.loads(data_str)
            except ValueError:
                continue
            if isinstance(chunk, dict):
                asm.feed_chat_chunk(chunk)
    if not saw_done and asm._finish_reason is None:
        raise ResponsesError(
            "upstream chat stream ended before completion",
            status=502,
            code="upstream_truncated",
            kind="server_error",
        )
    if on_complete is not None:
        on_complete()
    asm.finish_events()
    return asm.response


def build_strata_passthrough_body(
    req: dict[str, Any],
    *,
    cfg: GatewayConfig,
    kv_comp: KvCompressionSpec | None,
    abs_prefix_items: int | None,
) -> dict[str, Any]:
    """Build `/v1/responses` payload for a local Strata backend (stateless upstream)."""
    out = dict(req)
    if not out.get("model") and cfg.model:
        out["model"] = cfg.model
    # Gateway owns prefix snapshot storage on the client-facing edge; upstream Strata
    # receives the reconstructed full input and pins its KV checkpoint at `abs_prefix_items`.
    raw_pc = out.get("prompt_cache")
    prompt_cache_obj = raw_pc if isinstance(raw_pc, dict) else None
    out["store"] = False
    out.pop("previous_response_id", None)
    out.pop("strata_prefix", None)
    out.pop("strata_evict", None)
    out.pop("prompt_cache", None)
    out.pop("kv_compression", None)

    if cfg.backend == "strata":
        if abs_prefix_items is not None:
            if cfg.strata_legacy_wire:
                out["strata_prefix"] = {"input_items": abs_prefix_items}
            else:
                out["prompt_cache"] = {
                    "prefix_items": abs_prefix_items,
                    "store_scope": "prefix_only",
                }
        if kv_comp is not None and kv_comp.policy != "off":
            if cfg.strata_legacy_wire:
                out["strata_evict"] = kv_comp.to_strata_evict_dict()
            else:
                out["kv_compression"] = kv_comp.to_canonical_dict()
    elif cfg.backend == "openai_responses":
        pc_key = prompt_cache_obj.get("key") if prompt_cache_obj else None
        if isinstance(pc_key, str) and pc_key and "prompt_cache_key" not in out:
            out["prompt_cache_key"] = pc_key
    if cfg.upstream_extra_body:
        out.update(cfg.upstream_extra_body)
    return out


async def proxy_strata_responses(
    *,
    client: httpx.AsyncClient,
    cfg: GatewayConfig,
    resolution: PrefixResolution,
    response_id: str,
    will_store: bool,
    on_complete: Any,
) -> tuple[bool, Any]:
    """Proxy resolved request to local Strata `/v1/responses`, rewriting snapshot metadata."""
    req = resolution.req
    kv_comp = parse_kv_compression(req)
    strata_body = build_strata_passthrough_body(
        req,
        cfg=cfg,
        kv_comp=kv_comp,
        abs_prefix_items=resolution.abs_prefix_items,
    )
    kv_applied = cfg.backend == "strata" and kv_comp is not None and kv_comp.policy != "off"
    prompt_cache_status = None
    if resolution.abs_prefix_items is not None or resolution.inherited_items > 0 or kv_applied:
        prompt_cache_status = {
            "store_scope": "prefix_only" if will_store else "full",
            "stored_prefix_items": resolution.abs_prefix_items if will_store else 0,
            "inherited_items": resolution.inherited_items,
            "kv_compression_applied": kv_applied,
        }

    def _patch_response_obj(obj: dict[str, Any]) -> dict[str, Any]:
        patched = dict(obj)
        patched["id"] = response_id
        patched["store"] = bool(will_store)
        patched["previous_response_id"] = resolution.parent_id
        if prompt_cache_status is not None:
            patched["prompt_cache_status"] = prompt_cache_status
        return patched

    url = _join_url(cfg.upstream_url, "/v1/responses")
    if req.get("stream"):

        async def _stream() -> AsyncIterator[bytes]:
            async with client.stream(
                "POST",
                url,
                json=strata_body,
                headers=_upstream_headers(cfg),
                timeout=cfg.upstream_timeout_s,
            ) as resp:
                if resp.status_code >= 400:
                    raw = (await resp.aread()).decode("utf-8", errors="replace")[:400]
                    yield format_sse(
                        {
                            "type": "response.failed",
                            "response": {
                                "id": response_id,
                                "status": "failed",
                                "error": {
                                    "code": "upstream_error",
                                    "message": f"upstream HTTP {resp.status_code}: {raw}",
                                },
                            },
                        }
                    )
                    return

                committed = False
                saw_terminal = False
                async for line in resp.aiter_lines():
                    if not line.startswith("data:"):
                        continue
                    data_str = line[5:].strip()
                    if not data_str or data_str == "[DONE]":
                        continue
                    try:
                        evt = json.loads(data_str)
                    except ValueError:
                        continue
                    if not isinstance(evt, dict):
                        continue
                    if isinstance(evt.get("response"), dict):
                        evt["response"] = _patch_response_obj(evt["response"])
                    etype = evt.get("type")
                    if etype in ("response.completed", "response.incomplete"):
                        saw_terminal = True
                        if not committed:
                            committed = True
                            if on_complete is not None:
                                on_complete()
                    elif etype == "response.failed":
                        saw_terminal = True
                    yield format_sse(evt)

                if not saw_terminal:
                    yield format_sse(
                        {
                            "type": "response.failed",
                            "response": {
                                "id": response_id,
                                "status": "failed",
                                "error": {
                                    "code": "upstream_truncated",
                                    "message": "upstream responses stream ended before completion",
                                },
                            },
                        }
                    )

        return True, _stream()

    resp = await client.post(
        url,
        json=strata_body,
        headers=_upstream_headers(cfg),
        timeout=cfg.upstream_timeout_s,
    )
    if resp.status_code >= 400:
        raise ResponsesError(
            f"upstream HTTP {resp.status_code}: {resp.text[:400]}",
            status=resp.status_code if 400 <= resp.status_code < 600 else 502,
            kind="server_error",
        )
    data = resp.json()
    if on_complete is not None:
        on_complete()
    return False, _patch_response_obj(data)
