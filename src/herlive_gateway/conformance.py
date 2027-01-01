"""Conformance & real-time latency checker for `live-responses/v1` endpoints."""

from __future__ import annotations

import base64
import gzip
import json
import struct
import time
import zlib
from dataclasses import dataclass
from typing import Any

import httpx

from herlive_gateway.protocol import SPEC_HEADER, SPEC_ID

FAST_QUALIFIED_MS = 1000.0
FAST_DEGRADED_MS = 2000.0
SLOW_QUALIFIED_MS = 3000.0
SLOW_DEGRADED_MS = 5000.0

# ~1,200 tokens of deterministic system instructions so upstream prefix caches
# (SGLang RadixAttention, vLLM APC, Strata --conversation-cache-min-tokens 1024)
# reliably cross minimum cache block thresholds during conformance checks.
_CONFORMANCE_INSTRUCTIONS = (
    "You are HerLive, a real-time multimodal desktop assistant. "
    "Inspect every desktop frame carefully and always respond by calling the requested tool. "
    "Keep responses concise, accurate, and deterministic. "
) * 36


def _solid_png_data_url(width: int, height: int, rgb: tuple[int, int, int]) -> str:
    """Build a minimal synthetic PNG data URL with zero third-party image dependencies."""
    r, g, b = rgb
    raw_row = b"\x00" + bytes([r, g, b]) * width
    raw = raw_row * height

    def _chunk(tag: bytes, data: bytes) -> bytes:
        crc = zlib.crc32(tag + data) & 0xFFFFFFFF
        return struct.pack(">I", len(data)) + tag + data + struct.pack(">I", crc)

    ihdr = struct.pack(">IIBBBBB", width, height, 8, 2, 0, 0, 0)
    png = (
        b"\x89PNG\r\n\x1a\n"
        + _chunk(b"IHDR", ihdr)
        + _chunk(b"IDAT", zlib.compress(raw, level=6))
        + _chunk(b"IEND", b"")
    )
    return "data:image/png;base64," + base64.b64encode(png).decode("ascii")


@dataclass
class CheckResult:
    name: str
    passed: bool
    detail: str
    latency_ms: float | None = None


def _build_url(base_url: str, path: str) -> str:
    clean = base_url.rstrip("/")
    if clean.endswith("/v1") and path.startswith("/v1/"):
        return clean + path[len("/v1") :]
    return clean + path


async def run_conformance_suite(
    *,
    base_url: str,
    model: str,
    api_key: str = "",
    client: httpx.AsyncClient | None = None,
) -> list[CheckResult]:
    """Run the `live-responses/v1` conformance suite against a live or ASGI endpoint."""
    results: list[CheckResult] = []
    headers: dict[str, str] = {"Content-Type": "application/json"}
    if api_key:
        headers["Authorization"] = f"Bearer {api_key}"

    owns_client = client is None
    http = client or httpx.AsyncClient(timeout=30.0)
    try:
        # 1. Capability discovery
        t0 = time.monotonic()
        cap_resp = await http.get(_build_url(base_url, "/v1/capabilities"), headers=headers)
        dt = (time.monotonic() - t0) * 1000.0
        if cap_resp.status_code == 200:
            cap_json = cap_resp.json()
            spec_ok = cap_json.get("spec") == SPEC_ID
            hdr_ok = cap_resp.headers.get(SPEC_HEADER) == "1"
            results.append(
                CheckResult(
                    "capabilities",
                    spec_ok and hdr_ok,
                    f"spec={cap_json.get('spec')} header={cap_resp.headers.get(SPEC_HEADER)} "
                    f"caps={cap_json.get('capabilities')}",
                    dt,
                )
            )
        else:
            results.append(CheckResult("capabilities", False, f"HTTP {cap_resp.status_code}", dt))

        # 2. Root prefix_only store with multimodal image + tool call
        instructions = _CONFORMANCE_INSTRUCTIONS
        tools = [
            {
                "type": "function",
                "name": "report_color",
                "description": "Report the solid color of the image.",
                "parameters": {
                    "type": "object",
                    "properties": {"color": {"type": "string", "enum": ["red", "blue"]}},
                    "required": ["color"],
                },
            }
        ]
        img_url = _solid_png_data_url(64, 64, (220, 30, 30))
        root_body = {
            "model": model,
            "stream": False,
            "store": True,
            "instructions": instructions,
            "tools": tools,
            "tool_choice": "required",
            "reasoning": {"effort": "none"},
            "input": [
                {
                    "type": "message",
                    "role": "user",
                    "content": [
                        {"type": "input_text", "text": "Frame 1"},
                        {"type": "input_image", "image_url": img_url},
                    ],
                },
                {
                    "type": "message",
                    "role": "user",
                    "content": "Volatile L3 turn 1: call report_color.",
                },
            ],
            "prompt_cache": {
                "key": "conformance-session",
                "prefix_items": 1,
                "store_scope": "prefix_only",
            },
        }
        t0 = time.monotonic()
        r1 = await http.post(_build_url(base_url, "/v1/responses"), json=root_body, headers=headers)
        dt1 = (time.monotonic() - t0) * 1000.0
        root_id = None
        if r1.status_code == 200:
            d1 = r1.json()
            root_id = d1.get("id")
            stored_ok = d1.get("store") is True and isinstance(root_id, str)
            results.append(
                CheckResult(
                    "root_prefix_store",
                    stored_ok,
                    f"id={root_id} store={d1.get('store')} status={d1.get('prompt_cache_status')}",
                    dt1,
                )
            )
            calls = [
                o
                for o in (d1.get("output") or [])
                if isinstance(o, dict) and o.get("type") == "function_call"
            ]
            has_tool_call = any(c.get("name") == "report_color" for c in calls)
            tool_detail = (
                f"calls={[c.get('name') for c in calls]}"
                if calls
                else "no function_call returned"
            )
            results.append(CheckResult("tool_call_vision", has_tool_call, tool_detail, dt1))
        else:
            results.append(
                CheckResult(
                    "root_prefix_store", False, f"HTTP {r1.status_code}: {r1.text[:160]}", dt1
                )
            )
            results.append(
                CheckResult("tool_call_vision", False, "skipped (root request failed)", dt1)
            )

        # 3. Delta chaining with omitted instructions/tools + gzip body
        if root_id:
            delta_body: dict[str, Any] = {
                "model": model,
                "stream": False,
                "store": True,
                "previous_response_id": root_id,
                "reasoning": {"effort": "none"},
                "input": [
                    {"type": "message", "role": "user", "content": "Committed delta item"},
                    {"type": "message", "role": "user", "content": "Volatile L3 turn 2"},
                ],
                "prompt_cache": {
                    "prefix_items": 1,
                    "store_scope": "prefix_only",
                },
            }
            gz_bytes = gzip.compress(json.dumps(delta_body).encode("utf-8"))
            t0 = time.monotonic()
            r2 = await http.post(
                _build_url(base_url, "/v1/responses"),
                content=gz_bytes,
                headers={**headers, "Content-Encoding": "gzip"},
            )
            dt2 = (time.monotonic() - t0) * 1000.0
            if r2.status_code == 200:
                d2 = r2.json()
                usage = d2.get("usage") or {}
                cached = (usage.get("input_tokens_details") or {}).get("cached_tokens")
                pcs = d2.get("prompt_cache_status") or {}
                ok = (
                    d2.get("store") is True
                    and d2.get("previous_response_id") == root_id
                    and pcs.get("inherited_items", 1) == 1
                )
                tier = (
                    "qualified"
                    if dt2 <= FAST_QUALIFIED_MS
                    else ("text_only" if dt2 <= FAST_DEGRADED_MS else "unqualified")
                )
                results.append(
                    CheckResult(
                        "delta_gzip_chain",
                        ok,
                        f"latency={dt2:.0f}ms ({tier}) cached_tokens={cached} pcs={pcs}",
                        dt2,
                    )
                )
            else:
                results.append(
                    CheckResult(
                        "delta_gzip_chain", False, f"HTTP {r2.status_code}: {r2.text[:160]}", dt2
                    )
                )

            # 4. Slow-lane reasoning delta check (effort=low against HerLive 3000ms / 5000ms SLA)
            slow_body: dict[str, Any] = {
                "model": model,
                "stream": False,
                "store": False,
                "previous_response_id": root_id,
                "tool_choice": "required",
                "reasoning": {"effort": "low"},
                "max_output_tokens": 256,
                "input": [
                    {
                        "type": "message",
                        "role": "user",
                        "content": (
                            "Slow-lane reasoning check: verify the color and call report_color."
                        ),
                    }
                ],
                "prompt_cache": {"prefix_items": 0, "store_scope": "prefix_only"},
            }
            t0 = time.monotonic()
            rs = await http.post(
                _build_url(base_url, "/v1/responses"), json=slow_body, headers=headers
            )
            dts = (time.monotonic() - t0) * 1000.0
            if rs.status_code == 200:
                ds = rs.json()
                s_usage = ds.get("usage") or {}
                s_cached = (s_usage.get("input_tokens_details") or {}).get("cached_tokens")
                s_tier = (
                    "qualified"
                    if dts <= SLOW_QUALIFIED_MS
                    else ("text_only" if dts <= SLOW_DEGRADED_MS else "unqualified")
                )
                results.append(
                    CheckResult(
                        "slow_reasoning_delta",
                        True,
                        f"latency={dts:.0f}ms ({s_tier}) cached_tokens={s_cached}",
                        dts,
                    )
                )
            else:
                results.append(
                    CheckResult(
                        "slow_reasoning_delta",
                        False,
                        f"HTTP {rs.status_code}: {rs.text[:160]}",
                        dts,
                    )
                )

            # 5. Multi-anchor fork: branch again from root_id (proving non-destructive anchor read)
            fork_body = {
                "model": model,
                "stream": False,
                "store": False,
                "previous_response_id": root_id,
                "reasoning": {"effort": "none"},
                "input": [{"type": "message", "role": "user", "content": "Fork from root anchor"}],
                "prompt_cache": {"prefix_items": 0, "store_scope": "prefix_only"},
            }
            t0 = time.monotonic()
            r3 = await http.post(
                _build_url(base_url, "/v1/responses"), json=fork_body, headers=headers
            )
            dt3 = (time.monotonic() - t0) * 1000.0
            results.append(
                CheckResult(
                    "multi_anchor_fork",
                    r3.status_code == 200,
                    f"HTTP {r3.status_code}",
                    dt3,
                )
            )

        # 5. Stale previous_response_id -> HTTP 404 previous_response_not_found
        stale_body = {
            "model": model,
            "stream": False,
            "store": True,
            "previous_response_id": "resp_nonexistent_anchor",
            "input": [{"type": "message", "role": "user", "content": "ping"}],
            "prompt_cache": {"prefix_items": 0, "store_scope": "prefix_only"},
        }
        t0 = time.monotonic()
        r4 = await http.post(
            _build_url(base_url, "/v1/responses"), json=stale_body, headers=headers
        )
        dt4 = (time.monotonic() - t0) * 1000.0
        code = (
            ((r4.json().get("error") or {}).get("code"))
            if r4.headers.get("content-type", "").startswith("application/json")
            else None
        )
        results.append(
            CheckResult(
                "stale_anchor_404",
                r4.status_code == 404 and code == "previous_response_not_found",
                f"HTTP {r4.status_code} code={code}",
                dt4,
            )
        )
    finally:
        if owns_client:
            await http.aclose()
    return results
