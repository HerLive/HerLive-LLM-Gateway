"""Starlette ASGI application implementing Live Responses Extension v1."""

from __future__ import annotations

import json
import secrets
import zlib
from contextlib import asynccontextmanager
from typing import Any

import httpx
from starlette.applications import Starlette
from starlette.requests import Request
from starlette.responses import JSONResponse, Response, StreamingResponse
from starlette.routing import Route

from herlive_gateway.backends import (
    _join_url,
    _upstream_headers,
    complete_chat_backend_as_responses,
    proxy_strata_responses,
    stream_chat_backend_as_responses,
)
from herlive_gateway.config import GatewayConfig
from herlive_gateway.prefix_store import PrefixSnapshotStore, resolve_prefix_request
from herlive_gateway.protocol import (
    SPEC_HEADER,
    SPEC_ID,
    SPEC_VERSION,
    ResponsesError,
    new_id,
    parse_kv_compression,
    validate_base_request,
)

_COMMON_HEADERS = {
    SPEC_HEADER: SPEC_VERSION,
    "Accept-Encoding": "gzip",
}


def _check_auth(request: Request, api_key: str) -> Response | None:
    if not api_key:
        return None
    auth = request.headers.get("authorization", "")
    token = ""
    if auth.lower().startswith("bearer "):
        token = auth[7:].strip()
    elif request.headers.get("x-api-key"):
        token = request.headers["x-api-key"].strip()
    if not token or not secrets.compare_digest(token, api_key):
        return JSONResponse(
            {
                "error": {
                    "message": "Invalid or missing API key",
                    "type": "authentication_error",
                    "param": None,
                    "code": "invalid_api_key",
                }
            },
            status_code=401,
            headers=_COMMON_HEADERS,
        )
    return None


async def _read_json_body(request: Request, *, max_bytes: int) -> dict[str, Any]:
    """Read and optionally gzip-decompress a JSON request body with strict byte cap."""
    raw = await request.body()
    encoding = (request.headers.get("content-encoding") or "").strip().lower()
    if encoding in ("gzip", "x-gzip"):
        decompressor = zlib.decompressobj(16 + zlib.MAX_WBITS)
        chunks: list[bytes] = []
        total = 0
        try:
            view = memoryview(raw)
            step = 65_536
            for offset in range(0, len(view), step):
                piece = decompressor.decompress(view[offset : offset + step], max_bytes - total + 1)
                total += len(piece)
                if total > max_bytes:
                    raise ResponsesError(
                        f"decompressed request body exceeds {max_bytes} bytes",
                        status=413,
                        code="payload_too_large",
                    )
                chunks.append(piece)
            tail = decompressor.flush(max_bytes - total + 1)
            total += len(tail)
            if total > max_bytes or not decompressor.eof:
                raise ResponsesError(
                    f"decompressed request body exceeds {max_bytes} bytes",
                    status=413,
                    code="payload_too_large",
                )
            chunks.append(tail)
            raw = b"".join(chunks)
        except ResponsesError:
            raise
        except zlib.error as exc:
            raise ResponsesError(f"invalid gzip request body: {exc}", status=400) from None
    elif encoding and encoding != "identity":
        raise ResponsesError(
            f"unsupported Content-Encoding: {encoding}",
            status=415,
            code="unsupported_media_type",
        )
    elif len(raw) > max_bytes:
        raise ResponsesError(
            f"request body exceeds {max_bytes} bytes",
            status=413,
            code="payload_too_large",
        )

    try:
        parsed = json.loads(raw)
    except ValueError as exc:
        raise ResponsesError(f"invalid JSON body: {exc}", status=400) from None
    if not isinstance(parsed, dict):
        raise ResponsesError("request body must be a JSON object", status=400)
    return parsed


def build_capabilities_payload(cfg: GatewayConfig) -> dict[str, Any]:
    """Build the canonical `GET /v1/capabilities` payload."""
    is_strata = cfg.backend == "strata"
    return {
        "spec": SPEC_ID,
        "endpoint": "/v1/responses",
        "capabilities": {
            "prefix_only_store": cfg.prefix_store_enabled,
            "prefix_boundary_hint": is_strata,
            "request_gzip": True,
            "kv_compression": is_strata,
            "omit_inherited_preamble": cfg.prefix_store_enabled,
        },
        "reasoning_efforts": ["none", "low", "medium", "high"],
        "backend": {
            "engine": cfg.backend,
            "model": cfg.model or None,
            "vram_tier": cfg.vram_tier,
        },
        "recommended_context": {
            "eviction_mode": cfg.recommended_eviction_mode(),
            "max_l2_images": cfg.recommended_max_l2_images(),
            "max_live_image_dim": cfg.max_live_image_dim,
        },
    }


def create_app(
    cfg: GatewayConfig | None = None,
    *,
    http_client: httpx.AsyncClient | None = None,
    store: PrefixSnapshotStore | None = None,
) -> Starlette:
    """Construct the Starlette ASGI app (injectable client/store for unit testing)."""
    config = cfg or GatewayConfig.from_env()
    prefix_store = store or PrefixSnapshotStore(
        enabled=config.prefix_store_enabled,
        max_entries=config.prefix_store_max_entries,
        max_bytes=config.prefix_store_max_bytes,
        ttl_s=config.prefix_store_ttl_s,
    )
    owns_client = http_client is None
    state: dict[str, Any] = {"client": http_client}

    @asynccontextmanager
    async def lifespan(_app: Starlette):
        if owns_client:
            state["client"] = httpx.AsyncClient(
                limits=httpx.Limits(max_connections=16, max_keepalive_connections=8),
                timeout=config.upstream_timeout_s,
            )
        try:
            yield
        finally:
            if owns_client and state["client"] is not None:
                await state["client"].aclose()
                state["client"] = None

    async def health(_request: Request) -> Response:
        return JSONResponse(
            {
                "status": "ok",
                "spec": SPEC_ID,
                "backend": config.backend,
                "stored_prefixes": len(prefix_store),
                "stored_bytes": prefix_store.total_bytes,
                "interned_images": prefix_store.blob_count,
            },
            headers=_COMMON_HEADERS,
        )

    async def capabilities(request: Request) -> Response:
        auth_err = _check_auth(request, config.api_key)
        if auth_err is not None:
            return auth_err
        return JSONResponse(build_capabilities_payload(config), headers=_COMMON_HEADERS)

    async def models(request: Request) -> Response:
        auth_err = _check_auth(request, config.api_key)
        if auth_err is not None:
            return auth_err
        client: httpx.AsyncClient = state["client"]
        url = _join_url(config.upstream_url, "/v1/models")
        try:
            resp = await client.get(url, headers=_upstream_headers(config), timeout=10.0)
            if resp.status_code == 200:
                return JSONResponse(resp.json(), headers=_COMMON_HEADERS)
        except Exception:
            pass
        fallback = (
            [{"id": config.model, "object": "model", "owned_by": config.backend}]
            if config.model
            else []
        )
        return JSONResponse({"object": "list", "data": fallback}, headers=_COMMON_HEADERS)

    async def responses_endpoint(request: Request) -> Response:
        auth_err = _check_auth(request, config.api_key)
        if auth_err is not None:
            return auth_err

        try:
            body = await _read_json_body(request, max_bytes=config.max_request_bytes)
            validate_base_request(body, prefix_store_enabled=prefix_store.enabled)
            # Validate kv_compression syntax up front even if backend ignores it.
            parse_kv_compression(body)
            model = str(body.get("model") or config.model or "").strip()
            resolution = resolve_prefix_request(body, prefix_store, model=model)
        except ResponsesError as err:
            return JSONResponse(err.body(), status_code=err.status, headers=_COMMON_HEADERS)

        prepared = None
        if resolution.wants_store:
            prepared = prefix_store.prepare_snapshot(
                model=model,
                instructions=resolution.req.get("instructions"),
                tools=tuple(resolution.req.get("tools") or ()),
                parent=resolution.parent_snapshot,
                delta_frozen_items=resolution.delta_frozen_items,
            )

        will_store = prepared is not None
        response_id = prepared[0].response_id if prepared is not None else new_id("resp")

        def _commit_snapshot() -> None:
            if prepared is not None:
                prefix_store.put(prepared[0], prepared[1], keep_id=resolution.parent_id)

        client: httpx.AsyncClient = state["client"]
        try:
            if config.backend in ("strata", "openai_responses"):
                is_stream, payload = await proxy_strata_responses(
                    client=client,
                    cfg=config,
                    resolution=resolution,
                    response_id=response_id,
                    will_store=will_store,
                    on_complete=_commit_snapshot,
                )
                if is_stream:
                    return StreamingResponse(
                        payload,
                        media_type="text/event-stream",
                        headers={**_COMMON_HEADERS, "Cache-Control": "no-cache"},
                    )
                return JSONResponse(payload, headers=_COMMON_HEADERS)

            if resolution.req.get("stream"):
                return StreamingResponse(
                    stream_chat_backend_as_responses(
                        client=client,
                        cfg=config,
                        resolution=resolution,
                        response_id=response_id,
                        will_store=will_store,
                        on_complete=_commit_snapshot,
                    ),
                    media_type="text/event-stream",
                    headers={**_COMMON_HEADERS, "Cache-Control": "no-cache"},
                )

            data = await complete_chat_backend_as_responses(
                client=client,
                cfg=config,
                resolution=resolution,
                response_id=response_id,
                will_store=will_store,
                on_complete=_commit_snapshot,
            )
            return JSONResponse(data, headers=_COMMON_HEADERS)
        except ResponsesError as err:
            return JSONResponse(err.body(), status_code=err.status, headers=_COMMON_HEADERS)

    app = Starlette(
        routes=[
            Route("/health", health, methods=["GET"]),
            Route("/v1/capabilities", capabilities, methods=["GET"]),
            Route("/v1/models", models, methods=["GET"]),
            Route("/v1/responses", responses_endpoint, methods=["POST"]),
        ],
        lifespan=lifespan,
    )
    app.state.config = config
    app.state.prefix_store = prefix_store
    return app
