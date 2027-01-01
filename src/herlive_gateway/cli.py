"""CLI entrypoint for `herlive-gateway` (`serve` and `check`)."""

from __future__ import annotations

import argparse
import asyncio
import sys

import uvicorn

from herlive_gateway.app import create_app
from herlive_gateway.config import BackendKind, GatewayConfig, VramTier
from herlive_gateway.conformance import run_conformance_suite


def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="herlive-gateway",
        description="Reference Python gateway for Live Responses Extension v1",
    )
    sub = parser.add_subparsers(dest="cmd", required=True)

    serve = sub.add_parser("serve", help="Run the Live Responses Extension v1 gateway")
    serve.add_argument(
        "--backend",
        choices=("sglang", "vllm", "strata", "openai_chat", "openai_responses"),
        default=None,
        help="Local upstream inference engine (default: env HERLIVE_GATEWAY_BACKEND or sglang)",
    )
    serve.add_argument("--upstream-url", default=None, help="Local upstream base URL")
    serve.add_argument("--upstream-api-key", default=None, help="Optional upstream Bearer key")
    serve.add_argument("--api-key", default=None, help="Client-facing Bearer API key")
    serve.add_argument("--model", default=None, help="Default served model ID")
    serve.add_argument("--host", default=None, help="Bind address (default: 0.0.0.0)")
    serve.add_argument("--port", type=int, default=None, help="Bind port (default: 8080)")
    serve.add_argument(
        "--vram-tier",
        choices=("24gb", "32gb+", "custom"),
        default=None,
        help="Declared GPU VRAM tier for client sizing hints",
    )
    serve.add_argument(
        "--strata-legacy-wire",
        action="store_true",
        default=None,
        help="Map prompt_cache/kv_compression to legacy strata_prefix/strata_evict.",
    )
    serve.add_argument(
        "--thinking-dialect",
        choices=("auto", "qwen", "hybrid", "openai_effort", "glm", "none"),
        default=None,
        help="How reasoning.effort maps to upstream Chat Completions fields (default: auto)",
    )
    serve.add_argument(
        "--tool-choice-when-thinking",
        choices=("preserve", "auto"),
        default=None,
        help="Downgrade tool_choice=required to auto on thinking turns for vLLM/SGLang",
    )
    serve.add_argument(
        "--tool-image-mode",
        choices=("inline", "user_followup"),
        default=None,
        help="Keep tool-result images inline in role=tool or split into a follow-up user message",
    )

    check = sub.add_parser("check", help="Run the live-responses/v1 conformance suite")
    check.add_argument(
        "--url", required=True, help="Target gateway base URL (e.g. http://127.0.0.1:8080/v1)"
    )
    check.add_argument("--model", required=True, help="Model ID to test")
    check.add_argument("--api-key", default="", help="Optional Bearer API key")
    return parser


def main(argv: list[str] | None = None) -> int:
    args = _build_parser().parse_args(argv)
    if args.cmd == "serve":
        base = GatewayConfig.from_env()
        backend: BackendKind = args.backend or base.backend
        default_up = {
            "sglang": "http://127.0.0.1:30000/v1",
            "vllm": "http://127.0.0.1:8000/v1",
            "strata": "http://127.0.0.1:8081/v1",
            "openai_chat": "http://127.0.0.1:8000/v1",
            "openai_responses": "http://127.0.0.1:8000/v1",
        }[backend]
        vram: VramTier = args.vram_tier or base.vram_tier
        cfg = GatewayConfig(
            backend=backend,
            upstream_url=args.upstream_url or (default_up if args.backend else base.upstream_url),
            upstream_api_key=args.upstream_api_key
            if args.upstream_api_key is not None
            else base.upstream_api_key,
            api_key=args.api_key if args.api_key is not None else base.api_key,
            model=args.model if args.model is not None else base.model,
            host=args.host or base.host,
            port=args.port if args.port is not None else base.port,
            vram_tier=vram,
            prefix_store_enabled=base.prefix_store_enabled,
            strata_legacy_wire=bool(args.strata_legacy_wire)
            if args.strata_legacy_wire is not None
            else base.strata_legacy_wire,
            thinking_dialect=args.thinking_dialect or base.thinking_dialect,
            tool_choice_when_thinking=(
                args.tool_choice_when_thinking or base.tool_choice_when_thinking
            ),
            tool_image_mode=args.tool_image_mode or base.tool_image_mode,
            upstream_extra_body=base.upstream_extra_body,
        )
        app = create_app(cfg)
        uvicorn.run(app, host=cfg.host, port=cfg.port, log_level="info")
        return 0

    if args.cmd == "check":
        results = asyncio.run(
            run_conformance_suite(base_url=args.url, model=args.model, api_key=args.api_key)
        )
        ok = True
        for r in results:
            tag = "PASS" if r.passed else "FAIL"
            ms = f" ({r.latency_ms:.0f} ms)" if r.latency_ms is not None else ""
            print(f"[{tag}] {r.name}{ms}: {r.detail}")
            if not r.passed:
                ok = False
        return 0 if ok else 1

    return 2


if __name__ == "__main__":
    sys.exit(main())
