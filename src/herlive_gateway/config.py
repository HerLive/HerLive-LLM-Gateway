"""Configuration for `herlive-gateway`."""

from __future__ import annotations

import json
import os
from dataclasses import dataclass, field
from typing import Any, Literal

BackendKind = Literal["sglang", "vllm", "strata", "openai_chat", "openai_responses"]
VramTier = Literal["24gb", "32gb+", "custom"]
ThinkingDialect = Literal["auto", "qwen", "hybrid", "openai_effort", "glm", "none"]
ToolChoiceWhenThinking = Literal["preserve", "auto"]
ToolImageMode = Literal["inline", "user_followup"]


@dataclass(frozen=True, kw_only=True)
class GatewayConfig:
    """Runtime settings for a single-host `herlive-gateway` instance."""

    backend: BackendKind = "sglang"
    upstream_url: str = "http://127.0.0.1:30000/v1"
    upstream_api_key: str = ""
    api_key: str = ""
    model: str = ""
    host: str = "0.0.0.0"
    port: int = 8080
    vram_tier: VramTier = "32gb+"
    prefix_store_enabled: bool = True
    prefix_store_max_entries: int = 256
    prefix_store_max_bytes: int = 256 * 1024 * 1024
    prefix_store_ttl_s: float = 1800.0
    max_request_bytes: int = 64 * 1024 * 1024
    upstream_timeout_s: float = 120.0
    max_l2_images: int | None = None
    max_live_image_dim: int = 1248
    strata_legacy_wire: bool = False
    thinking_dialect: ThinkingDialect = "auto"
    tool_choice_when_thinking: ToolChoiceWhenThinking = "preserve"
    tool_image_mode: ToolImageMode = "inline"
    upstream_extra_body: dict[str, Any] = field(default_factory=dict)

    def recommended_max_l2_images(self) -> int:
        if self.max_l2_images is not None:
            return self.max_l2_images
        if self.vram_tier == "24gb":
            return 10
        return 24

    def recommended_eviction_mode(self) -> Literal["client_compaction", "engine_managed"]:
        return "engine_managed" if self.backend == "strata" else "client_compaction"

    @classmethod
    def from_env(cls) -> GatewayConfig:
        backend_raw = os.environ.get("HERLIVE_GATEWAY_BACKEND", "sglang").strip().lower()
        if backend_raw not in ("sglang", "vllm", "strata", "openai_chat", "openai_responses"):
            raise ValueError(f"unsupported HERLIVE_GATEWAY_BACKEND: {backend_raw!r}")
        vram_raw = os.environ.get("HERLIVE_GATEWAY_VRAM_TIER", "32gb+").strip().lower()
        if vram_raw not in ("24gb", "32gb+", "custom"):
            raise ValueError(f"unsupported HERLIVE_GATEWAY_VRAM_TIER: {vram_raw!r}")
        default_upstream = {
            "sglang": "http://127.0.0.1:30000/v1",
            "vllm": "http://127.0.0.1:8000/v1",
            "strata": "http://127.0.0.1:8081/v1",
            "openai_chat": "http://127.0.0.1:8000/v1",
            "openai_responses": "http://127.0.0.1:8000/v1",
        }[backend_raw]
        max_img_env = os.environ.get("HERLIVE_GATEWAY_MAX_L2_IMAGES", "").strip()
        dialect_raw = os.environ.get("HERLIVE_GATEWAY_THINKING_DIALECT", "auto").strip().lower()
        if dialect_raw not in ("auto", "qwen", "hybrid", "openai_effort", "glm", "none"):
            raise ValueError(f"unsupported HERLIVE_GATEWAY_THINKING_DIALECT: {dialect_raw!r}")
        tc_think_raw = (
            os.environ.get("HERLIVE_GATEWAY_TOOL_CHOICE_WHEN_THINKING", "preserve").strip().lower()
        )
        if tc_think_raw not in ("preserve", "auto"):
            raise ValueError(
                f"unsupported HERLIVE_GATEWAY_TOOL_CHOICE_WHEN_THINKING: {tc_think_raw!r}"
            )
        tool_img_raw = os.environ.get("HERLIVE_GATEWAY_TOOL_IMAGE_MODE", "inline").strip().lower()
        if tool_img_raw not in ("inline", "user_followup"):
            raise ValueError(f"unsupported HERLIVE_GATEWAY_TOOL_IMAGE_MODE: {tool_img_raw!r}")
        extra_raw = os.environ.get("HERLIVE_GATEWAY_UPSTREAM_EXTRA_JSON", "").strip()
        extra_body: dict[str, Any] = {}
        if extra_raw:
            parsed_extra = json.loads(extra_raw)
            if not isinstance(parsed_extra, dict):
                raise ValueError("HERLIVE_GATEWAY_UPSTREAM_EXTRA_JSON must be a JSON object")
            extra_body = parsed_extra
        return cls(
            backend=backend_raw,  # type: ignore[arg-type]
            upstream_url=os.environ.get("HERLIVE_GATEWAY_UPSTREAM_URL", default_upstream).strip(),
            upstream_api_key=os.environ.get("HERLIVE_GATEWAY_UPSTREAM_API_KEY", "").strip(),
            api_key=os.environ.get("HERLIVE_GATEWAY_API_KEY", "").strip(),
            model=os.environ.get("HERLIVE_GATEWAY_MODEL", "").strip(),
            host=os.environ.get("HERLIVE_GATEWAY_HOST", "0.0.0.0").strip(),
            port=int(os.environ.get("HERLIVE_GATEWAY_PORT", "8080")),
            vram_tier=vram_raw,  # type: ignore[arg-type]
            prefix_store_enabled=os.environ.get("HERLIVE_GATEWAY_PREFIX_STORE", "1").strip().lower()
            not in ("0", "false", "off", "no"),
            max_l2_images=int(max_img_env) if max_img_env else None,
            strata_legacy_wire=os.environ.get("HERLIVE_GATEWAY_STRATA_LEGACY_WIRE", "0")
            .strip()
            .lower()
            in ("1", "true", "on", "yes"),
            thinking_dialect=dialect_raw,  # type: ignore[arg-type]
            tool_choice_when_thinking=tc_think_raw,  # type: ignore[arg-type]
            tool_image_mode=tool_img_raw,  # type: ignore[arg-type]
            upstream_extra_body=extra_body,
        )
