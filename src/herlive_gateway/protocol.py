"""Live Responses Extension v1 (`live-responses/v1`) wire parsing and validation."""

from __future__ import annotations

import uuid
from dataclasses import dataclass, field
from typing import Any, Literal

SPEC_ID = "live-responses/v1"
SPEC_HEADER = "X-Live-Responses-Spec"
SPEC_VERSION = "1"

StoreScope = Literal["full", "prefix_only"]
RetentionMode = Literal["in_memory", "24h"]
KvCompressionPolicy = Literal["off", "sliding_window", "visual_priority"]


class ResponsesError(ValueError):
    """Structured OpenAI Responses API error payload."""

    def __init__(
        self,
        message: str,
        param: str | None = None,
        code: str | None = None,
        status: int = 400,
        kind: str = "invalid_request_error",
    ) -> None:
        super().__init__(message)
        self.param = param
        self.code = code
        self.status = status
        self.kind = kind

    def body(self) -> dict[str, Any]:
        return {
            "error": {
                "message": str(self),
                "type": self.kind,
                "param": self.param,
                "code": self.code,
            }
        }


def new_id(prefix: str) -> str:
    return f"{prefix}_{uuid.uuid4().hex}"


@dataclass(frozen=True, kw_only=True)
class PromptCacheSpec:
    """Normalized `prompt_cache` (or legacy `strata_prefix`) request directive."""

    key: str | None = None
    prefix_items: int | None = None
    store_scope: StoreScope = "full"
    retention: RetentionMode = "in_memory"
    from_legacy: bool = False

    def to_canonical_dict(self, *, prefix_items_override: int | None = None) -> dict[str, Any]:
        out: dict[str, Any] = {"store_scope": self.store_scope}
        eff_items = self.prefix_items if prefix_items_override is None else prefix_items_override
        if eff_items is not None:
            out["prefix_items"] = eff_items
        if self.key:
            out["key"] = self.key
        if self.retention != "in_memory":
            out["retention"] = self.retention
        return out


@dataclass(frozen=True, kw_only=True)
class KvCompressionSpec:
    """Normalized `kv_compression` (or legacy `strata_evict`) request directive."""

    policy: KvCompressionPolicy = "off"
    keep_recent_images: int | None = None
    keep_recent_tokens: int | None = None
    retain_ratio: float | None = None
    preserve_coherence: bool | None = None
    engine_options: dict[str, Any] = field(default_factory=dict)
    from_legacy: bool = False

    def to_canonical_dict(self) -> dict[str, Any]:
        out: dict[str, Any] = {"policy": self.policy}
        if self.keep_recent_images is not None:
            out["keep_recent_images"] = self.keep_recent_images
        if self.keep_recent_tokens is not None:
            out["keep_recent_tokens"] = self.keep_recent_tokens
        if self.retain_ratio is not None:
            out["retain_ratio"] = self.retain_ratio
        if self.preserve_coherence is not None:
            out["preserve_coherence"] = self.preserve_coherence
        if self.engine_options:
            out["engine_options"] = dict(self.engine_options)
        return out

    def to_strata_evict_dict(self) -> dict[str, Any]:
        mode_map = {
            "off": "off",
            "sliding_window": "window",
            "visual_priority": "vis_qsa_snap",
        }
        out: dict[str, Any] = {"mode": mode_map[self.policy]}
        if self.keep_recent_images is not None:
            out["keep_vis"] = self.keep_recent_images
        if self.keep_recent_tokens is not None:
            out["window_tokens"] = self.keep_recent_tokens
        if self.retain_ratio is not None:
            out["keep_ratio"] = self.retain_ratio
        if self.preserve_coherence is not None:
            out["resink"] = self.preserve_coherence
        return out


def _is_int(value: Any) -> bool:
    return isinstance(value, int) and not isinstance(value, bool)


def parse_prompt_cache(req: dict[str, Any]) -> PromptCacheSpec | None:
    """Parse canonical `prompt_cache` or fall back to legacy `strata_prefix`."""
    raw_pc = req.get("prompt_cache")
    if raw_pc is not None:
        if not isinstance(raw_pc, dict):
            raise ResponsesError("prompt_cache must be an object", "prompt_cache")
        key = raw_pc.get("key")
        if key is None:
            key = req.get("prompt_cache_key")
        if key is not None:
            if not isinstance(key, str) or len(key) > 64:
                raise ResponsesError(
                    "prompt_cache.key must be a string of at most 64 characters",
                    "prompt_cache.key",
                )
            key = key.strip() or None

        prefix_items = raw_pc.get("prefix_items")
        if prefix_items is not None:
            if not _is_int(prefix_items) or prefix_items < 0:
                raise ResponsesError(
                    "prompt_cache.prefix_items must be an integer >= 0",
                    "prompt_cache.prefix_items",
                )

        store_scope = raw_pc.get("store_scope", "full")
        if store_scope not in ("full", "prefix_only"):
            raise ResponsesError(
                'prompt_cache.store_scope must be "full" or "prefix_only"',
                "prompt_cache.store_scope",
            )

        retention = raw_pc.get("retention", "in_memory")
        if retention not in ("in_memory", "24h"):
            raise ResponsesError(
                'prompt_cache.retention must be "in_memory" or "24h"',
                "prompt_cache.retention",
            )

        return PromptCacheSpec(
            key=key,
            prefix_items=prefix_items,
            store_scope=store_scope,
            retention=retention,
            from_legacy=False,
        )

    raw_legacy = req.get("strata_prefix")
    if raw_legacy is not None:
        if not isinstance(raw_legacy, dict) or not raw_legacy:
            raise ResponsesError(
                'strata_prefix must be {"input_items": K} or {"messages": K}',
                "strata_prefix",
            )
        if "input_items" in raw_legacy:
            cut = raw_legacy["input_items"]
            param = "strata_prefix.input_items"
            floor = 0
        elif "messages" in raw_legacy:
            cut = raw_legacy["messages"]
            param = "strata_prefix.messages"
            floor = 1
        else:
            raise ResponsesError(
                'strata_prefix requires {"input_items": K} or {"messages": K}',
                "strata_prefix",
            )
        if not _is_int(cut) or cut < floor:
            raise ResponsesError(f"{param} must be an integer >= {floor}", param)
        key = req.get("prompt_cache_key")
        key_str = key.strip()[:64] if isinstance(key, str) and key.strip() else None
        return PromptCacheSpec(
            key=key_str,
            prefix_items=cut,
            store_scope="prefix_only",
            retention="in_memory",
            from_legacy=True,
        )

    pck = req.get("prompt_cache_key")
    if isinstance(pck, str) and pck.strip():
        return PromptCacheSpec(key=pck.strip()[:64], store_scope="full")
    return None


def parse_kv_compression(req: dict[str, Any]) -> KvCompressionSpec | None:
    """Parse canonical `kv_compression` or fall back to legacy `strata_evict`."""
    raw = req.get("kv_compression")
    if raw is not None:
        if not isinstance(raw, dict):
            raise ResponsesError("kv_compression must be an object", "kv_compression")
        policy = raw.get("policy", "off")
        if policy not in ("off", "sliding_window", "visual_priority"):
            raise ResponsesError(
                'kv_compression.policy must be "off", "sliding_window", or "visual_priority"',
                "kv_compression.policy",
            )
        keep_imgs = raw.get("keep_recent_images")
        if keep_imgs is not None and (not _is_int(keep_imgs) or not (0 <= keep_imgs <= 32)):
            raise ResponsesError(
                "kv_compression.keep_recent_images must be an integer in 0..32",
                "kv_compression.keep_recent_images",
            )
        keep_toks = raw.get("keep_recent_tokens")
        if keep_toks is not None and (not _is_int(keep_toks) or not (64 <= keep_toks <= 262_144)):
            raise ResponsesError(
                "kv_compression.keep_recent_tokens must be an integer in 64..262144",
                "kv_compression.keep_recent_tokens",
            )
        ratio = raw.get("retain_ratio")
        if ratio is not None:
            if isinstance(ratio, bool) or not isinstance(ratio, (int, float)):
                raise ResponsesError(
                    "kv_compression.retain_ratio must be a number in 0.0..1.0",
                    "kv_compression.retain_ratio",
                )
            ratio = float(ratio)
            if not (0.0 <= ratio <= 1.0):
                raise ResponsesError(
                    "kv_compression.retain_ratio must be in 0.0..1.0",
                    "kv_compression.retain_ratio",
                )
        coherence = raw.get("preserve_coherence")
        if coherence is not None and not isinstance(coherence, bool):
            raise ResponsesError(
                "kv_compression.preserve_coherence must be a boolean",
                "kv_compression.preserve_coherence",
            )
        eng_opts = raw.get("engine_options") or {}
        if not isinstance(eng_opts, dict):
            raise ResponsesError(
                "kv_compression.engine_options must be an object",
                "kv_compression.engine_options",
            )
        return KvCompressionSpec(
            policy=policy,
            keep_recent_images=keep_imgs,
            keep_recent_tokens=keep_toks,
            retain_ratio=ratio,
            preserve_coherence=coherence,
            engine_options=dict(eng_opts),
            from_legacy=False,
        )

    legacy = req.get("strata_evict")
    if legacy is not None:
        if not isinstance(legacy, dict):
            raise ResponsesError("strata_evict must be an object", "strata_evict")
        mode_raw = legacy.get("mode", "off")
        mode_to_policy: dict[Any, KvCompressionPolicy] = {
            0: "off",
            "off": "off",
            1: "sliding_window",
            "window": "sliding_window",
            2: "visual_priority",
            "vis_qsa_snap": "visual_priority",
            "vis_snapkv": "visual_priority",
        }
        lookup = mode_raw.lower() if isinstance(mode_raw, str) else mode_raw
        if isinstance(mode_raw, bool) or lookup not in mode_to_policy:
            raise ResponsesError("invalid strata_evict.mode", "strata_evict.mode")
        keep_imgs = legacy.get("keep_vis")
        if keep_imgs is not None and (not _is_int(keep_imgs) or not (0 <= keep_imgs <= 32)):
            raise ResponsesError("strata_evict.keep_vis must be in 0..32", "strata_evict.keep_vis")
        keep_toks = legacy.get("window_tokens")
        if keep_toks is not None and (not _is_int(keep_toks) or not (64 <= keep_toks <= 262_144)):
            raise ResponsesError(
                "strata_evict.window_tokens must be in 64..262144", "strata_evict.window_tokens"
            )
        ratio = legacy.get("keep_ratio")
        if ratio is not None:
            if isinstance(ratio, bool) or not isinstance(ratio, (int, float)):
                raise ResponsesError(
                    "strata_evict.keep_ratio must be a number in 0.0..1.0",
                    "strata_evict.keep_ratio",
                )
            ratio = float(ratio)
            if not (0.0 <= ratio <= 1.0):
                raise ResponsesError(
                    "strata_evict.keep_ratio must be in 0.0..1.0", "strata_evict.keep_ratio"
                )
        resink = legacy.get("resink")
        if resink is not None and not isinstance(resink, bool):
            raise ResponsesError("strata_evict.resink must be a boolean", "strata_evict.resink")
        return KvCompressionSpec(
            policy=mode_to_policy[lookup],
            keep_recent_images=keep_imgs,
            keep_recent_tokens=keep_toks,
            retain_ratio=ratio,
            preserve_coherence=resink,
            from_legacy=True,
        )
    return None


def normalize_input_items(req: dict[str, Any]) -> list[dict[str, Any]]:
    """Normalize `req['input']` into a list of item dicts."""
    raw = req.get("input")
    if raw is None:
        raise ResponsesError(
            "input is required: a string or an array of input items",
            "input",
            "missing_required_parameter",
        )
    if isinstance(raw, str):
        return [{"type": "message", "role": "user", "content": raw}]
    if not isinstance(raw, list):
        raise ResponsesError("input must be a string or an array of input items", "input")
    items: list[dict[str, Any]] = []
    for idx, item in enumerate(raw):
        if not isinstance(item, dict):
            raise ResponsesError(f"input[{idx}] must be an object", f"input[{idx}]")
        items.append(item)
    return items


def validate_base_request(req: dict[str, Any], *, prefix_store_enabled: bool) -> None:
    """Validate basic Responses API parameters before prefix resolution."""
    prev_id = req.get("previous_response_id")
    if prev_id is not None and prev_id != "":
        if not prefix_store_enabled:
            raise ResponsesError(
                "this gateway has prefix storage disabled (stateless): send full input",
                "previous_response_id",
                "unsupported_parameter",
            )
        if not isinstance(prev_id, str):
            raise ResponsesError("previous_response_id must be a string", "previous_response_id")
    store = req.get("store")
    if store is not None and not isinstance(store, bool):
        raise ResponsesError("store must be a boolean", "store")
    reasoning = req.get("reasoning")
    if reasoning is not None and not isinstance(reasoning, dict):
        raise ResponsesError("reasoning must be an object", "reasoning")
    max_out = req.get("max_output_tokens")
    if max_out is not None and (
        isinstance(max_out, bool) or not isinstance(max_out, int) or max_out < 1
    ):
        raise ResponsesError("max_output_tokens must be a positive integer", "max_output_tokens")
