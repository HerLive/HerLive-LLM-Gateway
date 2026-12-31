"""Tests for Live Responses Extension v1 protocol parsing and legacy aliases."""

from __future__ import annotations

import pytest

from herlive_gateway.protocol import (
    ResponsesError,
    parse_kv_compression,
    parse_prompt_cache,
)


def test_parse_canonical_prompt_cache() -> None:
    spec = parse_prompt_cache(
        {
            "prompt_cache": {
                "key": "sess-1",
                "prefix_items": 4,
                "store_scope": "prefix_only",
                "retention": "in_memory",
            }
        }
    )
    assert spec is not None
    assert spec.key == "sess-1"
    assert spec.prefix_items == 4
    assert spec.store_scope == "prefix_only"
    assert spec.from_legacy is False


def test_parse_legacy_strata_prefix_alias() -> None:
    spec = parse_prompt_cache({"strata_prefix": {"input_items": 0}})
    assert spec is not None
    assert spec.prefix_items == 0
    assert spec.store_scope == "prefix_only"
    assert spec.from_legacy is True


def test_canonical_prompt_cache_takes_precedence_over_legacy() -> None:
    spec = parse_prompt_cache(
        {
            "prompt_cache": {"prefix_items": 3, "store_scope": "prefix_only"},
            "strata_prefix": {"input_items": 99},
        }
    )
    assert spec is not None
    assert spec.prefix_items == 3
    assert spec.from_legacy is False


@pytest.mark.parametrize(
    "payload",
    [
        {"prompt_cache": "bad"},
        {"prompt_cache": {"prefix_items": True}},
        {"prompt_cache": {"prefix_items": -1}},
        {"prompt_cache": {"store_scope": "invalid"}},
        {"prompt_cache": {"key": "x" * 65}},
        {"strata_prefix": {"messages": 0}},
    ],
)
def test_invalid_prompt_cache_rejected(payload: dict) -> None:
    with pytest.raises(ResponsesError) as exc:
        parse_prompt_cache(payload)
    assert exc.value.status == 400


def test_parse_canonical_and_legacy_kv_compression() -> None:
    canonical = parse_kv_compression(
        {
            "kv_compression": {
                "policy": "visual_priority",
                "keep_recent_images": 1,
                "keep_recent_tokens": 2048,
                "retain_ratio": 0.15,
                "preserve_coherence": True,
            }
        }
    )
    assert canonical is not None
    assert canonical.policy == "visual_priority"
    assert canonical.to_strata_evict_dict() == {
        "mode": "vis_qsa_snap",
        "keep_vis": 1,
        "window_tokens": 2048,
        "keep_ratio": 0.15,
        "resink": True,
    }

    legacy = parse_kv_compression(
        {
            "strata_evict": {
                "mode": "vis_snapkv",
                "keep_vis": 2,
                "window_tokens": 4096,
                "keep_ratio": 0.25,
                "resink": False,
            }
        }
    )
    assert legacy is not None
    assert legacy.policy == "visual_priority"
    assert legacy.keep_recent_images == 2
    assert legacy.keep_recent_tokens == 4096
    assert legacy.retain_ratio == 0.25
    assert legacy.preserve_coherence is False
    assert legacy.from_legacy is True


@pytest.mark.parametrize(
    "payload",
    [
        {"kv_compression": {"policy": "unknown"}},
        {"kv_compression": {"policy": "visual_priority", "keep_recent_images": 99}},
        {"kv_compression": {"policy": "visual_priority", "keep_recent_tokens": 16}},
        {"kv_compression": {"policy": "visual_priority", "retain_ratio": 1.5}},
        {"kv_compression": {"policy": "visual_priority", "preserve_coherence": "yes"}},
        {"strata_evict": {"mode": True}},
    ],
)
def test_invalid_kv_compression_rejected(payload: dict) -> None:
    with pytest.raises(ResponsesError) as exc:
        parse_kv_compression(payload)
    assert exc.value.status == 400
