"""Tests for frozen-prefix LRU+TTL store and content-addressed image deduplication."""

from __future__ import annotations

import pytest

from herlive_gateway.prefix_store import PrefixSnapshotStore, resolve_prefix_request
from herlive_gateway.protocol import ResponsesError


def _img_item(label: str, b64_payload: str) -> dict:
    return {
        "type": "message",
        "role": "user",
        "content": [
            {"type": "input_text", "text": label},
            {"type": "input_image", "image_url": f"data:image/png;base64,{b64_payload}"},
        ],
    }


def test_delta_chaining_omits_preamble_and_deduplicates_images() -> None:
    now = [100.0]
    store = PrefixSnapshotStore(
        max_entries=8, max_bytes=1024 * 1024, ttl_s=60.0, clock=lambda: now[0]
    )
    tools = [{"type": "function", "name": "click", "parameters": {"type": "object"}}]
    img_blob = "A" * 4096

    # Turn 1 (root): freezes item 0 (image), excludes volatile item 1
    req1 = {
        "model": "qwen4",
        "store": True,
        "instructions": "System L1",
        "tools": tools,
        "input": [
            _img_item("Frame 1", img_blob),
            {"type": "message", "role": "user", "content": "Volatile L3-1"},
        ],
        "prompt_cache": {"prefix_items": 1, "store_scope": "prefix_only"},
    }
    res1 = resolve_prefix_request(req1, store, model="qwen4")
    assert res1.wants_store is True
    assert res1.abs_prefix_items == 1
    assert res1.inherited_items == 0
    prep1 = store.prepare_snapshot(
        model="qwen4",
        instructions=res1.req["instructions"],
        tools=tuple(res1.req["tools"]),
        parent=None,
        delta_frozen_items=res1.delta_frozen_items,
    )
    assert prep1 is not None
    store.put(*prep1)
    root_id = prep1[0].response_id
    assert store.blob_count == 1
    bytes_after_1 = store.total_bytes

    # Turn 2 (delta): omits instructions & tools, sends same image again -> deduplicated!
    req2 = {
        "model": "qwen4",
        "store": True,
        "previous_response_id": root_id,
        "input": [
            _img_item("Frame 1 dup", img_blob),
            {"type": "message", "role": "user", "content": "Volatile L3-2"},
        ],
        "prompt_cache": {"prefix_items": 1, "store_scope": "prefix_only"},
    }
    res2 = resolve_prefix_request(req2, store, model="qwen4")
    assert res2.inherited_items == 1
    assert res2.abs_prefix_items == 2
    assert res2.req["instructions"] == "System L1"
    assert res2.req["tools"] == tools
    assert len(res2.req["input"]) == 3
    prep2 = store.prepare_snapshot(
        model="qwen4",
        instructions=res2.req["instructions"],
        tools=tuple(res2.req["tools"]),
        parent=res2.parent_snapshot,
        delta_frozen_items=res2.delta_frozen_items,
    )
    assert prep2 is not None
    store.put(*prep2)
    assert store.blob_count == 1
    # Identical image blob was not billed twice.
    assert store.total_bytes < bytes_after_1 + 1024

    # Non-destructive fork from Turn 1 still succeeds
    fork_req = {
        "model": "qwen4",
        "store": False,
        "previous_response_id": root_id,
        "input": [{"type": "message", "role": "user", "content": "Branch L3"}],
        "prompt_cache": {"prefix_items": 0, "store_scope": "prefix_only"},
    }
    fork_res = resolve_prefix_request(fork_req, store, model="qwen4")
    assert len(fork_res.req["input"]) == 2
    assert fork_res.req["input"][0]["content"][0]["text"] == "Frame 1"

    # TTL expiration cleans up both entries and image blobs
    now[0] += 120.0
    with pytest.raises(ResponsesError) as exc:
        resolve_prefix_request(fork_req, store, model="qwen4")
    assert exc.value.status == 404
    assert exc.value.code == "previous_response_not_found"
    assert len(store) == 0
    assert store.blob_count == 0
    assert store.total_bytes == 0


def test_delta_rejects_mismatched_instructions_and_model() -> None:
    store = PrefixSnapshotStore()
    req1 = {
        "model": "model-a",
        "store": True,
        "instructions": "L1-A",
        "tools": [],
        "input": [{"type": "message", "role": "user", "content": "L3"}],
        "prompt_cache": {"prefix_items": 0, "store_scope": "prefix_only"},
    }
    res1 = resolve_prefix_request(req1, store, model="model-a")
    prep1 = store.prepare_snapshot(
        model="model-a",
        instructions=res1.req["instructions"],
        tools=(),
        parent=None,
        delta_frozen_items=res1.delta_frozen_items,
    )
    assert prep1 is not None
    store.put(*prep1)
    rid = prep1[0].response_id

    with pytest.raises(ResponsesError) as bad_inst:
        resolve_prefix_request(
            {
                "model": "model-a",
                "previous_response_id": rid,
                "instructions": "L1-B",
                "input": [{"type": "message", "role": "user", "content": "L3"}],
            },
            store,
            model="model-a",
        )
    assert bad_inst.value.status == 400
    assert bad_inst.value.param == "instructions"

    with pytest.raises(ResponsesError) as bad_model:
        resolve_prefix_request(
            {
                "model": "model-b",
                "previous_response_id": rid,
                "input": [{"type": "message", "role": "user", "content": "L3"}],
            },
            store,
            model="model-b",
        )
    assert bad_model.value.status == 404
    assert bad_model.value.code == "previous_response_not_found"
