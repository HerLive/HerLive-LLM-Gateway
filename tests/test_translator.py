"""Tests for Responses <-> Chat Completions translation and streaming assembly."""

from __future__ import annotations

from herlive_gateway.translator import (
    ResponsesStreamAssembler,
    ThinkTagSplitter,
    build_chat_payload,
    responses_to_chat_messages,
)


def test_responses_to_chat_messages_groups_reasoning_and_tool_calls() -> None:
    req = {
        "instructions": "System prompt",
        "input": [
            {
                "type": "message",
                "role": "user",
                "content": [
                    {"type": "input_text", "text": "See screen"},
                    {"type": "input_image", "image_url": "data:image/png;base64,AAAA"},
                ],
            },
            {
                "type": "reasoning",
                "content": [{"type": "reasoning_text", "text": "Checking button"}],
            },
            {
                "type": "function_call",
                "call_id": "call_1",
                "name": "click",
                "arguments": '{"x":500,"y":300}',
            },
            {
                "type": "function_call_output",
                "call_id": "call_1",
                "output": [
                    {"type": "input_text", "text": "clicked"},
                    {"type": "input_image", "image_url": "data:image/png;base64,BBBB"},
                ],
            },
            {"type": "message", "role": "user", "content": "Volatile L3"},
        ],
    }
    msgs = responses_to_chat_messages(req)
    assert [m["role"] for m in msgs] == ["system", "user", "assistant", "tool", "user"]
    assert msgs[2]["reasoning_content"] == "Checking button"
    assert msgs[2]["tool_calls"][0]["function"]["name"] == "click"
    assert msgs[3]["tool_call_id"] == "call_1"
    assert msgs[3]["content"][1]["image_url"]["url"] == "data:image/png;base64,BBBB"


def test_build_chat_payload_translates_thinking_effort() -> None:
    base = {
        "model": "qwen4-35b-a3b",
        "instructions": "Sys",
        "input": [{"type": "message", "role": "user", "content": "hi"}],
        "tools": [
            {
                "type": "function",
                "name": "speak",
                "description": "Speak aloud",
                "parameters": {"type": "object", "properties": {}},
            }
        ],
        "reasoning": {"effort": "none"},
        "stream": True,
    }
    p_off = build_chat_payload(base, backend="sglang")
    assert p_off["chat_template_kwargs"] == {"enable_thinking": False}
    assert p_off["stream_options"] == {"include_usage": True}
    assert p_off["tools"][0]["function"]["name"] == "speak"

    p_low = build_chat_payload(
        {
            **base,
            "reasoning": {"effort": "low"},
            "tool_choice": {"type": "function", "name": "speak"},
        },
        backend="vllm",
    )
    assert p_low["chat_template_kwargs"] == {"enable_thinking": True}
    assert p_low["tool_choice"] == {"type": "function", "function": {"name": "speak"}}


def test_think_tag_splitter_across_partial_chunks() -> None:
    splitter = ThinkTagSplitter()
    r_all, t_all = [], []
    for piece in ["<thi", "nk>step ", "1</th", "ink>hello ", "world"]:
        r, t = splitter.feed(piece)
        r_all.append(r)
        t_all.append(t)
    r, t = splitter.flush()
    r_all.append(r)
    t_all.append(t)
    assert "".join(r_all) == "step 1"
    assert "".join(t_all) == "hello world"


def test_stream_assembler_emits_reasoning_tool_calls_and_usage() -> None:
    asm = ResponsesStreamAssembler(
        req={"model": "qwen4", "reasoning": {"effort": "low"}},
        model="qwen4",
        response_id="resp_test",
        store=True,
        previous_response_id="resp_prev",
        prompt_cache_status={
            "store_scope": "prefix_only",
            "stored_prefix_items": 4,
            "inherited_items": 2,
        },
    )
    events = asm.start_events()
    events += asm.feed_chat_chunk(
        {"choices": [{"delta": {"reasoning_content": "plan"}, "finish_reason": None}]}
    )
    events += asm.feed_chat_chunk(
        {
            "choices": [
                {
                    "delta": {
                        "tool_calls": [
                            {
                                "index": 0,
                                "id": "call_9",
                                "function": {"name": "speak", "arguments": '{"text":'},
                            }
                        ]
                    },
                    "finish_reason": None,
                }
            ]
        }
    )
    events += asm.feed_chat_chunk(
        {
            "choices": [
                {
                    "delta": {"tool_calls": [{"index": 0, "function": {"arguments": '"ok"}'}}]},
                    "finish_reason": "tool_calls",
                }
            ]
        }
    )
    events += asm.feed_chat_chunk(
        {
            "choices": [],
            "usage": {
                "prompt_tokens": 1000,
                "completion_tokens": 25,
                "total_tokens": 1025,
                "prompt_tokens_details": {"cached_tokens": 900},
                "completion_tokens_details": {"reasoning_tokens": 10},
            },
        }
    )
    events += asm.finish_events()

    types = [e["type"] for e in events]
    assert types[0] == "response.created"
    assert "response.reasoning_text.delta" in types
    assert "response.function_call_arguments.delta" in types
    assert types[-1] == "response.completed"
    final_resp = events[-1]["response"]
    assert final_resp["id"] == "resp_test"
    assert final_resp["store"] is True
    assert final_resp["previous_response_id"] == "resp_prev"
    assert final_resp["usage"]["input_tokens_details"]["cached_tokens"] == 900
    assert final_resp["output"][0]["type"] == "reasoning"
    assert final_resp["output"][1]["type"] == "function_call"
    assert final_resp["output"][1]["arguments"] == '{"text":"ok"}'
