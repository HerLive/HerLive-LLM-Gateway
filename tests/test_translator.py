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


def test_thinking_dialects_tool_choice_and_extra_body() -> None:
    base = {
        "model": "qwen4-35b-a3b",
        "input": [{"type": "message", "role": "user", "content": "hi"}],
        "tools": [
            {
                "type": "function",
                "name": "speak",
                "description": "Speak",
                "parameters": {"type": "object", "properties": {}},
            }
        ],
        "tool_choice": "required",
    }

    # hybrid: off omits reasoning_effort (avoids strict enum HTTP 422), on sends both
    p_hyb_off = build_chat_payload(
        {**base, "reasoning": {"effort": "none"}},
        backend="vllm",
        thinking_dialect="hybrid",
        tool_choice_when_thinking="auto",
    )
    assert p_hyb_off["chat_template_kwargs"] == {"enable_thinking": False}
    assert "reasoning_effort" not in p_hyb_off
    assert p_hyb_off["tool_choice"] == "required"

    p_hyb_low = build_chat_payload(
        {**base, "reasoning": {"effort": "low"}},
        backend="vllm",
        thinking_dialect="hybrid",
        tool_choice_when_thinking="auto",
        upstream_extra_body={"chat_template_kwargs": {"thinking_budget": 256}},
    )
    assert p_hyb_low["chat_template_kwargs"] == {"enable_thinking": True, "thinking_budget": 256}
    assert p_hyb_low["reasoning_effort"] == "low"
    assert p_hyb_low["tool_choice"] == "auto"

    # glm dialect
    p_glm = build_chat_payload(
        {**base, "reasoning": {"effort": "medium"}},
        backend="openai_chat",
        thinking_dialect="glm",
    )
    assert p_glm["thinking"] == {"type": "enabled"}
    assert "reasoning_effort" not in p_glm

    # none dialect
    p_none = build_chat_payload(
        {**base, "reasoning": {"effort": "low"}},
        backend="vllm",
        thinking_dialect="none",
    )
    assert "chat_template_kwargs" not in p_none
    assert "reasoning_effort" not in p_none


def test_tool_image_mode_user_followup_preserves_tool_batch_order() -> None:
    req = {
        "input": [
            {"type": "function_call", "call_id": "c1", "name": "zoom", "arguments": "{}"},
            {"type": "function_call", "call_id": "c2", "name": "watch", "arguments": "{}"},
            {
                "type": "function_call_output",
                "call_id": "c1",
                "output": [
                    {"type": "input_text", "text": "zoom ok"},
                    {"type": "input_image", "image_url": "data:image/png;base64,IMG1"},
                ],
            },
            {
                "type": "function_call_output",
                "call_id": "c2",
                "output": [
                    {"type": "input_image", "image_url": "data:image/png;base64,IMG2"},
                ],
            },
            {"type": "message", "role": "user", "content": "next"},
        ]
    }
    msgs = responses_to_chat_messages(req, tool_image_mode="user_followup")
    # Both tool outputs MUST stay contiguous right after assistant tool_calls;
    # images flush in one follow-up user message immediately after the tool block.
    assert [m["role"] for m in msgs] == ["assistant", "tool", "tool", "user", "user"]
    assert msgs[1] == {"role": "tool", "tool_call_id": "c1", "content": "zoom ok"}
    assert msgs[2] == {"role": "tool", "tool_call_id": "c2", "content": "[image attached below]"}
    assert msgs[3]["content"][1]["image_url"]["url"] == "data:image/png;base64,IMG1"
    assert msgs[3]["content"][2]["image_url"]["url"] == "data:image/png;base64,IMG2"


def test_usage_maps_prompt_cache_hit_tokens_and_llamacpp_timings() -> None:
    # SGLang / DeepSeek style prompt_cache_hit_tokens
    asm1 = ResponsesStreamAssembler(
        req={"model": "m"}, model="m", response_id="r1", store=False, previous_response_id=None
    )
    asm1.feed_chat_chunk(
        {
            "choices": [],
            "usage": {
                "prompt_tokens": 500,
                "completion_tokens": 10,
                "prompt_cache_hit_tokens": 420,
            },
        }
    )
    evts1 = asm1.finish_events()
    assert evts1[-1]["response"]["usage"]["input_tokens_details"]["cached_tokens"] == 420

    # llama.cpp style timings.cache_n
    asm2 = ResponsesStreamAssembler(
        req={"model": "m"}, model="m", response_id="r2", store=False, previous_response_id=None
    )
    asm2.feed_chat_chunk(
        {
            "choices": [],
            "usage": {"prompt_tokens": 600, "completion_tokens": 12},
            "timings": {"cache_n": 550},
        }
    )
    evts2 = asm2.finish_events()
    assert evts2[-1]["response"]["usage"]["input_tokens_details"]["cached_tokens"] == 550
