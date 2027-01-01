"""Deterministic translation between OpenAI Responses API and Chat Completions (SGLang/vLLM)."""

from __future__ import annotations

import json
import time
from typing import Any

from herlive_gateway.config import (
    BackendKind,
    ThinkingDialect,
    ToolChoiceWhenThinking,
    ToolImageMode,
)
from herlive_gateway.protocol import ResponsesError, new_id


def _normalize_parts(content: Any) -> Any:
    """Convert Responses content parts to Chat Completions content parts verbatim."""
    if content is None:
        return ""
    if isinstance(content, str):
        return content
    if not isinstance(content, list):
        return str(content)
    out: list[dict[str, Any]] = []
    for part in content:
        if isinstance(part, str):
            out.append({"type": "text", "text": part})
            continue
        if not isinstance(part, dict):
            continue
        ptype = part.get("type")
        if ptype in ("input_text", "output_text", "text"):
            out.append({"type": "text", "text": str(part.get("text") or "")})
        elif ptype == "input_image":
            url = part.get("image_url")
            if isinstance(url, dict):
                img_obj = dict(url)
            else:
                img_obj = {"url": str(url or "")}
            if part.get("detail") and "detail" not in img_obj:
                img_obj["detail"] = part["detail"]
            out.append({"type": "image_url", "image_url": img_obj})
        elif ptype == "image_url":
            out.append(part)
    if len(out) == 1 and out[0].get("type") == "text":
        return out[0]["text"]
    return out


def _extract_reasoning_text(item: dict[str, Any]) -> str:
    chunks: list[str] = []
    for field in ("content", "summary"):
        parts = item.get(field)
        if isinstance(parts, list):
            for p in parts:
                if isinstance(p, dict) and isinstance(p.get("text"), str):
                    chunks.append(p["text"])
        elif isinstance(parts, str):
            chunks.append(parts)
    return "".join(chunks)


def _split_tool_images(parts: Any) -> tuple[str, list[dict[str, Any]]]:
    """Separate text and image parts for Chat backends rejecting multimodal `role: tool`."""
    if isinstance(parts, str):
        return parts, []
    if not isinstance(parts, list):
        return str(parts or ""), []
    texts: list[str] = []
    images: list[dict[str, Any]] = []
    for part in parts:
        if isinstance(part, dict) and part.get("type") == "image_url":
            images.append(part)
        elif isinstance(part, dict) and isinstance(part.get("text"), str):
            texts.append(part["text"])
        elif isinstance(part, str):
            texts.append(part)
    return "\n".join(texts) if texts else "[image attached below]", images


def responses_to_chat_messages(
    req: dict[str, Any],
    *,
    tool_image_mode: ToolImageMode = "inline",
) -> list[dict[str, Any]]:
    """Translate Responses `instructions` + `input` into byte-stable Chat Completions messages."""
    messages: list[dict[str, Any]] = []
    instructions = req.get("instructions")
    if isinstance(instructions, str) and instructions:
        messages.append({"role": "system", "content": instructions})

    items = req.get("input") or []
    pending_reasoning: list[str] = []
    pending_calls: list[dict[str, Any]] = []
    pending_tool_images: list[dict[str, Any]] = []

    def _flush_assistant() -> None:
        nonlocal pending_reasoning, pending_calls
        if not pending_reasoning and not pending_calls:
            return
        msg: dict[str, Any] = {"role": "assistant", "content": None}
        if pending_reasoning:
            msg["reasoning_content"] = "\n".join(pending_reasoning)
        if pending_calls:
            msg["tool_calls"] = pending_calls
        messages.append(msg)
        pending_reasoning = []
        pending_calls = []

    def _flush_tool_images() -> None:
        nonlocal pending_tool_images
        if not pending_tool_images:
            return
        messages.append(
            {
                "role": "user",
                "content": [
                    {"type": "text", "text": "Images returned by the preceding tool call(s):"},
                    *pending_tool_images,
                ],
            }
        )
        pending_tool_images = []

    for item in items:
        if not isinstance(item, dict):
            continue
        itype = item.get("type")
        if itype == "reasoning":
            _flush_tool_images()
            text = _extract_reasoning_text(item)
            if text:
                pending_reasoning.append(text)
            continue
        if itype == "function_call":
            _flush_tool_images()
            call_id = str(item.get("call_id") or item.get("id") or new_id("call"))
            args = item.get("arguments")
            if not isinstance(args, str):
                args = json.dumps(args or {}, ensure_ascii=False)
            pending_calls.append(
                {
                    "id": call_id,
                    "type": "function",
                    "function": {"name": str(item.get("name") or ""), "arguments": args},
                }
            )
            continue

        if itype == "function_call_output":
            _flush_assistant()
            call_id = str(item.get("call_id") or "")
            normalized = _normalize_parts(item.get("output"))
            if tool_image_mode == "user_followup" and isinstance(normalized, list):
                text_out, imgs = _split_tool_images(normalized)
                if imgs:
                    pending_tool_images.extend(imgs)
                messages.append({"role": "tool", "tool_call_id": call_id, "content": text_out})
            else:
                messages.append({"role": "tool", "tool_call_id": call_id, "content": normalized})
            continue

        _flush_tool_images()
        role = str(item.get("role") or "user")
        if role == "developer":
            role = "system"
        content = _normalize_parts(item.get("content"))
        if role == "assistant" and (pending_reasoning or pending_calls):
            msg = {"role": "assistant", "content": content}
            if pending_reasoning:
                msg["reasoning_content"] = "\n".join(pending_reasoning)
            if pending_calls:
                msg["tool_calls"] = pending_calls
            messages.append(msg)
            pending_reasoning = []
            pending_calls = []
            continue

        _flush_assistant()
        messages.append({"role": role, "content": content})

    _flush_assistant()
    _flush_tool_images()
    return messages


def responses_to_chat_tools(tools: Any) -> list[dict[str, Any]]:
    """Convert Responses flat function tools into Chat Completions `tools`."""
    if not isinstance(tools, list):
        return []
    out: list[dict[str, Any]] = []
    for tool in tools:
        if not isinstance(tool, dict):
            continue
        if tool.get("type") != "function":
            continue
        if isinstance(tool.get("function"), dict):
            out.append(tool)
            continue
        fn: dict[str, Any] = {
            "name": str(tool.get("name") or ""),
            "description": str(tool.get("description") or ""),
            "parameters": tool.get("parameters") or {"type": "object", "properties": {}},
        }
        if "strict" in tool:
            fn["strict"] = tool["strict"]
        out.append({"type": "function", "function": fn})
    return out


def _translate_tool_choice(choice: Any) -> Any:
    """Translate Responses flat named `tool_choice` to Chat Completions nested shape."""
    if (
        isinstance(choice, dict)
        and choice.get("type") == "function"
        and isinstance(choice.get("name"), str)
        and "function" not in choice
    ):
        return {"type": "function", "function": {"name": choice["name"]}}
    return choice


def _deep_merge_dict(base: dict[str, Any], extra: dict[str, Any]) -> dict[str, Any]:
    out = dict(base)
    for k, v in extra.items():
        if isinstance(v, dict) and isinstance(out.get(k), dict):
            out[k] = _deep_merge_dict(out[k], v)
        else:
            out[k] = v
    return out


def _resolve_thinking_dialect(dialect: ThinkingDialect, backend: BackendKind) -> ThinkingDialect:
    if dialect != "auto":
        return dialect
    if backend in ("sglang", "vllm"):
        return "qwen"
    if backend == "openai_chat":
        return "openai_effort"
    return "none"


def build_chat_payload(
    req: dict[str, Any],
    *,
    backend: BackendKind,
    model_override: str = "",
    thinking_dialect: ThinkingDialect = "auto",
    tool_choice_when_thinking: ToolChoiceWhenThinking = "preserve",
    tool_image_mode: ToolImageMode = "inline",
    upstream_extra_body: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Build a `/v1/chat/completions` payload from a resolved Responses request."""
    model = str(req.get("model") or model_override or "").strip()
    if not model:
        raise ResponsesError("model is required", "model", "missing_required_parameter")

    body: dict[str, Any] = {
        "model": model,
        "messages": responses_to_chat_messages(req, tool_image_mode=tool_image_mode),
        "stream": bool(req.get("stream", False)),
    }
    if body["stream"]:
        body["stream_options"] = {"include_usage": True}

    reasoning = req.get("reasoning")
    effort = (
        reasoning["effort"].strip().lower()
        if isinstance(reasoning, dict) and isinstance(reasoning.get("effort"), str)
        else ""
    )
    enable_thinking = bool(effort) and effort not in ("none", "off")

    tools = responses_to_chat_tools(req.get("tools"))
    if tools:
        body["tools"] = tools
        if "tool_choice" in req and req["tool_choice"] is not None:
            tc = _translate_tool_choice(req["tool_choice"])
            if tool_choice_when_thinking == "auto" and enable_thinking and tc == "required":
                tc = "auto"
            body["tool_choice"] = tc
        if "parallel_tool_calls" in req and req["parallel_tool_calls"] is not None:
            body["parallel_tool_calls"] = bool(req["parallel_tool_calls"])

    if req.get("max_output_tokens") is not None:
        body["max_tokens"] = int(req["max_output_tokens"])
    if req.get("temperature") is not None:
        body["temperature"] = req["temperature"]
    if req.get("top_p") is not None:
        body["top_p"] = req["top_p"]

    if effort:
        eff_dialect = _resolve_thinking_dialect(thinking_dialect, backend)
        if eff_dialect == "qwen":
            body["chat_template_kwargs"] = {"enable_thinking": enable_thinking}
        elif eff_dialect == "hybrid":
            body["chat_template_kwargs"] = {"enable_thinking": enable_thinking}
            # Omit reasoning_effort when thinking is off so strict vLLM/SGLang enums
            # (which only accept low|medium|high) never return HTTP 422.
            if enable_thinking:
                body["reasoning_effort"] = effort
        elif eff_dialect == "openai_effort":
            body["reasoning_effort"] = effort
        elif eff_dialect == "glm":
            body["thinking"] = {"type": "enabled" if enable_thinking else "disabled"}

    if upstream_extra_body:
        body = _deep_merge_dict(body, upstream_extra_body)

    return body


class ThinkTagSplitter:
    """Incrementally separates `<think>...</think>` blocks embedded inside text streams."""

    _OPEN = "<think>"
    _CLOSE = "</think>"

    def __init__(self) -> None:
        self._in_think = False
        self._buf = ""

    def feed(self, chunk: str) -> tuple[str, str]:
        """Return `(reasoning_delta, text_delta)`."""
        if not chunk:
            return "", ""
        self._buf += chunk
        reason_out: list[str] = []
        text_out: list[str] = []

        while self._buf:
            tag = self._CLOSE if self._in_think else self._OPEN
            idx = self._buf.find(tag)
            if idx != -1:
                head = self._buf[:idx]
                if head:
                    (reason_out if self._in_think else text_out).append(head)
                self._buf = self._buf[idx + len(tag) :]
                self._in_think = not self._in_think
                continue
            # Keep a short suffix in case a partial tag straddles chunks.
            keep = len(tag) - 1
            if len(self._buf) <= keep:
                break
            emit = self._buf[:-keep]
            self._buf = self._buf[-keep:]
            (reason_out if self._in_think else text_out).append(emit)
            break

        return "".join(reason_out), "".join(text_out)

    def flush(self) -> tuple[str, str]:
        if not self._buf:
            return "", ""
        rem = self._buf
        self._buf = ""
        return (rem, "") if self._in_think else ("", rem)


class ResponsesStreamAssembler:
    """Translates Chat Completions deltas into OpenAI `/v1/responses` typed SSE events."""

    def __init__(
        self,
        *,
        req: dict[str, Any],
        model: str,
        response_id: str,
        store: bool,
        previous_response_id: str | None,
        prompt_cache_status: dict[str, Any] | None = None,
    ) -> None:
        self._seq = 0
        self._think_splitter = ThinkTagSplitter()
        self._reasoning_item_id: str | None = None
        self._reasoning_index: int | None = None
        self._reasoning_parts: list[str] = []
        self._message_item_id: str | None = None
        self._message_index: int | None = None
        self._message_parts: list[str] = []
        # tool_call stream index -> dict
        self._tool_calls: dict[int, dict[str, Any]] = {}
        self._usage: dict[str, Any] | None = None
        self._finish_reason: str | None = None

        reasoning = req.get("reasoning") if isinstance(req.get("reasoning"), dict) else {}
        self.response: dict[str, Any] = {
            "id": response_id,
            "object": "response",
            "created_at": int(time.time()),
            "status": "in_progress",
            "error": None,
            "incomplete_details": None,
            "instructions": req.get("instructions"),
            "max_output_tokens": req.get("max_output_tokens"),
            "model": model,
            "output": [],
            "parallel_tool_calls": req.get("parallel_tool_calls", True),
            "previous_response_id": previous_response_id,
            "reasoning": {
                "effort": reasoning.get("effort"),
                "summary": reasoning.get("summary"),
            },
            "store": bool(store),
            "temperature": req.get("temperature"),
            "tool_choice": req.get("tool_choice", "auto"),
            "tools": req.get("tools") or [],
            "top_p": req.get("top_p"),
            "truncation": "disabled",
            "usage": None,
            "metadata": req.get("metadata") or {},
        }
        if prompt_cache_status is not None:
            self.response["prompt_cache_status"] = prompt_cache_status

    def _event(self, kind: str, **payload: Any) -> dict[str, Any]:
        evt = {"type": kind, "sequence_number": self._seq, **payload}
        self._seq += 1
        return evt

    def start_events(self) -> list[dict[str, Any]]:
        snap = dict(self.response)
        return [
            self._event("response.created", response=snap),
            self._event("response.in_progress", response=snap),
        ]

    def _emit_reasoning(self, text: str, events: list[dict[str, Any]]) -> None:
        if not text:
            return
        if self._reasoning_item_id is None:
            self._reasoning_item_id = new_id("rs")
            self._reasoning_index = len(self.response["output"])
            item = {
                "id": self._reasoning_item_id,
                "type": "reasoning",
                "status": "in_progress",
                "summary": [],
                "content": [{"type": "reasoning_text", "text": ""}],
            }
            self.response["output"].append(item)
            events.append(
                self._event(
                    "response.output_item.added",
                    output_index=self._reasoning_index,
                    item=dict(item),
                )
            )
        self._reasoning_parts.append(text)
        events.append(
            self._event(
                "response.reasoning_text.delta",
                item_id=self._reasoning_item_id,
                output_index=self._reasoning_index,
                content_index=0,
                delta=text,
            )
        )

    def _close_reasoning(self, events: list[dict[str, Any]]) -> None:
        if self._reasoning_item_id is None or self._reasoning_index is None:
            return
        full = "".join(self._reasoning_parts)
        item = {
            "id": self._reasoning_item_id,
            "type": "reasoning",
            "status": "completed",
            "summary": [],
            "content": [{"type": "reasoning_text", "text": full}],
        }
        self.response["output"][self._reasoning_index] = item
        events.append(
            self._event(
                "response.reasoning_text.done",
                item_id=self._reasoning_item_id,
                output_index=self._reasoning_index,
                content_index=0,
                text=full,
            )
        )
        events.append(
            self._event(
                "response.output_item.done",
                output_index=self._reasoning_index,
                item=item,
            )
        )
        self._reasoning_item_id = None
        self._reasoning_index = None
        self._reasoning_parts = []

    def _emit_text(self, text: str, events: list[dict[str, Any]]) -> None:
        if not text:
            return
        self._close_reasoning(events)
        if self._message_item_id is None:
            self._message_item_id = new_id("msg")
            self._message_index = len(self.response["output"])
            item = {
                "id": self._message_item_id,
                "type": "message",
                "status": "in_progress",
                "role": "assistant",
                "content": [{"type": "output_text", "text": "", "annotations": []}],
            }
            self.response["output"].append(item)
            events.append(
                self._event(
                    "response.output_item.added",
                    output_index=self._message_index,
                    item=dict(item),
                )
            )
        self._message_parts.append(text)
        events.append(
            self._event(
                "response.output_text.delta",
                item_id=self._message_item_id,
                output_index=self._message_index,
                content_index=0,
                delta=text,
            )
        )

    def _close_message(self, events: list[dict[str, Any]]) -> None:
        if self._message_item_id is None or self._message_index is None:
            return
        full = "".join(self._message_parts)
        item = {
            "id": self._message_item_id,
            "type": "message",
            "status": "completed",
            "role": "assistant",
            "content": [{"type": "output_text", "text": full, "annotations": []}],
        }
        self.response["output"][self._message_index] = item
        events.append(
            self._event(
                "response.output_text.done",
                item_id=self._message_item_id,
                output_index=self._message_index,
                content_index=0,
                text=full,
            )
        )
        events.append(
            self._event(
                "response.output_item.done",
                output_index=self._message_index,
                item=item,
            )
        )
        self._message_item_id = None
        self._message_index = None
        self._message_parts = []

    def feed_chat_chunk(self, chunk: dict[str, Any]) -> list[dict[str, Any]]:
        events: list[dict[str, Any]] = []
        usage = chunk.get("usage")
        timings = chunk.get("timings") if isinstance(chunk.get("timings"), dict) else None
        if isinstance(usage, dict):
            self._usage = _map_usage(usage, timings=timings)
        elif timings is not None and self._usage is not None:
            cache_n = int(timings.get("cache_n") or 0)
            details = self._usage.setdefault("input_tokens_details", {"cached_tokens": 0})
            if cache_n > int(details.get("cached_tokens") or 0):
                details["cached_tokens"] = cache_n

        choices = chunk.get("choices")
        if not isinstance(choices, list) or not choices:
            return events
        choice = choices[0]
        if isinstance(choice.get("finish_reason"), str):
            self._finish_reason = choice["finish_reason"]

        delta = choice.get("delta")
        if not isinstance(delta, dict):
            return events

        rc = delta.get("reasoning_content") or delta.get("reasoning")
        if isinstance(rc, str) and rc:
            self._emit_reasoning(rc, events)

        content = delta.get("content")
        if isinstance(content, str) and content:
            r_delta, t_delta = self._think_splitter.feed(content)
            if r_delta:
                self._emit_reasoning(r_delta, events)
            if t_delta:
                self._emit_text(t_delta, events)

        tool_calls = delta.get("tool_calls")
        if isinstance(tool_calls, list):
            for tc in tool_calls:
                if not isinstance(tc, dict):
                    continue
                self._close_reasoning(events)
                self._close_message(events)
                idx = int(tc.get("index", 0))
                fn = tc.get("function") if isinstance(tc.get("function"), dict) else {}
                state = self._tool_calls.get(idx)
                if state is None:
                    item_id = new_id("fc")
                    call_id = str(tc.get("id") or new_id("call"))
                    name = str(fn.get("name") or "")
                    out_idx = len(self.response["output"])
                    item = {
                        "id": item_id,
                        "type": "function_call",
                        "status": "in_progress",
                        "call_id": call_id,
                        "name": name,
                        "arguments": "",
                    }
                    self.response["output"].append(item)
                    state = {
                        "item_id": item_id,
                        "call_id": call_id,
                        "name": name,
                        "output_index": out_idx,
                        "args": [],
                    }
                    self._tool_calls[idx] = state
                    events.append(
                        self._event(
                            "response.output_item.added",
                            output_index=out_idx,
                            item=dict(item),
                        )
                    )
                else:
                    if isinstance(fn.get("name"), str) and fn["name"] and not state["name"]:
                        state["name"] = fn["name"]
                        self.response["output"][state["output_index"]]["name"] = state["name"]

                arg_delta = fn.get("arguments")
                if isinstance(arg_delta, str) and arg_delta:
                    state["args"].append(arg_delta)
                    events.append(
                        self._event(
                            "response.function_call_arguments.delta",
                            item_id=state["item_id"],
                            output_index=state["output_index"],
                            delta=arg_delta,
                        )
                    )

        return events

    def finish_events(self) -> list[dict[str, Any]]:
        events: list[dict[str, Any]] = []
        r_rem, t_rem = self._think_splitter.flush()
        if r_rem:
            self._emit_reasoning(r_rem, events)
        if t_rem:
            self._emit_text(t_rem, events)
        self._close_reasoning(events)
        self._close_message(events)

        for idx in sorted(self._tool_calls):
            st = self._tool_calls[idx]
            full_args = "".join(st["args"])
            item = {
                "id": st["item_id"],
                "type": "function_call",
                "status": "completed",
                "call_id": st["call_id"],
                "name": st["name"],
                "arguments": full_args,
            }
            self.response["output"][st["output_index"]] = item
            events.append(
                self._event(
                    "response.function_call_arguments.done",
                    item_id=st["item_id"],
                    output_index=st["output_index"],
                    arguments=full_args,
                )
            )
            events.append(
                self._event(
                    "response.output_item.done",
                    output_index=st["output_index"],
                    item=item,
                )
            )

        self.response["usage"] = self._usage
        if self._finish_reason == "length":
            self.response["status"] = "incomplete"
            self.response["incomplete_details"] = {"reason": "max_output_tokens"}
            events.append(self._event("response.incomplete", response=dict(self.response)))
        else:
            self.response["status"] = "completed"
            events.append(self._event("response.completed", response=dict(self.response)))
        return events


def _map_usage(
    chat_usage: dict[str, Any], *, timings: dict[str, Any] | None = None
) -> dict[str, Any]:
    prompt_tokens = int(chat_usage.get("prompt_tokens") or 0)
    completion_tokens = int(chat_usage.get("completion_tokens") or 0)
    total_tokens = int(chat_usage.get("total_tokens") or (prompt_tokens + completion_tokens))
    prompt_details = chat_usage.get("prompt_tokens_details") or {}
    cached_candidates = (
        prompt_details.get("cached_tokens"),
        chat_usage.get("prompt_cache_hit_tokens"),
        chat_usage.get("cached_tokens"),
        timings.get("cache_n") if timings else None,
    )
    cached_tokens = next(
        (int(v) for v in cached_candidates if isinstance(v, (int, float)) and v > 0), 0
    )
    comp_details = chat_usage.get("completion_tokens_details") or {}
    reasoning_tokens = int(comp_details.get("reasoning_tokens") or 0)
    return {
        "input_tokens": prompt_tokens,
        "input_tokens_details": {"cached_tokens": cached_tokens},
        "output_tokens": completion_tokens,
        "output_tokens_details": {"reasoning_tokens": reasoning_tokens},
        "total_tokens": total_tokens,
    }


def format_sse(event: dict[str, Any]) -> bytes:
    event_type = event.get("type", "message")
    payload = json.dumps(event, ensure_ascii=False, separators=(",", ":"))
    return f"event: {event_type}\ndata: {payload}\n\n".encode()
