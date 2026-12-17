"""Adapter for OpenAI-compatible chat APIs (Groq's free tier, and others).

The agent speaks Anthropic-style messages (content blocks, ``tool_use`` /
``tool_result``). This client translates each request to the OpenAI
``/chat/completions`` format and translates the reply back, so the agent,
tools and verifier need no changes to run on a different provider.

Only the Python standard library is used.
"""

from __future__ import annotations

import json
import os
import uuid
from typing import Any

from .http_client import ApiError, Block, Messages, Response, post_json

GROQ_URL = "https://api.groq.com/openai/v1/chat/completions"
DEFAULT_GROQ_MODEL = "llama-3.3-70b-versatile"  # override with --model or GROQ_MODEL
TOOL_USE_FAILED_RETRIES = 2

_FINISH_TO_STOP = {"stop": "end_turn", "length": "max_tokens", "content_filter": "refusal"}


def _get(block: Any, key: str, default: Any = None) -> Any:
    if isinstance(block, dict):
        return block.get(key, default)
    return getattr(block, key, default)


def _text_of_result(content: Any) -> str:
    if isinstance(content, str):
        return content
    return "\n".join(str(_get(b, "text", "")) for b in content or [])


# ----------------------------------------------------------- request mapping
def to_openai_messages(system: str | None, messages: list[dict]) -> list[dict]:
    out: list[dict] = [{"role": "system", "content": system}] if system else []
    for message in messages:
        role, content = message["role"], message["content"]
        if isinstance(content, str):
            out.append({"role": role, "content": content})
            continue

        if role == "assistant":
            texts, calls = [], []
            for block in content:
                kind = _get(block, "type")
                if kind == "text":
                    texts.append(_get(block, "text", ""))
                elif kind == "tool_use":
                    calls.append(
                        {
                            "id": _get(block, "id"),
                            "type": "function",
                            "function": {
                                "name": _get(block, "name"),
                                "arguments": json.dumps(_get(block, "input") or {}),
                            },
                        }
                    )
                # thinking and other Claude-only blocks have no OpenAI equivalent: dropped
            if not texts and not calls:
                continue
            entry: dict = {"role": "assistant", "content": "\n".join(texts) or None}
            if calls:
                entry["tool_calls"] = calls
            out.append(entry)
        else:
            tool_messages, texts = [], []
            for block in content:
                kind = _get(block, "type")
                if kind == "tool_result":
                    tool_messages.append(
                        {
                            "role": "tool",
                            "tool_call_id": _get(block, "tool_use_id"),
                            "content": _text_of_result(_get(block, "content", "")),
                        }
                    )
                elif kind == "text":
                    texts.append(_get(block, "text", ""))
            out.extend(tool_messages)  # tool results must directly follow the assistant tool_calls
            if texts:
                out.append({"role": "user", "content": "\n".join(texts)})
    return out


def to_openai_tools(tools: list[dict]) -> list[dict]:
    return [
        {
            "type": "function",
            "function": {
                "name": t["name"],
                "description": t.get("description", ""),
                "parameters": t["input_schema"],
            },
        }
        for t in tools
    ]


# ---------------------------------------------------------- response mapping
def from_openai_response(data: dict) -> Response:
    choice = (data.get("choices") or [{}])[0]
    message = choice.get("message") or {}
    blocks: list[Block] = []
    if message.get("content"):
        blocks.append(Block(type="text", text=message["content"]))

    tool_calls = message.get("tool_calls") or []
    for call in tool_calls:
        function = call.get("function") or {}
        raw = function.get("arguments") or "{}"
        try:
            args = json.loads(raw) if isinstance(raw, str) else raw
            if not isinstance(args, dict):
                raise ValueError("arguments must be an object")
        except ValueError:
            args = {"_raw_arguments": str(raw)[:500]}  # tool will reject it and the model can retry
        blocks.append(
            Block(
                type="tool_use",
                id=call.get("id") or f"call_{uuid.uuid4().hex[:12]}",
                name=function.get("name", ""),
                input=args,
            )
        )

    if tool_calls:
        stop_reason = "tool_use"
    else:
        stop_reason = _FINISH_TO_STOP.get(choice.get("finish_reason"), "end_turn")
    return Response(
        {"id": data.get("id"), "stop_reason": stop_reason, "content": blocks, "usage": data.get("usage")}
    )


# -------------------------------------------------------------------- client
class OpenAICompatClient:
    def __init__(
        self,
        api_key: str,
        url: str = GROQ_URL,
        default_model: str = DEFAULT_GROQ_MODEL,
        timeout: float = 120.0,
        max_retries: int = 3,
    ):
        if not api_key:
            raise ApiError(401, "authentication_error", "No API key for this provider.")
        self.api_key = api_key
        self.url = url
        self.default_model = default_model
        self.timeout = timeout
        self.max_retries = max_retries
        self.messages = Messages(self)

    @classmethod
    def for_groq(cls) -> "OpenAICompatClient":
        key = os.environ.get("GROQ_API_KEY")
        if not key:
            raise ApiError(
                401,
                "authentication_error",
                "No Groq API key. Create a free key at console.groq.com and set GROQ_API_KEY.",
            )
        return cls(key, GROQ_URL, os.environ.get("GROQ_MODEL") or DEFAULT_GROQ_MODEL)

    def create_message(self, **params: Any) -> Response:
        """Accepts Anthropic-style params; Claude-only ones (thinking, output_config) are ignored."""
        body: dict = {
            "model": params["model"],
            "messages": to_openai_messages(params.get("system"), params["messages"]),
            "max_completion_tokens": params.get("max_tokens", 4096),
        }
        if params.get("tools"):
            body["tools"] = to_openai_tools(params["tools"])
            body["tool_choice"] = "auto"
        headers = {"content-type": "application/json", "authorization": f"Bearer {self.api_key}"}

        for attempt in range(TOOL_USE_FAILED_RETRIES + 1):
            try:
                data = post_json(self.url, headers, body, self.timeout, self.max_retries, max_delay=60.0)
                return from_openai_response(data)
            except ApiError as exc:
                # Open models sometimes emit a malformed tool call; a fresh sample usually works.
                if exc.status == 400 and exc.code == "tool_use_failed" and attempt < TOOL_USE_FAILED_RETRIES:
                    continue
                raise
        raise AssertionError("unreachable")
