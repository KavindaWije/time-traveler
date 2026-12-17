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
GEMINI_URL = "https://generativelanguage.googleapis.com/v1beta/openai/chat/completions"
GEMINI_MODELS_URL = "https://generativelanguage.googleapis.com/v1beta/openai/models"
GROQ_MODELS_URL = "https://api.groq.com/openai/v1/models"
# Unverified guess from Google's docs examples: run `python -m timetraveler.llm_models` to list what
# your key can use, then set GEMINI_MODEL.
DEFAULT_GEMINI_MODEL = "gemini-3.8-flash"
# Chosen by live testing on Groq's free tier: qwen answered accurately with clean tool calls,
# gpt-oss-120b repeatedly failed to emit parseable tool calls, gpt-oss-20b invented a class name.
DEFAULT_GROQ_MODEL = "qwen/qwen3.8-27b"  # override with --model or GROQ_MODEL
TOOL_USE_FAILED_RETRIES = 3
# 400 codes meaning "the model's output was malformed", which a fresh sample usually fixes.
RETRYABLE_GENERATION_ERRORS = {"tool_use_failed", "output_parse_failed"}

# Groq's free tier allows ~8000 tokens per minute (input + output, per model). Keep each
# request well under that so a few investigation steps fit in the budget.
MAX_INPUT_TOKENS = 5000
MAX_OUTPUT_TOKENS = 900  # Groq free tier: ~1000 output tokens per minute per model
CHARS_PER_TOKEN = 3  # conservative: code and hashes tokenize worse than prose
KEEP_OLD_TOOL_CHARS = 300
TRIM_NOTE = "\n...[trimmed to save tokens; call the tool again if you need this]"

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
    tool_names: dict[str, str] = {}  # tool_call id -> function name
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
                    tool_names[_get(block, "id")] = _get(block, "name")
                    call = {
                        "id": _get(block, "id"),
                        "type": "function",
                        "function": {
                            "name": _get(block, "name"),
                            "arguments": json.dumps(_get(block, "input") or {}),
                        },
                    }
                    if _get(block, "extra_content"):  # e.g. Gemini's thought signature: send back unchanged
                        call["extra_content"] = _get(block, "extra_content")
                    calls.append(call)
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
                    msg = {
                        "role": "tool",
                        "tool_call_id": _get(block, "tool_use_id"),
                        "content": _text_of_result(_get(block, "content", "")),
                    }
                    if _get(block, "tool_use_id") in tool_names:
                        msg["name"] = tool_names[_get(block, "tool_use_id")]
                    tool_messages.append(msg)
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


def estimate_tokens(obj: Any) -> int:
    return len(json.dumps(obj, ensure_ascii=False)) // CHARS_PER_TOKEN + 1


def compact_messages(messages: list[dict], tools: list[dict], max_tokens: int) -> list[dict]:
    """Shrink tool outputs (oldest first) until the request fits the token budget.

    Works in place on the translated messages only; the agent's own history is untouched,
    and the verifier already recorded the evidence from the full outputs.
    """
    fixed = estimate_tokens(tools)

    def total() -> int:
        return fixed + estimate_tokens(messages)

    tool_messages = [m for m in messages if m["role"] == "tool"]
    for m in tool_messages:  # oldest first
        if total() <= max_tokens:
            return messages
        if len(m["content"]) > KEEP_OLD_TOOL_CHARS + len(TRIM_NOTE):
            m["content"] = m["content"][:KEEP_OLD_TOOL_CHARS] + TRIM_NOTE

    over_chars = (total() - max_tokens) * CHARS_PER_TOKEN
    for m in reversed(tool_messages):  # still too big: cut the newest outputs, keeping a stub
        if over_chars <= 0:
            break
        keep = max(KEEP_OLD_TOOL_CHARS, len(m["content"]) - over_chars - len(TRIM_NOTE))
        if keep < len(m["content"]):
            over_chars -= len(m["content"]) - keep - len(TRIM_NOTE)
            m["content"] = m["content"][:keep] + TRIM_NOTE
    return messages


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
        block = Block(
            type="tool_use",
            id=call.get("id") or f"call_{uuid.uuid4().hex[:12]}",
            name=function.get("name", ""),
            input=args,
        )
        if call.get("extra_content"):
            block["extra_content"] = call["extra_content"]  # must be echoed back on the next request
        blocks.append(block)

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
        max_retries: int = 4,
        max_input_tokens: int | None = MAX_INPUT_TOKENS,
        max_output_tokens: int = MAX_OUTPUT_TOKENS,
        reasoning_effort: str = "low",
        max_tokens_key: str = "max_completion_tokens",
    ):
        if not api_key:
            raise ApiError(401, "authentication_error", "No API key for this provider.")
        self.max_input_tokens = max_input_tokens
        self.max_output_tokens = max_output_tokens
        self.reasoning_effort = reasoning_effort
        self.max_tokens_key = max_tokens_key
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

    @classmethod
    def for_gemini(cls) -> "OpenAICompatClient":
        from .http_client import gemini_key

        key = gemini_key()
        if not key:
            raise ApiError(
                401,
                "authentication_error",
                "No Gemini API key. Create a free key at aistudio.google.com/apikey and set GEMINI_API_KEY.",
            )
        # Gemini's free tier allows ~250k tokens/minute (vs Groq's 8k), so no aggressive trimming.
        return cls(
            key, GEMINI_URL, os.environ.get("GEMINI_MODEL") or DEFAULT_GEMINI_MODEL,
            max_input_tokens=None, max_output_tokens=8192, max_tokens_key="max_tokens",
        )

    def create_message(self, **params: Any) -> Response:
        """Accepts Anthropic-style params; Claude-only ones (thinking, output_config) are ignored."""
        tools = to_openai_tools(params["tools"]) if params.get("tools") else []
        messages = to_openai_messages(params.get("system"), params["messages"])
        if self.max_input_tokens:
            messages = compact_messages(messages, tools, self.max_input_tokens)
        body: dict = {
            "model": params["model"],
            "messages": messages,
            self.max_tokens_key: min(params.get("max_tokens", 4096), self.max_output_tokens),
        }
        if tools:
            body["tools"] = tools
            body["tool_choice"] = "auto"
        if params["model"].startswith("openai/gpt-oss"):
            body["reasoning_effort"] = self.reasoning_effort  # reasoning tokens count against the limit
        headers = {"content-type": "application/json", "authorization": f"Bearer {self.api_key}"}

        for attempt in range(TOOL_USE_FAILED_RETRIES + 1):
            try:
                data = post_json(self.url, headers, body, self.timeout, self.max_retries, max_delay=60.0)
                return from_openai_response(data)
            except ApiError as exc:
                # Open models sometimes emit a malformed tool call; a fresh sample usually works.
                if exc.status == 400 and exc.code in RETRYABLE_GENERATION_ERRORS and attempt < TOOL_USE_FAILED_RETRIES:
                    continue
                raise
        raise AssertionError("unreachable")
