import json

import pytest

from timetraveler.agent import Agent
from timetraveler.http_client import ApiError, Block, make_client, resolve_provider
from timetraveler.openai_compat import (
    DEFAULT_GROQ_MODEL,
    OpenAICompatClient,
    from_openai_response,
    to_openai_messages,
    to_openai_tools,
)
from timetraveler.tools import TOOL_DEFINITIONS


def completion(message, finish="stop"):
    return {"id": "x", "choices": [{"message": message, "finish_reason": finish}], "usage": {"total_tokens": 9}}


def call(id_, name, args):
    return {"id": id_, "type": "function", "function": {"name": name, "arguments": json.dumps(args)}}


# ---------------------------------------------------------------- translation
def test_messages_are_translated_including_tool_round_trip():
    messages = [
        {"role": "user", "content": "why?"},
        {
            "role": "assistant",
            "content": [
                Block(type="thinking", thinking="", signature="s"),  # Claude-only: dropped
                Block(type="text", text="Let me look."),
                Block(type="tool_use", id="c1", name="git_log", input={"path": "a.py"}),
            ],
        },
        {"role": "user", "content": [{"type": "tool_result", "tool_use_id": "c1", "content": "abc"}]},
    ]
    out = to_openai_messages("SYS", messages)
    assert out[0] == {"role": "system", "content": "SYS"}
    assert out[1] == {"role": "user", "content": "why?"}
    assistant = out[2]
    assert assistant["content"] == "Let me look."
    assert assistant["tool_calls"] == [call("c1", "git_log", {"path": "a.py"})]
    assert out[3] == {"role": "tool", "tool_call_id": "c1", "content": "abc"}


def test_assistant_message_with_only_tool_call_has_null_content():
    out = to_openai_messages(None, [{"role": "assistant", "content": [Block(type="tool_use", id="c", name="n", input={})]}])
    assert out[0]["content"] is None and out[0]["tool_calls"][0]["id"] == "c"


def test_tools_are_translated_for_every_definition():
    tools = to_openai_tools(TOOL_DEFINITIONS)
    assert len(tools) == len(TOOL_DEFINITIONS)
    first = tools[0]
    assert first["type"] == "function" and first["function"]["parameters"]["type"] == "object"


def test_tool_call_response_maps_to_tool_use_block():
    resp = from_openai_response(completion({"content": None, "tool_calls": [call("c1", "git_log", {"path": "a.py"})]}, "tool_calls"))
    assert resp.stop_reason == "tool_use"
    block = resp.content[0]
    assert block.type == "tool_use" and block.id == "c1" and block.name == "git_log" and block.input == {"path": "a.py"}


@pytest.mark.parametrize(
    "finish,expected", [("stop", "end_turn"), ("length", "max_tokens"), ("content_filter", "refusal")]
)
def test_finish_reasons(finish, expected):
    resp = from_openai_response(completion({"content": "hello"}, finish))
    assert resp.stop_reason == expected and resp.content[0].text == "hello"


def test_malformed_tool_arguments_do_not_crash():
    bad = {"id": "c", "type": "function", "function": {"name": "git_log", "arguments": "{not json"}}
    resp = from_openai_response(completion({"content": None, "tool_calls": [bad]}, "tool_calls"))
    assert "_raw_arguments" in resp.content[0].input


# ----------------------------------------------------------------- client http
def test_request_shape_auth_and_ignored_claude_params(server):
    s = server([(200, completion({"content": "ok"}))])
    client = OpenAICompatClient("gsk_test", url=s.url, default_model="m1")
    resp = client.messages.create(
        model="m1",
        max_tokens=123,
        system="SYS",
        tools=TOOL_DEFINITIONS,
        thinking={"type": "adaptive"},  # Claude-only, must not be forwarded
        output_config={"effort": "high"},
        messages=[{"role": "user", "content": "hi"}],
    )
    headers, body = s.requests[0]
    assert {k.lower(): v for k, v in headers.items()}["authorization"] == "Bearer gsk_test"
    assert body["max_completion_tokens"] == 123 and body["tool_choice"] == "auto"
    assert "thinking" not in body and "output_config" not in body
    assert resp.content[0].text == "ok"


def test_retries_malformed_tool_call_then_succeeds(server):
    err = {"error": {"message": "Failed to call a function", "type": "invalid_request_error", "code": "tool_use_failed"}}
    s = server([(400, err), (200, completion({"content": "fine"}))])
    resp = OpenAICompatClient("k", url=s.url).messages.create(model="m", messages=[{"role": "user", "content": "x"}])
    assert resp.content[0].text == "fine" and len(s.requests) == 2


def test_other_400_is_raised_not_retried(server):
    s = server([(400, {"error": {"message": "model not found", "type": "invalid_request_error"}})])
    with pytest.raises(ApiError, match="model not found"):
        OpenAICompatClient("k", url=s.url).messages.create(model="m", messages=[{"role": "user", "content": "x"}])
    assert len(s.requests) == 1


def test_rate_limit_is_retried(server, monkeypatch):
    monkeypatch.setattr("timetraveler.http_client.time.sleep", lambda s: None)
    s = server([(429, {"error": {"message": "slow down", "type": "tokens"}}), (200, completion({"content": "ok"}))])
    resp = OpenAICompatClient("k", url=s.url).messages.create(model="m", messages=[{"role": "user", "content": "x"}])
    assert resp.content[0].text == "ok" and len(s.requests) == 2


# ------------------------------------------------------------ provider choice
def test_provider_selection(monkeypatch):
    monkeypatch.delenv("TT_PROVIDER", raising=False)
    monkeypatch.delenv("GROQ_API_KEY", raising=False)
    assert resolve_provider() == "anthropic"
    monkeypatch.setenv("GROQ_API_KEY", "gsk")
    assert resolve_provider() == "groq"
    assert resolve_provider("anthropic") == "anthropic"
    with pytest.raises(ValueError):
        resolve_provider("nope")


def test_groq_client_defaults_and_missing_key(monkeypatch):
    monkeypatch.setenv("GROQ_API_KEY", "gsk")
    monkeypatch.delenv("GROQ_MODEL", raising=False)
    assert make_client("groq").default_model == DEFAULT_GROQ_MODEL
    monkeypatch.setenv("GROQ_MODEL", "other-model")
    assert make_client("groq").default_model == "other-model"
    monkeypatch.delenv("GROQ_API_KEY")
    with pytest.raises(ApiError, match="console.groq.com"):
        make_client("groq")


# ----------------------------------------------------------------- end to end
def test_agent_end_to_end_through_groq_format(server, sample_repo):
    short = sample_repo.hashes[1][:8]
    s = server(
        [
            (200, completion({"content": None, "tool_calls": [call("c1", "git_log", {"path": "client.py"})]}, "tool_calls")),
            (200, completion({"content": f"Retry added in {short} because the API timed out."})),
        ]
    )
    client = OpenAICompatClient("k", url=s.url, default_model="llama-test")
    answer = Agent(sample_repo, client=client).ask("Why does fetch retry?")

    assert answer.verification.ok and answer.verification.verified_commits == [short]
    first, second = s.requests[0][1], s.requests[1][1]
    assert first["model"] == "llama-test"  # picked up from the client's default
    roles = [m["role"] for m in second["messages"]]
    assert roles == ["system", "user", "assistant", "tool"]
    assert sample_repo.hashes[1] in second["messages"][3]["content"]
