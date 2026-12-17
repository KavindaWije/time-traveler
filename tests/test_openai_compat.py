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
    assert out[3] == {"role": "tool", "tool_call_id": "c1", "content": "abc", "name": "git_log"}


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


def test_compaction_trims_old_tool_output_first_and_fits_budget():
    from timetraveler.openai_compat import KEEP_OLD_TOOL_CHARS, compact_messages, estimate_tokens

    big = "x" * 9000
    msgs = [
        {"role": "system", "content": "S"},
        {"role": "user", "content": "q"},
        {"role": "tool", "tool_call_id": "1", "content": "OLD" + big},
        {"role": "tool", "tool_call_id": "2", "content": "NEW" + "y" * 1000},
    ]
    out = compact_messages(msgs, [], 1500)
    assert out[2]["content"].startswith("OLD") and len(out[2]["content"]) < KEEP_OLD_TOOL_CHARS + 100
    assert out[3]["content"] == "NEW" + "y" * 1000  # newest output kept intact when old trimming suffices
    assert estimate_tokens(out) <= 1500


def test_compaction_trims_newest_output_only_as_a_last_resort():
    from timetraveler.openai_compat import compact_messages, estimate_tokens

    msgs = [{"role": "user", "content": "q"}, {"role": "tool", "tool_call_id": "1", "content": "z" * 30000}]
    out = compact_messages(msgs, [], 2000)
    assert estimate_tokens(out) <= 2000 and out[1]["content"].startswith("zzz")


def test_request_is_capped_and_gpt_oss_gets_low_reasoning(server):
    s = server([(200, completion({"content": "ok"}))])
    OpenAICompatClient("k", url=s.url).messages.create(
        model="openai/gpt-oss-120b", max_tokens=16000, messages=[{"role": "user", "content": "x"}]
    )
    body = s.requests[0][1]
    assert body["max_completion_tokens"] == 900 and body["reasoning_effort"] == "low"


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
    lowered = {k.lower(): v for k, v in headers.items()}
    assert lowered["authorization"] == "Bearer gsk_test"
    assert lowered["user-agent"] == "time-traveler/0.1"  # urllib's default UA is blocked by Cloudflare
    assert body["max_completion_tokens"] == 123 and body["tool_choice"] == "auto"
    assert "thinking" not in body and "output_config" not in body
    assert resp.content[0].text == "ok"


def test_retries_malformed_tool_call_then_succeeds(server):
    err = {"error": {"message": "Failed to call a function", "type": "invalid_request_error", "code": "tool_use_failed"}}
    s = server([(400, err), (200, completion({"content": "fine"}))])
    resp = OpenAICompatClient("k", url=s.url).messages.create(model="m", messages=[{"role": "user", "content": "x"}])
    assert resp.content[0].text == "fine" and len(s.requests) == 2


def test_retries_output_parse_failed_then_succeeds(server):
    err = {"error": {"message": "Parsing failed", "type": "invalid_request_error", "code": "output_parse_failed"}}
    s = server([(400, err), (400, err), (200, completion({"content": "fine"}))])
    resp = OpenAICompatClient("k", url=s.url).messages.create(model="m", messages=[{"role": "user", "content": "x"}])
    assert resp.content[0].text == "fine" and len(s.requests) == 3


def test_gives_up_after_bounded_retries(server):
    err = {"error": {"message": "Parsing failed", "type": "invalid_request_error", "code": "output_parse_failed"}}
    s = server([(400, err)] * 4)
    with pytest.raises(ApiError) as info:
        OpenAICompatClient("k", url=s.url).messages.create(model="m", messages=[{"role": "user", "content": "x"}])
    assert info.value.code == "output_parse_failed" and len(s.requests) == 4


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
    for var in ("TT_PROVIDER", "GEMINI_API_KEY", "GOOGLE_API_KEY"):
        monkeypatch.delenv(var, raising=False)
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


# ------------------------------------------------------------------- gemini
def test_provider_selection_prefers_groq_then_gemini(monkeypatch):
    for var in ("TT_PROVIDER", "GROQ_API_KEY", "GEMINI_API_KEY", "GOOGLE_API_KEY"):
        monkeypatch.delenv(var, raising=False)
    assert resolve_provider() == "anthropic"
    monkeypatch.setenv("GOOGLE_API_KEY", "k")  # either variable name works
    assert resolve_provider() == "gemini"
    monkeypatch.setenv("GROQ_API_KEY", "g")
    assert resolve_provider() == "groq"
    assert resolve_provider("gemini") == "gemini"  # explicit choice always wins


def test_gemini_client_settings_and_missing_key(monkeypatch):
    monkeypatch.delenv("GEMINI_MODEL", raising=False)
    monkeypatch.delenv("GOOGLE_API_KEY", raising=False)
    monkeypatch.setenv("GEMINI_API_KEY", "k")
    c = make_client("gemini")
    assert c.default_model == "gemini-3.8-flash" and c.max_input_tokens is None and c.max_tokens_key == "max_tokens"
    assert "generativelanguage.googleapis.com" in c.url
    monkeypatch.setenv("GEMINI_MODEL", "my-model")
    assert make_client("gemini").default_model == "my-model"
    monkeypatch.delenv("GEMINI_API_KEY")
    with pytest.raises(ApiError, match="aistudio.google.com"):
        make_client("gemini")


def test_gemini_request_uses_max_tokens_and_does_not_trim_history(server):
    s = server([(200, completion({"content": "ok"}))])
    client = OpenAICompatClient("k", url=s.url, max_input_tokens=None, max_output_tokens=8192, max_tokens_key="max_tokens")
    big = "y" * 60000
    client.messages.create(
        model="gemini-x", max_tokens=16000,
        messages=[{"role": "user", "content": "q"}, {"role": "assistant", "content": [Block(type="tool_use", id="1", name="n", input={})]},
                  {"role": "user", "content": [{"type": "tool_result", "tool_use_id": "1", "content": big}]}],
    )
    body = s.requests[0][1]
    assert body["max_tokens"] == 8192 and "max_completion_tokens" not in body
    assert body["messages"][-1]["content"] == big  # nothing trimmed when there is plenty of quota


def test_tool_results_carry_the_tool_name():
    msgs = [
        {"role": "assistant", "content": [Block(type="tool_use", id="c1", name="git_log", input={})]},
        {"role": "user", "content": [{"type": "tool_result", "tool_use_id": "c1", "content": "x"}]},
    ]
    assert to_openai_messages(None, msgs)[1] == {"role": "tool", "tool_call_id": "c1", "content": "x", "name": "git_log"}


def test_provider_extras_on_tool_calls_round_trip_unchanged():
    """Gemini attaches a 'thought signature' to a tool call and requires it back on the next turn."""
    extra = {"google": {"thought_signature": "abc123"}}
    reply = completion({"content": None, "tool_calls": [{**call("c1", "git_log", {}), "extra_content": extra}]}, "tool_calls")
    block = from_openai_response(reply).content[0]
    assert block["extra_content"] == extra
    sent = to_openai_messages(None, [{"role": "assistant", "content": [block]}])
    assert sent[0]["tool_calls"][0]["extra_content"] == extra
    plain = from_openai_response(completion({"content": None, "tool_calls": [call("c2", "git_log", {})]}, "tool_calls")).content[0]
    assert "extra_content" not in plain  # providers that send nothing get nothing back (Groq)


def test_rate_limit_without_retry_after_waits_patiently(server, monkeypatch):
    waits = []
    monkeypatch.setattr("timetraveler.http_client.time.sleep", waits.append)
    s = server([(429, {"error": {"message": "quota", "type": "x"}}), (429, {"error": {"message": "quota"}}), (200, completion({"content": "ok"}))])
    OpenAICompatClient("k", url=s.url).messages.create(model="m", messages=[{"role": "user", "content": "x"}])
    assert waits == [10.0, 20.0]  # the per-minute quota resets on the minute


def test_list_models_filters_non_chat_models(monkeypatch):
    from timetraveler import llm_models

    monkeypatch.setenv("GEMINI_API_KEY", "k")
    monkeypatch.setattr(
        llm_models, "get_json",
        lambda url, headers: {"data": [{"id": "models/gemini-3.8-flash"}, {"id": "models/text-embedding-9"}, {"id": "models/gemini-imagen-2"}, {"id": "models/gemini-3.8-pro"}]},
    )
    assert llm_models.list_models("gemini") == ["gemini-3.8-flash", "gemini-3.8-pro"]
    assert len(llm_models.list_models("gemini", show_all=True)) == 4
