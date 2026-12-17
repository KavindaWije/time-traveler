from timetraveler.agent import Agent
from timetraveler.modes import choose_mode, locate_snippet, looks_like_code, split_question_and_code

from test_agent import FakeClient, text, tool_use

SNIPPET = """    for attempt in range(3):
        try:
            return http_get(url)
        except TimeoutError:
            continue"""


def test_plain_questions_are_not_code():
    assert not looks_like_code("Why does fetch retry?")
    assert not looks_like_code("Who wrote the retry logic\nand when?\nThanks")


def test_pasted_code_is_detected_with_or_without_fences():
    assert looks_like_code("explain this\n" + SNIPPET)
    assert looks_like_code("what is this?\n```\nx = 1\n```")


def test_mode_choice():
    assert choose_mode("Why does fetch retry?") == "investigate"
    assert choose_mode("explain this code\n" + SNIPPET) == "explain"
    assert choose_mode(SNIPPET) == "explain"  # bare paste
    assert choose_mode("Why was this written this way?\n" + SNIPPET) == "investigate"
    assert choose_mode("When was this added?\n```\nx = 1\ny = 2\n```") == "investigate"
    assert choose_mode("Why does fetch retry?", "explain") == "explain"  # explicit choice wins
    assert choose_mode("explain\n" + SNIPPET, "investigate") == "investigate"


def test_history_word_inside_the_code_does_not_force_investigation():
    code = "def changed_files(since):\n    return [f for f in files if f.mtime > since]\n    # who knows"
    assert choose_mode("what does this do?\n" + code) == "explain"


def test_split_question_and_code():
    words, code = split_question_and_code("Can you explain this?\n" + SNIPPET)
    assert words == "Can you explain this?" and "range(3)" in code and "TimeoutError" in code
    words, code = split_question_and_code("why?\n```py\nx = 1\n```\nthanks")
    assert "why?" in words and "thanks" in words and code.strip() == "x = 1"


def test_locate_snippet_finds_the_file_without_an_llm(sample_repo):
    assert locate_snippet(sample_repo, SNIPPET) == "client.py:3"
    assert locate_snippet(sample_repo, "nothing_like_this_exists_anywhere()") is None


def test_explain_mode_is_one_call_without_tools(sample_repo):
    client = FakeClient([("end_turn", [text("It calls `http_get` up to three times, skipping timeouts.")])])
    answer = Agent(sample_repo, client=client).ask("explain this\n" + SNIPPET)

    assert answer.mode == "explain" and answer.location == "client.py:3"
    assert len(client.requests) == 1 and answer.tool_calls == []
    req = client.requests[0]
    assert "tools" not in req and req["max_tokens"] <= 1200
    assert "client.py:3" in req["messages"][0]["content"]
    assert answer.verification.ok  # `http_get` appears in the pasted code


def test_follow_up_why_investigates_with_the_pasted_code_in_context(sample_repo):
    short = sample_repo.hashes[2][:8]
    client = FakeClient(
        [
            ("end_turn", [text("It retries on timeouts.")]),
            ("tool_use", [tool_use("t1", "git_log", path="client.py")]),
            ("end_turn", [text(f"Raised to 3 retries in {short} after an outage.")]),
        ]
    )
    agent = Agent(sample_repo, client=client)
    agent.ask("explain\n" + SNIPPET)
    answer = agent.ask("Why was it written this way?")

    assert answer.mode == "investigate" and answer.verification.ok
    first_followup = client.requests[1]["messages"]
    assert "range(3)" in first_followup[0]["content"]  # the paste is still in the conversation
    assert first_followup[1] == {"role": "assistant", "content": "It retries on timeouts."}
    assert "tools" in client.requests[1]
