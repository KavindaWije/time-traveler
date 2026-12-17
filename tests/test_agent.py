from types import SimpleNamespace as NS

from timetraveler.agent import Agent


def text(t):
    return NS(type="text", text=t)


def tool_use(id_, name, **inp):
    return NS(type="tool_use", id=id_, name=name, input=inp)


class FakeClient:
    """Plays back scripted responses and records every request."""

    def __init__(self, script):
        self.script = list(script)
        self.requests = []
        self.messages = self

    def create(self, **kwargs):
        self.requests.append({**kwargs, "messages": list(kwargs["messages"])})
        stop_reason, content = self.script.pop(0)
        return NS(stop_reason=stop_reason, content=content)


def test_investigates_then_answers_with_verified_citation(sample_repo):
    short = sample_repo.hashes[1][:8]
    client = FakeClient(
        [
            ("tool_use", [tool_use("t1", "git_log", path="client.py")]),
            ("end_turn", [text(f"Retry was added in {short}: the upstream API timed out.")]),
        ]
    )
    answer = Agent(sample_repo, client=client).ask("Why does fetch retry?")

    assert answer.verification.ok and answer.verification.verified_commits == [short]
    assert [name for name, _ in answer.tool_calls] == ["git_log"]
    # tool result was fed back to the model
    result = client.requests[1]["messages"][-1]["content"][0]
    assert result["type"] == "tool_result" and sample_repo.hashes[1] in result["content"]
    assert client.requests[0]["model"] == "claude-opus-5-5"


def test_fabricated_hash_triggers_one_repair_round(sample_repo):
    real = sample_repo.hashes[2][:8]
    client = FakeClient(
        [
            ("tool_use", [tool_use("t1", "git_log", path="client.py")]),
            ("end_turn", [text("It changed in abc1234.")]),  # invented
            ("end_turn", [text(f"It changed in {real}.")]),  # corrected
        ]
    )
    answer = Agent(sample_repo, client=client).ask("When did retries change?")

    assert answer.verification.ok
    assert "abc1234" not in answer.text and real in answer.text
    repair_prompt = client.requests[2]["messages"][-1]["content"]
    assert "abc1234" in repair_prompt and "does not exist" in repair_prompt


def test_invented_function_name_triggers_repair_with_specific_feedback(sample_repo):
    real = sample_repo.hashes[2][:8]
    client = FakeClient(
        [
            ("tool_use", [tool_use("t1", "git_log", path="client.py")]),
            ("end_turn", [text(f"In {real} the `retry_with_backoff()` helper was tuned.")]),
            ("end_turn", [text(f"In {real} the retry count was raised.")]),
        ]
    )
    answer = Agent(sample_repo, client=client).ask("What changed?")
    assert answer.verification.ok and "retry_with_backoff" not in answer.text
    repair_prompt = client.requests[2]["messages"][-1]["content"]
    assert "`retry_with_backoff()`" in repair_prompt and "no tool output" in repair_prompt


def test_still_unverified_after_repair_is_reported_not_hidden(sample_repo):
    client = FakeClient(
        [
            ("end_turn", [text("See abc1234.")]),
            ("end_turn", [text("Really, see abc1234.")]),
        ]
    )
    answer = Agent(sample_repo, client=client).ask("q")
    assert not answer.verification.ok and answer.verification.unknown_commits == ["abc1234"]


def test_tool_errors_go_back_to_the_model_instead_of_crashing(sample_repo):
    client = FakeClient(
        [
            ("tool_use", [tool_use("t1", "read_file", path="../../etc/passwd")]),
            ("end_turn", [text("I could not read that file.")]),
        ]
    )
    answer = Agent(sample_repo, client=client).ask("read it")
    result = client.requests[1]["messages"][-1]["content"][0]
    assert result["is_error"] is True
    assert result["content"].startswith("Error:") and "'..'" in result["content"]
    assert answer.text == "I could not read that file."


def test_refusal_is_returned_not_retried(sample_repo):
    client = FakeClient([("refusal", [])])
    answer = Agent(sample_repo, client=client).ask("q")
    assert answer.stop_reason == "refusal" and "declined" in answer.text


def test_iteration_cap_stops_runaway_loops(sample_repo):
    script = [("tool_use", [tool_use(f"t{i}", "list_files")]) for i in range(10)]
    answer = Agent(sample_repo, client=FakeClient(script), max_iterations=3).ask("q")
    assert answer.iterations == 3 and "Stopped after 3 steps" in answer.text


def test_follow_up_questions_keep_conversation_context(sample_repo):
    client = FakeClient([("end_turn", [text("one")]), ("end_turn", [text("two")])])
    agent = Agent(sample_repo, client=client)
    agent.ask("first")
    agent.ask("second")
    roles = [m["role"] for m in client.requests[1]["messages"]]
    assert roles == ["user", "assistant", "user"]
