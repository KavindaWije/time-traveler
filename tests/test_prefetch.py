from types import SimpleNamespace as NS

from timetraveler.agent import Agent
from timetraveler.prefetch import _stem, build_digest, keywords
from timetraveler.tools import ToolBox
from timetraveler.verifier import verify_answer


def test_keywords_prefer_identifiers_and_skip_filler_and_pasted_code():
    q = "Why does fetch_data retry the upstream request?\n\ndef other_function():\n    unrelated_name = 1"
    kws = keywords(q)
    assert kws[0] == "fetch_data" and "other_function" not in kws and "unrelated_name" not in kws
    assert "does" not in kws and "Why" not in kws


def test_stemming():
    assert _stem("refactored") == "refactor" and _stem("loading") == "load" and _stem("retry") == "retry"


def test_digest_finds_the_commit_that_explains_the_question(sample_repo):
    box = ToolBox(sample_repo)
    digest = build_digest(box, "Why does fetch retry? What timeout problem did upstream have?")
    assert sample_repo.hashes[1][:10] in digest and "times out randomly" in digest
    assert sample_repo.hashes[1] in box.seen_commits  # recorded as evidence for the verifier


def test_digest_reports_identifiers_no_commit_mentions(sample_repo):
    digest = build_digest(ToolBox(sample_repo), "Why was the RedisSessionInterface removed?")
    assert "No commit message mentions: RedisSessionInterface" in digest


def test_empty_digest_when_nothing_matches(sample_repo):
    assert build_digest(ToolBox(sample_repo), "Tell me about it") == ""


def test_hashes_named_by_the_user_come_first(sample_repo):
    box = ToolBox(sample_repo)
    digest = build_digest(box, f"What happened in {sample_repo.hashes[0][:8]}?")
    assert digest.splitlines()[1].startswith(f"- {sample_repo.hashes[0][:10]}")


def test_quotes_and_hashes_taken_from_the_digest_verify(sample_repo):
    box = ToolBox(sample_repo)
    build_digest(box, "Why does fetch retry upstream timeouts?")
    short = sample_repo.hashes[1][:8]
    answer = f'Added in {short}: "Retry fetch: upstream API times out randomly".'
    assert verify_answer(answer, sample_repo, box).ok


class Script:
    def __init__(self, replies):
        self.replies, self.requests, self.messages = list(replies), [], self

    def create(self, **kw):
        self.requests.append({**kw, "messages": list(kw["messages"])})
        stop, content = self.replies.pop(0)
        return NS(stop_reason=stop, content=content)


def text(t):
    return NS(type="text", text=t)


def test_agent_puts_the_digest_in_the_first_message_and_can_answer_in_one_request(sample_repo):
    short = sample_repo.hashes[1][:8]
    client = Script([("end_turn", [text(f"Because upstream timed out (see {short}).")])])
    answer = Agent(sample_repo, client=client).ask("Why does fetch retry upstream timeouts?")
    first = client.requests[0]["messages"][0]["content"]
    assert "Automatic keyword search" in first and short in first
    assert answer.iterations == 1 and answer.verification.ok


def test_prefetch_can_be_turned_off(sample_repo):
    client = Script([("end_turn", [text("ok")])])
    Agent(sample_repo, client=client, prefetch=False).ask("Why does fetch retry upstream timeouts?")
    assert client.requests[0]["messages"][0]["content"] == "Why does fetch retry upstream timeouts?"


def test_model_is_told_to_wrap_up_when_steps_run_low(sample_repo):
    call = NS(type="tool_use", id="t", name="list_files", input={})
    client = Script([("tool_use", [call])] * 4)
    Agent(sample_repo, client=client, max_iterations=4, prefetch=False).ask("q")
    last_user = client.requests[3]["messages"][-1]["content"]
    assert any(b.get("type") == "text" and "Step budget" in b["text"] for b in last_user)
    first_results = client.requests[1]["messages"][-1]["content"]
    assert not any(b.get("type") == "text" for b in first_results)  # not nagged early
