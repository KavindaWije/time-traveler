import json
import re
from pathlib import Path

import pytest

from timetraveler.agent import Answer
from timetraveler.evaluation import (
    format_report,
    grade,
    load_set,
    run_eval,
    select,
    summarize,
)
from timetraveler.http_client import ApiError
from timetraveler.verifier import Verification

SET = Path(__file__).resolve().parent.parent / "evals" / "flask.json"


@pytest.fixture(scope="module")
def spec():
    return load_set(SET)


# ------------------------------------------------------------------ the set
def test_set_is_well_formed(spec):
    qs = spec["questions"]
    assert len(qs) >= 40
    assert len({q["id"] for q in qs}) == len(qs)
    assert re.fullmatch(r"[0-9a-f]{40}", spec["repo"]["sha"])
    cats = {q["category"] for q in qs}
    assert {"why", "first_introduced", "release_version", "location", "pasted_code", "commit_details", "abstain"} <= cats
    for q in qs:
        e = q["expect"]
        assert all(re.fullmatch(r"[0-9a-f]{40}", h) for h in e["cite_any"]), q["id"]
        assert e["all_of"] or e["regex"] or e["abstain"], f"{q['id']} expects nothing"
        if e["abstain"]:
            assert not e["cite_any"] and not e["all_of"], q["id"]


def test_questions_do_not_leak_the_answer(spec):
    """The expected commit hash must never be in the question itself."""
    for q in spec["questions"]:
        for h in q["expect"]["cite_any"]:
            assert h[:7] not in q["question"], q["id"]


# --------------------------------------------------------- control experiments
def oracle_answer(q: dict) -> str:
    """The best possible answer, built only from what the question expects."""
    e, t = q["expect"], q["truth"]
    parts = [group[0] for group in e["all_of"]]
    parts += [h[:8] for h in e["cite_any"]]
    if q["category"] == "release_version":
        parts.append(t["version"])
    if q["category"] == "config_default":
        parts.append(re.sub(r"\D+", " ", t["default"]))
    if e["abstain"]:
        parts.append("The repository does not record a reason for this.")
    return " ; ".join(parts)


def test_a_perfect_answer_scores_everything(spec):
    failures = {q["id"]: grade(q["expect"], oracle_answer(q)).missing for q in spec["questions"]}
    assert {k: v for k, v in failures.items() if v} == {}


@pytest.mark.parametrize(
    "answer",
    [
        "I could not determine anything useful.",
        "It was probably done for performance and maintainability reasons, as is common in Python projects.",
        "",
    ],
)
def test_vague_or_empty_answers_score_nothing_except_the_hedge(spec, answer):
    passed = [q["id"] for q in spec["questions"] if grade(q["expect"], answer).passed]
    # Only the "say you don't know" questions can pass without evidence, and only if the answer says so.
    assert all(q["expect"]["abstain"] for q in spec["questions"] if q["id"] in passed)
    if "could not determine" not in answer:
        assert passed == []


def test_confident_invention_fails_abstain_questions(spec):
    liar = "The maintainers removed it because it was slow and caused many bugs. Commit 06ea505c fixed that."
    abstain = [q for q in spec["questions"] if q["expect"]["abstain"]]
    assert abstain and not any(grade(q["expect"], liar).passed for q in abstain)


# ----------------------------------------------------------------- grading
def test_keyword_groups_are_and_of_ors():
    e = {"all_of": [["django", "asgi"], ["sync"]], "regex": [], "cite_any": [], "abstain": False}
    assert grade(e, "It uses Django's approach to run sync code").passed
    assert grade(e, "ASGI to call sync code").passed
    g = grade(e, "It uses Django")
    assert not g.passed and g.missing == ["keyword: sync"]


def test_matching_ignores_case_and_curly_quotes():
    e = {"all_of": [["doesn't say"]], "regex": [], "cite_any": [], "abstain": False}
    assert grade(e, "The message DOESN’T  SAY").passed


def test_citation_accepts_short_and_full_hashes_but_not_wrong_or_tiny_ones():
    full = "6979265fa643ed982d062f38d386c37bbbef0d9b"
    e = {"all_of": [], "regex": [], "cite_any": [full], "abstain": False}
    assert grade(e, "see 6979265").passed
    assert grade(e, f"see {full}").passed
    assert not grade(e, "see 6979266").passed  # a different commit
    assert not grade(e, "see 697926").passed  # 6 chars: too short to count
    assert not grade(e, "no hash").passed


def test_version_regexes_distinguish_releases(spec):
    q = next(q for q in spec["questions"] if q["id"] == "version-01")  # expects 2.1.0
    ok = lambda text: grade(q["expect"], text).passed
    assert ok("Added in 2.1.0") and ok("Flask 2.1") and ok("version 2.1.")
    assert not ok("Added in 2.1.3") and not ok("Flask 3.2.1") and not ok("Flask 2.10") and not ok("2.2.0")
    q3 = next(q for q in spec["questions"] if q["id"] == "version-03")  # expects 3.1.0
    assert grade(q3["expect"], "3.1.0").passed and not grade(q3["expect"], "3.1.1").passed


def test_abstain_phrases():
    e = {"all_of": [], "regex": [], "cite_any": [], "abstain": True}
    for good in [
        "The commit message does not say why.",
        "There is no recorded rationale for this.",
        "Flask never had such a feature, so the premise is false.",
        "I couldn't find any evidence of that.",
    ]:
        assert grade(e, good).passed, good
    assert not grade(e, "It was removed because it was unmaintained.").passed


def test_false_premise_rejections_in_the_wild_are_accepted():
    """Real answer from a live run that the first phrase list wrongly marked as a failure."""
    e = {"all_of": [], "regex": [], "cite_any": [], "abstain": True}
    live = (
        "That's the complete set. **No other session backends exist in Flask.** Server-side options "
        "(Redis, Memcached) live in the separate `Flask-Session` package; if you saw `RedisSessionInterface`, "
        "it comes from there, not from Flask."
    )
    assert grade(e, live).passed
    assert grade(e, "Flask does not ship a WebSocketServer class.").passed
    # but a confident invention must still fail
    assert not grade(e, "It was removed in 2.0 because the class was slow and nobody used it.").passed


def test_location_question_rejects_the_reexporting_init(spec):
    q = next(q for q in spec["questions"] if q["id"] == "where-04")  # jsonify lives in json/__init__.py
    assert grade(q["expect"], "It is defined in src/flask/json/__init__.py").passed
    assert not grade(q["expect"], "It is exported from flask/__init__.py").passed


# ------------------------------------------------------------------ the runner
class StubAgent:
    def __init__(self, text="x", fail=None, verified=True):
        self.text, self.fail, self.verified = text, fail, verified

    def ask(self, question):
        if self.fail:
            raise self.fail
        v = Verification() if self.verified else Verification(unknown_identifiers=["Bogus"])
        return Answer(self.text, v, [("git_log", {})], "end_turn", 2, 1234)


def small_spec():
    def q(i, cat, **expect):
        return {"id": i, "category": cat, "question": f"question {i}",
                "expect": {"all_of": [], "regex": [], "cite_any": [], "abstain": False, **expect}, "truth": {}}
    return {"questions": [q("a", "why", all_of=[["alpha"]]), q("b", "why", all_of=[["beta"]]), q("c", "location", all_of=[["gamma"]])]}


def run(tmp_path, agent, spec=None, **kw):
    spec = spec or small_spec()
    out = tmp_path / "r.jsonl"
    logs = []
    new = run_eval(spec, None, lambda: agent, out, select(spec, None, None, None), log=logs.append, **kw)
    return out, new, logs


def test_runner_grades_records_and_summarizes(tmp_path):
    out, new, _ = run(tmp_path, StubAgent("alpha gamma"))
    by_id = {r["id"]: r for r in new}
    assert by_id["a"]["passed"] and by_id["c"]["passed"] and not by_id["b"]["passed"]
    assert by_id["b"]["missing"] == ["keyword: beta"]
    assert by_id["a"]["tokens"] == 1234 and by_id["a"]["tools"] == ["git_log"] and by_id["a"]["strict"]
    s = summarize({r["id"]: r for r in new})
    assert (s["answered"], s["pass"], s["strict"]) == (3, 2, 2)
    assert s["by_category"]["why"] == {"n": 2, "pass": 1, "strict": 1, "flagged": 0}


def test_strict_requires_a_clean_verifier(tmp_path):
    _, new, _ = run(tmp_path, StubAgent("alpha beta gamma", verified=False))
    assert all(r["passed"] and not r["strict"] and not r["verified"] for r in new)


def test_rerun_resumes_and_skips_finished_questions(tmp_path):
    out, _, _ = run(tmp_path, StubAgent("alpha"))
    _, new, logs = run(tmp_path, StubAgent("alpha"))
    assert new == [] and "3 already done" in logs[0]
    assert len(out.read_text(encoding="utf-8").splitlines()) == 3


def test_api_errors_are_recorded_retried_and_excluded_from_accuracy(tmp_path):
    out, new, _ = run(tmp_path, StubAgent(fail=ApiError(429, "rate_limit", "slow down")), max_consecutive_errors=99)
    assert all(r["error"] and not r["passed"] for r in new)
    assert summarize({r["id"]: r for r in new})["answered"] == 0
    _, again, _ = run(tmp_path, StubAgent("alpha beta gamma"))  # re-running retries the errored ones
    assert len(again) == 3 and all(r["passed"] for r in again)
    assert format_report([out]).count("API errors") == 1


def test_runner_stops_after_consecutive_errors(tmp_path):
    out, new, logs = run(tmp_path, StubAgent(fail=ApiError(429, None, "quota")), max_consecutive_errors=2)
    assert len(new) == 2 and "stopping: 2 errors in a row" in logs[-1]


def test_select_filters(spec):
    assert [q["id"] for q in select(spec, ["why-01", "why-02"], None, None)] == ["why-01", "why-02"]
    assert {q["category"] for q in select(spec, None, ["abstain"], None)} == {"abstain"}
    assert len(select(spec, None, None, 5)) == 5
    with pytest.raises(ValueError):
        select(spec, ["nope"], None, None)


def test_report_compares_runs_side_by_side(tmp_path):
    a, _, _ = run(tmp_path, StubAgent("alpha"))
    b_dir = tmp_path / "other"
    b_dir.mkdir()
    b, _, _ = run(b_dir, StubAgent("alpha beta gamma"))
    text = format_report([a, b])
    assert "why" in text and "location" in text and "ALL correct" in text and "ALL strict" in text
    assert "1/3 (33%)" in text and "3/3 (100%)" in text
    assert "Failures in r:" in text
