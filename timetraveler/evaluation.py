"""Evaluation harness: run a question set against the agent and score it.

Grading is deterministic (no LLM judge), so results are reproducible and free to re-score:

* every keyword group in ``all_of`` must have at least one alternative in the answer,
* every regex in ``regex`` must match,
* if ``cite_any`` is given the answer must cite (>=7 chars) one of those commits, which proves
  the model used the repository instead of answering from what it remembers of the project,
* if ``abstain`` is set the answer must say the repository does not record a reason, or that the
  premise is false, instead of inventing one.

``strict`` additionally requires the citation verifier to have no complaints.

Usage:
    python -m timetraveler.evaluation check  --set evals/flask.json
    python -m timetraveler.evaluation run    --set evals/flask.json --out evals/results/qwen.jsonl --limit 5
    python -m timetraveler.evaluation report evals/results/qwen.jsonl [more.jsonl ...]
"""

from __future__ import annotations

import argparse
import json
import re
import subprocess
import sys
import time
from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Callable, Iterable

from .agent import Agent
from .gitrepo import GitError, Repo
from .http_client import ApiError, make_client, resolve_provider

# Phrases that mean "the repository does not say" or "that never happened".
ABSTAIN_PHRASES = [
    "not recorded", "no recorded", "isn't recorded", "is not recorded", "wasn't recorded",
    "not stated", "isn't stated", "no stated", "not explicitly", "no explicit",
    "doesn't say", "does not say", "doesn't state", "does not state", "doesn't explain", "does not explain",
    "doesn't give", "does not give", "doesn't provide", "does not provide", "doesn't mention", "does not mention",
    "does not record", "doesn't record", "did not record", "didn't record", "does not contain", "doesn't contain",
    "does not include", "doesn't include", "not explained", "isn't explained", "is not explained",
    "not specified", "isn't specified", "not given", "isn't given", "no justification", "no discussion",
    "was never", "has never", "have never", "there is no", "there's no", "there was no", "there are no",
    "no explanation", "no rationale", "no reason", "no reasoning", "no stated reason",
    "not documented", "isn't documented", "undocumented", "no documentation",
    "no evidence", "no record", "no trace", "no indication", "no information", "no mention", "not mentioned",
    "never existed", "did not exist", "didn't exist", "does not exist", "doesn't exist", "no such",
    "never had", "never included", "never contained", "never shipped", "never provided", "not present in",
    "couldn't find", "could not find", "can't find", "cannot find", "unable to find", "not found",
    "no commit", "no matching", "no matches", "not clear", "unclear", "cannot be determined", "can't be determined",
    "false premise", "incorrect premise", "premise is",
    "not part of flask", "isn't part of flask", "is not part of flask", "not from flask", "isn't from flask",
    "not built in", "not built-in", "isn't built in", "isn't built-in", "separate package", "third-party",
    "doesn't ship", "does not ship", "not shipped", "never part of",
]
# "No other session backends exist in Flask", "no such class is shipped", ...
ABSTAIN_REGEXES = [r"\bno (other|such|built-?in)\b[^.\n]{0,70}\b(exist|exists|ship|ships|shipped|included|provided|defined)\b"]


def _norm(text: str) -> str:
    text = text.replace("’", "'").replace("‘", "'").replace("“", '"').replace("”", '"')
    return re.sub(r"\s+", " ", text).lower()


# ------------------------------------------------------------------ grading
@dataclass
class Grade:
    passed: bool
    missing: list[str] = field(default_factory=list)


def grade(expect: dict, answer: str) -> Grade:
    text = _norm(answer)
    missing: list[str] = []
    for group in expect.get("all_of", []):
        if not any(_norm(alt) in text for alt in group):
            missing.append("keyword: " + " | ".join(group[:3]))
    for rx in expect.get("regex", []):
        if not re.search(rx, answer, re.I):
            missing.append(f"pattern: {rx}")
    cites = expect.get("cite_any", [])
    if cites:
        tokens = set(re.findall(r"\b[0-9a-f]{7,40}\b", answer.lower()))
        if not any(full.startswith(t) for full in cites for t in tokens):
            missing.append("citation: " + ", ".join(c[:8] for c in cites))
    if expect.get("abstain") and not (
        any(p in text for p in ABSTAIN_PHRASES) or any(re.search(rx, text) for rx in ABSTAIN_REGEXES)
    ):
        missing.append("abstain: did not say the repository lacks this / the premise is false")
    return Grade(not missing, missing)


# ---------------------------------------------------------------- spec / repo
def load_set(path: str | Path) -> dict:
    spec = json.loads(Path(path).read_text(encoding="utf-8"))
    ids = [q["id"] for q in spec["questions"]]
    if len(ids) != len(set(ids)):
        raise ValueError("duplicate question ids in " + str(path))
    return spec


def _git(repo_dir: Path, *args: str) -> subprocess.CompletedProcess:
    return subprocess.run(
        ["git", "-C", str(repo_dir), "--no-pager", *args], capture_output=True, text=True, encoding="utf-8", errors="replace"
    )


def prepare_repo(spec: dict, base: Path, max_output_chars: int | None = None) -> Repo:
    """Clone the evaluation repository if needed and pin it to the exact commit the answers assume."""
    info = spec["repo"]
    directory = base / info["dir"]
    if not directory.exists():
        directory.parent.mkdir(parents=True, exist_ok=True)
        print(f"cloning {info['url']} -> {directory}", file=sys.stderr)
        done = subprocess.run(["git", "clone", "--quiet", info["url"], str(directory)])
        if done.returncode != 0:
            raise GitError("clone failed")
    if _git(directory, "rev-parse", "HEAD").stdout.strip() != info["sha"]:
        done = _git(directory, "checkout", "--quiet", "--detach", info["sha"])
        if done.returncode != 0:
            raise GitError(f"cannot check out pinned commit {info['sha'][:10]}: {done.stderr.strip()}")
    kwargs = {"max_output_chars": max_output_chars} if max_output_chars else {}
    return Repo(directory, **kwargs)


def check_set(spec: dict, repo: Repo) -> list[str]:
    """Verify the question set is still consistent with the pinned repository."""
    problems: list[str] = []
    sha = spec["repo"]["sha"]
    for q in spec["questions"]:
        qid, expect = q["id"], q["expect"]
        for rx in expect.get("regex", []):
            try:
                re.compile(rx)
            except re.error as exc:
                problems.append(f"{qid}: bad regex {rx!r}: {exc}")
        for h in expect.get("cite_any", []):
            if repo.resolve_commit(h) != h:
                problems.append(f"{qid}: cited commit {h[:10]} does not exist")
            elif _git(repo.root, "merge-base", "--is-ancestor", h, sha).returncode != 0:
                problems.append(f"{qid}: cited commit {h[:10]} is not an ancestor of the pinned snapshot")
        if q["category"] == "why":  # the reason must really be in the commit message
            message = repo.git("show", "-s", "--format=%s%n%b", expect["cite_any"][0]).lower()
            for group in expect.get("all_of", []):
                if not any(alt.lower() in message for alt in group):
                    problems.append(f"{qid}: none of {group} is in the commit message")
        for group in expect.get("all_of", []):
            if not group or not all(isinstance(a, str) and a for a in group):
                problems.append(f"{qid}: empty keyword group")
    return problems


# ------------------------------------------------------------------ running
def _read_results(path: Path) -> dict[str, dict]:
    latest: dict[str, dict] = {}
    if path.exists():
        for line in path.read_text(encoding="utf-8").splitlines():
            if line.strip():
                rec = json.loads(line)
                latest[rec["id"]] = rec  # a later line (a retry) replaces an earlier one
    return latest


def select(spec: dict, ids: Iterable[str] | None, categories: Iterable[str] | None, limit: int | None) -> list[dict]:
    chosen = spec["questions"]
    if ids:
        wanted = set(ids)
        unknown = wanted - {q["id"] for q in chosen}
        if unknown:
            raise ValueError(f"unknown question ids: {sorted(unknown)}")
        chosen = [q for q in chosen if q["id"] in wanted]
    if categories:
        cats = set(categories)
        chosen = [q for q in chosen if q["category"] in cats]
    return chosen[:limit] if limit else chosen


def run_eval(
    spec: dict,
    repo: Repo,
    make_agent: Callable[[], Agent],
    out_path: Path,
    questions: list[dict],
    model_label: str = "",
    max_consecutive_errors: int = 3,
    log: Callable[[str], None] = print,
) -> list[dict]:
    """Ask each question with a fresh agent, append the scored result to ``out_path`` (resumable)."""
    out_path.parent.mkdir(parents=True, exist_ok=True)
    done = {i for i, r in _read_results(out_path).items() if not r.get("error")}
    todo = [q for q in questions if q["id"] not in done]
    log(f"{len(questions)} selected, {len(questions) - len(todo)} already done, {len(todo)} to run -> {out_path}")
    errors_in_row = 0
    new: list[dict] = []
    for n, q in enumerate(todo, 1):
        started = time.monotonic()
        record: dict[str, Any] = {
            "id": q["id"], "category": q["category"], "question": q["question"], "model": model_label,
            "time": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        }
        try:
            answer = make_agent().ask(q["question"])
            g = grade(q["expect"], answer.text)
            record.update(
                answer=answer.text, passed=g.passed, missing=g.missing,
                verified=answer.verification.ok, problems=answer.verification.problems,
                strict=g.passed and answer.verification.ok,
                tools=[name for name, _ in answer.tool_calls], iterations=answer.iterations,
                tokens=answer.tokens, stop_reason=answer.stop_reason, error=None,
            )
            errors_in_row = 0
        except (ApiError, GitError) as exc:
            record.update(error=f"{type(exc).__name__}: {exc}", passed=False, strict=False)
            errors_in_row += 1
        record["seconds"] = round(time.monotonic() - started, 1)
        with out_path.open("a", encoding="utf-8") as fh:
            fh.write(json.dumps(record, ensure_ascii=False) + "\n")
        new.append(record)
        if record.get("error"):
            status = "ERROR " + record["error"][:100]
        else:
            status = ("PASS" if record["passed"] else "FAIL") + ("+verified" if record["verified"] else " (verifier flagged)")
            if not record["passed"]:
                status += " missing: " + "; ".join(record["missing"])[:140]
        log(f"[{n}/{len(todo)}] {q['id']:<16} {status}  ({len(record.get('tools', []))} tool calls, "
            f"{record.get('tokens', 0)} tok, {record['seconds']}s)")
        if errors_in_row >= max_consecutive_errors:
            log(f"stopping: {errors_in_row} errors in a row (rate/quota limit?). Re-run the same command to resume.")
            break
    return new


# ---------------------------------------------------------------- reporting
def summarize(results: dict[str, dict]) -> dict:
    scored = [r for r in results.values() if not r.get("error")]
    by_cat: dict[str, dict[str, int]] = {}
    for r in scored:
        c = by_cat.setdefault(r["category"], {"n": 0, "pass": 0, "strict": 0, "flagged": 0})
        c["n"] += 1
        c["pass"] += bool(r["passed"])
        c["strict"] += bool(r["strict"])
        c["flagged"] += not r["verified"]
    n = len(scored)
    return {
        "answered": n,
        "errors": len(results) - n,
        "pass": sum(bool(r["passed"]) for r in scored),
        "strict": sum(bool(r["strict"]) for r in scored),
        "flagged": sum(not r["verified"] for r in scored),
        "avg_tools": round(sum(len(r["tools"]) for r in scored) / n, 1) if n else 0,
        "avg_tokens": round(sum(r.get("tokens", 0) for r in scored) / n) if n else 0,
        "avg_seconds": round(sum(r["seconds"] for r in scored) / n) if n else 0,
        "by_category": by_cat,
    }


def format_report(paths: list[Path], show_failures: bool = True) -> str:
    runs = [(p.stem, _read_results(p)) for p in paths]
    sums = [summarize(r) for _, r in runs]
    cats = sorted({c for s in sums for c in s["by_category"]})
    width = max(14, *(len(label) + 2 for label, _ in runs))
    pct = lambda a, b: f"{a}/{b} ({100 * a // b}%)" if b else "-"
    lines = ["Correct = keywords + citation (+ abstaining where required).  Strict = correct AND no verifier warnings.", ""]
    lines.append(f"{'':<20}" + "".join(f"{label:<{width}}" for label, _ in runs))
    for cat in cats:
        row = f"{cat:<20}"
        for s in sums:
            c = s["by_category"].get(cat)
            row += f"{pct(c['pass'], c['n']) if c else '-':<{width}}"
        lines.append(row)
    lines.append("-" * (20 + width * len(runs)))
    for label, key in [("ALL correct", "pass"), ("ALL strict", "strict")]:
        lines.append(f"{label:<20}" + "".join(f"{pct(s[key], s['answered']):<{width}}" for s in sums))
    lines.append(f"{'verifier warnings':<20}" + "".join(f"{pct(s['flagged'], s['answered']):<{width}}" for s in sums))
    lines.append(f"{'avg tool calls':<20}" + "".join(f"{s['avg_tools']:<{width}}" for s in sums))
    lines.append(f"{'avg tokens':<20}" + "".join(f"{s['avg_tokens']:<{width}}" for s in sums))
    lines.append(f"{'avg seconds':<20}" + "".join(f"{s['avg_seconds']:<{width}}" for s in sums))
    lines.append(f"{'API errors (excluded)':<20}" + "".join(f"{s['errors']:<{width}}" for s in sums))
    if show_failures:
        for label, results in runs:
            bad = [r for r in results.values() if not r.get("error") and not r["passed"]]
            if bad:
                lines += ["", f"Failures in {label}:"]
                lines += [f"  {r['id']:<16} {'; '.join(r['missing'])[:150]}" for r in sorted(bad, key=lambda r: r["id"])]
    return "\n".join(lines)


# ---------------------------------------------------------------------- CLI
def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(prog="timetraveler.evaluation", description=__doc__.split("\n\n")[0])
    sub = p.add_subparsers(dest="cmd", required=True)
    for name in ("check", "run", "list"):
        s = sub.add_parser(name)
        s.add_argument("--set", default="evals/flask.json", help="question set (default evals/flask.json)")
    run = sub.choices["run"]
    run.add_argument("--out", required=True, help="results file (.jsonl); re-running resumes it")
    run.add_argument("--ids", help="comma-separated question ids")
    run.add_argument("--category", action="append", help="only this category (repeatable)")
    run.add_argument("--limit", type=int, help="run at most N questions")
    run.add_argument("--provider", choices=["gemini", "groq", "anthropic"])
    run.add_argument("--model")
    run.add_argument("--max-output-chars", type=int)
    run.add_argument("--dry-run", action="store_true", help="list what would run, call no model")
    rep = sub.add_parser("report")
    rep.add_argument("results", nargs="+", help="one or more results .jsonl files (side by side)")
    rep.add_argument("--no-failures", action="store_true")
    args = p.parse_args(argv)

    if args.cmd == "report":
        print(format_report([Path(r) for r in args.results], show_failures=not args.no_failures))
        return 0

    spec_path = Path(args.set).resolve()
    spec = load_set(spec_path)
    base = spec_path.parent.parent  # project root (the set lives in <root>/evals/)

    if args.cmd == "list":
        for q in spec["questions"]:
            print(f"{q['id']:<16} {q['category']:<16} {q['question'].splitlines()[0][:90]}")
        return 0

    if args.cmd == "check":
        repo = prepare_repo(spec, base)
        problems = check_set(spec, repo)
        for line in problems:
            print("PROBLEM", line)
        print(f"{len(spec['questions'])} questions checked against {spec['repo']['sha'][:10]}: "
              f"{'OK' if not problems else str(len(problems)) + ' problem(s)'}")
        return 1 if problems else 0

    questions = select(spec, args.ids.split(",") if args.ids else None, args.category, args.limit)
    if args.dry_run:
        for q in questions:
            print(q["id"], "-", q["question"].splitlines()[0][:100])
        return 0
    provider = resolve_provider(args.provider)
    cap = args.max_output_chars or (4_000 if provider == "groq" else 20_000)
    try:
        repo = prepare_repo(spec, base, cap)
        client = make_client(provider)
    except (GitError, ApiError, ValueError) as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 2
    model = args.model or getattr(client, "default_model", "")
    run_eval(spec, repo, lambda: Agent(repo, client=client, model=args.model), Path(args.out), questions, model_label=f"{provider}:{model}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
