"""Command line entry point:  python -m timetraveler ask --repo PATH "question" """

from __future__ import annotations

import argparse
import sys

from .agent import Agent, format_verification
from .gitrepo import GitError, Repo


def _build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(prog="timetraveler", description="Ask questions about a git repository.")
    sub = p.add_subparsers(dest="command", required=True)

    ask = sub.add_parser("ask", help="ask a single question")
    ask.add_argument("question", help="the question, or '-' to read it (e.g. pasted code) from stdin")
    chat = sub.add_parser("chat", help="interactive session with follow-up questions")
    for s in (ask, chat):
        s.add_argument("--repo", default=".", help="path to a local git repository (default: current dir)")
        s.add_argument("--model", default=None, help="override the Claude model id")
        s.add_argument("-v", "--verbose", action="store_true", help="show the tool calls the model made")
    return p


def _print_answer(answer, verbose: bool) -> None:
    if verbose:
        for name, args in answer.tool_calls:
            print(f"  [tool] {name} {args}", file=sys.stderr)
    print(answer.text)
    print(f"\n-- {format_verification(answer.verification)}")


def main(argv: list[str] | None = None) -> int:
    args = _build_parser().parse_args(argv)
    try:
        repo = Repo(args.repo)
    except GitError as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 2

    kwargs = {"model": args.model} if args.model else {}
    agent = Agent(repo, **kwargs)

    try:
        if args.command == "ask":
            question = sys.stdin.read() if args.question == "-" else args.question
            _print_answer(agent.ask(question), args.verbose)
        else:
            print(f"Time Traveler on {repo.root}. Empty line or Ctrl+C to quit.")
            while True:
                try:
                    question = input("\nyou> ").strip()
                except (EOFError, KeyboardInterrupt):
                    break
                if not question:
                    break
                _print_answer(agent.ask(question), args.verbose)
    except Exception as exc:  # surface SDK/network/credential problems cleanly
        print(f"error: {type(exc).__name__}: {exc}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
