"""Command line entry point:  python -m timetraveler ask --repo PATH "question" """

from __future__ import annotations

import argparse
import sys

from .agent import Agent, format_verification
from .gitrepo import GitError, Repo
from .http_client import ApiError, resolve_provider


def _build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(prog="timetraveler", description="Ask questions about a git repository.")
    sub = p.add_subparsers(dest="command", required=True)

    ask = sub.add_parser("ask", help="ask a single question")
    ask.add_argument("question", help="the question, or '-' to read it (e.g. pasted code) from stdin")
    chat = sub.add_parser("chat", help="interactive session with follow-up questions")
    for s in (ask, chat):
        s.add_argument("--repo", default=".", help="path to a local git repository (default: current dir)")
        s.add_argument(
            "--provider",
            choices=["gemini", "groq", "anthropic"],
            default=None,
            help="LLM provider (default: groq if GROQ_API_KEY is set, else gemini if GEMINI_API_KEY is set, else anthropic)",
        )
        s.add_argument("--model", default=None, help="override the provider's default model id")
        s.add_argument(
            "--max-output-chars",
            type=int,
            default=None,
            help="cap on each tool result (default 4000 for groq's free token limits, else 20000)",
        )
        s.add_argument(
            "--mode",
            choices=["auto", "explain", "investigate"],
            default="auto",
            help="explain: fast reading of pasted code (one call, a few seconds); investigate: dig through "
            "git history with cited commits (slower); auto (default): explain for pasted code unless you "
            "ask why/when/who",
        )
        s.add_argument("-v", "--verbose", action="store_true", help="show the tool calls the model made")
    return p


def _print_answer(answer, verbose: bool) -> None:
    if verbose:
        for name, args in answer.tool_calls:
            print(f"  [tool] {name} {args}", file=sys.stderr)
    print(answer.text)
    if answer.mode == "explain":
        where = f" Found in {answer.location}." if answer.location else ""
        print(f"\n-- Quick explanation.{where} For its history, ask why it was written this way "
              "(or use --mode investigate).")
    if answer.mode == "investigate" or not answer.verification.ok:
        print(f"\n-- {format_verification(answer.verification)}")


def main(argv: list[str] | None = None) -> int:
    args = _build_parser().parse_args(argv)
    try:
        provider = resolve_provider(args.provider)
        cap = args.max_output_chars or (4_000 if provider == "groq" else 20_000)
        repo = Repo(args.repo, max_output_chars=cap)
        agent = Agent(repo, model=args.model, provider=provider)
        _ = agent.client  # fail fast on a missing API key, before any git work
    except (GitError, ApiError, ValueError) as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 2

    try:
        if args.command == "ask":
            question = sys.stdin.read() if args.question == "-" else args.question
            _print_answer(agent.ask(question, args.mode), args.verbose)
        else:
            print(f"Time Traveler on {repo.root}. Empty line or Ctrl+C to quit.")
            while True:
                try:
                    question = input("\nyou> ").strip()
                except (EOFError, KeyboardInterrupt):
                    break
                if not question:
                    break
                _print_answer(agent.ask(question, args.mode), args.verbose)
    except Exception as exc:  # surface SDK/network/credential problems cleanly
        print(f"error: {type(exc).__name__}: {exc}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
