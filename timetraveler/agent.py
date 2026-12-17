"""The investigation loop: Claude calls git tools until it can answer, then
every citation in the answer is verified against the repository."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

from .gitrepo import GitError, Repo
from .http_client import make_client
from .tools import TOOL_DEFINITIONS, ToolBox
from .verifier import Verification, verify_answer

DEFAULT_MODEL = "claude-opus-5-5"
MAX_REPAIRS = 1

SYSTEM_PROMPT = """\
You are Time Traveler, an assistant that answers questions about a git repository \
and its code. You can only learn about the repository through the provided tools, \
which read the real files and history.

Rules:
1. Investigate before answering. Never answer from memory or guess what the code or \
history contains. For "why was this written this way?", look at the function's \
history (function_history, find_commits_by_content, show_commit) and read the commit \
messages and diffs.
2. If the user pastes code, first locate it with search_code (use a distinctive line), \
then investigate that location.
3. Cite evidence. Reference commits by hash (at least 7 characters, copied exactly from \
tool output) and files as path:line. Never write a hash you did not see in a tool result.
   Your answer is checked automatically: put a name in `backticks` (function, class, file) only \
if you saw it in a tool result; use quotation marks or > blockquotes only for text copied \
exactly from a tool result (commit messages, code); cite line numbers only for lines you read.
4. Keep facts and inference apart. Say what the commits and diffs state, then label \
anything you are inferring ("Likely because ..."). The reasoning behind a change is \
often not recorded; when no commit message or diff explains it, say so plainly instead \
of inventing a rationale.
5. For "why" questions, give a short timeline (oldest first): date, short hash, what \
changed and the stated reason.
6. If the question cannot be answered from the repository, say what you looked at and \
what is missing.
Be concise."""


@dataclass
class Answer:
    text: str
    verification: Verification
    tool_calls: list[tuple[str, dict]] = field(default_factory=list)
    stop_reason: str | None = None
    iterations: int = 0
    tokens: int = 0  # total tokens the provider reported for this question (0 if unknown)


def _tokens_in(usage: Any) -> int:
    if not usage:
        return 0
    get = usage.get if isinstance(usage, dict) else (lambda k, d=0: getattr(usage, k, d))
    return int(get("total_tokens", 0) or (get("input_tokens", 0) or 0) + (get("output_tokens", 0) or 0))


class Agent:
    def __init__(
        self,
        repo: Repo,
        client: Any = None,
        model: str | None = None,
        max_iterations: int = 20,
        max_tokens: int = 16000,
        provider: str | None = None,
    ):
        self.repo = repo
        self.tools = ToolBox(repo)
        self._client = client
        self.provider = provider
        self._model = model
        self.max_iterations = max_iterations
        self.max_tokens = max_tokens
        self.messages: list[dict] = []

    def reset(self) -> None:
        self.messages = []

    @property
    def client(self) -> Any:
        if self._client is None:
            self._client = make_client(self.provider)  # Groq, or Claude via SDK/urllib
        return self._client

    @property
    def model(self) -> str:
        return self._model or getattr(self.client, "default_model", None) or DEFAULT_MODEL

    # ------------------------------------------------------------------ api
    def ask(self, question: str) -> Answer:
        self.messages.append({"role": "user", "content": question})
        calls: list[tuple[str, dict]] = []
        iterations = 0
        repairs = 0
        stop_reason: str | None = None
        text = ""
        tokens = 0

        while iterations < self.max_iterations:
            iterations += 1
            response = self.client.messages.create(
                model=self.model,
                max_tokens=self.max_tokens,
                system=SYSTEM_PROMPT,
                tools=TOOL_DEFINITIONS,
                thinking={"type": "adaptive"},
                output_config={"effort": "high"},
                messages=self.messages,
            )
            stop_reason = response.stop_reason
            tokens += _tokens_in(getattr(response, "usage", None))
            self.messages.append({"role": "assistant", "content": response.content})

            if stop_reason == "tool_use":
                results = []
                for block in response.content:
                    if block.type != "tool_use":
                        continue
                    calls.append((block.name, dict(block.input)))
                    results.append(self._run_tool(block))
                self.messages.append({"role": "user", "content": results})
                continue

            if stop_reason == "pause_turn":
                continue

            text = _text_of(response.content)
            if stop_reason == "refusal":
                text = text or "The model declined to answer this request."
                break
            if stop_reason == "max_tokens":
                text += "\n\n[Answer was cut off: output limit reached.]"
                break

            verification = self._verify(text)
            if verification.ok or repairs >= MAX_REPAIRS:
                return Answer(text, verification, calls, stop_reason, iterations, tokens)
            repairs += 1
            self.messages.append({"role": "user", "content": _repair_message(verification)})

        verification = self._verify(text)
        if not text:
            text = f"Stopped after {iterations} steps without a final answer."
        return Answer(text, verification, calls, stop_reason, iterations, tokens)

    # ------------------------------------------------------------- internals
    def _verify(self, text: str) -> Verification:
        # What the user typed (questions, pasted code) may legitimately be quoted back.
        user_text = "\n".join(m["content"] for m in self.messages if m["role"] == "user" and isinstance(m["content"], str))
        return verify_answer(text, self.repo, self.tools, extra_evidence=user_text)

    def _run_tool(self, block: Any) -> dict:
        try:
            output = self.tools.run(block.name, dict(block.input))
            return {"type": "tool_result", "tool_use_id": block.id, "content": output}
        except (GitError, ValueError, KeyError, TypeError) as exc:
            return {
                "type": "tool_result",
                "tool_use_id": block.id,
                "content": f"Error: {exc}",
                "is_error": True,
            }


def _text_of(content: list[Any]) -> str:
    return "\n".join(b.text for b in content if getattr(b, "type", None) == "text").strip()


def _repair_message(v: Verification) -> str:
    lines = "\n".join(f"- {p}" for p in v.problems)
    return (
        "Automatic citation check failed:\n"
        f"{lines}\n\n"
        "Fix your answer: use tools to find the correct hashes or files, or remove claims you "
        "cannot support. Only cite hashes copied from tool output. Reply with the corrected answer."
    )


def format_verification(v: Verification) -> str:
    if v.ok:
        n = len(v.verified_commits)
        return f"Citations verified ({n} commit{'s' if n != 1 else ''} checked against the repo)."
    return "WARNING: some citations could not be verified:\n" + "\n".join(f"  - {p}" for p in v.problems)
