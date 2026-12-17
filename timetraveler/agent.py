"""The investigation loop: Claude calls git tools until it can answer, then
every citation in the answer is verified against the repository."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

from .gitrepo import GitError, Repo
from .http_client import make_client
from .modes import choose_mode, locate_snippet, split_question_and_code
from .prefetch import build_digest
from .tools import TOOL_DEFINITIONS, ToolBox
from .verifier import Verification, verify_answer

DEFAULT_MODEL = "claude-opus-5-5"
MAX_REPAIRS = 1

SYSTEM_PROMPT = """\
You answer questions about a git repository using read-only tools on its real files and history.
- Investigate before answering; never answer from memory. For "why", read commit messages \
(show_commit, find_commits_by_content, function_history). Call independent tools in one step.
- Pasted code: locate it first with search_code on a distinctive line.
- Cite commits by hash (7+ characters, copied exactly from tool output) and files as path:line. \
Use `backticks` only for names, and quotation marks only for text, you saw in tool output. \
Your answer is checked automatically.
- Separate what commits state from what you infer. If no commit or diff records a reason, or the \
question's premise is false, say so plainly; do not invent a rationale.
- Be concise: a short timeline (oldest first) for why-questions."""

EXPLAIN_PROMPT = """\
Explain the pasted code clearly and briefly: what it does, step by step, and anything surprising \
(edge cases, error handling, performance). Explain only what the code itself shows; do not guess \
why it was written this way or who wrote it - the user can ask for that separately. \
Use `backticks` only for names that appear in the pasted code."""
EXPLAIN_MAX_TOKENS = 1200


@dataclass
class Answer:
    text: str
    verification: Verification
    tool_calls: list[tuple[str, dict]] = field(default_factory=list)
    stop_reason: str | None = None
    iterations: int = 0
    tokens: int = 0  # total tokens the provider reported for this question (0 if unknown)
    mode: str = "investigate"  # or "explain" (fast, no tools)
    location: str | None = None  # explain mode: where the pasted code was found, "path:line"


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
        max_iterations: int = 10,
        prefetch: bool = True,
        max_tokens: int = 16000,
        provider: str | None = None,
    ):
        self.repo = repo
        self.tools = ToolBox(repo)
        self._client = client
        self.provider = provider
        self._model = model
        self.prefetch = prefetch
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
    def ask(self, question: str, mode: str = "auto") -> Answer:
        """Answer a question. mode: "auto" (pasted code without a history question -> explain),
        "explain" (one fast call, no tools) or "investigate" (full tool loop with citations)."""
        if choose_mode(question, mode) == "explain":
            return self._explain(question)
        return self._investigate(question)

    def _explain(self, question: str) -> Answer:
        _, code = split_question_and_code(question)
        location = locate_snippet(self.repo, code or question)
        prompt = question
        if location:
            prompt += f"\n\n(This code is in {location} of the repository.)"
        response = self.client.messages.create(
            model=self.model,
            max_tokens=EXPLAIN_MAX_TOKENS,
            system=EXPLAIN_PROMPT,
            thinking={"type": "adaptive"},
            output_config={"effort": "low"},
            messages=[{"role": "user", "content": prompt}],  # fresh: no history, no tools
        )
        text = _text_of(response.content)
        if response.stop_reason == "refusal":
            text = text or "The model declined to answer this request."
        elif response.stop_reason == "max_tokens":
            text += "\n\n[Answer was cut off: output limit reached.]"
        # Keep the exchange as plain text so a follow-up ("why was it written this way?")
        # sees the pasted code.
        self.messages.append({"role": "user", "content": prompt})
        self.messages.append({"role": "assistant", "content": text or "(no answer)"})
        return Answer(
            text,
            self._verify(text),
            stop_reason=response.stop_reason,
            iterations=1,
            tokens=_tokens_in(getattr(response, "usage", None)),
            mode="explain",
            location=location,
        )

    def _investigate(self, question: str) -> Answer:
        digest = build_digest(self.tools, question) if self.prefetch else ""
        self.messages.append({"role": "user", "content": f"{question}\n\n{digest}" if digest else question})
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
                if iterations >= self.max_iterations - 2:  # running out of steps: wrap up
                    results.append({"type": "text", "text": "Step budget almost used up. Answer now with what you have, and say what you could not confirm."})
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
