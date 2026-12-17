"""Read-only tools the LLM can call to investigate a repository.

``ToolBox`` also records *evidence*: every full commit hash and every path
that a tool actually returned. The verifier later uses it to check that the
model's citations come from real tool output, not from its imagination.
"""

from __future__ import annotations

import re
from typing import Any, Callable

from .gitrepo import GitError, Repo, full_hashes_in

LOG_FORMAT = "%H%x09%an%x09%ad%x09%s"
_IDENT_RE = re.compile(r"^[A-Za-z_][A-Za-z0-9_.$:]*$")
_LINE_NUMBERS = re.compile(r"(?m)^ {0,5}\d+  ")


def _clamp(value: Any, default: int, lo: int, hi: int) -> int:
    try:
        number = int(value)
    except (TypeError, ValueError):
        return default
    return max(lo, min(hi, number))


class ToolBox:
    def __init__(self, repo: Repo):
        self.repo = repo
        self.seen_commits: set[str] = set()
        self.seen_paths: set[str] = set()
        # Paths inspected at a revision other than HEAD: their line numbers may not match HEAD.
        self.historic_paths: set[str] = set()
        # Everything the tools returned, so the verifier can check quotes and identifiers.
        self.evidence: list[str] = []
        self._handlers: dict[str, Callable[[dict], str]] = {
            "list_files": self.list_files,
            "read_file": self.read_file,
            "search_code": self.search_code,
            "git_log": self.git_log,
            "function_history": self.function_history,
            "find_commits_by_content": self.find_commits_by_content,
            "show_commit": self.show_commit,
            "git_blame": self.git_blame,
            "git_diff": self.git_diff,
        }

    # ------------------------------------------------------------- dispatch
    def run(self, name: str, tool_input: dict) -> str:
        handler = self._handlers.get(name)
        if handler is None:
            raise GitError(f"Unknown tool: {name}")
        tool_input = tool_input or {}
        output = handler(tool_input)
        self.seen_commits |= full_hashes_in(output)
        # read_file prefixes every line with its number; strip it so a quote that spans lines
        # can be matched against what the file really says.
        self.evidence.append(_LINE_NUMBERS.sub("", output) if name == "read_file" else output)
        self._note_historic(name, tool_input)
        return output or "(no output)"

    def _note_historic(self, name: str, args: dict) -> None:
        path = args.get("path")
        if not path:
            return
        if name in ("show_commit", "function_history", "find_commits_by_content", "git_diff"):
            historic = True
        elif name in ("read_file", "git_blame"):
            historic = (args.get("rev") or "HEAD") != "HEAD"
        else:
            historic = False
        if historic:
            self.historic_paths.add(path.replace("\\", "/").strip("/"))

    # ---------------------------------------------------------------- tools
    def list_files(self, args: dict) -> str:
        cmd = ["ls-files"]
        path = (args.get("path") or "").strip()
        if path:
            cmd += ["--", self.repo.safe_path(path)]
        out = self.repo.git(*cmd)
        self.seen_paths |= {line for line in out.splitlines() if line}
        return out

    def read_file(self, args: dict) -> str:
        path = self.repo.safe_path(args.get("path", ""))
        rev = self.repo.safe_rev(args.get("rev") or "HEAD")
        text = self.repo.git("show", f"{rev}:{path}", cap=False)
        lines = text.splitlines()
        start = _clamp(args.get("start_line"), 1, 1, max(len(lines), 1))
        end = _clamp(args.get("end_line"), min(start + 399, len(lines)), start, max(len(lines), start))
        end = min(end, start + 399)  # never dump more than 400 lines at once
        self.seen_paths.add(path)
        body = "\n".join(f"{n:>5}  {lines[n - 1]}" for n in range(start, min(end, len(lines)) + 1))
        return f"{path} @ {rev} (lines {start}-{min(end, len(lines))} of {len(lines)})\n{body}"

    def search_code(self, args: dict) -> str:
        pattern = args.get("pattern") or ""
        if not pattern:
            raise GitError("pattern is required")
        rev = self.repo.safe_rev(args.get("rev") or "HEAD")
        cmd = ["grep", "-n", "-I", "--max-count=20", "-F" if args.get("fixed", True) else "-E", "-e", pattern, rev]
        if args.get("path"):
            cmd += ["--", self.repo.safe_path(args["path"])]
        out = self.repo.git(*cmd, ok_codes=(0, 1))  # git grep exits 1 when nothing matches
        for line in out.splitlines():
            m = re.match(rf"^{re.escape(rev)}:([^:]+):\d+:", line)
            if m:
                self.seen_paths.add(m.group(1))
        return out or "No matches."

    def git_log(self, args: dict) -> str:
        limit = _clamp(args.get("max_count"), 30, 1, 100)
        cmd = ["log", f"--max-count={limit}", "--date=short", f"--format={LOG_FORMAT}"]
        if args.get("author"):
            cmd.append(f"--author={args['author']}")
        if args.get("since"):
            cmd.append(f"--since={args['since']}")
        if args.get("until"):
            cmd.append(f"--until={args['until']}")
        if args.get("message_contains"):
            cmd += [f"--grep={args['message_contains']}", "-i"]
        cmd.append(self.repo.safe_rev(args.get("rev") or "HEAD"))
        if args.get("path"):
            path = self.repo.safe_path(args["path"])
            self.seen_paths.add(path)
            cmd += ["--follow", "--", path]
        return self.repo.git(*cmd) or "No commits match."

    def function_history(self, args: dict) -> str:
        path = self.repo.safe_path(args.get("path", ""))
        self.seen_paths.add(path)
        function = args.get("function")
        if function:
            if not _IDENT_RE.match(function):
                raise GitError(f"Invalid function name: {function!r}")
            spec = f":{function}:{path}"
        else:
            start = _clamp(args.get("start_line"), 0, 0, 10**7)
            end = _clamp(args.get("end_line"), 0, 0, 10**7)
            if not start or end < start:
                raise GitError("Provide either 'function' or both 'start_line' and 'end_line'")
            spec = f"{start},{end}:{path}"
        limit = _clamp(args.get("max_count"), 10, 1, 30)
        return self.repo.git(
            "log", f"--max-count={limit}", "--date=short", f"--format=commit {LOG_FORMAT}", "-L", spec
        )

    def find_commits_by_content(self, args: dict) -> str:
        text = args.get("text") or ""
        if not text:
            raise GitError("text is required")
        flag = "-G" if args.get("regex") else "-S"
        limit = _clamp(args.get("max_count"), 20, 1, 50)
        cmd = ["log", f"--max-count={limit}", "--date=short", f"--format={LOG_FORMAT}", f"{flag}{text}", "--all"]
        if args.get("path"):
            path = self.repo.safe_path(args["path"])
            self.seen_paths.add(path)
            cmd += ["--", path]
        return self.repo.git(*cmd) or "No commits add or remove that text."

    def show_commit(self, args: dict) -> str:
        rev = self.repo.safe_rev(args.get("rev", ""))
        cmd = ["show", "--format=fuller", "--date=iso"]
        cmd.append("--stat" if args.get("stat_only") else "--patch")
        cmd.append(rev)
        if args.get("path"):
            path = self.repo.safe_path(args["path"])
            self.seen_paths.add(path)
            cmd += ["--", path]
        return self.repo.git(*cmd)

    def git_blame(self, args: dict) -> str:
        path = self.repo.safe_path(args.get("path", ""))
        self.seen_paths.add(path)
        start = _clamp(args.get("start_line"), 1, 1, 10**7)
        end = _clamp(args.get("end_line"), start + 49, start, start + 199)
        rev = self.repo.safe_rev(args.get("rev") or "HEAD")
        return self.repo.git("blame", "-l", "--date=short", "-L", f"{start},{end}", rev, "--", path)

    def git_diff(self, args: dict) -> str:
        a = self.repo.safe_rev(args.get("from_rev", ""))
        b = self.repo.safe_rev(args.get("to_rev") or "HEAD")
        cmd = ["diff", "--stat" if args.get("stat_only") else "--patch", a, b]
        if args.get("path"):
            path = self.repo.safe_path(args["path"])
            self.seen_paths.add(path)
            cmd += ["--", path]
        # `git diff` prints no hashes; resolve both ends so they count as evidence.
        for rev in (a, b):
            full = self.repo.resolve_commit(rev)
            if full:
                self.seen_commits.add(full)
        return self.repo.git(*cmd) or "No differences."


def _schema(properties: dict, required: list[str] | None = None) -> dict:
    return {"type": "object", "properties": properties, "required": required or []}


_S = {"type": "string"}
_I = {"type": "integer"}

TOOL_DEFINITIONS: list[dict] = [
    {
        "name": "list_files",
        "description": "List files tracked at HEAD, optionally under a directory or exact path.",
        "input_schema": _schema({"path": {**_S, "description": "Repo-relative directory or file"}}),
    },
    {
        "name": "read_file",
        "description": (
            "Read a file (with line numbers) at HEAD or any revision. Returns at most 400 lines; "
            "use start_line/end_line to page."
        ),
        "input_schema": _schema(
            {
                "path": _S,
                "rev": {**_S, "description": "Commit/branch/tag, default HEAD"},
                "start_line": _I,
                "end_line": _I,
            },
            ["path"],
        ),
    },
    {
        "name": "search_code",
        "description": (
            "Search file contents at a revision (git grep). Use it to locate a symbol, or to find where "
            "pasted code lives in the repo. Literal match by default; set fixed=false for a regex."
        ),
        "input_schema": _schema(
            {
                "pattern": _S,
                "path": {**_S, "description": "Limit to this file or directory"},
                "rev": _S,
                "fixed": {"type": "boolean"},
            },
            ["pattern"],
        ),
    },
    {
        "name": "git_log",
        "description": (
            "List commits (hash, author, date, subject), newest first. Filter by path (follows renames), "
            "author, date range or text in the commit message."
        ),
        "input_schema": _schema(
            {
                "path": _S,
                "author": _S,
                "since": {**_S, "description": "e.g. 2024-01-01 or '3 months ago'"},
                "until": _S,
                "message_contains": _S,
                "rev": _S,
                "max_count": _I,
            }
        ),
    },
    {
        "name": "function_history",
        "description": (
            "Show every commit that changed a function or a line range, with the diffs for just that "
            "code (git log -L). Best tool for 'why is this function written this way?'."
        ),
        "input_schema": _schema(
            {
                "path": _S,
                "function": {**_S, "description": "Function name"},
                "start_line": _I,
                "end_line": _I,
                "max_count": _I,
            },
            ["path"],
        ),
    },
    {
        "name": "find_commits_by_content",
        "description": (
            "Find commits that added or removed a given string (git log -S) or regex matching "
            "changed lines (regex=true, git log -G), across all branches. Use it to learn when "
            "something was introduced or deleted."
        ),
        "input_schema": _schema(
            {"text": _S, "regex": {"type": "boolean"}, "path": _S, "max_count": _I}, ["text"]
        ),
    },
    {
        "name": "show_commit",
        "description": "Show a commit's full message, metadata and diff (or just --stat).",
        "input_schema": _schema(
            {"rev": _S, "path": {**_S, "description": "Only this file's diff"}, "stat_only": {"type": "boolean"}},
            ["rev"],
        ),
    },
    {
        "name": "git_blame",
        "description": "Who last changed each line in a range (full commit hashes).",
        "input_schema": _schema(
            {"path": _S, "start_line": _I, "end_line": _I, "rev": _S}, ["path"]
        ),
    },
    {
        "name": "git_diff",
        "description": "Diff between two revisions, optionally for one path.",
        "input_schema": _schema(
            {"from_rev": _S, "to_rev": _S, "path": _S, "stat_only": {"type": "boolean"}}, ["from_rev"]
        ),
    },
]
