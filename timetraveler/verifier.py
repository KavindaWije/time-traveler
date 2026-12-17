"""Check an answer's citations against the real repository.

A commit hash in an answer is trustworthy only if
  1. it resolves to a real commit in the repo, and
  2. a tool actually returned it during this investigation (so the model did
     not recall it from training data or make it up).
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field

from .gitrepo import Repo
from .tools import ToolBox

_HASH_RE = re.compile(r"\b[0-9a-f]{7,40}\b")
_FILE_REF_RE = re.compile(r"(?<![\w/.-])([A-Za-z0-9_][\w./-]*\.[A-Za-z][A-Za-z0-9]{0,7}):(\d+)(?:-(\d+))?")


@dataclass
class Verification:
    verified_commits: list[str] = field(default_factory=list)
    unknown_commits: list[str] = field(default_factory=list)  # not a commit in this repo
    unseen_commits: list[str] = field(default_factory=list)  # real, but no tool returned it
    unknown_files: list[str] = field(default_factory=list)

    @property
    def ok(self) -> bool:
        return not (self.unknown_commits or self.unseen_commits or self.unknown_files)

    @property
    def problems(self) -> list[str]:
        out = [f"commit {h}: does not exist in this repository" for h in self.unknown_commits]
        out += [f"commit {h}: exists but was never returned by any tool (cited from memory?)" for h in self.unseen_commits]
        out += [f"file {f}: not found in the repository" for f in self.unknown_files]
        return out


def extract_hash_candidates(text: str) -> list[str]:
    """Hex tokens that look like abbreviated commit hashes (need a digit and a letter)."""
    seen: dict[str, None] = {}
    for token in _HASH_RE.findall(text):
        if re.search(r"\d", token) and re.search(r"[a-f]", token):
            seen.setdefault(token, None)
    return list(seen)


def verify_answer(answer: str, repo: Repo, tools: ToolBox) -> Verification:
    result = Verification()
    for token in extract_hash_candidates(answer):
        full = repo.resolve_commit(token)
        if full is None:
            result.unknown_commits.append(token)
        elif full in tools.seen_commits:
            result.verified_commits.append(token)
        else:
            result.unseen_commits.append(token)

    for match in _FILE_REF_RE.finditer(answer):
        path = match.group(1)
        if path in result.unknown_files:
            continue
        if path in tools.seen_paths or repo.path_exists_at_head(path):
            continue
        result.unknown_files.append(path)
    return result
