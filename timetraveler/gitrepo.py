"""Safe, read-only access to a local git repository.

Every git call goes through :meth:`Repo.git`, which:
  * never uses a shell (arguments are passed as a list),
  * only ever runs ``git`` read commands chosen by our own code,
  * has a timeout and an output size cap.

Values that come from the LLM (revisions, paths, patterns) are validated
before they reach git so a model (or a prompt-injected commit message) cannot
smuggle in options such as ``--output=...`` or escape the repository.
"""

from __future__ import annotations

import os
import re
import subprocess
from pathlib import Path

MAX_OUTPUT_CHARS = 20_000
GIT_TIMEOUT_SECONDS = 30

_REV_RE = re.compile(r"^[A-Za-z0-9._/@^~{}:+-]+(\.\.\.?[A-Za-z0-9._/@^~{}:+-]+)?$")
_FULL_HASH_RE = re.compile(r"\b[0-9a-f]{40}\b")


class GitError(Exception):
    """A git command failed or an argument was rejected."""


class Repo:
    def __init__(self, path: str | os.PathLike[str], max_output_chars: int = MAX_OUTPUT_CHARS):
        self.max_output_chars = max_output_chars
        candidate = Path(path).expanduser().resolve()
        if not candidate.is_dir():
            raise GitError(f"Not a directory: {candidate}")
        self.root = candidate
        top = self.git("rev-parse", "--show-toplevel").strip()
        self.root = Path(top).resolve()

    # ------------------------------------------------------------------ git
    def git(self, *args: str, cap: bool = True, ok_codes: tuple[int, ...] = (0,)) -> str:
        cmd = ["git", "-c", "core.quotepath=false", "--no-pager", "-C", str(self.root), *args]
        env = {**os.environ, "GIT_TERMINAL_PROMPT": "0", "LC_ALL": "C.UTF-8"}
        try:
            proc = subprocess.run(
                cmd,
                capture_output=True,
                text=True,
                encoding="utf-8",
                errors="replace",
                timeout=GIT_TIMEOUT_SECONDS,
                env=env,
                stdin=subprocess.DEVNULL,
            )
        except subprocess.TimeoutExpired as exc:
            raise GitError(f"git timed out after {GIT_TIMEOUT_SECONDS}s") from exc
        except FileNotFoundError as exc:
            raise GitError("git executable not found") from exc
        if proc.returncode not in ok_codes:
            message = (proc.stderr or proc.stdout).strip()
            raise GitError(message or f"git exited with status {proc.returncode}")
        return truncate(proc.stdout, self.max_output_chars) if cap else proc.stdout

    # ----------------------------------------------------------- validation
    @staticmethod
    def safe_rev(rev: str) -> str:
        rev = (rev or "").strip()
        if not rev or rev.startswith("-") or not _REV_RE.match(rev):
            raise GitError(f"Invalid revision: {rev!r}")
        return rev

    def safe_path(self, rel: str) -> str:
        """Validate a repo-relative path and return it with forward slashes."""
        rel = (rel or "").strip().replace("\\", "/")
        if not rel:
            raise GitError("Empty path")
        if "\x00" in rel or rel.startswith("-") or rel.startswith("/") or re.match(r"^[A-Za-z]:", rel):
            raise GitError(f"Path must be relative to the repository: {rel!r}")
        parts = [p for p in rel.split("/") if p not in ("", ".")]
        if ".." in parts:
            raise GitError(f"Path may not contain '..': {rel!r}")
        resolved = (self.root / Path(*parts)).resolve() if parts else self.root
        try:
            resolved.relative_to(self.root)
        except ValueError as exc:
            raise GitError(f"Path escapes the repository: {rel!r}") from exc
        return "/".join(parts)

    # -------------------------------------------------------------- queries
    def resolve_commit(self, rev: str) -> str | None:
        """Return the full hash of ``rev`` if it names a commit, else None."""
        try:
            rev = self.safe_rev(rev)
            return self.git("rev-parse", "--verify", "--quiet", f"{rev}^{{commit}}").strip() or None
        except GitError:
            return None

    def path_exists_at_head(self, rel: str) -> bool:
        try:
            self.git("cat-file", "-e", f"HEAD:{self.safe_path(rel)}")
            return True
        except GitError:
            return False


def truncate(text: str, limit: int = MAX_OUTPUT_CHARS) -> str:
    if len(text) <= limit:
        return text
    omitted = len(text) - limit
    return text[:limit] + f"\n... [output truncated, {omitted} more characters. Narrow your query.]"


def full_hashes_in(text: str) -> set[str]:
    return set(_FULL_HASH_RE.findall(text))
