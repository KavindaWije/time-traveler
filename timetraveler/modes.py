"""Choosing between the two answer modes, and the no-LLM lookup the fast mode uses.

explain      -- pasted code, "what does this do?": one model call, no tools, a few seconds.
investigate  -- history questions (why / when / who ...): the full tool loop with citations.
"""

from __future__ import annotations

import re

from .gitrepo import GitError, Repo

MODES = ("auto", "explain", "investigate")

# Words that mean the user wants history, not just a reading of the code.
_HISTORY = re.compile(
    r"\b(why|when|who|whom|history|histor\w+|commits?|committed|introduc\w+|chang\w+|"
    r"authors?|wrote|written|reasons?|blame|originally|added|removed|deleted|renamed|"
    r"versions?|releas\w+|since|PRs?|pull request|issues?|evolv\w+|refactor\w*)\b",
    re.IGNORECASE,
)
_CODE_LINE = re.compile(
    r"^\s{2,}\S|[{};]\s*$|^\s*(def|class|return|import|from|if|elif|else|for|while|try|except|with|"
    r"function|const|let|var|public|private|static|async|await|@)\b|\w\(.*\)|\s=\s|=>|->"
)


def looks_like_code(text: str) -> bool:
    """True when the message contains a pasted code snippet (3+ lines, mostly code-shaped)."""
    if "```" in text:
        return True
    lines = [ln for ln in text.splitlines() if ln.strip()]
    if len(lines) < 3:
        return False
    return sum(1 for ln in lines if _CODE_LINE.search(ln)) >= max(2, len(lines) // 2)


def split_question_and_code(text: str) -> tuple[str, str]:
    """Separate the user's own words from the pasted snippet (best effort)."""
    fenced = re.findall(r"```[^\n]*\n(.*?)```", text, re.DOTALL)
    if fenced:
        return re.sub(r"```.*?```", " ", text, flags=re.DOTALL).strip(), "\n".join(fenced)
    words, code = [], []
    for ln in text.splitlines():
        (code if _CODE_LINE.search(ln) or (code and ln.startswith((" ", "\t"))) else words).append(ln)
    return "\n".join(words).strip(), "\n".join(code)


def choose_mode(question: str, requested: str = "auto") -> str:
    if requested in ("explain", "investigate"):
        return requested
    if not looks_like_code(question):
        return "investigate"
    words, _ = split_question_and_code(question)
    return "investigate" if _HISTORY.search(words) else "explain"


def locate_snippet(repo: Repo, code: str, max_tries: int = 4) -> str | None:
    """Find where a pasted snippet lives at HEAD with plain git grep (no LLM, well under a second).

    Tries the longest distinctive lines first; returns "path:line" for the first line that
    matches in at most 3 places, or None.
    """
    candidates = sorted(
        {ln.strip() for ln in code.splitlines() if len(ln.strip()) >= 12 and not ln.strip().startswith(("#", "//"))},
        key=len,
        reverse=True,
    )
    for line in candidates[:max_tries]:
        try:
            out = repo.git("grep", "-n", "-I", "-F", "--max-count=3", "-e", line, "HEAD", ok_codes=(0, 1))
        except GitError:
            continue
        hits = [h for h in out.splitlines() if h.startswith("HEAD:")]
        if 1 <= len(hits) <= 3:
            path, lineno = hits[0][len("HEAD:"):].split(":", 2)[:2]
            return f"{path}:{lineno}"
    return None
