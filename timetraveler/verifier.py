"""Check an answer's claims against the real repository.

The model's answer is only trusted where it can be tied to evidence:

* commit hashes  - must resolve to a real commit AND have been returned by a tool,
* files / lines  - the file must exist; a cited line can't be past the end of the file,
* code names     - identifiers in `backticks` must appear in tool output or in the repo,
* quotes         - text in "quotes" or > blockquotes must appear verbatim in tool output.

None of this proves a claim is *true* (an explanation can still be wrong), but it catches
the common failure of a model inventing a hash, file, function or quotation.
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field

from .gitrepo import GitError, Repo
from .tools import ToolBox

_HASH_RE = re.compile(r"\b[0-9a-f]{7,40}\b")
_PATH = r"[A-Za-z0-9_][\w./-]*\.[A-Za-z][A-Za-z0-9]{0,7}"
_DASH = "-‐‑‒–—―"
_COLON_REF_RE = re.compile(rf"(?<![\w/.-])({_PATH}):(\d+)(?:[{_DASH}](\d+))?")
_WORD_REF_RE = re.compile(rf"(?<![\w/.-])({_PATH})[,\s]+(?:at\s+)?lines?\s+(\d+)(?:\s*[{_DASH}]\s*(\d+))?", re.I)
_BACKTICK_RE = re.compile(r"`([^`\n]{2,80})`")
_DOTTED_RE = re.compile(r"^(?:[A-Za-z_]\w*)(?:\.[A-Za-z_]\w*)*(?:\(\))?$")
_PATHLIKE_RE = re.compile(rf"^{_PATH}$")
# A quotation may wrap over several lines, but never across a blank line (paragraph break).
_QUOTE_RES = [
    re.compile(r'"((?:(?!\n[ \t]*\n)[^"]){20,400})"'),
    re.compile("“((?:(?!\n[ \t]*\n)[^”]){20,400})”"),
]
_SPAN_RE = re.compile('"([^"]+)"|“([^”]+)”')
_QUOTE_EDGE =" .,;:\"'“”‘’*_"
_FILE_EXTS = {
    "py", "js", "ts", "tsx", "jsx", "md", "json", "toml", "txt", "yaml", "yml", "cfg", "ini", "html",
    "css", "java", "go", "rs", "c", "cpp", "h", "rb", "sh", "ps1", "lock", "cs", "php", "sql", "xml",
}
_MIN_QUOTE_SEGMENT = 15


@dataclass
class Verification:
    verified_commits: list[str] = field(default_factory=list)
    unknown_commits: list[str] = field(default_factory=list)  # not a commit in this repo
    unseen_commits: list[str] = field(default_factory=list)  # real, but no tool returned it
    unknown_files: list[str] = field(default_factory=list)
    bad_line_refs: list[str] = field(default_factory=list)
    unknown_identifiers: list[str] = field(default_factory=list)
    unfound_quotes: list[str] = field(default_factory=list)

    @property
    def ok(self) -> bool:
        return not self.problems

    @property
    def problems(self) -> list[str]:
        out = [f"commit {h}: does not exist in this repository" for h in self.unknown_commits]
        out += [f"commit {h}: exists but was never returned by any tool (cited from memory?)" for h in self.unseen_commits]
        out += [f"file {f}: not found in the repository" for f in self.unknown_files]
        out += [f"line reference {r}" for r in self.bad_line_refs]
        out += [f"`{i}`: this name appears in no tool output and nowhere in the repository" for i in self.unknown_identifiers]
        out += [f'quote "{q}": not found verbatim in any tool output' for q in self.unfound_quotes]
        return out


# ------------------------------------------------------------------ helpers
def extract_hash_candidates(text: str) -> list[str]:
    """Hex tokens that look like abbreviated commit hashes (need a digit and a letter)."""
    seen: dict[str, None] = {}
    for token in _HASH_RE.findall(text):
        if re.search(r"\d", token) and re.search(r"[a-f]", token):
            seen.setdefault(token, None)
    return list(seen)


def normalize(text: str) -> str:
    """Make quote comparison forgiving about markdown, whitespace, case and fancy punctuation."""
    text = (
        text.replace("‘", "'").replace("’", "'").replace("“", '"').replace("”", '"')
        .replace("`", "").replace("*", "")
    )
    text = re.sub(f"[{_DASH}]", "-", text)
    return re.sub(r"\s+", " ", text).strip().lower()


def _code_shaped(segment: str) -> bool:
    """snake_case, camelCase or PascalCase, i.e. clearly a code name and not an English word."""
    return "_" in segment.strip("_") or bool(re.search(r"[a-z][A-Z]", segment))


def extract_quotes(answer: str) -> list[str]:
    quotes: list[str] = []
    block: list[str] = []

    def flush() -> None:
        if block:
            text = " ".join(b for b in block if b)
            # '> "A" "B"' or '> "text..." (my comment)': check each quoted span on its own and
            # ignore whatever sits outside the quotation marks.
            spans = [m.group(1) or m.group(2) for m in _SPAN_RE.finditer(text)]
            quotes.extend(spans if spans else [text])
            block.clear()

    for line in answer.splitlines():
        stripped = line.strip()
        if stripped.startswith(">"):
            block.append(stripped.lstrip("> ").strip())
        else:
            flush()
    flush()

    prose = "\n".join(line for line in answer.splitlines() if not line.strip().startswith(">"))
    for rx in _QUOTE_RES:
        for match in rx.finditer(prose):
            text = match.group(1)
            if len(text.split()) >= 4:  # skip scare quotes and short labels
                quotes.append(text)
    return quotes


def _quote_segments(quote: str) -> list[str]:
    parts = re.split(r"\[\s*\.\.\.\s*\]|\.\.\.|…", quote)
    cleaned = [p.strip(_QUOTE_EDGE) for p in parts]
    return [p for p in cleaned if len(p) >= _MIN_QUOTE_SEGMENT]


# ------------------------------------------------------------------- checks
class _Checker:
    def __init__(self, repo: Repo, tools: ToolBox, extra_evidence: str):
        self.repo = repo
        self.tools = tools
        self.raw_corpus = "\n".join([*tools.evidence, extra_evidence])
        self.corpus = normalize(self.raw_corpus)
        self._tracked: set[str] | None = None
        self._line_counts: dict[str, int | None] = {}
        self._ident_cache: dict[str, bool] = {}

    # files -----------------------------------------------------------------
    @property
    def tracked(self) -> set[str]:
        if self._tracked is None:
            try:
                self._tracked = {p for p in self.repo.git("ls-files", cap=False).splitlines() if p}
            except GitError:
                self._tracked = set()
        return self._tracked

    def file_known(self, path: str) -> bool:
        path = path.replace("\\", "/").lstrip("./")
        known = self.tracked | self.tools.seen_paths
        if path in known:
            return True
        if "/" not in path:  # a bare file name, e.g. `http_client.py`
            return any(p.rsplit("/", 1)[-1] == path for p in known)
        # a path relative to a package directory, e.g. `flask/sessions.py` for src/flask/sessions.py
        return any(p.endswith("/" + path) for p in known)

    def line_count(self, path: str) -> int | None:
        path = path.replace("\\", "/").lstrip("./")
        if path not in self._line_counts:
            try:
                text = self.repo.git("show", f"HEAD:{self.repo.safe_path(path)}", cap=False)
                self._line_counts[path] = len(text.splitlines())
            except GitError:
                self._line_counts[path] = None
        return self._line_counts[path]

    # names -----------------------------------------------------------------
    def name_exists(self, name: str) -> bool:
        if name in self._ident_cache:
            return self._ident_cache[name]
        found = re.search(rf"(?<![A-Za-z0-9_]){re.escape(name)}(?![A-Za-z0-9_])", self.raw_corpus) is not None
        if not found:
            try:
                found = bool(self.repo.git("grep", "-l", "-F", "-w", "-e", name, "HEAD", ok_codes=(0, 1)).strip())
            except GitError:
                found = False
        self._ident_cache[name] = found
        return found


def verify_answer(answer: str, repo: Repo, tools: ToolBox, extra_evidence: str = "") -> Verification:
    """``extra_evidence`` is text the user supplied (questions, pasted code); it may be quoted back."""
    result = Verification()
    check = _Checker(repo, tools, extra_evidence)

    # commits
    for token in extract_hash_candidates(answer):
        full = repo.resolve_commit(token)
        if full is None:
            result.unknown_commits.append(token)
        elif full in tools.seen_commits:
            result.verified_commits.append(token)
        else:
            result.unseen_commits.append(token)

    # files and line numbers (path:12, path:12-20, "path line 12", "path, lines 12-20")
    plain = answer.replace("`", "")
    for rx in (_COLON_REF_RE, _WORD_REF_RE):
        for match in rx.finditer(plain):
            path, start, end = match.group(1), int(match.group(2)), match.group(3)
            if not check.file_known(path):
                if path not in result.unknown_files:
                    result.unknown_files.append(path)
                continue
            norm_path = path.replace("\\", "/").lstrip("./")
            if norm_path in tools.historic_paths:
                continue  # inspected at an older revision: HEAD line count is not comparable
            total = check.line_count(norm_path)
            last = int(end) if end else start
            if total is not None and (start < 1 or last > total):
                ref = f"{path}:{start}" + (f"-{end}" if end else "")
                note = f"{ref} is past the end of the file ({total} lines at HEAD)"
                if note not in result.bad_line_refs:
                    result.bad_line_refs.append(note)

    # backticked code names and file names
    for token in dict.fromkeys(m.group(1).strip() for m in _BACKTICK_RE.finditer(answer)):
        if _PATHLIKE_RE.match(token) and (token.rsplit(".", 1)[-1].lower() in _FILE_EXTS):
            if not check.file_known(token) and token not in result.unknown_files:
                result.unknown_files.append(token)
            continue
        if not _DOTTED_RE.match(token):
            continue  # commands, flags, expressions: not a single name we can look up
        segments = token.removesuffix("()").split(".")
        if not (token.endswith("()") or any(_code_shaped(s) for s in segments)):
            continue  # plain words such as `fallback` or `urllib`
        missing = [s for s in segments if len(s) > 1 and not check.name_exists(s)]
        if missing:
            result.unknown_identifiers.append(token)

    # quotations must be verbatim
    for quote in extract_quotes(answer):
        for segment in _quote_segments(quote):
            if normalize(segment) not in check.corpus:
                result.unfound_quotes.append(segment[:120])
                break
    return result
