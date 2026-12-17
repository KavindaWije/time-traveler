"""Cheap, model-free first step: find commits whose messages mention the question's rarest words.

Most "why was this written?" questions are answered by one commit message. Searching messages
for the question's distinctive words (no LLM, a few `git log --grep` calls) lets the model start
with the likely commits already in front of it, which saves several slow, token-hungry tool
round-trips. The digest is only a lead: the model can ignore it and investigate further, and it
is recorded as evidence so the verifier can check quotes and hashes taken from it.
"""

from __future__ import annotations

import re
from dataclasses import dataclass

from .gitrepo import GitError
from .tools import ToolBox
from .verifier import _code_shaped, extract_hash_candidates

STOPWORDS = set(
    """about above after again against also another because been before being below between both could did does doing
    done down during each either else ever every file files first flask from function functions further give given have
    having here how into introduced introduce just last latest made make many method might more most much must name
    never only other over code commit commits repo repository same should since some such than that their them then
    there these they this those through under until used uses using very want was were what when where which while who
    whom whose why will with without would write written wrote your source class classes changed change changes
    modified added removed remove add created create update updated tell show source please explain does""".split()
)
MAX_KEYWORDS = 6
MAX_HITS_PER_KEYWORD = 30  # a word in more messages than this is too common to be a good lead
MAX_COMMITS = 5
BODY_CHARS = 420


@dataclass
class Lead:
    full: str
    short: str
    date: str
    author: str
    subject: str
    body: str
    score: float = 0.0


def keywords(question: str) -> list[str]:
    """Distinctive words from the question's first paragraph (pasted code below it is ignored)."""
    head = question.split("\n\n")[0][:300]
    seen: dict[str, None] = {}
    for word in re.findall(r"[A-Za-z_][A-Za-z0-9_]{3,}", head):
        if word.lower() not in STOPWORDS:
            seen.setdefault(word, None)
    ordered = sorted(seen, key=lambda w: (not _code_shaped(w), -len(w)))  # identifiers first, then longer words
    return ordered[:MAX_KEYWORDS]


def _stem(word: str) -> str:
    """Crude stemming so 'refactored' finds 'refactor' and 'loading' finds 'load'."""
    for suffix in ("ing", "ed", "es", "s"):
        if len(word) > len(suffix) + 3 and word.lower().endswith(suffix):
            return word[: -len(suffix)]
    return word


def _commits_mentioning(tools: ToolBox, word: str) -> list[str]:
    out = tools.repo.git("log", "--no-merges", "-i", "-F", f"--grep={_stem(word)}", "--format=%H", "-n", str(MAX_HITS_PER_KEYWORD + 1), "--all", cap=False)
    return out.split()


def find_leads(tools: ToolBox, question: str) -> tuple[list[Lead], list[str]]:
    """Return (candidate commits, identifiers that no commit message mentions)."""
    repo = tools.repo
    scores: dict[str, float] = {}
    silent: list[str] = []
    for word in keywords(question):
        try:
            hits = _commits_mentioning(tools, word)
        except GitError:
            continue
        if not hits:
            if _code_shaped(word):
                silent.append(word)
            continue
        if len(hits) > MAX_HITS_PER_KEYWORD:
            continue
        for h in hits:
            scores[h] = scores.get(h, 0.0) + 1.0 / len(hits)

    # Commits the user named explicitly always come first.
    for token in extract_hash_candidates(question.split("\n\n")[0]):
        full = repo.resolve_commit(token)
        if full:
            scores[full] = scores.get(full, 0.0) + 10.0

    leads: list[Lead] = []
    for full, score in sorted(scores.items(), key=lambda kv: -kv[1])[:MAX_COMMITS]:
        raw = repo.git("show", "-s", "--date=short", "--format=%an%x1f%ad%x1f%s%x1f%b", full, cap=False)
        author, date, subject, body = (raw.split("\x1f") + ["", "", "", ""])[:4]
        leads.append(Lead(full, full[:10], date, author, subject, " ".join(body.split()), score))
    return leads, silent


def build_digest(tools: ToolBox, question: str) -> str:
    """Text for the model, or '' when the search found nothing useful. Also records it as evidence."""
    leads, silent = find_leads(tools, question)
    if not leads and not silent:
        return ""
    lines = ["[Automatic keyword search of commit messages. These are leads only; they may be irrelevant.]"]
    for lead in leads:
        body = lead.body if len(lead.body) <= BODY_CHARS else lead.body[:BODY_CHARS].rstrip() + " ..."
        lines.append(f"- {lead.short} {lead.date} {lead.author}: {lead.subject}" + (f"\n  {body}" if body else ""))
    if silent:
        lines.append("No commit message mentions: " + ", ".join(silent))
    digest = "\n".join(lines)
    # so the verifier accepts hashes/quotes the model takes from this text
    tools.seen_commits |= {lead.full for lead in leads}
    tools.evidence.append(digest + "\n" + "\n".join(f"{l.full} {l.body}" for l in leads))
    return digest
