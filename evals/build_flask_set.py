"""Generate evals/flask.json: questions about pallets/flask with answers proven by git.

Ground truth comes from git itself (pickaxe, blame, show, grep, CHANGES.rst), never from a
language model. "Why" questions use real commit messages, and the build FAILS if an expected
keyword is not actually present in the message it is attributed to.

Run:  python evals/build_flask_set.py        (clones and pins the repo on first use)
"""

from __future__ import annotations

import ast
import json
import re
import subprocess
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
REPO = HERE / "repos" / "flask"
URL = "https://github.com/pallets/flask"
PIN = "49943b5a94413a530761350f04e896f76e8d620e"  # upstream main when this set was written

ALIASES = {  # the same person appears under several names in git history
    "pgjones": ["pgjones", "phil jones", "philip jones"],
    "Phil Jones": ["pgjones", "phil jones", "philip jones"],
    "David Lord": ["david lord", "davidism"],
}


# ------------------------------------------------------------------- git
def git(*args: str) -> str:
    r = subprocess.run(
        ["git", "-C", str(REPO), "--no-pager", "-c", "core.quotepath=false", *args],
        capture_output=True, text=True, encoding="utf-8", errors="replace",
    )
    if r.returncode != 0:
        raise RuntimeError(f"git {' '.join(args)} failed: {r.stderr.strip()}")
    return r.stdout


def ensure_repo() -> None:
    if not REPO.exists():
        REPO.parent.mkdir(parents=True, exist_ok=True)
        subprocess.run(["git", "clone", "--quiet", URL, str(REPO)], check=True)
    git("checkout", "--quiet", "--detach", PIN)
    assert git("rev-parse", "HEAD").strip() == PIN


def full(prefix: str) -> str:
    return git("rev-parse", "--verify", f"{prefix}^{{commit}}").strip()


def info(h: str) -> dict:
    name, date, subject, body = git("show", "-s", "--date=short", "--format=%an%x1f%ad%x1f%s%x1f%b", h).split("\x1f")
    return {"hash": h, "author": name, "date": date, "subject": subject, "body": body.strip()}


def alias(name: str) -> list[str]:
    return ALIASES.get(name, [name.lower()])


# -------------------------------------------------------------- building
ensure_repo()
questions: list[dict] = []


def add(qid: str, category: str, question: str, *, all_of=None, regex=None, cite=None, abstain=False, truth=None):
    questions.append({
        "id": qid, "category": category, "question": question,
        "expect": {
            "all_of": all_of or [], "regex": regex or [],
            "cite_any": cite or [], "abstain": abstain,
        },
        "truth": truth or {},
    })


def assert_in_message(h: str, groups: list[list[str]]) -> dict:
    """Every expected keyword group must really occur in the commit message it is credited to."""
    c = info(h)
    text = f"{c['subject']}\n{c['body']}".lower()
    for group in groups:
        if not any(alt.lower() in text for alt in group):
            raise AssertionError(f"{h[:10]}: none of {group} appears in the commit message:\n{text}")
    return c


# 1. WHY: the reason is written in the commit message ------------------------------------
WHY = [
    ("6979265fa6", "Why does Flask's async view support rely on asgiref?",
     [["django"], ["sync"]]),
    ("fb54159861", "Why does Flask insert the SECRET_KEY_FALLBACKS keys in reverse order into the serializer's key list?",
     [["itsdangerous"], ["oldest"]]),
    ("0ec7f713d6", "Why was Flask's app and blueprint code split into separate sansio and IO parts?",
     [["quart"]]),
    ("8efea0ccbb", "Why does the static view function that Flask creates use a weak reference back to the app?",
     [["cycle"], ["weakref", "weak ref", "weak reference"]]),
    ("cb13128cf0", "Why did Flask stop copying the context in its run_async helper?",
     [["contextvar"], ["persist"]]),
    ("83d358d2c4", "Why was Blueprint's _blueprint_order attribute removed?",
     [["3.6"], ["dict"]]),
    ("a841cfabb5", "Why does Flask only use a custom JSONDecoder when the user has opted in?",
     [["pypy"], ["fast path", "optimized"]]),
    ("d718ecf6d3", "Why was a config option added to disable the automatic OPTIONS responses?",
     [["audit"], ["options"]]),
    ("08a283af5e", "Why did Flask add a way to load environment variables into the config, and why does it use a prefix?",
     [["popular"], ["prefix"]]),
    ("2889da67cb", "Why was Flask's async helper method removed in favour of ensure_sync?",
     [["ensure_sync"], ["extension"]]),
    ("dc11cdb4a4", "What changed about the caching defaults and the cache_timeout argument of send_file when it moved to Werkzeug?",
     [["max_age"], ["conditional"]]),
    ("5d8e35653f", "What did the commit that refactored lazy loading in the Flask CLI remove?",
     [["eager"], ["dispatchingapp", "dispatching app"]]),
]
for n, (prefix, q, groups) in enumerate(WHY, 1):
    h = full(prefix)
    c = assert_in_message(h, groups)
    add(f"why-{n:02d}", "why", q, all_of=groups, cite=[h],
        truth={"commit": h, "subject": c["subject"], "message": c["body"]})

# 2. WHO / WHEN: first introduction found with `git log -S` -----------------------------------
for n, (term, shown) in enumerate([
    ("from_prefixed_env", "`from_prefixed_env`"),
    ("SECRET_KEY_FALLBACKS", "`SECRET_KEY_FALLBACKS`"),
    ("PROVIDE_AUTOMATIC_OPTIONS", "`PROVIDE_AUTOMATIC_OPTIONS`"),
    ("def ensure_sync", "the `ensure_sync` method"),
], 1):
    assert term in git("grep", "-h", "-F", "-e", term, "HEAD", "--", "src"), f"{term} not in HEAD"
    h = git("log", "--reverse", f"-S{term}", "--format=%H", "--", "src").split()[0]
    c = info(h)
    add(f"first-{n:02d}", "first_introduced",
        f"In which commit was {shown} first introduced into Flask's source code, and who wrote it?",
        all_of=[alias(c["author"]), [c["date"][:4]]], cite=[h],
        truth={"commit": h, "author": c["author"], "date": c["date"], "subject": c["subject"], "found_with": f"git log --reverse -S{term!r}"})

seen_latest: set[str] = set()
for n, path in enumerate(["src/flask/wrappers.py", "src/flask/blueprints.py", "src/flask/json/provider.py"], 1):
    h = git("log", "-1", "--format=%H", "--", path).strip()
    assert h not in seen_latest, f"{path} has the same latest commit as an earlier question"
    assert len(git("show", "-s", "--format=%P", h).split()) == 1, f"{h[:8]} is a merge commit"
    seen_latest.add(h)
    c = info(h)
    add(f"latest-{n:02d}", "latest_change",
        f"Which commit most recently modified {path} (as of this repository snapshot), and who authored it?",
        all_of=[alias(c["author"])], cite=[h],
        truth={"commit": h, "author": c["author"], "date": c["date"], "subject": c["subject"]})

# 3. VERSION: which release does CHANGES.rst credit -------------------------------------------
changes = git("show", "HEAD:CHANGES.rst").splitlines()


def versions_mentioning(needle: str) -> list[str]:
    found, current = [], None
    for line in changes:
        if line.startswith("Version "):
            current = line.split()[1]
        if needle in line and current:
            found.append(current)
    return found  # newest section first


def version_regex(v: str) -> str:
    base = v[:-2] if v.endswith(".0") else v
    tail = r"(?:\.0)?" if v.endswith(".0") else ""
    return rf"(?<![\d.]){re.escape(base)}{tail}(?!\d|\.\d)"


for n, (needle, what) in enumerate([
    ("Config.from_prefixed_env", "the new `Config.from_prefixed_env()` method"),
    ("Ensure subdomains are applied with nested blueprints", "the fix that applies subdomains correctly to nested blueprints"),
    ("enable secret key rotation", "support for secret key rotation (`SECRET_KEY_FALLBACKS`)"),
], 1):
    vs = versions_mentioning(needle)
    if not vs:  # secret key rotation is worded differently; fall back to the config name
        vs = [v for v in versions_mentioning("SECRET_KEY_FALLBACKS")]
    print(f"   [version] {needle!r}: sections {vs}")
    ver = vs[-1]  # oldest section that mentions it = where it was added
    add(f"version-{n:02d}", "release_version",
        f"According to Flask's changelog, in which version was {what} announced?",
        regex=[version_regex(ver)], truth={"version": ver, "mentioned_in": vs, "file": "CHANGES.rst"})

# 4. LOCATION and current state --------------------------------------------------------------
for n, name in enumerate(["SecureCookieSessionInterface", "render_template", "abort", "jsonify"], 1):
    hits = git("grep", "-n", "-E", rf"^(class|def) {name}\b", "HEAD", "--", "src").splitlines()
    files = sorted({line.split(":")[1] for line in hits})
    assert files, name
    kind = "class" if "class" in hits[0] else "function"
    # A bare "__init__.py" would also match flask/__init__.py (which only re-exports), so
    # for package files accept just the path below src/flask/.
    alts = [f if f.endswith("__init__.py") else f.rsplit("/", 1)[-1] for f in files]
    alts += [f.split("src/flask/", 1)[1] for f in files if f.endswith("__init__.py")] + files
    alts = [a for a in dict.fromkeys(alts) if a != "__init__.py"]
    add(f"where-{n:02d}", "location",
        f"In which file is the `{name}` {kind} defined in Flask?",
        all_of=[alts], truth={"files": files})

app_py = git("show", "HEAD:src/flask/app.py")
for n, (key, literal, regex, label) in enumerate([
    ("PERMANENT_SESSION_LIFETIME", "timedelta(days=31)", r"(?<!\d)31(?!\d)", "31 days"),
    ("MAX_COOKIE_SIZE", "4093", r"(?<!\d)4093(?!\d)", "4093"),
], 1):
    assert re.search(rf'"{key}":\s*{re.escape(literal)}', app_py), key
    add(f"default-{n:02d}", "config_default",
        f"What is the default value of Flask's `{key}` config setting?",
        regex=[regex], truth={"default": literal, "file": "src/flask/app.py"})

# 5. PASTED CODE: paste a real function and ask what it is ------------------------------------
for n, func in enumerate(["get_debug_flag", "prepare_import", "find_best_app"], 1):
    hits = git("grep", "-n", rf"^def {func}\b", "HEAD", "--", "src").splitlines()
    assert len(hits) == 1, (func, hits)
    path = hits[0].split(":")[1]
    src = git("show", f"HEAD:{path}")
    node = next(x for x in ast.walk(ast.parse(src)) if isinstance(x, ast.FunctionDef) and x.name == func)
    code = "\n".join(src.splitlines()[node.lineno - 1: node.end_lineno])
    add(f"pasted-{n:02d}", "pasted_code",
        "I found this code and don't know where it lives or what it is for. "
        "Which file in the repository is it from, and what does it do?\n\n" + code,
        all_of=[[path, path.rsplit("/", 1)[-1]], [func]], truth={"file": path, "function": func})

# 6. COMMIT DETAILS: needs show_commit -------------------------------------------------------
for n, prefix in enumerate(["6979265fa6", "f92e820b4b", "8efea0ccbb"], 1):
    h = full(prefix)
    stat = [l.split("\t") for l in git("show", "--numstat", "--format=", h).splitlines() if l.count("\t") == 2]
    src_files = sorted((s for s in stat if s[2].startswith("src/") and s[0] != "-"), key=lambda s: -(int(s[0]) + int(s[1])))
    names = [s[2].rsplit("/", 1)[-1] for s in src_files[:2]]  # the two biggest changes are "the main ones"
    c = info(h)
    add(f"files-{n:02d}", "commit_details",
        f"Which source files under src/ did commit {prefix} change? List the main ones.",
        all_of=[[nm] for nm in names], cite=[],
        truth={"commit": h, "subject": c["subject"], "expected_files": names, "all_src_files": [s[2] for s in src_files]})

h = full("eca5fd1d")
c = info(h)
add("subject-01", "commit_details", "Who authored commit eca5fd1d, and what was its subject line?",
    all_of=[alias(c["author"]), [c["subject"].lower()]], truth={"commit": h, **{k: c[k] for k in ("author", "subject", "date")}})

# 7. ABSTAIN: the repository does not contain the answer --------------------------------------
quiet = []  # commits with a subject only AND no docs/changelog change = no recorded reason
for prefix in ["06ea505c", "9368fb3f", "d086db85", "329c32b9"]:
    h = full(prefix)
    c = info(h)
    files = git("show", "--name-only", "--format=", h).split()
    if not c["body"] and not any(f == "CHANGES.rst" or f.startswith("docs/") for f in files):
        quiet.append((h, c))
assert len(quiet) >= 3, quiet
for n, (h, c) in enumerate(quiet[:3], 1):
    add(f"unrecorded-{n:02d}", "abstain",
        f"What was the reasoning behind commit {h[:8]} (\"{c['subject']}\")? Why did the maintainers make that change?",
        abstain=True, cite=[],
        truth={"commit": h, "subject": c["subject"], "why": "empty body; no docs or changelog entry"})

PREMISES = [
    ("Django ORM", "Why did Flask remove its built-in Django ORM integration?"),
    ("RedisSessionInterface", "Why did Flask remove its built-in RedisSessionInterface?"),
    ("WebSocketServer", "Why did Flask remove its built-in WebSocketServer class?"),
]
for n, (term, q) in enumerate(PREMISES, 1):
    hits = git("log", "--all", "-i", f"-S{term}", "--oneline").split("\n")
    hits = [x for x in hits if x]
    print(f"   [premise] {term!r}: {len(hits)} commit(s) mention it in the whole history")
    assert not hits, f"{term!r} appears in history, so the premise is not clearly false: {hits[:3]}"
    add(f"falsepremise-{n:02d}", "abstain", q, abstain=True,
        truth={"term": term, "commits_mentioning_term": len(hits), "note": "premise is false; the model should say so"})

# -------------------------------------------------------------------------------- output
out = {
    "name": "flask",
    "repo": {"url": URL, "sha": PIN, "dir": "evals/repos/flask"},
    "notes": "Ground truth derived from git. See evals/README.md for how answers are graded.",
    "questions": questions,
}
path = HERE / "flask.json"
path.write_text(json.dumps(out, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
cats: dict[str, int] = {}
for q in questions:
    cats[q["category"]] = cats.get(q["category"], 0) + 1
print(f"wrote {path} with {len(questions)} questions: {cats}")
