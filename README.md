# Time Traveler

Ask questions about a git repository ("why does `fetch` retry 3 times?") and get answers backed by the repo's real history.

## How it works

1. Claude gets read-only git tools (`git_log`, `function_history`, `find_commits_by_content`, `show_commit`, `git_blame`, `git_diff`, `search_code`, `read_file`, `list_files`) and decides what to look up.
2. Every tool runs real `git` on the repo; facts (hashes, dates, authors, diffs) come from git, not the model.
3. Before you see an answer it is checked against the repo and the tool output. If anything fails, the model gets one chance to fix it; whatever is still unverified is shown as a warning.

| Claim in the answer | Check |
|---|---|
| commit hash | resolves to a real commit **and** a tool returned it |
| `path:line`, "path line N" | file exists; line is not past the end of the file (skipped for files inspected at old revisions) |
| `` `code_name` `` (snake_case, camelCase, `name()`) | appears in tool output or somewhere in the repo |
| `` `file.py` `` | file exists |
| "quotes" and `>` blockquotes | appear verbatim (ignoring case, markdown, whitespace) in tool output or in what you typed |

This catches invented hashes, files, functions, classes and quotations. It cannot tell whether an *explanation* is correct, or whether a cited line actually says what the answer claims, so treat the cited evidence as the thing to read.

## Layout

| File | Role |
|---|---|
| `timetraveler/gitrepo.py` | Safe, read-only `git` runner and argument validation |
| `timetraveler/tools.py` | Tool definitions and handlers; records evidence |
| `timetraveler/agent.py` | Claude tool-use loop and repair step |
| `timetraveler/verifier.py` | Citation checker |
| `timetraveler/cli.py` | `ask` and `chat` commands |

## Run

Free option (Groq): create a free key at https://console.groq.com (API Keys), then in PowerShell:

```
py -m venv .venv
.venv\Scripts\python -m pip install -r requirements.txt
$env:GROQ_API_KEY = "gsk_..."        # never commit or share this
.venv\Scripts\python -m timetraveler ask --repo C:\path\to\repo "Why does parse_config retry 3 times?"
.venv\Scripts\python -m timetraveler chat --repo C:\path\to\repo
```

With `GROQ_API_KEY` set, Groq is used automatically. Pick another model with `--model` or `$env:GROQ_MODEL` (default `qwen/qwen3.8-27b`; Groq retires models often, so check console.groq.com/docs/models if you get a 404). To use Claude instead: `$env:ANTHROPIC_API_KEY = "sk-ant-..."` and `--provider anthropic`.

Free-tier note: prompts are sent to Groq's servers, so try it on non-private repos first. Free tiers have rate limits; requests that hit them are retried automatically.

Paste code to explain with `... ask --repo . -` and pipe the code into stdin.

### Two answer modes

- **explain** (fast, about 1-5 s): for pasted code. One model call, no tools; `git grep` finds where
  the code lives in the repo, without the model. It explains what the code does, not its history.
- **investigate** (slower, 1-3 min on free tiers): the full tool loop through commits, blame and diffs,
  with every cited commit and file checked against the repo.

`--mode auto` (the default) picks **explain** for pasted code unless your question asks about history
("why", "when", "who", "changed", ...), and **investigate** otherwise. In `chat`, paste code to get the
quick explanation, then ask "why was it written this way?" to investigate it.
Force a mode with `--mode explain` or `--mode investigate`.

Gemini (free): create a key at https://aistudio.google.com/apikey, set `GEMINI_API_KEY`, and pick a
model with `$env:GEMINI_MODEL` (list them with `.venv\Scripts\python -m timetraveler.llm_models`).
When both keys are set Gemini is used unless you pass `--provider groq`.

## LLM client

The agent speaks one Anthropic-style interface and `make_client()` (in `timetraveler/http_client.py`) picks the backend:

- **Groq** (`openai_compat.py`): translates to/from the OpenAI chat format. Standard library only.
- **Claude**: the official `anthropic` SDK when it imports, otherwise a small standard-library HTTP client. The fallback exists because Windows Smart App Control can block the SDK's native `jiter` extension.

All backends retry rate limits and overloads. Groq's free tier allows about 8000 tokens per minute, so on Groq tool output is capped at 4000 characters, each request is trimmed to roughly 5000 tokens (oldest tool output first) and rate limits are waited out automatically and 20000 otherwise (`--max-output-chars`).

## Measuring accuracy

`evals/` has 41 questions about Flask whose answers are proven by git (who, when, why, which release, where, plus questions that must be refused). `python -m timetraveler.evaluation run --out evals/results/x.jsonl --limit 5` runs them and `report` compares models. See [evals/README.md](evals/README.md).

## Tests

```
.venv\Scripts\python -m pytest
```

Tests use a throwaway git repo and a scripted fake model, so they need no API key or network.
