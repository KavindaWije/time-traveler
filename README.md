# Time Traveler

Ask questions about a git repository ("why does `fetch` retry 3 times?") and get answers backed by the repo's real history.

## How it works

1. Claude gets read-only git tools (`git_log`, `function_history`, `find_commits_by_content`, `show_commit`, `git_blame`, `git_diff`, `search_code`, `read_file`, `list_files`) and decides what to look up.
2. Every tool runs real `git` on the repo; facts (hashes, dates, authors, diffs) come from git, not the model.
3. Before you see an answer, every cited commit hash and `path:line` is checked: it must exist in the repo **and** have been returned by a tool during this investigation. If not, the model gets one chance to fix it; anything still unverified is shown as a warning.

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

With `GROQ_API_KEY` set, Groq is used automatically. Pick another model with `--model` or `$env:GROQ_MODEL` (default `llama-3.3-70b-versatile`; check console.groq.com/docs/models if it has been retired). To use Claude instead: `$env:ANTHROPIC_API_KEY = "sk-ant-..."` and `--provider anthropic`.

Free-tier note: prompts are sent to Groq's servers, so try it on non-private repos first. Free tiers have rate limits; requests that hit them are retried automatically.

Paste code to explain with `... ask --repo . -` and pipe the code into stdin.

## LLM client

The agent speaks one Anthropic-style interface and `make_client()` (in `timetraveler/http_client.py`) picks the backend:

- **Groq** (`openai_compat.py`): translates to/from the OpenAI chat format. Standard library only.
- **Claude**: the official `anthropic` SDK when it imports, otherwise a small standard-library HTTP client. The fallback exists because Windows Smart App Control can block the SDK's native `jiter` extension.

All backends retry rate limits and overloads. Tool output is capped at 8000 characters on Groq (free-tier token limits) and 20000 otherwise (`--max-output-chars`).

## Tests

```
.venv\Scripts\python -m pytest
```

Tests use a throwaway git repo and a scripted fake model, so they need no API key or network.
