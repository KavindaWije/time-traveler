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

```
py -m venv .venv
.venv\Scripts\python -m pip install -r requirements.txt
set ANTHROPIC_API_KEY=sk-ant-...    # PowerShell: $env:ANTHROPIC_API_KEY = "sk-ant-..."
.venv\Scripts\python -m timetraveler ask --repo C:\path\to\repo "Why does parse_config retry 3 times?"
.venv\Scripts\python -m timetraveler chat --repo C:\path\to\repo
```

Paste code to explain with `... ask --repo . -` and pipe the code into stdin.

## LLM client

`timetraveler/http_client.py` picks the client automatically: the official `anthropic` SDK when it imports, otherwise a small standard-library HTTP client (same `messages.create` interface, retries on 429/5xx/529). The fallback exists because Windows Smart App Control can block the SDK's native `jiter` extension. The HTTP client needs `ANTHROPIC_API_KEY`.

## Tests

```
.venv\Scripts\python -m pytest
```

Tests use a throwaway git repo and a scripted fake model, so they need no API key or network.
