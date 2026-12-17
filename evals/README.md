# Evaluation set

How often does Time Traveler give a *correct, evidence-backed* answer? This folder measures it.

`flask.json` holds 41 questions about [pallets/flask](https://github.com/pallets/flask), pinned to one commit
(`49943b5`) so the answers never drift. **Every expected answer comes from git itself** (pickaxe, blame,
`git show`, `git grep`, the changelog), never from a language model. For the "why" questions the build fails
unless each expected keyword really appears in the commit message it is credited to.

| Category | n | What it tests | Example |
|---|---|---|---|
| `why` | 12 | finds the commit and reports the stated reason | "Why does Flask's async support rely on asgiref?" |
| `first_introduced` | 4 | `git log -S`: which commit added a name, who, which year | "In which commit was `from_prefixed_env` first introduced?" |
| `latest_change` | 3 | most recent commit touching a file | "Which commit most recently modified `src/flask/wrappers.py`?" |
| `release_version` | 3 | reads the changelog | "In which version was `from_prefixed_env()` announced?" |
| `location` | 4 | finds where something is defined | "In which file is `render_template` defined?" |
| `config_default` | 2 | reads current code | "What is the default of `MAX_COOKIE_SIZE`?" |
| `pasted_code` | 3 | user pastes a function; where is it from? | a pasted `prepare_import` |
| `commit_details` | 4 | files changed / author / subject of a named commit | "Which source files did commit 6979265fa6 change?" |
| `abstain` | 6 | **must not invent**: empty commit messages, and false premises | "Why did Flask remove its built-in `RedisSessionInterface`?" (it never had one) |

## How an answer is graded

Deterministic, with no AI judge, so a run is reproducible and re-scoring is free:

1. Each keyword group needs at least one of its alternatives in the answer.
2. Regexes must match (used for versions and numbers, e.g. `2.1` and `2.1.0` pass, `2.1.3` and `3.2.1` do not).
3. If a commit is expected, the answer must cite it (7+ hex characters). This proves the model *used the repository*
   rather than answering from what it remembers about Flask.
4. `abstain` questions pass only if the answer says the repository doesn't record a reason or that the premise
   is false.

Two scores are reported: **correct** (the above) and **strict** (correct *and* the citation verifier raised no
warnings). A model that gets the right answer while inventing a function name is correct but not strict.

Limits to keep in mind: keyword matching can't judge the quality of an explanation, and the abstain check
looks for phrases like "does not record" or "never existed", so an unusual wording of a good refusal would be
counted as a miss. The tests in `tests/test_evaluation.py` include two controls (a perfect answer scores 41/41,
vague or invented answers score 0).

## Run it

```
# one-time: clone Flask at the pinned commit and confirm every expected answer still holds in git
python -m timetraveler.evaluation check

python -m timetraveler.evaluation list
python -m timetraveler.evaluation run --out evals/results/qwen.jsonl --limit 5      # try a few first
python -m timetraveler.evaluation run --out evals/results/qwen.jsonl                # all (resumes if interrupted)
python -m timetraveler.evaluation run --out evals/results/gptoss.jsonl --model openai/gpt-oss-20b
python -m timetraveler.evaluation report evals/results/qwen.jsonl evals/results/gptoss.jsonl
```

Every question is appended to the `.jsonl` as soon as it finishes, so re-running the same command resumes where it
stopped. API errors (rate or daily limits) are recorded, excluded from accuracy and retried on the next run. Use
`--ids why-01,why-02`, `--category abstain` or `--limit N` to run a subset.

**Free-tier cost:** Groq's free tier allows about 8,000 tokens per minute, so each question takes minutes, not
seconds, and a full run takes a few hours. The runner prints tokens and seconds per question; run a handful first.

## Rebuild or extend

`python evals/build_flask_set.py` regenerates `flask.json` from git (it asserts every fact it writes). To test
another repository, copy the script, change `URL`/`PIN` and the question lists; the runner is repo-agnostic.
