from timetraveler.tools import ToolBox
from timetraveler.verifier import extract_hash_candidates, verify_answer


def test_extract_ignores_words_and_dates():
    text = "Changed on 20240315 by decade-old code, see a1b2c3d and deadbeef12 and facade"
    assert extract_hash_candidates(text) == ["a1b2c3d", "deadbeef12"]


def test_real_hash_seen_in_tools_is_verified(sample_repo):
    box = ToolBox(sample_repo)
    box.run("git_log", {"path": "client.py"})
    short = sample_repo.hashes[1][:8]
    v = verify_answer(f"Retries were added in {short} (client.py:3).", sample_repo, box)
    assert v.ok and v.verified_commits == [short]


def test_fabricated_hash_is_flagged(sample_repo):
    v = verify_answer("It was added in abc1234.", sample_repo, ToolBox(sample_repo))
    assert v.unknown_commits == ["abc1234"] and not v.ok


def test_real_hash_never_returned_by_tools_is_flagged(sample_repo):
    short = sample_repo.hashes[0][:8]
    v = verify_answer(f"See {short}.", sample_repo, ToolBox(sample_repo))
    assert v.unseen_commits == [short] and not v.ok


def investigated(repo):
    """A ToolBox that has already looked at the history, like a real investigation."""
    box = ToolBox(repo)
    box.run("git_log", {"path": "client.py"})
    box.run("show_commit", {"rev": repo.hashes[1]})
    return box


# ----------------------------------------------------------- code identifiers
def test_invented_class_name_is_flagged(sample_repo):
    box = investigated(sample_repo)
    v = verify_answer("The new `StdlibHttpClient` class does the retry.", sample_repo, box)
    assert v.unknown_identifiers == ["StdlibHttpClient"] and not v.ok


def test_invented_function_call_is_flagged_even_if_plain_lowercase(sample_repo):
    v = verify_answer("It calls `backoff()` between attempts.", sample_repo, investigated(sample_repo))
    assert v.unknown_identifiers == ["backoff()"]


def test_real_names_pass_via_tool_output_or_repo(sample_repo):
    box = investigated(sample_repo)
    v = verify_answer("`fetch()` calls `http_get` and catches `TimeoutError`.", sample_repo, box)
    assert v.unknown_identifiers == []


def test_name_found_in_repo_even_if_no_tool_showed_it(sample_repo):
    v = verify_answer("See `http_get`.", sample_repo, ToolBox(sample_repo))
    assert v.unknown_identifiers == []  # found by git grep at HEAD


def test_plain_words_commands_and_flags_are_not_checked(sample_repo):
    text = "Run `git log -L`, set `fallback`, use `urllib`, keep `--verbose` and `a + b`."
    assert verify_answer(text, sample_repo, ToolBox(sample_repo)).ok


def test_dotted_name_checks_every_segment(sample_repo):
    box = investigated(sample_repo)
    assert verify_answer("`client.fetch_data`", sample_repo, box).unknown_identifiers == ["client.fetch_data"]


# -------------------------------------------------------------------- quotes
COMMIT_MSG = "Retry fetch: upstream API times out randomly"


def test_verbatim_commit_message_quote_passes_despite_markdown_and_case(sample_repo):
    box = investigated(sample_repo)
    for text in (f'Message: "{COMMIT_MSG}"', f"> **{COMMIT_MSG.upper()}**", f"“{COMMIT_MSG}” is the subject."):
        assert verify_answer(text, sample_repo, box).unfound_quotes == [], text


def test_altered_quote_is_flagged(sample_repo):
    v = verify_answer('Message: "Retry fetch because the upstream service is flaky"', sample_repo, investigated(sample_repo))
    assert len(v.unfound_quotes) == 1 and not v.ok


def test_blockquote_spanning_lines_and_ellipsis(sample_repo):
    box = investigated(sample_repo)
    ok = "> Retry fetch: upstream\n> API times out randomly"
    assert verify_answer(ok, sample_repo, box).unfound_quotes == []
    elided = '"Retry fetch: upstream API ... times out randomly"'
    assert verify_answer(elided, sample_repo, box).unfound_quotes == []
    bad = "> Retry fetch: upstream API ... was removed entirely in March"
    assert len(verify_answer(bad, sample_repo, box).unfound_quotes) == 1


def test_blockquote_that_also_has_quotation_marks(sample_repo):
    """Real free-model output: a '> "text"' blockquote wrapped in quote marks was wrongly rejected."""
    box = investigated(sample_repo)
    assert verify_answer(f'> "{COMMIT_MSG}."', sample_repo, box).unfound_quotes == []
    assert verify_answer(f"> “{COMMIT_MSG}”", sample_repo, box).unfound_quotes == []
    assert len(verify_answer('> "Retry fetch: nothing like this was ever written"', sample_repo, box).unfound_quotes) == 1


def test_quote_wrapped_over_several_lines_is_checked(sample_repo):
    box = investigated(sample_repo)
    wrapped = "The message was “Retry fetch: upstream\nAPI times out randomly” in March."
    assert verify_answer(wrapped, sample_repo, box).unfound_quotes == []
    wrong = "The message was “Retry fetch: upstream\nservice is simply flaky today” in March."
    assert len(verify_answer(wrong, sample_repo, box).unfound_quotes) == 1


def test_stray_quote_marks_do_not_swallow_paragraphs(sample_repo):
    text = 'He said "hello there.\n\nA new paragraph that is long enough to be a quote candidate" ok.'
    assert verify_answer(text, sample_repo, ToolBox(sample_repo)).unfound_quotes == []


def test_multiline_quote_from_a_file_read_matches_despite_line_numbers(sample_repo):
    """Regression (live run): read_file prefixes lines with numbers, which broke multi-line quotes."""
    box = ToolBox(sample_repo)
    box.run("read_file", {"path": "client.py"})
    ok = "> def fetch(url):\n>     # retry because the upstream API times out randomly\n>     for attempt in range(3):"
    assert verify_answer(ok, sample_repo, box).unfound_quotes == []
    bad = "> def fetch(url):\n>     # retry because the upstream API never times out\n>     for attempt in range(3):"
    assert len(verify_answer(bad, sample_repo, box).unfound_quotes) == 1


def test_blockquote_with_two_quoted_paragraphs_checks_each_separately(sample_repo):
    """Regression (live run): the '" "' between two quoted paragraphs was compared as text."""
    said = "The first long sentence goes right here. And then the second long sentence goes there."
    answer = '> "The first long sentence goes right here."\n>\n> "And then the second long sentence goes there."'
    assert verify_answer(answer, sample_repo, ToolBox(sample_repo), extra_evidence=said).unfound_quotes == []
    altered = answer.replace("second long sentence", "second invented sentence")
    assert len(verify_answer(altered, sample_repo, ToolBox(sample_repo), extra_evidence=said).unfound_quotes) == 1


def test_commentary_after_a_trailing_ellipsis_is_not_treated_as_quoted(sample_repo):
    """Regression (live run): '> "This is preperation for refa..." (rest of the message was truncated)'."""
    box = investigated(sample_repo)
    answer = '> "Retry fetch: upstream API..." (rest of the message was truncated in tool output)'
    assert verify_answer(answer, sample_repo, box).unfound_quotes == []


def test_package_relative_paths_resolve_to_the_real_file(sample_repo):
    """Regression (live run): `flask/sessions.py` is src/flask/sessions.py."""
    box = ToolBox(sample_repo)
    box.seen_paths.add("src/flask/sessions.py")
    assert verify_answer("See `flask/sessions.py`.", sample_repo, box).unknown_files == []
    assert verify_answer("See `other/sessions.py`.", sample_repo, box).unknown_files == ["other/sessions.py"]
    assert verify_answer("See `lask/sessions.py`.", sample_repo, box).unknown_files == ["lask/sessions.py"]  # no partial-name matches


def test_short_scare_quotes_are_ignored(sample_repo):
    assert verify_answer('This is a "quick fix" really.', sample_repo, ToolBox(sample_repo)).ok


def test_user_supplied_text_may_be_quoted_back(sample_repo):
    text = 'You asked about "why does fetch retry at all here" in the code.'
    box = ToolBox(sample_repo)
    assert len(verify_answer(text, sample_repo, box).unfound_quotes) == 1
    assert verify_answer(text, sample_repo, box, extra_evidence="why does fetch retry at all here?").ok


# ----------------------------------------------------------------- file lines
def test_line_reference_within_file_ok_and_beyond_end_flagged(sample_repo):
    box = ToolBox(sample_repo)  # client.py has 7 lines at HEAD
    assert verify_answer("See client.py:3 and client.py:2-7.", sample_repo, box).bad_line_refs == []
    for bad in ("client.py:8", "client.py:2-9", "client.py:999"):
        v = verify_answer(f"See {bad}.", sample_repo, box)
        assert len(v.bad_line_refs) == 1 and "7 lines" in v.bad_line_refs[0], bad


def test_prose_style_line_references_are_checked(sample_repo):
    box = ToolBox(sample_repo)
    assert verify_answer("(see `client.py` line 3)", sample_repo, box).bad_line_refs == []
    assert len(verify_answer("(see `client.py`, lines 1-50)", sample_repo, box).bad_line_refs) == 1


def test_line_numbers_not_checked_for_files_inspected_at_old_revisions(sample_repo):
    box = investigated(sample_repo)  # show_commit(path=...) style history lookups
    box.run("show_commit", {"rev": sample_repo.hashes[0], "path": "client.py"})
    assert verify_answer("The old version had it at client.py:30.", sample_repo, box).bad_line_refs == []


def test_backticked_file_names(sample_repo):
    box = ToolBox(sample_repo)
    assert verify_answer("Edit `client.py` and `./client.py`.", sample_repo, box).unknown_files == []
    assert verify_answer("Edit `ghost.py`.", sample_repo, box).unknown_files == ["ghost.py"]
    assert verify_answer("Edit `src/missing.py`.", sample_repo, box).unknown_files == ["src/missing.py"]


# ------------------------------------------------------------------ regression
def test_regression_invented_class_and_missing_readme_both_caught(sample_repo):
    """Shaped like a real free-model answer that was marked 'verified' by the old checker."""
    box = investigated(sample_repo)
    short = sample_repo.hashes[1][:8]
    bad = (
        f"The fallback was added in **{short}**. The diff shows the new `StdlibHttpClient` class.\n"
        "* The README (line 44) explains this. (See `README.md` line 44).\n"
    )
    v = verify_answer(bad, sample_repo, box)
    assert "StdlibHttpClient" in v.unknown_identifiers
    assert "README.md" in v.unknown_files
    assert v.verified_commits == [short] and not v.ok


def test_regression_good_answer_passes_all_checks(sample_repo):
    box = investigated(sample_repo)
    short = sample_repo.hashes[1][:8]
    good = (
        f"Retries were added in **`{short}`** (Priya, 2024-03-05):\n\n"
        f"> {COMMIT_MSG}\n\n"
        "The `fetch` function in `client.py` now loops over `range(2)` and catches `TimeoutError` "
        "(client.py:3-7), so a flaky `http_get` is retried. This is inferred from the diff."
    )
    v = verify_answer(good, sample_repo, box)
    assert v.ok, v.problems


def test_unknown_file_flagged_but_real_file_ok(sample_repo):
    v = verify_answer("See client.py:2 and ghost.py:10.", sample_repo, ToolBox(sample_repo))
    assert v.unknown_files == ["ghost.py"]
