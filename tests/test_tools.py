import pytest

from timetraveler.gitrepo import GitError
from timetraveler.tools import ToolBox


def test_git_log_lists_commits_newest_first(sample_repo):
    out = ToolBox(sample_repo).run("git_log", {"path": "client.py"})
    lines = out.splitlines()
    assert len(lines) == 3
    assert sample_repo.hashes[2] in lines[0] and "Raise retries" in lines[0]
    assert "Priya" in lines[0] and "2024-05-20" in lines[0]


def test_function_history_traces_function_changes(sample_repo):
    box = ToolBox(sample_repo)
    out = box.run("function_history", {"path": "client.py", "function": "fetch"})
    assert "retry because the upstream API times out" in out
    assert sample_repo.hashes[1] in box.seen_commits


def test_find_commits_by_content_finds_introduction(sample_repo):
    out = ToolBox(sample_repo).run("find_commits_by_content", {"text": "range(3)"})
    assert sample_repo.hashes[2] in out and sample_repo.hashes[0] not in out


def test_show_commit_defaults_to_message_and_file_summary_and_diff_on_request(sample_repo):
    box = ToolBox(sample_repo)
    brief = box.run("show_commit", {"rev": sample_repo.hashes[1]})
    assert "times out randomly" in brief and "client.py" in brief and "+    for attempt" not in brief
    full = box.run("show_commit", {"rev": sample_repo.hashes[1], "patch": True})
    assert "times out randomly" in full and "+    for attempt in range(2):" in full


def test_blame_returns_full_hashes_and_tracks_evidence(sample_repo):
    box = ToolBox(sample_repo)
    out = box.run("git_blame", {"path": "client.py", "start_line": 1, "end_line": 3})
    assert sample_repo.hashes[1] in out
    assert sample_repo.hashes[1] in box.seen_commits


def test_read_file_historic_revision(sample_repo):
    out = ToolBox(sample_repo).run("read_file", {"path": "client.py", "rev": sample_repo.hashes[0]})
    assert "return http_get(url)" in out and "retry" not in out


def test_search_code_and_no_match(sample_repo):
    box = ToolBox(sample_repo)
    assert "client.py" in box.run("search_code", {"pattern": "http_get"})
    assert box.run("search_code", {"pattern": "does_not_exist_anywhere"}) == "No matches."


def test_git_diff_between_revisions(sample_repo):
    out = ToolBox(sample_repo).run(
        "git_diff", {"from_rev": sample_repo.hashes[1], "to_rev": sample_repo.hashes[2]}
    )
    assert "-    for attempt in range(2):" in out and "+    for attempt in range(3):" in out


@pytest.mark.parametrize(
    "tool,args",
    [
        ("read_file", {"path": "../secrets.txt"}),
        ("read_file", {"path": "/etc/passwd"}),
        ("read_file", {"path": "C:/Windows/win.ini"}),
        ("read_file", {"path": "client.py", "rev": "--output=evil"}),
        ("show_commit", {"rev": "-p"}),
        ("git_log", {"path": "--all"}),
        ("function_history", {"path": "client.py", "function": "x;rm -rf"}),
        ("git_diff", {"from_rev": "--stat"}),
    ],
)
def test_rejects_unsafe_arguments(sample_repo, tool, args):
    with pytest.raises(GitError):
        ToolBox(sample_repo).run(tool, args)


def test_unknown_tool_rejected(sample_repo):
    with pytest.raises(GitError):
        ToolBox(sample_repo).run("rm_rf", {})
