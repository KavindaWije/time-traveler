import os
import subprocess

import pytest

from timetraveler.gitrepo import Repo

V1 = '''def fetch(url):
    return http_get(url)
'''

V2 = '''def fetch(url):
    # retry because the upstream API times out randomly
    for attempt in range(2):
        try:
            return http_get(url)
        except TimeoutError:
            continue
'''

V3 = V2.replace("range(2)", "range(3)")


def _run(cwd, *args, **env):
    full_env = {
        **os.environ,
        "GIT_AUTHOR_NAME": "Priya",
        "GIT_AUTHOR_EMAIL": "priya@example.com",
        "GIT_COMMITTER_NAME": "Priya",
        "GIT_COMMITTER_EMAIL": "priya@example.com",
        **env,
    }
    return subprocess.run(
        ["git", *args], cwd=cwd, env=full_env, check=True, capture_output=True, text=True
    ).stdout.strip()


@pytest.fixture()
def server():
    from fake_server import FakeServer

    servers = []

    def make(replies):
        s = FakeServer(replies)
        servers.append(s)
        return s

    yield make
    for s in servers:
        s.close()


@pytest.fixture()
def sample_repo(tmp_path):
    """A tiny repo with a known three-commit history for `fetch` in client.py."""
    root = tmp_path / "repo"
    root.mkdir()
    _run(root, "init", "-q", "-b", "main")
    _run(root, "config", "core.autocrlf", "false")
    path = root / "client.py"
    hashes = []
    for content, message, date in [
        (V1, "Add fetch helper", "2024-01-10T10:00:00"),
        (V2, "Retry fetch: upstream API times out randomly", "2024-03-05T10:00:00"),
        (V3, "Raise retries to 3 after the May outage", "2024-05-20T10:00:00"),
    ]:
        path.write_text(content, encoding="utf-8", newline="\n")
        _run(root, "add", "client.py")
        _run(root, "commit", "-q", "-m", message, GIT_AUTHOR_DATE=date, GIT_COMMITTER_DATE=date)
        hashes.append(_run(root, "rev-parse", "HEAD"))
    repo = Repo(root)
    repo.hashes = hashes  # oldest first
    return repo
