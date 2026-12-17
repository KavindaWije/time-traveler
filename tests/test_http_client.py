import json
import threading
from http.server import BaseHTTPRequestHandler, HTTPServer

import pytest

from timetraveler.agent import Agent
from timetraveler.http_client import ApiError, HttpClient


class _Server:
    """Local fake of the Messages API that replays scripted (status, body) replies."""

    def __init__(self, replies):
        self.replies = list(replies)
        self.requests = []
        outer = self

        class Handler(BaseHTTPRequestHandler):
            def do_POST(self):
                length = int(self.headers["content-length"])
                outer.requests.append((dict(self.headers), json.loads(self.rfile.read(length))))
                status, body = outer.replies.pop(0)
                data = json.dumps(body).encode()
                self.send_response(status)
                self.send_header("content-type", "application/json")
                self.send_header("content-length", str(len(data)))
                self.end_headers()
                self.wfile.write(data)

            def log_message(self, *args):
                pass

        self.httpd = HTTPServer(("127.0.0.1", 0), Handler)
        self.url = f"http://127.0.0.1:{self.httpd.server_port}/v1/messages"
        threading.Thread(target=self.httpd.serve_forever, daemon=True).start()

    def close(self):
        self.httpd.shutdown()


@pytest.fixture()
def server():
    servers = []

    def make(replies):
        s = _Server(replies)
        servers.append(s)
        return s

    yield make
    for s in servers:
        s.close()


def test_sends_auth_headers_and_parses_blocks(server):
    s = server([(200, {"stop_reason": "end_turn", "content": [{"type": "text", "text": "hi"}]})])
    client = HttpClient(api_key="k", url=s.url)
    resp = client.messages.create(model="m", max_tokens=5, messages=[{"role": "user", "content": "x"}])
    headers, body = s.requests[0]
    headers = {k.lower(): v for k, v in headers.items()}
    assert headers["x-api-key"] == "k" and "anthropic-version" in headers
    assert body["model"] == "m"
    assert resp.stop_reason == "end_turn" and resp.content[0].type == "text" and resp.content[0].text == "hi"


def test_retries_overloaded_then_succeeds(server, monkeypatch):
    monkeypatch.setattr("timetraveler.http_client.time.sleep", lambda s: None)
    s = server(
        [
            (529, {"error": {"type": "overloaded_error", "message": "busy"}}),
            (200, {"stop_reason": "end_turn", "content": []}),
        ]
    )
    resp = HttpClient(api_key="k", url=s.url).messages.create(model="m", max_tokens=1, messages=[])
    assert resp.stop_reason == "end_turn" and len(s.requests) == 2


def test_auth_error_is_not_retried_and_is_typed(server):
    s = server([(401, {"error": {"type": "authentication_error", "message": "bad key"}})])
    with pytest.raises(ApiError) as info:
        HttpClient(api_key="k", url=s.url).messages.create(model="m", max_tokens=1, messages=[])
    assert info.value.status == 401 and info.value.type == "authentication_error" and len(s.requests) == 1


def test_missing_key_gives_clear_error(monkeypatch):
    monkeypatch.delenv("ANTHROPIC_API_KEY", raising=False)
    with pytest.raises(ApiError, match="ANTHROPIC_API_KEY"):
        HttpClient()


def test_agent_runs_end_to_end_over_http_with_tool_round_trip(server, sample_repo):
    """Full loop through real HTTP: tool_use block is executed and its result is re-sent."""
    short = sample_repo.hashes[1][:8]
    s = server(
        [
            (
                200,
                {
                    "stop_reason": "tool_use",
                    "content": [
                        {"type": "thinking", "thinking": "", "signature": "sig123"},
                        {"type": "tool_use", "id": "t1", "name": "git_log", "input": {"path": "client.py"}},
                    ],
                },
            ),
            (200, {"stop_reason": "end_turn", "content": [{"type": "text", "text": f"Added in {short}."}]}),
        ]
    )
    answer = Agent(sample_repo, client=HttpClient(api_key="k", url=s.url)).ask("why retry?")

    assert answer.verification.ok and answer.verification.verified_commits == [short]
    second = s.requests[1][1]["messages"]
    assert second[1]["content"][0] == {"type": "thinking", "thinking": "", "signature": "sig123"}  # unchanged
    assert second[2]["content"][0]["type"] == "tool_result"
    assert sample_repo.hashes[1] in second[2]["content"][0]["content"]
