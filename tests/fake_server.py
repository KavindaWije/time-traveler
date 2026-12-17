import json
import threading
from http.server import BaseHTTPRequestHandler, HTTPServer


class FakeServer:
    """Local stand-in for an LLM HTTP API that replays scripted (status, body) replies."""

    def __init__(self, replies):
        self.replies = list(replies)
        self.requests = []  # (headers, json body)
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
