"""Standard-library HTTP plumbing and client selection.

Two clients share the same ``client.messages.create(...)`` shape that the agent
uses (Anthropic-style requests and responses):

* ``HttpClient``         - Claude Messages API (this file)
* ``OpenAICompatClient`` - Groq and other OpenAI-compatible APIs (openai_compat.py)

Both use only the Python standard library, so nothing native has to load
(Windows Smart App Control can block the official SDK's ``jiter`` extension).

Response content blocks are ``dict`` subclasses with attribute access, so they
can be appended to the conversation and re-sent to the API unchanged.
"""

from __future__ import annotations

import json
import os
import sys
import time
import urllib.error
import urllib.request
from typing import Any

API_URL = "https://api.anthropic.com/v1/messages"
API_VERSION = "2026-10-21"
USER_AGENT = "time-traveler/0.1"
RETRY_STATUSES = {408, 409, 429, 500, 502, 503, 504, 529}


class ApiError(Exception):
    def __init__(
        self,
        status: int,
        error_type: str | None,
        message: str,
        code: str | None = None,
        details: dict | None = None,
    ):
        super().__init__(f"{status} {error_type or 'error'}: {message}")
        self.status = status
        self.type = error_type
        self.code = code
        self.details = details or {}  # full error object from the API, for debugging


class Block(dict):
    """A JSON object whose keys are also readable as attributes."""

    def __getattr__(self, name: str) -> Any:
        try:
            return self[name]
        except KeyError:
            raise AttributeError(name) from None


def wrap(value: Any) -> Any:
    if isinstance(value, dict):
        return Block({k: wrap(v) for k, v in value.items()})
    if isinstance(value, list):
        return [wrap(v) for v in value]
    return value


class Response:
    def __init__(self, data: dict):
        self.id = data.get("id")
        self.stop_reason = data.get("stop_reason")
        self.content = wrap(data.get("content", []))
        self.usage = wrap(data.get("usage") or {})


class Messages:
    """``client.messages`` namespace: ``create`` delegates to the owning client."""

    def __init__(self, client: Any):
        self._client = client

    def create(self, **params: Any) -> Response:
        return self._client.create_message(**params)


def post_json(
    url: str,
    headers: dict[str, str],
    body: dict,
    timeout: float = 600.0,
    max_retries: int = 2,
    max_delay: float = 30.0,
) -> dict:
    """POST JSON, retrying rate limits, overloads and connection errors."""
    payload = json.dumps(body).encode("utf-8")
    # Some API gateways (e.g. Cloudflare in front of Groq) reject urllib's default User-Agent.
    headers = {"user-agent": USER_AGENT, "accept": "application/json", **headers}
    attempt = 0
    while True:
        request = urllib.request.Request(url, data=payload, headers=headers, method="POST")
        try:
            with urllib.request.urlopen(request, timeout=timeout) as resp:
                return json.loads(resp.read().decode("utf-8"))
        except urllib.error.HTTPError as exc:
            raw = exc.read().decode("utf-8", errors="replace")
            error = parse_error(exc.code, raw)
            if exc.code in RETRY_STATUSES and attempt < max_retries:
                wait = _delay(attempt, exc.headers.get("retry-after"), max_delay)
                if wait >= 2:
                    print(f"  [HTTP {exc.code}, waiting {wait:.0f}s before retrying]", file=sys.stderr)
                time.sleep(wait)
                attempt += 1
                continue
            raise error from None
        except (urllib.error.URLError, TimeoutError, ConnectionError) as exc:
            if attempt < max_retries:
                time.sleep(_delay(attempt, None, max_delay))
                attempt += 1
                continue
            raise ApiError(0, "connection_error", str(getattr(exc, "reason", exc))) from None


def parse_error(status: int, raw: str) -> ApiError:
    try:
        err = json.loads(raw).get("error", {})
        if isinstance(err, str):
            return ApiError(status, None, err)
        return ApiError(status, err.get("type"), err.get("message", raw), err.get("code"), err)
    except (ValueError, AttributeError):
        return ApiError(status, None, raw[:500])


def _delay(attempt: int, retry_after: str | None, max_delay: float) -> float:
    if retry_after:
        try:
            return min(float(retry_after), max_delay)
        except ValueError:
            pass
    return min(0.5 * (2**attempt), 8.0)


class HttpClient:
    """Claude Messages API over urllib."""

    default_model = "claude-opus-5-5"

    def __init__(
        self,
        api_key: str | None = None,
        timeout: float = 600.0,
        max_retries: int = 2,
        url: str = API_URL,
    ):
        self.api_key = api_key or os.environ.get("ANTHROPIC_API_KEY")
        if not self.api_key:
            raise ApiError(
                401,
                "authentication_error",
                "No API key. Set the ANTHROPIC_API_KEY environment variable.",
            )
        self.timeout = timeout
        self.max_retries = max_retries
        self.url = url
        self.messages = Messages(self)

    def create_message(self, **params: Any) -> Response:
        return Response(self.post(params))

    def post(self, body: dict) -> dict:
        headers = {
            "content-type": "application/json",
            "x-api-key": self.api_key,
            "anthropic-version": API_VERSION,
        }
        return post_json(self.url, headers, body, self.timeout, self.max_retries)


def resolve_provider(provider: str | None = None) -> str:
    chosen = (provider or os.environ.get("TT_PROVIDER") or "").lower()
    if chosen:
        if chosen not in ("groq", "anthropic"):
            raise ValueError(f"Unknown provider {chosen!r} (use 'groq' or 'anthropic')")
        return chosen
    return "groq" if os.environ.get("GROQ_API_KEY") else "anthropic"


def make_client(provider: str | None = None) -> Any:
    """Build the LLM client. Groq (free tier) or Claude (SDK if it loads, else urllib)."""
    if resolve_provider(provider) == "groq":
        from .openai_compat import OpenAICompatClient

        return OpenAICompatClient.for_groq()
    try:
        import anthropic

        client = anthropic.Anthropic()
        client.default_model = HttpClient.default_model
        return client
    except (ImportError, OSError):
        return HttpClient()
