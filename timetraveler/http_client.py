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
                retry_after = exc.headers.get("retry-after")
                if exc.code == 429 and not retry_after:
                    retry_after = str(10 * (attempt + 1))  # per-minute quotas reset on the minute: be patient
                wait = _delay(attempt, retry_after, max_delay)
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


def get_json(url: str, headers: dict[str, str], timeout: float = 30.0) -> dict:
    request = urllib.request.Request(url, headers={"user-agent": USER_AGENT, "accept": "application/json", **headers})
    try:
        with urllib.request.urlopen(request, timeout=timeout) as resp:
            return json.loads(resp.read().decode("utf-8"))
    except urllib.error.HTTPError as exc:
        raise parse_error(exc.code, exc.read().decode("utf-8", errors="replace")) from None
    except (urllib.error.URLError, TimeoutError, ConnectionError) as exc:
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


PROVIDERS = ("gemini", "groq", "anthropic")


def gemini_key() -> str | None:
    return os.environ.get("GEMINI_API_KEY") or os.environ.get("GOOGLE_API_KEY")


def resolve_provider(provider: str | None = None) -> str:
    """Explicit choice wins; otherwise the first free provider that has a key (Groq, then Gemini).

    Groq first: in live tests (Dec 2026) Gemini's free tier was overloaded or out of quota."""
    chosen = (provider or os.environ.get("TT_PROVIDER") or "").lower()
    if chosen:
        if chosen not in PROVIDERS:
            raise ValueError(f"Unknown provider {chosen!r} (use one of: {', '.join(PROVIDERS)})")
        return chosen
    if os.environ.get("GROQ_API_KEY"):
        return "groq"
    return "gemini" if gemini_key() else "anthropic"


def make_client(provider: str | None = None) -> Any:
    """Build the LLM client: Gemini or Groq (free tiers), or Claude (SDK if it loads, else urllib)."""
    chosen = resolve_provider(provider)
    if chosen in ("groq", "gemini"):
        from .openai_compat import OpenAICompatClient

        return OpenAICompatClient.for_groq() if chosen == "groq" else OpenAICompatClient.for_gemini()
    try:
        import anthropic

        client = anthropic.Anthropic()
        client.default_model = HttpClient.default_model
        return client
    except (ImportError, OSError):
        return HttpClient()
