"""Minimal Claude Messages API client using only the Python standard library.

Used when the official ``anthropic`` SDK cannot be imported (for example when
Windows Smart App Control blocks the SDK's native ``jiter`` extension). It
exposes the same ``client.messages.create(...)`` shape the agent needs.

Response content blocks are ``dict`` subclasses with attribute access, so they
can be appended to the conversation and re-sent to the API unchanged (which
matters for thinking blocks).
"""

from __future__ import annotations

import json
import os
import time
import urllib.error
import urllib.request
from typing import Any

API_URL = "https://api.anthropic.com/v1/messages"
API_VERSION = "2026-10-21"
RETRY_STATUSES = {408, 409, 429, 500, 502, 503, 504, 529}


class ApiError(Exception):
    def __init__(self, status: int, error_type: str | None, message: str):
        super().__init__(f"{status} {error_type or 'error'}: {message}")
        self.status = status
        self.type = error_type


class Block(dict):
    """A JSON object whose keys are also readable as attributes."""

    def __getattr__(self, name: str) -> Any:
        try:
            return self[name]
        except KeyError:
            raise AttributeError(name) from None


def _wrap(value: Any) -> Any:
    if isinstance(value, dict):
        return Block({k: _wrap(v) for k, v in value.items()})
    if isinstance(value, list):
        return [_wrap(v) for v in value]
    return value


class Response:
    def __init__(self, data: dict):
        self.id = data.get("id")
        self.stop_reason = data.get("stop_reason")
        self.content = _wrap(data.get("content", []))
        self.usage = _wrap(data.get("usage", {}))


class _Messages:
    def __init__(self, client: "HttpClient"):
        self._client = client

    def create(self, **params: Any) -> Response:
        return Response(self._client.post(params))


class HttpClient:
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
        self.messages = _Messages(self)

    def post(self, body: dict) -> dict:
        payload = json.dumps(body).encode("utf-8")
        headers = {
            "content-type": "application/json",
            "x-api-key": self.api_key,
            "anthropic-version": API_VERSION,
        }
        attempt = 0
        while True:
            request = urllib.request.Request(self.url, data=payload, headers=headers, method="POST")
            try:
                with urllib.request.urlopen(request, timeout=self.timeout) as resp:
                    return json.loads(resp.read().decode("utf-8"))
            except urllib.error.HTTPError as exc:
                status = exc.code
                raw = exc.read().decode("utf-8", errors="replace")
                retry_after = exc.headers.get("retry-after")
                error = _parse_error(status, raw)
                if status in RETRY_STATUSES and attempt < self.max_retries:
                    time.sleep(_delay(attempt, retry_after))
                    attempt += 1
                    continue
                raise error from None
            except (urllib.error.URLError, TimeoutError, ConnectionError) as exc:
                if attempt < self.max_retries:
                    time.sleep(_delay(attempt, None))
                    attempt += 1
                    continue
                raise ApiError(0, "connection_error", str(getattr(exc, "reason", exc))) from None


def _parse_error(status: int, raw: str) -> ApiError:
    try:
        err = json.loads(raw).get("error", {})
        return ApiError(status, err.get("type"), err.get("message", raw))
    except (ValueError, AttributeError):
        return ApiError(status, None, raw[:500])


def _delay(attempt: int, retry_after: str | None) -> float:
    if retry_after:
        try:
            return min(float(retry_after), 30.0)
        except ValueError:
            pass
    return min(0.5 * (2**attempt), 8.0)


def make_client() -> Any:
    """Official SDK if it loads, otherwise the standard-library client."""
    try:
        import anthropic

        return anthropic.Anthropic()
    except (ImportError, OSError):
        return HttpClient()
