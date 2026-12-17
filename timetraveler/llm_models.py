"""List the chat models your API key can use:  python -m timetraveler.llm_models [--provider gemini|groq]

Providers retire and rename models often, so check this before setting GEMINI_MODEL / GROQ_MODEL.
"""

from __future__ import annotations

import argparse
import os
import sys

from .http_client import ApiError, gemini_key, get_json, resolve_provider
from .openai_compat import GEMINI_MODELS_URL, GROQ_MODELS_URL

_NOT_CHAT = ("embed", "tts", "whisper", "imagen", "veo", "guard", "audio", "image", "transcribe", "orpheus", "live", "robotics")


def list_models(provider: str, show_all: bool = False) -> list[str]:
    if provider == "gemini":
        url, key = GEMINI_MODELS_URL, gemini_key()
    elif provider == "groq":
        url, key = GROQ_MODELS_URL, os.environ.get("GROQ_API_KEY")
    else:
        raise ValueError("model listing supports the gemini and groq providers")
    if not key:
        raise ApiError(401, "authentication_error", f"No API key set for {provider}.")
    data = get_json(url, {"authorization": f"Bearer {key}"}).get("data", [])
    ids = sorted({str(m.get("id", "")).removeprefix("models/") for m in data} - {""})
    return ids if show_all else [i for i in ids if not any(w in i.lower() for w in _NOT_CHAT)]


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(prog="timetraveler.llm_models", description=__doc__.split("\n\n")[0])
    p.add_argument("--provider", choices=["gemini", "groq"])
    p.add_argument("--all", action="store_true", help="include embedding, audio and image models")
    args = p.parse_args(argv)
    try:
        provider = resolve_provider(args.provider)
        for model_id in list_models(provider, args.all):
            print(model_id)
    except (ApiError, ValueError) as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 2
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
