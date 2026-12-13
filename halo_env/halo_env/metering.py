"""Per-episode usage of the policy endpoint: calls, prompt and completion tokens, wall time.

Halo's eval stats count generations and completion tokens but neither prompt tokens nor latency, and the env cannot
see the request path (``step_async`` runs each episode in its own task). So the eval hands Halo a client whose
``chat.completions.create`` records each call under a key of the episode it belongs to: the hash of the first user
message, which is the row's prompt and is unique per row. One sample per row keeps the key unique per episode.
"""

from __future__ import annotations

import hashlib
import threading
import time
from collections import defaultdict
from dataclasses import dataclass
from typing import Any


def episode_key(messages: Any) -> str | None:
    if isinstance(messages, str):
        text = messages
    else:
        text = next((m.get("content") for m in messages or [] if isinstance(m, dict) and m.get("role") == "user"), None)
        if not isinstance(text, str):
            return None
    return hashlib.sha256(text.encode()).hexdigest()[:16]


@dataclass
class Usage:
    calls: int = 0
    prompt_tokens: int = 0
    completion_tokens: int = 0
    wall_s: float = 0.0

    def as_dict(self) -> dict[str, float]:
        return {
            "calls": self.calls,
            "prompt_tokens": self.prompt_tokens,
            "completion_tokens": self.completion_tokens,
            "tokens": self.prompt_tokens + self.completion_tokens,
            "wall_s": self.wall_s,
        }


class UsageMeter:
    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._usage: dict[str, Usage] = defaultdict(Usage)

    def record(self, key: str | None, completion: Any, wall_s: float) -> None:
        usage = getattr(completion, "usage", None)
        with self._lock:
            entry = self._usage[key or "?"]
            entry.calls += 1
            entry.wall_s += wall_s
            if usage is not None:
                entry.prompt_tokens += int(getattr(usage, "prompt_tokens", 0) or 0)
                entry.completion_tokens += int(getattr(usage, "completion_tokens", 0) or 0)

    def get(self, prompt: Any) -> dict[str, float]:
        with self._lock:
            return Usage(**vars(self._usage[episode_key(prompt) or "?"])).as_dict()


class _Completions:
    def __init__(self, inner: Any, meter: UsageMeter):
        self._inner = inner
        self._meter = meter

    async def create(self, **request: Any) -> Any:
        started = time.monotonic()
        completion = await self._inner.create(**request)
        self._meter.record(episode_key(request.get("messages")), completion, time.monotonic() - started)
        return completion

    def __getattr__(self, name: str) -> Any:
        return getattr(self._inner, name)


class _Chat:
    def __init__(self, inner: Any, meter: UsageMeter):
        self.completions = _Completions(inner.completions, meter)
        self._inner = inner

    def __getattr__(self, name: str) -> Any:
        return getattr(self._inner, name)


class MeteredClient:
    """Wraps an ``AsyncOpenAI`` client; everything but ``chat.completions.create`` passes through untouched."""

    def __init__(self, inner: Any, meter: UsageMeter | None = None):
        self._inner = inner
        self.meter = meter or UsageMeter()
        self.chat = _Chat(inner.chat, self.meter)

    def __getattr__(self, name: str) -> Any:
        return getattr(self._inner, name)
