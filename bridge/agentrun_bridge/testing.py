"""Offline helpers: a fake OpenAI-compatible server on localhost, for tests and examples that need no model."""

from __future__ import annotations

import json
import math
import threading
import zlib
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from typing import Any, Callable

Answer = Callable[[dict], "str | dict"]
"""Request body -> the reply: a string (the message content or completion text), or {"content": str, "logprobs":
{token: probability}} for the first token's top log-probabilities."""

HARMONY_FINAL = "<|channel|>final<|message|>"
HARMONY_FINAL_IDS = [200005, 17196, 200008]
"""What vLLM's harmony tokenizer gives for the final-channel prefill (gpt-oss)."""


def token_id(token: str) -> str:
    """How a vLLM server started with --return-tokens-as-token-ids names a logprob token."""
    return f"token_id:{zlib.crc32(token.encode()) % 200000}"


class FakeOpenAI:
    """An OpenAI-compatible server answered by `answer(body)`:

    - `POST /v1/chat/completions`: `answer(body)` gives the message content (and its first token's logprobs).
    - `POST /v1/completions` (vLLM's): `complete(body)` gives the text and its first token's logprobs, in the legacy
      shape (`choices[0].logprobs.top_logprobs[0]`, token -> logprob).
    - `POST /tokenize` (vLLM's, at the server root): `{"messages": ...}` renders to made-up ids ending in the
      assistant header; `{"prompt": HARMONY_FINAL}` gives HARMONY_FINAL_IDS.

    `token_ids=True` acts like a server started with `--return-tokens-as-token-ids` (the Halo rollout server): logprob
    tokens come back as "token_id:N" unless the request says `"return_tokens_as_token_ids": false`.
    Every request body is in `requests`; `calls` holds (path, body).
    """

    def __init__(self, answer: Answer, *, logprobs: bool = True, token_ids: bool = False,
                 complete: Answer | None = None):
        self.answer = answer
        self.complete = complete
        self.logprobs = logprobs
        self.token_ids = token_ids
        self.requests: list[dict] = []
        self.calls: list[tuple[str, dict]] = []
        fake = self

        class Handler(BaseHTTPRequestHandler):
            def log_message(self, *args: Any) -> None:
                pass

            def do_POST(self) -> None:
                route = {"/v1/chat/completions": fake._chat, "/v1/completions": fake._completion, "/tokenize": fake._tokenize}.get(self.path)
                if route is None:
                    self.send_error(404)
                    return
                body = json.loads(self.rfile.read(int(self.headers.get("Content-Length", 0))))
                fake.requests.append(body)
                fake.calls.append((self.path, body))
                try:
                    payload = route(body)
                    status = 200
                except FakeRefusal as refusal:
                    payload, status = {"error": {"message": str(refusal)}}, refusal.status
                data = json.dumps(payload).encode()
                self.send_response(status)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(data)))
                self.end_headers()
                self.wfile.write(data)

        self.server = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
        self.thread = threading.Thread(target=self.server.serve_forever, daemon=True)

    @property
    def base_url(self) -> str:
        return f"http://127.0.0.1:{self.server.server_address[1]}/v1"

    def __enter__(self) -> "FakeOpenAI":
        self.thread.start()
        return self

    def __exit__(self, *exc: object) -> None:
        self.server.shutdown()
        self.server.server_close()

    def _top(self, body: dict, probabilities: dict[str, float]) -> list[tuple[str, float]]:
        named = self.token_ids and body.get("return_tokens_as_token_ids") is not False
        ranked = sorted(((token, p) for token, p in probabilities.items() if p > 0), key=lambda kv: -kv[1])
        return [(token_id(token) if named else token, math.log(p)) for token, p in ranked]

    @staticmethod
    def _usage(prompt: int, text: str) -> dict:
        completion = max(1, len(text.split()))
        return {"prompt_tokens": prompt, "completion_tokens": completion, "total_tokens": prompt + completion}

    def _chat(self, body: dict) -> dict:
        reply = self.answer(body)
        content = reply if isinstance(reply, str) else reply["content"]
        choice: dict = {"index": 0, "finish_reason": "stop", "message": {"role": "assistant", "content": content}}
        if self.logprobs and body.get("logprobs") and isinstance(reply, dict) and reply.get("logprobs"):
            top = [{"token": token, "logprob": logprob} for token, logprob in self._top(body, reply["logprobs"])]
            choice["logprobs"] = {"content": [{"token": top[0]["token"], "logprob": top[0]["logprob"], "top_logprobs": top[: body.get("top_logprobs", 5)]}]}
        prompt = sum(len(str(m.get("content", "")).split()) for m in body.get("messages", []))
        return {"id": "fake", "object": "chat.completion", "model": body.get("model"), "choices": [choice], "usage": self._usage(prompt, content)}

    def _completion(self, body: dict) -> dict:
        if self.complete is None:
            raise FakeRefusal("this fake serves no /v1/completions", 404)
        reply = self.complete(body)
        text = reply if isinstance(reply, str) else reply["content"]
        choice: dict = {"index": 0, "text": text, "finish_reason": "length"}
        if self.logprobs and body.get("logprobs") and isinstance(reply, dict) and reply.get("logprobs"):
            top = self._top(body, reply["logprobs"])[: int(body["logprobs"])]
            choice["logprobs"] = {"tokens": [top[0][0]], "token_logprobs": [top[0][1]], "text_offset": [0], "top_logprobs": [dict(top)]}
        prompt = body.get("prompt")
        return {"id": "fake", "object": "text_completion", "model": body.get("model"), "choices": [choice],
                "usage": self._usage(len(prompt) if isinstance(prompt, list) else len(str(prompt).split()), text)}

    def _tokenize(self, body: dict) -> dict:
        if "messages" in body:
            words = sum(len(str(m.get("content", "")).split()) for m in body["messages"])
            tokens = [1000 + i for i in range(words)] + [200006, 173781]
        elif body.get("prompt") == HARMONY_FINAL and body.get("add_special_tokens") is False:
            tokens = list(HARMONY_FINAL_IDS)
        else:
            tokens = [2000 + i for i in range(len(str(body.get("prompt", "")).split()))]
        return {"count": len(tokens), "max_model_len": 32768, "tokens": tokens, "token_strs": None}


class FakeRefusal(Exception):
    """Raise from an answer function to make the server answer with an HTTP error."""

    def __init__(self, message: str, status: int = 400):
        super().__init__(message)
        self.status = status
