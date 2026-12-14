"""A fake OpenAI-compatible chat server for smoke-testing run.py and score.py with no model: a logprob request gets
the first option letter (or "yes") with most of the mass, a free-text request gets "Answer: <first option>".
Its answers say nothing about any model; they only exercise the plumbing.

    python experiments/e4/fake_server.py PORT
"""

from __future__ import annotations

import json
import re
import sys
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer


def answer(body: dict) -> dict:
    user = body["messages"][-1]["content"]
    if body.get("logprobs"):
        labels = re.findall(r"^([A-Z])\. ", user, re.M) or ["yes", "no"]
        top = [{"token": label, "logprob": -0.1 if i == 0 else -3.0} for i, label in enumerate(labels)]
        return {"choices": [{"message": {"content": labels[0]}, "logprobs": {"content": [{"token": labels[0], "logprob": -0.1, "top_logprobs": top}]}}],
                "usage": {"prompt_tokens": 50, "completion_tokens": 1}}
    first = re.search(r"^- ([^:\n]+)", user, re.M)
    return {"choices": [{"message": {"content": f"Answer: {first.group(1) if first else 'none'}"}}], "usage": {"prompt_tokens": 50, "completion_tokens": 4}}


class Handler(BaseHTTPRequestHandler):
    def do_POST(self):  # noqa: N802
        body = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
        out = json.dumps(answer(body)).encode()
        self.send_response(200)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(out)))
        self.end_headers()
        self.wfile.write(out)

    def log_message(self, *args):
        pass


if __name__ == "__main__":
    ThreadingHTTPServer(("127.0.0.1", int(sys.argv[1])), Handler).serve_forever()
