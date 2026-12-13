"""Resample the two provenance-filtered training pools from an already-running stock Mini server."""
import argparse
from concurrent.futures import ThreadPoolExecutor
import gzip
import hashlib
import json
from pathlib import Path
import urllib.request

HOME = Path(__file__).resolve().parent
MODEL = "thinkingmachines/Inkling-2-Mini"
REV = "5703cc202c340ac1bfcaa761345d5fd4cfc1d21c"
PINS = ("6073c9d81e248c511adf0816efa9400612f75ff307437f41d2cbc97b8a7ff9de",
        "46b620d214736b1d69028da0885e5ad850251dbbb6843d1caf4d13b13bfcb9c9")


def schedule():
    raw = (HOME / "sampling-positions.json").read_bytes()
    if hashlib.sha256(raw).hexdigest() != "ca97d3d5ddc34fdefd9917f099cdd89c95bf72012aa25ddc7f998cc31e3a3234":
        raise ValueError("Sampling position map changed")
    positions = json.loads(raw)
    for number, pin in enumerate(PINS, 1):
        data = gzip.decompress((HOME / f"pool-{number}.jsonl.gz").read_bytes())
        if hashlib.sha256(data).hexdigest() != pin:
            raise ValueError("Training pool changed")
        for index, task in zip(positions[number - 1], map(json.loads, data.splitlines()), strict=True):
            for k in task.get("sample_indices") or range(task["k_samples"]):
                yield task, k, 100000 + 100 * index + k


def sample(endpoint, job):
    task, k, seed = job
    def post(path, body):
        request = urllib.request.Request(endpoint + path, data=json.dumps(body).encode(),
                                         headers={"Content-Type": "application/json"})
        with urllib.request.urlopen(request, timeout=300) as response:
            return json.load(response)
    ids = post("/tokenize", dict(model=MODEL, messages=task["messages"],
               add_generation_prompt=True, chat_template_kwargs={"reasoning_effort": "none"}))["tokens"]
    response = post("/v1/completions", dict(model=MODEL, prompt=ids + [200001, 200004],
        temperature=0.8, top_p=0.95, top_k=20, max_tokens=3072, seed=seed,
        stop_token_ids=[200010, 200006], logit_bias={"200049": -100, "200057": -100}))
    ch = response["choices"][0]
    return {**{key:task[key] for key in ("task_id","family_id","app","bucket","seed")},
            "content": ch["text"], "finish_reason": ch["finish_reason"], "usage": response.get("usage"),
            "sample_idx": k, "sampling_seed": seed, "reasoning_effort": "none",
            "sampling_intervention": "writer_prefill_text", "model_revision": REV}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--endpoint", default="http://127.0.0.1:8000")
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--workers", type=int, default=16)
    args = parser.parse_args()
    with args.out.open("x") as output, ThreadPoolExecutor(args.workers) as pool:
        for row in pool.map(lambda job: sample(args.endpoint, job), schedule()):
            output.write(json.dumps(row, ensure_ascii=False) + "\n")
