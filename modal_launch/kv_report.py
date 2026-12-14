"""KV/queue pressure on the rollout server for an env GRPO run (lead E-BAKE19 item 3): is the KV cache throttling the
rollouts, and by how much wall time.

Two sources, both from vLLM itself:
- the engine's 10 s stats lines in server.log (``Running: N reqs, Waiting: M reqs, GPU KV cache usage: P%``): peaks,
  and the seconds with requests waiting;
- the server's Prometheus ``/metrics`` scraped at the end of training: prompt tokens per request (exact mean; p50/p99
  as histogram bucket bounds), queue time per request (exact sum and mean; p50/p99 as bucket bounds), preemptions.

    python kv_report.py server.log [metrics.prom]
"""

from __future__ import annotations

import json
import math
import re
import sys
from datetime import datetime

STATS = re.compile(r"INFO (\d\d-\d\d \d\d:\d\d:\d\d) \[loggers\.py:\d+\] Engine \d+: .*?Running: (\d+) reqs, "
                   r"Waiting: (\d+) reqs, GPU KV cache usage: ([\d.]+)%")
KV_SIZE = re.compile(r"GPU KV cache size: ([\d,]+) tokens")


def server_log_stats(text: str) -> dict:
    rows = [(datetime.strptime(m[1], "%m-%d %H:%M:%S"), int(m[2]), int(m[3]), float(m[4])) for m in STATS.finditer(text)]
    out: dict = {"stats_lines": len(rows)}
    size = KV_SIZE.search(text)
    if size:
        out["kv_cache_tokens"] = int(size[1].replace(",", ""))
    if not rows:
        return out
    waiting_s = 0.0
    busy_s = 0.0
    for (t0, run0, wait0, _), (t1, _, _, _) in zip(rows, rows[1:]):
        gap = (t1 - t0).total_seconds()
        if wait0 > 0:
            waiting_s += gap
        if run0 > 0 or wait0 > 0:
            busy_s += gap
    out.update(running_peak=max(r[1] for r in rows), waiting_peak=max(r[2] for r in rows),
               kv_usage_peak_pct=max(r[3] for r in rows), busy_s=round(busy_s, 1), waiting_s=round(waiting_s, 1),
               note="stats lines every ~10 s: peaks and seconds are at that resolution")
    return out


def _prom(text: str) -> dict:
    """``{metric_name: [(labels, value)]}`` for the vllm: series."""
    out: dict = {}
    for line in text.splitlines():
        if not line.startswith("vllm:"):
            continue
        m = re.match(r"([^{\s]+)(\{[^}]*\})?\s+([^\s]+)", line)
        if m:
            out.setdefault(m[1], []).append((m[2] or "", float(m[3])))
    return out


def _total(series: dict, name: str) -> float | None:
    vals = series.get(name)
    return sum(v for _, v in vals) if vals else None


def _bucket_quantile(series: dict, name: str, q: float) -> str | None:
    """The bucket bound the q-quantile falls under (``<= le``), from a cumulative histogram summed over label sets."""
    buckets: dict = {}
    for labels, v in series.get(f"{name}_bucket", []):
        le = re.search(r'le="([^"]+)"', labels)
        if le:
            bound = math.inf if le[1] == "+Inf" else float(le[1])
            buckets[bound] = buckets.get(bound, 0.0) + v
    if not buckets:
        return None
    total = buckets.get(math.inf) or max(buckets.values())
    if not total:
        return None
    lower = 0.0
    for bound in sorted(buckets):
        if buckets[bound] >= q * total:
            return f"{lower:g}-{bound:g}"
        lower = bound
    return None


def metrics_stats(text: str) -> dict:
    s = _prom(text)
    requests = _total(s, "vllm:request_prompt_tokens_count")
    out = {"requests": requests,
           "prompt_tokens_total": _total(s, "vllm:prompt_tokens_total"),
           "generation_tokens_total": _total(s, "vllm:generation_tokens_total"),
           "prompt_tokens_mean": None, "prompt_tokens_p50_bucket": _bucket_quantile(s, "vllm:request_prompt_tokens", 0.5),
           "prompt_tokens_p99_bucket": _bucket_quantile(s, "vllm:request_prompt_tokens", 0.99),
           "queue_s_total": _total(s, "vllm:request_queue_time_seconds_sum"),
           "queue_s_mean": None, "queue_s_p50_bucket": _bucket_quantile(s, "vllm:request_queue_time_seconds", 0.5),
           "queue_s_p99_bucket": _bucket_quantile(s, "vllm:request_queue_time_seconds", 0.99),
           "preemptions": _total(s, "vllm:num_preemptions_total")}
    prompt_sum = _total(s, "vllm:request_prompt_tokens_sum")
    if requests:
        if prompt_sum is not None:
            out["prompt_tokens_mean"] = round(prompt_sum / requests, 1)
        q_count = _total(s, "vllm:request_queue_time_seconds_count")
        if q_count and out["queue_s_total"] is not None:
            out["queue_s_mean"] = round(out["queue_s_total"] / q_count, 3)
    return out


def report(server_log: str, metrics: str | None = None) -> dict:
    out = {"server_log": server_log_stats(server_log)}
    if metrics is not None:
        out["metrics"] = metrics_stats(metrics)
    return out


if __name__ == "__main__":
    log = open(sys.argv[1], encoding="utf-8", errors="replace").read()
    prom = open(sys.argv[2], encoding="utf-8").read() if len(sys.argv) > 2 else None
    print(json.dumps(report(log, prom), indent=1))
