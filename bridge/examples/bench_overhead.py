"""What the bridge costs per call, with adapters that answer instantly (no model, no network).

    python examples/bench_overhead.py [--n 300] [--threads 16]

Reports the cold start (spawn Node, load the bundle, initialize), then warm `validate` and a warm 5-node run
(tool read, typed question, extract, tool write, code node) as p50 / p95 / mean milliseconds, and the throughput of
concurrent runs from threads sharing the one process. Everything the numbers include is interpreter and
protocol time: the adapters return canned answers.
"""

from __future__ import annotations

import argparse
import statistics
import sys
import threading
import time
from pathlib import Path

sys.path[:0] = [str(Path(__file__).resolve().parents[1]), str(Path(__file__).resolve().parents[1] / "tests")]

from agentrun_bridge import Reply, Runner  # noqa: E402
from workflows import INPUT, REFUND, ToyOrders  # noqa: E402


def judge(request):
    return {"answers": {qid: {"type": "noul", "noul": 0.9} for qid in request["questions"]}}


def note(request):
    return Reply({"note": "Sorry about that."}, {"prompt_tokens": 1, "completion_tokens": 1})


def summary(samples: list[float]) -> str:
    ordered = sorted(samples)
    p = lambda q: ordered[min(len(ordered) - 1, int(q * len(ordered)))]  # noqa: E731
    return f"p50 {p(0.5):6.2f} ms  p95 {p(0.95):6.2f} ms  mean {statistics.fmean(ordered):6.2f} ms  (n={len(ordered)})"


def timed(fn, n: int) -> list[float]:
    out = []
    for _ in range(n):
        started = time.perf_counter()
        fn()
        out.append((time.perf_counter() - started) * 1000)
    return out


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--n", type=int, default=300)
    parser.add_argument("--threads", type=int, default=16)
    parser.add_argument("--no-confine", action="store_true", help="run the host without Node's permission model")
    parser.add_argument("--no-events", action="store_true", help="do not stream interpreter events into the trace")
    args = parser.parse_args()

    started = time.perf_counter()
    runner = Runner(confine=not args.no_confine)
    runner.validate(REFUND)
    cold = (time.perf_counter() - started) * 1000
    limits = {"events": not args.no_events}

    def run_once():
        result = runner.run(REFUND, INPUT, run_node=note, run_judge=judge, run_effect=ToyOrders().run_effect, limits=limits)
        assert result["ok"], result["error"]
        return result

    for _ in range(30):  # warm the JIT and the thread pool
        runner.validate(REFUND, INPUT)
        run_once()

    print(f"host: {runner._process().command[0].rsplit('/', 1)[-1]} {'confined' if not args.no_confine else 'unconfined'}, "
          f"events {'off' if args.no_events else 'on'}")
    print(f"cold start + first validate: {cold:.0f} ms")
    print(f"validate (warm):             {summary(timed(lambda: runner.validate(REFUND, INPUT), args.n))}")
    print(f"dry_run (warm):              {summary(timed(lambda: runner.dry_run(REFUND, INPUT), args.n))}")
    print(f"5-node run (warm):           {summary(timed(run_once, args.n))}")
    trace = run_once()["trace"]
    print(f"  one run's trace: {sum(e['kind'] == 'call' for e in trace)} calls, {sum(e['kind'] == 'event' for e in trace)} events")

    per_thread = max(1, args.n // args.threads)
    started = time.perf_counter()
    threads = [threading.Thread(target=lambda: [run_once() for _ in range(per_thread)]) for _ in range(args.threads)]
    for thread in threads:
        thread.start()
    for thread in threads:
        thread.join()
    elapsed = time.perf_counter() - started
    total = per_thread * args.threads
    print(f"concurrent: {total} runs from {args.threads} threads in {elapsed:.2f} s = {total / elapsed:.0f} runs/s")
    runner.close()


if __name__ == "__main__":
    main()
