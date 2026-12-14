"""equivalence.memo_judge under threads: one judge call per (A, B) within a run, and every caller gets that answer.

Before the per-key lock, threads that missed the cache together each asked the judge, and a borderline pair could
come back yes on one seed and no on another within the same run."""

from __future__ import annotations

import itertools
import threading
import time

from halo_env import equivalence as eq

N = 16


def _request(a="Is the customer leaving?", b="Will the customer churn?", questions=None):
    return {"state": {"question_a": a, "question_b": b},
            "questions": questions or {eq.QUESTION_ID: {"type": "noul", "instructions": eq.INSTRUCTIONS}}}  # fmt: skip


def _flipping_judge(calls):
    """A judge that answers differently on every call, slowly enough that concurrent misses overlap."""
    counter = itertools.count()

    def run_judge(request):
        n = next(counter)
        calls.append(request)
        time.sleep(0.05)
        return {"answers": {q: {"value": n % 2 == 0, "p_yes": 0.4 + 0.2 * (n % 2), "call": n} for q in request["questions"]}}

    return run_judge


def _all_at_once(fn, n=N):
    barrier = threading.Barrier(n)
    out: list = [None] * n
    errors: list = []

    def one(i):
        barrier.wait()
        try:
            out[i] = fn(i)
        except Exception as exc:  # noqa: BLE001
            errors.append(exc)

    threads = [threading.Thread(target=one, args=(i,)) for i in range(n)]
    for t in threads:
        t.start()
    for t in threads:
        t.join(timeout=30)
    assert not any(t.is_alive() for t in threads), "a thread is stuck"
    return out, errors


def test_threads_on_one_key_make_one_call_and_share_its_answer():
    calls: list = []
    ask = eq.memo_judge(_flipping_judge(calls))
    out, errors = _all_at_once(lambda i: ask(_request()))
    assert not errors
    assert len(calls) == 1
    assert all(r == out[0] for r in out)
    assert out[0]["answers"][eq.QUESTION_ID]["call"] == 0


def test_threads_on_distinct_keys_do_not_wait_for_each_other():
    calls: list = []
    flipping = _flipping_judge(calls)
    lock = threading.Lock()
    in_flight = {"now": 0, "max": 0}

    def run_judge(request):
        with lock:
            in_flight["now"] += 1
            in_flight["max"] = max(in_flight["max"], in_flight["now"])
        try:
            return flipping(request)
        finally:
            with lock:
                in_flight["now"] -= 1

    ask = eq.memo_judge(run_judge)
    out, errors = _all_at_once(lambda i: ask(_request(a=f"question {i}")))
    assert not errors
    assert len(calls) == N
    assert in_flight["max"] > 1  # one lock per key, not one for the whole memo


def test_added_questions_on_a_cached_key_are_asked_once_and_merged():
    calls: list = []
    ask = eq.memo_judge(_flipping_judge(calls))
    ask(_request())
    more = {eq.QUESTION_ID: {"type": "noul"}, "map_x": {"type": "choice"}}
    out, errors = _all_at_once(lambda i: ask(_request(questions=more)))
    assert not errors
    assert len(calls) == 2
    assert list(calls[1]["questions"]) == ["map_x"]
    assert all(r == out[0] for r in out)
    assert out[0]["answers"][eq.QUESTION_ID]["call"] == 0 and out[0]["answers"]["map_x"]["call"] == 1


def test_a_failed_call_is_not_cached_and_the_next_caller_asks_again():
    calls: list = []
    flipping = _flipping_judge(calls)
    failed = threading.Event()

    def run_judge(request):
        if not failed.is_set():
            failed.set()
            calls.append(request)
            raise eq.EquivalenceInfra("judge down")
        return flipping(request)

    ask = eq.memo_judge(run_judge)
    out, errors = _all_at_once(lambda i: ask(_request()), n=4)
    assert len(errors) == 1 and isinstance(errors[0], eq.EquivalenceInfra)
    assert len(calls) == 2  # the failure, then one successful call shared by the other three
    answers = [r for r in out if r is not None]
    assert len(answers) == 3 and all(r == answers[0] for r in answers)
