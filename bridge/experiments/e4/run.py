"""E4 runs (PLAN.md): the 201 dev judge prompts per arm, and the downstream rows on the frozen gold workflows.

    plain       --arm T|F                       one judge call per dev item               -> <out>.json
    downstream  --row T-deployed|T+U|F+U        each dev item's world through its gold workflow -> <out>.json

Run from the work tree's root with PYTHONPATH=bridge:worlds:worlds/gold:worlds/tools:halo_env. The server key, if any,
comes from OPENAI_API_KEY and is never written out.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import pathlib
import sys
import time
from concurrent.futures import ThreadPoolExecutor

HERE = pathlib.Path(__file__).resolve().parent
WORK = HERE.parents[2]
ITEMS = WORK / "worlds" / "judge_rows" / "probe-items.jsonl"
DEV_SHA256 = "7b510756cb29cb3d1f274634be66c1bd468f8516e020cd87754db19eff31b891"
FAMILIES = ("billing.expense_categorize", "bookings.request_from_email", "support.churn_risk")
UNCLEAR = "unclear"
UNCLEAR_MEANING = "The text does not settle it: it fits two of the answers equally well, or what would decide it is missing."
T_EXTRA = {"return_tokens_as_token_ids": False, "chat_template_kwargs": {"enable_thinking": False}}  # the eval's node_extra_body
F_EXTRA = {"chat_template_kwargs": {"enable_thinking": False}}


def dev_items(path: pathlib.Path = ITEMS) -> list[dict]:
    rows = [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]
    dev = sorted((r for r in rows if r.get("slice") == "dev"), key=lambda r: r["id"])
    digest = hashlib.sha256("\n".join(json.dumps(r, sort_keys=True, ensure_ascii=False) for r in dev).encode()).hexdigest()
    if digest != DEV_SHA256:
        raise SystemExit(f"the dev items hash to {digest}, not the preregistered {DEV_SHA256}")
    return dev


def make_judge(arm: str, base_url: str, model: str, api_key: str | None):
    if arm == "T":
        from agentrun_bridge.openai import openai_run_judge
        return openai_run_judge(base_url, model, api_key=api_key, extra_body=T_EXTRA, fallback="error")
    if arm == "F":
        from agentrun_bridge.freetext import openai_run_judge_freetext
        return openai_run_judge_freetext(base_url, model, api_key=api_key, extra_body=F_EXTRA)
    raise SystemExit(f"unknown arm {arm!r}")


def classify_error(error: BaseException) -> str:
    """`invalid` for an answer the arm could not give (counts as a failure), `infra` for transport (rerun once)."""
    from agentrun_bridge.freetext import InvalidAnswer
    from agentrun_bridge.openai import ChatError
    if isinstance(error, InvalidAnswer):
        return "invalid"
    if isinstance(error, (ChatError, OSError, TimeoutError)):
        return "infra"
    if isinstance(error, ValueError):  # T with fallback="error": no label carried first-token mass
        return "invalid"
    return "infra"


def ask_plain(judge, item: dict) -> dict:
    (qid,) = item["request"]["questions"]
    row = {"id": item["id"], "family_id": item["family_id"], "truth": item["truth"],
           "options": list(item["request"]["questions"][qid]["criteria"])}
    started = time.perf_counter()
    try:
        out = judge(item["request"])
        answer = out["answers"][qid]
        row.update(status="ok", choice=answer["choice"], probabilities=answer["probabilities"],
                   calibrated=out.get("calibrated", True), **({"freetext": out["freetext"][qid]} if "freetext" in out else {}))
    except Exception as error:  # noqa: BLE001 - recorded, classified, never guessed
        row.update(status=classify_error(error), error=f"{type(error).__name__}: {error}"[:400],
                   **({"freetext": {"reply": error.reply, "rule": "invalid"}} if hasattr(error, "reply") else {}))
    row["ms"] = round((time.perf_counter() - started) * 1000, 1)
    return row


def with_unclear(judge):
    """The +U wrapper (PLAN.md, downstream): add `unclear` where the script's question has none, ask the arm, map an
    `unclear` answer to the script's review signal (confidence 0 / probability 0.5) and any other answer back onto the
    script's options."""
    from agentrun_bridge.openai import _choice_confidence

    def run_judge(request: dict) -> dict:
        asked, kinds = {}, {}
        for qid, q in request["questions"].items():
            if q["type"] == "choice" and UNCLEAR not in q["criteria"]:
                asked[qid], kinds[qid] = {**q, "criteria": {**q["criteria"], UNCLEAR: UNCLEAR_MEANING}}, "choice+u"
            elif q["type"] == "noul":
                criteria = q.get("criteria") or {}
                asked[qid] = {"type": "choice", "instructions": q.get("instructions", ""),
                              "criteria": {"yes": criteria.get("true", ""), "no": criteria.get("false", ""), UNCLEAR: UNCLEAR_MEANING}}
                kinds[qid] = "noul+u"
            else:
                asked[qid], kinds[qid] = q, "as-is"
        out = judge({**request, "questions": asked})
        answers = {}
        for qid, a in out["answers"].items():
            if kinds[qid] == "as-is":
                answers[qid] = a
                continue
            p = a["probabilities"]
            rest = [o for o in p if o != UNCLEAR]
            total = sum(p[o] for o in rest)
            share = {o: (p[o] / total if total > 0 else 1 / len(rest)) for o in rest}
            if a["choice"] == UNCLEAR:
                answers[qid] = ({"type": "noul", "noul": 0.5} if kinds[qid] == "noul+u" else
                                {"type": "choice", "choice": max(rest, key=share.get), "probabilities": share, "confidence": 0.0})
            elif kinds[qid] == "noul+u":
                answers[qid] = {"type": "noul", "noul": share["yes"]}
            else:
                answers[qid] = {"type": "choice", "choice": a["choice"], "probabilities": share, "confidence": _choice_confidence(share, a["choice"])}
        return {**out, "answers": answers, "e4_raw": out["answers"], "e4_asked": asked}

    return run_judge


def action_of(family_id: str, output) -> str:
    """review, act, none or failed, from the gold script's own output."""
    if not isinstance(output, dict):
        return "failed"
    if family_id == "billing.expense_categorize":
        return "review" if output.get("category") == UNCLEAR else "act"
    if family_id == "bookings.request_from_email":
        return "review" if output.get("decision") == "needs_review" else "act"
    if family_id == "support.churn_risk":
        return {"needs_review": "review", "none": "none"}.get(output.get("action"), "act")
    raise ValueError(family_id)


def gold_workflows(runner) -> dict:
    from halo_env.js_format import compile_tools
    import halo_worlds
    out = {}
    for family_id in FAMILIES:
        script = (WORK / "compiler" / "pairs" / family_id / "script.js").read_text(encoding="utf-8")
        result = runner.compile(script, compile_tools(halo_worlds.get(family_id)))
        if not result.get("ok"):
            raise SystemExit(f"{family_id}: the gold script does not compile: {result.get('diagnostics')}")
        out[family_id] = result["workflow"]
    return out


def run_downstream(row: str, judge_for, items: list[dict], workers: int) -> list[dict]:
    import halo_worlds
    import harness
    from agentrun_bridge import Runner

    runner = Runner(timeout=120)
    workflows = gold_workflows(runner)

    def one(item: dict) -> dict:
        instance = halo_worlds.get(item["family_id"]).sample(item["seed"])
        world = instance.fresh_world()
        base = harness.adapters(instance, world)
        judged: list[dict] = []
        arm_judge = judge_for()

        def run_judge(request: dict) -> dict:
            try:
                out = arm_judge(request)
            except Exception as error:  # noqa: BLE001 - recorded, then the node fails as the run would
                judged.append({"status": classify_error(error), "error": f"{type(error).__name__}: {error}"[:400],
                               **({"reply": error.reply} if hasattr(error, "reply") else {})})
                raise
            judged.append({"status": "ok", "answers": out["answers"], **({"raw": out["e4_raw"]} if "e4_raw" in out else {}),
                           **({"freetext": out["freetext"]} if "freetext" in out else {})})
            return out

        result = runner.run(workflows[item["family_id"]], instance.inputs, run_effect=base["run_effect"], run_node=base["run_node"],
                            run_judge=run_judge, limits={"timeout_s": 120, "events": False})
        check = instance.check(world, result.get("output"))
        expected = "review" if item["truth"] == UNCLEAR else action_of(item["family_id"], instance._output)
        status = next((j["status"] for j in judged if j["status"] != "ok"), "ok" if result.get("ok") else "run_failed")
        return {"id": item["id"], "family_id": item["family_id"], "seed": item["seed"], "truth": item["truth"], "row": row,
                "status": status, "passed": check.passed, "failures": [f["name"] for f in check.failures()], "failure_detail": check.failures()[:2], "output": result.get("output"),
                "error": result.get("error"), "action": action_of(item["family_id"], result.get("output")) if result.get("ok") else "failed",
                "expected_action": expected, "judge": judged}

    try:
        with ThreadPoolExecutor(max_workers=workers) as pool:
            return list(pool.map(one, items))
    finally:
        runner.close()


def main(argv: list[str]) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = parser.add_subparsers(dest="cmd", required=True)
    for name in ("plain", "downstream"):
        p = sub.add_parser(name)
        p.add_argument("--base_url", required=True)
        p.add_argument("--model", default="Qwen/Qwen3.8-27B")
        p.add_argument("--out", required=True)
        p.add_argument("--workers", type=int, default=8)
        p.add_argument("--limit", type=int, default=None, help="first N items only (smoke tests on a fake server)")
        if name == "plain":
            p.add_argument("--arm", choices=("T", "F"), required=True)
        else:
            p.add_argument("--row", choices=("T-deployed", "T+U", "F+U"), required=True)
    args = parser.parse_args(argv)
    api_key = os.environ.get("OPENAI_API_KEY")
    items = dev_items()[: args.limit]
    started = time.time()
    if args.cmd == "plain":
        judge = make_judge(args.arm, args.base_url, args.model, api_key)
        with ThreadPoolExecutor(max_workers=args.workers) as pool:
            rows = list(pool.map(lambda item: ask_plain(judge, item), items))
        meta = {"kind": "plain", "arm": args.arm}
    else:
        arm = "T" if args.row.startswith("T") else "F"
        wrap = args.row.endswith("+U")
        judge = make_judge(arm, args.base_url, args.model, api_key)
        judge = with_unclear(judge) if wrap else judge
        rows = run_downstream(args.row, lambda: judge, items, args.workers)
        meta = {"kind": "downstream", "row": args.row}
    infra = [r["id"] for r in rows if r["status"] == "infra"]
    out = {**meta, "model": args.model, "base_url_host": args.base_url.split("//")[-1].split("/")[0], "items": len(rows),
           "dev_sha256": DEV_SHA256, "started": started, "seconds": round(time.time() - started, 1), "infra": infra, "rows": rows}
    pathlib.Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    pathlib.Path(args.out).write_text(json.dumps(out, ensure_ascii=False, indent=1), encoding="utf-8")
    print(f"{args.cmd} {meta}: {len(rows)} items, {len(infra)} infra errors, {out['seconds']} s -> {args.out}")
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
