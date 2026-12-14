"""BMIN-VERIFY: what each first reply of a harvest did on its prompt's nine worlds (rung 4 b-min). Writes the records
``halo_env.bmin_select`` reads; it selects nothing and repairs nothing.

Input: a prompt manifest (results/r4harvest: the harvest pool or the yield screen) and one trajectories file per
generation subseed, each a ``halo_env.eval`` run of the parent on exactly the manifest's prompts. For every (prompt,
subseed) the driver takes the FIRST assistant message of the trajectory, verbatim, and nothing else of the run: not the
run's own script, stage, repairs or scores. It then runs that reply

- under the parent's frozen judge: the adapters the eval builds (``backends.load_node_adapters`` with the eval's
  ``--node_adapters``, endpoint, model and ``--node_extra_body``), refused unless they are the ones the runs' own meta
  names, and written into every record, and
- under the program oracle (``harvest_verify.OracleJudge``, no model),

on the prompt's own world (``target``), the manifest's four search worlds and its four hidden worlds, through
``harvest_verify`` (the bridge compiler, the interpreter and the family's checker; train-only and held-out refusals
first). Each world's record keeps what the run left behind (``effects``, ``handover``, ``writes``); the selector reads
the branch from ``effects.changed`` and ``handover``. The wrapper class (``wraprate``) and the uncalled-function flag (``uncalled``) are the
eval's own detectors on the reply's script.

A trajectory that is not the manifest's prompt (family, prompt seed, rendered prompt, search worlds), a file of
another format, world set, parent or judge setting than the manifest and the rest, a run whose sampling seed is not
the subseed it is given as, a prompt missing from a file, or a detector that cannot run stops the driver: nothing is written. An infra error on a world is recorded; the selector then selects nothing.

    python -m halo_env.bmin_verify --manifest M.json --trajectories 0=ss0.jsonl 1=ss1.jsonl 2=ss2.jsonl 3=ss3.jsonl \\
        --node_adapters openai --node_base_url URL --node_model NAME [--node_extra_body JSON] --out verify.jsonl [--shard i/n]

One JSON line per (prompt, subseed), in manifest order then subseed. Shards split the prompts; concatenate their files.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import sys
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

from halo_env import backends, uncalled, wraprate
from halo_env import harvest_verify as hv

SETS = ("target", "search", "hidden")
WORLD_KEYS = ("seed", "set", "status", "ran", "passed", "stage", "error", "tool_calls", "writes", "refused_calls", "forbidden", "handover",
              "escalated", "failed_tests", "effects", "asked")  # fmt: skip


class Mismatch(ValueError):
    """The inputs do not belong together, or a detector could not run. Nothing is written."""


def sha(text: str) -> str:
    return hashlib.sha256(text.encode()).hexdigest()


def first_reply(trajectory: Mapping[str, Any]) -> tuple[list[dict], str]:
    """(the messages before it, the first assistant message's text), both as the trajectory holds them."""
    messages = list(trajectory.get("messages") or [])
    for n, message in enumerate(messages):
        if message.get("role") == "assistant":
            if not isinstance(message.get("content"), str):
                raise Mismatch(f"{trajectory.get('id')}: the first assistant message has no text")
            return [dict(m) for m in messages[:n]], message["content"]
    raise Mismatch(f"{trajectory.get('id')}: no assistant message")


def bind(item: Mapping[str, Any], trajectory: Mapping[str, Any]) -> tuple[list[dict], str]:
    """The prompt messages and first reply of ``trajectory``, once it is shown to be ``item``'s prompt."""
    record = trajectory.get("record") or {}
    where = f"{item['id']} ({trajectory.get('id')})"
    if trajectory.get("family_id") != item["family_id"] or record.get("prompt_seed") != item["prompt_seed"]:
        raise Mismatch(f"{where}: not the manifest's family and prompt seed")
    if [int(s) for s in record.get("unseen_seeds") or []] != [int(s) for s in item["search"]]:
        raise Mismatch(f"{where}: the run's unseen seeds are not the manifest's search worlds")
    prompt, reply = first_reply(trajectory)
    users = [m.get("content") for m in prompt if m.get("role") == "user"]
    if len(users) != 1 or not isinstance(users[0], str) or sha(users[0]) != item["user_prompt_sha256"]:
        raise Mismatch(f"{where}: the user message is not the manifest's rendered prompt")
    return prompt, reply


def _world(world: Mapping[str, Any], name: str) -> dict[str, Any]:
    """The facts kept of one world. A world the reply never ran on (it did not compile) was left untouched: no write
    and no hand-over, stated so that every completed record carries effects on all nine worlds."""
    out = {k: (name if k == "set" else world[k]) for k in WORLD_KEYS if k == "set" or k in world}
    if out.get("status") == "not_run":
        out |= {"writes": [], "handover": False, "effects": {"changed": False}}
    return out


def nine(reply: str, item: Mapping[str, Any], judge: Any, core: Any, *, wrap_command: Sequence[str] | None = None,
         heldout: Any = None) -> dict[str, Any]:  # fmt: skip
    """``reply`` on the target, search and hidden worlds under ``judge``. The search and hidden worlds go through
    ``harvest_verify.verify`` (its refusals run first); the target is the prompt's own world, run the same way."""
    out = hv.verify(reply, item["family_id"], item["prompt_seed"], item["search"], item["hidden"], judge=judge, core=core,
                    wrap_command=wrap_command, heldout=heldout)  # fmt: skip
    seed = int(item["prompt_seed"])
    compiled = core.check(reply, {"family_id": item["family_id"], "prompt_seed": seed})
    if compiled["stage"] != out["compile"]["stage"]:
        raise Mismatch(f"{item['id']}: the reply compiled to {compiled['stage']} and then to {out['compile']['stage']}")
    if compiled["stage"] == "ran":
        target = hv.run_world(core, compiled["workflow"], core.worlds.get(item["family_id"]), seed, judge)
        if isinstance(judge, hv.OracleJudge):
            target["asked"] = [{k: q.get(k) for k in ("qid", "key", "kind")} for q in judge.asked.get(seed, [])]
    else:
        target = {"seed": seed, "ran": False, "passed": False, "stage": compiled["stage"],
                  "status": "infra_error" if compiled["stage"] == hv.STAGE_INFRA else "not_run"}  # fmt: skip
    worlds = [_world(target, "target"), *(_world(w, w["set"]) for w in out["worlds"])]
    return {"judge": judge.name, "compile": {"stage": out["compile"]["stage"], "errors": out["compile"]["errors"]}, "wrap": out["wrap"],
            "script_sha256": out["script_sha256"], "worlds": worlds}  # fmt: skip


def verify_attempt(item: Mapping[str, Any], trajectory: Mapping[str, Any], subseed: int, *, canon: str, serving: Any, p_judge: Any,
                   core: Any, run: Mapping[str, Any] | None = None, wrap_command: Sequence[str] | None = None, uncalled_command: Sequence[str] | None = None,
                   heldout: Any = None) -> dict[str, Any]:  # fmt: skip
    """The selector's record for one (prompt, subseed)."""
    from halo_env import js_surface

    prompt, reply = bind(item, trajectory)
    p = nine(reply, item, p_judge, core, wrap_command=wrap_command, heldout=heldout)
    oracle = nine(reply, item, hv.OracleJudge(), core, wrap_command=wrap_command, heldout=heldout)  # a fresh one: its questions are this reply's
    if p["compile"]["stage"] != oracle["compile"]["stage"] or p["script_sha256"] != oracle["script_sha256"]:
        raise Mismatch(f"{item['id']}#{subseed}: the two runs did not compile the same script")
    if p["wrap"].get("class") is None:
        raise Mismatch(f"{item['id']}#{subseed}: the wrapper classifier did not run: {p['wrap'].get('error')}")
    script, _ = js_surface.extract_script(reply)
    flagged = bool(script) and uncalled.check(script, **({"command": uncalled_command} if uncalled_command else {})) is not None
    return {
        "prompt_id": item["id"], "family_id": item["family_id"], "prompt_seed": int(item["prompt_seed"]), "subseed": int(subseed),
        "manifest_canon_sha256": canon, "serving": serving, "search": [int(s) for s in item["search"]], "hidden": [int(s) for s in item["hidden"]],
        "trajectory_id": trajectory.get("id"), "run": dict(run or {}), "messages": prompt, "reply": reply, "reply_sha256": sha(reply), "script_sha256": p["script_sha256"],
        "compile": p["compile"], "wrap": p["wrap"], "uncalled": flagged,
        "p": {"judge": p["judge"], "settings": getattr(p_judge, "settings", None), "worlds": p["worlds"]}, "oracle": {"judge": oracle["judge"], "worlds": oracle["worlds"]},
    }  # fmt: skip


def judge_settings(node_adapters: str, node_model: str | None, node_extra_body: str | None) -> dict[str, Any]:
    """What makes the parent's judge, as the eval's meta names it."""
    return {"node_adapters": node_adapters, "judge_adapter": backends.judge_adapter_name(node_adapters), "model": node_model,
            "node_extra_body": json.loads(node_extra_body) if node_extra_body else None}  # fmt: skip


def settings_of(meta: Mapping[str, Any]) -> dict[str, Any]:
    """The same four facts from a run's meta: the judge its own workflows were served."""
    body = meta.get("node_extra_body")
    return {"node_adapters": meta.get("node_adapters"), "judge_adapter": meta.get("judge_adapter"), "model": meta.get("model"),
            "node_extra_body": json.loads(body) if isinstance(body, str) and body else body or None}  # fmt: skip


def load_runs(manifest: Mapping[str, Any], files: Mapping[int, str | Path], settings: Mapping[str, Any] | None = None) -> tuple[Any, dict[int, dict], dict[int, dict[str, dict]]]:
    """(the one serving fact, subseed -> what names that run, subseed -> prompt id -> trajectory), once every file is a
    run, generated with its subseed as the sampling seed, of exactly the manifest's prompts, in its format and on its worlds, by one parent whose judge
    settings are ``settings`` (None: the runs must still agree with each other)."""
    ids = [i["id"] for i in manifest["items"]]
    runs: dict[int, dict[str, dict]] = {}
    named: dict[int, dict] = {}
    servings, judges = set(), set()
    for subseed, path in sorted(files.items()):
        meta, trajectories = wraprate.load(path)
        if meta.get("format") != manifest.get("format") or meta.get("worlds") != manifest.get("worlds"):
            raise Mismatch(f"{path}: not a {manifest.get('format')} run on the worlds {manifest.get('worlds')}")
        if meta.get("purpose") not in (None, "train"):
            raise Mismatch(f"{path}: a run for {meta.get('purpose')}, not a training run")
        if meta.get("serving") is None:
            raise Mismatch(f"{path}: the run names no serving fact")
        seed = meta.get("sampling_seed")
        if type(seed) is not int or seed != int(subseed):
            raise Mismatch(f"{path}: generated with sampling seed {seed!r}, not its subseed {int(subseed)}")
        servings.add(json.dumps(meta["serving"], sort_keys=True))
        judges.add(json.dumps(settings_of(meta), sort_keys=True))
        named[int(subseed)] = {"file_sha256": hashlib.sha256(Path(path).read_bytes()).hexdigest(), "sampling_seed": meta.get("sampling_seed"),
                               "temperature": meta.get("temperature")}  # fmt: skip
        by_id: dict[str, dict] = {}
        for t in trajectories:
            key = f"{t.get('family_id')}/{(t.get('record') or {}).get('prompt_seed')}"
            if key in by_id:
                raise Mismatch(f"{path}: {key} appears twice")
            by_id[key] = t
        if sorted(by_id) != sorted(ids):
            raise Mismatch(f"{path}: {len(set(ids) - set(by_id))} manifest prompts are missing and {len(set(by_id) - set(ids))} are not the manifest's")
        runs[int(subseed)] = by_id
    if len(servings) != 1:
        raise Mismatch(f"the runs name {len(servings)} serving facts: one parent serves a harvest")
    if len(judges) != 1 or (settings is not None and json.loads(next(iter(judges))) != dict(settings)):
        raise Mismatch(f"the judge settings are not the runs' own: runs {sorted(judges)}, here {json.dumps(settings, sort_keys=True)}")
    if len({r["file_sha256"] for r in named.values()}) != len(named):
        raise Mismatch("two subseeds are the same file")
    return json.loads(servings.pop()), named, runs


def run(manifest: Mapping[str, Any], files: Mapping[int, str | Path], *, p_judge: Any, core: Any = None, shard: tuple[int, int] = (0, 1),
        **kw: Any) -> list[dict[str, Any]]:  # fmt: skip
    serving, named, runs = load_runs(manifest, files, getattr(p_judge, "settings", None))
    core = core if core is not None else hv.make_core(worlds=manifest["worlds"])
    out = []
    for n, item in enumerate(manifest["items"]):
        if n % shard[1] != shard[0]:
            continue
        for subseed in sorted(runs):
            out.append(verify_attempt(item, runs[subseed][item["id"]], subseed, canon=manifest["canon_sha256"], serving=serving,
                                      p_judge=p_judge, core=core, run=named[subseed], **kw))  # fmt: skip
    return out


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    p.add_argument("--manifest", required=True)
    p.add_argument("--trajectories", required=True, nargs="+", metavar="SUBSEED=FILE")
    p.add_argument("--node_adapters", required=True, help="the parent's judge: openai, text-match or module:factory (backends.load_node_adapters)")
    p.add_argument("--node_base_url", default=None)
    p.add_argument("--node_model", default=None)
    p.add_argument("--node_extra_body", default=None, help="JSON, exactly the eval's --node_extra_body (thinking off for one-token judge answers)")
    p.add_argument("--out", required=True)
    p.add_argument("--shard", default="0/1", help="i/n: only the prompts whose manifest index is i modulo n")
    args = p.parse_args(argv)
    files = {}
    for pair in args.trajectories:
        subseed, _, path = pair.partition("=")
        if not path or int(subseed) in files:
            p.error(f"--trajectories takes SUBSEED=FILE once per subseed, not {pair!r}")
        files[int(subseed)] = path
    i, _, n = args.shard.partition("/")
    if not 0 <= int(i) < int(n):
        p.error(f"--shard {args.shard}: i/n with 0 <= i < n")
    kwargs = {"extra_body": json.loads(args.node_extra_body)} if args.node_extra_body and args.node_adapters in ("openai", "text-match") else {}
    run_node, run_judge = backends.load_node_adapters(args.node_adapters, base_url=args.node_base_url, model=args.node_model, **kwargs)  # as eval.py builds them
    judge = hv.FixedJudge(args.node_model or args.node_adapters, run_node, run_judge)
    judge.settings = judge_settings(args.node_adapters, args.node_model, args.node_extra_body)
    try:
        records = run(json.loads(Path(args.manifest).read_text()), files, p_judge=judge, shard=(int(i), int(n)))
    except (Mismatch, hv.Refused) as exc:
        print(f"bmin_verify: {exc}", file=sys.stderr)
        return 2
    Path(args.out).write_text("".join(json.dumps(r, sort_keys=True, ensure_ascii=False) + "\n" for r in records))
    infra = sum(any(w.get("status") == "infra_error" for j in ("p", "oracle") for w in r[j]["worlds"]) for r in records)
    print(json.dumps({"records": len(records), "subseeds": sorted(files), "with_infra_error": infra, "out": args.out}))
    return 0


if __name__ == "__main__":
    sys.exit(main())
