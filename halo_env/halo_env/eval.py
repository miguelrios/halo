"""One command: score a model served behind an OpenAI-compatible endpoint on N instances per family per split.

    python -m halo_env.eval --base_url http://localhost:8000/v1 --model <served name> --mode emit --n 10 \\
        --splits dev test --out results/

Modes:

- ``emit``: the model compiles each instance's request into a workflow; the workflow runs on the instance shown (the
  solve verdict) and on ``--k_unseen`` unseen ones (the training reward, reported as ``unseen pass``). The workflow's
  own model nodes call the same endpoint and model.
- ``emit_fewshot``: ``emit`` with ``--few_shot`` worked examples (other apps' tasks) in the system prompt.
- ``react``: the baseline. A tool-calling agent does each instance directly, up to ``--max_turns`` turns.
- ``python``: the model writes one Python function, run per instance (:mod:`halo_env.python_mode`).
- ``codemode``: the model writes one Pi codemode script, run as is in Pi's QuickJS sandbox per instance
  (:mod:`halo_env.codemode_mode`); ``models.classify`` is answered by ``--node_adapters``' judge. Needs Node 22.19+.

Writes ``<out>/<tag>.json`` (meta, per-split and per-family summaries, per-episode records), ``<out>/<tag>.md`` (the
table) and ``<out>/<tag>.trajectories.jsonl``. Needs no key: a local vLLM server takes any, so the client sends
``OPENAI_API_KEY`` when set and nothing (lite) or ``EMPTY`` (Halo) otherwise.

Engines (``--engine``): ``halo`` runs the episodes through Halo's own rollout loop, retries, effort binding and
trajectory format (``halo.environments.rollouts.eval_runner``), on a machine with Halo and torch. ``lite``
(:mod:`halo_env.lite`) plays the same episodes with the standard library only, for a CPU machine scoring remote
endpoints. ``auto`` (default) picks ``halo`` when it imports, else ``lite``. The ``python`` and ``codemode`` modes always run on lite.
"""

from __future__ import annotations

import argparse
import asyncio
import json
import os
import re
import time
from pathlib import Path
from typing import Any

from halo_env import aggregate, backends, dataset
from halo_env.metering import MeteredClient
from halo_env.compile_core import eval_fields, fs2_kwargs

MODES = ("emit", "emit_fewshot", "react", "python", "codemode")
ENGINES = ("auto", "halo", "lite")
# Constrained decoding for the compile turn: vLLM's OpenAI server takes response_format json_object. Only the emit
# modes use it; the ReAct turns call tools.
CONSTRAINED_BODY = {"response_format": {"type": "json_object"}}


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Score emit / react on AgentRun task families via an OpenAI-compatible endpoint.")
    p.add_argument("--base_url", required=True)
    p.add_argument("--model", required=True, help="served model name")
    p.add_argument("--mode", choices=MODES, default="emit")
    p.add_argument("--engine", choices=ENGINES, default="auto", help="halo: Halo's rollout loop; lite: stdlib only")
    p.add_argument("--splits", nargs="+", default=["dev"])
    p.add_argument("--n", type=int, default=10, help="instances per family per split")
    p.add_argument("--ambiguous_n", type=int, default=0,
                   help="the ambiguous slice: this many extra ambiguous items per judged family, counted in column (c) "
                        "only (6 in the runs we quote)")  # fmt: skip
    p.add_argument("--seed", type=int, default=0, help="instance set: seeds 1,000,000 + seed * 1,000 + i, never a training seed")
    p.add_argument("--train_block", type=int, default=None,
                   help="lite engine, --splits train only: run on training prompt seeds block * 1,000 + i (block 0..9) "
                        "instead of eval seeds, for a teacher harvest whose scripts may become training rows")
    p.add_argument("--families", nargs="*", default=None, help="only these family ids")
    p.add_argument("--items_manifest", default=None,
                   help="lite engine: run exactly the items an items manifest lists (results/v3bank/manifest.json), in "
                        "its order, on its unseen seeds; --n, --seed and --ambiguous_n then choose nothing, and "
                        "--families may only be omitted or 'all'")  # fmt: skip
    p.add_argument("--k_unseen", type=int, default=4)
    p.add_argument("--few_shot", type=int, default=2, help="examples in emit_fewshot")
    p.add_argument("--few_shot_source", choices=("gold", "library", "composed"), default="composed",
                   help="composed-family workflows (default; the only source for a run whose trajectories may be "
                        "published or become training data), or, for eval-only runs, the curated gold workflows or "
                        "the hand-written library")  # fmt: skip
    p.add_argument("--constrained", action="store_true", help="JSON-constrained decoding for the compile turn")
    p.add_argument(
        "--format", default="json",
        help="emission format for the emit modes (halo_env.emission): json, js (a Pi codemode script compiled by the "
             "bridge), or a module under formats/ such as fenced",
    )
    p.add_argument("--max_turns", type=int, default=None, help="emit: 1 = single turn, 2 = one repair; react: tool turns")
    p.add_argument("--diag_uncalled", action="store_true",
                   help="--format js (FS-2, off by default): a compiled script that declares a top-level function, never "
                        "calls it and does nothing else is an invalid attempt with one compile diagnostic, so the repair "
                        "turn answers it (halo_env.uncalled)")  # fmt: skip
    p.add_argument("--first_reply_from", default=None,
                   help="lite engine, emit, --max_turns >= 2 (FS-2, off by default): a stored <tag>.trajectories.jsonl; "
                        "each item's stored first reply is turn 1, matched by id (refused when the stored prompt or "
                        "system prompt differs), and the repair turn is live")  # fmt: skip
    p.add_argument("--writer_cue", choices=("toplevel",), default=None,
                   help="--format js (FS-2, off by default): append a cue sentence to the system prompt "
                        "(compile_core.WRITER_CUES)")  # fmt: skip
    p.add_argument("--react_instances", choices=("unseen", "target"), default="unseen",
                   help="react: 'unseen' runs one fresh episode on each of the item's K unseen instances and scores "
                        "them as a script's unseen runs (comparable to unseen pass; lite engine); 'target' runs the "
                        "shown instance only, as before")  # fmt: skip
    p.add_argument("--temperature", type=float, default=0.6)
    p.add_argument("--top_p", type=float, default=0.95)
    p.add_argument("--sampling_seed", type=int, default=None,
                   help="lite engine: each policy request sends its own vLLM seed, from this seed, the item and the turn")
    p.add_argument("--final_number_set", action="store_true",
                   help="lite engine, --seed 900..999 only: the one run allowed on the held-back final-number set "
                        "(halo_env/cards/eval-q3b); never a climb eval")
    p.add_argument("--serving", default=None,
                   help="JSON or @file: the server's serving facts (halo_env.serving.FIELDS), checked against its "
                        "/v1/models and /version and recorded in the meta (halo_env/cards/eval-q3b)")
    p.add_argument("--session_id", default=None,
                   help="the launching session's id (halo_modal.session mints one per launch): recorded as meta.session_id "
                        "in the summary and the trajectories' meta line, and on every lite trajectory row, so a scorer can "
                        "bind the outputs to one launch")
    p.add_argument("--max_tokens", type=int, default=None,
                   help="per reply; default 4096 for the one-pass modes (the GRPO rollout cap), 8192 for react")
    p.add_argument("--request_timeout", type=float, default=300.0)
    p.add_argument("--python_timeout", type=float, default=30.0, help="python mode: seconds per program run")
    p.add_argument("--codemode_timeout", type=float, default=30.0,
                   help="codemode mode: seconds per script run, judge calls included (Pi sandbox deadline)")
    p.add_argument("--max_workers", type=int, default=16)
    p.add_argument("--chat_template_kwargs", default="{}", help='JSON, e.g. {"enable_thinking": false}')
    p.add_argument("--extra_body", default="{}", help="JSON merged into every policy request (lite engine)")
    p.add_argument("--node_extra_body", default=None, help="JSON for the workflow's own model calls (default: none)")
    p.add_argument("--worlds", default="halo_worlds", help="worlds backend import spec")
    p.add_argument("--runner", default="agentrun_bridge:Runner", help="bridge runner import spec")
    p.add_argument("--node_adapters", default="openai",
                   help="'openai' (same endpoint, first-token logprob judge), 'text-match' (same endpoint, the judge's "
                        "label read from its reply, uncalibrated) or module:factory")  # fmt: skip
    p.add_argument("--out", default="results")
    p.add_argument("--tag", default=None, help="file name stem (default: <mode>__<model>__seed<seed>)")
    args = p.parse_args(argv)
    if args.max_tokens is None:
        args.max_tokens = 8192 if args.mode == "react" else 4096
    check_format(p, args)
    if args.first_reply_from and (args.engine != "lite" or args.mode != "emit" or (args.max_turns or 1) < 2):
        p.error("--first_reply_from runs on --engine lite, --mode emit, with --max_turns 2 or more (a live repair turn)")
    if args.items_manifest:
        if args.engine == "halo":
            p.error("--items_manifest runs on the lite engine")
        if args.families not in (None, ["all"]):
            p.error("--items_manifest names its items: --families may only be omitted or 'all'")
        if args.ambiguous_n or args.train_block is not None:
            p.error("--items_manifest names its items: no --ambiguous_n slice and no --train_block")
        args.families = None
    return args


def check_format(parser: argparse.ArgumentParser, args: argparse.Namespace) -> None:
    """Resolve --format now, so a typo or a format that cannot take --constrained fails before any request."""
    from halo_env.emission import get_format

    try:
        fmt = get_format(args.format)
    except ValueError as exc:
        parser.error(str(exc))
    if fmt.name != "json" and args.mode not in ("emit", "emit_fewshot"):
        parser.error("--format applies to the emit modes")
    if args.constrained and not fmt.json_object:
        parser.error(f"--constrained asks for one JSON object; the {fmt.name} format's reply is not one")
    if fmt.encode is None and args.mode == "emit_fewshot":
        parser.error(f"the {fmt.name} format has no encoder, so it has no few-shot replies: use --mode emit")
    if (getattr(args, "diag_uncalled", False) or getattr(args, "writer_cue", None)) and fmt.compile is None:
        parser.error("--diag_uncalled and --writer_cue apply to a compiling format (--format js)")


def _compiler_meta(envs: dict[str | None, Any]) -> dict[str, Any]:
    """``{"compiler": ...}`` when the env compiles its replies (``--format js``): the CLI path, pin and sha256."""
    core = getattr(envs.get(None), "core", None)
    if core is None or core.format.compile is None:
        return {}
    from halo_env.lite_eval import compiler_meta

    return {"compiler": compiler_meta(core)}


def build_envs(args: argparse.Namespace, family_ids: list[str]) -> dict[str | None, Any]:
    """``{None: env}`` for the emit modes (one env serves every family); ``{family_id: env}`` for react."""
    if args.mode == "react":
        from halo_env.react_env import AgentRunReactEnv

        kw = {} if args.max_turns is None else {"max_turns": args.max_turns}
        return {fid: AgentRunReactEnv(family_id=fid, worlds=args.worlds, **kw) for fid in family_ids}
    from halo_env.compile_env import AgentRunCompileEnv

    kw = {} if args.max_turns is None else {"max_turns": args.max_turns}
    env = AgentRunCompileEnv(
        worlds=args.worlds,
        runner=args.runner,
        node_adapters=args.node_adapters,
        node_base_url=args.base_url,
        node_model=args.model,
        k_unseen=args.k_unseen,
        run_target=True,
        few_shot=args.few_shot if args.mode == "emit_fewshot" else 0,
        few_shot_source=args.few_shot_source,
        format=args.format,
        node_adapter_kwargs=node_adapter_kwargs(args),
        reward_guard=False,  # eval reports the ladder and never trains on it
        **fs2_kwargs(args),
        **kw,
    )
    return {None: env}


def node_adapter_kwargs(args: argparse.Namespace) -> dict[str, Any] | None:
    """The workflow's own model calls (``--node_extra_body``, e.g. thinking off for one-token judge answers)."""
    if not args.node_extra_body or args.node_adapters not in ("openai", "text-match"):
        return None
    return {"extra_body": json.loads(args.node_extra_body)}


def episode_record(result: dict[str, Any], sample: dict[str, Any], row: dict[str, Any], usage: dict[str, Any], mode: str) -> dict[str, Any]:
    """One aggregate record from Halo's sample record, the trajectory it serialized and the metered usage."""
    info = (sample.get("trajectory") or {}).get("info") or {}
    solved = sample.get("success")
    rec: dict[str, Any] = {
        "id": result.get("id"),
        "family_id": row["family_id"],
        "split": row["split"],
        "mode": mode,
        "solved": None if solved is None else bool(solved),
        "invalid": bool(sample.get("error")) and solved is not None,
        "error": sample.get("error") or sample.get("generation_error"),
        "reward": sample.get("reward"),
        "policy": usage,
        "workflow": {"llm_calls": 0, "tokens": 0, "wall_s": 0.0},
        "compile": None,
    }
    if row.get("slice"):
        rec["slice"] = row["slice"]
    compile_info = info.get("compile")
    if compile_info is not None:
        rec.update(eval_fields(compile_info))
    elif (info.get("react") or {}).get("effects") is not None:
        rec["effects"] = info["react"]["effects"]
    return rec


async def run_eval(args: argparse.Namespace, client: Any) -> dict[str, Any]:
    from halo.environments.rollout_config import RolloutConfig
    from halo.environments.rollouts.eval_runner import collect_results

    worlds = backends.load_worlds(args.worlds)
    rollout = RolloutConfig(
        temperature=args.temperature,
        top_p=args.top_p,
        max_tokens=args.max_tokens,
        model_name=args.model,
        request_timeout=args.request_timeout,
        chat_template_kwargs=json.loads(args.chat_template_kwargs),
    )
    mode_rows = "react" if args.mode == "react" else "compile"
    if getattr(args, "items_manifest", None):
        raise SystemExit("--items_manifest runs on the lite engine (--engine lite)")
    rows, ambiguous_found = dataset.eval_rows(
        worlds, args.splits, args.n, seed=args.seed, k_unseen=args.k_unseen, mode=mode_rows, family_ids=args.families,
        ambiguous_n=args.ambiguous_n, format=getattr(args, "format", None) if mode_rows == "compile" else None,
    )
    if not rows:
        raise SystemExit(f"no families in splits {args.splits}" + (f" matching {args.families}" if args.families else ""))
    by_id = {row["id"]: row for row in rows}
    envs = build_envs(args, sorted({row["family_id"] for row in rows}))
    metered = MeteredClient(client)
    started = time.monotonic()
    results: list[dict[str, Any]] = []
    for key, env in envs.items():
        chosen = [row for row in rows if key is None or row["family_id"] == key]
        results += await collect_results(
            env,
            dataset.to_examples(chosen),
            metered,
            rollout=rollout,
            num_samples=1,
            max_workers=args.max_workers,
            collect_trajectories=True,
        )
    records = [
        episode_record(r, s, by_id[r["id"]], metered.meter.get(by_id[r["id"]]["prompt"]), args.mode)
        for r in results
        for s in r["samples"]
    ]
    return {
        "meta": {
            "mode": args.mode,
            "model": args.model,
            "splits": args.splits,
            "n_per_family": args.n,
            "ambiguous_n": args.ambiguous_n,  # the ambiguous slice per judged family; column (c) only
            "ambiguous_found": ambiguous_found,
            "seed": args.seed,
            "k_unseen": args.k_unseen,
            "few_shot": args.few_shot if args.mode == "emit_fewshot" else 0,
            "few_shot_source": args.few_shot_source,
            "worlds": args.worlds,
            "node_adapters": args.node_adapters,  # who answers the workflow's model and judge nodes; (c) depends on it
            "node_extra_body": args.node_extra_body,
            "judge_adapter": backends.judge_adapter_name(args.node_adapters, args.mode),
            "chat_template_kwargs": json.loads(args.chat_template_kwargs),
            "constrained": bool(args.constrained),
            "format": args.format,
            "max_turns": args.max_turns,
            "temperature": args.temperature,
            "max_tokens": args.max_tokens,
            "prompt_version": dataset.prompt_version("react" if args.mode == "react" else "compile", args.format),
            **_compiler_meta(envs),
            **fs2_kwargs(args),
            "wall_s": time.monotonic() - started,
        },
        "summary": aggregate.group_summaries(records),
        "episodes": records,
        "_results": results,
    }


def write_outputs(report: dict[str, Any], out_dir: str, tag: str) -> dict[str, Path]:
    from halo.environments.rollouts.eval_runner import write_trajectories_jsonl

    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    paths = {"json": out / f"{tag}.json", "md": out / f"{tag}.md", "trajectories": out / f"{tag}.trajectories.jsonl"}
    body = {k: v for k, v in report.items() if not k.startswith("_")}
    paths["json"].write_text(json.dumps(body, indent=2, default=str))
    meta = report["meta"]
    title = f"{meta['mode']} · {meta['model']} · seed {meta['seed']} · n={meta['n_per_family']}/family"
    paths["md"].write_text(aggregate.markdown_table(report["summary"], title=title, judge_adapter=meta.get("judge_adapter")))
    write_trajectories_jsonl(str(paths["trajectories"]), meta, report["_results"])
    return paths


def default_tag(args: argparse.Namespace) -> str:
    model = "".join(c if c.isalnum() or c in "._-" else "-" for c in args.model)
    fmt = "" if getattr(args, "format", "json") == "json" else f"-{args.format.replace(':', '-').replace('.', '-')}"
    where = f"train{args.train_block}" if getattr(args, "train_block", None) is not None else f"seed{args.seed}"
    fs2 = ("-diaguncalled" if getattr(args, "diag_uncalled", False) else "") + (f"-cue{args.writer_cue}" if getattr(args, "writer_cue", None) else "")
    fs2 += "-replay1" if getattr(args, "first_reply_from", None) else ""
    return f"{args.mode}{fmt}{'-constrained' if args.constrained else ''}{fs2}__{model}__{where}"


def halo_available() -> bool:
    try:
        import halo.environments.rollouts.eval_runner  # noqa: F401  (imports torch)
    except Exception:
        return False
    return True


def resolve_engine(args: argparse.Namespace) -> str:
    if args.mode in ("python", "codemode"):
        return "lite"
    if args.mode == "react" and getattr(args, "react_instances", "unseen") == "unseen":
        if args.engine == "halo":
            raise SystemExit("--mode react --react_instances unseen runs on the lite engine; Halo's react env runs the "
                             "target instance only (--react_instances target)")  # fmt: skip
        return "lite"
    if args.engine == "auto":
        return "lite" if getattr(args, "items_manifest", None) else "halo" if halo_available() else "lite"
    return args.engine


def add_serving(meta: dict[str, Any], args: argparse.Namespace, *, get: Any = None) -> None:
    """With ``--serving``: refuse facts that don't name ``--model`` or that the server contradicts, then record them
    (``serving``) and what the server reported (``serving_reported``). Without it the meta gets no key."""
    if not args.serving:
        return
    from halo_env import serving

    try:
        facts = serving.parse(args.serving)
        if facts["served_model_name"] != args.model:
            raise ValueError(f"served_model_name {facts['served_model_name']!r} is not --model {args.model!r}")
        reported = serving.check_server(facts, args.base_url, get=get)
    except ValueError as exc:
        raise SystemExit(f"--serving: {exc}") from None
    meta["serving"] = facts
    meta["serving_reported"] = reported


def main(argv: list[str] | None = None) -> None:
    args = parse_args(argv)
    engine = resolve_engine(args)
    if engine != "lite" and args.sampling_seed is not None:
        raise SystemExit("--sampling_seed needs the lite engine")
    if engine != "lite" and args.final_number_set:
        raise SystemExit("--final_number_set needs the lite engine")
    if engine != "lite" and args.train_block is not None:
        raise SystemExit("--train_block needs the lite engine")
    tag = args.tag or default_tag(args)
    serving_meta: dict[str, Any] = {}
    add_serving(serving_meta, args)  # before the run, so a wrong server costs nothing
    session_id = getattr(args, "session_id", None)
    if session_id is not None:
        if not re.fullmatch(r"[0-9a-f]{32}", session_id):
            raise SystemExit(f"--session_id {session_id!r} is not a 32-hex session id (uuid4().hex)")
        serving_meta["session_id"] = session_id
    if engine == "lite":
        from halo_env import lite_eval

        report = lite_eval.run(args)
        report["meta"].update(serving_meta)
        if session_id is not None:
            for traj in report["_trajectories"]:
                traj["session_id"] = session_id
        paths = lite_eval.write_outputs(report, args.out, tag)
    else:
        if args.constrained and args.mode != "react" and "HALO_EVAL_EXTRA_BODY" not in os.environ:
            os.environ["HALO_EVAL_EXTRA_BODY"] = json.dumps(CONSTRAINED_BODY)
        from halo.inference.openai_client import build_openai_client

        client = build_openai_client(args.base_url, api_key_override=os.environ.get("OPENAI_API_KEY") or "EMPTY")
        report = asyncio.run(run_eval(args, client))
        report["meta"]["engine"] = "halo"
        report["meta"].update(serving_meta)
        paths = write_outputs(report, args.out, tag)
    print(Path(paths["md"]).read_text())
    print("\n".join(f"{k}: {v}" for k, v in paths.items()))


if __name__ == "__main__":
    main()
