"""``python -m halo_env.eval --engine lite``: the eval loop of :mod:`halo_env.eval` on :mod:`halo_env.lite`.

Same rows (``halo_env.dataset.build_rows``), same records and aggregation, same output files; no Halo, no torch, no
third-party package.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import time
from pathlib import Path
from typing import Any

from halo_env import aggregate, backends, dataset, lite
from halo_env.compile_core import CompileCore, fs2_kwargs
from halo_env.prompt import PROMPT_VERSION

CONSTRAINED_BODY = {"response_format": {"type": "json_object"}}


def sampling(args: argparse.Namespace, *, constrained: bool) -> lite.Sampling:
    extra = dict(json.loads(args.extra_body or "{}"))
    template_kwargs = json.loads(args.chat_template_kwargs or "{}")
    if template_kwargs:
        extra["chat_template_kwargs"] = template_kwargs
    if constrained:
        extra.update(CONSTRAINED_BODY)
    return lite.Sampling(model=args.model, temperature=args.temperature, top_p=args.top_p, max_tokens=args.max_tokens, extra_body=extra,
                         seed=getattr(args, "sampling_seed", None))


def build_core(args: argparse.Namespace, few_shot: int) -> CompileCore:
    from halo_env.eval import node_adapter_kwargs

    return CompileCore(
        worlds=args.worlds,
        runner=args.runner,
        node_adapters=args.node_adapters,
        node_base_url=args.base_url,
        node_model=args.model,
        node_adapter_kwargs=node_adapter_kwargs(args),
        k_unseen=args.k_unseen,
        run_target=True,
        few_shot=few_shot,
        few_shot_source=args.few_shot_source,
        format=getattr(args, "format", "json"),
        **fs2_kwargs(args),
    )


def run(args: argparse.Namespace, client: Any = None) -> dict[str, Any]:
    """``client``: anything with ``create(**body) -> dict`` (default :class:`halo_env.lite.ChatClient`).
    ``--final_number_set`` opens the held-back seeds for this run only, and only with ``--seed`` 900..999."""
    train_block = getattr(args, "train_block", None)
    if train_block is not None:
        # A teacher harvest on training seeds (lead G-RESOURCE): the train split only, never an eval seed.
        if list(args.splits) != ["train"]:
            raise SystemExit("--train_block runs the train split only (--splits train)")
        if getattr(args, "final_number_set", False) or args.seed != 0:
            raise SystemExit("--train_block takes no --seed and no --final_number_set: it never runs an eval seed")
        report = _run(args, client)
        report["meta"].update(purpose="train", train_block=train_block)
        return report
    manifest = getattr(args, "items_manifest", None)
    if manifest and dataset.load_manifest(manifest).get("purpose") == "train":
        # an R4HARVEST-style manifest on training seeds (train_manifest.rows): never an eval seed, said in the meta
        if getattr(args, "final_number_set", False):
            raise SystemExit("--final_number_set with a purpose 'train' items manifest: it never runs an eval seed")
        report = _run(args, client)
        report["meta"]["purpose"] = "train"
        return report
    if not getattr(args, "final_number_set", False):
        return _run(args, client)
    if dataset.EVAL_SEED_BASE + args.seed * dataset.SEED_BLOCK not in backends.FINAL_PROMPT_SEEDS:
        raise ValueError("--final_number_set needs --seed in 900..999, the final-number set's eval seeds")
    with backends.final_number_set():
        report = _run(args, client)
    report["meta"]["final_number_set"] = True
    return report


def _run(args: argparse.Namespace, client: Any = None) -> dict[str, Any]:
    worlds = backends.load_worlds(args.worlds)
    mode_rows = "react" if args.mode == "react" else "compile"
    train_block = getattr(args, "train_block", None)
    rows, ambiguous_found = dataset.eval_rows_for(
        args, worlds, mode=mode_rows, format=getattr(args, "format", None) if mode_rows == "compile" else None,
        purpose="eval" if train_block is None else "train", seed=train_block,
    )
    if not rows:
        raise SystemExit(f"no families in splits {args.splits}" + (f" matching {args.families}" if args.families else ""))
    client = client or lite.ChatClient(args.base_url, timeout=args.request_timeout)
    started = time.monotonic()
    compiler = None
    if args.mode == "react":
        samp = sampling(args, constrained=False)
        turns = args.max_turns or 12

        if getattr(args, "react_instances", "unseen") == "unseen":

            def episode(row):
                return lite.react_unseen_episode(worlds, client, samp, row, max_turns=turns)
        else:

            def episode(row):
                return lite.react_episode(worlds, client, samp, row, max_turns=turns)
    elif args.mode == "python":
        from halo_env import python_mode

        samp = sampling(args, constrained=False)
        runner = python_mode.PythonCore(
            worlds=args.worlds, judge=python_mode.judge_for(args, client), k_unseen=args.k_unseen, run_target=True,
            timeout_s=args.python_timeout,
        )

        def episode(row):
            return python_mode.python_episode(runner, client, samp, row, max_turns=args.max_turns or 1)
    elif args.mode == "codemode":
        from halo_env import codemode_mode

        samp = sampling(args, constrained=False)
        run_node, run_judge = codemode_mode.adapters_for(args)
        cm_core = codemode_mode.CodemodeCore(
            worlds=args.worlds, run_judge=run_judge, run_node=run_node, k_unseen=args.k_unseen, run_target=True,
            timeout_s=args.codemode_timeout,
        )

        def episode(row):
            return codemode_mode.codemode_episode(cm_core, client, samp, row, max_turns=args.max_turns or 1)
    else:
        core = build_core(args, args.few_shot if args.mode == "emit_fewshot" else 0)
        core.require_compiler()  # --format js: no compiler, no requests
        compiler = compiler_meta(core) if core.format.compile is not None else None
        samp = sampling(args, constrained=args.constrained)
        turns = args.max_turns or 1
        firsts = load_first_replies(args.first_reply_from, rows, core) if getattr(args, "first_reply_from", None) else None

        def episode(row):
            if firsts is not None:
                return lite.compile_episode(core, client, samp, row, max_turns=turns, first_reply=firsts[row["id"]])
            return lite.compile_episode(core, client, samp, row, max_turns=turns)

    records, trajectories = lite.run_rows(rows, episode, max_workers=args.max_workers)
    slices = {row["id"]: row["slice"] for row in rows if row.get("slice")}
    for rec in records:
        rec["mode"] = args.mode
        if rec.get("id") in slices:
            rec["slice"] = slices[rec["id"]]
    return {
        "meta": {**run_meta(args, ambiguous_found, compiler), "wall_s": time.monotonic() - started},
        "summary": aggregate.group_summaries(records),
        "episodes": records,
        "_trajectories": trajectories,
    }



def run_meta(args: argparse.Namespace, ambiguous_found: Any, compiler: Any) -> dict[str, Any]:
    """An eval's meta, every key but ``wall_s``: what the run writes, and what evalspec's spec records for an eval it
    has not run yet (its react evals)."""
    manifest = getattr(args, "items_manifest", None)
    return {
        "engine": "lite",
        "mode": args.mode,
        "model": args.model,
        "base_url_host": args.base_url.split("//", 1)[-1].split("/", 1)[0],
        "splits": args.splits,
        # an --items_manifest run's items are the manifest's: --n, --seed and --ambiguous_n chose nothing, so null
        "n_per_family": None if manifest else args.n,
        "ambiguous_n": None if manifest else args.ambiguous_n,  # the ambiguous slice per judged family; column (c) only
        "ambiguous_found": ambiguous_found,
        "seed": None if manifest else args.seed,
        "k_unseen": args.k_unseen,
        "few_shot": args.few_shot if args.mode == "emit_fewshot" else 0,
        "few_shot_source": args.few_shot_source,
        "worlds": args.worlds,
        "node_adapters": args.node_adapters,  # who answers the workflow's model and judge nodes; (c) depends on it
        "node_extra_body": args.node_extra_body,
        "judge_adapter": backends.judge_adapter_name(args.node_adapters, args.mode),
        "chat_template_kwargs": json.loads(args.chat_template_kwargs),
        "constrained": bool(args.constrained),
        "format": getattr(args, "format", "json"),
        "max_turns": args.max_turns,
        "temperature": args.temperature,
        "max_tokens": args.max_tokens,
        "sampling_seed": args.sampling_seed,  # None: requests carry no seed
        "prompt_version": run_prompt_version(args),
        **({"codemode": codemode_meta(args)} if args.mode == "codemode" else {}),
        **({"react_instances": getattr(args, "react_instances", "unseen")} if args.mode == "react" else {}),
        **({"compiler": compiler} if compiler is not None else {}),
        **({"items_manifest": manifest_meta(manifest)} if manifest else {}),
        **fs2_kwargs(args),
        **({"first_reply_from": first_reply_meta(args.first_reply_from)} if getattr(args, "first_reply_from", None) else {}),
    }


def first_reply_meta(path: str) -> dict[str, Any]:
    return {"path": path, "sha256": hashlib.sha256(Path(path).read_bytes()).hexdigest()}


def load_first_replies(path: str, rows: list[dict[str, Any]], core: CompileCore) -> dict[str, dict[str, Any]]:
    """``--first_reply_from`` (FS-2): each row's stored first reply, matched by id, as ``{content, finish}``. Refuses
    (SystemExit, before any request) a row with no stored episode, a stored user prompt whose sha256 is not the
    rendered prompt's, or a stored system prompt that is not this run's. ``finish`` is ``length`` when the stored
    episode's next message is the length nudge (the reply was cut off), else ``stop``."""
    lines = [json.loads(x) for x in Path(path).read_text(encoding="utf-8").split("\n") if x.strip()]  # "\n" only
    stored = {t.get("id"): t for t in lines if "meta" not in t}
    system = core.system_prompt()
    out: dict[str, dict[str, Any]] = {}
    for row in rows:
        t = stored.get(row["id"])
        messages = (t or {}).get("messages") or []
        roles = [m.get("role") for m in messages]
        if t is None or "user" not in roles or "assistant" not in roles:
            raise SystemExit(f"--first_reply_from {path}: no stored first reply for {row['id']}")
        user = messages[roles.index("user")]["content"]
        if hashlib.sha256(user.encode()).hexdigest() != hashlib.sha256(row["prompt"].encode()).hexdigest():
            raise SystemExit(f"--first_reply_from {path}: {row['id']}: the stored prompt sha256 differs from the rendered one")
        if roles[0] != "system" or messages[0]["content"] != system:
            raise SystemExit(f"--first_reply_from {path}: {row['id']}: the stored system prompt differs from this run's")
        at = roles.index("assistant")
        nxt = messages[at + 1] if at + 1 < len(messages) else {}
        cut = nxt.get("role") == "user" and nxt.get("content") == core.LENGTH_NUDGE
        out[row["id"]] = {"content": messages[at].get("content") or "", "finish": "length" if cut else "stop"}
    return out


def manifest_meta(path: str) -> dict[str, Any]:
    """What an ``--items_manifest`` run records of its manifest: the path as given, the ids hash in the manifest's own
    form (canonical JSON of the ids in order) and its spec items hash, both recomputed from the content."""
    m = dataset.load_manifest(path)
    fields = dataset.MANIFEST_ITEM_FIELDS
    return {"path": path, "ids_sha256": dataset.canon_sha256([i["id"] for i in m["items"]]),
            "spec_items_sha256": dataset.canon_sha256([{k: i.get(k) for k in fields} for i in m["items"]])}  # fmt: skip


def run_prompt_version(args: argparse.Namespace) -> str:
    """codemode and --format js runs carry the workflow-mode surface version; the rest the compile prompt's."""
    if args.mode == "codemode":
        from halo_env.js_surface import JS_SURFACE_VERSION

        return JS_SURFACE_VERSION
    if args.mode == "react":
        return PROMPT_VERSION
    return dataset.prompt_version("compile", getattr(args, "format", None))


def compiler_meta(core: CompileCore) -> dict[str, Any]:
    """What compiled the js replies: the CLI path, pin and sha256 (halo_env.cli_compiler), or the runner's own stdio
    compile when it reports none."""
    meta = getattr(core.runner, "compiler_meta", None)
    return meta() if callable(meta) else {"via": type(core.runner).__module__ + ":" + type(core.runner).__name__}


def codemode_meta(args: argparse.Namespace) -> dict[str, Any]:
    """What the codemode arm ran on: the sandbox package, the classify model the prompt names, the deadline."""
    from halo_env import codemode_mode, js_surface

    lock = json.loads((codemode_mode.HOST_DIR / "package-lock.json").read_text())
    return {
        "pi_codemode": lock["packages"]["node_modules/@earendil-works/pi-codemode"]["version"],
        "classify_model": js_surface.CLASSIFY_MODEL,
        "judge_prelude": js_surface.JUDGE_MODEL if js_surface.JUDGE_CONSTANT else None,
        "timeout_s": args.codemode_timeout,
        "surface_version": js_surface.JS_SURFACE_VERSION,
        "unclear_sentence": js_surface.UNCLEAR_SENTENCE,
    }


def write_outputs(report: dict[str, Any], out_dir: str, tag: str) -> dict[str, Path]:
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    paths = {"json": out / f"{tag}.json", "md": out / f"{tag}.md", "trajectories": out / f"{tag}.trajectories.jsonl"}
    body = {k: v for k, v in report.items() if not k.startswith("_")}
    paths["json"].write_text(json.dumps(body, indent=2, default=str))
    meta = report["meta"]
    title = f"{meta['mode']} · {meta['model']} · seed {meta['seed']} · n={meta['n_per_family']}/family"
    paths["md"].write_text(aggregate.markdown_table(report["summary"], title=title, judge_adapter=meta.get("judge_adapter")))
    lite.write_trajectories(str(paths["trajectories"]), meta, report["_trajectories"])
    return paths
