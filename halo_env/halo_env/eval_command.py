"""The one command that scores a model on our eval (submission.yaml ``finetune.eval_command``; GRADERPATH gap 5).

    python halo_env/scripts/eval_command.py --weights Qwen/Qwen3.8-27B                  # base, sampling seeds 0 1 2
    python halo_env/scripts/eval_command.py --weights Qwen/Qwen3.8-27B --seed 1         # base, sampling seed 1 alone
    python halo_env/scripts/eval_command.py --weights <merged checkpoint dir or hub id[@revision]>
    python halo_env/scripts/eval_command.py --weights ... --base_url http://127.0.0.1:8000/v1   # a server already up
    python halo_env/scripts/eval_command.py --weights ... --fresh_block 7xx   # held-out items no one has scored

It scores in workflow mode (HILLCLIMB.md 4ffe494): the model's script is compiled by the pinned AgentRun compiler,
validated and run on the AgentRun interpreter (spec evals ``heldout_wf``, ``dev400_wf``, ``curated_wf``). A script the
compiler declines is the model's failure, never run as plain JavaScript. ``--executor code`` scores the code-mode
comparison arm instead (the same prompts, the script run as is in Pi's QuickJS sandbox; spec evals ``heldout``,
``dev``, ``curated``).

It serves the weights with ``vllm serve`` exactly as ``cards/eval-q3b/spec.json`` pins (the launch flags, context
length and chat template the baseline was scored with, under the base's served name, so the eval argv, the judge's
model field and the per-model settings stay the base's), runs the spec's eval argv once per sampling seed, has
``evalspec.check_eval`` confirm each result (meta, items sha256, system prompt, cell sizes, serving facts) and prints
the cells. A checkpoint is a merged one: LoRA launch flags would change the pinned serving facts.

The command reads nothing but public downloads: the weights from the Hugging Face Hub (or a local directory) and the
pinned Node from nodejs.org when no Node 22.19+ is on PATH. pi-codemode and its two dependencies are vendored in
``codemode_host/node_modules`` with their licenses (``codemode_host/THIRD_PARTY_NOTICES.md``), so nothing runs npm or
reaches a package registry. The chat template comes from the Halo checkout this tree sits in
(``jinja-templates/``), checked against the pinned sha256. Our eval code is standard library only, so it runs in the
vLLM image as is. The vLLM server runs in its own session and its whole process tree is killed on the way out.
"""

from __future__ import annotations

import argparse
import collections
import hashlib
import importlib.util
import json
import os
import signal
import subprocess
import sys
import time
import urllib.request
from collections.abc import Callable, Mapping, Sequence
from pathlib import Path
from typing import Any

HALO_ENV = Path(__file__).resolve().parents[1]  # halo_env/
ROOT = HALO_ENV.parent  # the tree that holds halo_env/, worlds/ and bridge/
SPEC = HALO_ENV / "cards" / "eval-q3b" / "spec.json"
EVALSPEC = HALO_ENV / "cards" / "eval-q3b" / "evalspec.py"
TEMPLATES_IN_IMAGE = "/opt/halo-templates/"  # where the baseline's server saw Halo's jinja-templates/
GEN_CONFIG_SAMPLING = ("repetition_penalty", "temperature", "top_k", "top_p", "min_p", "max_new_tokens")
HEADLINE_EVAL = "heldout"  # lead G-R1 (12-02): the submitted eval holds the held-out families only
EXECUTORS = ("workflow", "code")
HEADLINE_EXECUTOR = "workflow"  # HILLCLIMB.md 4ffe494: workflow mode decides; code mode is the comparison arm
# Eval seed blocks nobody has scored a model on (GRADERPATH gap 8): prompt seeds 1,700,000-1,899,999 and their unseen
# pools. 0-699 hold the climb, GRPO test, dev, gold judge and judge-confidence blocks; 900-999 are the final-number set.
FRESH_BLOCKS = range(700, 900)
FRESH_META = ("seed", "ambiguous_found")  # what a fresh block changes in the held-out eval's meta; the rest is fixed
# Fresh blocks set aside for one recorded run (GRADERPATH gap 8). While "run" is None the block is approved and unrun:
# only --spend_block <block> with the stock weights and the headline executor reaches it. Once the run is recorded here
# the block is refused for good.
SPENT_BLOCKS: dict[int, dict[str, Any]] = {
    899: {"purpose": "lead's end-to-end check, base weights",
          "run": "ap-Y437nZEO1UWs2S0bESHsf5 at work 45a0ede, rc 0; results/fresh-899 (d4bff97), not a baseline"},
}


class EvalCommandError(SystemExit):
    pass


def load_spec(path: Path = SPEC) -> dict[str, Any]:
    return json.loads(Path(path).read_text())


def pinned_facts(spec: Mapping[str, Any]) -> dict[str, Any]:
    pinned = (spec.get("serving") or {}).get("pinned")
    if not pinned:
        raise EvalCommandError("spec.json has no pinned serving facts (evalspec.py pin-serving)")
    return pinned["facts"]


def halo_root() -> Path:
    """The Halo checkout: $HALO_ROOT, else this tree's root when it is the Halo fork (it has jinja-templates/)."""
    if os.environ.get("HALO_ROOT"):
        return Path(os.environ["HALO_ROOT"])
    if (ROOT / "jinja-templates").is_dir():
        return ROOT
    raise EvalCommandError("no Halo checkout: run from the Halo fork, or set HALO_ROOT to one")


def chat_template(spec: Mapping[str, Any], root: Path) -> Path:
    """The chat template the baseline's server was given, in this Halo checkout, refused unless its sha256 is pinned."""
    args = spec["server"]["server_args"]
    image_path = args[args.index("--chat-template") + 1]
    if not image_path.startswith(TEMPLATES_IN_IMAGE):
        raise EvalCommandError(f"chat template {image_path} is not under {TEMPLATES_IN_IMAGE}")
    path = root / "jinja-templates" / image_path[len(TEMPLATES_IN_IMAGE):]
    want = pinned_facts(spec)["chat_template_sha256"]
    got = hashlib.sha256(path.read_bytes()).hexdigest() if path.is_file() else "no such file"
    if got != want:
        raise EvalCommandError(f"chat template {path}: sha256 {got}, pinned {want}")
    return path


def _flag_args(launch_args: Mapping[str, Any]) -> list[str]:
    out: list[str] = []
    for flag, value in launch_args.items():
        if value is True:
            out.append(flag)
        elif isinstance(value, (dict, list)):
            out += [flag, json.dumps(value)]
        else:
            out += [flag, str(value)]
    return out


def server_argv(spec: Mapping[str, Any], source: str, template: Path, *, port: int, gpu_memory: float) -> list[str]:
    """``vllm serve`` as pinned: the launch flags of the baseline's facts, its context length and template, the base's
    served name. Where and how it listens and its memory headroom are not facts (serving.DROPPED)."""
    facts = pinned_facts(spec)
    return ["vllm", "serve", source, "--served-model-name", facts["served_model_name"], "--host", "127.0.0.1",
            "--port", str(port), "--max-model-len", str(facts["max_model_len"]), "--gpu-memory-utilization",
            str(gpu_memory), "--chat-template", str(template), *_flag_args(facts["launch_args"])]  # fmt: skip


def dir_digest(d: Path) -> str:
    """One sha256 over the sorted (relative path, file sha256) list: a merged checkpoint's id in the serving facts."""
    files = {}
    for f in sorted(x for x in Path(d).rglob("*") if x.is_file()):
        h = hashlib.sha256()
        with f.open("rb") as fh:
            for chunk in iter(lambda: fh.read(1 << 24), b""):
                h.update(chunk)
        files[str(f.relative_to(d))] = h.hexdigest()
    return hashlib.sha256(json.dumps(sorted(files.items())).encode()).hexdigest()


def resolve_weights(weights: str, *, download: Callable[[str, str | None], Path] | None = None) -> tuple[Path, str]:
    """``(local dir, weights id)``: a directory is its own source, identified by its digest; a hub id
    ``org/name[@revision]`` is downloaded (public weights, no token) and identified by the snapshot's commit."""
    if Path(weights).is_dir():
        d = Path(weights).resolve()
        return d, f"{d.name}@sha256:{dir_digest(d)}"
    repo, _, revision = weights.partition("@")
    if download is None:
        try:
            from huggingface_hub import snapshot_download  # in the vLLM image
        except ImportError:
            raise EvalCommandError("a hub id needs huggingface_hub (the vLLM image has it); or pass a local directory") from None

        def download(r, rev):
            return Path(snapshot_download(r, revision=rev or None))

    d = download(repo, revision or None)
    return d, f"{repo}@{d.name}"


def serving_facts(spec: Mapping[str, Any], argv: Sequence[str], weights_id: str, source: Path, version: str,
                  template: Path) -> dict[str, Any]:  # fmt: skip
    """The serving facts ``eval --serving`` takes (halo_env.serving.FIELDS), from what this command served: the dtype
    and sampling defaults from the weights' own config files, the version the server reports."""
    from halo_env import serving

    gen_path = source / "generation_config.json"
    gen = json.loads(gen_path.read_text()) if gen_path.is_file() else {}
    conf = json.loads((source / "config.json").read_text())
    dtype = (conf.get("text_config") or {}).get("dtype") or conf.get("dtype") or conf.get("torch_dtype")
    facts = pinned_facts(spec)
    return {"weights": weights_id, "served_model_name": facts["served_model_name"], "dtype": dtype,
            "max_model_len": facts["max_model_len"], "vllm_version": version,
            "chat_template_sha256": hashlib.sha256(template.read_bytes()).hexdigest(),
            "sampling_defaults": {("max_tokens" if k == "max_new_tokens" else k): gen[k] for k in GEN_CONFIG_SAMPLING if k in gen},
            "launch_args": serving.normalize_args(argv)}  # fmt: skip


def _get_json(url: str, timeout: float = 5.0) -> Any:
    with urllib.request.urlopen(url, timeout=timeout) as r:
        return json.loads(r.read() or b"null")


class Server:
    """``vllm serve`` in its own session: started, waited on with a bound, and killed as a process tree on exit."""

    def __init__(self, argv: Sequence[str], log_path: Path, *, port: int, startup_timeout_s: float, poll_s: float = 5.0,
                 get: Callable[[str], Any] = _get_json):  # fmt: skip
        self.argv, self.log_path, self.port = list(argv), Path(log_path), port
        self.startup_timeout_s, self.poll_s, self.get = startup_timeout_s, poll_s, get
        self.proc: subprocess.Popen | None = None

    @property
    def root_url(self) -> str:
        return f"http://127.0.0.1:{self.port}"

    def tail(self, n: int = 4000) -> str:
        return self.log_path.read_text(errors="replace")[-n:] if self.log_path.exists() else ""

    def __enter__(self) -> Server:
        self.log_path.parent.mkdir(parents=True, exist_ok=True)
        self.log = self.log_path.open("w")
        self.proc = subprocess.Popen(self.argv, stdout=self.log, stderr=subprocess.STDOUT, start_new_session=True)
        started = time.monotonic()
        try:
            while True:
                if self.proc.poll() is not None:
                    raise EvalCommandError(f"vllm exited {self.proc.returncode} before it was healthy:\n{self.tail()}")
                try:
                    self.get(f"{self.root_url}/health")
                    break
                except Exception:  # noqa: BLE001 - not up yet
                    pass
                if time.monotonic() - started > self.startup_timeout_s:
                    raise EvalCommandError(f"vllm not healthy after {self.startup_timeout_s:.0f} s:\n{self.tail()}")
                time.sleep(self.poll_s)
        except BaseException:
            self.stop()
            raise
        self.startup_s = round(time.monotonic() - started, 1)
        return self

    def stop(self) -> None:
        if self.proc is None:
            return
        tree = [self.proc.pid, *_descendants(self.proc.pid)]
        for sig in (signal.SIGTERM, signal.SIGKILL):
            for pid in tree:
                try:
                    os.kill(pid, sig)
                except ProcessLookupError:
                    pass
            try:
                self.proc.wait(timeout=30)
            except subprocess.TimeoutExpired:
                continue
            if sig == signal.SIGTERM and not any(_alive(p) for p in tree[1:]):
                break
        self.log.close()

    def __exit__(self, *exc) -> None:
        self.stop()


def _descendants(pid: int) -> list[int]:
    """Every process /proc links under ``pid`` now (vLLM's engine cores and workers fork their own groups)."""
    kids: dict[int, list[int]] = {}
    for d in Path("/proc").iterdir():
        if d.name.isdigit():
            try:
                ppid = int((d / "stat").read_text().rsplit(")", 1)[1].split()[1])
            except (OSError, IndexError, ValueError):
                continue
            kids.setdefault(ppid, []).append(int(d.name))
    out, todo = [], [pid]
    while todo:
        for c in kids.get(todo.pop(), []):
            out.append(c)
            todo.append(c)
    return out


def _alive(pid: int) -> bool:
    try:
        return Path(f"/proc/{pid}/stat").read_text().rsplit(")", 1)[1].split()[0] != "Z"
    except (OSError, IndexError):
        return False


def spec_eval(spec: Mapping[str, Any], base: str, executor: str) -> str:
    """The spec eval ``--eval base`` names on ``executor``, refused unless spec.json's entry ran on that executor."""
    name = _evalspec().eval_name(base, executor)
    ev = (spec.get("evals") or {}).get(name)
    if ev is None:
        raise EvalCommandError(f"spec.json has no {name} eval (the {base} eval on the {executor} executor)")
    if ev.get("executor", "code") != executor:
        raise EvalCommandError(f"spec.json's {name} eval runs on the {ev.get('executor', 'code')} executor, not {executor}")
    return name


def run_tag(name: str, sampling_seed: int, block: int | None = None) -> str:
    return f"{name}{'' if block is None else f'_b{block}'}__ss{sampling_seed}"


def eval_argv(spec: Mapping[str, Any], name: str, *, base_url: str, sampling_seed: int, serving: Path, out: Path,
              block: int | None = None) -> list[str]:  # fmt: skip
    """The spec's argv for eval ``name``, at one sampling seed, written under ``out`` as ``run_tag``. With ``block``,
    the items are drawn at that eval seed block instead of the spec's (``--seed``); nothing else changes."""
    argv = list(spec["evals"][name]["argv"])
    tag = argv.index("--tag")
    argv[tag + 1] = run_tag(name, sampling_seed, block)
    if block is not None:
        argv[argv.index("--seed") + 1] = str(block)
    return ["--base_url", base_url, *argv, "--engine", "lite", "--sampling_seed", str(sampling_seed),
            "--serving", f"@{serving}", "--out", str(out)]  # fmt: skip


CODEMODE_HOST = HALO_ENV / "codemode_host"


def vendored_packages(host: Path = CODEMODE_HOST) -> dict[str, str]:
    """``{package: version}`` that ``package-lock.json`` pins, each checked against the vendored copy's package.json.
    Raises :class:`EvalCommandError` naming every package that is missing or at another version."""
    lock = json.loads((host / "package-lock.json").read_text())
    want = {k.removeprefix("node_modules/"): v["version"] for k, v in lock["packages"].items() if k.startswith("node_modules/")}
    bad = []
    for name, version in sorted(want.items()):
        pj = host / "node_modules" / name / "package.json"
        got = json.loads(pj.read_text()).get("version") if pj.is_file() else None
        if got != version:
            bad.append(f"{name} {version} ({'missing' if got is None else 'vendored ' + got})")
    if bad:
        raise EvalCommandError(f"{host / 'node_modules'} is not the vendored set: {', '.join(bad)}. It ships in the commit; "
                               "nothing here installs it")  # fmt: skip
    return want


def setup_node() -> dict[str, str]:
    """HALO_NODE for codemode: a Node 22.19+ (``AGENTRUN_NODE``, PATH, the cache, else the pinned download, the one
    network fetch). pi-codemode is vendored (:func:`vendored_packages` checks it); npm is never run."""
    from agentrun_bridge._node import find_node

    vendored_packages()
    node = find_node(download=True)
    return {"HALO_NODE": node, "AGENTRUN_NODE": node}


def _evalspec():
    spec = importlib.util.spec_from_file_location("evalspec", EVALSPEC)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


HEADLINE_KINDS = ("judged", "plumbing")


def headline(cells: Mapping[str, Mapping[str, Any]]) -> tuple[int, int]:
    """The headline unseen-pass (Miguel's ruling, HEADLINE-1, 12-02): each world counted once, the sum of exactly the
    ``all|<split>|judged`` and ``all|<split>|plumbing`` cells of each split the eval runs (two cells for the held-out
    eval). The ``unambiguous`` and ``|writes`` cells re-count those worlds and stay printed cells only; a missing cell
    counts 0. The ambiguity slice is in no cell (evalspec.cells), so it stays report-only."""
    keep = [c for key, c in cells.items() if (parts := key.split("|"))[0] == "all" and len(parts) == 3 and parts[2] in HEADLINE_KINDS]
    return sum(c["unseen"] for c in keep), sum(c["unseen_n"] for c in keep)


def score(spec: Mapping[str, Any], name: str, stems: Sequence[Path], *, evalspec: Any = None) -> dict[str, Any]:
    """Each eval checked against spec.json, its cells, and the headline (:func:`headline`): unseen-pass over judged and
    plumbing items, each world once."""
    from halo_env import backends

    es = evalspec or _evalspec()
    worlds = backends.load_worlds("halo_worlds")
    runs = []
    for stem in stems:
        ok, line, (_meta, eps, traj) = es.check_eval(spec, name, str(stem), worlds)
        cells = es.cells(eps, traj, worlds) if ok else {}
        unseen, unseen_n = headline(cells)
        runs.append({"stem": Path(stem).name, "ok": ok, "check": line, "cells": cells, "unseen": unseen, "unseen_n": unseen_n})
    return {"eval": name, "runs": runs, "ok": all(r["ok"] for r in runs)}


def check_fresh(spec: Mapping[str, Any], block: int, stem: Path, worlds: Any, es: Any, name: str = "heldout_wf",
                extra_meta: Sequence[str] = ()) -> tuple[bool, str, tuple]:
    """``check_eval`` for the held-out eval drawn at a fresh block: its items are in no spec, so instead of the items
    sha it checks that every item is a held-out family's, that every prompt and unseen seed is in ``block``, and that
    each family has the spec's item count. The meta (all but ``FRESH_META``), system prompt and serving facts must
    match the held-out eval's (``name``: ``heldout_wf``, or ``heldout`` for code mode), with no errored or invalid
    episode. ``extra_meta``: meta keys the run may add beyond the held-out eval's (check_final: ``final_number_set``).
    """
    from halo_env import dataset

    meta, _argv, eps, traj = es.load(str(stem))
    want = spec["evals"][name]
    fixed = want["meta_fixed"]
    diffs = sorted(k for k in set(meta) | set(fixed) if k not in (*es.VARIABLE_META, *es.SERVING_META, *FRESH_META, *extra_meta)
                   and meta.get(k) != fixed.get(k))  # fmt: skip
    if meta.get("seed") != block:
        diffs.append(f"seed {meta.get('seed')}, not {block}")
    serving_ok, serving_line = es.serving_check(spec, name, str(stem), meta)
    errored = sum(1 for r in eps.values() if r.get("solved") is None) + sum(1 for e in traj.values() if "record" not in e)
    invalid = sum(1 for r in eps.values() if r.get("invalid"))
    problems = []
    # A crashed episode can have an empty trace. Refuse it before any code indexes messages.
    missing = len(eps.keys() - traj.keys())
    for trace in traj.values():
        messages = trace.get("messages")
        if not (isinstance(messages, list) and messages and isinstance(messages[0], dict)
                and isinstance(messages[0].get("content"), str)):
            missing += 1
    if missing:
        problems.append(f"missing system message for {missing} item(s)")
    items = es.stored_items(eps, traj, worlds) if not errored and not missing else []
    held = {f.id for f in worlds.families("heldout_family")}
    other = sorted({i["family_id"] for i in items if i["family_id"] not in held or i["split"] != "heldout_family"})
    if other:
        problems.append(f"not held-out: {', '.join(other)}")
    prompts, unseen = dataset._eval_block_ranges(block)
    outside = sorted(i["id"] for i in items if i["prompt_seed"] not in prompts or any(int(u) not in unseen for u in i["unseen_seeds"]))
    if outside:
        problems.append(f"{len(outside)} item(s) with a seed outside block {block}: {', '.join(outside[:3])}")
    main = collections.Counter(i["family_id"] for i in items if not i["slice"])
    if items and (set(main) != held or set(main.values()) != {fixed["n_per_family"]} or len(items) != len(want["items"])):
        problems.append(f"item counts differ: {len(items)} items, want {len(want['items'])} ({fixed['n_per_family']} per family)")
    system_ok = not missing and all(hashlib.sha256(e["messages"][0]["content"].encode()).hexdigest() == want["system_prompt_sha256"]
                    for e in traj.values())  # fmt: skip
    line = (f"{name} block {block} {Path(stem).name}: model {meta.get('model')}, sampling_seed {meta.get('sampling_seed')}; "
            f"meta {'matches' if not diffs else 'DIFFERS: ' + ', '.join(diffs)}; items "
            f"{'held-out, in block ' + str(block) if not problems else 'REFUSED: ' + '; '.join(problems)}; system prompt "
            f"{'matches' if system_ok else 'DIFFERS'}; errored {errored}, invalid {invalid}; {serving_line}")  # fmt: skip
    ok = not diffs and not problems and system_ok and not errored and not invalid and serving_ok
    return ok, line, (meta, eps, traj)


def score_fresh(spec: Mapping[str, Any], block: int, stems: Sequence[Path], *, evalspec: Any = None,
                name: str = "heldout_wf") -> dict[str, Any]:  # fmt: skip
    """:func:`score` for a fresh block. Its cells are read with the same rule and compared with nothing: the base's
    cells come from scoring the base at the same block, the same way."""
    from halo_env import backends

    es = evalspec or _evalspec()
    worlds = backends.load_worlds("halo_worlds")
    runs = []
    for stem in stems:
        ok, line, (_meta, eps, traj) = check_fresh(spec, block, stem, worlds, es, name)
        cells = es.cells(eps, traj, worlds) if ok else {}
        unseen, unseen_n = headline(cells)
        runs.append({"stem": Path(stem).name, "ok": ok, "check": line, "cells": cells, "unseen": unseen, "unseen_n": unseen_n})
    return {"eval": name, "block": block, "runs": runs, "ok": all(r["ok"] for r in runs)}


# The final-number set (cards/eval-q3b/README.md "The final-number set"): eval seed blocks 900-999, held back. The one
# way to run it is ``python -m halo_env.eval <the held-out eval's spec argv> --seed 9xx --final_number_set`` (lite
# engine), which opens the set for that run only and writes ``final_number_set: true`` in the meta. This command never
# runs it. check_final/score_final read such a run's files with the fresh-block rule, inside the guard (the seed ranges
# and the worlds' sample() refuse the set outside it).
FINAL_BLOCKS = range(900, 1000)
FINAL_META = ("final_number_set",)


def check_final(spec: Mapping[str, Any], block: int, stem: Path, worlds: Any, es: Any,
                name: str = "heldout_wf") -> tuple[bool, str, tuple]:  # fmt: skip
    """:func:`check_fresh` for a final-number run at ``block`` (900-999), read inside
    ``backends.final_number_set()``: refused unless the block is one of FINAL_BLOCKS and the meta says
    ``final_number_set: true``."""
    from halo_env import backends

    if block not in FINAL_BLOCKS:
        return False, f"{name} block {block} {Path(stem).name}: REFUSED: not a final-number block ({FINAL_BLOCKS.start}-{FINAL_BLOCKS.stop - 1})", ({}, {}, {})
    with backends.final_number_set():
        ok, line, data = check_fresh(spec, block, stem, worlds, es, name, extra_meta=FINAL_META)
    if data[0].get("final_number_set") is not True:
        return False, f"{line}; REFUSED: the meta does not say final_number_set: true", data
    return ok, line, data


def score_final(spec: Mapping[str, Any], block: int, stems: Sequence[Path], *, evalspec: Any = None,
                name: str = "heldout_wf") -> dict[str, Any]:  # fmt: skip
    """:func:`score_fresh` for a final-number run (:func:`check_final`): the same cells and headline, each world once,
    read inside the guard. Compared with nothing: the base's cells come from the base's own run at the same block."""
    from halo_env import backends

    es = evalspec or _evalspec()
    worlds = backends.load_worlds("halo_worlds")
    runs = []
    for stem in stems:
        ok, line, (_meta, eps, traj) = check_final(spec, block, stem, worlds, es, name)
        with backends.final_number_set():
            cells = es.cells(eps, traj, worlds) if ok else {}
        unseen, unseen_n = headline(cells)
        runs.append({"stem": Path(stem).name, "ok": ok, "check": line, "cells": cells, "unseen": unseen, "unseen_n": unseen_n})
    return {"eval": name, "block": block, "final_number_set": True, "runs": runs, "ok": all(r["ok"] for r in runs)}


def parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    p.add_argument("--weights", required=True, help="hub id[@revision] or a merged checkpoint directory")
    p.add_argument("--eval", default=HEADLINE_EVAL, choices=("heldout", "dev", "curated"))
    p.add_argument("--executor", default=HEADLINE_EXECUTOR, choices=EXECUTORS,
                   help="workflow: the script compiled and run on the AgentRun interpreter (the submitted eval); "
                        "code: the code-mode comparison arm, run as is in QuickJS")  # fmt: skip
    seeds = p.add_mutually_exclusive_group()
    seeds.add_argument("--sampling_seeds", type=int, nargs="+", default=[0, 1, 2])
    seeds.add_argument("--seed", type=int, default=None,
                       help="one sampling seed: the organisers' per-seed run (--seed 0, --seed 1, --seed 2 make the three)")
    p.add_argument("--fresh_block", type=int, default=None,
                   help=f"draw the held-out items at this eval seed block ({FRESH_BLOCKS.start}-{FRESH_BLOCKS.stop - 1}) "
                        "instead of the published ones; score the base at the same block to compare")  # fmt: skip
    p.add_argument("--spend_block", type=int, default=None,
                   help="run the one approved check on a spent block (SPENT_BLOCKS); it must equal --fresh_block")  # fmt: skip
    p.add_argument("--base_url", default=None, help="score a server already up instead of starting one")
    p.add_argument("--port", type=int, default=8000)
    p.add_argument("--gpu_memory", type=float, default=0.90)
    p.add_argument("--startup_timeout_s", type=float, default=2700.0, help="a first start downloads ~55 GB")
    p.add_argument("--out", default=str(ROOT / "results" / "eval_command"))
    a = p.parse_args(argv)
    if a.seed is not None:
        a.sampling_seeds = [a.seed]
    if any(c in a.weights for c in "<> \t\n") or "missing" in a.weights.lower():
        p.error(f"--weights {a.weights!r} is a placeholder, not a hub id org/name[@revision] or a directory")
    if a.fresh_block is not None and a.eval != "heldout":
        p.error("--fresh_block draws the held-out eval only")
    if a.fresh_block is not None and a.fresh_block not in FRESH_BLOCKS:
        p.error(f"--fresh_block {a.fresh_block}: a fresh block is {FRESH_BLOCKS.start}-{FRESH_BLOCKS.stop - 1}")
    spent = SPENT_BLOCKS.get(a.fresh_block)
    if a.spend_block is not None and (spent is None or a.spend_block != a.fresh_block):
        p.error(f"--spend_block {a.spend_block}: names a spent block (SPENT_BLOCKS) and equals --fresh_block")
    if spent is not None:
        if spent["run"] is not None:
            p.error(f"--fresh_block {a.fresh_block} is spent ({spent['purpose']}; {spent['run']}); use another block")
        if a.spend_block is None:
            p.error(f"--fresh_block {a.fresh_block} is reserved for {spent['purpose']}; use another block")
        if a.executor != HEADLINE_EXECUTOR:
            p.error(f"--spend_block {a.spend_block}: the check runs the {HEADLINE_EXECUTOR} executor")
    return a


def main(argv: Sequence[str] | None = None, *, run: Callable[..., Any] = subprocess.run,
         server_cls: type = Server, evalspec: Any = None, download: Any = None) -> int:  # fmt: skip
    args = parse_args(argv)
    spec = load_spec()
    if args.spend_block is not None and args.weights.partition("@")[0] != spec["baseline_model"]:
        raise EvalCommandError(f"--spend_block {args.spend_block}: the check scores the stock weights {spec['baseline_model']}")
    name = spec_eval(spec, args.eval, args.executor)
    out = Path(args.out).resolve()
    out.mkdir(parents=True, exist_ok=True)
    template = chat_template(spec, halo_root())
    source, weights_id = resolve_weights(args.weights, download=download)
    env = {**os.environ, **setup_node(), "PYTHONPATH": os.pathsep.join(str(ROOT / p) for p in ("halo_env", "worlds", "bridge"))}
    serve = server_argv(spec, str(source), template, port=args.port, gpu_memory=args.gpu_memory)

    def evaluate(base_url: str, get: Callable[[str], Any]) -> dict[str, Any]:
        root = base_url[: -len("/v1")] if base_url.endswith("/v1") else base_url
        version = (get(f"{root}/version") or {}).get("version")
        facts = serving_facts(spec, serve, weights_id, source, version, template)
        facts_path = out / "serving.json"
        facts_path.write_text(json.dumps(facts, indent=1) + "\n")
        stems = []
        for seed in args.sampling_seeds:
            cmd = [sys.executable, "-m", "halo_env.eval", *eval_argv(spec, name, base_url=base_url, sampling_seed=seed,
                                                                     serving=facts_path, out=out, block=args.fresh_block)]  # fmt: skip
            run(cmd, cwd=ROOT, env=env, check=True)
            stems.append(out / run_tag(name, seed, args.fresh_block))
        if args.fresh_block is not None:
            return score_fresh(spec, args.fresh_block, stems, evalspec=evalspec, name=name)
        return score(spec, name, stems, evalspec=evalspec)

    if args.base_url:
        result = evaluate(args.base_url.rstrip("/"), _get_json)
    else:
        with server_cls(serve, out / "vllm.log", port=args.port, startup_timeout_s=args.startup_timeout_s) as server:
            result = evaluate(f"{server.root_url}/v1", server.get)
    result = {"weights": weights_id, "executor": args.executor, "sampling_seeds": args.sampling_seeds, **result}
    (out / "score.json").write_text(json.dumps(result, indent=1) + "\n")
    for r in result["runs"]:
        print(r["check"])
        for key, c in sorted(r["cells"].items()):
            print(f"  {key:42s} unseen {c['unseen']}/{c['unseen_n']}  solved {c['solved']}/{c['items']}")
        print(f"  unseen-pass {r['unseen']}/{r['unseen_n']}")
    print(json.dumps({"eval": result["eval"], "executor": args.executor, **({"block": result["block"]} if "block" in result else {}),
                      "weights": weights_id,
                      "ok": result["ok"], "unseen_pass": [[r["unseen"], r["unseen_n"]] for r in result["runs"]]}))  # fmt: skip
    return 0 if result["ok"] else 1
