#!/usr/bin/env python3
"""Run one stage of the Qwen3.8-27B retrain recipe inside Halo's `training` container (docker-compose.vllm.yml), from
the checkout root (/workspace). recipe/README.md gives the host command for each stage.

    python3 recipe/run_stage.py data                      # build the GRPO set, unpack the SFT rows, check both against inputs.json
    python3 recipe/run_stage.py sft                       # rung 1: LoRA SFT, recipe/qwen3.8-27b/sft.yaml
    python3 recipe/run_stage.py merge [--of SOURCE]       # merge a stage's last adapter (MERGES), gate it (identity, weights), record logits and fold
    python3 recipe/run_stage.py env_grpo [--init base] [--card CARD]  # env GRPO from the merge (default) or the base
    python3 recipe/run_stage.py self_replay               # verify only: the base answers the replay prompts again, compared with REPLAY-280
    python3 recipe/run_stage.py judge_sft                 # rung 3: LoRA SFT on the shipped judge rows and replay rows, from the base
    python3 recipe/run_stage.py r4_sft                    # rung 4 (CW): LoRA SFT on the shipped r4 dose rows, from the base
    python3 recipe/run_stage.py order NAME                # print an order's host commands (ORDERS), servers included
    ... [--set key=value ...]                             # sft, env_grpo, judge_sft, r4_sft: a Halo field override on the committed config
    ... [--dry-run]                                       # print the commands and stop
    ... [--gap-dump]                                      # env_grpo only: wrap the trainer in modal_launch/gap_dump.py
    ... [--config recipe/qwen3.8-27b/<name>.yaml]         # env_grpo only: another committed config (default env_grpo.yaml)

An order is the sequence of stages a recipe runs, with the server each one needs. ORDERS holds five: ``cw`` (the CW
rebuild from the stock base: r4_sft.yaml, its update-18 adapter, its merge), ``judge`` (the
judge SFT from the base on the shipped replay and judge rows, its merge), ``replay-check`` (the verify-only replay),
``grpo-judge`` (env GRPO from the base with its fields from a card, its merge, then the judge stages with that merge as
the parent; it refuses at its replay, REFUSED_ORDERS), and ``sft-grpo`` (rung-1 SFT, its merge, env GRPO from that
merge). recipe/README.md lists the runnable orders as `order` prints them.

Nothing a stage samples on the box is trained on. The judge SFT's replay rows are REPLAY-280, shipped under recipe/
and pinned with their generation record (inputs.json replay_rows): vLLM's sampling isn't byte-reproducible, so rows
sampled again would never rebuild the pinned training file (judge_sft_data).

Every stage but `data` and `self_replay` first applies recipe/runtime_patch.py (idempotent), except the BA4 stages
(dose3_sft, brier_fit and their merges), which install nothing and run recipe/gated_backward_check.py instead. Each stage checks the
inputs it reads against recipe/qwen3.8-27b/inputs.json and stops with the reason on any mismatch; an input pinned with
no sha256 yet (the judge rows, the replay prompts) stops the stage that reads it. Standard library, plus PyYAML from
the image for env_grpo and the env GRPO merge.
"""

from __future__ import annotations

import argparse
import gzip
import hashlib
import json
import os
import re
import shlex
import shutil
import subprocess
import sys
import time
import urllib.request
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import judge_rows  # noqa: E402  (recipe/judge_rows.py: the judge_sft row schema, the replay row builder, combine)
import ba4  # noqa: E402  (recipe/ba4.py, PROPOSED: the BA4 rebuild's pins and zero-GPU verifier)
import valid_jev3 as vj3  # noqa: E402  (recipe/valid_jev3.py: VALID-JEV-3's pins and zero-GPU verifier)
import rft1  # noqa: E402  (recipe/rft1.py: RFT-1's pins and zero-GPU verifier; VALID-JEV-3's stages, its own rows)
import soup2  # noqa: E402  (recipe/soup2.py: SOUP-2, RFT-1's fit at five seeds and their uniform soup)

ROOT = Path(__file__).resolve().parents[1]
RECIPE = ROOT / "recipe" / "qwen3.8-27b"
ENV_GRPO_CONFIG = "recipe/qwen3.8-27b/env_grpo.yaml"  # the recipe's rung 2; --config names a sibling (a comparison arm)
JUDGE_SFT_CONFIG = "recipe/qwen3.8-27b/judge_sft.yaml"
DOSE3_SFT_CONFIG = ba4.DOSE3_CONFIG  # PROPOSED (BA4 rebuild): SFT-DOSE3 from the stock base, make_configs' dose3_sft
BRIER_FIT = "modal_launch/brier_local.py"  # PROPOSED: the BA4 Brier fit on DOSE3's local merge, no Modal
INPUTS = json.loads((RECIPE / "inputs.json").read_text())
MODEL = INPUTS["model"]
SFT_TEMPLATE, SERVED_TEMPLATE = list(INPUTS["templates"])
SERVE_KWARGS = judge_rows.SERVE_KWARGS  # the student's served-template kwargs (bake_train STUDENTS)
REPLAY_CHECK_ROWS = "checkpoints/qwen3.8-27b/replay-check/messages.jsonl"  # self_replay writes it; nothing trains on it
REPLAY_ROWS = REPLAY_CHECK_ROWS  # the old name of self_replay's output, still read by modal_launch/test_rung3_launch.py
# judge_sft writes it (judge_rows.combine: the replay rows, then the judge rows) and judge_sft.yaml trains on it.
JUDGE_SFT_ROWS = "checkpoints/qwen3.8-27b/judge-sft-data/messages.jsonl"
RUN_RECORD = "recipe_run.json"  # env_grpo writes it in its output_dir: the config, card and max_steps the run used
CARD = "$GRPO_CARD"  # the grpo-judge order's card, a path the host exports (recipe/README.md)
# A card's fields: the env GRPO settings the grpo-judge order takes from it rather than from env_grpo.yaml (which holds
# chain A's smoke values). Each is required; the recipe's own paths are never a card's.
CARD_REQUIRED = ("max_steps", "learning_rate", "lr_scheduler_type", "warmup_steps", "save_steps")
CARD_REFUSED = ("model_name_or_path", "model_name", "model_revision", "output_dir", "dataset", "chat_template")
# The judge stages' parent: the hub model, the env GRPO merge, or CW (lead 12-03): rung 4's merged checkpoint, which no
# stage of this recipe builds; it is placed at the scratch volume's qwen3.8-27b/merged-cw and used only when its files
# digest to CW_WEIGHTS's sha256 (parent_digest_problems; the Modal launcher pins the same string, bake_train
# PARENT_PINS["cw"]).
PARENTS = {"base": None, "grpo": "merged-grpo", "cw": "merged-cw", "dose3": "merged-dose3", "vj3_s1": "merged-vj3-s1",
           "rft1_s1": "merged-rft1-s1"}
VJ3_FIT_CONFIG = vj3.FIT_CONFIG  # the JEV-3c fit's rows pin, loss weights and training settings (brier_local --fit-config)
# The two-stage arms that share VALID-JEV-3's stages (stage 1 SFT, the JEV-3c fit): stage-name prefix -> pins module.
ARMS = {"vj3": vj3, "rft1": rft1, "soup2": rft1}  # SOUP-2's fits are RFT-1's fit at other seeds
SOUP2_FITS = tuple(f"soup2_fit_s{s}" for s in soup2.SEEDS)
SOUP2_OUT = "merged-soup2"
CW_WEIGHTS = ("bake/20261203-025104-rung4-dose-Qwen3.8-27B/merged-sft-s18"
              "@sha256:697d2e41a9cb088f07fa1f90e6f70de5d5c8440ee8d1a0ef796bb947addff759")
PARENT_DIGESTS = {"cw": CW_WEIGHTS.rsplit("@sha256:", 1)[1]}
# The from-base CW rebuild (the ``cw`` order): r4_sft.yaml from the stock base at the pinned revision (CW's sft_config is
# that file but for its paths), the update-18 adapter, merged onto the hub base into its own slot, never merged-cw. What
# CW's records hold, which the merge reports a rebuild against and never gates on: a bf16 FSDP retrain is not expected
# to reproduce CW's bytes, and what a non-identical rebuild must meet is the decision owner's call
# (results/bakeoff/Qwen-Qwen3.8-27B/rung4-dose/sft_r4__20261203-025104-rung4-dose-Qwen3.8-27B.json: checkpoints,
# final_step, sft_loss_by_step, the adapter's sha256; the rung4-child merge record: the merged files' digest).
R4_SFT_CONFIG = "recipe/qwen3.8-27b/r4_sft.yaml"
CW_FILES = "cw-merged-files.json"  # in RECIPE: CW's merged files by sha256, from the merge record; they digest to CW's pin
CW_RECORD = {
    "checkpoints": [10, 18], "final_step": 18,
    "adapter_sha256": "75c01616612346d7180aef4422aa2bf521448a463052d3daf7c9bdeb7086aa43",
    "digest": PARENT_DIGESTS["cw"],
    "loss_by_step": [0.2337, 0.2597, 0.3114, 0.2764, 0.1844, 0.129, 0.2288, 0.2438, 0.08772, 0.1637, 0.1489, 0.1894,
                     0.1673, 0.2229, 0.1713, 0.1866, 0.2257, 0.2491],
}
# Why the GRPO parent's judge stages refuse (lead, 12-02: keep the order, refuse with the reason).
GRPO_REFUSED = ("the grpo-judge order is not runnable: its replay rows would be sampled from the GRPO merge on this box, "
                "and vLLM's sampling isn't byte-reproducible, so there is no pinned static replay set for them (only the "
                "base's REPLAY-280 ships, inputs.json replay_rows)")
# What each merge folds, onto what, and where it writes (under the scratch volume's qwen3.8-27b/). ``base`` "hub" is the
# pinned hub snapshot; anything else is an earlier merge on the scratch volume, which the adapter must have trained on.
MERGES = {
    "sft": {"adapters": "sft", "base": "hub", "adapter": "adapter", "out": "merged"},
    "env_grpo": {"adapters": "env-grpo", "base": "hub", "adapter": "adapter-grpo", "out": "merged-grpo"},
    "judge_sft": {"adapters": "judge-sft", "base": "hub", "adapter": "adapter-judge", "out": "merged-judge"},
    "r4_sft": {"adapters": "r4-sft", "base": "hub", "adapter": "adapter-r4", "out": "merged-cw-rebuild", "rows": "r4_dose_data"},
    # PROPOSED (BA4 rebuild): DOSE3's update-51 adapter onto the hub base; then the Brier fit's adapter onto THAT local
    # merge (``base`` "dose3" is the previous stage's output, never a volume path). Both probe with DOSE3's own rows.
    "dose3_sft": {"adapters": "dose3-sft", "base": "hub", "adapter": "adapter-dose3", "out": "merged-dose3", "rows": "dose3_data"},
    "brier_fit": {"adapters": "brier-ba4", "base": "dose3", "adapter": "adapter-ba4", "out": "merged-ba4", "rows": "dose3_data"},
    # VALID-JEV-3: stage 1's update-48 adapter onto the hub base; then the JEV-3c fit's adapter onto THAT local merge.
    # Both gates probe with stage 1's own rows (``rows_path``: a recipe/valid_jev3.py pin, not an inputs.json key).
    "vj3_sft": {"adapters": "vj3-sft", "base": "hub", "adapter": "adapter-vj3-s1", "out": "merged-vj3-s1",
                "rows_path": vj3.STAGE1_ROWS["path"]},
    "vj3_fit": {"adapters": "vj3-fit", "base": "vj3_s1", "adapter": "adapter-vj3", "out": "merged-vj3",
                "rows_path": vj3.STAGE1_ROWS["path"]},
    # RFT-1: the same two stages on RFT-1's rows (recipe/rft1.py)
    "rft1_sft": {"adapters": "rft1-sft", "base": "hub", "adapter": "adapter-rft1-s1", "out": "merged-rft1-s1",
                 "rows_path": rft1.STAGE1_ROWS["path"]},
    "rft1_fit": {"adapters": "rft1-fit", "base": "rft1_s1", "adapter": "adapter-rft1", "out": "merged-rft1",
                 "rows_path": rft1.STAGE1_ROWS["path"]},
    # SOUP-2: RFT-1's fit at seeds 42..46, each folded onto RFT-1's stage-1 merge (the soup stage averages the five)
    **{f"soup2_fit_s{s}": {"adapters": f"soup2-fit-s{s}", "base": "rft1_s1", "adapter": f"adapter-soup2-s{s}",
                           "out": f"merged-soup2-s{s}", "rows_path": rft1.STAGE1_ROWS["path"]} for s in soup2.SEEDS},
}  # judge_sft's base is the --parent: the hub (base) or merged-grpo (grpo). ``rows``: the inputs.json rows the gates
#    probe with (default sft_rows); the CW rebuild's are the rows it trained on.

# The recipe's stage orders: (stage, its arguments, the model the vLLM server must serve during it). The server is
# "base" (the hub id at the pinned revision), a merge's directory name under the scratch volume, or None (no server).
ORDERS = {
    # the CW rebuild from the stock base: r4_sft.yaml, then its update-18 adapter merged onto the hub base
    "cw": (("r4_sft", (), None), ("merge", ("--of", "r4_sft"), None)),
    # PROPOSED: BRIER-ANCHOR-4 from the stock base: DOSE3's SFT, its merge, the Brier fit on that merge, its merge
    "ba4": (("dose3_sft", (), None), ("merge", ("--of", "dose3_sft"), None),
            ("brier_fit", (), None), ("merge", ("--of", "brier_fit"), None)),
    # the judge SFT from the base on the shipped rows, its merge onto the base
    "judge": (("judge_sft", (), None), ("merge", ("--of", "judge_sft"), None)),
    # verify only: the base answers the replay prompts again; reported beside REPLAY-280's record, never trained on
    "replay-check": (("self_replay", (), "base"),),
    # env GRPO from the base (its fields from a card), its merge, then the judge order with that merge as the parent
    "grpo-judge": (("data", (), None), ("env_grpo", ("--init", "base", "--card", CARD), "base"),
                   ("merge", ("--of", "env_grpo"), None), ("self_replay", ("--parent", "grpo"), "merged-grpo"),
                   ("judge_sft", ("--parent", "grpo"), None), ("merge", ("--of", "judge_sft", "--parent", "grpo"), None)),
    # rung-1 SFT, its merge, env GRPO from the merge
    "sft-grpo": (("data", (), None), ("sft", (), None), ("merge", (), None), ("env_grpo", (), "merged")),
    # VALID-JEV-3 from the stock base: stage 1 (DOSE3 v3.2, last assistant only), its merge, the JEV-3c fit, its merge
    "valid-jev3": (("vj3_sft", (), None), ("merge", ("--of", "vj3_sft"), None),
                   ("vj3_fit", (), None), ("merge", ("--of", "vj3_fit"), None)),
    # RFT-1 from the stock base: stage 1 (RFT-1's rows, last assistant only), its merge, the JEV-3c fit, its merge
    "rft1": (("rft1_sft", (), None), ("merge", ("--of", "rft1_sft"), None),
             ("rft1_fit", (), None), ("merge", ("--of", "rft1_fit"), None)),
    # SOUP-2: RFT-1's stage 1 and its merge, RFT-1's fit at seeds 42..46 with each fold, then the uniform soup (CPU)
    "soup2": (("rft1_sft", (), None), ("merge", ("--of", "rft1_sft"), None),
              *[x for f in (f"soup2_fit_s{s}" for s in soup2.SEEDS) for x in ((f, (), None), ("merge", ("--of", f), None))],
              ("soup2_merge", (), None)),
}
STAGES = ("data", "sft", "merge", "env_grpo", "self_replay", "judge_sft", "r4_sft", "dose3_sft", "brier_fit", "vj3_sft",
          "vj3_fit", "rft1_sft", "rft1_fit", *(f"soup2_fit_s{s}" for s in soup2.SEEDS), "soup2_merge")
REFUSED_ORDERS = {"grpo-judge": GRPO_REFUSED}
# Why the CW parent's replay-reading stages refuse: which replay rows a CW judge SFT trains on is the lead's design call
# (12-03, after REFQ-CW), not made yet. The merge of a CW-trained judge adapter onto CW does not read them and runs.
CW_REFUSED = ("the CW parent's judge stages are not runnable yet: the replay rows a judge SFT from CW trains on are "
              "not decided (the lead's design call, 12-03)")
DOSE3_REFUSED = "the DOSE3 parent's judge stages are not defined: DOSE3 is the BA4 rebuild's parent for the Brier fit only"
PARENT_REFUSED = {"grpo": GRPO_REFUSED, "cw": CW_REFUSED, "dose3": DOSE3_REFUSED}


class StageError(SystemExit):
    def __init__(self, msg: str) -> None:
        super().__init__(f"run_stage: FAIL: {msg}")


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def scratch_root() -> str:
    """The host scratch volume as this process sees it. On the host that is HALO_SCRATCH. Inside the stock training
    container it is HALO_DATA_ROOT: docker-compose.vllm.yml mounts HALO_SCRATCH at the same path and sets
    HALO_DATA_ROOT=${HALO_SCRATCH} (and TMPDIR under it), but doesn't pass HALO_SCRATCH itself."""
    value = os.environ.get("HALO_SCRATCH") or os.environ.get("HALO_DATA_ROOT")
    if not value:
        raise StageError("neither HALO_SCRATCH nor HALO_DATA_ROOT is set: run the stage through "
                         "`docker compose -f docker-compose.vllm.yml run training`, which sets HALO_DATA_ROOT from "
                         "HALO_SCRATCH (recipe/README.md)")
    return value


def scratch() -> Path:
    return Path(scratch_root()) / "qwen3.8-27b"


# --- checks ------------------------------------------------------------------------------------------------------------

def check_code(roots: list[Path]) -> list[str]:
    """Templates, the AgentRun host and the runtime lock against inputs.json; returns the problems."""
    def find(rel: str) -> Path | None:
        return next((r / rel for r in roots if (r / rel).is_file()), None)

    bad = []
    named = {**INPUTS["templates"], INPUTS["agentrun"]["host"]: INPUTS["agentrun"]["host_sha256"],
             INPUTS["runtime_patch"]["lock"]: INPUTS["runtime_patch"]["lock_sha256"]}
    for rel, want in named.items():
        path = find(rel)
        if path is None:
            bad.append(f"{rel}: missing")
        elif sha256(path) != want:
            bad.append(f"{rel}: sha256 {sha256(path)}, inputs.json pins {want}")
    return bad


def unpack_rows(root: Path) -> None:
    """The tree ships the SFT rows gzipped (``sft_rows.packed``; a file over 10 MB can't be committed): write them to
    ``sft_rows.path`` when that file is absent. The pin is on the unpacked bytes, which check_data reads next."""
    rows, packed = root / INPUTS["sft_rows"]["path"], root / INPUTS["sft_rows"]["packed"]
    if rows.exists() or not packed.is_file():
        return
    tmp = rows.with_name(rows.name + ".unpacking")
    with gzip.open(packed, "rb") as src, tmp.open("wb") as dst:
        shutil.copyfileobj(src, dst, 1 << 20)
    tmp.replace(rows)


def check_data(root: Path, which: tuple[str, ...] = ("sft_rows", "grpo_data")) -> list[str]:
    bad = []
    if "sft_rows" in which:
        unpack_rows(root)
        rows = root / INPUTS["sft_rows"]["path"]
        if not rows.is_file():
            bad.append(f"{INPUTS['sft_rows']['path']}: missing")
        elif sha256(rows) != INPUTS["sft_rows"]["sha256"]:
            bad.append(f"{INPUTS['sft_rows']['path']}: sha256 {sha256(rows)}, inputs.json pins {INPUTS['sft_rows']['sha256']}")
    if "grpo_data" in which:
        ds = root / INPUTS["grpo_data"]["path"]
        want = INPUTS["grpo_data"]["files_sha256"]
        got = {str(f.relative_to(ds)): sha256(f) for f in sorted(ds.rglob("*")) if f.is_file()} if ds.is_dir() else {}
        if got != want:
            diff = sorted(k for k in set(got) | set(want) if got.get(k) != want.get(k))
            bad.append(f"{INPUTS['grpo_data']['path']}: differs from its card in {diff or 'everything (missing)'}")
    return bad


def count_rows(path: Path) -> int:
    """A JSONL file's rows: lines ended by "\\n" only. str.splitlines() also splits on U+2028 and other separators a
    JSON string may hold raw, and would count one row as two."""
    return sum(1 for line in path.read_text().split("\n") if line.strip())


def check_pinned(root: Path, name: str) -> list[str]:
    """An input inputs.json pins by path, sha256 and row count (the judge rows, the replay prompts). An entry with no
    sha256 isn't built yet, and the stage that reads it refuses."""
    entry = INPUTS.get(name) or {}
    if not entry.get("sha256"):
        return [f"inputs.json {name}: not pinned yet ({entry.get('note') or 'no sha256'})"]
    path = root / entry["path"]
    if not path.is_file():
        return [f"{entry['path']}: missing"]
    if sha256(path) != entry["sha256"]:
        return [f"{entry['path']}: sha256 {sha256(path)}, inputs.json pins {entry['sha256']}"]
    n = count_rows(path)
    if entry.get("rows") is not None and n != entry["rows"]:
        return [f"{entry['path']}: {n} rows, inputs.json pins {entry['rows']}"]
    return []


def r4_dose_problems(root: Path) -> list[str]:
    """The r4 dose rows by path, sha256 and row count, and the gate record and script rows that made them."""
    entry = INPUTS["r4_dose_data"]
    bad = check_pinned(root, "r4_dose_data")
    for key in ("record", "scripts"):
        path = root / entry[key]
        if not path.is_file():
            bad.append(f"{entry[key]}: missing")
        elif sha256(path) != entry[f"{key}_sha256"]:
            bad.append(f"{entry[key]}: sha256 {sha256(path)}, inputs.json pins {entry[key + '_sha256']}")
    return bad


def dose3_problems(root: Path) -> list[str]:
    """DOSE3's rows (path, sha256, row count) and the dose record that names them, by sha256; the Brier rows too."""
    entry, bad = INPUTS["dose3_data"], check_pinned(root, "dose3_data")
    path = root / entry["record"]
    if not path.is_file():
        bad.append(f"{entry['record']}: missing")
    elif sha256(path) != entry["record_sha256"]:
        bad.append(f"{entry['record']}: sha256 {sha256(path)}, inputs.json pins {entry['record_sha256']}")
    return bad


def brier_rows_problems(root: Path) -> list[str]:
    return check_pinned(root, "brier_rows")


def require(problems: list[str]) -> None:
    if problems:
        raise StageError("; ".join(problems))


# --- commands ----------------------------------------------------------------------------------------------------------

def stage_env() -> dict:
    """What every stage's processes get on top of the compose service's environment (bake_train's NCCL_ENV and trainer
    env; the compose file already sets NCCL_DEBUG, NCCL_IB_DISABLE, NCCL_NET and the trainer's CUDA_VISIBLE_DEVICES)."""
    path = os.pathsep.join(str(ROOT / d) for d in ("halo_env", "worlds", "bridge"))
    env = {"PYTHONPATH": os.pathsep.join(filter(None, [path, os.environ.get("PYTHONPATH")])), "HALO_ROOT": str(ROOT),
           "NCCL_P2P_LEVEL": "NVL", "OPENAI_API_KEY": "EMPTY", "DIST_NCCL_TIMEOUT_MINUTES": "60",
           # the allocator setting both original runs had: modal_launch/grpo_modal.py:75-76 at d981ec17 (DOSE3 bake) and
           # f75788d2 (BA4 fit), halo_modal.py:67-68 at d981ec17. CUDA_DEVICE_MAX_CONNECTIONS=1, set beside it there, is
           # already ENV in Halo's stock Dockerfile (2ffbfc1:Dockerfile:59), so the container has it without this dict.
           "PYTORCH_CUDA_ALLOC_CONF": "expandable_segments:True"}
    root = os.environ.get("HALO_SCRATCH") or os.environ.get("HALO_DATA_ROOT")
    if root:
        env["AGENTRUN_NODE_CACHE"] = str(Path(root) / "agentrun-node")
    return env


def ckpt(name: str) -> Path:
    """A stage's checkpoint directory in the checkout (each config's output_dir)."""
    return ROOT / "checkpoints" / "qwen3.8-27b" / name


def last_adapter(explicit: str = "", source: str = "sft") -> Path:
    """The adapter a merge folds: the one named, else the stage's last. An SFT stage saves one checkpoint per epoch and
    the last epoch's is taken; a run that wrote any other number is refused (a smoke with field overrides names its
    adapter). env GRPO's is checkpoint-<max_steps> of the run, read from the record env_grpo wrote; a run with no card
    is refused (the grpo-judge order takes its env GRPO fields from a card). r4_sft saves by steps: its run must have
    left exactly CW's checkpoints (updates 10 and 18), and update 18 is taken; any other set is refused."""
    if explicit:
        if not (Path(explicit) / "adapter_config.json").is_file():
            raise StageError(f"no adapter at {explicit}")
        return Path(explicit)
    out = ckpt(MERGES[source]["adapters"])
    if source == "env_grpo":
        rec_path = out / RUN_RECORD
        if not rec_path.is_file():
            raise StageError(f"no env GRPO run record at {rec_path}: run env_grpo first")
        rec = json.loads(rec_path.read_text())
        if not rec.get("card"):
            raise StageError("the env GRPO run had no --card: the grpo-judge order takes its env GRPO fields from a card")
        final = out / f"checkpoint-{rec['max_steps']}"
        if not (final / "adapter_config.json").is_file():
            raise StageError(f"no final env GRPO adapter at {final}")
        return final
    if source in ("brier_fit", "vj3_fit", "rft1_fit", *SOUP2_FITS):  # the fit saves one adapter, its final; the record beside it says it completed
        final = out / "adapter"
        if not (final / "adapter_config.json").is_file():
            raise StageError(f"no Brier adapter at {final}: run the {source} stage first")
        return final
    ckpts = sorted(out.glob("checkpoint-*"), key=lambda c: int(c.name.rsplit("-", 1)[1]))
    if source in ("vj3_sft", "rft1_sft"):  # saves every 10 updates and at the end (VALID-JEV-3: 10 20 30 40 48); the last is kept
        keep = ARMS[source.split("_")[0]].STAGE1_KEEP_STEP
        steps = [int(c.name.rsplit("-", 1)[1]) for c in ckpts]
        want = sorted(set(range(10, keep, 10)) | {keep})
        if steps != want:
            raise StageError(f"expected {source}'s checkpoints {want} under {out}, found {steps}")
        return out / f"checkpoint-{keep}"
    if source == "dose3_sft":  # saves every 10 updates and at the end (clean v2: 10 20 30 36), and the last is kept
        steps = [int(c.name.rsplit("-", 1)[1]) for c in ckpts]
        want = sorted(set(range(10, ba4.DOSE3_KEEP_STEP, 10)) | {ba4.DOSE3_KEEP_STEP})
        if steps != want:
            raise StageError(f"expected DOSE3's checkpoints {want} under {out}, found {steps}")
        return out / f"checkpoint-{ba4.DOSE3_KEEP_STEP}"
    if source == "r4_sft":
        steps = [int(c.name.rsplit("-", 1)[1]) for c in ckpts]
        if steps != CW_RECORD["checkpoints"]:
            raise StageError(f"expected CW's checkpoints {CW_RECORD['checkpoints']} under {out}, found {steps}")
        final = out / f"checkpoint-{CW_RECORD['final_step']}"
        if not (final / "adapter_config.json").is_file():
            raise StageError(f"no adapter at {final}")
        return final
    epochs = INPUTS["rungs"]["rung1_sft" if source == "sft" else "rung3_judge_sft"]["epochs"]
    if len(ckpts) != epochs:
        raise StageError(f"expected {epochs} epoch checkpoints under {out}, found {[c.name for c in ckpts]}")
    return ckpts[-1]


ADAPTER_IGNORE = ("*.pt", "*.pth", "trainer_state.json")  # optimizer, scheduler, prefetch and RNG state; not the adapter


def pinned_adapter(adapter: Path, dest: Path, parent: Path | None = None) -> Path:
    """A copy of the adapter (no optimizer or trainer state) that names the base the merge must fold it onto.

    With no ``parent``, the base is the hub model: the copy names it by hub id and the pinned revision, so the merge
    and the gates load the base snapshot inputs.json names whatever path the run recorded (bake_train _chain). With a
    ``parent`` (an earlier merge), the adapter must have trained on exactly that directory, and the copy keeps naming
    it: rewriting it to the hub id would fold the adapter onto the stock base and drop the parent's training."""
    cfg = json.loads((adapter / "adapter_config.json").read_text())
    base = cfg.get("base_model_name_or_path") or ""
    if parent is not None:
        if not base or Path(base).resolve() != parent.resolve():  # by path: a trailing slash or a link names the same dir
            raise StageError(f"adapter {adapter} trained on {base!r}, not on the merge it must fold onto ({parent})")
        if cfg.get("revision"):  # a local base takes no Hub revision (bake_train._chain refuses it)
            raise StageError(f"adapter {adapter} records revision {cfg['revision']!r} of a local base {base!r}")
        shutil.rmtree(dest, ignore_errors=True)
        shutil.copytree(adapter, dest, ignore=shutil.ignore_patterns(*ADAPTER_IGNORE))
        return dest
    snap = re.search(r"models--([^/]+)--([^/]+)/snapshots/([0-9a-f]{40})", base)
    if base != MODEL and not (snap and f"{snap.group(1)}/{snap.group(2)}" == MODEL):
        raise StageError(f"adapter base {base!r} is not {MODEL!r}")
    for rev in (cfg.get("revision") or "", snap.group(3) if snap else ""):
        if re.fullmatch(r"[0-9a-f]{40}", rev) and rev != INPUTS["model_revision"]:
            raise StageError(f"adapter was trained on revision {rev}, inputs.json pins {INPUTS['model_revision']}")
    shutil.rmtree(dest, ignore_errors=True)
    shutil.copytree(adapter, dest, ignore=shutil.ignore_patterns(*ADAPTER_IGNORE))
    cfg.update(base_model_name_or_path=MODEL, revision=INPUTS["model_revision"])
    (dest / "adapter_config.json").write_text(json.dumps(cfg, indent=2))
    return dest


def overrides(pairs: list[str]) -> list[str]:
    """``key=value`` pairs as Halo's ``--key=value`` field overrides (applied after the YAML, by Halo's loader)."""
    out = []
    for pair in pairs:
        key, sep, value = pair.partition("=")
        if not sep or not re.fullmatch(r"[a-z_][a-z0-9_.]*", key):
            raise StageError(f"--set takes key=value, got {pair!r}")
        out.append(f"--{key}={value}")
    return out


def load_card(path: str) -> dict:
    """A card's env GRPO fields, ``{"fields": {name: scalar}}``: every CARD_REQUIRED field, none of CARD_REFUSED."""
    try:
        fields = json.loads(Path(path).read_text())["fields"]
    except (OSError, ValueError, KeyError, TypeError) as e:
        raise StageError(f"--card {path}: not a card with a fields object ({type(e).__name__}: {e})")
    missing = [k for k in CARD_REQUIRED if k not in fields]
    refused = [k for k in fields if k in CARD_REFUSED]
    bad = [k for k, v in fields.items() if not re.fullmatch(r"[a-z_][a-z0-9_]*", k)
           or not isinstance(v, (str, int, float, bool))]
    if missing or refused or bad:
        raise StageError(f"--card {path}: missing {missing}, the recipe's own {refused}, not scalar fields {bad}")
    if fields.get("save_strategy") == "no" or not (isinstance(fields["save_steps"], int) and fields["save_steps"] > 0):
        raise StageError(f"--card {path}: it must save an adapter (save_steps > 0, save_strategy not 'no')")
    return fields


def card_args(fields: dict) -> list[str]:
    return [f"--{k}={json.dumps(v) if isinstance(v, bool) else v}" for k, v in fields.items()]


def merge_onto(of: str, parent: str) -> str | None:
    """The scratch directory name a merge folds onto: judge_sft's is the --parent; a stage whose ``base`` is another
    stage's output (brier_fit onto dose3) is that output; every other merge folds onto the hub base (None)."""
    base = MERGES[of]["base"]
    if of == "judge_sft":
        return PARENTS[parent]
    return None if base == "hub" else PARENTS[base]


def merge_parent(of: str, parent: str) -> str:
    """The PARENTS key ``merge_onto`` reads, for the digest and presence checks."""
    base = MERGES[of]["base"]
    return parent if of == "judge_sft" or base == "hub" else base


def plan(stage: str, init: str = "merged", gap_dump: bool = False, sets: list[str] = (),
         config: str | None = None, of: str = "sft", card: str | None = None,
         parent: str = "base") -> list[list[str]]:  # fmt: skip
    """The commands a stage runs, in order (paths relative to the checkout root). ``self_replay`` runs no command:
    main() asks the server itself."""
    if sets and stage not in ("sft", "env_grpo", "judge_sft", "r4_sft", "dose3_sft", "vj3_sft", "rft1_sft"):
        raise StageError(f"--set applies to sft, env_grpo, judge_sft, r4_sft, dose3_sft, vj3_sft and rft1_sft, not {stage}")
    for flag, value in (("--config", config), ("--card", card)):
        if value is not None and stage != "env_grpo":
            raise StageError(f"{flag} applies to env_grpo, not {stage}")
    py = sys.executable
    patch = [py, "recipe/runtime_patch.py"]
    # The BA4 stages install nothing: the stock image plus the overlay's torch gated backward (recipe/gated_backward_check.py)
    check = [py, "recipe/gated_backward_check.py"]
    rows = INPUTS["sft_rows"]["path"]
    if stage == "data":
        return [["cd", "halo_env", "&&", *shlex.split(INPUTS["grpo_data"]["build"]["argv"].replace("python", py, 1))]]
    if stage == "sft":
        return [patch, ["halo", "launch", "sft", "recipe/qwen3.8-27b/sft.yaml", "-n", "2", *overrides(list(sets))]]
    if stage == "judge_sft":
        start = [f"--model_name_or_path={scratch() / PARENTS[parent]}"] if PARENTS[parent] else []
        return [patch, ["halo", "launch", "sft", JUDGE_SFT_CONFIG, "-n", "2", *start, *overrides(list(sets))]]
    if stage == "r4_sft":
        return [patch, ["halo", "launch", "sft", R4_SFT_CONFIG, "-n", "2", *overrides(list(sets))]]
    if stage == "dose3_sft":
        return [check, ["halo", "launch", "sft", DOSE3_SFT_CONFIG, "-n", "2", *overrides(list(sets))]]
    if stage in ("vj3_sft", "rft1_sft"):
        arm = ARMS[stage.split("_")[0]]
        return [check, ["halo", "launch", "sft", arm.STAGE1_CONFIG, "-n", "2", *overrides(list(sets))]]
    if stage in SOUP2_FITS:  # RFT-1's fit at this member's seed, on RFT-1's stage-1 merge
        return [check, [py, BRIER_FIT, "fit", "--parent", str(scratch() / PARENTS["rft1_s1"]), "--rows",
                        rft1.BUNDLE["path"], "--fit-config", rft1.FIT_CONFIG, "--seed", stage.rsplit("_s", 1)[1],
                        "--out", str(ckpt(MERGES[stage]["adapters"]))]]
    if stage == "soup2_merge":  # CPU: the uniform average of the five folds
        return [[py, soup2.LOCAL_MERGE, "--members", *(str(scratch() / MERGES[f]["out"]) for f in SOUP2_FITS),
                 "--out", str(scratch() / SOUP2_OUT)]]
    if stage in ("vj3_fit", "rft1_fit"):  # the fit's parent, reference and adapter base are stage 1's local merge, nothing else
        name = stage.split("_")[0]
        arm = ARMS[name]
        return [check, [py, BRIER_FIT, "fit", "--parent", str(scratch() / PARENTS[f"{name}_s1"]), "--rows",
                        arm.BUNDLE["path"], "--fit-config", arm.FIT_CONFIG, "--out", str(ckpt(MERGES[stage]["adapters"]))]]
    if stage == "brier_fit":  # the fit's parent, reference and adapter base are DOSE3's local merge, nothing else
        return [check, [py, BRIER_FIT, "fit", "--parent", str(scratch() / PARENTS["dose3"]), "--rows",
                        INPUTS["brier_rows"]["path"], "--out", str(ckpt(MERGES["brier_fit"]["adapters"]))]]
    if stage == "self_replay":
        return []
    if stage == "merge":
        if of not in MERGES:
            raise StageError(f"--of {of}: one of {sorted(MERGES)}")
        s, m = scratch(), MERGES[of]
        rows = m.get("rows_path") or INPUTS[m.get("rows", "sft_rows")]["path"]
        onto = merge_onto(of, parent)
        adapter, merged = str(s / m["adapter"]), str(s / m["out"])
        base = str(s / onto) if onto else "<base snapshot>"
        base_id = base if onto else MODEL
        return [check if of in ("dose3_sft", "brier_fit", "vj3_sft", "vj3_fit", "rft1_sft", "rft1_fit", *SOUP2_FITS) else patch,
                [py, "scripts/after_training/merge_peft_adapters.py", "--adapter_dir", adapter, "--output_dir", merged,
                 "--streaming"],
                [py, "modal_launch/chain_check.py", "identity", "--base", base, "--merged", merged,
                 "--adapter", adapter, "--served-template", SERVED_TEMPLATE, "--sft-template", SFT_TEMPLATE, "--rows", rows,
                 "--serve-kwargs", json.dumps(SERVE_KWARGS)],
                [py, "modal_launch/chain_check.py", "weights", "--base", base, "--merged", merged,
                 "--adapter", adapter],
                [py, "modal_launch/chain_check.py", "logits", "--base-id", base_id, "--adapter", adapter, "--merged", merged,
                 "--sft-template", SFT_TEMPLATE, "--rows", rows],
                [py, "recipe/fold_check.py", base, adapter, merged]]
    if stage == "env_grpo":
        import yaml

        config = config or ENV_GRPO_CONFIG
        path = (ROOT / config).resolve()
        if path.parent != RECIPE.resolve() or path.suffix != ".yaml" or not path.is_file():
            raise StageError(f"--config {config}: not a .yaml file in recipe/qwen3.8-27b/")
        config = path.relative_to(ROOT.resolve()).as_posix()
        cfg = yaml.safe_load(path.read_text())
        override = [f"--model_name_or_path={scratch() / MERGES['sft']['out']}"] if init == "merged" else []
        wrap = ["modal_launch/gap_dump.py"] if gap_dump else []
        return [patch,
                ["cd", "halo_env", "&&", py, "../modal_launch/env_preflight.py",
                 json.dumps(cfg["environment_kwargs"]["runner_kwargs"]), cfg["environment_kwargs"]["format"]],
                ["torchrun", "--nproc_per_node=2", *wrap, "halo_env/scripts/train_compile_grpo.py",
                 config, *override, *(card_args(load_card(card)) if card else []), *overrides(list(sets))]]
    raise StageError(f"unknown stage {stage!r}")


def recorded(cmd: list[str]) -> str | None:
    """The record name of a merge step that is printed and never gates, else None. The logit comparison moves with
    the adapter's size, not with whether the fold is right (results/recipe/gpu_smoke__20261202.json: an exact fold
    of a 4-step adapter read 22% of its effect lost), and fold_check measures that size effect."""
    if cmd[1:3] == ["modal_launch/chain_check.py", "logits"]:
        return "logits"
    if cmd[1:2] == ["recipe/fold_check.py"]:
        return "fold"
    return None


# Each command this process ran and its wall seconds, in order: the record that times the work around training.
WALL: list[list] = []


def run(cmd: list[str], env: dict, gate: bool = True) -> int:
    cwd = ROOT
    if cmd[:1] == ["cd"]:
        cwd, cmd = ROOT / cmd[1], cmd[3:]
    print("+ " + shlex.join(cmd) + ("" if gate else "    # recorded, does not gate"), flush=True)
    start = time.monotonic()
    p = subprocess.run(cmd, cwd=cwd, env={**os.environ, **env})
    WALL.append([shlex.join(cmd), round(time.monotonic() - start, 1)])
    if p.returncode != 0 and gate:
        raise StageError(f"exited {p.returncode}: {shlex.join(cmd)}")
    return p.returncode


def served_check(merged: Path | None) -> dict:
    """The rollout server answers to the hub id, and serves the merge when the run starts from it (bake_train).
    Returns the served model entry."""
    port = os.environ.get("VLLM_PORT", "8000")
    served = json.loads(urllib.request.urlopen(f"http://127.0.0.1:{port}/v1/models", timeout=30).read())["data"]
    root = served[0].get("root") if served else None
    want_root = str(merged) if merged else MODEL
    if not served or served[0].get("id") != MODEL or (root is not None and root != want_root):
        raise StageError(f"the vLLM server is not serving {want_root} as {MODEL}: "
                         f"{[{'id': m.get('id'), 'root': m.get('root')} for m in served]}")
    return served[0]


def replay_record_path() -> Path:
    return ROOT / Path(REPLAY_CHECK_ROWS).parent / "replay.json"


def parent_model(parent: str) -> str:
    """The parent's name as the replay record and the judge adapter carry it: the hub id, or the merge's directory."""
    return str(scratch() / PARENTS[parent]) if PARENTS[parent] else MODEL


def refuse_grpo_replay(parent: str) -> None:
    """The replay-reading stages refuse every parent but the base, each with its own reason (PARENT_REFUSED)."""
    if parent != "base":
        raise StageError(PARENT_REFUSED[parent])


def files_sha256(d: Path) -> dict:
    """Every file under ``d`` by relative path, with its sha256."""
    return {str(f.relative_to(d)): sha256(f) for f in sorted(x for x in d.rglob("*") if x.is_file())}


def digest_of(files: dict) -> str:
    """sha256 of the JSON list of sorted (relative path, file sha256) pairs."""
    return hashlib.sha256(json.dumps(sorted(files.items())).encode()).hexdigest()


def serving_digest(d: Path) -> str:
    """The Modal server's weights digest of a checkpoint directory (halo_modal _dir_digest): sha256 of the JSON list of
    sorted (relative path, file sha256) pairs, every file under ``d``."""
    return digest_of(files_sha256(d))


def base_snapshot(env: dict) -> str:
    """The pinned hub base's local snapshot directory, downloaded into the container's HF cache when absent (timed in
    WALL: on a clean box this is the weights download, which is not training)."""
    start = time.monotonic()
    from_hub = subprocess.run([sys.executable, "-c", "import sys; from huggingface_hub import snapshot_download as s; "
                               f"print(s({MODEL!r}, revision={INPUTS['model_revision']!r}))"],
                              capture_output=True, text=True, env={**os.environ, **env})
    if from_hub.returncode != 0:
        raise StageError(f"base snapshot: {from_hub.stderr[-2000:]}")
    WALL.append(["base snapshot", round(time.monotonic() - start, 1)])
    return from_hub.stdout.strip().splitlines()[-1]


def cw_compare(adapter: Path, merged: Path) -> dict:
    """A CW rebuild beside CW's records (CW_RECORD), reported and never gated: the folded adapter's sha256, the merged
    directory's digest, and the run's last step and per-step training loss from the adapter's trainer_state.json (null
    when the adapter dir has none or it doesn't parse)."""
    try:
        state = json.loads((adapter / "trainer_state.json").read_text())
    except (OSError, ValueError):  # no state (an adapter copied without it) or not JSON: the trace reads null
        state = {}
    logged = {e["step"]: e["loss"] for e in state.get("log_history", []) if "loss" in e and "step" in e}
    losses = [logged.get(i) for i in range(1, max(logged, default=0) + 1)] or None
    files = files_sha256(merged)
    got = {"adapter_sha256": sha256(adapter / "adapter_model.safetensors"), "digest": digest_of(files),
           "final_step": state.get("global_step"), "loss_by_step": losses}
    same = {k: got[k] == CW_RECORD[k] for k in ("adapter_sha256", "digest", "final_step")}
    pairs = [(a, b) for a, b in zip(losses or [], CW_RECORD["loss_by_step"]) if a is not None]
    cw_files = json.loads((RECIPE / CW_FILES).read_text())["files_sha256"]
    by_file = {"same": sorted(k for k in files if cw_files.get(k) == files[k]),
               "differ": sorted(k for k in files if k in cw_files and cw_files[k] != files[k]),
               "missing": sorted(set(cw_files) - set(files)), "extra": sorted(set(files) - set(cw_files))}
    return {"gates": False, "adapter": str(adapter), "merged": str(merged), "rebuild": got,
            "cw": {k: CW_RECORD[k] for k in got}, "same": same, "files": by_file,
            "loss_steps_compared": len(pairs),
            "loss_max_abs_diff": round(max(abs(a - b) for a, b in pairs), 5) if pairs else None}


ARCHIVAL = "original_adapter_config/"  # Halo's merge archives the adapter config it folded here


def compare_vj3(of: str, adapter: Path, merged: Path, record: Path) -> str:
    """A VALID-JEV-3 stage beside the original run's values (valid_jev3.COMPARISON), as compare_ba4 does for BA4: the
    folded adapter's sha256 and the merged directory's serving digest. Reported; no stage gates on it. The fit's fold
    names its local parent in the archival adapter config, so its whole-directory digest is not claimed (``same``
    null); the digest over the other files is recorded beside it."""
    key = "stage1" if of.endswith("_sft") else "fit"
    arm = ARMS[of.split("_")[0]]
    files = files_sha256(merged)
    main_files = {k: v for k, v in files.items() if not k.startswith(ARCHIVAL)}
    archival = {k: v for k, v in files.items() if k.startswith(ARCHIVAL)}
    got = {"adapter_sha256": sha256(adapter / "adapter_model.safetensors"), "merge_serving_digest": digest_of(files)}
    want = {k: arm.COMPARISON[key].get(k) for k in got}
    if of in SOUP2_FITS:  # each member beside its own original fold
        want = {"adapter_sha256": None, "merge_serving_digest": soup2.COMPARISON["fits"][of.rsplit("_", 1)[1]]}
    same = {k: got[k] == want[k] for k in got}
    if key == "fit":
        same["merge_serving_digest"] = None
    record.write_text(json.dumps({"gates": False, "stage": of, "rebuild": {**got, "merged_files": main_files,
                                  "archival_files": archival, "digest_without_archival": digest_of(main_files)},
                                  "original": want, "same": same, "wall_s": WALL}, indent=1) + "\n")
    return str(record)


def vj3_problems(root: Path, fit: bool = False, arm=vj3) -> list[str]:
    """An arm's inputs by sha256 and row count (its row_files): stage 1's files, and for the fit every pinned file and
    the fit config naming the pinned bundle. ``arm`` is valid_jev3 (default) or rft1."""
    files = arm.row_files(root)["files"]
    keys = [k for k in files if fit or k.startswith("stage1")]
    bad = [f"{files[k]['path']}: sha256 {files[k].get('sha256')}, rows {files[k].get('rows')}; {arm.__name__}.py pins "
           f"{files[k].get('pin')}" for k in keys if not files[k]["ok"]]
    if fit:
        cfg = arm.fit_settings(root)
        if (cfg.get("rows"), cfg.get("rows_sha256")) != (arm.BUNDLE["path"], arm.BUNDLE["sha256"]):
            bad.append(f"{arm.FIT_CONFIG}: names {cfg.get('rows')} {cfg.get('rows_sha256')}, not the pinned bundle")
    return bad


def compare_ba4(of: str, adapter: Path, merged: Path, record: Path) -> str:
    """A BA4-rebuild stage beside the original run's values (ba4.COMPARISON): the folded adapter's sha256 and the merged
    directory's serving digest against the original's. Reported; no stage gates on it.

    The BA4 fold's archival adapter config names its local parent path, which the original run's path differed from, so
    the whole-directory digest of ab529299 cannot be reproduced and no match is claimed for it (``same`` is null). The
    record lists the other files' sha256 together (``merged_files``) and the archival file by itself, and carries the
    digest over the files without it, for a reader to compare against the original's files."""
    key = "dose3" if of == "dose3_sft" else "ba4"
    files = files_sha256(merged)
    main_files = {k: v for k, v in files.items() if not k.startswith(ARCHIVAL)}
    archival = {k: v for k, v in files.items() if k.startswith(ARCHIVAL)}
    got = {"adapter_sha256": sha256(adapter / "adapter_model.safetensors"), "merge_serving_digest": digest_of(files)}
    want = {k: ba4.COMPARISON[key][k] for k in got}
    same = {k: got[k] == want[k] for k in got}
    if key == "ba4":
        same["merge_serving_digest"] = None
    record.write_text(json.dumps({"gates": False, "stage": of, "rebuild": {**got, "merged_files": main_files,
                                  "archival_files": archival, "digest_without_archival": digest_of(main_files)},
                                  "original": want, "same": same, "wall_s": WALL}, indent=1) + "\n")
    return str(record)


def parent_digest_problems(parent: str, d: Path) -> list[str]:
    """A digest-pinned parent's directory (PARENT_DIGESTS) must digest to its pin before anything reads it."""
    want = PARENT_DIGESTS.get(parent)
    if want is None:
        return []
    got = serving_digest(d)
    return [] if got == want else [f"{d} digests to {got}, not the {parent} pin {want}"]


def require_parent(parent: str) -> None:
    if PARENTS[parent] and not (scratch() / PARENTS[parent] / "config.json").is_file():
        how = "run `merge --of env_grpo` first" if parent == "grpo" else f"place the {parent} checkpoint there"
        raise StageError(f"no {parent} parent at {scratch() / PARENTS[parent]}: {how}")
    if PARENTS[parent]:
        require(parent_digest_problems(parent, scratch() / PARENTS[parent]))


def self_replay(parent: str = "base") -> dict:
    """Verify only: the base answers every pinned replay prompt through the vLLM server, as general_check asks the base
    (inputs.json replay_prompts: decoding, thinking off, the seed rule, concurrency; the server runs with the pinned
    serve args, `order replay-check` prints them). Writes REPLAY_CHECK_ROWS and a record beside it, and reports them
    against REPLAY-280's record (``against_pinned``); nothing trains on them, and a different file is reported, never
    refused (sampling isn't byte-reproducible). Refuses while the prompts or any pin are unset, unless the server
    serves the base, and for the GRPO parent (GRPO_REFUSED).

    Rows are recipe/judge_sft_row.schema.json's (judge_rows.reply_row). A tool-call reply is stored with its calls as
    the server's parser read them. A reply that hit the token limit or that the parsers didn't read cleanly is dropped
    and counted per stratum with its reason, never stored or repaired; past the pinned drop limits the stage refuses
    and writes nothing."""
    refuse_grpo_replay(parent)
    spec = INPUTS.get("replay_prompts") or {}
    require(check_pinned(ROOT, "replay_prompts") + judge_rows.pins_problems(spec))
    require_parent(parent)
    served = served_check(scratch() / PARENTS[parent] if PARENTS[parent] else None)
    url = f"http://127.0.0.1:{os.environ.get('VLLM_PORT', '8000')}/v1/chat/completions"

    def ask(body: dict) -> dict:
        req = urllib.request.Request(url, data=json.dumps(body).encode(), headers={"Content-Type": "application/json"})
        return json.loads(urllib.request.urlopen(req, timeout=900).read())["choices"][0]

    prompts = [json.loads(l) for l in (ROOT / spec["path"]).read_text().split("\n") if l.strip()]
    try:
        got = judge_rows.build_rows(prompts, ask, MODEL, spec)
    except judge_rows.ReplayRefused as e:
        raise StageError(f"self_replay refused, nothing written: {e}") from None
    dest = ROOT / REPLAY_CHECK_ROWS
    dest.parent.mkdir(parents=True, exist_ok=True)
    dest.write_bytes(judge_rows.dumps(got["rows"]))
    record = {"parent": parent, "model": parent_model(parent), "revision": None if PARENTS[parent] else INPUTS["model_revision"],
              "served": {"id": served.get("id"), "root": served.get("root")},
              "prompts": spec["path"], "prompts_sha256": spec["sha256"],
              **{k: spec[k] for k in ("decoding", "chat_template_kwargs", "seed", "concurrency", "on_truncated", "serve",
                                     "gpu_memory_utilization")},
              "drop_limits": spec["drop_limits"],
              "schema_sha256": sha256(judge_rows.SCHEMA), "finish_reasons": got["finish_reasons"],
              "dropped_truncated": got["dropped_truncated"], "dropped_parse": got["dropped_parse"],
              "by_stratum": got["by_stratum"], "tool_call_rows": got["tool_call_rows"],
              "rows": len(got["rows"]), "rows_path": REPLAY_CHECK_ROWS, "rows_sha256": sha256(dest)}
    replay_record_path().write_text(json.dumps(record, indent=1) + "\n")
    return {**record, "against_pinned": against_pinned(record)}


def against_pinned(record: dict) -> dict | None:
    """A verify replay's facts beside REPLAY-280's record, each as [this run, pinned]; None with no pinned record."""
    path = ROOT / ((INPUTS.get("replay_rows") or {}).get("record") or "")
    if not path.is_file():
        return None
    pinned = json.loads(path.read_text())
    return {"same_bytes": record["rows_sha256"] == pinned.get("rows_sha256"), "rows": [record["rows"], pinned.get("rows")],
            **{k: [len(record[k]), len(pinned.get(k) or [])] for k in ("dropped_truncated", "dropped_parse")},
            "finish_reasons": [record["finish_reasons"], pinned.get("finish_reasons")]}


def static_replay_problems(root: Path) -> list[str]:
    """The replay rows judge_sft trains on are the shipped REPLAY-280: the pinned file, with the pinned generation
    record, which names the base at the pinned revision, the pinned prompts and this file."""
    spec = INPUTS.get("replay_rows") or {}
    out = check_pinned(root, "replay_rows")
    if spec.get("parent") != "base":
        out.append(f"inputs.json replay_rows: parent {spec.get('parent')!r}, the shipped rows are the base's")
    record = root / (spec.get("record") or "")
    if not spec.get("record") or not record.is_file():
        return [*out, f"replay rows record {spec.get('record')}: missing"]
    if sha256(record) != spec.get("record_sha256"):
        return [*out, f"replay rows record {spec['record']}: sha256 {sha256(record)}, inputs.json pins {spec.get('record_sha256')}"]
    rec = json.loads(record.read_text())
    if (rec.get("parent"), rec.get("model"), rec.get("revision")) != ("base", MODEL, INPUTS["model_revision"]):
        out.append(f"replay rows were generated by {rec.get('model')}@{rec.get('revision')} (parent {rec.get('parent')}), "
                   f"not the base {MODEL}@{INPUTS['model_revision']}")
    if rec.get("prompts_sha256") != (INPUTS.get("replay_prompts") or {}).get("sha256"):
        out.append(f"replay rows come from prompts {rec.get('prompts_sha256')}, inputs.json pins another set")
    if rec.get("rows_sha256") != spec.get("sha256"):
        out.append(f"replay rows record names rows {rec.get('rows_sha256')}, inputs.json replay_rows pins {spec.get('sha256')}")
    return out


def judge_sft_record_path() -> Path:
    return ROOT / Path(JUDGE_SFT_ROWS).parent / "judge_sft_data.json"


def judge_sft_rows() -> dict:
    """Write JUDGE_SFT_ROWS, the one file judge_sft.yaml trains on: the replay rows, then the judge rows
    (judge_rows.combine), after checking every row of both against recipe/judge_sft_row.schema.json. The file must be
    the one inputs.json pins (judge_sft_data); a record beside it names its inputs and its row order.

    The row order is not a training order. judge_sft.yaml sets test_size, so Halo's loader splits the file with
    datasets' train_test_split, which shuffles at a fixed seed (halo/data/sources/loading.py split_train_test), and the
    trainer draws batches with a seeded RandomSampler (transformers' default train_sampling_strategy "random";
    halo/trainers/loop/dataloaders.py _get_train_sampler reseeds it per epoch from data_seed)."""
    judge, replay = ROOT / INPUTS["judge_rows"]["path"], ROOT / INPUTS["replay_rows"]["path"]
    require(judge_rows.file_problems(judge, "judge rows") + judge_rows.file_problems(replay, "replay rows"))
    dest = ROOT / JUDGE_SFT_ROWS
    dest.parent.mkdir(parents=True, exist_ok=True)
    dest.write_bytes(judge_rows.combine(replay.read_bytes(), judge.read_bytes()))
    problems = check_pinned(ROOT, "judge_sft_data")
    if problems:  # the freeze pins it in make_configs.py from this sha (or judge_rows.py check's combined_sha256)
        built = sha256(dest)
        dest.unlink()
        require([*problems, f"the file built from these inputs has sha256 {built}"])
    n = count_rows
    record = {"order": "replay rows, then judge rows", "rows_path": JUDGE_SFT_ROWS, "rows_sha256": sha256(dest),
              "rows": n(dest), "replay_rows": {"path": INPUTS["replay_rows"]["path"], "sha256": sha256(replay),
                                               "rows": n(replay)},
              "judge_rows": {"path": INPUTS["judge_rows"]["path"], "sha256": sha256(judge), "rows": n(judge)},
              "schema_sha256": sha256(judge_rows.SCHEMA)}
    judge_sft_record_path().write_text(json.dumps(record, indent=1) + "\n")
    return record


def check_judge_datasets() -> list[str]:
    """judge_sft.yaml's datasets load under Halo's own loader, with the config's columns. Halo infers each file's
    column types from its rows and refuses a type that differs between the files, or that first appears past the JSON
    reader's first chunk, so a mismatch stops here, not on the trainer."""
    import yaml

    cfg = yaml.safe_load((ROOT / JUDGE_SFT_CONFIG).read_text())
    try:
        judge_rows.halo_load([str(ROOT / p) for p in cfg["dataset"]], cfg["conversation_field"], cfg.get("tools_field"),
                             cfg.get("test_size"))
    except Exception as e:  # noqa: BLE001  (Halo's refusal, reported as is)
        return [f"judge_sft.yaml's datasets don't load under Halo: {type(e).__name__}: {str(e)[:1500]}"]
    return []


def order_commands(name: str) -> list[str]:
    """The host commands an order runs (recipe/README.md), with each server brought up for the stage that needs it."""
    if name in REFUSED_ORDERS:
        raise StageError(REFUSED_ORDERS[name])
    lines = []
    for stage, args, serve in ORDERS[name]:
        cmd = " ".join(f'"{a}"' if a.startswith("$") else shlex.quote(a)
                       for a in ["dc", "run", "--rm", "--no-deps", "training", "python3", "recipe/run_stage.py", stage, *args])
        if serve is None:
            lines.append(cmd)
            continue
        lines.append("set -a; . recipe/qwen3.8-27b/compose.env; set +a")
        # A rollout server keeps compose.env's args; the replay server takes the pinned serve args in their place.
        extra = ("$VLLM_EXTRA_ARGS" if stage != "self_replay"
                 else shlex.join(INPUTS["replay_prompts"]["serve"]).replace('"', '\\"'))
        if stage == "self_replay":
            lines.append(f"export VLLM_GPU_MEM={INPUTS['replay_prompts']['gpu_memory_utilization']}")
        if serve == "base":
            lines += [f"export VLLM_MODEL={MODEL}",
                      f'export VLLM_EXTRA_ARGS="{extra} --revision {INPUTS["model_revision"]}"']
        else:
            lines += [f'export VLLM_MODEL="$HALO_SCRATCH/qwen3.8-27b/{serve}"',
                      f'export VLLM_EXTRA_ARGS="{extra} --served-model-name {MODEL}"']
        lines += ["dc up -d --wait vllm-server", cmd, "dc down"]
    return lines


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("stage", choices=(*STAGES, "order"))
    ap.add_argument("name", nargs="?", choices=sorted(ORDERS), help="order: which order's host commands to print")
    ap.add_argument("--init", choices=("merged", "base"), default="merged", help="env_grpo: start weights")
    ap.add_argument("--gap-dump", action="store_true", help="env_grpo: per-step trainer-vs-vLLM log-prob gap dump")
    ap.add_argument("--set", dest="sets", action="append", default=[], metavar="KEY=VALUE",
                    help="sft, env_grpo, judge_sft, r4_sft: a Halo field override (a smoke); the committed config is the recipe")
    ap.add_argument("--config", default=None, help=f"env_grpo: a config in recipe/qwen3.8-27b/ (default {ENV_GRPO_CONFIG})")
    ap.add_argument("--of", choices=sorted(MERGES), default="sft", help="merge: whose adapter to merge (MERGES)")
    ap.add_argument("--card", default=None, help="env_grpo: a JSON card whose fields set the run (CARD_REQUIRED)")
    ap.add_argument("--parent", choices=sorted(PARENTS), default="base",
                    help="self_replay, judge_sft, merge --of judge_sft: the base, the env GRPO merge, or CW")
    ap.add_argument("--adapter", default="", help="merge: this adapter dir instead of the stage's last checkpoint")
    ap.add_argument("--dry-run", action="store_true")
    args = ap.parse_args(argv)
    WALL.clear()  # this stage's commands only
    if args.stage == "order":
        if not args.name:
            ap.error(f"order takes a name: {sorted(ORDERS)}")
        print("\n".join(order_commands(args.name)))
        return 0
    if args.name:
        ap.error("only order takes a name")
    if args.of != "sft" and args.stage != "merge":
        ap.error("--of applies to merge")
    if args.parent != "base" and not (args.stage in ("self_replay", "judge_sft") or (args.stage, args.of) == ("merge", "judge_sft")):
        ap.error("--parent applies to self_replay, judge_sft and merge --of judge_sft")
    cmds = plan(args.stage, args.init, args.gap_dump, args.sets, args.config, args.of, args.card, args.parent)
    if args.dry_run:
        print(json.dumps({"stage": args.stage, "env": stage_env(), "commands": [shlex.join(c) for c in cmds]}, indent=1))
        return 0
    env = stage_env()
    require(check_code([ROOT]))
    if args.stage == "data":
        run(cmds[0], env)
        require(check_data(ROOT))
        print(json.dumps({"run_stage": "data", "ok": True}))
        return 0
    if args.stage == "sft":
        require(check_data(ROOT, ("sft_rows",)))
    if args.stage == "r4_sft":
        require(r4_dose_problems(ROOT))
    if args.stage == "dose3_sft":
        require(dose3_problems(ROOT))
    if args.stage == "brier_fit":
        require(dose3_problems(ROOT) + brier_rows_problems(ROOT))
        require_parent("dose3")
    if args.stage in ("vj3_sft", "rft1_sft"):
        require(vj3_problems(ROOT, arm=ARMS[args.stage.split("_")[0]]))
    if args.stage in SOUP2_FITS:
        require(vj3_problems(ROOT, fit=True, arm=rft1))
        require_parent("rft1_s1")
    if args.stage == "soup2_merge":
        missing = [str(scratch() / MERGES[f]["out"]) for f in SOUP2_FITS if not (scratch() / MERGES[f]["out"] / "config.json").is_file()]
        if missing:
            raise StageError(f"no fold at {missing}: run every soup2_fit_sN stage and its merge first")
        out = scratch() / SOUP2_OUT
        if out.exists():
            raise StageError(f"{out} already exists: remove it to soup again")
        run(cmds[0], env)
        rec = json.loads(Path(f"{out}.soup-record.json").read_text())
        compare = {"gates": False, "rebuild": {"dir_sha256": rec["dir_sha256"]}, "original": soup2.COMPARISON["soup"],
                   "same": {"dir_sha256": rec["dir_sha256"] == soup2.COMPARISON["soup"]["dir_sha256"]}}
        Path(f"{out}.compare.json").write_text(json.dumps(compare, indent=1) + "\n")
        print(json.dumps({"run_stage": "soup2_merge", "ok": True, "merged": str(out), "dir_sha256": rec["dir_sha256"]}))
        return 0
    if args.stage in ("vj3_fit", "rft1_fit"):
        name = args.stage.split("_")[0]
        require(vj3_problems(ROOT, fit=True, arm=ARMS[name]))
        require_parent(f"{name}_s1")
    if args.stage == "self_replay":
        rec = self_replay(args.parent)
        print(json.dumps({"run_stage": "self_replay", "ok": True, "verify_only": True,
                          **{k: rec[k] for k in ("rows", "rows_sha256", "dropped_truncated", "against_pinned")}}))
        return 0
    if args.stage == "judge_sft":
        refuse_grpo_replay(args.parent)
        require(check_pinned(ROOT, "judge_rows") + static_replay_problems(ROOT))
        print(json.dumps({"judge_sft_rows": judge_sft_rows()}), flush=True)
        require(check_judge_datasets())
    if args.stage == "merge":
        m = MERGES[args.of]
        probe = m.get("rows", "sft_rows")  # the gates' probe prompts
        require(vj3_problems(ROOT, arm=ARMS[args.of.split("_")[0]]) if "rows_path" in m else
                check_data(ROOT, ("sft_rows",)) if probe == "sft_rows" else
                dose3_problems(ROOT) if probe == "dose3_data" else r4_dose_problems(ROOT))
        run(cmds[0], env)
        onto = merge_onto(args.of, args.parent)
        parent = scratch() / onto if onto else None
        if parent is not None and not (parent / "config.json").is_file():
            how = ("run `merge --of env_grpo` first" if args.parent == "grpo" else
                   "run `merge --of dose3_sft` first" if args.of == "brier_fit" else
                   f"run `merge --of {args.of.split('_')[0]}_sft` first" if args.of in ("vj3_fit", "rft1_fit") else
                   "run `merge --of rft1_sft` first" if args.of in SOUP2_FITS else
                   f"place the {args.parent} checkpoint there")
            raise StageError(f"no merge at {parent} to fold the {args.of} adapter onto: {how}")
        if parent is not None:
            require(parent_digest_problems(merge_parent(args.of, args.parent), parent))
        source = last_adapter(args.adapter, args.of)
        pinned_adapter(source, scratch() / m["adapter"], parent)
        shutil.rmtree(scratch() / m["out"], ignore_errors=True)
        base = str(parent) if parent is not None else base_snapshot(env)
        rcs = {}
        for cmd in cmds[1:]:
            name = recorded(cmd)
            rc = run([base if c == "<base snapshot>" else c for c in cmd], env, gate=name is None)
            if name:
                rcs[name] = rc
        done = {"run_stage": "merge", "of": args.of, "ok": True, "merged": str(scratch() / m["out"]), "recorded_exit": rcs}
        if args.of == "r4_sft":
            start = time.monotonic()
            compare = cw_compare(source, scratch() / m["out"])
            WALL.append(["cw_compare", round(time.monotonic() - start, 1)])
            record = scratch() / f"{m['out']}.compare.json"
            record.write_text(json.dumps({**compare, "wall_s": WALL}, indent=1) + "\n")
            done.update(cw_compare=compare, compare_record=str(record), wall_s=WALL)
        if args.of in ("dose3_sft", "brier_fit"):  # beside the original run's values, reported and never gated
            done.update(compare_record=compare_ba4(args.of, source, scratch() / m["out"], scratch() / f"{m['out']}.compare.json"))
        if args.of in ("vj3_sft", "vj3_fit", "rft1_sft", "rft1_fit", *SOUP2_FITS):  # likewise, beside the arm's original runs
            done.update(compare_record=compare_vj3(args.of, source, scratch() / m["out"], scratch() / f"{m['out']}.compare.json"))
        print(json.dumps(done))
        return 0
    if args.stage == "env_grpo":
        require(check_data(ROOT, ("grpo_data",)))
        merged = scratch() / MERGES["sft"]["out"]
        if args.init == "merged" and not (merged / "config.json").is_file():
            raise StageError(f"no merged checkpoint at {merged}: run the merge stage first")
        served_check(merged if args.init == "merged" else None)
        cfg_path = ROOT / (args.config or ENV_GRPO_CONFIG)
        import yaml

        cfg = yaml.safe_load(cfg_path.read_text())
        fields = load_card(args.card) if args.card else {}
        steps = next((s.split("=", 1)[1] for s in args.sets if s.startswith("max_steps=")), None)
        out_dir = ROOT / cfg["output_dir"]
        out_dir.mkdir(parents=True, exist_ok=True)
        (out_dir / RUN_RECORD).write_text(json.dumps({
            "config": cfg_path.relative_to(ROOT).as_posix(), "init": args.init,
            "card": {"path": args.card, "sha256": sha256(Path(args.card)), "fields": fields} if args.card else None,
            "sets": args.sets, "max_steps": int(steps if steps is not None else fields.get("max_steps", cfg["max_steps"])),
        }, indent=1) + "\n")
    if args.stage in ("brier_fit", "vj3_fit", "rft1_fit", *SOUP2_FITS):  # the check, then the fit on the GPU the trainer owns; its record sits beside the adapter
        for cmd in cmds:
            run(cmd, env)
        print(json.dumps({"run_stage": args.stage, "ok": True, "out": str(ckpt(MERGES[args.stage]["adapters"]))}))
        return 0
    if args.stage in ("r4_sft", "dose3_sft", "vj3_sft", "rft1_sft"):  # the base download timed on its own, outside the trainer's wall
        run(cmds[0], env)
        base_snapshot(env)
        run(cmds[1], env)
        record = scratch() / f"{args.stage.replace('_', '-')}.wall.json"
        record.parent.mkdir(parents=True, exist_ok=True)
        record.write_text(json.dumps({"wall_s": WALL}, indent=1) + "\n")
        print(json.dumps({"run_stage": args.stage, "ok": True, "wall_s": WALL, "wall_record": str(record)}))
        return 0
    for cmd in cmds:
        run(cmd, env)
    print(json.dumps({"run_stage": args.stage, "ok": True}))
    return 0


if __name__ == "__main__":
    sys.exit(main())
