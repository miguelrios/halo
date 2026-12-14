"""BRIER-ANCHOR-4-HARD-CLEAR (results/headroom/HARD-CLEAR.md sec. 1 at f5308c5b and aea6a96c; lead 12-06): BA4's build
with two coupled changes and nothing else. The rows: a hash-picked half of BA4's trained clear items whose gold label is
in a ``between`` pair of ``hard.needs.json`` carry an admitted hard definite text of the same question and gold label
(``recipe/qwen3.8-27b/brier/hardclear.rows.jsonl``, ``hard_clear_apply``' build), and those items are marked ``anchor:
false``. The loss: the clear KL anchor's mask is ``clear & anchor`` (:data:`LOSS_OVER`, ``brier_loss.BrierCfg.anchor_mask``),
so a swapped item keeps its Brier and rotation terms and leaves the anchor; no denominator moves (n_items 605, n_clear
404). The claim's diff against BA4's committed claim is the rows sha256 and ``loss.anchor_mask`` and nothing else
(:data:`EXPECTED_DIFF`). :data:`ROWS_SHA` stays None, and every claim is refused, until the rows are built from the
admitted texts and committed with their manifest. Cost as BA4 (same item count): BA4's slot constants, priced from BA4's
observed build (:data:`BUDGET_BASIS`). No claim before the pre-check reads GO and the lead says GO (:data:`SKIP`); the
readers are named by the lead (:data:`ROLES`, all UNASSIGNED here). Nothing launches on import.

BRIER-ANCHOR-4 (lead 12-06 08:3xZ, research/peers/rungs/judge-side-analysis.md §4): BRIER-CAL-1's build byte for
byte with one variable changed, the clear anchor's weight w_kl 1.0 -> 4.0 (:data:`LOSS_OVER`); the claim carries the
recipe's diff against BRIER-CAL-1's committed claim and refuses any other difference. Cap 1.2 H100-h on H100!, priced
from BRIER-CAL-1's observed build (:data:`BUDGET_BASIS`). Pre-registered (:data:`SCREEN`, :data:`SKIP`): a free in-fit
screen read by outw-rev2 from the committed fit record, then BRIER-CAL-1's Rule A reader and bars (outw-rev2). The
builder reads the fit's outputs no further than rc and paths.

BRIER-CAL-1 (lead 12-06, neon-push-0125n.md §2.4): one variable on SFT-DOSE3, an exact 1-token Brier LoRA,
fit and folded onto DOSE3 in one H100! slot, then the 17-item GATE probe. Nothing launches on import.

    modal run modal_launch/brier_modal.py::canary_brier                     (real Modal: .remote on every slot, H100!)
    python -B modal_launch/brier_modal.py claim <preflight.txt>              (writes the claim; commit it, add -f)
    modal run --detach modal_launch/brier_modal.py::bake_brier --tag <tag> --progress-marker
    python -B modal_launch/brier_modal.py preflight | probe-line <record> | score <record>

- **the parent**: SFT-DOSE3, merged-sft-s51@7fd3dc2c, by its merge record (c64dbe38, sha256 0c758537) through
  ``dose3_dpo_modal.parent_pin`` / ``dose3_core`` at HEAD and at its commit. In the container its volume directory is
  hashed against the record's file map before the fit, before the fold and after it
  (``bake_train.volume_parent_problems``). DOSE3 is also the KL anchor's reference (the adapter off) and the fold base.
- **the rows**: ``recipe/qwen3.8-27b/brier/v1.rows.jsonl`` (:data:`ROWS_SHA`, ``brier_rows``' build, through
  ``brier_preflight`` on the host with 0 problems): 605 train-world judge items at every rotation plus DOSE3's own 383
  training rows for retention. In the container the judge-position check runs again on every rotation row with DOSE3's
  own tokenizer and the served template, before the model loads.
- **the fit**: ``brier_train.fit`` (twin's trainer pieces, ``brier_loss``'s objective), lr 1e-4, r64/a128, 2 epochs;
  the three-step preflight BUDGET-STOPs a projection over the slot cap. The adapter's recorded base is DOSE3's
  volume directory, no revision (the fold refuses any other).
- **the fold**: ``bake_train._chain`` onto DOSE3's directory with the fit's adapter tensors; the child is
  ``bake/<tag>/merged``, its serving pin the merged files'.
- **the GPU**: ``H100!`` (no H200 placement); the slot records nvidia-smi and refuses before anything else unless the
  device is one H100.
- **the probe** (host side, :func:`probe_line` / :func:`score_probe`): the committed 17-item GATE adoption session
  (manifest 9ba1232f, scorer f2515568) on the child, on HALO_MODAL_GPU ``H100!`` with the serving container's device
  recorded; PASS iff adopted >= :data:`PROBE_BAR` (14) of 17, else DISCARD. The scorer's own word is recorded, never
  read.
- **price** (:data:`PRICE`): one H100 for at most :data:`TIMEOUT_MIN` minutes.
"""

from __future__ import annotations

import gc
import json
import os
import re
import shutil
import subprocess
import sys
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
WORK = HERE.parent
sys.path.insert(0, str(HERE))
import bake_train as bt  # noqa: E402
import dose3_dpo_modal as ddm  # noqa: E402  (DOSE3's pin and its record checks)
import opd_pairs_modal as opm  # noqa: E402  (the progress marker)

MODEL = ddm.MODEL
ARM = "BRIER-ANCHOR-4-HARD-CLEAR"
LABEL = "brier-anchor-4-hard-clear"
TAG_FORM = r"[0-9]{8}-[0-9]{6}-brier-anchor-4-hard-clear-Qwen3\.8-27B"
OUT = "results/bakeoff/Qwen-Qwen3.8-27B/brier-anchor-4-hard-clear-child"
# BA4's loss with one line: the KL anchor's keep-mask is clear & anchor (brier_loss term (ii)); w_kl stays 4.0
LOSS_OVER = {"w_kl": 4.0, "anchor_mask": "clear & anchor"}
VARIANT_OF = {"arm": "BRIER-ANCHOR-4", "claim_commit": "4d6e92b1",
              "claim": "results/bakeoff/Qwen-Qwen3.8-27B/brier-anchor-4-child/launch-20261206-090752-brier-anchor-4-Qwen3.8-27B.claim",
              "record_commit": "8bc64bb9",
              "record": "results/bakeoff/Qwen-Qwen3.8-27B/brier-anchor-4-child/brier__20261206-090752-brier-anchor-4-Qwen3.8-27B.json"}
# The rows (by sha256) and the loss mask; the counts are BA4's, so no loss denominator moves
ROWS = "recipe/qwen3.8-27b/brier/hardclear.rows.jsonl"
# None until hard_clear_apply.py build has run on the admitted texts and the rows and manifest are committed
ROWS_SHA: str | None = None
ROWS_MANIFEST = "recipe/qwen3.8-27b/brier/hardclear.rows-manifest.json"
EXPECTED_DIFF = {"loss.anchor_mask": [None, "clear & anchor"],
                 "rows": ["702de78b293c50b6a93d9e80d8fcbf8758aac2397acff8373b1539e4b2832e14", ROWS_SHA]}
# BA4's pre-registered in-fit screen, inherited unchanged (HARD-CLEAR sets none of its own yet; the lead may replace it before any claim)
SCREEN = {"text": "held-out clears >= 85/86 AND unclears >= 31/46, else DISCARD, with no probe and no read",
          "field": "fit.letter_drift.holdout.read_after", "clear_rows_at_gold_min": 85, "clear_rows": 86,
          "unclear_rows_at_gold_min": 31, "unclear_rows": 46,
          "basis": "DOSE3 before 86/86 and 20/46, BRIER-CAL-1 after 81/86 and 41/46 (record cde5d1ce); unclear bar = "
                   "floor + 0.5 x (BRIER-CAL-1 - floor) = 30.5, rounded up"}
SKIP = ("no claim and no launch until the pre-check (HARD-CLEAR.md sec. 2 at f5308c5b: n >= 200 admitted hard clear texts "
        "and f_hard >= 0.095, at least 19 of 200) is scored by its reader and reads GO, and the lead says GO for the GPU arm")
ROLES = {"build": "UNASSIGNED", "screen": "UNASSIGNED", "rule_a_read": "UNASSIGNED"}  # the lead names all three before any claim (write_claim)
GPU = "H100!"  # pinned: Modal may place a plain "H100" request on an H200
TIMEOUT_MIN = 72  # one H100: 1.2 H100-h (4,320 H100-s), the slot's cap (fit + fold); BA4's (ADDENDUM-1: build as BA4)
CHAIN_RESERVE_S = 900  # the fold's share: BA4's chain took 251.0 s on this slot shape (3.6x kept)
FIT_TTL_S = TIMEOUT_MIN * 60 - CHAIN_RESERVE_S - 120  # 3,300 s from slot start; BA4's fit ended at 2,183.5 s
PRICE = ("BA4's build on the same items, steps, recipe and slot (record 8bc64bb9, one H100!): hash 69.5 s, load "
         "22.1 s, fit 2,085.6 s, chain 251.0 s, total 2,680.9 s = 0.74 H100-h; the swapped texts keep the item count and "
         "the 72 steps; cap 72 min x 1 = 1.2 H100-h, about 1.6x observed")
# What priced the cap: BA4's completed build, observed (not projected); BRIER-CAL-1's projection is why the guard is off.
BUDGET_BASIS = {"record": VARIANT_OF["record"], "record_commit": VARIANT_OF["record_commit"],
                "app": "ap-mSsW9f9ydeBz6uDALcPzmj",
                "wall_s": {"hash_parent": 69.5, "load": 22.1, "fit": 2085.6, "chain": 251.0, "total": 2680.9},
                "fit_s_from_slot_start": 2183.5, "peak_bytes": 73366765568, "total_steps": 72,
                "schedule_sha256": "c84743452d8be1b12d047276048848b8aef4b0cd9d3b13f2f8e4814ffa8ea53f",
                "brier_cal_1_preflight_projection": {"record_commit": "cde5d1ce", "projected_attempt_h100_s": 7515,
                                                     "observed_total_s": 2900.7},
                "cap_h100_s": 4320, "cap_by": "ADDENDUM-1 sec. 2 at f518e492 (build as BA4: lead 08:3xZ's 1.2 H100-h)"}
# The three-step projection guard (twin_train.Preflight) priced BRIER-CAL-1's own completed build at 7,515 H100-s
# against an observed 2,900.7 s: at this cap it would BUDGET-STOP a build that finishes. It is off here; the bounds are
# the fit's deadline FIT_TTL_S (INCOMPLETE, nothing saved) and the slot's timeout, together at most 1.2 H100-h.
PROJECTION_GUARD = None
PROGRESS_PREFIX = "brier-anchor-4-hard-clear"
# Earlier launches of this arm, each read nowhere (no resume; a new claim and tag per launch)
SUPERSEDED: dict = {}
MARKER = "<|im_start|>assistant\n"
PROBE_BAR = 14  # adopted of 17 (lead 12-06): >= 14 PASS, else DISCARD; the scorer's word is not read
PROBE_OUT = f"{OUT}/probe-adopt"
PROBE_CLAIM = f"{OUT}/probe/launch-{ARM}.claim"
RECORD_FORM = re.escape(OUT) + rf"/brier__({TAG_FORM})\.json"
CLAIM_FORM = re.escape(OUT) + rf"/launch-({TAG_FORM})\.claim"
# The read (lead 12-06): Rule A, frozen in neon-push-0145n.md §1, pinned here before any count exists.
READ_RULE = {"path": "research/peers/neon-push-0145n.md", "section": "1",
             "sha256": "79d777d8ef8c4c4b384d2c45cb08343d5f79ec3a388a02ff69f8be234c65c0bf"}
SOURCES = ("brier_modal", "brier_train", "brier_loss", "brier_rows", "brier_preflight", "twin_train", "twin_loss",
           "twin_control", "twin_rule", "drift", "calib_tok", "witness_pilot", "dose3_dpo_modal", "dose3_dpo_data",
           "gate_pairs_modal", "gate_pairs_v2_modal", "gate_pairs_v2_fence", "opd_pairs_modal", "bake_train",
           "chain_check", "witness_manifest", "witness_oracle", "witness_views")
BASE_IMAGE_SOURCES = ("grpo_modal", "proc_tree")  # bake_image already carries these (a test: the closure is covered)
ENTRY_IMPORTS = ("torch", "transformers", "peft", "halo.checkpoint.tools.adapter_merge", "halo.data.chat_render",
                 "halo.data.completion_spans", "halo.data.turn_markers")
IMAGE = bt.bake_image.add_local_python_source(*SOURCES)

Refused = ddm.Refused
sha256 = ddm.sha256
_git_blob = ddm._git_blob


def gpu_facts() -> dict:
    """nvidia-smi's devices; ok iff exactly one is visible and it is an H100 (an H200 is not)."""
    got = ddm.gpu_facts()
    got["requested"] = GPU
    ok = got.get("ok") is True and len(got.get("devices") or []) == 1
    got["ok"] = ok
    if not ok:
        got["error"] = got.get("error") or "WRONG_GPU"
    return got


def launch_facts(rows: bytes, read_blob=None) -> dict:
    """The recipe and the counts the launch claim and the fit record carry (lead 12-06): lr, epochs, LoRA shape; the
    items kept, trained and held out, clear and unclear, the rotation and retention rows; and the build's guard drops
    (from the committed rows manifest)."""
    import dataclasses

    import brier_rows as br
    import brier_train as btr

    read_blob = read_blob or _git_blob
    m = json.loads(read_blob("HEAD", ROWS_MANIFEST))
    items, ret = br.read_rows(rows)
    trained, held = btr.split_holdout(items)
    cfg = btr.cfg_for(trained, ret, loss_over=LOSS_OVER)
    return {"recipe": {k: v for k, v in dataclasses.asdict(cfg).items() if k != "targets"},
            "items": {"kept": len(items), "trained": len(trained), "holdout": len(held),
                      "trained_clear": sum(bool(it["clear"]) for it in trained),
                      "trained_unclear": sum(not it["clear"] for it in trained),
                      "rotation_rows_trained": sum(len(it["rows"]) for it in trained), "retention_rows": len(ret)},
            "guard_drops": {k: v for k, v in m["left_out"].items() if k != "guard_ids"}}


def rows_input(read_blob=None) -> bytes:
    """The rows file at HEAD, refused unless it is :data:`ROWS_SHA` and the committed manifest names it."""
    if ROWS_SHA is None:
        raise Refused(f"{ROWS} is not pinned yet: build it from the admitted texts and commit it first")
    read_blob = read_blob or _git_blob
    data = read_blob("HEAD", ROWS)
    if sha256(data) != ROWS_SHA:
        raise Refused(f"{ROWS} at HEAD is not sha256 {ROWS_SHA}")
    m = json.loads(read_blob("HEAD", ROWS_MANIFEST) or b"{}")
    if m.get("rows_sha256") != ROWS_SHA:
        raise Refused(f"{ROWS_MANIFEST} names {m.get('rows_sha256')!r}, not {ROWS_SHA}")
    return data


# ---- in the container -----------------------------------------------------------------------------------------------


def templates() -> tuple[str, str]:
    st = bt.STUDENTS[MODEL]
    return Path(st["served_template"]).read_text(), Path(st["sft_template"]).read_text()


def container_checks(rows: bytes, tok) -> tuple[list[dict], list[dict], dict, list[str]]:
    """The rows read back and the judge-position check on every rotation row with this tokenizer and the served
    template (``brier_preflight``): (items, retention, letter ids, problems)."""
    import brier_preflight as bp
    import brier_rows as br

    items, ret = br.read_rows(rows)
    served, _sft = templates()
    ids = bp.letter_ids(tok, br.LETTERS[:max(it["arity"] for it in items)])
    probs = bp.item_problems(items)
    jp, _lengths = bp.judge_position_problems(items, tok, served, ids)
    return items, ret, ids, probs + jp


def renderers(tok, p_dir: str):
    """The fit's two renderers and the eos ids, as the fit and the canary's GPU smoke both use them: a judge row
    through the served template (generation prompt, thinking off), a retention row through Halo's SFT template."""
    from transformers import AutoConfig, GenerationConfig

    import calib_tok
    import twin_train as tt
    from halo.data.turn_markers import resolve_eos_token_ids

    served, sft = templates()
    tok_sft = __import__("copy").deepcopy(tok)
    tok_sft.chat_template = sft
    try:
        gen = GenerationConfig.from_pretrained(p_dir)
    except OSError:
        gen = None
    eos = resolve_eos_token_ids(tok, AutoConfig.from_pretrained(p_dir), gen)
    return (lambda p: calib_tok.render_ids(tok, served, p, generation_prompt=True, thinking_off=True),
            lambda r: tt.retention_row(tok_sft, r, eos, MARKER, sft), eos)


def gpu_smoke(tok, p_dir: str, items: list[dict], ret: list[dict], letter_ids: dict[str, int]) -> dict:
    """The real fit loop for one step on cuda:0 over real rows with the real renderers, on a tiny random model with
    DOSE3's vocabulary (brier_train.fit_smoke): the canary's check of the training loop's devices and dtypes."""
    import tempfile

    import torch
    from transformers import AutoConfig

    import brier_train as btr

    c = AutoConfig.from_pretrained(p_dir)
    vocab = getattr(c, "text_config", c).vocab_size
    render_prompt, render_retention, _eos = renderers(tok, p_dir)
    with tempfile.TemporaryDirectory() as d:
        return btr.fit_smoke(btr.smoke_model(vocab, torch.bfloat16), items, ret, render_prompt=render_prompt,
                             render_retention=render_retention, letter_ids=letter_ids,
                             pad_id=tok.pad_token_id if tok.pad_token_id is not None else 0, device="cuda:0",
                             processing_class=tok, out_dir=Path(d) / "adapter")


def fit_and_fold(tag: str, parent_record: bytes, rows: bytes, env: dict, gpu_fn=None) -> dict:
    """The container's work: the GPU check, DOSE3's pin and volume directory, the rows and their judge positions, the
    fit, then the fold onto DOSE3 and the child's files."""
    import torch
    from transformers import AutoTokenizer

    import brier_train as btr
    import twin_train as tt

    t0 = time.monotonic()
    res: dict = {"tag": tag, "arm": ARM, "status": "INCOMPLETE", "wall_s": {}}
    if not re.fullmatch(TAG_FORM, tag):
        res["error"] = f"tag {tag!r} is not {TAG_FORM}"
        return res
    res["gpu_facts"] = (gpu_fn or gpu_facts)()
    if not res["gpu_facts"].get("ok"):
        res["error"] = f"the slot's devices: {res['gpu_facts']}"
        return res
    try:
        pin = ddm.dose3_core(parent_record)
    except Refused as e:
        res["error"] = f"parent: {e}"
        return res
    res["parent"] = {"weights": pin["weights"], "record": pin["record"]}
    if sha256(rows) != ROWS_SHA:
        res["error"] = f"the rows are not {ROWS_SHA}"
        return res
    res["rows_sha256"] = ROWS_SHA
    run = Path(bt.CACHE) / "bake" / tag
    try:
        run.parent.mkdir(parents=True, exist_ok=True)
        run.mkdir()  # the attempt directory, claimed exclusively
    except FileExistsError:
        res["error"] = f"the attempt directory bake/{tag} already exists"
        return res
    t = time.monotonic()
    p_dir, problems, found = bt.volume_parent_problems(pin, bt.CACHE)
    res["wall_s"]["hash_parent"] = round(time.monotonic() - t, 1)
    res["parent"]["volume"] = found
    if problems:
        res["error"] = f"DOSE3 on the volume: {problems}"
        return res
    tok = AutoTokenizer.from_pretrained(p_dir)
    items, ret, letter_ids, bad = container_checks(rows, tok)
    res["rows"] = {"items": len(items), "clear": sum(bool(it["clear"]) for it in items), "retention": len(ret),
                   "rotation_rows": sum(len(it["rows"]) for it in items), "letter_ids": letter_ids,
                   "judge_position_problems": len(bad)}
    if bad:
        res["error"] = f"rows in the container: {bad[:5]}"
        return res
    render_prompt, render_retention, eos = renderers(tok, p_dir)
    res["eos_token_ids"] = sorted(eos)
    t = time.monotonic()
    base = tt.load_parent(p_dir, device_map="cuda:0")
    res["wall_s"]["load"] = round(time.monotonic() - t, 1)
    trained, held = btr.split_holdout(items)
    res["rows"].update(trained_items=len(trained), holdout_items=len(held),
                       trained_clear=sum(bool(it["clear"]) for it in trained))
    cfg = btr.cfg_for(trained, ret, loss_over=LOSS_OVER)
    model = tt.attach_lora(base, cfg)
    bad = tt.lora_key_problems(model)
    if bad:
        res["error"] = f"adapter layout: {bad[0]}"
        return res
    pc = model.peft_config["default"]
    res["adapter_base_as_loaded"] = pc.base_model_name_or_path
    pc.base_model_name_or_path, pc.revision = p_dir, None  # the fold requires DOSE3's directory, no revision
    adapter = run / "adapter"
    torch.cuda.reset_peak_memory_stats()
    t = time.monotonic()
    try:
        rec = btr.fit(model, trained, ret, cfg,
                      render_prompt=render_prompt, render_retention=render_retention, letter_ids=letter_ids,
                      pad_id=tok.pad_token_id if tok.pad_token_id is not None else 0, device="cuda:0",
                      slot_start=t0, ttl_s=FIT_TTL_S, out_dir=adapter,
                      preflight=PROJECTION_GUARD,
                      peak_bytes=torch.cuda.max_memory_reserved, processing_class=tok, holdout=held)
    except btr.BrierRefused as e:
        rec = {"status": "INCOMPLETE", "error": f"refused: {e}", "complete": False}
    res["wall_s"]["fit"] = round(time.monotonic() - t, 1)
    res["fit"] = rec
    del model, base
    gc.collect()
    torch.cuda.empty_cache()
    if not rec.get("complete"):
        res["status"] = rec.get("status") or "INCOMPLETE"
        res["error"] = rec.get("error") or f"fit {rec.get('status')}"
        return res
    acfg = json.loads((adapter / "adapter_config.json").read_text())
    res["adapter"] = {"path": str(adapter.relative_to(bt.CACHE)),
                      "adapter_model_sha256": bt._sha(str(adapter / "adapter_model.safetensors")),
                      "adapter_config_sha256": bt._sha(str(adapter / "adapter_config.json")),
                      "base_model_name_or_path": acfg.get("base_model_name_or_path"), "revision": acfg.get("revision")}
    _d, moved, _f = bt.volume_parent_problems(pin, bt.CACHE)
    if moved:
        res["error"] = f"DOSE3 changed between the fit and the fold: {moved}"
        return res
    data = run / "data"
    data.mkdir()
    chain_rows = data / "retention.messages.jsonl"
    chain_rows.write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in ret))
    t = time.monotonic()
    res["chain"] = bt._chain(MODEL, run, str(adapter), str(chain_rows), env, base_dir=p_dir)
    res["wall_s"]["chain"] = round(time.monotonic() - t, 1)
    _d, moved, _f = bt.volume_parent_problems(pin, bt.CACHE)
    if moved:
        res["error"] = f"DOSE3 changed during the fold: {moved}"
        return res
    if not res["chain"].get("ok"):
        res["error"] = f"chain: {res['chain'].get('error')}"
        return res
    if res["chain"].get("adapter_sha256") != res["adapter"]["adapter_model_sha256"]:
        res["error"] = "the chain folded other tensors than the fit's adapter"
        return res
    dest_rel = f"bake/{tag}/merged"
    dest = Path(bt.CACHE) / dest_rel
    shutil.copytree(res["chain"]["merged_dir"], dest)
    shas = {str(f.relative_to(dest)): bt._sha(str(f)) for f in sorted(x for x in dest.rglob("*") if x.is_file())}
    res["merged"] = {"path": dest_rel, "files_sha256": shas, "dir_sha256": bt.dir_digest(shas),
                     "serving_digest": bt.serving_digest(shas)}
    res["child"] = {"weights": dest_rel, "digest": res["merged"]["serving_digest"],
                    "serving": f"{dest_rel}@sha256:{res['merged']['serving_digest']}"}
    res["status"] = "COMPLETE"
    res["wall_s"]["total"] = round(time.monotonic() - t0, 1)
    return res


def canary_body(parent_record: bytes, rows: bytes) -> dict:
    """The slot's no-op (``canary=True``): where it ran and its device, every module the slot imports, DOSE3's
    directory hashed against its record, both templates, and the judge-position check on every rotation row with
    DOSE3's own tokenizer, and the real fit loop for one step on cuda:0 on a tiny random model (gpu_smoke; launch
    031159 died at its first micro-batch on a CPU tensor the CPU tests could not see). DOSE3 never loads onto the GPU
    and nothing is written to the volume."""
    import importlib

    out: dict = {"canary": True, "gpu": GPU, "image_id": os.environ.get("MODAL_IMAGE_ID"),
                 "cache_mounted": Path(bt.CACHE).is_dir(), "gpu_facts": gpu_facts(), "imported": [], "errors": []}
    for name in (*SOURCES, *BASE_IMAGE_SOURCES, *ENTRY_IMPORTS):
        try:
            importlib.import_module(name)
            out["imported"].append(name)
        except Exception as e:  # noqa: BLE001
            out["errors"].append(f"import {name}: {e!r}"[:300])
    try:
        pin = ddm.dose3_core(parent_record)
        t = time.monotonic()
        p_dir, problems, found = bt.volume_parent_problems(pin, bt.CACHE)
        out.update(parent_ok=not problems, parent_problems=problems, parent_found=found,
                   hash_s=round(time.monotonic() - t, 1))
        from transformers import AutoTokenizer

        tok = AutoTokenizer.from_pretrained(p_dir)
        items, ret, ids, bad = container_checks(rows, tok)
        out["rows"] = {"sha256": sha256(rows), "items": len(items), "retention": len(ret), "letter_ids": ids,
                       "judge_position_problems": len(bad), "first_problems": bad[:3]}
        served, sft = templates()
        out["templates"] = {"served_bytes": len(served), "sft_bytes": len(sft)}
        out["fit_smoke"] = gpu_smoke(tok, p_dir, items, ret, ids)
    except Exception as e:  # noqa: BLE001
        out["errors"].append(f"parent/rows: {e!r}"[:500])
    out["ok"] = not out["errors"] and out.get("parent_ok") is True and out["gpu_facts"].get("ok") is True and \
        (out.get("rows") or {}).get("judge_position_problems") == 0 and (out.get("fit_smoke") or {}).get("ok") is True
    return out


@bt.app.function(image=IMAGE, gpu=GPU, volumes={bt.CACHE: bt.volume}, single_use_containers=True,
                 timeout=TIMEOUT_MIN * 60, ephemeral_disk=bt.EPHEMERAL_DISK_MIB)
def brier_remote(tag: str, parent_record: bytes, rows: bytes, work_commit: str, progress: dict | None = None,
                 canary: bool = False) -> dict:
    """The fit and the fold (``canary``: :func:`canary_body`, so the canary calls this slot on its own GPU)."""
    if canary:
        return canary_body(parent_record, rows)
    env = {**os.environ}
    env["PYTHONPATH"] = os.pathsep.join([f"{bt.CODE}/halo_env", env.get("PYTHONPATH", "")]).rstrip(os.pathsep)
    store = None
    if progress is not None:
        import modal

        store = modal.Dict.from_name(opm.PROGRESS_STORE, create_if_missing=True)
    try:
        res = opm.guarded(store, progress, opm._worker_identity() if store is not None else {},
                          lambda: fit_and_fold(tag, parent_record, rows, env), PROGRESS_PREFIX)
    except Exception as e:  # noqa: BLE001
        import traceback

        res = {"tag": tag, "arm": ARM, "status": "INCOMPLETE", "error": repr(e)[:2000],
               "traceback": traceback.format_exc()[-4000:]}
    finally:
        bt.volume.commit()
    res.update(work_commit=work_commit, gpu=GPU, image_id=os.environ.get("MODAL_IMAGE_ID"))
    return res


SLOTS = ("brier_remote",)  # every Modal slot function of this module (the canary .remotes each; a test: Function)


def slot_types() -> dict:
    """Each slot's type under the real modal package (a displaced decorator leaves a plain function)."""
    import modal

    return {n: (type(globals()[n]).__name__, isinstance(globals()[n], modal.Function)) for n in SLOTS}


def canary_problems(got: dict) -> list[str]:
    rem = got.get("remote") or {}
    out = []
    if got.get("slots_are_functions") is not True:
        out.append(f"the slots are not modal Functions: {got.get('slot_types')}")
    if rem.get("ok") is not True:
        out.append(f"the slot's .remote canary: errors {rem.get('errors')}, parent_ok {rem.get('parent_ok')}, "
                   f"gpu {rem.get('gpu_facts')}, rows {rem.get('rows')}")
    if (rem.get("rows") or {}).get("sha256") != ROWS_SHA:
        out.append("the canary read other rows")
    smoke = rem.get("fit_smoke") or {}
    if smoke.get("ok") is not True:
        out.append(f"the fit loop's GPU smoke: {smoke.get('error') or smoke.get('status')} "
                   f"{(smoke.get('traceback') or '')[-600:]}")
    return out


@bt.app.local_entrypoint()
def canary_brier() -> None:
    """``modal run modal_launch/brier_modal.py::canary_brier``: every slot is a modal Function, then .remote on each
    (the fit slot's no-op on its own H100!); exits non-zero unless canary_problems is empty."""
    types = slot_types()
    ddm.parent_pin()
    rows = rows_input()
    got = {"slot_types": types, "slots_are_functions": all(ok for _n, ok in types.values()),
           "app_id": bt.app.app_id}
    got["remote"] = brier_remote.remote("canary", _git_blob("HEAD", ddm.DOSE3_MERGE["path"]), rows, "", None, True)
    d = WORK / OUT
    d.mkdir(parents=True, exist_ok=True)
    stamp = time.strftime("%Y%m%d-%H%M%S", time.gmtime())
    (d / f"canary__{stamp}.json").write_text(json.dumps(got, indent=1, default=str))
    print("BRIER_CANARY " + json.dumps(got, default=str)[:4000])
    bad = canary_problems(got)
    if bad:
        raise SystemExit(f"brier canary: FAILED: {bad}")
    print("brier canary: ok")


def preflight_record(text: str) -> dict:
    """The CPU preflight's last ``PREFLIGHT <json>`` line, refused unless ok on :data:`ROWS_SHA` with 0 problems."""
    line = next((x for x in reversed(text.splitlines()) if x.startswith("PREFLIGHT ")), None)
    if line is None:
        raise Refused("no PREFLIGHT line")
    rec = json.loads(line[len("PREFLIGHT "):])
    if rec.get("ok") is not True or rec.get("problems") or rec.get("rows_sha256") != ROWS_SHA or \
            any(rec.get("counts", {}).values()):
        raise Refused(f"the preflight is not ok on {ROWS_SHA[:12]}: ok {rec.get('ok')}, counts {rec.get('counts')}")
    return {k: rec[k] for k in ("ok", "rows_sha256", "counts", "items", "clear", "rotation_rows", "retention_rows",
                                "prompt_tokens", "retention_tokens", "letter_ids", "templates")}


def flat(d: dict, p: str = "") -> dict:
    out = {}
    for k, v in d.items():
        out.update(flat(v, f"{p}{k}.") if isinstance(v, dict) else {f"{p}{k}": v})
    return out


def variant_diff(recipe: dict, rows_sha: str | None = None, read_blob=None) -> dict:
    """This recipe and rows (``rows``: the rows file's sha256) against :data:`VARIANT_OF`'s committed claim's, key by
    key: {key: [theirs, ours]}; Refused unless it is exactly :data:`EXPECTED_DIFF` (one variable)."""
    read_blob = read_blob or _git_blob
    rows_sha = ROWS_SHA if rows_sha is None else rows_sha  # read at call time: ROWS_SHA is pinned after the build
    claim = json.loads(read_blob(VARIANT_OF["claim_commit"], VARIANT_OF["claim"]))
    theirs = {**flat(claim["recipe"]), "rows": claim["rows_sha256"]}
    ours = {**flat(recipe), "rows": rows_sha}
    diff = {k: [theirs.get(k), ours.get(k)] for k in sorted(set(theirs) | set(ours)) if theirs.get(k) != ours.get(k)}
    if diff != EXPECTED_DIFF:
        raise Refused(f"the recipe differs from {VARIANT_OF['arm']}'s by {diff}, not only {EXPECTED_DIFF}")
    return diff


def write_claim(preflight_text: str, work: Path = WORK) -> Path:
    """Before the launch (rung-2 rule, 02:21Z): the claim with everything but the app id, written exclusively under
    OUT, to be committed (results/ needs add -f) before ``bake_brier --tag <tag>`` runs. The app id is appended at
    launch in its own file (:func:`app_record_path`). Refused first while a reader role is UNASSIGNED."""
    unassigned = sorted(k for k, v in ROLES.items() if v == "UNASSIGNED")
    if unassigned:
        raise Refused(f"roles {unassigned} are UNASSIGNED: the lead names them before any claim")
    pin = ddm.parent_pin()
    rows = rows_input()
    code_commit = bt._clean_commit()
    dirty = bt._dirty(["recipe", "modal_launch", ddm.DOSE3_MERGE["path"]])
    if dirty:
        raise Refused(f"claim from a clean tree; dirty:\n{dirty}")
    tag = time.strftime("%Y%m%d-%H%M%S", time.gmtime()) + f"-{LABEL}-" + MODEL.split("/")[-1]
    if not re.fullmatch(TAG_FORM, tag):
        raise Refused(f"tag {tag!r} is not {TAG_FORM}")
    facts = launch_facts(rows)
    diff = variant_diff(facts["recipe"], rows_sha=sha256(rows))
    claim = {"tag": tag, "arm": ARM, "code_commit": code_commit, "parent": pin["weights"],
             "reference": pin["weights"], "fold_base": pin["weights"], "parent_record": pin["record"],
             "rows": ROWS, "rows_sha256": ROWS_SHA, "cpu_preflight": preflight_record(preflight_text), "gpu": GPU,
             "timeout_min": TIMEOUT_MIN, "cap_h100_h": round(TIMEOUT_MIN / 60, 3), "price": PRICE,
             "budget_basis": BUDGET_BASIS, "supersedes": SUPERSEDED,
             "progress_key": opm.progress_key(tag, PROGRESS_PREFIX), "probe_bar": PROBE_BAR, "read_rule": READ_RULE,
             "adapter_kept": f"bake/{tag}/adapter (unmerged, on the volume, for a later re-fold)",
             "variant_of": VARIANT_OF, "config_diff_vs_variant_of": diff, "screen": SCREEN, "skip": SKIP,
             "roles": ROLES, "projection_guard": "off (BUDGET_BASIS: it priced BRIER-CAL-1's build at 7,515 H100-s)",
             **facts, "utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())}
    path = work / OUT / f"launch-{tag}.claim"
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("x") as f:
        f.write(json.dumps(claim, indent=1, sort_keys=True) + "\n")
    return path


def app_record_path(tag: str) -> Path:
    return WORK / OUT / f"launch-{tag}.app.json"


def committed_claim(tag: str, read_blob=None, changed=None) -> dict:
    """The claim for ``tag`` as committed at HEAD (equal to the file on disk), with HEAD differing from its
    ``code_commit`` only by the claim itself; or Refused."""
    read_blob = read_blob or _git_blob
    rel = f"{OUT}/launch-{tag}.claim"
    if not re.fullmatch(CLAIM_FORM, rel):
        raise Refused(f"{rel!r} is not {CLAIM_FORM}")
    raw = read_blob("HEAD", rel)
    disk = (WORK / rel).read_bytes() if (WORK / rel).is_file() else b""
    if not raw or raw != disk:
        raise Refused(f"{rel} is not committed at HEAD as it stands on disk")
    claim = json.loads(raw)
    if claim.get("tag") != tag or claim.get("rows_sha256") != ROWS_SHA or claim.get("arm") != ARM:
        raise Refused(f"{rel} does not claim {ARM} {tag} on {ROWS_SHA[:12]}")
    if changed is None:
        changed = subprocess.run(["git", "diff", "--name-only", claim["code_commit"], "HEAD"], cwd=WORK,
                                 capture_output=True, text=True).stdout.split()
    if changed != [rel]:
        raise Refused(f"HEAD differs from the claim's code commit {claim['code_commit'][:12]} by {changed}, "
                      f"not only {rel}")
    return claim


@bt.app.local_entrypoint()
def bake_brier(tag: str = "", progress_marker: bool = False) -> None:
    """The fit and fold under the committed claim for ``tag``. Refused before any upload unless --progress-marker is
    set, the claim is committed at HEAD with nothing else changed since its code commit, DOSE3 and the rows are bound,
    and the tree is clean. The app id goes to launch-<tag>.app.json (exclusive) before the remote call."""
    if not progress_marker:
        raise Refused("--progress-marker is required: a killed input Modal re-runs must start nothing")
    claim = committed_claim(tag)
    pin = ddm.parent_pin()
    rows = rows_input()
    work_commit = bt._clean_commit()
    dirty = bt._dirty(["recipe", "modal_launch", ddm.DOSE3_MERGE["path"]])
    if dirty:
        raise Refused(f"run from a clean tree; dirty:\n{dirty}")
    app_id = bt.app.app_id
    if not (isinstance(app_id, str) and app_id.startswith("ap-")):
        raise Refused(f"no running app id ({app_id!r}): the launch binds one")
    app_rec = {"tag": tag, "app_id": app_id, "launch_commit": work_commit,
               "utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())}
    with app_record_path(tag).open("x") as f:
        f.write(json.dumps(app_rec, indent=1, sort_keys=True) + "\n")
    print(f"BRIER_LAUNCH {OUT}/launch-{tag}.claim app {app_id} tag {tag} parent {pin['weights']} "
          f"launch commit {work_commit}", flush=True)
    progress = {"attempt_id": tag, "app_id": app_id, "tag": tag, "key": claim["progress_key"]}
    res = brier_remote.remote(tag, _git_blob("HEAD", ddm.DOSE3_MERGE["path"]), rows, work_commit, progress)
    res["launch_facts"] = {k: claim[k] for k in ("recipe", "items", "guard_drops", "cpu_preflight")}
    res["app"] = app_rec
    d = WORK / OUT
    (d / f"brier__{tag}.json").write_text(json.dumps(res, indent=2, default=str))
    print("BRIER " + json.dumps({k: res.get(k) for k in ("tag", "status", "error", "child", "wall_s", "gpu_facts")},
                                default=str)[:3000])
    if res.get("status") != "COMPLETE":
        raise SystemExit(f"bake_brier: {res.get('status')}: {str(res.get('error'))[:1000]}")


# ---- after the fold (host side): the child, the probe line, the probe's bar -----------------------------------------


def child_of(rel: str, work: Path = WORK) -> dict:
    """The child's pin from bake_brier's committed COMPLETE record at ``rel``, or SystemExit: tag, arm and status; the
    parent DOSE3's pin; the fit COMPLETE on :data:`ROWS_SHA`; the chain onto DOSE3's directory with the fit's adapter
    folded; and the merged files giving the child's own digest (not DOSE3's)."""
    import gate_lines as gl

    m = re.fullmatch(RECORD_FORM, rel)
    if not m:
        raise SystemExit(f"{rel!r} is not {OUT}/brier__<{TAG_FORM}>.json")
    tag = m.group(1)
    raw = gl.committed(rel, work)
    gl._once(rel, work)
    rec = json.loads(raw)
    fit, chain, ad, merged = (rec.get(k) if isinstance(rec.get(k), dict) else {}
                              for k in ("fit", "chain", "adapter", "merged"))
    files = merged.get("files_sha256") if isinstance(merged.get("files_sha256"), dict) else {}
    problems = []
    if rec.get("tag") != tag or rec.get("arm") != ARM or rec.get("status") != "COMPLETE" or rec.get("error"):
        problems.append(f"the record is {rec.get('status')!r} (tag {rec.get('tag')!r}, arm {rec.get('arm')!r})")
    if fit.get("status") != "COMPLETE" or rec.get("rows_sha256") != ROWS_SHA:
        problems.append(f"the fit is {fit.get('status')!r} on rows {rec.get('rows_sha256')!r}")
    if (rec.get("parent") or {}).get("weights") != ddm.DOSE3["serving"]:
        problems.append(f"the parent {(rec.get('parent') or {}).get('weights')!r} is not DOSE3's pin")
    if chain.get("ok") is not True or chain.get("base_dir") != f"{opm.MERGE_MOUNT}/{ddm.DOSE3['weights']}" or \
            chain.get("adapter_sha256") != ad.get("adapter_model_sha256"):
        problems.append("the fold is not a completed chain of the fit's adapter onto DOSE3's directory")
    gf = rec.get("gpu_facts") or {}
    if gf.get("ok") is not True or gf.get("requested") != GPU:
        problems.append(f"the slot's GPU facts are {gf}")
    path = f"bake/{tag}/merged"
    digest = bt.serving_digest(files) if files else None
    if merged.get("path") != path or not files or digest != merged.get("serving_digest") or \
            digest == ddm.DOSE3["digest"] or \
            rec.get("child") != {"weights": path, "digest": digest, "serving": f"{path}@sha256:{digest}"}:
        problems.append(f"the merged files at {merged.get('path')!r} do not give the record's own child pin")
    if problems:
        raise SystemExit(f"{ARM}'s record {rel} is refused: {problems}")
    return {"weights": path, "digest": digest, "serving": f"{path}@sha256:{digest}", "record": rel}


def probe_line(rel: str, work: Path = WORK) -> list[str]:
    """The committed 17-item adoption session (gold, then gate_probe.STEP on the registered manifest) on the child
    into :data:`PROBE_OUT` under the once-only :data:`PROBE_CLAIM`, capped at gate_lines.PROBE_TTL_S from vLLM's
    launch. Run it with HALO_MODAL_GPU=H100! (:func:`probe_env`)."""
    import gate_lines as gl
    import rung4_lines as rl

    sys.path.insert(0, str(WORK / "recipe"))
    import gate_probe as gprobe

    gprobe.registered_manifest(None, WORK)
    x = child_of(rel, work)
    if (work / PROBE_CLAIM).exists() or _git_blob("HEAD", PROBE_CLAIM):
        raise Refused(f"{PROBE_CLAIM} is held: {ARM} is probed once")
    return [*rl._session(x["weights"], f"gold;{gprobe.STEP}", PROBE_OUT), "--ttl-s", str(gl.PROBE_TTL_S),
            "--ttl-from", "launch", "--claim", PROBE_CLAIM]


def probe_env(env: dict | None = None) -> dict:
    """The probe's environment: HALO_MODAL_GPU pinned to H100! (no automatic H200 placement)."""
    return {**(os.environ if env is None else env), "HALO_MODAL_GPU": GPU}


def gpu_problems(session: dict) -> list[str]:
    """The session record's GPU: asked for H100!, and the serving container's nvidia-smi names one H100."""
    g = session.get("gpu_device") if isinstance(session.get("gpu_device"), dict) else {}
    out = []
    if session.get("gpu") != GPU or g.get("requested") != GPU:
        out.append(f"the session asked for {session.get('gpu')!r} (requested {g.get('requested')!r}), not {GPU}")
    name = str(g.get("name") or "")
    if g.get("error") or "devices" in g or "H100" not in name or "H200" in name:
        out.append(f"the serving GPU is {g!r}, not one H100")
    return out


def probe_verdict(got: dict) -> dict:
    """PASS iff ``adopted`` is an int >= :data:`PROBE_BAR` of 17, else DISCARD. The scorer's word is not read."""
    adopted = got.get("adopted")
    ok = isinstance(adopted, int) and not isinstance(adopted, bool) and adopted >= PROBE_BAR
    return {"adopted": adopted, "bar": PROBE_BAR, "of": 17, "n": 17, "verdict": "PASS" if ok else "DISCARD",
            "scorer_word_not_read": got.get("verdict")}


def score_probe(rel: str, work: Path = WORK) -> dict:
    """gate_probe.score (interp_modal.scorer: f2515568, cohort 1's, as SOUP-1 and INTERP-1 score; this tree's
    recipe/gate_probe.py is another file) on the claimed probe output: one snapshot, the session served the child's
    exact string on one H100 asked for as H100!; then :func:`probe_verdict` on the adopted count."""
    import gate_lines as gl
    import interp_modal as im

    gprobe = im.scorer(work)
    x = child_of(rel, work)
    c = gl.launch_claim(ARM, work, out=PROBE_OUT, weights=x["weights"], rel=PROBE_CLAIM)
    snap = gprobe.snapshot(Path(work) / c["out"])
    try:
        sess = json.loads(snap.blob("session"))
    except (ValueError, AttributeError):
        raise gprobe.Incomplete("the probe session record is not readable") from None
    served = (sess.get("serving") or {}).get("weights")
    if served != x["serving"]:
        raise gprobe.Incomplete(f"the session served {served!r}, not the child {x['serving']!r}")
    bad = gpu_problems(sess)
    if bad:
        raise gprobe.Incomplete(f"the probe's GPU: {bad}")
    got = gprobe.score(snap, served, c["session_id"], work)
    return {**got, "arm": ARM, "child": x, "probe": probe_verdict(got), "gpu_device": sess["gpu_device"],
            "scorer": {**im.SCORER, "sha256": gprobe.scorer_sha256}, "launch_claim": {"path": c["claim"], "sha256": c["claim_sha256"], "session_id": c["session_id"]}}


def preflight() -> dict:
    """The host-side checks bake_brier makes before any upload, in this interpreter (the launcher's python)."""
    import importlib

    for m in ("modal", "yaml"):  # the host needs neither halo nor transformers: the slot loads and tokenizes
        importlib.import_module(m)
    pin = ddm.parent_pin()
    rows_input()
    return {"parent": pin["weights"], "rows_sha256": ROWS_SHA, "slot_types": slot_types(), "python": sys.executable}


if __name__ == "__main__":
    if sys.argv[1:] == ["preflight"]:
        print(json.dumps(preflight()))
    elif len(sys.argv) == 3 and sys.argv[1] == "claim":
        print(write_claim(Path(sys.argv[2]).read_text()).relative_to(WORK))
    elif len(sys.argv) == 3 and sys.argv[1] == "score":
        print(json.dumps(score_probe(sys.argv[2]), indent=1, sort_keys=True))
    elif len(sys.argv) == 3 and sys.argv[1] == "probe-line":
        import shlex

        print("modal " + shlex.join(probe_line(sys.argv[2])))
    else:
        raise SystemExit("usage: python -B modal_launch/brier_modal.py preflight | claim <preflight.txt> | "
                         "probe-line <record> | score <record>")
