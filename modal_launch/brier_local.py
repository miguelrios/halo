"""PROPOSED (review 1810a): the BRIER-ANCHOR-4 fit on a local parent, with no Modal, no volume and no receipt.

brier_modal.fit_and_fold fits inside a Modal container: it reads the historical DOSE3 merge receipt, hashes the parent
under the original volume path, and folds there. This is the same fit (the same ``brier_train.fit``, the same loss
weights, rows and renderers) as one local command whose only inputs are the three it is given:

    python3 modal_launch/brier_local.py fit --parent DIR --rows FILE --out DIR [--served-template FILE] [--fit-config FILE]

- ``--parent``: the previous stage's local merge (DOSE3's). It is the fit's base, the KL anchor's reference (the adapter
  off) and, recorded in the adapter, the fold's base. Its files are hashed once into the record as a declared input.
- ``--rows``: the Brier rows, refused unless their sha256 is :data:`ROWS_SHA`.
- ``--out``: receives ``adapter/`` (the fit's adapter, recorded base = the parent directory, no revision) and
  ``fit-record.json``. The fold is ``recipe/run_stage.py merge --of brier_fit``, which folds that adapter onto the
  parent on CPU; nothing here folds.
- ``--fit-config``: another fit's rows pin, loss weights and training settings (:func:`fit_config`; VALID-JEV-3's
  is ``recipe/qwen3.8-27b/vj3_fit.json``). Without it the fit is BA4's, as below.
- ``--served-template``: Halo's served Qwen3.8 chat template (default ``$HALO_ROOT/jinja-templates/qwen3/...``),
  refused unless its sha256 is :data:`SERVED_TEMPLATE_SHA`. The SFT template is this repo's own, refused likewise.

Nothing else is read: the original run's receipts and the BRIER-CAL-1 claim are not inputs (their values are in
``recipe/ba4.py`` as comparison values only). The fit's constants are :data:`LOSS_OVER` (w_kl 4.0) and seed 42, LoRA
dropout 0 (``twin_train.attach_lora``); ``test_brier_local.py`` pins them against ``brier_modal`` and ``recipe/ba4.py``.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import subprocess
import sys
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROWS_SHA = "4cceb4a07082ef81aa0b0822cc60c3961cf5d2a49a9ff7be2af749a162c19622"  # the clean v2 rows (recipe/ba4.py BRIER_ROWS)
LOSS_OVER = {"w_kl": 4.0}
MARKER = "<|im_start|>assistant\n"
SFT_TEMPLATE_PATH = HERE / "templates" / "qwen3.8-sft-thinking-off.jinja"
SFT_TEMPLATE_SHA = "42e807a71276e3cb1c4eef343a2d6ca70fc4f138b0111bd4e0b48d3ab9ee8608"
SERVED_TEMPLATE_SHA = "ccd62a46e6118c63528730cd3e21a738c142ae390ac10566529f08d321ce7d86"
SERVED_TEMPLATE_REL = "jinja-templates/qwen3/qwen3.8-reasoning-effort.jinja"
TTL_S = 6 * 3600.0  # a local run has no slot cap; the fit's own non-finite-loss and deadline guards stay

if str(HERE) not in sys.path:
    sys.path.insert(0, str(HERE))


class Refused(ValueError):
    """An input is not what the fit declares: nothing trains."""


def sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def dir_files(d: Path) -> dict[str, str]:
    """Every file under ``d`` by relative path with its sha256 (the parent, once, as a declared input)."""
    return {str(f.relative_to(d)): sha256_bytes(f.read_bytes()) for f in sorted(x for x in d.rglob("*") if x.is_file())}


def template(path: Path, want: str, what: str) -> str:
    data = path.read_bytes()
    if sha256_bytes(data) != want:
        raise Refused(f"{what} {path} is not sha256 {want}")
    return data.decode()


def renderers(tok, parent: str, served: str, sft: str):
    """The fit's two renderers and the eos ids (brier_modal.renderers, with the templates given): a judge row through
    the served template (generation prompt, thinking off), a retention row through Halo's SFT template."""
    import copy

    from transformers import AutoConfig, GenerationConfig

    import calib_tok
    import twin_train as tt
    from halo.data.turn_markers import resolve_eos_token_ids

    tok_sft = copy.deepcopy(tok)
    tok_sft.chat_template = sft
    try:
        gen = GenerationConfig.from_pretrained(parent)
    except OSError:
        gen = None
    eos = resolve_eos_token_ids(tok, AutoConfig.from_pretrained(parent), gen)
    return (lambda p: calib_tok.render_ids(tok, served, p, generation_prompt=True, thinking_off=True),
            lambda r: tt.retention_row(tok_sft, r, eos, MARKER, sft), eos)


def _nvidia_smi() -> str:
    return subprocess.run(["nvidia-smi", "--query-gpu=index,name,memory.total,driver_version", "--format=csv,noheader,nounits"],
                          capture_output=True, text=True, check=True, timeout=60).stdout


def gpu_facts(device: str, smi=_nvidia_smi, env=None) -> dict:
    """Which device ran the fit: nvidia-smi's index, name, total memory and driver for the device used and for every
    visible one, plus CUDA_VISIBLE_DEVICES. Recorded, never gated (a "H100" slot has been placed on an H200 before, so
    the record has to say). ``ok`` is None for a CPU run, False when nvidia-smi fails or does not list the device."""
    env = os.environ if env is None else env
    facts: dict = {"ok": None, "device": device, "cuda_visible_devices": env.get("CUDA_VISIBLE_DEVICES")}
    if not device.startswith("cuda"):
        return {**facts, "note": "no GPU used"}
    try:
        rows = [[c.strip() for c in line.split(",")] for line in smi().splitlines() if line.strip()]
        visible = [{"index": int(r[0]), "name": r[1], "memory_total_mib": int(r[2]), "driver_version": r[3]} for r in rows]
    except (OSError, ValueError, IndexError, subprocess.SubprocessError) as e:
        return {**facts, "ok": False, "error": f"nvidia-smi: {e}"}
    want = int(device.partition(":")[2] or 0)
    used = next((g for g in visible if g["index"] == want), None)
    if used is None:
        return {**facts, "ok": False, "visible": visible, "error": f"device index {want} is not among nvidia-smi's {[g['index'] for g in visible]}"}
    return {**facts, "ok": True, "used": used, "visible": visible}


def register_gated_backward() -> dict:
    """Register Halo's torch gated chunk backward with fla before the parent loads (``halo launch sft`` does it in
    finalize_loaded_model; this fit loads through transformers, so it does it here). Refuses where fla's dispatch is off,
    which would leave the backward to raise on Hopper. Returns what the record keeps."""
    from fla import backends as fla_backends

    if fla_backends._DISPATCH_DISABLED:
        raise Refused("FLA_DISABLE_BACKEND_DISPATCH=1 bypasses the torch gated backward: unset it to train")
    from halo.kernels.gated_delta_backward import register_torch_gated_backward, uses_torch_gated_backward

    register_torch_gated_backward()
    return {"registered": True, "torch_kernel_used": uses_torch_gated_backward()}


def fit_config(path: str | None, seed: int | None = None) -> dict:
    """The fit's rows pin, loss weights and training settings. None: BA4's (ROWS_SHA, LOSS_OVER, the FitCfg defaults).
    A file (``--fit-config``, e.g. recipe/qwen3.8-27b/vj3_fit.json): its ``arm``, ``rows_sha256``, ``loss_over`` (loss
    weights and ``allow_fixed_labels``, never a denominator) and ``train`` (FitCfg fields), recorded with its sha256."""
    if path is None:
        return {"arm": "BRIER-ANCHOR-4", "rows_sha256": ROWS_SHA, "loss_over": dict(LOSS_OVER), "train": {}}
    data = Path(path).read_bytes()
    try:
        cfg = json.loads(data)
        out = {"arm": str(cfg["arm"]), "rows_sha256": str(cfg["rows_sha256"]), "loss_over": dict(cfg["loss_over"]),
               "train": dict(cfg["train"]), "path": str(path), "sha256": sha256_bytes(data)}
    except (ValueError, KeyError, TypeError) as e:
        raise Refused(f"--fit-config {path}: not a fit config ({type(e).__name__}: {e})") from None
    if {"n_items", "n_clear", "n_ret"} & set(out["loss_over"]):
        raise Refused(f"--fit-config {path}: a loss denominator is set; the fit counts them from the rows")
    if seed is not None:  # --seed: the same fit at another training seed (SOUP-2's five members); recorded
        out["train"] = {**out["train"], "seed": int(seed)}
        out["seed_override"] = int(seed)
    return out


def fit_local(parent: str, rows: bytes, out: Path, *, served: str, sft: str, device: str = "cuda:0",
              tok=None, render=None, letters=None, load=None, ttl_s: float = TTL_S, log=print,
              fit: dict | None = None) -> dict:
    """The fit. ``tok``, ``render`` (prompt and retention renderers), ``letters`` (the letter token ids) and ``load``
    (the parent loader) are seams for the CPU fixture test; the defaults are the real ones. Returns the record, also written to ``out/fit-record.json``."""
    import torch

    import brier_preflight as bp
    import brier_rows as br
    import brier_train as btr
    import twin_train as tt

    t0 = time.monotonic()
    fit = fit or fit_config(None)
    allow = bool(fit["loss_over"].get("allow_fixed_labels"))
    if sha256_bytes(rows) != fit["rows_sha256"]:
        raise Refused(f"the rows are not {fit['rows_sha256']}")
    pdir = Path(parent)
    if not (pdir / "config.json").is_file():
        raise Refused(f"--parent {parent} is not a model directory (no config.json)")
    out.mkdir(parents=True, exist_ok=True)
    if (out / "adapter").exists():
        raise Refused(f"{out / 'adapter'} already exists: one attempt per directory")
    rec: dict = {"arm": fit["arm"], "status": "INCOMPLETE", "wall_s": {}, "rows_sha256": fit["rows_sha256"],
                 "gpu_facts": gpu_facts(device),
                 "parent": {"dir": str(pdir), "files_sha256": dir_files(pdir)}}
    if tok is None:
        from transformers import AutoTokenizer

        tok = AutoTokenizer.from_pretrained(parent)
    items, ret = br.read_rows(rows)
    # BA4's items answer with letters A.. up to the largest arity; with fixed labels allowed the labels are every one
    # the rows use (letters, yes/no, score digits), each checked as one bare token at the answer position
    labels = (sorted({lab for it in items for r in it["rows"] for lab in r["labels"]}) if allow
              else br.LETTERS[:max(it["arity"] for it in items)])
    ids = letters or bp.letter_ids(tok, labels)
    bad = bp.item_problems(items, allow_fixed_labels=allow)
    if render is None:
        render_prompt, render_retention, eos = renderers(tok, parent, served, sft)
        jp, _lengths = bp.judge_position_problems(items, tok, served, ids, allow_fixed_labels=allow)
        bad += jp
    else:
        (render_prompt, render_retention), eos = render, frozenset()
    rec["rows"] = {"items": len(items), "retention": len(ret), "letter_ids": ids, "problems": len(bad)}
    if bad:
        raise Refused(f"rows against this parent's tokenizer: {bad[:5]}")
    rec["eos_token_ids"] = sorted(eos)
    if load is None:  # the real fit: the stock image's backward needs Halo's torch gated backward (recipe/gated_backward_check.py)
        rec["gated_backward"] = register_gated_backward()
    t = time.monotonic()
    base = (load or tt.load_parent)(parent, device_map=device)
    rec["wall_s"]["load"] = round(time.monotonic() - t, 1)
    trained, held = btr.split_holdout(items)
    cfg = btr.cfg_for(trained, ret, loss_over=fit["loss_over"], **fit["train"])
    if fit.get("path"):
        rec["fit_config"] = {k: fit[k] for k in ("path", "sha256", "loss_over", "train", "seed_override") if k in fit}
    model = tt.attach_lora(base, cfg)
    bad = tt.lora_key_problems(model)
    if bad:
        raise Refused(f"adapter layout: {bad[0]}")
    pc = model.peft_config["default"]
    rec["adapter_base_as_loaded"] = pc.base_model_name_or_path
    pc.base_model_name_or_path, pc.revision = str(pdir), None  # the fold requires the parent's directory, no revision
    t = time.monotonic()
    try:
        fit = btr.fit(model, trained, ret, cfg, render_prompt=render_prompt, render_retention=render_retention,
                      letter_ids=ids, pad_id=tok.pad_token_id if tok.pad_token_id is not None else 0, device=device,
                      slot_start=t0, ttl_s=ttl_s, out_dir=out / "adapter", processing_class=tok, holdout=held, log=log,
                      peak_bytes=torch.cuda.max_memory_reserved if torch.cuda.is_available() else (lambda: 0))
    except btr.BrierRefused as e:
        fit = {"status": "INCOMPLETE", "error": f"refused: {e}", "complete": False}
    rec["wall_s"]["fit"] = round(time.monotonic() - t, 1)
    rec["fit"] = fit
    if fit.get("complete"):
        acfg = json.loads((out / "adapter" / "adapter_config.json").read_text())
        rec["adapter"] = {"adapter_model_sha256": sha256_bytes((out / "adapter" / "adapter_model.safetensors").read_bytes()),
                          "base_model_name_or_path": acfg.get("base_model_name_or_path"),
                          "revision": acfg.get("revision"), "lora_dropout": acfg.get("lora_dropout")}
        rec["status"] = "COMPLETE"
    else:
        rec["error"] = fit.get("error") or f"fit {fit.get('status')}"
    rec["wall_s"]["total"] = round(time.monotonic() - t0, 1)
    (out / "fit-record.json").write_text(json.dumps(rec, indent=1, default=str) + "\n")
    return rec


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("cmd", choices=("fit",))
    ap.add_argument("--parent", required=True)
    ap.add_argument("--rows", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--served-template", default="")
    ap.add_argument("--device", default="cuda:0")
    ap.add_argument("--fit-config", default=None, help="a fit config (rows pin, loss weights, training settings); "
                                                        "default BA4's")
    ap.add_argument("--seed", type=int, default=None, help="with --fit-config: the fit's training seed instead of its own")
    args = ap.parse_args(argv)
    served_path = Path(args.served_template or Path(os.environ.get("HALO_ROOT", "")) / SERVED_TEMPLATE_REL)
    try:
        served = template(served_path, SERVED_TEMPLATE_SHA, "the served template")
        sft = template(SFT_TEMPLATE_PATH, SFT_TEMPLATE_SHA, "the SFT template")
        if args.seed is not None and not args.fit_config:
            raise Refused("--seed applies to a --fit-config fit")
        fit = fit_config(args.fit_config, seed=args.seed)
        rec = fit_local(args.parent, Path(args.rows).read_bytes(), Path(args.out), served=served, sft=sft,
                        device=args.device, **({"fit": fit} if args.fit_config else {}))
    except Refused as e:
        print(f"REFUSED: {e}", file=sys.stderr)
        return 2
    print(json.dumps({k: rec.get(k) for k in ("status", "error", "rows_sha256", "wall_s", "adapter")}, default=str))
    return 0 if rec["status"] == "COMPLETE" else 1


if __name__ == "__main__":
    sys.exit(main())
