#!/usr/bin/env python
"""The LR arms' drift monitor and the merge rounding readout (lead, 2026-12-02).

    drift.py kl --base-id <hub id> --adapters s20=<dir>,s40=<dir>,... --probe probe.jsonl --template <jinja> \
        [--fold-last] [--ref-device cuda:0 --cand-device cuda:1]

Policy KL against init. The arms train LoRA from base, so init is the same model with its adapters disabled, read in
the same load. Nothing is snapshotted at a resume, so a resumed run can't silently measure KL against step 10.
- Probe: a fixed file of base-sampled replies (prompt and completion), shared by both arms and every step.
- Measure: exact full-vocabulary KL per completion token, computed in fp32 log-softmax.
- Directions: KL(policy||init), the RL penalty direction, and KL(init||policy).
- Prompt and padding positions never count.
- The zero-delta row (the first adapter with every lora_B zeroed) is the floor, and must read exactly 0.

``--fold-last`` adds the merge rounding readout for the last adapter; ``--fold-each`` for every adapter, each folded
into the base copy afresh (every fold rewrites the same target set from the unmodified base weights):
- per module: the fp32 delta s*B@A against what survives the bf16 fold bf16(W + delta) - W, as the relative residual
  and the projected fraction kept;
- on the probe: the adapter's effect on target-token logprobs that the folded model keeps, merged vs unmerged.

``--fold-round sr`` (with ``--fold-each``) folds with the rollout push's stochastic rounding instead of the cast
(halo_env/fold_round.py, seeded per module by (``--fold-step``, "<LoRA layer path>.base_layer.weight"), the trainer's
own parameter name), ``--fold-draws`` times at consecutive steps: each draw's readout, and the effect kept by the mean
target logprob over the draws. The default, ``rne``, is the cast, and its output is unchanged.

Pure math is in kl_rows / fold_stats / effect_rows; drift_selftest.py checks them and the model path on a tiny model.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))


def _sha(path: Path) -> str:
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def kl_rows(torch, la, lb, start: int, chunk: int = 256) -> dict:
    """Summed KL(a||b) and KL(b||a) over the positions that predict completion tokens (``start`` = the first completion
    token's index; position i predicts token i+1), chunked so no full-vocabulary fp32 copy of a long row is held."""
    n = la.shape[0]
    ab = ba = 0.0
    for s0 in range(max(start - 1, 0), n - 1, chunk):
        s1 = min(s0 + chunk, n - 1)
        pa = torch.log_softmax(la[s0:s1].float(), -1)
        pb = torch.log_softmax(lb[s0:s1].to(la.device).float(), -1)
        ab += (pa.exp() * (pa - pb)).sum().item()
        ba += (pb.exp() * (pb - pa)).sum().item()
        del pa, pb
    return {"kl_ab": ab, "kl_ba": ba, "tokens": max(n - 1 - max(start - 1, 0), 0)}


def target_logps(torch, logits, ids: list[int], start: int):
    """Next-token logprobs of the completion tokens (fp32)."""
    pos = slice(start - 1, len(ids) - 1)
    lp = torch.log_softmax(logits[pos].float(), -1)
    tgt = torch.tensor(ids[start:], device=logits.device)[:, None]
    return lp.gather(-1, tgt)[:, 0]


def effect_rows(torch, lp0, lpu, lpm) -> dict:
    """The adapter's effect on target logprobs (unmerged vs base), what the fold loses (merged vs unmerged), and the
    fraction kept: 1 - mean|lpm - lpu| / mean|lpu - lp0|."""
    effect = (lpu - lp0).abs().mean().item()
    residual = (lpm.to(lpu.device) - lpu).abs().mean().item()
    return {"effect": effect, "residual": residual, "kept": (1.0 - residual / effect) if effect > 0 else None}


def _fold_round():
    """halo_env's rounding kernel, the one the push uses (beside this file's folder in the repo and in the container)."""
    for root in (HERE.parent / "halo_env", HERE / "halo_env"):
        if (root / "halo_env" / "fold_round.py").is_file() and str(root) not in sys.path:
            sys.path.insert(0, str(root))
    from halo_env import fold_round

    return fold_round


def fold_stats(torch, w, a, b, scaling: float, seed: int | None = None) -> dict:
    """One module's bf16 fold: delta = scaling * B@A in fp32; kept = bf16(W + delta) - W. ``lost`` = ||kept - delta|| /
    ||delta|| (0: the fold keeps the whole delta, 1: as if it kept nothing), ``kept_proj`` = <kept, delta> / ||delta||^2,
    ``zeroed`` = share of entries with a nonzero delta that the fold rounds away entirely. With ``seed``, the one
    rounding is the push's stochastic rounding with that seed instead of the cast."""
    delta = scaling * (b.float() @ a.float())
    wf = w.float()
    if seed is None:
        folded = (wf + delta).to(w.dtype)
    else:
        if w.dtype != torch.bfloat16:
            raise ValueError(f"stochastic rounding folds to bf16 only, and this weight is {w.dtype}")
        folded = _fold_round().to_bf16(torch, wf + delta, "sr", seed)
    kept = folded.float() - wf
    dn = delta.norm().item()
    nz = delta != 0
    return {"delta_norm": dn, "lost": (kept - delta).norm().item() / dn if dn else None,
            "kept_proj": (kept * delta).sum().item() / dn**2 if dn else None,
            "zeroed": ((kept == 0) & nz).sum().item() / max(nz.sum().item(), 1), "folded": folded}


def quantiles(xs: list[float]) -> dict:
    xs = sorted(x for x in xs if x is not None)
    if not xs:
        return {}
    q = lambda p: xs[min(int(p * (len(xs) - 1) + 0.5), len(xs) - 1)]  # noqa: E731
    return {"n": len(xs), "min": xs[0], "p10": q(0.1), "median": q(0.5), "p90": q(0.9), "max": xs[-1],
            "mean": sum(xs) / len(xs)}


def lora_layers(model, name: str):
    """(module path, LoRA layer) for every layer carrying adapter ``name``."""
    from peft.tuners.lora import LoraLayer

    for path, mod in model.named_modules():
        if isinstance(mod, LoraLayer) and name in mod.lora_A:
            yield path, mod


def zero_adapter(model, src: str, dst: str) -> None:
    """``dst``: a copy of adapter ``src`` with every lora_B zeroed (the floor: it adds exact zeros)."""
    cfg = model.peft_config[src]
    model.add_adapter(dst, cfg)
    for _, mod in lora_layers(model, src):
        mod.lora_A[dst].weight.data.copy_(mod.lora_A[src].weight.data)
        mod.lora_B[dst].weight.data.zero_()


def push_seed(step: int, path: str) -> int:
    """The push's seed for the LoRA layer at ``path`` at trainer step ``step`` (fold_push seeds by the trainer's
    parameter name, which is the layer's base weight)."""
    return _fold_round().seed_for(step, f"{path}.base_layer.weight")


def fold_into(torch, peft_model, name: str, cand, prefix: str = "base_model.model.", sr_step: int | None = None) -> dict:
    """Fold adapter ``name`` into ``cand`` (a separate copy of the base) as bf16(W + s*B@A); per-module stats. With
    ``sr_step``, rounded as the push rounds at that trainer step."""
    per = {}
    for path, mod in lora_layers(peft_model, name):
        target = cand.get_submodule(path[len(prefix):] if path.startswith(prefix) else path)
        st = fold_stats(torch, mod.base_layer.weight.data, mod.lora_A[name].weight.data, mod.lora_B[name].weight.data,
                        float(mod.scaling[name]), seed=None if sr_step is None else push_seed(sr_step, path))
        target.weight.data.copy_(st.pop("folded").to(target.weight.device))
        per[path] = st
    return per


def prompt_ids(enc) -> list[int]:
    """Token ids from apply_chat_template(tokenize=True): a list, or a mapping (BatchEncoding is a UserDict, so
    list() of it would be its keys)."""
    return list(enc["input_ids"] if hasattr(enc, "keys") else enc)


def read_probe(path: str) -> list[dict]:
    rows = [json.loads(ln) for ln in Path(path).read_text().splitlines() if ln.strip()]
    for r in rows:
        if not all(type(i) is int for i in r["ids"]) or not 0 < r["start"] < len(r["ids"]):
            raise ValueError(f"probe row {r.get('id')}: ids must be ints and start inside them ({r['ids'][:3]}...)")
    return rows


def run_kl(torch, peft_model, adapters: list[str], probe: list[dict], ref_device: str, cand=None,
           cand_device: str | None = None) -> dict:
    """KL against init (adapters disabled) for every adapter in ``adapters`` plus the zero-delta floor, over the probe
    rows ({"ids", "start"}); with ``cand`` (a base copy the last adapter was folded into), the effect kept."""
    floor = f"{adapters[0]}__zero"
    zero_adapter(peft_model, adapters[0], floor)
    names = [floor, *adapters]
    sums = {n: {"kl_policy_init": 0.0, "kl_init_policy": 0.0, "tokens": 0} for n in names}
    per_row, effects = [], []
    peft_model.eval()
    with torch.no_grad():
        for row in probe:
            ids, start = row["ids"], row["start"]
            t = torch.tensor([ids], device=ref_device)
            with peft_model.disable_adapter():
                l0 = peft_model(input_ids=t).logits[0]
            rec = {"id": row.get("id"), "tokens": len(ids) - start}
            for n in names:
                peft_model.set_adapter(n)
                lu = peft_model(input_ids=t).logits[0]
                k = kl_rows(torch, lu, l0, start)
                sums[n]["kl_policy_init"] += k["kl_ab"]
                sums[n]["kl_init_policy"] += k["kl_ba"]
                sums[n]["tokens"] += k["tokens"]
                rec[n] = {"kl_policy_init": k["kl_ab"] / max(k["tokens"], 1)}
                if cand is not None and n == adapters[-1]:
                    rec["fold"] = _row_effect(torch, l0, lu, cand(input_ids=t.to(cand_device)).logits[0], ids, start, k)
                    effects.append(rec["fold"])
                del lu
            del l0
            per_row.append(rec)
    out = {"floor_adapter": floor, "per_token": {
        n: {"kl_policy_init": s["kl_policy_init"] / max(s["tokens"], 1),
            "kl_init_policy": s["kl_init_policy"] / max(s["tokens"], 1), "tokens": s["tokens"]} for n, s in sums.items()},
        "rows": per_row}
    if effects:
        out["effect_kept"] = effect_summary(effects)
    return out


def _row_effect(torch, l0, lu, lm, ids: list[int], start: int, k: dict) -> dict:
    e = effect_rows(torch, target_logps(torch, l0, ids, start), target_logps(torch, lu, ids, start),
                    target_logps(torch, lm, ids, start))
    km = kl_rows(torch, lu, lm, start)
    e["kl_unmerged_merged_per_token"] = km["kl_ab"] / max(km["tokens"], 1)
    e["kl_unmerged_init_per_token"] = k["kl_ab"] / max(k["tokens"], 1)
    return e


def effect_summary(effects: list[dict]) -> dict:
    eff = sum(e["effect"] for e in effects) / len(effects)
    res = sum(e["residual"] for e in effects) / len(effects)
    return {"mean_effect": eff, "mean_residual": res, "kept": 1.0 - res / eff if eff else None,
            "kept_by_row": quantiles([e["kept"] for e in effects]),
            "kl_unmerged_merged_per_token": quantiles([e["kl_unmerged_merged_per_token"] for e in effects]),
            "kl_unmerged_init_per_token": quantiles([e["kl_unmerged_init_per_token"] for e in effects])}


def run_effect(torch, peft_model, name: str, probe: list[dict], ref_device: str, cand, cand_device: str,
               logps: list | None = None) -> dict:
    """The effect kept for adapter ``name`` alone, ``cand`` holding the base with only ``name`` folded. ``logps``, when
    given, collects each row's target logprobs (base, unmerged, folded) on the CPU."""
    rows = []
    peft_model.eval()
    with torch.no_grad():
        for row in probe:
            ids, start = row["ids"], row["start"]
            t = torch.tensor([ids], device=ref_device)
            with peft_model.disable_adapter():
                l0 = peft_model(input_ids=t).logits[0]
            peft_model.set_adapter(name)
            lu = peft_model(input_ids=t).logits[0]
            lm = cand(input_ids=t.to(cand_device)).logits[0]
            e = _row_effect(torch, l0, lu, lm, ids, start, kl_rows(torch, lu, l0, start))
            rows.append({"id": row.get("id"), **e})
            if logps is not None:
                logps.append(tuple(target_logps(torch, x, ids, start).float().cpu() for x in (l0, lu, lm)))
            del lm
            del l0, lu
    return {"effect_kept": effect_summary(rows), "rows": rows}


def fold_each(torch, peft_model, names: list[str], cand, probe: list[dict], ref_device: str, cand_device: str,
              sr_steps: list[int] | None = None) -> dict:
    """Every adapter folded into ``cand`` in turn, each from the base: fold_into rewrites each target from the base
    layer's (never modified) weight, so a fold leaves no trace of the one before as long as every adapter targets the
    same modules, which is checked. With ``sr_steps``, each adapter is folded once per step with the push's stochastic
    rounding: ``draws`` holds each one-push readout, ``effect_kept_of_mean`` the effect kept by the mean target logprob
    over the draws (what the rounding keeps in expectation), and the top-level readout is the first draw's."""
    out, targets = {}, None
    for n in names:
        draws, means = [], None
        for step in sr_steps or [None]:
            per = fold_into(torch, peft_model, n, cand, sr_step=step)
            if targets is None:
                targets = set(per)
            elif set(per) != targets:
                raise RuntimeError(f"adapter {n} folds other modules than {names[0]}: the copy would not be base + {n}")
            logps = None if step is None else []
            one = {"summary": fold_summary(per), "modules": per,
                   **run_effect(torch, peft_model, n, probe, ref_device, cand, cand_device, logps=logps)}
            if step is None:
                out[n] = one
                break
            draws.append({"step": step, "summary": one["summary"], "effect_kept": one["effect_kept"]})
            means = [lp[2].clone() for lp in logps] if means is None else [m + lp[2] for m, lp in zip(means, logps)]
            if len(draws) == 1:
                out[n], first = one, logps
        if sr_steps:
            rows = [effect_rows(torch, lp0, lpu, m / len(draws)) for (lp0, lpu, _), m in zip(first, means)]
            eff = sum(r["effect"] for r in rows) / len(rows)
            res = sum(r["residual"] for r in rows) / len(rows)
            out[n].update(rounding="sr", draws=draws, effect_kept_of_mean={
                "draws": len(draws), "mean_effect": eff, "mean_residual": res, "kept": 1.0 - res / eff if eff else None})
    return out


def fold_summary(per: dict) -> dict:
    by_kind: dict[str, list] = {}
    for path, st in per.items():
        by_kind.setdefault(path.rsplit(".", 1)[-1], []).append(st)
    return {"modules": len(per), "lost": quantiles([s["lost"] for s in per.values()]),
            "kept_proj": quantiles([s["kept_proj"] for s in per.values()]),
            "zeroed": quantiles([s["zeroed"] for s in per.values()]),
            "lost_by_kind": {k: quantiles([s["lost"] for s in v]) for k, v in sorted(by_kind.items())}}


def kl(args) -> dict:
    from functools import partial

    import torch
    from peft import PeftModel

    from halo.checkpoint.tools import adapter_merge as am

    pairs = [a.split("=", 1) for a in args.adapters.split(",")]
    probe = read_probe(args.probe)
    res: dict = {"probe_sha256": _sha(Path(args.probe)), "probe_rows": len(probe),
                 "adapters": {n: str(p) for n, p in pairs}, "estimator": __doc__.split("\n\n")[2].strip()}
    # Loaded as chain_check's logits record does: the base through the class the adapter's keys address, Halo's own
    # adapter load (its key coverage check), then every named adapter on that model; the merged copy in the same class.
    load = partial(am.load_task_base_model, task="causal_lm", dtype=torch.bfloat16, device_map=args.ref_device,
                   num_labels=am.DEFAULT_NUM_LABELS)
    base = am.load_base_for_adapter(pairs[0][1], args.base_id, load, excuse_task_head=False, log=print)
    model = am.apply_adapter(pairs[0][1], base.model, adapter_processor=am.load_processing_class(pairs[0][1]),
                             base_processor=am.load_processing_class(args.base_id), log=print)
    first = model.active_adapter if isinstance(model.active_adapter, str) else model.active_adapters[0]
    for n, p in pairs:
        model.load_adapter(p, adapter_name=n)
    if first not in dict(pairs):
        model.delete_adapter(first)
    assert isinstance(model, PeftModel)
    res["text_only"] = base.text_only
    res["adapter_sha256"] = {n: _sha(Path(p) / "adapter_model.safetensors") for n, p in pairs}
    res["lora_modules"] = {n: sum(1 for _ in lora_layers(model, n)) for n, _ in pairs}
    cand = None
    if getattr(args, "fold_each", False):
        if args.fold_last:
            raise SystemExit("--fold-each folds every adapter, the last included; give one of the two")
        cand = am.load_task_base_model(args.base_id, "causal_lm", torch.bfloat16, args.cand_device,
                                       am.DEFAULT_NUM_LABELS, text_only=base.text_only)
        cand.eval()
        sr_steps = None
        if getattr(args, "fold_round", "rne") == "sr":
            if args.fold_draws < 1 or args.fold_step < 0:
                raise SystemExit("--fold-round sr needs --fold-draws >= 1 and --fold-step >= 0")
            sr_steps = list(range(args.fold_step, args.fold_step + args.fold_draws))
            res["fold_round"] = {"rounding": "sr", "steps": sr_steps, "kernel_sha256": _sha(Path(_fold_round().__file__))}
        res["folds"] = fold_each(torch, model, [n for n, _ in pairs], cand, probe, args.ref_device, args.cand_device,
                                 sr_steps=sr_steps)
        cand = None
    elif getattr(args, "fold_round", "rne") != "rne":
        raise SystemExit("--fold-round sr is a --fold-each readout; --fold-last and the plain KL run fold with the cast")
    if args.fold_last:
        cand = am.load_task_base_model(args.base_id, "causal_lm", torch.bfloat16, args.cand_device,
                                       am.DEFAULT_NUM_LABELS, text_only=base.text_only)
        cand.eval()
        per = fold_into(torch, model, pairs[-1][0], cand)
        res["fold"] = {"adapter": pairs[-1][0], "summary": fold_summary(per), "modules": per}
    res.update(run_kl(torch, model, [n for n, _ in pairs], probe, args.ref_device, cand, args.cand_device))
    return res


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    k = sub.add_parser("kl")
    k.add_argument("--base-id", required=True)
    k.add_argument("--adapters", required=True, help="name=dir,... in step order; the last is folded with --fold-last")
    k.add_argument("--probe", required=True)
    k.add_argument("--fold-last", action="store_true")
    k.add_argument("--fold-each", action="store_true", help="the fold readout for every adapter, each from the base")
    k.add_argument("--fold-round", choices=("rne", "sr"), default="rne",
                   help="with --fold-each: rne (the cast, the default) or sr (the push's stochastic rounding)")
    k.add_argument("--fold-step", type=int, default=0, help="with --fold-round sr: the first trainer step to seed by")
    k.add_argument("--fold-draws", type=int, default=1, help="with --fold-round sr: draws, at consecutive steps")
    k.add_argument("--ref-device", default="cuda:0")
    k.add_argument("--cand-device", default="cuda:1")
    k.add_argument("--out", required=True)
    args = ap.parse_args(argv)
    res = kl(args)
    Path(args.out).write_text(json.dumps(res, indent=1))
    print("DRIFT " + json.dumps({"per_token": res["per_token"], "fold": (res.get("fold") or {}).get("summary"),
                                 "effect_kept": res.get("effect_kept"),
                                 "folds": {n: {"summary": f["summary"], "effect_kept": f["effect_kept"],
                                               **({"draws": [d["effect_kept"]["kept"] for d in f["draws"]],
                                                   "effect_kept_of_mean": f["effect_kept_of_mean"]}
                                                  if "draws" in f else {})}
                                           for n, f in (res.get("folds") or {}).items()}}), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
