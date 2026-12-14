"""Fit-slot trainer for EXACT-BRIER-CAL: a LoRA on DOSE3 under ``brier_loss``, one GPU, on the twin trainer's pieces.

Reused from ``twin_train`` unchanged: ``attach_lora`` (r64/a128 on q,k,v,o,gate,up,down, gradient checkpointing),
``load_parent`` (Halo's loader, bf16, the VLM layout), ``lora_key_problems``, ``params_digest``, ``answer_logits``
(each row's last real position, right padded), ``retention_row`` and ``retention_part`` (Halo's SFT tokenization and
completion mask, the row's token-mean CE at weight ``w_ret / n_ret``), ``lr_at`` (warmup then cosine), ``Preflight``
and ``project`` (BUDGET-STOP after 3 real steps). What is new here is only the unit of a step:

- **Items, whole.** A step takes ``items_per_step`` items (by ``sha256(version|order|epoch|item id)``; ids carry no
  target), every rotation of each in the same forward: micro-batches hold whole items of one arity, at most
  ``micro_rows`` rotation rows. The retention rows are spread over the epoch's steps by the same kind of hash.
- **Reference.** Before the first update, DOSE3's legal-letter probabilities on every rotation row are read ONCE from
  the same model with the adapter disabled (bit-for-bit DOSE3), digested into the receipt and reused by every epoch;
  the anchor uses the clear items' (a second build refuses).
- **Train read.** The same pass after the fit (adapter on) gives the train items' mean Brier, rotation-flip count
  and argmax-at-gold counts before and after: counts on train rows only, recorded, never a bar.
- **Letter drift** (lead 12-06, a diagnostic, never a gate): :data:`HOLDOUT_N` train items, the lowest
  ``sha256(version|holdout|id)``, are kept out of the fit; each letter's mean predicted probability on their rotation
  rows is recorded before (DOSE3) and after the fit, beside the same on the trained items.
- **Stops.** A non-finite loss or the slot deadline is INCOMPLETE: stop before the next update, nothing saved.
"""
from __future__ import annotations

import hashlib
import json
import math
import time
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Callable

import torch

import brier_loss as bl
import twin_train as tt

VERSION = "brier-cal-v1"
LETTERS = "ABCDEFGHIJKLMNOPQRSTUVWXYZ"
HOLDOUT_N = 32  # train items kept out of the fit for the letter-drift diagnostic (lead 12-06; not a gate)


class BrierRefused(ValueError):
    """The fit's inputs are not what the objective needs: nothing trains."""


@dataclass(frozen=True)
class FitCfg:
    epochs: int = 2
    learning_rate: float = 1.0e-4  # twin's audited LoRA rate (§2.4's 5e-6 is a full-fine-tune rate)
    warmup_steps: int = 4
    items_per_step: int = 16  # 38 steps per epoch over 605 items
    micro_rows: int = 20  # rotation rows per forward (whole items of one arity)
    seed: int = 42
    lora_r: int = 64
    lora_alpha: int = 128
    targets: tuple[str, ...] = tt.TARGETS
    max_grad_norm: float = 1.0
    ref_batch: int = 20
    gradient_checkpointing: bool = True
    loss: bl.BrierCfg = field(default_factory=bl.BrierCfg)


def h(*parts) -> str:
    return tt.h(*parts)


def split_holdout(items: list[dict], n: int = HOLDOUT_N) -> tuple[list[dict], list[dict]]:
    """(trained, held out): the ``n`` items with the lowest ``sha256(version|holdout|id)`` are held out."""
    held = set(sorted((it["id"] for it in items), key=lambda i: (h(VERSION, "holdout", i), i))[:n])
    return [it for it in items if it["id"] not in held], [it for it in items if it["id"] in held]


def letter_means(items: list[dict], probs: dict[str, list[float]]) -> dict[str, float]:
    """Each letter's mean predicted probability over the rotation rows where it is legal."""
    acc: dict[str, list[float]] = {}
    for it in items:
        for r in it["rows"]:
            for lab, p in zip(r["labels"], probs[r["id"]]):
                acc.setdefault(lab, []).append(p)
    return {lab: round(sum(v) / len(v), 6) for lab, v in sorted(acc.items())}


def cfg_for(items: list[dict], retention: list[dict], loss_over: dict | None = None, **over) -> FitCfg:
    """The recipe with the loss denominators set to this fit's counts (fit refuses any other); ``loss_over`` sets loss
    weights (BRIER-ANCHOR-4: w_kl), never the denominators."""
    loss_over = dict(loss_over or {})
    if {"n_items", "n_clear", "n_ret"} & set(loss_over):
        raise ValueError(f"loss_over sets a denominator: {sorted(loss_over)}")
    loss = bl.BrierCfg(n_items=len(items), n_clear=sum(bool(it["clear"]) for it in items), n_ret=len(retention),
                       **loss_over)
    return FitCfg(loss=loss, **over)


# ---------------------------------------------------------------------------------------------------- schedule


def schedule(item_ids: list[str], retention_ids: list[str], cfg: FitCfg) -> list[dict]:
    """Every optimizer step of the fit: its epoch, item ids and retention row ids."""
    steps = []
    for e in range(cfg.epochs):
        order = sorted(item_ids, key=lambda i: (h(VERSION, "order", e, i), i))
        chunks = [order[i:i + cfg.items_per_step] for i in range(0, len(order), cfg.items_per_step)]
        ret = sorted(retention_ids, key=lambda i: (h(VERSION, "retention", e, i), i))
        by_step: list[list[str]] = [[] for _ in chunks]
        for j, rid in enumerate(ret):
            by_step[j * len(chunks) // len(ret)].append(rid)
        steps += [{"epoch": e, "items": c, "retention": r} for c, r in zip(chunks, by_step)]
    return steps


def micro_batches(item_ids: list[str], by_id: dict, micro_rows: int) -> list[list[str]]:
    """Whole items, one (arity, n_rows) shape per micro-batch, at most ``micro_rows`` rows (an item larger than that alone)."""
    out = []
    shapes = sorted({(by_id[i]["arity"], len(by_id[i]["rows"])) for i in item_ids})
    for k, r in shapes:
        cur, n = [], 0
        for i in (x for x in item_ids if by_id[x]["arity"] == k and len(by_id[x]["rows"]) == r):
            if cur and n + r > micro_rows:
                out.append(cur)
                cur, n = [], 0
            cur.append(i)
            n += r
        if cur:
            out.append(cur)
    return out


def step_tokens(st: dict, seqs: dict[str, list[int]], ret_seqs: dict, by_id: dict, cfg: FitCfg) -> int:
    """Tokens one step forwards and backwards: each micro-batch's rows at its longest row, plus each retention row."""
    n = 0
    for mb in micro_batches(st["items"], by_id, cfg.micro_rows):
        rows = [seqs[r["id"]] for i in mb for r in by_id[i]["rows"]]
        n += len(rows) * max(len(r) for r in rows)
    return n + sum(len(ret_seqs[r][0]) for r in st["retention"])


# ---------------------------------------------------------------------------------------------------- batches


def letter_tensors(items: list[dict], letter_ids: dict[str, int], device, *, allow_fixed_labels: bool = False) -> dict[str, torch.Tensor]:
    """[I, R, S] label token ids, masks and perms, and [I, S] targets, [I] clear and anchor flags, for whole items of one shape."""
    k = items[0]["arity"]
    r_n = len(items[0]["rows"])
    valid_r = (r_n == k) or (allow_fixed_labels and r_n == 1)
    if not valid_r or any(it["arity"] != k or len(it["rows"]) != r_n for it in items):
        raise BrierRefused("a micro-batch mixes arities or holds a partial item")
    ids = torch.tensor([[[letter_ids[x] for x in r["labels"]] for r in it["rows"]] for it in items], device=device)
    perm = torch.tensor([[r["perm"] for r in it["rows"]] for it in items], device=device)
    return {"letter_ids": ids, "letter_mask": torch.ones_like(ids, dtype=torch.bool), "perm": perm,
            "y": torch.tensor([it["y"] for it in items], device=device, dtype=torch.float32),
            "clear": torch.tensor([bool(it["clear"]) for it in items], device=device),
            "anchor": torch.tensor([bool(it.get("anchor", True)) for it in items], device=device)}


def item_batch(model, items: list[dict], seqs, ref: dict | None, letter_ids, pad_id, device, *, allow_fixed_labels: bool = False) -> dict:
    """One micro-batch's Brier batch (``brier_loss``'s keys): every row of every item in one forward."""
    rows = [r for it in items for r in it["rows"]]
    logits = tt.answer_logits(model, [seqs[r["id"]] for r in rows], pad_id, device)
    i, r_n = len(items), len(items[0]["rows"])
    b = {"logits": logits.reshape(i, r_n, -1), **letter_tensors(items, letter_ids, device, allow_fixed_labels=allow_fixed_labels)}
    if ref is not None:
        b["ref_p"] = torch.tensor([[ref[r["id"]] for r in it["rows"]] for it in items], device=device,
                                  dtype=logits.dtype)
    return b


@torch.no_grad()
def letter_probs(model, items: list[dict], seqs, letter_ids, pad_id, device, batch: int) -> dict[str, list[float]]:
    """Each rotation row's legal-letter probabilities (the judge's renormalized label mass), by row id."""
    out = {}
    rows = [(it, r) for it in items for r in it["rows"]]
    for j in range(0, len(rows), batch):
        chunk = rows[j:j + batch]
        logits = tt.answer_logits(model, [seqs[r["id"]] for _, r in chunk], pad_id, device)
        for n, (_it, r) in enumerate(chunk):
            ids = torch.tensor([letter_ids[x] for x in r["labels"]], device=device)
            p = bl.legal_softmax(logits[n:n + 1], ids[None], torch.ones(1, len(ids), dtype=torch.bool, device=device))
            out[r["id"]] = [float(x) for x in p[0]]
    return out


class ReferenceCache:
    """DOSE3's legal-letter probabilities on every rotation row, read ONCE per run with the adapter disabled."""

    def __init__(self):
        self.values: dict[str, list[float]] | None = None
        self.receipt: dict | None = None

    def build(self, model, items, seqs, letter_ids, pad_id, device, batch: int) -> dict:
        if self.values is not None:
            raise BrierRefused("the DOSE3 reference was already built in this run; it is never rebuilt")
        t = time.monotonic()
        with model.disable_adapter():
            self.values = letter_probs(model, items, seqs, letter_ids, pad_id, device, batch)
        self.receipt = {"rows": len(self.values), "sha256": tt.ref_digest(self.values), "passes": 1,
                        "forward_tokens": sum(len(seqs[r["id"]]) for it in items for r in it["rows"]),
                        "s": round(time.monotonic() - t, 3)}
        return self.receipt


def train_read(items: list[dict], probs: dict[str, list[float]]) -> dict:
    """Counts over the train items from one pass of letter probabilities: mean Brier, items whose argmax option
    differs between rotations, and rotation rows whose argmax is the gold letter, apart for clear and unclear."""
    out = {"brier_mean": 0.0, "flip_items": 0, "rows": 0, "clear_rows_at_gold": 0, "unclear_rows_at_gold": 0,
           "clear_rows": 0, "unclear_rows": 0}
    for it in items:
        picks = set()
        for r in it["rows"]:
            p = probs[r["id"]]
            y = [it["y"][q] for q in r["perm"]]
            out["brier_mean"] += sum((a - b) ** 2 for a, b in zip(p, y))
            top = max(range(len(p)), key=lambda s: p[s])
            picks.add(r["perm"][top])
            kind = "clear" if it["clear"] else "unclear"
            out[f"{kind}_rows"] += 1
            if r.get("gold_letter") is not None:
                out[f"{kind}_rows_at_gold"] += int(r["labels"][top] == r["gold_letter"])
            out["rows"] += 1
        out["flip_items"] += int(len(picks) > 1)
    out["brier_mean"] = round(out["brier_mean"] / max(1, out["rows"]), 6)
    return out


# ---------------------------------------------------------------------------------------------------- fit


def fit(model, items: list[dict], retention: list[dict], cfg: FitCfg, *, render_prompt: Callable,
        render_retention: Callable, letter_ids: dict[str, int], pad_id: int, device, slot_start: float, ttl_s: float,
        out_dir: Path | None, preflight: tt.Preflight | None = None, peak_bytes: Callable[[], int] = lambda: 0,
        clock: Callable[[], float] = time.monotonic, log: Callable = print, processing_class=None,
        holdout: list[dict] = ()) -> dict:
    """Train ``model`` (a PEFT model on DOSE3) on the items. Returns the receipt; ``status`` COMPLETE (adapter saved to
    ``out_dir``), INCOMPLETE (deadline or a non-finite loss) or BUDGET-STOP (the preflight's projection)."""
    if out_dir is not None and processing_class is None:
        raise BrierRefused("an adapter is saved with its tokenizer: pass processing_class with out_dir")
    n_clear = sum(bool(it["clear"]) for it in items)
    if (cfg.loss.n_items, cfg.loss.n_clear, cfg.loss.n_ret) != (len(items), n_clear, len(retention)):
        raise BrierRefused(f"loss denominators {cfg.loss.n_items}/{cfg.loss.n_clear}/{cfg.loss.n_ret} are not the "
                           f"fit's {len(items)} items / {n_clear} clear / {len(retention)} retention rows")
    if len({it["id"] for it in items} | {it["id"] for it in holdout}) != len(items) + len(holdout):
        raise BrierRefused("an item id repeats, or a held-out item is trained")
    deadline = slot_start + ttl_s
    rec: dict = {"version": VERSION, "cfg": json.loads(json.dumps(asdict(cfg))), "items": len(items), "clear": n_clear,
                 "retention_rows": len(retention), "status": None, "error": None, "steps": [], "seed": cfg.seed}
    seqs = {r["id"]: render_prompt(r["prompt"]) for it in (*items, *holdout) for r in it["rows"]}
    ret_seqs = {r["id"]: render_retention(r) for r in retention}
    by_id = {it["id"]: it for it in items}
    plan = schedule(list(by_id), list(ret_seqs), cfg)
    toks = [step_tokens(st, seqs, ret_seqs, by_id, cfg) for st in plan]
    rec.update({"steps_per_epoch": math.ceil(len(items) / cfg.items_per_step), "total_steps": len(plan),
                "schedule_sha256": hashlib.sha256(json.dumps(plan, sort_keys=True).encode()).hexdigest(),
                "tokens": {"item_rows": sum(len(v) for v in seqs.values()),
                           "retention": sum(len(s) for s, _ in ret_seqs.values()),
                           "retention_labelled": sum(sum(x != bl.IGNORE for x in lab) for _, lab in ret_seqs.values()),
                           "per_step": toks}})
    rec["lora_init_sha256"] = tt.params_digest(model)
    model.train()
    cache = ReferenceCache()
    rec["reference"] = cache.build(model, items, seqs, letter_ids, pad_id, device, cfg.ref_batch)
    ref = cache.values
    rec["train_read_before"] = train_read(items, ref)
    drift: dict = {"holdout_items": len(holdout), "trained": {"before": letter_means(items, ref)}}
    if holdout:
        with model.disable_adapter():
            hb = letter_probs(model, list(holdout), seqs, letter_ids, pad_id, device, cfg.ref_batch)
        drift["holdout"] = {"before": letter_means(holdout, hb), "read_before": train_read(list(holdout), hb)}
    rec["letter_drift"] = drift
    params = [p for p in model.parameters() if p.requires_grad]
    opt = torch.optim.AdamW(params, lr=cfg.learning_rate, betas=(0.9, 0.999), eps=1e-8, weight_decay=0.0)
    measured = []
    for i, st in enumerate(plan):
        if clock() > deadline:
            rec.update(status="INCOMPLETE", error=f"deadline before step {i + 1} of {len(plan)}")
            break
        if preflight is not None and i == preflight.steps:
            pj = tt.project(preflight, elapsed_s=clock() - slot_start, measured=measured, remaining_tokens=toks[i:],
                            ttl_s=ttl_s)
            pj["peak_bytes"] = int(peak_bytes())
            rec["preflight"] = pj
            why = []
            if pj["projected_attempt_h100_s"] > preflight.cap_h100_s:
                why.append(f"projected attempt {pj['projected_attempt_h100_s']} H100-s > cap {preflight.cap_h100_s}")
            if pj["projected_fit_wall_s"] > ttl_s:
                why.append(f"projected fit {pj['projected_fit_wall_s']} s > slot TTL {ttl_s}")
            if pj["peak_bytes"] > preflight.max_peak_bytes:
                why.append(f"peak memory {pj['peak_bytes']} B > {preflight.max_peak_bytes}")
            if why:
                rec.update(status="BUDGET-STOP", error="; ".join(why))
                break
        t_step = clock()
        lr = tt.lr_at(i, len(plan), cfg)
        for g in opt.param_groups:
            g["lr"] = lr
        parts = {"brier": 0.0, "rot": 0.0, "kl": 0.0, "retention": 0.0}
        finite = True
        for mb in micro_batches(st["items"], by_id, cfg.micro_rows):
            chunk = [by_id[x] for x in mb]
            loss, p = bl.brier_objective(
                item_batch(model, chunk, seqs, ref, letter_ids, pad_id, device, allow_fixed_labels=cfg.loss.allow_fixed_labels),
                cfg.loss,
            )
            if not bool(torch.isfinite(loss)):
                finite = False
                break
            loss.backward()
            for k in ("brier", "rot", "kl"):
                parts[k] += float(p[k].detach())
        for rid in st["retention"] if finite else []:
            loss = tt.retention_part(model, *ret_seqs[rid], cfg.loss, device)
            if not bool(torch.isfinite(loss)):
                finite = False
                break
            loss.backward()
            parts["retention"] += float(loss.detach())
        if not finite:
            rec.update(status="INCOMPLETE", error=f"non-finite loss at step {i + 1}: stopped, no retry")
            opt.zero_grad(set_to_none=True)
            break
        gnorm = float(torch.nn.utils.clip_grad_norm_(params, cfg.max_grad_norm))
        opt.step()
        opt.zero_grad(set_to_none=True)
        s = clock() - t_step
        measured.append({"step": i + 1, "s": s, "tokens": toks[i]})
        row = {"step": i + 1, "epoch": st["epoch"], "lr": lr, "grad_norm": gnorm, **parts, "loss": sum(parts.values()),
               "tokens": toks[i], "s": round(s, 3), "item_ids": st["items"], "retention_ids": st["retention"]}
        rec["steps"].append(row)
        log(json.dumps({k: v for k, v in row.items() if k not in ("item_ids", "retention_ids")}))
    if rec["status"] is None:
        rec["status"] = "COMPLETE" if len(rec["steps"]) == len(plan) else "INCOMPLETE"
    rec["complete"] = rec["status"] == "COMPLETE"
    rec["loss_curve"] = [r["loss"] for r in rec["steps"]]
    if rec["complete"]:
        model.eval()
        after = letter_probs(model, items, seqs, letter_ids, pad_id, device, cfg.ref_batch)
        rec["train_read_after"] = train_read(items, after)
        drift["trained"]["after"] = letter_means(items, after)
        if holdout:
            ha = letter_probs(model, list(holdout), seqs, letter_ids, pad_id, device, cfg.ref_batch)
            drift["holdout"].update(after=letter_means(holdout, ha), read_after=train_read(list(holdout), ha))
    rec["peak_bytes"] = int(peak_bytes())
    rec["fit_s"] = round(clock() - slot_start, 1)
    if rec["complete"] and out_dir is not None:
        out_dir.mkdir(parents=True, exist_ok=False)
        model.save_pretrained(str(out_dir))
        processing_class.save_pretrained(str(out_dir))
        rec["adapter_sha256"] = {p.name: hashlib.sha256(p.read_bytes()).hexdigest()
                                 for p in sorted(out_dir.iterdir()) if p.is_file() and p.name.startswith("adapter_")}
        rec["adapter_digest"] = tt.params_digest(model)
        rec["lora_modules"] = sum(1 for n, _ in model.named_modules() if n.endswith("lora_A.default"))
    return rec


# ---------------------------------------------------------------------------------------------------- GPU smoke


def smoke_model(vocab_size: int, dtype: torch.dtype = torch.bfloat16, seed: int = 0):
    """A tiny random Qwen3.5 (the twin test's shape) with the parent's vocabulary, for :func:`fit_smoke`."""
    import transformers as T

    c = T.Qwen3_5TextConfig(vocab_size=vocab_size, hidden_size=32, intermediate_size=64, num_hidden_layers=4,
                            num_attention_heads=4, num_key_value_heads=2, head_dim=8, linear_num_value_heads=4,
                            linear_num_key_heads=2, linear_key_head_dim=8, linear_value_head_dim=8,
                            linear_conv_kernel_dim=4, max_position_embeddings=65536, tie_word_embeddings=False,
                            layer_types=["linear_attention", "linear_attention", "linear_attention", "full_attention"])
    torch.manual_seed(seed)
    return T.Qwen3_5ForCausalLM(c).to(dtype)


def smoke_items(items: list[dict], per_arity: int = 2) -> tuple[list[dict], list[dict]]:
    """The first ``per_arity`` items of each (arity, n_rows) shape by id, and the next one held out."""
    train, held = [], []
    for k, r_n in sorted({(it["arity"], len(it["rows"])) for it in items}):
        of_k = sorted((it for it in items if it["arity"] == k and len(it["rows"]) == r_n), key=lambda it: it["id"])
        train += of_k[:per_arity]
        held += of_k[per_arity:per_arity + 1]
    return train, held[:1]


def fit_smoke(model, items: list[dict], retention: list[dict], *, render_prompt: Callable, render_retention: Callable,
              letter_ids: dict[str, int], pad_id: int, device, processing_class, out_dir: Path) -> dict:
    """The real :func:`fit` (reference, held-out drift, Brier/KL/rotation micro-batches, retention rows, the after
    read and the adapter save) for one step on ``model`` (a tiny random stand-in) on ``device``: the canary's check
    that every tensor of the loop is on the slot's device before the parent is ever loaded. ``ok`` iff COMPLETE with
    finite losses and an adapter saved."""
    train, held = smoke_items(items)
    ret = list(retention[:2])
    cfg = cfg_for(train, ret, epochs=1, items_per_step=len(train), micro_rows=8, lora_r=4, lora_alpha=8,
                  warmup_steps=1, ref_batch=4)
    peft = tt.attach_lora(model.to(device), cfg)
    t = time.monotonic()
    try:
        rec = fit(peft, train, ret, cfg, render_prompt=render_prompt, render_retention=render_retention,
                  letter_ids=letter_ids, pad_id=pad_id, device=device, slot_start=t, ttl_s=1e9, out_dir=out_dir,
                  log=lambda s: None, processing_class=processing_class, holdout=held)
    except Exception as e:  # noqa: BLE001 - the canary reports it, nothing trains for real
        import traceback

        return {"ok": False, "error": repr(e)[:500], "traceback": traceback.format_exc()[-3000:]}
    curve = rec.get("loss_curve") or []
    out = {"status": rec.get("status"), "error": rec.get("error"), "items": len(train), "holdout": len(held),
           "arities": sorted({it["arity"] for it in train}), "retention": len(ret), "steps": len(rec["steps"]),
           "loss_curve": curve, "adapter_files": sorted(rec.get("adapter_sha256") or {}),
           "drift_after": "after" in rec["letter_drift"].get("holdout", {}), "s": round(time.monotonic() - t, 1)}
    out["ok"] = bool(rec.get("complete") and curve and all(math.isfinite(x) for x in curve) and out["adapter_files"]
                     and out["drift_after"])
    return out
