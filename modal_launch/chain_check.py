"""SFT->GRPO chaining checks (lead E-BAKE14), run in the GRPO container after the streaming merge and before the server.

    python chain_check.py identity --base <base snapshot> --merged <merged dir> --adapter <adapter dir> \
        --served-template <jinja> --sft-template <jinja> --rows <messages.jsonl> [--serve-kwargs JSON]
    python chain_check.py logits --base-id <hub id> --adapter <adapter dir> --merged <merged dir> \
        --sft-template <jinja> --rows <messages.jsonl>
    python chain_check.py weights --base <base snapshot> --merged <merged dir> --adapter <adapter dir>

Each prints one ``CHAIN_IDENTITY {json}`` / ``CHAIN_WEIGHTS {json}`` / ``CHAIN_LOGITS {json}`` line and exits 0 only
when its check passes. identity and weights gate a chained run; logits is recorded and does not gate it (gate call A,
12-02: on Qwen3.8 the bf16 difference between a merged and an unmerged forward exceeds a one-module fault, so no logit
threshold separates the two; results/bakeoff/chain/README.md).

weights. For every LoRA target, the merged tensor against bf16(W + s*B@A) computed in fp32 on CPU from the adapter the
SFT run saved; the rule is at FOLD_REL_MAX below.

identity. Halo's merge ships the adapter's processing class, so the merged dir arrives holding the SFT run's
tokenizer files and the forced SFT template, not the base's. The check records those stored differences, puts the
base's tokenizer, chat template and generation config files back, and gates on:
  - every non-weight top-level file of the base is byte-identical in the merged dir, and no tokenizer/template file
    the base lacks is left behind;
  - the SFT tokenizer (the one the adapter trained with) and the base tokenizer agree: same vocabulary, same special
    tokens, and byte-equal renders with identical token ids under the served template and the SFT template, on the
    first N SFT rows (this is the gate that says putting the base's files back changes nothing the adapter learned);
  - the merged dir's tokenizer renders byte-equal to the base's under the served template.

logits. Reference = base + the adapter applied unmerged, loaded through Halo's own adapter loader (adapter_merge's
load_base_for_adapter + apply_adapter), on cuda:0; candidate = the merged checkpoint on cuda:1. Same input ids
(the first N SFT rows rendered with the SFT template, truncated). Records per row the max |logit| and max |logp|
differences over every position and vocabulary entry, the next-token logp differences, and the adapter's own effect
(base with the adapter disabled vs the reference). Its ``ok`` reports the thresholds below; a chained run records it and
does not stop on it.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import re
import shutil
import sys
import time
from pathlib import Path

# Thresholds the logit record reports against (they gated until gate call A; the self-test's toy cases still sit on
# either side of them). Merged vs base+adapter: mean |next-token logp difference| per row, over all positions and over the
# completion. A bf16 fold rounds W + BA once where the
# unmerged path computes Wx + B(Ax) in bf16, so the two differ by rounding only; 0.02 nats is twice the 0.010-nat
# engine-vs-trainer gap Gemma's weight-sync parity probe already shows between two bf16 implementations of the same
# weights (8571fbc). Set before any chained run; not to be tuned on its result.
MAX_MEAN_TARGET_LOGP_DIFF = 0.02
# The merge must carry the adapter: on the completion tokens, merged-vs-reference must sit well below base-vs-reference
# (the adapter's own effect on the same tokens), or the fold dropped, scaled or garbled part of the delta. bf16 fold
# rounding alone sits near 1% of the effect on the CPU self-test (chain_check_selftest.py).
MAX_FRACTION_OF_ADAPTER_EFFECT = 0.05

WEIGHT_SUFFIXES = (".safetensors", ".bin", ".pt", ".pth", ".gguf")
WEIGHT_INDEX_SUFFIXES = (".safetensors.index.json", ".bin.index.json")
TOKENIZER_FILES = {"tokenizer.json", "tokenizer_config.json", "special_tokens_map.json", "added_tokens.json",
                   "chat_template.jinja", "chat_template.json", "processor_config.json", "preprocessor_config.json",
                   "tokenizer.model", "vocab.json", "merges.txt", "generation_config.json"}
# Documentation the merge copies from the adapter (PEFT writes its own model card as README.md over the base's). No
# loader reads it; it goes back to the base's like the tokenizer files, and the adapter's sha is recorded.
DOC_FILES = {"README.md"}
RESTORE_FILES = TOKENIZER_FILES | DOC_FILES


def _sha(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def _is_weight(name: str) -> bool:
    return name.endswith(WEIGHT_SUFFIXES) or name.endswith(WEIGHT_INDEX_SUFFIXES)


def _aux_files(d: Path) -> dict[str, str]:
    """Top-level non-weight files and their sha256 (symlinks into an HF snapshot resolved)."""
    return {p.name: _sha(p.resolve()) for p in sorted(d.iterdir()) if p.is_file() and not _is_weight(p.name)}


def read_rows(path: str, n: int) -> list[dict]:
    rows = []
    with open(path) as f:
        for line in f:
            if line.strip():
                rows.append(json.loads(line))
            if len(rows) == n:
                break
    return rows


def row_tools(row: dict):
    """The row's tool declarations as Halo's SFT render reads them (conversation.resolve_row_tools: a JSON string is
    decoded), None where it holds none."""
    tools = row.get("tools")
    if isinstance(tools, str):
        tools = json.loads(tools)
    return tools or None


def _render(tok, row: dict, template: str, kwargs: dict, prompt_only: bool) -> dict:
    """One render of a row: the text and its token ids, or the error both tokenizers must then share."""
    messages = row["messages"]
    if prompt_only:
        last = max((i for i, m in enumerate(messages) if m.get("role") == "assistant"), default=len(messages))
        messages = messages[:last]
    try:
        text = tok.apply_chat_template(messages, tools=row_tools(row), chat_template=template,
                                       tokenize=False, add_generation_prompt=prompt_only, **kwargs)
    except Exception as e:  # noqa: BLE001 - recorded; equal only if both sides fail alike
        return {"error": f"{type(e).__name__}: {e}"[:300]}
    return {"text": text, "ids": tok(text, add_special_tokens=False)["input_ids"]}


def compare_renders(tok_a, tok_b, rows: list[dict], template: str, kwargs: dict) -> list[dict]:
    out = []
    for i, row in enumerate(rows):
        for prompt_only in (False, True):
            a, b = _render(tok_a, row, template, kwargs, prompt_only), _render(tok_b, row, template, kwargs, prompt_only)
            rec = {"row": i, "prompt_only": prompt_only, "text_equal": a.get("text") == b.get("text"),
                   "ids_equal": a.get("ids") == b.get("ids"), "n_tokens": len(a.get("ids") or [])}
            if "error" in a or "error" in b:
                rec["errors"] = [a.get("error"), b.get("error")]
                rec["text_equal"] = rec["ids_equal"] = a.get("error") == b.get("error")
            out.append(rec)
    return out


def _vocab_facts(tok) -> dict:
    return {"len": len(tok), "vocab_sha": hashlib.sha256(json.dumps(sorted(tok.get_vocab().items())).encode()).hexdigest(),
            "special": {k: str(v) for k, v in sorted(tok.special_tokens_map.items())},
            "special_ids": {k: getattr(tok, f"{k}_id", None) for k in ("bos_token", "eos_token", "pad_token", "unk_token")},
            "added": sorted((int(k), v.content) for k, v in tok.added_tokens_decoder.items())}


def identity(args) -> dict:
    from transformers import AutoTokenizer

    base, merged, adapter = Path(args.base), Path(args.merged), Path(args.adapter)
    served = Path(args.served_template).read_text()
    sft = Path(args.sft_template).read_text()
    kwargs = json.loads(args.serve_kwargs)
    rows = read_rows(args.rows, args.n)
    res: dict = {"rows_sha256": _sha(Path(args.rows)), "n_rows": len(rows)}

    base_aux = _aux_files(base)
    before = _aux_files(merged)
    # What the merge shipped, file by file, against the base: the differences the restore below removes.
    res["merge_shipped_vs_base"] = {name: ("equal" if before.get(name) == sha else "absent" if name not in before else "differs")
                                    for name, sha in base_aux.items()}
    res["merge_shipped_extra"] = sorted(set(before) - set(base_aux))
    res["adapter_files_vs_base"] = {name: ("equal" if (adapter / name).is_file() and _sha(adapter / name) == base_aux[name]
                                           else "differs" if (adapter / name).is_file() else "absent")
                                    for name in sorted(TOKENIZER_FILES & set(base_aux))}

    # Only tokenizer, template, generation-config and documentation files go back; any other non-weight file the merge
    # changed (a config.json, say) is left as shipped and fails files_identical below.
    res["shipped_doc_sha256"] = {name: before[name] for name in sorted(DOC_FILES & set(before))}
    restored, removed = [], []
    for name, sha in base_aux.items():
        if name in RESTORE_FILES and before.get(name) != sha:
            shutil.copyfile((base / name).resolve(), merged / name)
            restored.append(name)
    for name in res["merge_shipped_extra"]:
        if name in TOKENIZER_FILES:
            (merged / name).unlink()
            removed.append(name)
    res["restored_from_base"], res["removed"] = restored, removed

    after = _aux_files(merged)
    res["files_diff"] = sorted([name for name, sha in base_aux.items() if after.get(name) != sha]
                               + [name for name in set(after) - set(base_aux) if name in TOKENIZER_FILES])
    files_ok = not res["files_diff"]
    res["files_identical"] = files_ok

    tok_base = AutoTokenizer.from_pretrained(str(base))
    tok_adapter = AutoTokenizer.from_pretrained(str(adapter))
    tok_merged = AutoTokenizer.from_pretrained(str(merged))
    vb, va = _vocab_facts(tok_base), _vocab_facts(tok_adapter)
    res["vocab"] = {"base": {k: vb[k] for k in ("len", "vocab_sha", "special_ids")},
                    "adapter_equal": va == vb, "adapter_diff_keys": sorted(k for k in vb if va[k] != vb[k])}
    res["adapter_vs_base_served"] = compare_renders(tok_adapter, tok_base, rows, served, kwargs)
    res["adapter_vs_base_sft"] = compare_renders(tok_adapter, tok_base, rows, sft, {})
    res["merged_vs_base_served"] = compare_renders(tok_merged, tok_base, rows, served, kwargs)
    renders_ok = all(r["text_equal"] and r["ids_equal"] for key in ("adapter_vs_base_served", "adapter_vs_base_sft",
                                                                    "merged_vs_base_served") for r in res[key])
    renders_ran = all("errors" not in r for r in res["merged_vs_base_served"])
    res["renders_equal"], res["renders_ran"] = renders_ok, renders_ran
    res["ok"] = bool(files_ok and res["vocab"]["adapter_equal"] and renders_ok and renders_ran)
    return res


def _row_ids(tok, rows: list[dict], template: str, max_len: int) -> list[tuple[list[int], int | None]]:
    """Each row's full SFT render as ids (cut at max_len), and where its last assistant turn's tokens start (the prompt
    render's length, when that render is a prefix of the full one; else None)."""
    out = []
    for row in rows:
        msgs = row["messages"]
        text = tok.apply_chat_template(msgs, tools=row_tools(row), chat_template=template, tokenize=False,
                                       add_generation_prompt=False)
        ids = tok(text, add_special_tokens=False)["input_ids"]
        last = max((i for i, m in enumerate(msgs) if m.get("role") == "assistant"), default=None)
        start = None
        if last is not None:
            ptext = tok.apply_chat_template(msgs[:last], tools=row_tools(row), chat_template=template, tokenize=False,
                                            add_generation_prompt=True)
            pids = tok(ptext, add_special_tokens=False)["input_ids"]
            start = len(pids) if ids[:len(pids)] == pids else None
        out.append((ids[:max_len], start))
    return out


def _row_stats(torch, lr, lb, lm, ids: list[int], start: int | None, chunk: int = 256) -> dict:
    """Merged (lm) vs reference (lr), and base (lb) vs reference, chunked over positions so no full-vocabulary float
    copy of a long row is held: max |logit| and |logp| differences everywhere, next-token logp differences over all
    positions and over the completion (positions predicting the last assistant turn's tokens)."""
    n = len(ids)
    tgt = torch.tensor(ids[1:], device=lr.device)
    max_logit = max_logp = 0.0
    d_all, a_all = [], []
    for s0 in range(0, n - 1, chunk):
        s1 = min(s0 + chunk, n - 1)
        r, b, m = lr[s0:s1].float(), lb[s0:s1].float(), lm[s0:s1].to(lr.device).float()
        max_logit = max(max_logit, (m - r).abs().max().item())
        pr, pb, pm = (torch.log_softmax(v, -1) for v in (r, b, m))
        max_logp = max(max_logp, (pm - pr).abs().max().item())
        t = tgt[s0:s1, None]
        d_all.append((pm.gather(-1, t) - pr.gather(-1, t)).abs()[:, 0])
        a_all.append((pb.gather(-1, t) - pr.gather(-1, t)).abs()[:, 0])
        del r, b, m, pr, pb, pm
    d, a = torch.cat(d_all), torch.cat(a_all)
    out = {"n": n, "completion_start": start, "max_abs_logit_diff": max_logit, "max_abs_logp_diff": max_logp,
           "target_logp_diff_mean": d.mean().item(), "target_logp_diff_max": d.max().item(),
           "adapter_effect_target_logp_mean": a.mean().item()}
    if start is not None and start < n:
        dc, ac = d[start - 1:], a[start - 1:]  # position i predicts token i+1
        out.update(completion_tokens=int(dc.numel()), completion_target_logp_diff_mean=dc.mean().item(),
                   completion_target_logp_diff_max=dc.max().item(),
                   completion_adapter_effect_target_logp_mean=ac.mean().item())
    return out


def logits(args) -> dict:
    from functools import partial

    import torch
    from transformers import AutoTokenizer

    from halo.checkpoint.tools import adapter_merge as am

    rows = read_rows(args.rows, args.n)
    res: dict = {"rows_sha256": _sha(Path(args.rows)), "n_rows": len(rows), "max_len": args.max_len,
                 "gate": {"max_mean_target_logp_diff": MAX_MEAN_TARGET_LOGP_DIFF,
                          "max_fraction_of_adapter_effect": MAX_FRACTION_OF_ADAPTER_EFFECT}}
    tok = AutoTokenizer.from_pretrained(args.base_id)
    rendered = _row_ids(tok, rows, Path(args.sft_template).read_text(), args.max_len)

    ref_dev, cand_dev = args.ref_device, args.cand_device
    load = partial(am.load_task_base_model, task="causal_lm", dtype=torch.bfloat16, device_map=ref_dev,
                   num_labels=am.DEFAULT_NUM_LABELS)
    base = am.load_base_for_adapter(args.adapter, args.base_id, load, excuse_task_head=False, log=print)
    ref = am.apply_adapter(args.adapter, base.model, adapter_processor=am.load_processing_class(args.adapter),
                           base_processor=am.load_processing_class(args.base_id), log=print)
    ref.eval()
    res["text_only"] = base.text_only
    cand = am.load_task_base_model(args.merged, "causal_lm", torch.bfloat16, cand_dev, am.DEFAULT_NUM_LABELS,
                                   text_only=base.text_only)
    cand.eval()
    res["classes"] = {"reference": type(ref.get_base_model()).__name__, "merged": type(cand).__name__}

    per_row = []
    with torch.no_grad():
        for ids, start in rendered:
            t = torch.tensor([ids])
            lr = ref(input_ids=t.to(ref_dev)).logits[0]
            with ref.disable_adapter():
                lb = ref(input_ids=t.to(ref_dev)).logits[0]
            lm = cand(input_ids=t.to(cand_dev)).logits[0]
            per_row.append(_row_stats(torch, lr, lb, lm, ids, start))
            del lr, lb, lm
    res["rows"] = per_row

    def worst(key: str) -> float | None:
        vals = [r[key] for r in per_row if key in r]
        return max(vals) if vals else None

    # The adapter-carried fraction is read on the completion, where SFT moved the model; all positions where a row
    # has no completion boundary.
    fracs = [(r["completion_target_logp_diff_mean"] / max(r["completion_adapter_effect_target_logp_mean"], 1e-12))
             if "completion_target_logp_diff_mean" in r else
             (r["target_logp_diff_mean"] / max(r["adapter_effect_target_logp_mean"], 1e-12)) for r in per_row]
    res["summary"] = {"max_abs_logit_diff": worst("max_abs_logit_diff"), "max_abs_logp_diff": worst("max_abs_logp_diff"),
                      "worst_row_target_logp_diff_mean": worst("target_logp_diff_mean"),
                      "worst_row_completion_target_logp_diff_mean": worst("completion_target_logp_diff_mean"),
                      "worst_fraction_of_adapter_effect": max(fracs),
                      "rows_with_completion": sum("completion_tokens" in r for r in per_row)}
    s = res["summary"]
    res["ok"] = bool(s["worst_row_target_logp_diff_mean"] <= MAX_MEAN_TARGET_LOGP_DIFF
                     and (s["worst_row_completion_target_logp_diff_mean"] or 0.0) <= MAX_MEAN_TARGET_LOGP_DIFF
                     and s["worst_fraction_of_adapter_effect"] <= MAX_FRACTION_OF_ADAPTER_EFFECT)
    return res


# The merge gate (lead, gate call A, 2026-12-02; pre-registered before chain diag 050039): every LoRA target's merged
# tensor within 1% of ||s*B@A|| of bf16(W + s*B@A) computed in fp32 from the adapter the SFT run saved, the changed set
# equal to the target set, and every other tensor byte-equal to base. On the real Qwen3.8 fold the residual is 0.0 on
# all 256 targets, and a module dropped from the adapter before the merge fails it (results/bakeoff/chain/README.md).
FOLD_REL_MAX = 0.01
PEFT_PREFIX = "base_model.model."
LORA_KEY = re.compile(r"^(?P<module>.+)\.lora_(?P<half>[AB])\.weight$")


# --- weights: the merge gate (gate call A, 12-02) -------------------------------------------------------------------

def _weight_map(d: Path) -> dict[str, str]:
    idx = d / "model.safetensors.index.json"
    if idx.is_file():
        return {k: str(d / v) for k, v in json.loads(idx.read_text())["weight_map"].items()}
    from safetensors import safe_open

    out = {}
    for f in sorted(d.glob("*.safetensors")):
        with safe_open(str(f), "pt") as h:
            out.update({k: str(f) for k in h.keys()})
    return out


class _Reader:
    def __init__(self, wmap: dict[str, str]):
        from safetensors import safe_open

        self._open, self.wmap, self._h = safe_open, wmap, {}

    def get(self, key: str):
        f = self.wmap[key]
        if f not in self._h:
            self._h[f] = self._open(f, "pt")
        return self._h[f].get_tensor(key)


def _bits(torch, t):
    return t.contiguous().view({1: torch.uint8, 2: torch.int16, 4: torch.int32, 8: torch.int64}[t.element_size()])


def _scaling(cfg: dict, r: int) -> float:
    return cfg["lora_alpha"] / (r ** 0.5 if cfg.get("use_rslora") else r)


def weights(args) -> dict:
    import torch
    from safetensors.torch import load_file

    torch.set_num_threads(max(1, (os.cpu_count() or 8) - 2))
    adapter = Path(args.adapter)
    cfg = json.loads((adapter / "adapter_config.json").read_text())
    res: dict = {"rule": {"fold_rel_max": FOLD_REL_MAX, "changed_set_equals_target_set": True,
                          "non_targets_byte_equal": True},
                 "adapter_config": {k: cfg.get(k) for k in ("r", "lora_alpha", "use_rslora", "use_dora", "alpha_pattern",
                                                            "rank_pattern", "target_modules", "modules_to_save")}}
    refused = [k for k in ("alpha_pattern", "rank_pattern") if cfg.get(k)] + (["use_dora"] if cfg.get("use_dora") else [])
    refused += ["modules_to_save"] if cfg.get("modules_to_save") else []
    if refused:
        res.update(ok=False, error=f"adapter uses {refused}; this check computes plain linear LoRA only")
        return res
    tensors = load_file(str(adapter / "adapter_model.safetensors"))
    mods: dict[str, dict] = {}
    other = []
    for k, t in tensors.items():
        m = LORA_KEY.match(k.removeprefix(PEFT_PREFIX))
        if m:
            mods.setdefault(m["module"], {})[m["half"]] = t
        else:
            other.append(k)
    res["adapter_tensors"] = len(tensors)
    res["adapter_modules"] = len(mods)
    res["adapter_other_keys"] = other
    base_map, merged_map = _weight_map(Path(args.base)), _weight_map(Path(args.merged))
    targets = {f"{m}.weight": m for m in mods}
    res["unmapped_targets"] = sorted(t for t in targets if t not in base_map)
    res["keys_only_in_base"] = sorted(set(base_map) - set(merged_map))
    res["keys_only_in_merged"] = sorted(set(merged_map) - set(base_map))
    base, merged = _Reader(base_map), _Reader(merged_map)
    per_target, changed, non_target_diff, dtype_diff = [], [], [], []
    t0 = time.monotonic()
    for key in sorted(set(base_map) & set(merged_map)):
        wb, wm = base.get(key), merged.get(key)
        if wb.dtype != wm.dtype or wb.shape != wm.shape:
            dtype_diff.append({"key": key, "base": [str(wb.dtype), list(wb.shape)], "merged": [str(wm.dtype), list(wm.shape)]})
            changed.append(key)
            continue
        same = torch.equal(_bits(torch, wb), _bits(torch, wm))
        if not same:
            changed.append(key)
        if key not in targets:
            if not same:
                non_target_diff.append(key)
            continue
        ab = mods[targets[key]]
        a, b = ab["A"].float(), ab["B"].float()
        s = _scaling(cfg, a.shape[0])
        delta = (b @ a) * s
        ref = (wb.float() + delta).to(wb.dtype)
        resid = (wm.float() - ref.float())
        dn = delta.norm().item()
        rn = resid.norm().item()
        per_target.append({"key": key, "shape": list(wb.shape), "scaling": s, "delta_norm": dn, "base_norm": wb.float().norm().item(),
                           "resid_norm": rn, "resid_rel": rn / dn if dn else (0.0 if rn == 0 else float("inf")),
                           "resid_max_abs": resid.abs().max().item(), "resid_nonzero": int((resid != 0).sum().item()),
                           "changed_elements": int((wm.float() != wb.float()).sum().item()), "numel": wb.numel(),
                           "byte_equal_to_base": same})
        del wb, wm, a, b, delta, ref, resid
    res["s_weights"] = round(time.monotonic() - t0, 1)
    tset, cset = set(targets), set(changed)
    res["n_targets"] = len(tset)
    res["n_changed"] = len(cset)
    res["changed_not_target"] = sorted(cset - tset)
    res["target_not_changed"] = sorted(tset - cset)
    res["non_target_byte_diff"] = non_target_diff
    # The merged shard files holding a target tensor (the index's weight_map), for gate_lines.merge_contract: a CW shard
    # among these is CW's fold, a shard outside them is stock's bytes in any fold of P.
    res["target_shards"] = sorted({Path(merged_map[k]).relative_to(Path(args.merged)).as_posix() for k in tset if k in merged_map})
    res["dtype_or_shape_diff"] = dtype_diff
    rels = sorted(per_target, key=lambda x: -x["resid_rel"])
    res["worst_targets"] = rels[:10]
    res["resid_rel_quantiles"] = _quantiles([x["resid_rel"] for x in per_target])
    res["delta_norm_quantiles"] = _quantiles([x["delta_norm"] for x in per_target])
    res["fold_failures"] = [x["key"] for x in per_target if not x["resid_rel"] <= FOLD_REL_MAX]
    res["targets"] = [{k: x[k] for k in ("key", "delta_norm", "resid_norm", "resid_rel", "resid_max_abs", "changed_elements")}
                      for x in per_target]
    if getattr(args, "dropped", None):
        res["dropped_module"] = args.dropped
        res["dropped_caught"] = {"in_target_not_changed": f"{args.dropped}.weight" in res["target_not_changed"],
                                 "in_fold_failures": f"{args.dropped}.weight" in res["fold_failures"]}
    res["ok"] = (not res["unmapped_targets"] and not res["keys_only_in_base"] and not res["keys_only_in_merged"]
                 and not res["changed_not_target"] and not res["target_not_changed"] and not non_target_diff
                 and not dtype_diff and not res["fold_failures"] and len(per_target) == len(tset))
    return res



def _quantiles(xs: list[float]) -> dict:
    if not xs:
        return {}
    xs = sorted(xs)
    pick = lambda q: xs[min(len(xs) - 1, int(q * (len(xs) - 1) + 0.5))]  # noqa: E731
    return {"min": xs[0], "p50": pick(0.5), "p90": pick(0.9), "p99": pick(0.99), "max": xs[-1], "n": len(xs)}


# --- checks 1-3 and 5 (logits) -------------------------------------------------------------------------------------


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    a = sub.add_parser("identity")
    a.add_argument("--base", required=True)
    a.add_argument("--merged", required=True)
    a.add_argument("--adapter", required=True)
    a.add_argument("--served-template", required=True)
    a.add_argument("--sft-template", required=True)
    a.add_argument("--rows", required=True)
    a.add_argument("--serve-kwargs", default="{}")
    a.add_argument("--n", type=int, default=4)
    w = sub.add_parser("weights")
    w.add_argument("--base", required=True)
    w.add_argument("--merged", required=True)
    w.add_argument("--adapter", required=True)
    b = sub.add_parser("logits")
    b.add_argument("--base-id", required=True)
    b.add_argument("--adapter", required=True)
    b.add_argument("--merged", required=True)
    b.add_argument("--sft-template", required=True)
    b.add_argument("--rows", required=True)
    b.add_argument("--n", type=int, default=4)
    b.add_argument("--max-len", type=int, default=4096)
    b.add_argument("--ref-device", default="cuda:0")
    b.add_argument("--cand-device", default="cuda:1")
    args = ap.parse_args(argv)
    tag = {"identity": "CHAIN_IDENTITY", "weights": "CHAIN_WEIGHTS", "logits": "CHAIN_LOGITS"}[args.cmd]
    try:
        res = {"identity": identity, "weights": weights, "logits": logits}[args.cmd](args)
    except Exception as e:  # noqa: BLE001 - the record says why; the exit code fails the gate
        res = {"ok": False, "error": f"{type(e).__name__}: {e}"[:2000]}
    sys.stdout.flush()
    os.write(1, (f"{tag} " + json.dumps(res, default=str) + "\n").encode())
    return 0 if res.get("ok") else 1


if __name__ == "__main__":
    raise SystemExit(main())
