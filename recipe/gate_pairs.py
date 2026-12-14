"""GATE-PAIRS: minimal-edit preference pairs from GATE's admitted rows, for one DPO pass on the GATE child.

Each pair is one admitted gated target (``recipe/gate_select.py``'s selection, source ``bmin-self-gated``) and the base
target it was gated from (the ``bmin_select`` selection named by its ``base``):

- ``prompt``: the target's prompt messages (a system then a user message), byte for byte, in judge_rows.message shape,
  the shape the GATE child's SFT rows rendered;
- ``rejected``: the base target's reply, the parent's own ungated first reply, byte for byte;
- ``chosen``: the gated target's reply, the editor's edit of that reply, byte for byte.

The inputs are admitted by ``r4dose.targets_input`` exactly as the GATE dose admits them (COMPLETE selection, targets
and reply digests, the parent's serving, the registered source, the base bound and the edit re-run now with the pinned
editor, the R4BANK and R5BANK guards, one target per prompt). Then each pair must be a minimal edit, checked here
without the editor:

1. the rejected reply is the base target's (its sha256 is the gated target's ``gate.reply_sha256_before``);
2. the rejected reply's script holds no gate site: GATE's own AST un-edit (``gate_edit.unedit``, gate_unedit.mjs)
   finds no ``(<B>.confidence < <T> ? "unclear" : <B>.choice)`` in it;
3. the un-edit of the chosen reply's script reverts ``gate.sites`` sites, each at T, and gives the rejected reply's
   script byte for byte: ``gate_edit.unedit_problems`` (the editor's sidecar-exact inverse) finds nothing, so any
   other change, a moved parenthesis or a function reference turned into a call included, refuses the pair;
4. outside the script, the chosen and rejected replies are byte for byte the same.

Admission has already re-run the editor forward on the rejected reply and matched the chosen reply byte for byte
(``r4dose.gated_check``); 2 to 4 are the inverse, by GATE's own un-edit.

So every byte outside the gate sites is shared, and the sites are exactly the ones the editor recorded. Both sides
of every pair go through the R4BANK and R5BANK guards again as message rows. No pair prompt may be one of the
adoption probe's 17 (``--probe-manifest``, recipe/gate_probe.py's), so B's pre-read probe is the GATE child's own. Nothing is re-rendered, re-verified,
filtered or refilled: a pair that fails any check refuses the whole build, writing nothing.

``measure`` (run by ``build`` itself, and again by the launch's admission) renders and tokenizes each pair as Halo's DPO script does (``render_preference_row`` and
``tokenize_preference_row``, the yaml's chat template and the pinned tokenizer, on CPU) and reports per pair the
prompt, chosen and rejected token counts and the token window where chosen and rejected differ. It refuses when a
prompt plus either completion exceeds the config's ``max_length``: DPO truncates at ``keep_start`` and would cut the
completion silently.

``dpo_config`` writes the DPO yaml bound to the GATE child (``gate_lines.GATE_CHILD``, unset until the child's merge):
the child is the policy's base, and with ``use_peft`` the adapter-free base is the reference, so the reference is the
GATE child exactly. The one variable against GATE is the pairs.

    python recipe/gate_pairs.py build --targets <gate_select out> --gate-base <bmin_select out> [--probe-manifest M] --out DIR
    python recipe/gate_pairs.py measure --pairs DIR/pairs.jsonl [--config yaml]
    python recipe/gate_pairs.py config [--out yaml]       (refused until GATE_CHILD is set)

Exit 0 written, 3 refused (nothing written), 5 an input can't be read.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import sys
from pathlib import Path

RECIPE = Path(__file__).resolve().parent
WORK = RECIPE.parent
for _p in (RECIPE, WORK / "modal_launch"):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

import gate_edit as ge  # noqa: E402
import r4dose as dose  # noqa: E402

jr, tm = dose.jr, dose.tm

NAME = "gate-pairs"
VERSION = 1
SOURCE = "gate-pairs"  # rows of this file never enter an SFT dose: r4dose admits only its registered sources
PAIRS = "pairs.jsonl"
PROBE_MANIFEST = Path("results/lane-pareto/gate/probe/probe-manifest.json")  # recipe/gate_probe.py MANIFEST
PROBE_N = 17
RECORD = "pairs.json"
DATA_DIR = "recipe/qwen3.8-27b/data/gate-pairs"
DPO_YAML = RECIPE / "qwen3.8-27b" / "gate_pairs_dpo.yaml"
PARENT_PLACEHOLDER = "<GATE_CHILD.weights>"
RULE = ("each admitted gated target (r4dose.targets_input with --gate-base) paired with its base target: prompt the "
        "target's messages, chosen its gated reply, rejected the base reply; refused unless the rejected reply is the "
        "gate's reply_sha256_before, its script has no gate site, and GATE's AST un-edit of the chosen script, "
        "spliced into the chosen reply, gives it byte for byte at gate.sites sites, each at T; no filter, no refill")


class PairRefused(ValueError):
    """A pair, or the build, breaks a rule; the build writes nothing."""


def outside(reply: str, script: str) -> tuple[str, str] | None:
    core = script.strip("\n")
    return (reply[:reply.index(core)], reply[reply.index(core) + len(core):]) if reply.count(core) == 1 else None


def sha256(text: str) -> str:
    return hashlib.sha256(text.encode()).hexdigest()


def key(t: dict) -> str:
    return f"{t.get('prompt_id')}#{t.get('subseed')}"


def pair_of(target: dict, base: dict, t: float = ge.T) -> dict:
    """The pair row and its facts for one admitted gated target and its base target, or PairRefused."""
    k, g = key(target), target.get("gate") or {}
    chosen, rejected = target.get("reply"), base.get("reply")
    if key(base) != k:
        raise PairRefused(f"{k}: the base target is {key(base)}")
    if not isinstance(chosen, str) or not isinstance(rejected, str):
        raise PairRefused(f"{k}: a reply is not text")
    if target.get("messages") != base.get("messages") or not dose._prompt_ok(target.get("messages")):
        raise PairRefused(f"{k}: the prompt messages are not the base target's system then user messages")
    if sha256(rejected) != g.get("reply_sha256_before") or sha256(rejected) != base.get("reply_sha256"):
        raise PairRefused(f"{k}: the rejected reply is not the base reply the gate edited (reply_sha256_before)")
    if sha256(chosen) != target.get("reply_sha256"):
        raise PairRefused(f"{k}: the chosen reply is not its reply_sha256")
    if g.get("t") != t:
        raise PairRefused(f"{k}: gate.t {g.get('t')!r} is not {t!r}")
    try:
        sc, sr = ge.script_of(chosen), ge.script_of(rejected)
    except ge.GateRefused as e:
        raise PairRefused(f"{k}: a reply has no script ({e.reason})") from None
    u = ge.unedit({"chosen": sc, "rejected": sr}, t)
    if not u["rejected"]["parse"] or not u["rejected"]["isolable"] or u["rejected"]["sites"]:  # a proposed site at all
        raise PairRefused(f"{k}: the rejected reply's script already holds a gate site (or doesn't parse)")
    c = u["chosen"]
    why = ge.unedit_problems({"chosen": sr}, {"chosen": sc}, t)  # the editor's sidecar-exact inverse, byte for byte
    if why or not c["parse"] or outside(chosen, sc) is None or \
            outside(chosen, sc) != outside(rejected, sr):
        raise PairRefused(f"{k}: chosen and rejected differ outside the gate sites ({why.get('chosen') or 'outside the script'})")
    if not c["sites"] or c["sites"] != g.get("sites"):
        raise PairRefused(f"{k}: {c['sites']} gate sites, gate.sites {g.get('sites')!r}")
    if c["thresholds"] != [t] * c["sites"]:
        raise PairRefused(f"{k}: thresholds {c['thresholds']} are not T {t!r} at every site")
    row = {"prompt": [jr.message(m["role"], m["content"]) for m in target["messages"]],
           "chosen": [jr.message("assistant", chosen)], "rejected": [jr.message("assistant", rejected)]}
    facts = {"id": f"gpair/{k}", "prompt_id": target["prompt_id"], "subseed": target["subseed"],
             "family_id": target.get("family_id"), "procedure": target.get("procedure"),
             "chosen_sha256": sha256(chosen), "rejected_sha256": sha256(rejected), "sites": c["sites"],
             "thresholds": c["thresholds"], "edit_chars": len(chosen) - len(rejected)}
    return {"row": row, "facts": facts}


def message_rows(rows: list[dict], facts: list[dict]) -> list[dict]:
    """Both sides of every pair as SFT-shaped message rows (r4dose's id form), for the guards."""
    out = []
    for row, f in zip(rows, facts):
        rid = f"bmin/{f['prompt_id']}#{f['subseed']}"
        for side in ("chosen", "rejected"):
            out.append({"id": rid, "source": SOURCE, "tools": "null", "family_id": f["family_id"],
                        "procedure": f["procedure"], "messages": row["prompt"] + row[side]})
    return out


def guard(rows: list[dict], facts: list[dict], path: Path | None = None) -> None:
    """R4BANK then R5BANK on both sides of every pair (dose.r4bank_guard.Refused)."""
    both = message_rows(rows, facts)
    dose.r4bank_guard.refuse(both, path)
    dose.r5_refuse(both, path)


def dumps(rows: list[dict]) -> bytes:
    return "".join(json.dumps(r, ensure_ascii=False) + "\n" for r in rows).encode("utf-8")


def rel(path: Path) -> str:
    """A path for a record: relative to the work tree when inside it, else its name (no machine path)."""
    where = Path(path).resolve()
    return str(where.relative_to(WORK)) if where.is_relative_to(WORK) else where.name


def probe_check(rows: list[dict], facts: list[dict], probe_manifest: Path) -> dict:
    """The adoption probe's prompts stay out of the pairs, so the probe B is gated on is the GATE child's own 17: no
    pair prompt's user turn (sha256 of its text, the probe's ``user_prompt_sha256``) is a probe item, and no pair's
    prompt id is one of the probe's ``ids``. PairRefused."""
    blob = Path(probe_manifest).read_bytes()
    m = json.loads(blob)
    items, ids = m.get("items") or [], m.get("ids")
    probe = {i.get("user_prompt_sha256") for i in items}
    if len(items) != PROBE_N or len(probe) != PROBE_N:
        raise PairRefused(f"the probe manifest holds {len(items)} items ({len(probe)} distinct), not {PROBE_N}")
    if not isinstance(ids, list) or len(set(ids)) != PROBE_N or set(ids) != {i.get("id") for i in items}:
        raise PairRefused(f"the probe manifest's ids are not its {PROBE_N} items' ids")
    users = [next(m["content"] for m in r["prompt"] if m["role"] == "user") for r in rows]
    hit = [u for u in users if sha256(u) in probe]
    if hit:
        raise PairRefused(f"{len(hit)} pair prompts are adoption-probe prompts: the probe must stay out of the pairs")
    hit = [f["prompt_id"] for f in facts if f["prompt_id"] in set(ids)]
    if hit:
        raise PairRefused(f"{len(hit)} pair prompt ids are adoption-probe ids, e.g. {hit[0]}")
    return {"path": rel(probe_manifest), "sha256": sha256_bytes(blob), "items": len(items), "pair_prompts_in_probe": 0}


def build(targets_dir: Path, gate_base: Path, probe_manifest: Path, config: Path = dose.CONFIG,
          t: float = ge.T) -> tuple[bytes, dict]:
    """(pairs.jsonl, its record) or PairRefused / dose.TargetsRefused / dose.r4bank_guard.Refused."""
    body, _rows, facts = dose.targets_input(targets_dir, config, gate_base)
    if facts.get("source") != dose.GATED_SOURCE:
        raise PairRefused(f"the targets are {facts.get('source')!r}: pairs are built from {dose.GATED_SOURCE} only")
    base_body = (Path(gate_base) / "targets.jsonl").read_bytes()
    base_by = {key(b): b for b in tm.rows_of(base_body)}
    rows, pair_facts = [], []
    for target in tm.rows_of(body):
        base = base_by.get(key(target))
        if base is None:
            raise PairRefused(f"{key(target)}: no base target")
        got = pair_of(target, base, t)
        rows.append(got["row"])
        pair_facts.append(got["facts"])
    if not rows:
        raise PairRefused("no admitted targets: nothing to pair")
    guard(rows, pair_facts)
    probe = probe_check(rows, pair_facts, probe_manifest)
    data = dumps(rows)
    m = measure(data)  # the launch's own length check (Peer 1240a item 2): an oversize pair refuses the whole build
    record = {"name": NAME, "version": VERSION, "source": SOURCE, "rule": RULE,
              "targets": {k: facts[k] for k in ("selection_sha256", "targets_sha256", "rows", "parent", "source",
                                                "gate")},
              "base": {"selection_sha256": sha256_bytes((Path(gate_base) / "selection.json").read_bytes()),
                       "targets_sha256": sha256_bytes(base_body)},
              "gate": {"t": t, "version": ge.VERSION, "mjs_sha256": ge.MJS_SHA256, "route_sha256": ge.ROUTE_SHA256,
                       "parser": ge.PARSER},
              "guards": {"r4bank": 0, "r5bank": 0, "rows": "both sides of every pair as message rows"},
              "probe": probe,
              "measure": measure_facts(m),
              "pairs": {"path": PAIRS, "sha256": sha256_bytes(data), "rows": len(rows),
                        "sites": sum(f["sites"] for f in pair_facts),
                        "edit_chars": sum(f["edit_chars"] for f in pair_facts),
                        "families": count(f["family_id"] for f in pair_facts),
                        "procedures": count(f["procedure"] for f in pair_facts)},
              "index": pair_facts}
    return data, record


def count(values) -> dict[str, int]:
    """{value: how many}, sorted by value."""
    out: dict[str, int] = {}
    for v in values:
        out[v] = out.get(v, 0) + 1
    return dict(sorted(out.items()))


def sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


# ---- measure: the pairs as Halo's DPO script renders and tokenizes them -------------------------------------------


def differing_window(a: list[int], b: list[int]) -> dict:
    """The shared token prefix and suffix of two id lists and the differing middle of each."""
    n = min(len(a), len(b))
    pre = next((i for i in range(n) if a[i] != b[i]), n)
    suf = 0
    while suf < n - pre and a[len(a) - 1 - suf] == b[len(b) - 1 - suf]:
        suf += 1
    return {"prefix": pre, "suffix": suf, "chosen_diff": len(a) - pre - suf, "rejected_diff": len(b) - pre - suf}


def measure(pairs: bytes, config: Path = DPO_YAML) -> dict:
    """Per pair: prompt / chosen / rejected tokens through Halo's preference render and tokenize, and the differing
    window; refused (PairRefused) when any prompt plus completion exceeds the yaml's max_length. Needs HALO_ROOT."""
    sys.path.insert(0, str(RECIPE / "verify"))
    from halo_text import HaloText  # the pinned tokenizer with the yaml's chat template, as the SFT path loads it

    import yaml

    from halo.data.pipeline.preferences import render_preference_row, tokenize_preference_row
    from halo.data.turn_markers import resolve_eos_token_ids

    cfg = yaml.safe_load(Path(config).read_text())
    halo = HaloText(dose.CONFIG)  # rung 4's yaml: the same tokenizer revision and chat template the child trained on
    if cfg.get("chat_template") != halo.args.chat_template:
        raise PairRefused(f"the DPO chat template {cfg.get('chat_template')} is not the child's {halo.args.chat_template}")
    tok = halo.tokenizer
    eos = frozenset(resolve_eos_token_ids(tok, halo.model_config, halo.generation))
    max_length = int(cfg["max_length"])
    out, over = [], []
    for n, row in enumerate(tm.rows_of(pairs)):
        r = render_preference_row(json.loads(json.dumps(row)), tok)
        ids = tokenize_preference_row(r, tok, max_prompt_length=None, max_completion_length=None,
                                      truncation_mode="keep_start", eos_token_ids=eos)
        p, c, j = ids["prompt_input_ids"], ids["chosen_input_ids"], ids["rejected_input_ids"]
        w = differing_window(c, j)
        out.append({"row": n, "prompt": len(p), "chosen": len(c), "rejected": len(j), **w})
        if len(p) + max(len(c), len(j)) > max_length:
            over.append(n)
    if not out:
        raise PairRefused("no pairs to measure")
    if over:
        raise PairRefused(f"{len(over)} pairs exceed max_length {max_length} (DPO keeps the start and cuts the "
                          f"completion), e.g. row {over[0]}")
    longest = max(x["prompt"] + max(x["chosen"], x["rejected"]) for x in out)
    return {"config": rel(config), "max_length": max_length, "longest": longest, "rows": len(out),
            "diff_tokens": {"chosen": sum(x["chosen_diff"] for x in out), "rejected": sum(x["rejected_diff"] for x in out)},
            "completion_tokens": {"chosen": sum(x["chosen"] for x in out), "rejected": sum(x["rejected"] for x in out)},
            "cpu_differences": halo.cpu_differences, "per_pair": out}


def measure_facts(m: dict) -> dict:
    """What a build record keeps of :func:`measure` and the launch recomputes: config, max_length, longest, rows."""
    return {k: m[k] for k in ("config", "max_length", "longest", "rows")}


# ---- the DPO config, bound to the GATE child ----------------------------------------------------------------------


def child() -> dict:
    """gate_lines.GATE_CHILD, refused while unset (it is pinned after the child's merge)."""
    import gate_lines as gl

    if not gl.GATE_CHILD:
        raise PairRefused("gate_lines.GATE_CHILD is unset: the DPO parent is pinned after the GATE child's merge")
    c = gl.GATE_CHILD
    if not all(isinstance(c.get(k), str) and c[k] for k in ("weights", "digest", "serving")) or \
            c["serving"] != f"{c['weights']}@sha256:{c['digest']}":
        raise PairRefused("gate_lines.GATE_CHILD must name weights, digest and serving '<weights>@sha256:<digest>'")
    return c


# Rung 4's LoRA and schedule where they apply (the child's own SFT, r4_sft.yaml); the DPO keys from the preference
# research (minimal-edit pairs, sigmoid plus an SFT anchor, a reference that is the parent).
DPO = {
    "chat_template": "modal_launch/templates/qwen3.8-sft-thinking-off.jinja",
    "force_chat_template": True,
    "dataset": [f"{DATA_DIR}/{PAIRS}"],
    "test_size": 0.01,
    "loss_type": ["sigmoid", "sft"],
    "loss_weights": [1.0, 1.0],
    "beta": 0.1,
    "precompute_ref_log_probs": True,
    "use_peft": True,
    "lora_r": 64,
    "lora_alpha": 128,
    "lora_target_modules": ["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"],
    "learning_rate": 5.0e-06,
    "lr_scheduler_type": "cosine",
    "warmup_steps": 2,
    "num_train_epochs": 2,
    "per_device_train_batch_size": 1,
    "per_device_eval_batch_size": 1,
    "gradient_accumulation_steps": 2,
    "max_length": 8192,
    "truncation_mode": "keep_start",
    "seed": 42,
    "data_seed": 42,
    "gradient_checkpointing": True,
    "gradient_checkpointing_kwargs": {"use_reentrant": False},
    "attn_implementation": "flash_attention_2",
    "fsdp_reshard_after_forward": True,
    "output_dir": "checkpoints/qwen3.8-27b/gate-pairs-dpo",
    "save_strategy": "epoch",
    "save_only_model": True,
    "eval_strategy": "epoch",
    "generate_eval_examples": False,  # Halo's eval-time generate() under FSDP+PEFT dies (mixed Tensor/DTensor); loss only
    "logging_steps": 1,
    "logging_first_step": True,
    "report_to": "none",
}
HEADER = ("# GATE-PAIRS DPO on the GATE child. Written by recipe/gate_pairs.py config; don't edit by hand.\n"
          "# model_name_or_path is gate_lines.GATE_CHILD's weights (the child's merge); with use_peft the adapter-free\n"
          "# base, the child, is the reference. The launch must check the weights' digest is GATE_CHILD's first.\n")


def dpo_config(weights: str) -> dict:
    return {"model_name_or_path": weights, **DPO}


def dpo_yaml(weights: str) -> str:
    import yaml

    return HEADER + yaml.safe_dump(dpo_config(weights), sort_keys=False, default_flow_style=False)


# ---- command line -------------------------------------------------------------------------------------------------


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    sub = ap.add_subparsers(dest="cmd", required=True)
    b = sub.add_parser("build")
    b.add_argument("--targets", required=True, type=Path)
    b.add_argument("--gate-base", required=True, type=Path)
    b.add_argument("--probe-manifest", type=Path, default=WORK / PROBE_MANIFEST)
    b.add_argument("--out", required=True, type=Path)
    m = sub.add_parser("measure")
    m.add_argument("--pairs", required=True, type=Path)
    m.add_argument("--config", type=Path, default=DPO_YAML)
    c = sub.add_parser("config")
    c.add_argument("--out", type=Path)
    a = ap.parse_args(argv)
    try:
        if a.cmd == "build":
            try:
                data, record = build(a.targets, a.gate_base, a.probe_manifest)
            except (OSError, ValueError) as e:
                if isinstance(e, (PairRefused, dose.TargetsRefused, dose.r4bank_guard.Refused)):
                    raise
                print(f"gate_pairs: the inputs cannot be read: {e}", file=sys.stderr)
                return 5
            a.out.mkdir(parents=True, exist_ok=True)
            (a.out / PAIRS).write_bytes(data)
            (a.out / RECORD).write_text(json.dumps(record, indent=1, ensure_ascii=False) + "\n", encoding="utf-8")
            print(json.dumps({"pairs": record["pairs"], "targets": record["targets"]["targets_sha256"]}))
        elif a.cmd == "measure":
            got = measure(a.pairs.read_bytes(), a.config)
            print(json.dumps({k: v for k, v in got.items() if k != "per_pair"}))
        else:
            text = dpo_yaml(child()["weights"])
            if a.out:
                a.out.write_text(text)
            else:
                print(text, end="")
    except (PairRefused, dose.TargetsRefused, dose.r4bank_guard.Refused) as e:
        print(f"gate_pairs: refused: {e}", file=sys.stderr)
        return 3
    return 0


if __name__ == "__main__":
    sys.exit(main())
