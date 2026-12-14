"""Counterfactual witness pilot driver: teach, fit two students from CW, score every arm on one engine, apply the rule.

    python3 modal_launch/witness_pilot.py \\
      --rule recipe/qwen3.8-27b/witness/v3.1.rule.md --expect-rule-sha "$WITNESS_RULE_SHA" \\
      --manifest recipe/qwen3.8-27b/witness/v3.1.manifest.json --expect-manifest-sha "$WITNESS_MANIFEST_SHA" \\
      --parent 'bake/20261203-025104-rung4-dose-Qwen3.8-27B/merged-sft-s18@sha256:697d2e41a9cb088f07fa1f90e6f70de5d5c8440ee8d1a0ef796bb947addff759' \\
      --stock 'Qwen/Qwen3.8-27B@37561816e66b5b9153b1b64c10968c18c1e6f4a0' \\
      --teach-ttl-s 700 --fit-ttl-s 2471 --score-ttl-s 1050 --max-h100-s 7098 --out "$WITNESS_ATTEMPT" [--dry]

``--dry`` runs every step on CPU with fake slots and needs no Modal. A dry run's receipts are marked dry, so its
verdict is never a decision: it is DISCARD, incomplete for the dry receipts alone, and the command exits 0 when
every phase ran and every read joined.

1. CPU preflight, before any slot: the rule's and the manifest's sha256 are the expected ones (a missing file
   refuses), the manifest is well formed and train-only, ``--parent`` is the CW pin (its committed merge record
   checked as the launcher checks it), ``--stock`` is the stock pin, every TTL is at most the rule's (teach 700 s,
   fit 2,471 s, score 1,050 s), the slot ceilings ((TTL + 17 s) x GPUs) fit ``--max-h100-s``, which is at most the
   rule's all-in cap of 7,098 H100-s, the manifest's pinned token count, TTL and cap are the rule's, and ``--out`` is
   new. The teacher views and the
   scored rotations are built on CPU from the manifest and the pinned exact package.
2. Teach slot, one GPU, CW served natively: every fit-pool row's witness view and control view is posted once (one
   token, temperature 0, top-20 logprobs, thinking off), each also tokenized by the server. Nothing is scored here.
   The GPU stops and must be confirmed stopped.
3. CPU: the native decisions, both teachers' accuracy on the CPU-enumerated labels (report), and the two fits'
   bodies: one pre-committed uniform variate per trained body, the answer letter drawn from each teacher's label
   distribution. Bodies, retention rows and order are identical; only the letters differ.
4. Fit slot, two GPUs: every trained row is counted with the stock tokenizer and the SFT template; both fits' packs
   are laid out by Halo's packer on those lengths (CW's packing: bfd, 8,192). No fit trains unless each fit's count
   is within 1% of the pinned count and the two layouts (pack count, boundaries, row order) are identical. Then the
   witness fit and the control fit run with the frozen recipe from CW's merged weights (hashed against the pin
   alongside), 3 epochs of ceil(packs / 2) steps. The adapters stay unmerged.
5. Score slot, one GPU, one engine for every arm: native CW vLLM tokenizes every scored row and answers the parity
   rows, then stops (parity only). The HF scorer loads CW (BF16 logits) and answers every scored row and the parity
   rows with no adapter: that is CW's arm. Which controls CW gets right is recorded in the slot then, before any
   adapter is applied. Then each adapter is applied unmerged and answers every scored row.
6. The verdict, exactly as the rule states it. INCOMPLETE is never PURSUE.

No retries anywhere: a failed slot ends the attempt. Exit codes: 0 a verdict on complete reads (or a complete dry
run), 2 refused before any slot opened, 3 an attempt that ended incomplete (verdict DISCARD, ``incomplete`` true).
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import re
import sys
import time
import types
from collections import Counter
from pathlib import Path

HERE = Path(__file__).resolve().parent
WORK = HERE.parent
for _p in (HERE, WORK / "bridge", WORK / "halo_env"):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

import chain_check as cc  # noqa: E402
import drift  # noqa: E402
import witness_manifest as wm  # noqa: E402
import witness_oracle as wo  # noqa: E402
import witness_views as wv  # noqa: E402

MODEL = "Qwen/Qwen3.8-27B"
BASE_REVISION = "37561816e66b5b9153b1b64c10968c18c1e6f4a0"
STOCK_WEIGHTS = f"{MODEL}@{BASE_REVISION}"
PARENT_KEY = "cw"
CW_WEIGHTS = ("bake/20261203-025104-rung4-dose-Qwen3.8-27B/merged-sft-s18"
              "@sha256:697d2e41a9cb088f07fa1f90e6f70de5d5c8440ee8d1a0ef796bb947addff759")
RULE_REL = "recipe/qwen3.8-27b/witness/v3.1.rule.md"
MAX_H100_S_CAP = 7098  # the rule's all-in cap, (teach + fit + score ceilings) x 1.05
TTL_MAX_S = {"teach": 700, "fit": 2471, "score": 1050}  # the rule's TTLs; the fit TTL is the anchor's arithmetic
LAUNCH_CAP_MARGIN_S = 17  # = halo_modal.LAUNCH_CAP_MARGIN_S (tested equal; not imported, this module runs without modal)
SLOT_GPUS = {"teach": 1, "fit": 2, "score": 1}
SLOT_ORDER = ("teach", "fit", "score")
# The score slot's phases in the order the rule needs: CW's arm and its control record before any adapter.
SCORE_ORDER = ["native", "cw", "cw_controls", "witness", "control"]
TOP_LOGPROBS = 20
LETTERS = "ABCD"  # every displayed letter the panel uses (three or four options)

# The rule's numbers (v3.1.rule.md), applied exactly by ``verdict``.
THRESHOLDS = {
    "check_pairs": 64, "pair_margin_min": 8, "check_skeletons": 8, "skeletons_improved_min": 4,
    "definite_losses_max": 1, "controls": 32,
    "parity": {"rows_min": 4, "mean_abs_max": 0.10, "max_abs_max": 0.30, "choice_margin": 0.30},
    "trained_tokens_pinned": 554_742, "token_tolerance": 0.01,
}
# The frozen fit recipe (v3.rule.md "Fits" and "Packing"), from CW; witness_modal builds the Halo config from it.
FIT_RECIPE = {"lora_r": 64, "lora_alpha": 128, "targets": ["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj",
              "up_proj", "down_proj"], "packing": True, "packing_strategy": "bfd", "epochs": 3, "learning_rate": 1.0e-4,
              "lr_scheduler_type": "cosine", "warmup_steps": 2, "gradient_accumulation_steps": 1,
              "per_device_train_batch_size": 1, "ranks": 2, "max_length": 8192, "seed": 42, "test_split": None}
FITS = ("witness", "control")
# The fit slot's count guard (before any fit): every trained row's real token count at least this many, and each fit's
# total within this fraction of the manifest's calibrated estimate. It catches a counter that returns the wrong thing
# (a BatchEncoding read as its two keys counted 2 per row) before packs, steps and the token clause are derived from it.
SFT_TEMPLATE_NAME = "qwen3.8-sft-thinking-off.jinja"  # = bake_train's sft_template for the student (tested)
TOKEN_FLOOR = 50
TOKEN_GUARD = 0.20


class Refused(SystemExit):
    """Preflight refusal: nothing was launched."""

    def __init__(self, msg: str):
        super().__init__(msg)
        self.msg = msg


class SlotRefused(RuntimeError):
    pass


class Incomplete(RuntimeError):
    pass


def sha256_bytes(b: bytes) -> str:
    return hashlib.sha256(b).hexdigest()


def sha256_json(obj) -> str:
    return sha256_bytes(json.dumps(obj, sort_keys=True, ensure_ascii=False).encode())


# ---------------------------------------------------------------------------------------------------- preflight


def load_pinned(path: str, expect_sha: str, what: str) -> tuple[bytes, str]:
    p = Path(path)
    if not p.is_file():
        raise Refused(f"no {what} at {path}: a missing {what} prevents dispatch")
    raw = p.read_bytes()
    got = sha256_bytes(raw)
    if not re.fullmatch(r"[0-9a-f]{64}", expect_sha or "") or got != expect_sha:
        raise Refused(f"{what} sha256 {got} is not the expected {expect_sha!r}")
    return raw, got


def validate_manifest(m: dict) -> list[str]:
    """Shape, counts, joins and the training-seed allowlist on every row the pilot reads."""
    from halo_env import dataset

    problems = []
    if m.get("version") != wm.VERSION or m.get("kind") != "witness-pilot-manifest" or m.get("rule") != RULE_REL:
        problems.append(f"version/kind/rule {m.get('version')!r}/{m.get('kind')!r}/{m.get('rule')!r}")
        return problems
    tr = m.get("train", {})
    if tr.get("trained_tokens_pinned") != THRESHOLDS["trained_tokens_pinned"] or tr.get("token_tolerance") != THRESHOLDS["token_tolerance"]:
        problems.append(f"manifest token pin {tr.get('trained_tokens_pinned')!r} (tolerance {tr.get('token_tolerance')!r}) "
                        f"is not the rule's {THRESHOLDS['trained_tokens_pinned']} ({THRESHOLDS['token_tolerance']})")
    b = tr.get("budget", {})
    if b.get("fit_ttl_s") != TTL_MAX_S["fit"] or b.get("max_h100_s") != MAX_H100_S_CAP:
        problems.append(f"manifest fit TTL {b.get('fit_ttl_s')!r} / cap {b.get('max_h100_s')!r} are not the rule's "
                        f"{TTL_MAX_S['fit']} / {MAX_H100_S_CAP}")
    if (b.get("pack") or {}).get("max_length") != FIT_RECIPE["max_length"] or (b.get("pack") or {}).get("strategy") != FIT_RECIPE["packing_strategy"]:
        problems.append(f"manifest packing {b.get('pack')!r} is not CW's")
    if tr.get("pairs") != [e.get("pair") for e in m.get("fit_pool", [])]:
        problems.append("the trained pairs are not every fit-pool pair in pool order")
    if len(m.get("fit_pool", [])) != 384:
        problems.append(f"fit pool {len(m.get('fit_pool', []))} != 384")
    if len(m.get("check", [])) != THRESHOLDS["check_pairs"]:
        problems.append(f"check {len(m.get('check', []))} != {THRESHOLDS['check_pairs']}")
    if len(m.get("controls", {}).get("ids", [])) != THRESHOLDS["controls"]:
        problems.append("controls != 32")
    if len(m.get("parity_rows", [])) < THRESHOLDS["parity"]["rows_min"]:
        problems.append("fewer than 4 parity rows")
    rows = m.get("rows", {})
    need = [e[k] for e in m.get("fit_pool", []) + m.get("check", []) for k in ("definite", "open")]
    need += m.get("controls", {}).get("ids", []) + m.get("parity_rows", [])
    missing = sorted(set(need) - set(rows))
    if missing:
        problems.append(f"{len(missing)} referenced rows missing, e.g. {missing[0]}")
    fit, chk = set(m["split"]["fit_skeletons"]), set(m["split"]["check_skeletons"])
    if fit & chk or len(fit) != 8 or len(chk) != 8:
        problems.append("fit and check skeletons are not two disjoint sets of 8")
    if {e["skeleton"] for e in m.get("check", [])} != chk or {e["skeleton"] for e in m.get("fit_pool", [])} != fit:
        problems.append("pairs sit outside their role's skeletons")
    if any(rows.get(i, {}).get("skeleton") in fit for i in m.get("controls", {}).get("ids", [])):
        problems.append("a control sits in a fit skeleton")
    if not set(m.get("train", {}).get("pairs", [])) <= {e["pair"] for e in m.get("fit_pool", [])}:
        problems.append("trained pairs outside the pool")
    seeds = [(i, r.get("seed")) for i, r in rows.items()] + [(r["id"], r.get("seed")) for r in m.get("retention", {}).get("rows", [])]
    for i, s in seeds:
        if s is None or not (dataset.is_training_seed(int(s)) and dataset.eval_block_of(int(s)) is None):
            problems.append(f"{i}: seed {s!r} is not a training seed")
    return problems


def _stubbed(name: str):
    """Import one of the launcher's modal modules with Modal stubbed (decorators return the function)."""
    class _Any:
        def __init__(self, *a, **k):
            pass

        def __call__(self, *a, **k):
            return a[0] if a and callable(a[0]) and not k else self

        def __getattr__(self, _):
            return self

    stub = types.ModuleType("modal")
    stub.__getattr__ = lambda _: _Any()  # type: ignore[attr-defined]
    real = sys.modules.get("modal")
    before = dict(sys.modules)
    sys.modules["modal"] = stub
    try:
        return __import__(name)
    finally:
        # Leave sys.modules as it was: every module imported here saw the stub (bake_train's image, halo_modal's app),
        # so a later real import (calib_modal -> witness_modal -> bake_train) must load them again against real Modal.
        for k in [k for k in sys.modules if k not in before]:
            del sys.modules[k]
        for k, v in before.items():
            sys.modules[k] = v
        if real is None:
            sys.modules.pop("modal", None)
        else:
            sys.modules["modal"] = real


def check_parent(parent: str) -> dict:
    """``--parent`` must be CW's pin, and the launcher's parent_pin must accept its committed merge record."""
    if parent != CW_WEIGHTS:
        raise Refused(f"--parent {parent!r} is not the pinned CW weights {CW_WEIGHTS!r}")
    bt = _stubbed("bake_train")
    if bt.PARENT_PINS[PARENT_KEY]["weights"] != CW_WEIGHTS:
        raise Refused("the launcher's CW pin moved")
    try:
        return bt.parent_pin(PARENT_KEY, MODEL, BASE_REVISION)
    except SystemExit as e:
        raise Refused(f"CW pin refused: {e}") from None


def check_stock(stock: str) -> dict:
    if stock != STOCK_WEIGHTS:
        raise Refused(f"--stock {stock!r} is not the pinned stock parent {STOCK_WEIGHTS!r}")
    return {"model": MODEL, "revision": BASE_REVISION,
            "snapshot": f"hf/hub/models--{MODEL.replace('/', '--')}/snapshots/{BASE_REVISION}"}


def budget_plan(ttls: dict[str, int], max_h100_s: int) -> dict:
    if max_h100_s > MAX_H100_S_CAP:
        raise Refused(f"--max-h100-s {max_h100_s} is over the pilot's cap {MAX_H100_S_CAP}")
    if set(ttls) != set(SLOT_ORDER) or min(ttls.values()) <= 0:
        raise Refused(f"TTLs must be positive for {SLOT_ORDER}: {ttls}")
    over = {k: ttls[k] for k in SLOT_ORDER if ttls[k] > TTL_MAX_S[k]}
    if over:
        raise Refused(f"TTLs {over} are over the rule's {TTL_MAX_S}")
    ceilings = {k: (ttls[k] + LAUNCH_CAP_MARGIN_S) * SLOT_GPUS[k] for k in SLOT_ORDER}
    total = sum(ceilings.values())
    if total > max_h100_s:
        raise Refused(f"slot ceilings {ceilings} sum to {total} H100-s, over --max-h100-s {max_h100_s}")
    return {"ttl_s": dict(ttls), "gpus": dict(SLOT_GPUS), "ceilings_h100_s": ceilings, "total_ceiling_h100_s": total,
            "max_h100_s": max_h100_s, "retries": 0}


# ---------------------------------------------------------------------------------------------------- slots


class SlotLedger:
    """One slot at a time, each stopped and confirmed before the next opens; an H100-second tally against the cap."""

    def __init__(self, max_h100_s: int):
        self.max_h100_s = max_h100_s
        self.live: str | None = None
        self.used_s = 0.0
        self.events: list[dict] = []

    def opening(self, name: str, ceiling_s: int) -> None:
        if self.live is not None:
            raise SlotRefused(f"slot {name!r} refused: slot {self.live!r} is still live")
        if self.used_s + ceiling_s > self.max_h100_s:
            raise SlotRefused(f"slot {name!r} refused: {self.used_s:.0f} s used + {ceiling_s} s ceiling > {self.max_h100_s}")
        self.live = name
        self.events.append({"open": name, "ceiling_h100_s": ceiling_s})

    def stopped(self, name: str, h100_s: float, confirmed: bool) -> None:
        if self.live != name:
            raise SlotRefused(f"stop of {name!r} while {self.live!r} is live")
        if not (isinstance(h100_s, (int, float)) and math.isfinite(h100_s) and h100_s >= 0):
            raise SlotRefused(f"slot {name!r} returned no finite GPU time")
        self.used_s += h100_s
        self.events.append({"stop": name, "h100_s": h100_s, "confirmed": confirmed})
        if not confirmed:
            raise SlotRefused(f"slot {name!r} not confirmed stopped")
        if self.used_s > self.max_h100_s:
            raise SlotRefused(f"ledger {self.used_s:.0f} H100-s is over the cap {self.max_h100_s}")
        self.live = None


# ---------------------------------------------------------------------------------------------------- requests


def judge_body(model: str, row: dict) -> dict:
    """The native reader's chat request (bridge ``chat_first_token``), with a request id that names the row."""
    return {"model": model, "temperature": 0.0, "max_tokens": 1, "messages": row["messages"],
            "chat_template_kwargs": {"enable_thinking": False}, "logprobs": True, "top_logprobs": TOP_LOGPROBS,
            "return_tokens_as_token_ids": False, "request_id": f"witness-{row['key']}"}


def tokenize_body(model: str, row: dict) -> dict:
    return {"model": model, "messages": row["messages"], "add_generation_prompt": True,
            "chat_template_kwargs": {"enable_thinking": False}}


def ask(model: str, row: dict, key: str, post) -> dict:
    """One row posted once through ``post(path, body, key)``: the server's tokenization, then the chat answer. A
    failed row is recorded as missing, never retried."""
    try:
        tok = post("/tokenize", tokenize_body(model, row), key)["tokens"]
        resp = post("/v1/chat/completions", judge_body(model, row), key)
        return {"key": row["key"], "prompt_len": len(tok), "prompt_sha256": sha256_json(tok), "response": resp}
    except Exception as e:  # noqa: BLE001
        return {"key": row["key"], "error": repr(e)[:400], "response": None}


def native_decision(response: dict | None, labels: list[str]) -> dict:
    """The bridge's reading of one native answer: first-token mass per label renormalized, argmax in displayed
    option order (first wins a tie). No mass, no logprobs or a missing answer is uncalibrated."""
    from agentrun_bridge.openai import _chat_candidates, _label_distribution

    if not response:
        return {"calibrated": False, "choice": None, "probabilities": None, "logprobs": None}
    cands = _chat_candidates(response)
    p = _label_distribution(cands, labels)
    if p is None:
        return {"calibrated": False, "choice": None, "probabilities": None, "logprobs": None}
    if not all(math.isfinite(v) for v in p.values()):
        return {"calibrated": False, "choice": None, "probabilities": None, "logprobs": None, "nonfinite": True}
    best = max(p.values())
    return {"calibrated": True, "choice": next(lab for lab in labels if p[lab] == best), "probabilities": p,
            "logprobs": label_logprobs(cands, labels)}


def label_logprobs(cands: list, labels: list[str]) -> dict:
    """Each label's bare-letter logprob from the top list (the exact letter token), or None when absent."""
    out = {lab: None for lab in labels}
    for tok, lp in cands:
        if isinstance(tok, str) and tok in out and lp is not None and out[tok] is None:
            out[tok] = float(lp)
    return out


def mass_decision(answer: dict | None, labels: list[str]) -> dict:
    """One scored answer read from its complete letter masses (the scorer's ``letters``: each displayed letter's
    log-probability from the full vocabulary under the pinned token convention). The choice is the strict argmax; a
    tie names no letter. A missing, partial or nonfinite set of masses is not complete (the verdict's INCOMPLETE)."""
    lp = (answer or {}).get("letters")
    if not (isinstance(lp, dict) and set(lp) == set(labels)
            and all(isinstance(lp[x], (int, float)) and not isinstance(lp[x], bool) and math.isfinite(lp[x]) for x in labels)):
        return {"complete": False, "choice": None, "log_masses": None}
    best = max(lp[x] for x in labels)
    top = [x for x in labels if lp[x] == best]
    return {"complete": True, "choice": top[0] if len(top) == 1 else None,
            "log_masses": {x: float(lp[x]) for x in labels}}


def teach_rows(m: dict, views: list[dict], code: dict) -> list[dict]:
    """The teach slot's rows: both views of every fit-pool row, each with its labels and gold letter for the CPU
    reads. No scored row is here: every scored arm, CW's included, is answered in the score slot."""
    rows = m["rows"]
    out = []
    for v in views:
        r = rows[v["id"]]
        labels = list(code["render"].LETTERS[:r["arity"]])
        for kind in FITS:
            out.append({"key": f"teach:{kind}:{r['id']}", "messages": v[kind]["messages"], "labels": labels,
                        "gold_letter": r["answer"]})
    return out


def score_rows(m: dict, code: dict, with_parity: bool = True) -> list[dict]:
    """Every check rotation, every control at its own order, and (score slot) the parity rows at their own order."""
    rows = m["rows"]
    out = []
    for e in m["check"]:
        for half in ("definite", "open"):
            for rot in wv.rotations(rows[e[half]], code):
                out.append({"key": f"score:check:{rot['id']}:r{rot['rotation']}", "messages": rot["messages"],
                            "labels": rot["labels"], "gold_letter": rot["gold_letter"], "options": rot["options"],
                            "texts": rot["texts"]})
    for rid in m["controls"]["ids"]:
        r = rows[rid]
        out.append({"key": f"score:control:{rid}:r0", "messages": r["prompt"], "labels": list("ABC"),
                    "gold_letter": r["answer"], "options": r["options"]})
    if with_parity:
        for rid in m["parity_rows"]:
            r = rows[rid]
            out.append({"key": f"parity:{rid}", "messages": r["prompt"],
                        "labels": list(code["render"].LETTERS[:r["arity"]]), "gold_letter": r["answer"]})
    return out


# ---------------------------------------------------------------------------------------------------- receipts


def receipt_problems(name: str, res: dict | None, *, dry_run: bool) -> list[str]:
    """A slot receipt is usable when present, error-free, confirmed stopped, finite and, on a real run, not dry."""
    if not isinstance(res, dict):
        return [f"{name}: no receipt"]
    p = []
    if res.get("error"):
        p.append(f"{name}: {str(res['error'])[:200]}")
    if res.get("stopped") is not True:
        p.append(f"{name}: not confirmed stopped")
    g = res.get("gpu_s")
    if not (isinstance(g, (int, float)) and math.isfinite(g)):
        p.append(f"{name}: gpu_s {g!r} not finite")
    if res.get("dry") and not dry_run:
        p.append(f"{name}: a dry-mode receipt reached a real verdict")
    if res.get("dry") is None:
        p.append(f"{name}: receipt does not say whether it is dry")
    return p


def join_answers(rows: list[dict], answers: list[dict], what: str) -> dict[str, dict]:
    """Answers joined to rows by exact key: every row answered exactly once and no extra key, else Incomplete."""
    want = [r["key"] for r in rows]
    got = Counter(a.get("key") for a in answers)
    missing = [k for k in want if got[k] == 0]
    dup = [k for k, n in got.items() if n > 1]
    extra = sorted(set(got) - set(want))
    if missing or dup or extra:
        raise Incomplete(f"{what}: join failed (missing {len(missing)}, duplicate {len(dup)}, extra {len(extra)}; "
                         f"e.g. {(missing + dup + extra)[:2]})")
    return {a["key"]: a for a in answers}


def decide(rows: list[dict], joined: dict[str, dict]) -> dict[str, dict]:
    return {r["key"]: native_decision(joined[r["key"]].get("response"), r["labels"]) for r in rows}


def controls_right(rows: list[dict], answers: list[dict]) -> list[str]:
    """The controls CW answers right (rotation 0, the strict argmax of its complete letter masses), from its scored
    answers: the score slot records this list after CW's forward and before any adapter is applied, and the driver
    recomputes it to check the record."""
    by = {a.get("key"): a for a in answers}
    out = []
    for r in rows:
        if r["key"].startswith("score:control:"):
            if mass_decision(by.get(r["key"]), r["labels"])["choice"] == r["gold_letter"]:
                out.append(r["key"].split(":", 2)[2].rsplit(":", 1)[0])
    return out


# ---------------------------------------------------------------------------------------------------- distillation


def draw_letter(p: dict[str, float], labels: list[str], u: float) -> str:
    """The first letter, in letter order, at which the cumulative label probability exceeds u (unrounded)."""
    acc = 0.0
    for lab in labels:
        acc += p[lab]
        if u < acc:
            return lab
    return labels[-1]  # u within float rounding of 1.0


def body_tools(value, rid: str = ""):
    """A trained row's tool declarations decoded at load, as Halo's SFT render reads them (a JSON string such as the
    manifests' ``"null"`` is decoded; empty is none): a list or None. Anything else is refused, as the tokenizer's chat
    template would refuse it after the slot has started."""
    try:
        tools = cc.row_tools({"tools": value})
    except (TypeError, ValueError) as e:
        raise Incomplete(f"{rid}: tools {value!r} do not decode ({e})") from None
    if tools is not None and not isinstance(tools, list):
        raise Incomplete(f"{rid}: tools must be a list or none, not {type(tools).__name__} ({value!r})")
    return tools


def train_lengths(tok, rows: list[dict], eos_token_ids) -> list[int]:
    """Each trained row's token count exactly as Halo's SFT tokenizes it (``tokenize_training_conversation`` under
    the tokenizer's chat template, which the caller sets to the SFT template; tools read by ``resolve_row_tools`` from
    the ``tools`` field; the final turn closed at a terminator), the ids read by ``drift.prompt_ids``."""
    wm._halo_packer()  # Halo on the path (installed in the image; HALO_ROOT on the CPU)
    from halo.data.chat_render import tokenize_training_conversation

    out = []
    for r in rows:
        row = {"messages": r["messages"], "tools": body_tools(r.get("tools"), r.get("id", ""))}
        enc = tokenize_training_conversation(tok, row["messages"], row, frozenset(eos_token_ids),
                                             conversation_field="messages", tools_field="tools")
        ids = drift.prompt_ids(enc)
        if not all(type(i) is int for i in ids):
            raise Incomplete(f"{r.get('id')}: token ids are not ints ({ids[:3]!r})")
        out.append(len(ids))
    return out


def body_estimates(m: dict) -> list[int]:
    """The manifest's calibrated token count of each trained row, in the fits' row order (retention, then every pool
    pair's definite and open bodies): the estimate the slot's count guard compares with."""
    pool = {e["pair"]: e for e in m["fit_pool"]}
    return [r["cal_tokens"] for r in m["retention"]["rows"]] + [
        wm.cal_tokens_exact(m["rows"][pool[p][h]]) for p in m["train"]["pairs"] for h in ("definite", "open")]


def token_count_problems(lengths: list[int], estimates: list[int]) -> list[str]:
    """The count guard: one length per estimate, every length an int of at least TOKEN_FLOOR, and the total within
    TOKEN_GUARD of the estimates' total."""
    if len(lengths) != len(estimates):
        return [f"{len(lengths)} counted rows for {len(estimates)} estimates"]
    p = []
    low = [i for i, n in enumerate(lengths) if not (type(n) is int and n >= TOKEN_FLOOR)]
    if low:
        p.append(f"{len(low)} rows count under {TOKEN_FLOOR} tokens (row {low[0]}: {lengths[low[0]]!r})")
    est = sum(estimates)
    if p or not (1 - TOKEN_GUARD) * est <= sum(lengths) <= (1 + TOKEN_GUARD) * est:
        p.append(f"counted {sum(lengths) if not low else 'n/a'} tokens against an estimate of {est} "
                 f"(allowed +/-{TOKEN_GUARD:.0%})")
    return p


def fit_bodies(m: dict, tdec: dict[str, dict]) -> tuple[dict[str, list[dict]], dict]:
    """Both fits' rows: retention rows, then every trained body in the manifest's train order, the same messages and
    order in both; each body's answer letter is drawn from its teacher with the body's shared u."""
    rows = m["rows"]
    pool = {e["pair"]: e for e in m["fit_pool"]}
    bodies: dict[str, list[dict]] = {k: [] for k in FITS}
    draws = []
    for r in m["retention"]["rows"]:
        for k in FITS:
            bodies[k].append({"id": r["id"], "messages": r["messages"], "tools": body_tools(r["tools"], r["id"])})
    for p in m["train"]["pairs"]:
        for half in ("definite", "open"):
            r = rows[pool[p][half]]
            u = wm.u_of(r["id"])
            labels = list("ABCD"[:r["arity"]])
            got = {}
            for k in FITS:
                d = tdec[f"teach:{k}:{r['id']}"]
                if not d["calibrated"]:
                    raise Incomplete(f"teacher {k} uncalibrated on trained body {r['id']}")
                got[k] = draw_letter(d["probabilities"], labels, u)
                bodies[k].append({"id": r["id"], "messages": r["prompt"] + [{"role": "assistant", "content": got[k]}],
                                  "tools": None})
            draws.append({"id": r["id"], "u": u, **got, "gold": r["answer"]})
    a, b = bodies["witness"], bodies["control"]
    if [x["id"] for x in a] != [x["id"] for x in b] or any(
            x["messages"][:-1] != y["messages"][:-1] or x.get("tools") != y.get("tools") for x, y in zip(a, b)):
        raise Incomplete("the two fits' bodies differ")
    report = {"rows": len(a), "trained_bodies": len(draws), "retention_rows": len(m["retention"]["rows"]),
              "letters": {k: dict(Counter(d[k] for d in draws)) for k in FITS},
              "agree_with_gold": {k: sum(d[k] == d["gold"] for d in draws) for k in FITS},
              "differ_between_fits": sum(d["witness"] != d["control"] for d in draws),
              "bodies_sha256": sha256_json([x["messages"][:-1] for x in a]), "draws": draws}
    return bodies, report


def fit_steps(packs: int) -> int:
    """Optimizer updates for the frozen recipe: whole epochs of ceil(packs / ranks) per-rank batches of one pack."""
    r = FIT_RECIPE
    return r["epochs"] * math.ceil(packs / (r["ranks"] * r["per_device_train_batch_size"] * r["gradient_accumulation_steps"]))


def token_max() -> int:
    """The token clause: a fit's recount may exceed the pinned count by at most the tolerance (554,742 -> 560,289)."""
    return math.floor(round(THRESHOLDS["trained_tokens_pinned"] * (1 + THRESHOLDS["token_tolerance"]), 6))


def pack_plan(lengths: list[int]) -> dict:
    """One fit's packs: Halo's packer (CW's bfd, max length 8,192) on its rows' token lengths in row order. The
    layout sha covers the lengths and every pack's rows in place order, so two fits share it only if their pack count,
    boundaries and row order are identical."""
    layout = wm.pack_layout(list(lengths), FIT_RECIPE["max_length"])
    return {"rows": len(lengths), "tokens": sum(lengths), "packs": len(layout), "steps": fit_steps(len(layout)),
            "pack_layout_sha256": sha256_json({"lengths": list(lengths), "packs": layout})}


def fit_plan_problems(fits: dict[str, dict], n_rows: dict[str, int] | None = None) -> list[str]:
    """The fit slot's go/no-go before any training, re-applied by the driver to the receipt: each fit's recount within
    the token clause, its steps 3 epochs of its packs, and the two fits' layouts identical."""
    p = []
    for k in FITS:
        f = fits.get(k) or {}
        t = f.get("tokens")
        if not (isinstance(t, int) and 0 < t <= token_max()):
            p.append(f"fit {k}: token count {t!r} not within the pinned {THRESHOLDS['trained_tokens_pinned']} + "
                     f"{THRESHOLDS['token_tolerance']:.0%} ({token_max()})")
        n = f.get("packs")
        if not (isinstance(n, int) and n > 0 and f.get("steps") == fit_steps(n)):
            p.append(f"fit {k}: {n!r} packs and {f.get('steps')!r} steps are not 3 epochs of ceil(packs / 2)")
        if not re.fullmatch(r"[0-9a-f]{64}", str(f.get("pack_layout_sha256") or "")):
            p.append(f"fit {k}: no pack layout")
        if n_rows is not None and f.get("rows") != n_rows.get(k):
            p.append(f"fit {k}: {f.get('rows')!r} rows packed, {n_rows.get(k)!r} sent")
    lay = [(fits.get(k) or {}).get("pack_layout_sha256") for k in FITS]
    if lay[0] != lay[1]:
        p.append(f"the two fits' pack layouts differ ({lay[0]!r} vs {lay[1]!r}): packing must be identical")
    return p


def teacher_accuracy(m: dict, teach: list[dict], tdec: dict[str, dict]) -> dict:
    out = {}
    for k in FITS:
        rows = [r for r in teach if r["key"].startswith(f"teach:{k}:")]
        right = sum(tdec[r["key"]]["choice"] == r["gold_letter"] for r in rows)
        by_end = Counter((r["key"].rsplit("/", 1)[1], tdec[r["key"]]["choice"] == r["gold_letter"]) for r in rows)
        out[k] = {"rows": len(rows), "correct": right,
                  "definite_correct": by_end[("D", True)], "open_correct": by_end[("O", True)],
                  "uncalibrated": sum(not tdec[r["key"]]["calibrated"] for r in rows)}
    return out


# ---------------------------------------------------------------------------------------------------- parity


def parity_check(m: dict, rows: list[dict], native_tok: dict[str, dict], native: dict[str, dict],
                 scorer_tok: dict[str, dict], base: dict[str, dict]) -> dict:
    """The rule's parity gate: rendering on every scored row and base logprobs on the parity rows."""
    tol = THRESHOLDS["parity"]
    problems = []
    rows_by = {r["key"]: r for r in rows}
    for r in rows:
        if r["key"].startswith("score:") and r["key"].endswith(":r0"):
            rid = r["key"].split(":", 2)[2].rsplit(":", 1)[0]
            if r["messages"] != m["rows"][rid]["prompt"]:
                problems.append(f"{rid}: rotation 0 is not the unedited row")
        a, b = native_tok.get(r["key"]), scorer_tok.get(r["key"])
        if not a or not b or a.get("prompt_sha256") != b.get("prompt_sha256"):
            problems.append(f"{r['key']}: scorer token ids differ from the native server's")
    diffs, choice_bad, row_fail = [], [], []
    pkeys = [f"parity:{rid}" for rid in m["parity_rows"]]
    for k in pkeys:
        n, s = native.get(k), base.get(k)
        labels = rows_by[k]["labels"]
        if not (n and s and n["calibrated"] and s["calibrated"]):
            row_fail.append(k)
            continue
        ln, ls = n["logprobs"], s["logprobs"]
        if any(ln.get(x) is None or ls.get(x) is None for x in labels):
            row_fail.append(k)
            continue
        diffs += [abs(ln[x] - ls[x]) for x in labels]
        srt = sorted((ln[x] for x in labels), reverse=True)
        if srt[0] - srt[1] >= tol["choice_margin"] and n["choice"] != s["choice"]:
            choice_bad.append(k)
    mean_abs = sum(diffs) / len(diffs) if diffs else None
    max_abs = max(diffs) if diffs else None
    ok = (not problems and not row_fail and not choice_bad and len(pkeys) >= tol["rows_min"] and diffs
          and all(math.isfinite(x) for x in diffs) and mean_abs <= tol["mean_abs_max"] and max_abs <= tol["max_abs_max"])
    return {"ok": bool(ok), "rendering_problems": problems[:20], "rendering_problem_count": len(problems),
            "parity_rows": len(pkeys), "rows_failed": row_fail, "choice_disagreements": choice_bad,
            "mean_abs_label_logprob_diff": mean_abs, "max_abs_label_logprob_diff": max_abs, "tolerances": tol}


# ---------------------------------------------------------------------------------------------------- verdict


def solved_map(m: dict, rows: list[dict], dec: dict[str, dict], prefix: str) -> dict[str, bool]:
    """Every check half: solved when every rotation's chosen letter names the gold option."""
    by_half: dict[str, list[bool]] = {}
    for r in rows:
        if not r["key"].startswith("score:check:"):
            continue
        rid = r["key"].split(":", 2)[2].rsplit(":", 1)[0]
        d = dec.get(prefix + r["key"].removeprefix("score:"))
        rot = {"labels": r["labels"], "options": r["options"], "gold_letter": r["gold_letter"]}
        by_half.setdefault(rid, []).append(wv.semantic_correct(rot, d["choice"] if d else None))
    want = {e[h] for e in m["check"] for h in ("definite", "open")}
    if set(by_half) != want:
        raise Incomplete("check halves do not join the manifest exactly")
    return {rid: all(v) for rid, v in by_half.items()}


def half_tables(m: dict, rows: list[dict], dec: dict[str, dict], prefix: str) -> tuple[dict, dict, dict]:
    """Every check half as a rotation table for the margin count and the oracle, by arity: ``ell`` [rotation][slot]
    the complete letter log masses, ``opt`` the semantic option at each slot (indices into rotation 0's order),
    ``gold``, ``unclear`` (the option named "unclear"), ``longest`` [rotation] (the longest displayed option text by
    characters, ties to the earliest displayed). Returns (halves by arity, pairs by arity as index pairs, the index
    of each half id). Both halves of a pair must share an arity; a missing or incomplete mass is INCOMPLETE."""
    by: dict[str, dict[int, dict]] = {}
    for r in rows:
        if r["key"].startswith("score:check:"):
            rid, rk = r["key"].split(":", 2)[2].rsplit(":", 1)
            by.setdefault(rid, {})[int(rk[1:])] = r
    halves: dict[int, list[dict]] = {}
    index: dict[str, tuple[int, int]] = {}
    for e in m["check"]:
        ar = {len(by.get(e[h], {}).get(0, {}).get("labels", [])) for h in ("definite", "open")}
        if len(ar) != 1 or ar == {0}:
            raise Incomplete(f"pair {e['pair']}: its halves do not share an arity")
        for h in ("definite", "open"):
            rid = e[h]
            rots = by[rid]
            a = len(rots[0]["labels"])
            if sorted(rots) != list(range(a)):
                raise Incomplete(f"{rid}: rotations {sorted(rots)} are not 0..{a - 1}")
            names0 = rots[0]["options"]
            gold = names0.index(rots[0]["options"][rots[0]["labels"].index(rots[0]["gold_letter"])])
            ell, opt, longest = [], [], []
            for k in range(a):
                r = rots[k]
                d = dec.get(prefix + r["key"].removeprefix("score:"))
                if not (d and d.get("complete")):
                    raise Incomplete(f"{prefix}{rid}:r{k}: no complete letter masses")
                ell.append([d["log_masses"][x] for x in r["labels"]])
                opt.append([names0.index(n) for n in r["options"]])
                lens = [len(t) for t in r["texts"]]
                longest.append(names0.index(r["options"][lens.index(max(lens))]))
            halves.setdefault(a, []).append({"rid": rid, "ell": ell, "opt": opt, "gold": gold, "longest": longest,
                                             "unclear": names0.index("unclear") if "unclear" in names0 else None})
            index[rid] = (a, len(halves[a]) - 1)
    pairs = {a: [(index[e["definite"]][1], index[e["open"]][1]) for e in m["check"] if index[e["definite"]][0] == a]
             for a in halves}
    return halves, pairs, index


def solved_by_tables(halves: dict, index: dict, params_by_arity: dict | None = None) -> tuple[dict, dict]:
    """{half id: all-rotations solved} and {half id: margin-solved}, from the tables (``params_by_arity``: a
    postprocessor per arity applied first)."""
    a_ok, m_ok = {}, {}
    for a, hs in halves.items():
        H = wo.half_arrays(hs)
        x, y = wo.solved_halves(H, (params_by_arity or {}).get(str(a)))
        for i, h in enumerate(hs):
            a_ok[h["rid"]], m_ok[h["rid"]] = bool(x[i]), bool(y[i])
    return a_ok, m_ok


def paired(m: dict, a: dict, b: dict) -> dict:
    """Pairs solved by ``a`` and not ``b`` (gains) and the reverse (losses)."""
    pa = {e["pair"]: a[e["definite"]] and a[e["open"]] for e in m["check"]}
    pb = {e["pair"]: b[e["definite"]] and b[e["open"]] for e in m["check"]}
    return {"gains": sum(pa[p] and not pb[p] for p in pa), "losses": sum(pb[p] and not pa[p] for p in pa)}


def letter_shift(m: dict, dec: dict[str, dict], model: str) -> dict:
    """Report only: the centered per-letter mean logprob shift of ``model`` against CW on the controls."""
    per = {lab: [] for lab in "ABC"}
    missing = 0
    for rid in m["controls"]["ids"]:
        a, b = dec.get(f"{model}:control:{rid}:r0"), dec.get(f"cw:control:{rid}:r0")
        if not (a and b and a.get("log_masses") and b.get("log_masses")):
            missing += 3
            continue
        for lab in "ABC":
            x, y = a["log_masses"].get(lab), b["log_masses"].get(lab)
            if x is None or y is None:
                missing += 1
            else:
                per[lab].append(x - y)
    mean = {lab: (sum(v) / len(v) if v else None) for lab, v in per.items()}
    have = [v for v in mean.values() if v is not None]
    centre = sum(have) / len(have) if have else None
    return {"shift": mean, "centered": {lab: (v - centre if v is not None and centre is not None else None)
                                        for lab, v in mean.items()}, "missing": missing}


def bias_conjuncts(m: dict, rows: list[dict], dec: dict[str, dict], S: dict, pair_ok: dict) -> dict:
    """Conjuncts 8, 9 and 10 and their report, on the same 64 check pairs and the same complete masses for every arm.
    8: the margin count of W at least 8 over each of CW and the control. 9: W at least 8 over CW through the best
    fixed letter postprocessor (offsets and a prior mixture, per arity), on the all-rotations count and the margin
    count, each with its own maximizer. 10: the same with an additive bias on the "unclear" or the longest displayed
    option composed in. The maximizers are fit on the check pairs themselves, on purpose."""
    try:
        tables = {k: half_tables(m, rows, dec, f"{k}:") for k in ("cw", "witness", "control")}
    except Incomplete as e:
        return {"incomplete": str(e)}
    halves, pairs, index = tables["cw"]
    solved = {k: solved_by_tables(*[tables[k][0], tables[k][2]]) for k in tables}
    for k in tables:  # the all-rotations count from the tables is the clauses' count
        if {p: solved[k][0][e["definite"]] and solved[k][0][e["open"]] for e in m["check"] for p in [e["pair"]]} != pair_ok[k]:
            return {"incomplete": f"{k}: the rotation tables disagree with the scored decisions"}
    SM = {k: sum(solved[k][1][e["definite"]] and solved[k][1][e["open"]] for e in m["check"]) for k in tables}
    need = THRESHOLDS["pair_margin_min"]
    c8 = SM["witness"] >= max(SM["cw"], SM["control"]) + need
    orc = wo.panel_oracle(halves, pairs)
    if orc["c9_all"]["count"] < S["cw"] or orc["c9_margin"]["count"] < SM["cw"]:
        return {"incomplete": "the oracle's best is below CW's own counts: the search is not the family's"}
    c9 = S["witness"] >= orc["c9_all"]["count"] + need and SM["witness"] >= orc["c9_margin"]["count"] + need
    c10 = S["witness"] >= orc["c10_all"]["count"] + need and SM["witness"] >= orc["c10_margin"]["count"] + need

    def through(key: str) -> dict:
        params = {a: v["params"] for a, v in orc[key]["per_arity"].items()}
        a_ok, m_ok = solved_by_tables(halves, index, params)
        ok = a_ok if key.endswith("_all") else m_ok
        base = solved["cw"][0] if key.endswith("_all") else solved["cw"][1]
        pairs_ok = {e["pair"]: ok[e["definite"]] and ok[e["open"]] for e in m["check"]}
        if sum(pairs_ok.values()) != orc[key]["count"]:
            raise Incomplete(f"{key}: the chosen parameters give {sum(pairs_ok.values())}, not {orc[key]['count']}")
        per_sk = {sk: sum(pairs_ok[e["pair"]] for e in m["check"] if e["skeleton"] == sk)
                  for sk in m["split"]["check_skeletons"]}
        lost = sorted(e["pair"] for e in m["check"] if base[e["definite"]] and base[e["open"]] and not pairs_ok[e["pair"]])
        w = solved["witness"][0] if key.endswith("_all") else solved["witness"][1]
        w_gain = [e["pair"] for e in m["check"] if w[e["definite"]] and w[e["open"]]
                  and not (base[e["definite"]] and base[e["open"]])]
        return {"count": orc[key]["count"], "params": params, "per_skeleton": per_sk, "cw_pairs_lost": lost,
                "w_gains_also_solved": sum(pairs_ok[p] for p in w_gain), "w_gains": len(w_gain)}

    try:
        chosen = {k: through(k) for k in ("c9_all", "c9_margin", "c10_all", "c10_margin")}
    except Incomplete as e:
        return {"incomplete": str(e)}
    # a constant abstain bias alone (beta on "unclear", no offsets or mixture): its best all-rotations count
    abstain = None
    for beta in wo.BETAS:
        params = {str(a): {"beta": beta, "family": "unclear", "lam": 0.0, "k": None, "delta": [0.0] * a} for a in halves}
        a_ok, _ = solved_by_tables(halves, index, params)
        n = sum(a_ok[e["definite"]] and a_ok[e["open"]] for e in m["check"])
        if abstain is None or n > abstain["count"]:
            w = solved["witness"][0]
            gains = [e for e in m["check"] if w[e["definite"]] and w[e["open"]] and not pair_ok["cw"][e["pair"]]]
            abstain = {"beta": beta, "count": n, "w_gains": len(gains),
                       "w_gains_also_solved": sum(a_ok[e["definite"]] and a_ok[e["open"]] for e in gains)}
    lengths = {}
    for h in ("definite", "open"):
        n = 0
        for e in m["check"]:
            r0 = next(r for r in rows if r["key"] == f"score:check:{e[h]}:r0")
            lens = [len(t) for t in r0["texts"]]
            n += lens.index(max(lens)) == r0["labels"].index(r0["gold_letter"])
        lengths[h] = {"gold_longest": n, "pairs": len(m["check"])}
    report = {"margin_pairs": SM, "all_rotation_pairs": S, "oracle_family": orc["family"], "oracle": chosen,
              "paired": {k: {"all": paired(m, solved[k][0], solved["cw"][0]), "margin": paired(m, solved[k][1], solved["cw"][1])}
                         for k in ("control", "witness")},
              "constant_abstain": abstain, "gold_is_longest_option": lengths}
    return {"c8": c8, "c9": c9, "c10": c10, "report": report,
            "why8": f"margin pairs W {SM['witness']} vs CW {SM['cw']} / C {SM['control']}",
            "why9": f"W {S['witness']}/{SM['witness']} vs CW through the best letter postprocessor "
                    f"{orc['c9_all']['count']}/{orc['c9_margin']['count']} (all rotations / margin)",
            "why10": f"W {S['witness']}/{SM['witness']} vs CW through the best letter postprocessor with an unclear or "
                     f"longest-option bias {orc['c10_all']['count']}/{orc['c10_margin']['count']} (all rotations / margin)"}


def verdict(m: dict, rows: list[dict], dec: dict[str, dict], parity: dict, receipts: dict[str, dict], *,
            dry_run: bool, cw_controls: list[str] | None, teacher: dict | None = None,
            extra_incomplete: list[str] | None = None) -> dict:
    """The rule, applied exactly. ``dec`` holds every model's decisions keyed ``<model>:<kind>:<id>:r<k>`` for
    model in cw, witness, control, all from the score slot's HF engine. ``cw_controls`` is the score slot's record of
    the controls CW got right, made before any adapter was applied; it must equal CW's scored answers."""
    inc = list(extra_incomplete or [])
    for name in SLOT_ORDER:
        inc += receipt_problems(name, receipts.get(name), dry_run=dry_run)
    dry = any((receipts.get(n) or {}).get("dry") for n in SLOT_ORDER)
    out: dict = {"thresholds": THRESHOLDS, "dry": dry, "teacher_accuracy": teacher}
    scored = [f"{k}:{r['key'].removeprefix('score:')}" for k in ("cw", "witness", "control") for r in rows
              if r["key"].startswith("score:")]
    partial = [k for k in scored if not (dec.get(k) or {}).get("complete")]
    if partial:
        inc.append(f"{len(partial)} scored answers without complete letter masses, e.g. {partial[0]}")
    try:
        solved = {k: solved_map(m, rows, dec, f"{k}:") for k in ("cw", "witness", "control")}
    except Incomplete as e:
        inc.append(str(e))
        solved = None
    reasons: list[str] = []
    if solved:
        pair_ok = {k: {e["pair"]: solved[k][e["definite"]] and solved[k][e["open"]] for e in m["check"]} for k in solved}
        S = {k: sum(v.values()) for k, v in pair_ok.items()}
        c1 = S["witness"] - S["cw"] >= THRESHOLDS["pair_margin_min"] and S["witness"] - S["control"] >= THRESHOLDS["pair_margin_min"]
        per_sk = {}
        for sk in m["split"]["check_skeletons"]:
            ps = [e["pair"] for e in m["check"] if e["skeleton"] == sk]
            per_sk[sk] = {k: sum(pair_ok[k][p] for p in ps) for k in pair_ok}
        improved = [sk for sk, c in per_sk.items() if c["witness"] > c["cw"] and c["witness"] > c["control"]]
        c2 = len(improved) >= THRESHOLDS["skeletons_improved_min"]
        D = [e["definite"] for e in m["check"] if solved["cw"][e["definite"]]]
        lost = [d for d in D if not solved["witness"][d]]
        c3 = len(lost) <= THRESHOLDS["definite_losses_max"]
        ctl = {}
        for k in ("cw", "witness", "control"):
            ctl[k] = {}
            for rid in m["controls"]["ids"]:
                d = dec.get(f"{k}:control:{rid}:r0")
                ctl[k][rid] = bool(d and d["choice"] == m["rows"][rid]["answer"])
        cw_scored = [rid for rid, ok in ctl["cw"].items() if ok]
        if cw_controls is None:
            inc.append("no record from the score slot of the controls CW got right")
            cw_right = cw_scored
        else:
            if sorted(cw_controls) != sorted(cw_scored):
                inc.append(f"the score slot's CW control record ({len(cw_controls)}) does not match CW's scored "
                           f"answers ({len(cw_scored)})")
            cw_right = [rid for rid in m["controls"]["ids"] if rid in set(cw_controls)]
        if len(cw_right) < THRESHOLDS["controls"]:
            inc.append(f"CW correct on {len(cw_right)} of {THRESHOLDS['controls']} controls in this run: the fixed "
                       "panel is not available")
        kept = sum(ctl["witness"][rid] for rid in cw_right)
        c4 = len(cw_right) == THRESHOLDS["controls"] and kept == len(cw_right)
        margin = bias_conjuncts(m, rows, dec, S, pair_ok)
        if margin.get("incomplete"):
            inc.append(margin["incomplete"])
        out.update({"solved_pairs": S, "per_skeleton": per_sk, "skeletons_improved": improved,
                    "cw_definites_solved": len(D), "definites_lost": lost, "controls_cw_right": len(cw_right),
                    "controls_kept": {k: sum(ctl[k][rid] for rid in cw_right) for k in ctl},
                    "clauses": {"1": c1, "2": c2, "3": c3, "4": c4, "8": margin.get("c8", False),
                                "9": margin.get("c9", False), "10": margin.get("c10", False),
                                "parity": bool(parity.get("ok"))},
                    "bias": margin.get("report"),
                    "letter_shift": {k: letter_shift(m, dec, k) for k in ("witness", "control")}})
        for n, okc, why in (("1", c1, f"solved pairs W {S['witness']} vs CW {S['cw']} / C {S['control']}"),
                            ("2", c2, f"{len(improved)} skeletons improved"),
                            ("3", c3, f"{len(lost)} CW-right definites lost"),
                            ("4", c4, f"controls kept {kept}/{len(cw_right)} (CW right {len(cw_right)})"),
                            ("8", margin.get("c8", False), margin.get("why8", "")),
                            ("9", margin.get("c9", False), margin.get("why9", "")),
                            ("10", margin.get("c10", False), margin.get("why10", ""))):
            if not okc:
                reasons.append(f"clause {n} missed: {why}")
    if not parity.get("ok"):
        reasons.append(f"unavailable parity: {json.dumps({k: parity.get(k) for k in ('rendering_problem_count', 'rows_failed', 'choice_disagreements', 'mean_abs_label_logprob_diff', 'max_abs_label_logprob_diff')})}")
    out["parity"] = parity
    if inc:
        out.update({"verdict": "DISCARD", "incomplete": True, "reasons": [f"INCOMPLETE: {x}" for x in inc] + reasons})
    elif reasons or not solved:
        out.update({"verdict": "DISCARD", "incomplete": False, "reasons": reasons})
    else:
        out.update({"verdict": "PURSUE", "incomplete": False, "reasons": []})
    return out


# ---------------------------------------------------------------------------------------------------- the attempt


def prepare(m: dict, code: dict) -> dict:
    views = wv.build_views(m, code)
    bad = [v["id"] for v in views if not wv.length_ok(v)]
    if bad:
        raise Refused(f"{len(bad)} views outside the length tolerance, e.g. {bad[0]}")
    teach = teach_rows(m, views, code)
    score = score_rows(m, code)
    return {"views": views, "teach": teach, "score": score,
            "views_sha256": sha256_json([[v["witness"]["messages"], v["control"]["messages"]] for v in views]),
            "teach_sha256": sha256_json(teach), "score_sha256": sha256_json(score)}


def run_attempt(m: dict, prep: dict, slots, ledger: SlotLedger, plan: dict, out: Path, *, dry_run: bool) -> tuple[dict, int]:
    def write(name: str, obj) -> None:
        (out / name).write_text(json.dumps(obj, indent=1, sort_keys=True) + "\n")

    receipts: dict[str, dict] = {}
    dec: dict[str, dict] = {}
    cw_record: list[str] | None = None
    teacher = None
    parity: dict = {"ok": False, "why": "not reached"}
    inc: list[str] = []
    try:
        # teach
        ledger.opening("teach", plan["ceilings_h100_s"]["teach"])
        res = slots.teach(prep["teach"], plan["ttl_s"]["teach"])
        ledger.stopped("teach", res.get("gpu_s", float("nan")) * SLOT_GPUS["teach"], res.get("stopped") is True)
        receipts["teach"] = {k: v for k, v in res.items() if k != "answers"}
        write("teach.answers.json", res.get("answers", []))
        if receipt_problems("teach", res, dry_run=dry_run):
            raise Incomplete(f"teach: {receipt_problems('teach', res, dry_run=dry_run)}")
        joined = join_answers(prep["teach"], res["answers"], "teach")
        tdec = decide(prep["teach"], joined)
        teacher = teacher_accuracy(m, prep["teach"], tdec)
        bodies, fit_report = fit_bodies(m, tdec)
        write("fit.bodies.json", {"report": fit_report, "bodies_sha256": {k: sha256_json(v) for k, v in bodies.items()}})
        slots.checkpoint("bodies")
        # fit
        ledger.opening("fit", plan["ceilings_h100_s"]["fit"])
        res = slots.fit(bodies, plan["ttl_s"]["fit"], body_estimates(m))
        ledger.stopped("fit", res.get("gpu_s", float("nan")) * SLOT_GPUS["fit"], res.get("stopped") is True)
        receipts["fit"] = res
        write("fit.receipt.json", res)
        p = receipt_problems("fit", res, dry_run=dry_run)
        p += fit_plan_problems(res.get("fits") or {}, {k: len(bodies[k]) for k in FITS})
        for k in FITS:
            f = (res.get("fits") or {}).get(k) or {}
            if f.get("rc") != 0 or not f.get("adapter_rel"):
                p.append(f"fit {k}: rc {f.get('rc')!r}, adapter {f.get('adapter_rel')!r}")
            if f.get("bodies_sha256") != sha256_json(bodies[k]):
                p.append(f"fit {k}: trained bodies are not the ones sent")
            if f.get("parent") != CW_WEIGHTS:
                p.append(f"fit {k}: parent {f.get('parent')!r} is not CW")
        if p:
            raise Incomplete(f"fit: {p}")
        slots.checkpoint("adapters")
        # score
        ledger.opening("score", plan["ceilings_h100_s"]["score"])
        res = slots.score(prep["score"], {k: res["fits"][k]["adapter_rel"] for k in FITS}, plan["ttl_s"]["score"])
        ledger.stopped("score", res.get("gpu_s", float("nan")) * SLOT_GPUS["score"], res.get("stopped") is True)
        receipts["score"] = {k: v for k, v in res.items() if k not in ("native", "scorer")}
        write("score.answers.json", {"native": res.get("native"), "scorer": res.get("scorer")})
        if receipt_problems("score", res, dry_run=dry_run):
            raise Incomplete(f"score: {receipt_problems('score', res, dry_run=dry_run)}")
        nat = join_answers(prep["score"], res["native"]["tokenize"], "native tokenize")
        prow = [r for r in prep["score"] if r["key"].startswith("parity:")]
        native = decide(prow, join_answers(prow, res["native"]["parity"], "native parity"))
        sc = res["scorer"]
        if res.get("order") != SCORE_ORDER:
            raise Incomplete(f"score phases ran in the order {res.get('order')!r}, not {SCORE_ORDER}")
        stok = join_answers(prep["score"], sc["tokenize"], "scorer tokenize")
        jcw = join_answers(prep["score"], sc["cw"], "scorer cw")  # CW's arm: no adapter
        base = decide(prow, jcw)  # parity reads the top-20 answer, as the native server returns it
        srows = [r for r in prep["score"] if r["key"].startswith("score:")]
        dec.update({f"cw:{r['key'].removeprefix('score:')}": mass_decision(jcw[r["key"]], r["labels"]) for r in srows})
        cw_record = sc.get("cw_controls")
        for k in FITS:
            j = join_answers(srows, sc[k], f"scorer {k}")
            dec.update({f"{k}:{r['key'].removeprefix('score:')}": mass_decision(j[r["key"]], r["labels"]) for r in srows})
        parity = parity_check(m, prep["score"], nat, native, stok, base)
    except Incomplete as e:
        inc.append(str(e))
    except SlotRefused as e:
        inc.append(str(e))
    v = verdict(m, prep["score"], dec, parity, receipts, dry_run=dry_run, cw_controls=cw_record, teacher=teacher,
                extra_incomplete=inc)
    v["ledger"] = {"events": ledger.events, "used_h100_s": ledger.used_s}
    write("decisions.json", dec)
    write("verdict.json", v)
    write("ledger.json", {"events": ledger.events, "used_h100_s": ledger.used_s})
    if dry_run:  # a dry run is never a decision: what the rule would read is kept, the verdict is DISCARD
        complete = not v["incomplete"] and all(n in receipts for n in SLOT_ORDER)
        v.update({"would_be": v["verdict"], "verdict": "DISCARD", "incomplete": True,
                  "reasons": ["INCOMPLETE: dry-mode receipts (a dry run is never a decision)"] + v["reasons"]})
        write("verdict.json", v)
        return v, 0 if complete else 3
    return v, 3 if v["incomplete"] else 0


# ---------------------------------------------------------------------------------------------------- dry slots


def _fake_top(labels: list[str], probs: list[float]) -> dict:
    lp = [math.log(max(p, 1e-12)) for p in probs]
    top = sorted(zip(labels, lp), key=lambda x: -x[1])
    top += [(f"tok{i}", -12.0 - i) for i in range(TOP_LOGPROBS - len(top))]
    content = {"token": top[0][0], "logprob": top[0][1], "top_logprobs": [{"token": t, "logprob": v} for t, v in top]}
    return {"choices": [{"index": 0, "logprobs": {"content": [content]}}]}


def _hu(*parts: str) -> float:
    return int(hashlib.sha256("|".join(("dry",) + parts).encode()).hexdigest()[:12], 16) / float(16 ** 12)


def _fake_probs(row: dict, skill: float, who: str) -> list[float]:
    """A synthetic answer that names the gold option with probability about ``skill``."""
    labels, gold = row["labels"], row["gold_letter"]
    right = _hu(who, row["key"]) < skill
    pick = gold if right else labels[int(_hu(who, "alt", row["key"]) * len(labels)) % len(labels)]
    return [0.7 if lab == pick else 0.3 / (len(labels) - 1) for lab in labels]


def dry_lengths(bodies: list[dict]) -> list[int]:
    """The dry fit slot's token count: the manifest's calibrated count (an exact-pair body at 3.17 characters per
    token, a retention row at 3.66, plus the template's tokens per message), so a dry run packs as the pin did."""
    out = []
    for b in bodies:
        rate = wm.CAL_EXACT_CHARS_PER_TOKEN if b["id"].startswith("exact/") else wm.CAL_FREE_CHARS_PER_TOKEN
        chars = sum(len(x.get("content") or "") for x in b["messages"])
        if not b["id"].startswith("exact/"):
            chars += len(json.dumps(b.get("tools") or []))
        out.append(math.ceil(chars / rate) + wm.TEMPLATE_TOKENS_PER_MESSAGE * len(b["messages"]))
    return out


def fake_hard(pair: str) -> bool:
    """The dry slots' hard pairs: about half, by a fixed hash of the pair id."""
    return _hu("hard", pair) < 0.5


def fake_logits(row: dict, arm: str) -> dict[str, float]:
    """The dry slots' check answers: an equivariant parent (no letter bias) with a real semantic error the witness
    fixes and no constant bias can. On a hard pair, CW and the control put a definite option 0.6 above "unclear" on
    the open half, and gold only 0.3 above "unclear" on the definite half; the witness raises "unclear" on the open
    half and lowers it on the definite half. Every other option sits 2 below. Easy pairs: gold 2 above the rest."""
    rid = row["key"].split(":", 2)[2].rsplit(":", 1)[0]
    gold = row["options"][row["labels"].index(row["gold_letter"])]
    out = {}
    for lab, o in zip(row["labels"], row["options"]):
        v = 0.0 if o == gold else -2.0
        if fake_hard(rid.rsplit("/", 1)[0]):
            if gold == "unclear":  # open half: a definite option on top for CW and the control
                rival = next(x for x in sorted(row["options"]) if x != "unclear")
                v = 0.0 if o == rival else (-0.6 if o == "unclear" else -2.0)
                if arm == "witness" and o == "unclear":
                    v = 0.6
            elif o == "unclear":
                v = -1.3 if arm == "witness" else -0.3
        out[lab] = v
    return out


class FakeSlots:
    """The dry slots: deterministic synthetic answers, every receipt marked dry. ``fail`` names a slot that errors."""

    SKILL = {"cw": 0.97, "teach:witness": 0.95, "teach:control": 0.80, "witness": 0.995, "control": 0.95}

    def __init__(self, gpu_s: float = 1.0, fail: str = "", extra_tokens: int = 0, dry: bool = True,
                 unstopped: str = "", parent: str = CW_WEIGHTS, cw_record: str = "", order: list | None = None,
                 layout: str = "", tokenizer=None):
        self.gpu_s, self.fail, self.extra_tokens, self.dry, self.unstopped = gpu_s, fail, extra_tokens, dry, unstopped
        self.layout = layout
        self.tokenizer = tokenizer  # (tokenizer, eos ids): count as the fit slot does, with a real tokenizer
        self.parent, self.cw_record, self.order = parent, cw_record, order
        self.checkpoints: list[str] = []

    def checkpoint(self, what: str) -> None:
        self.checkpoints.append(what)

    def _receipt(self, name: str, **kw) -> dict:
        r = {"dry": self.dry, "stopped": self.unstopped != name, "gpu_s": self.gpu_s, "error": None, **kw}
        if self.fail == name:
            r["error"] = f"{name} failed (dry)"
        return r

    def teach(self, rows: list[dict], ttl_s: int) -> dict:
        answers = []
        for r in rows:
            who = ":".join(r["key"].split(":")[:2])
            probs = _fake_probs(r, self.SKILL[who], who)
            answers.append({"key": r["key"], "prompt_len": 100, "prompt_sha256": sha256_json(r["messages"]),
                            "response": _fake_top(r["labels"], probs)})
        return self._receipt("teach", answers=answers, served_digest="dry")

    def fit(self, bodies: dict[str, list[dict]], ttl_s: int, estimates: list[int] | None = None) -> dict:
        fits = {}
        for k, v in bodies.items():
            if self.tokenizer is not None:
                lengths = train_lengths(self.tokenizer[0], v, self.tokenizer[1])
                guard = token_count_problems(lengths, estimates or [])
                if guard:
                    return self._receipt("fit", fits={}, error=f"fit count guard refused: {guard}")
            else:  # the manifest's calibrated counts, so a dry run packs as the pin did
                lengths = list(estimates) if estimates is not None else dry_lengths(v)
            lengths[0] += self.extra_tokens
            if self.layout == "differ" and k == "control":
                lengths[-1] += 1  # one body a token longer: its pack's boundary moves
            plan = pack_plan(lengths)
            if self.layout == "missing":
                plan.pop("pack_layout_sha256")
            fits[k] = {"rc": 0, "adapter_rel": f"dry/{k}", "bodies_sha256": sha256_json(v), "parent": self.parent,
                       **plan}
        return self._receipt("fit", fits=fits)

    def score(self, rows: list[dict], adapters: dict[str, str], ttl_s: int) -> dict:
        tok = [{"key": r["key"], "prompt_sha256": sha256_json(r["messages"])} for r in rows]
        prow = [r for r in rows if r["key"].startswith("parity:")]
        parity = [{"key": r["key"], "response": _fake_top(r["labels"], _fake_probs(r, 0.6, "cw-native"))} for r in prow]

        def answer(r: dict, probs: list[float]) -> dict:
            return {"key": r["key"], "response": _fake_top(r["labels"], probs),
                    "letters": {lab: math.log(p) for lab, p in zip(r["labels"], probs)}}

        def arm(k: str) -> list[dict]:
            out = []
            for r in rows:
                if r["key"].startswith("score:control:"):
                    out.append(answer(r, [0.8 if lab == r["gold_letter"] else 0.1 for lab in r["labels"]]))
                elif r["key"].startswith("score:"):
                    lg = fake_logits(r, k)
                    z = math.log(sum(math.exp(v) for v in lg.values()))
                    out.append(answer(r, [math.exp(lg[lab] - z) for lab in r["labels"]]))
            return out

        cw = arm("cw") + parity  # the HF engine's CW with no adapter answers the parity rows as native CW did
        record = controls_right(rows, cw)
        if self.cw_record == "wrong":
            record = record[1:]
        scorer = {"tokenize": tok, "cw": cw, **({} if self.cw_record == "missing" else {"cw_controls": record}),
                  **{k: arm(k) for k in FITS}}
        return self._receipt("score", native={"tokenize": tok, "parity": parity}, scorer=scorer,
                             order=list(self.order if self.order is not None else SCORE_ORDER))


# ---------------------------------------------------------------------------------------------------- main


def dry_tokenizer(path: str | None):
    if not path:
        return None
    from transformers import AutoTokenizer

    tok = AutoTokenizer.from_pretrained(path)
    return sft_setup(tok, Path(path), (HERE / "templates" / SFT_TEMPLATE_NAME).read_text())


def sft_setup(tok, snap: Path, template: str) -> tuple:
    """The stock tokenizer as the fit slot counts with it: the SFT template as its chat template, and the model's
    terminators (``generation_config.json``'s ``eos_token_id`` where the snapshot has one, else the tokenizer's)."""
    tok.chat_template = template
    eos = None
    gc = snap / "generation_config.json"
    if gc.is_file():
        eos = json.loads(gc.read_text()).get("eos_token_id")
    if eos is None:
        eos = tok.eos_token_id
    eos = frozenset(eos if isinstance(eos, list) else [eos])
    if not eos or not all(type(i) is int for i in eos):
        raise Refused(f"no terminator ids for the SFT count ({eos!r})")
    return tok, eos


def main(argv: list[str] | None = None) -> int:
    argv = sys.argv[1:] if argv is None else list(argv)
    p = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    p.add_argument("--rule", required=True)
    p.add_argument("--expect-rule-sha", required=True)
    p.add_argument("--manifest", required=True)
    p.add_argument("--expect-manifest-sha", required=True)
    p.add_argument("--parent", required=True)
    p.add_argument("--stock", required=True)
    p.add_argument("--teach-ttl-s", type=int, required=True)
    p.add_argument("--fit-ttl-s", type=int, required=True)
    p.add_argument("--score-ttl-s", type=int, required=True)
    p.add_argument("--max-h100-s", type=int, required=True)
    p.add_argument("--out", required=True)
    p.add_argument("--dry", action="store_true", help="CPU only: fake slots, receipts marked dry")
    p.add_argument("--dry-tokenizer", help="with --dry: a directory holding the stock tokenizer's files (no weights); "
                   "the dry fit counts every trained row with it as the fit slot does, guard included")
    args = p.parse_args(argv)
    out = Path(args.out)
    try:
        _, rule_sha = load_pinned(args.rule, args.expect_rule_sha, "rule")
        raw, manifest_sha = load_pinned(args.manifest, args.expect_manifest_sha, "manifest")
        m = json.loads(raw)
        problems = validate_manifest(m)
        if problems:
            raise Refused(f"manifest refused: {problems[:8]}{' ...' if len(problems) > 8 else ''}")
        pin = check_parent(args.parent)
        stock = check_stock(args.stock)
        plan = budget_plan({"teach": args.teach_ttl_s, "fit": args.fit_ttl_s, "score": args.score_ttl_s},
                           args.max_h100_s)
        if out.exists():
            raise Refused(f"--out {out} exists: one attempt, one new directory")
        prep = prepare(m, wm.load_exact_code())
    except Refused as e:
        print(json.dumps({"rc": 2, "refused": e.msg}))
        return 2
    out.mkdir(parents=True)
    record = {"rule_sha256": rule_sha, "manifest_sha256": manifest_sha, "parent": pin["weights"], "stock": stock,
              "plan": plan, "dry": args.dry, "started": time.time(), "fit_recipe": FIT_RECIPE,
              "views_sha256": prep["views_sha256"], "teach_rows": len(prep["teach"]), "teach_sha256": prep["teach_sha256"],
              "score_rows": len(prep["score"]), "score_sha256": prep["score_sha256"]}
    (out / "plan.json").write_text(json.dumps(record, indent=1, sort_keys=True) + "\n")
    if not args.dry:
        import witness_modal  # the Modal backend: imported only for a real attempt

        v, rc = witness_modal.launch(m, prep, pin, stock, plan, out, manifest_sha=manifest_sha, rule_sha=rule_sha)
    else:
        ledger = SlotLedger(args.max_h100_s)
        v, rc = run_attempt(m, prep, FakeSlots(tokenizer=dry_tokenizer(args.dry_tokenizer)), ledger, plan, out,
                            dry_run=True)
    print(json.dumps({"rc": rc, "verdict": v["verdict"], "incomplete": v.get("incomplete"), "dry": v.get("dry"),
                      "reasons": v.get("reasons", [])[:4], "used_h100_s": v.get("ledger", {}).get("used_h100_s")}))
    return rc


if __name__ == "__main__":
    sys.exit(main())
