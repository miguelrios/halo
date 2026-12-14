"""Manifest builder for the counterfactual witness pilot: fit pool, check pairs, controls, retention rows, reserve.

    python3 -B modal_launch/witness_manifest.py --rows <rows.jsonl> --out recipe/qwen3.8-27b/witness/v3.1.manifest.json \\
        --reserve-out recipe/qwen3.8-27b/witness/v1.reserve.json [--report <file>]

``--rows`` is the exact-evidence rows file rebuilt at the pinned commit (``python -B -m exact.build --out <dir>``);
its sha256 must be the pinned one. Every other input is read from git at a pinned commit by exact path: the exact
package's label code, the earlier pilot's control selection and its parent answers, and the retention rows. Nothing is
globbed and no bank, sealed, held-out, fresh, reserved or gold file is read.

What it fixes, all before any inference and by hash only:

- **Split.** 16 skeletons. Check = the four skeletons of the reused controls plus the four lowest
  ``sha256("witness-v1|check-skeleton|<skeleton>")`` of the other twelve. Fit = the remaining eight.
- **Eligibility.** A pair is eligible when both halves admit two distinct completed worlds: the open half carries
  its two recorded witnesses, and the definite half leaves at least one policy variable unstated.
- **Fit pool.** 384 pairs, 48 per fit skeleton (24 three-option: 12 yes / 12 no definites; 24 four-option), drawn in
  ``sha256("witness-v1|pair|<pair>")`` order under per-skeleton caps on the definite's gold position and the open's
  "unclear" position. Rule v3: both fits train every pool pair, packed as CW's SFT packs; the fit TTL and the all-in
  cap come from CW's SFT anchor at worst case (``fit_budget``).
- **Check.** 64 pairs, 8 per check skeleton (4 three-option: 2 yes / 2 no; 4 four-option), same order and caps, the
  control compositions excluded.
- **Controls.** The earlier pilot's 32 three-option controls, reused only when every one is train-side, outside the
  fit skeletons and was answered correctly by CW in that pilot's parent read. Otherwise the build refuses.
- **Retention.** CW's own training rows that carry a training seed, in ``sha256("witness-v1|retention|<id>")`` order:
  the largest prefix within 20% of the fit's calibrated tokens. Identical bodies and order go into both fits.
- **Reserve.** The check skeletons and the control compositions, for any later fit to exclude.
"""
from __future__ import annotations

import argparse
import hashlib
import importlib
import json
import math
import re
import subprocess
import sys
import tempfile
from collections import Counter, defaultdict
from pathlib import Path

HERE = Path(__file__).resolve().parent
WORK = HERE.parent
for _p in (HERE, WORK / "bridge", WORK / "halo_env"):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

VERSION = "witness-v1"  # the hash salt of every draw; v2 keeps it, so split, pairs and controls equal v1's
RULE = "recipe/qwen3.8-27b/witness/v3.1.rule.md"
EXACT = {"commit": "8a7d487", "package": "results/lane-c/bt-exact/exact",
         "rows_sha256": "8bba0356eeebb82d3843e2a562cacfa54944054b46c6d83586743cf8982605d6",
         "build": "python -B -m exact.build --out <dir> (run from results/lane-c/bt-exact at the commit)"}
CONTROLS_SRC = {"commit": "66f953c", "selection": "results/outw/pilot-20261205T005150Z/selection.json",
                "parent_answers": "results/outw/pilot-20261205T005150Z/parent.answers.json",
                "manifest_commit": "3c1554a", "manifest": "recipe/qwen3.8-27b/outw/pilot.json",
                "manifest_sha256": "afbf078cd9773e0e4ad47d3792cb397e78ccfdf4309ef194f7045d2054b0ef65"}
RETENTION_SRC = {"commit": "473671d", "path": "recipe/qwen3.8-27b/data/r4-dose/messages.jsonl"}

N_FIT_SKELETONS = N_CHECK_SKELETONS = 8
FIT_PAIRS_PER_SKELETON = 48  # 384 pairs
CHECK_PAIRS_PER_SKELETON = 8  # 64 pairs
N_CONTROLS = 32
N_PARITY_ROWS = 8
RETENTION_SHARE_MAX = 0.20  # retention's share of a fit's trained tokens (calibrated), the largest hash-order prefix

# The fit slot's TTL and the all-in cap are derived, not chosen (rule v3): both fits train every pool pair plus the
# retention rows, packed as CW's own SFT packs, and the worst-case time comes from CW's SFT on the same image and
# trainer. Calibrated token counts (measured characters per token) size the retention and the packs.
FIT_ANCHOR = {
    "record": "ad27605:results/bakeoff/Qwen-Qwen3.8-27B/rung4-dose/sft_r4__20261203-025104-rung4-dose-Qwen3.8-27B.json",
    "tokens_record": "c205c23:recipe/qwen3.8-27b/data/r4-dose/r4dose.json measured.train_packed (real tokenizer)",
    "train_runtime_s": 192.1, "epochs": 2, "ranks": 2, "tokens_per_epoch": 155_032 + 109_487,
    "sft_wall_s": 303.5, "local_wall_s": 339.6}
FIT_TIME = {"gpus": 2, "launch_margin_s": 17, "fits": 2, "epochs": 3, "overhead_factor": 1.5, "token_rate_factor": 1.25,
            "step_allowance_s": 1.0, "parent_hash_worst_s": 318.5, "teach_ceiling_h100_s": 717,
            "score_ceiling_h100_s": 1067, "all_in_factor": 1.05}
PACK = {"max_length": 8192, "strategy": "bfd", "source": "c205c23:recipe/qwen3.8-27b/r4_sft.yaml lines 26-27, 36 "
        "(max_length 8192, packing true, flash_attention_2); Halo's default packer (bfd, not padding-free, no tree)"}
# Calibrated characters per token, template included: exact rows' measured minimum (64 rows of the earlier pilot's
# parent read) and the bmin rows' measured whole-file count (414,376 characters / 113,163 tokens = 3.66, c205c23).
CAL_EXACT_CHARS_PER_TOKEN = 3.17
CAL_FREE_CHARS_PER_TOKEN = 3.66
TOKEN_TOLERANCE = 0.01  # the slot's real count may exceed the pinned calibrated count by at most 1%
# Estimated tokens, an upper bound: exact rows measured 3.17-3.68 characters per token, chat template included
# (64 rows of the earlier pilot's parent read, prompt_len against characters); free text is bounded at 2.5.
EXACT_CHARS_PER_TOKEN = 3.0
FREE_CHARS_PER_TOKEN = 2.5
TEMPLATE_TOKENS_PER_MESSAGE = 8


class BuildRefused(SystemExit):
    def __init__(self, msg: str):
        super().__init__(msg)
        self.msg = msg


def h(*parts: str) -> str:
    return hashlib.sha256("|".join((VERSION,) + parts).encode()).hexdigest()


def sha256_bytes(b: bytes) -> str:
    return hashlib.sha256(b).hexdigest()


def git_blob(commit: str, path: str) -> bytes:
    r = subprocess.run(["git", "show", f"{commit}:{path}"], cwd=WORK, capture_output=True)
    if r.returncode != 0:
        raise BuildRefused(f"{commit}:{path} is not readable: {r.stderr.decode()[:200]}")
    return r.stdout


def load_exact_code(ref: str = EXACT["commit"]):
    """The exact package (core, render, vocab, table_enum) from git at the pinned commit, as a private package."""
    tmp = Path(tempfile.mkdtemp(prefix="wexact-"))
    pkg = tmp / "witness_exact_pinned"
    pkg.mkdir()
    (pkg / "__init__.py").write_text("")
    for name in ("core", "render", "vocab", "table_enum"):
        (pkg / f"{name}.py").write_bytes(git_blob(ref, f"{EXACT['package']}/{name}.py"))
    sys.path.insert(0, str(tmp))
    try:
        mods = {n: importlib.import_module(f"witness_exact_pinned.{n}") for n in ("core", "render", "vocab", "table_enum")}
    finally:
        sys.path.remove(str(tmp))
    return mods


def u_of(row_id: str) -> float:
    """The pre-committed uniform variate of one body, shared by both fits."""
    return int.from_bytes(hashlib.sha256(f"{VERSION}|u|{row_id}".encode()).digest()[:8], "big") / 2.0 ** 64


def composition_of(row_id: str) -> str:
    """``exact/<skeleton>/<seed>`` of a row or pair id."""
    return "/".join(row_id.split("/")[:3])


def est_tokens_exact(row: dict, answer: str = "A") -> int:
    chars = sum(len(m["content"]) for m in row["prompt"]) + len(answer)
    return math.ceil(chars / EXACT_CHARS_PER_TOKEN) + TEMPLATE_TOKENS_PER_MESSAGE * (len(row["prompt"]) + 1)


def est_tokens_free(row: dict) -> int:
    chars = sum(len(m.get("content") or "") for m in row["messages"]) + len(json.dumps(row.get("tools") or []))
    return math.ceil(chars / FREE_CHARS_PER_TOKEN) + TEMPLATE_TOKENS_PER_MESSAGE * len(row["messages"])


def cal_tokens_exact(row: dict, answer: str = "A") -> int:
    chars = sum(len(m["content"]) for m in row["prompt"]) + len(answer)
    return math.ceil(chars / CAL_EXACT_CHARS_PER_TOKEN) + TEMPLATE_TOKENS_PER_MESSAGE * (len(row["prompt"]) + 1)


def cal_tokens_free(row: dict) -> int:
    chars = sum(len(m.get("content") or "") for m in row["messages"]) + len(json.dumps(row.get("tools") or []))
    return math.ceil(chars / CAL_FREE_CHARS_PER_TOKEN) + TEMPLATE_TOKENS_PER_MESSAGE * len(row["messages"])


def fit_rates() -> dict:
    """Seconds per token per rank, and the fixed seconds of the fit slot, from the anchor, at worst case."""
    a = FIT_ANCHOR
    per_token = a["train_runtime_s"] / (a["epochs"] * a["tokens_per_epoch"] / a["ranks"])
    per_sft = a["sft_wall_s"] - a["train_runtime_s"]  # launch, model load, data prep, save
    per_slot = a["local_wall_s"] - a["sft_wall_s"]  # container start, staging, receipt
    fixed = FIT_TIME["overhead_factor"] * (per_slot + FIT_TIME["fits"] * per_sft)
    return {"per_token_s": per_token, "per_token_worst_s": per_token * FIT_TIME["token_rate_factor"],
            "per_sft_s": per_sft, "per_slot_s": per_slot, "fixed_worst_s": fixed}


def _halo_packer():
    import os

    try:
        from halo.data.pipeline import coordinated_map as cm
    except ModuleNotFoundError:
        sys.path.insert(0, os.environ.get("HALO_ROOT") or str(WORK.parent / "halo"))
        from halo.data.pipeline import coordinated_map as cm
    return cm


def pack_layout(lengths: list[int], max_length: int = PACK["max_length"]) -> list[list[int]]:
    """The packs Halo's packer makes of rows with these token lengths, in its order: each pack the row indices it
    holds, in place order. The packer is Halo's own (coordinated_map's TRL bfd, batched as it batches), so equal
    lengths in equal order give equal packs."""
    import pyarrow as pa

    cm = _halo_packer()
    packer = cm._TRL_PACKERS[PACK["strategy"]]
    packs = []
    for start in range(0, len(lengths), cm._PACK_BATCH_ROWS):
        chunk = lengths[start:start + cm._PACK_BATCH_ROWS]
        out = packer(pa.table({"input_ids": [[start + i] * n for i, n in enumerate(chunk)]}), max_length)
        for ids, seg in zip(out.column("input_ids").to_pylist(), out.column("seq_lengths").to_pylist()):
            at, rows = 0, []
            for n in seg:
                rows.append(ids[at])
                at += n
            packs.append(rows)
    return packs


def epoch_bound_s(tokens: list[int]) -> float:
    """Worst-case seconds of one packed epoch on 2 ranks, batch 1, accumulation 1: each step trains one pack per rank
    and lasts as long as its longer pack, so a step costs the allowance plus its longer pack. Over any pairing, the
    sum of the longer packs is at most the sum of the ceil(n/2) longest (one more of the longest if the sampler pads
    an odd count)."""
    n = len(tokens)
    steps = math.ceil(n / FIT_TIME["gpus"])
    top = sorted(tokens, reverse=True)
    longer = sum(top[:steps]) + (top[0] if n % 2 else 0)
    return steps * FIT_TIME["step_allowance_s"] + longer * fit_rates()["per_token_worst_s"]


def fit_budget(lengths: list[int]) -> dict:
    """Rule v3's arithmetic on the trained rows' calibrated lengths (both fits alike): packs, the epoch bound, the fit
    slot's TTL, and the all-in cap = (teach + fit slot + score) x 1.05."""
    t = FIT_TIME
    packs = pack_layout(lengths)
    pack_tokens = [sum(lengths[i] for i in p) for p in packs]
    eb = epoch_bound_s(pack_tokens)
    r = fit_rates()
    ttl = math.ceil(r["fixed_worst_s"] + t["parent_hash_worst_s"] + t["fits"] * t["epochs"] * eb)
    fit_ceiling = (ttl + t["launch_margin_s"]) * t["gpus"]
    ceilings = t["teach_ceiling_h100_s"] + fit_ceiling + t["score_ceiling_h100_s"]
    all_in = math.ceil(round(ceilings * t["all_in_factor"], 6))
    return {"rows": len(lengths), "tokens": sum(lengths), "packs": len(packs),
            "steps_per_epoch": math.ceil(len(packs) / t["gpus"]), "pack_fill": sum(pack_tokens) / (len(packs) * PACK["max_length"]),
            "longest_half_tokens": sum(sorted(pack_tokens, reverse=True)[:math.ceil(len(packs) / t["gpus"])]),
            "epoch_bound_s": eb, "rates": r, "fit_ttl_s": ttl, "fit_ceiling_h100_s": fit_ceiling,
            "ceilings_h100_s": ceilings, "max_h100_s": all_in, "max_h100_h": all_in / 3600}


def train_seed_ok(seed: int) -> bool:
    from halo_env import dataset

    return dataset.is_training_seed(int(seed)) and dataset.eval_block_of(int(seed)) is None


# ---------------------------------------------------------------------------------------------------- pairs


def letter_pos(row: dict, name: str) -> int:
    return row["options"].index(name)


def pair_facts(d: dict, o: dict) -> dict:
    """The structural facts selection reads: arity, the definite's gold class and position, the open's unclear
    position. No model output is read."""
    return {"arity": d["arity"], "def_gold": d["gold"], "def_pos": letter_pos(d, d["gold"]),
            "open_pos": letter_pos(o, "unclear")}


def eligible(d: dict, o: dict) -> bool:
    """Both halves admit two distinct completed worlds."""
    if d["endpoint"] != "definite" or o["endpoint"] != "open" or d["arity"] != o["arity"]:
        return False
    w = o.get("witnesses") or []
    if len(w) != 2 or w[0]["completion"] == w[1]["completion"]:
        return False
    return len(d["policy"]["vars"]) > len(d["evidence"])


def pairs_of(rows: list[dict]) -> dict[str, dict]:
    by: dict[str, dict] = defaultdict(dict)
    for r in rows:
        by[r["pair"]][r["endpoint"]] = r
    return {p: v for p, v in by.items() if set(v) == {"definite", "open"}}


def caps_for(n_per_skeleton: int) -> dict:
    """Per-skeleton caps: half three-option (yes/no definites split evenly), half four-option, and gold and unclear
    positions spread evenly within each arity."""
    half = n_per_skeleton // 2
    return {"arity": {3: half, 4: half}, "def_gold3": {"yes": half // 2, "no": half // 2},
            "pos": {3: math.ceil(half / 3), 4: math.ceil(half / 4)}}


def global_caps(n_per_skeleton: int, n_skeletons: int = 8) -> dict:
    """Caps on the gold and unclear positions across all skeletons of one role: ceil(pairs of an arity / options)."""
    half = n_per_skeleton // 2 * n_skeletons
    return {"cap": {3: math.ceil(half / 3), 4: math.ceil(half / 4)}, "def": Counter(), "open": Counter()}


RELAX_LEVELS = ((0, 0), (0, 1), (1, 1))  # (definite gold position slack, open unclear position slack), tried in order


def draw_pairs(pairs: dict[str, dict], skeleton: str, n: int, exclude_compositions: set,
               glob: dict | None = None) -> tuple[list[str], int]:
    """``n`` eligible pairs of one skeleton in hash order under the caps, and the relax level used. The position caps
    are exact first; when the greedy pass falls short, the open's "unclear" position cap and then the definite's gold
    position cap get one slot of slack (RELAX_LEVELS). ``glob``: running position counts across skeletons with their
    caps ({"cap": {arity: n}, "def": Counter, "open": Counter}), with the same slack, updated on success. Refuses when still short: never
    padded."""
    caps = caps_for(n)
    cand = sorted((p for p, v in pairs.items() if v["definite"]["skeleton"] == skeleton
                   and composition_of(p) not in exclude_compositions and eligible(v["definite"], v["open"])),
                  key=lambda p: (h("pair", p), p))
    best = 0
    for level, (ds, os_) in enumerate(RELAX_LEVELS):
        took: list[str] = []
        c_ar, c_cls, c_dpos, c_opos = Counter(), Counter(), Counter(), Counter()
        for p in cand:
            f = pair_facts(pairs[p]["definite"], pairs[p]["open"])
            a = f["arity"]
            if c_ar[a] >= caps["arity"][a]:
                continue
            if a == 3 and c_cls[f["def_gold"]] >= caps["def_gold3"].get(f["def_gold"], 0):
                continue
            if c_dpos[(a, f["def_pos"])] >= caps["pos"][a] + ds or c_opos[(a, f["open_pos"])] >= caps["pos"][a] + os_:
                continue
            if glob and (glob["def"][(a, f["def_pos"])] + c_dpos[(a, f["def_pos"])] >= glob["cap"][a] + ds
                         or glob["open"][(a, f["open_pos"])] + c_opos[(a, f["open_pos"])] >= glob["cap"][a] + os_):
                continue
            took.append(p)
            c_ar[a] += 1
            if a == 3:
                c_cls[f["def_gold"]] += 1
            c_dpos[(a, f["def_pos"])] += 1
            c_opos[(a, f["open_pos"])] += 1
            if len(took) == n:
                if glob:
                    glob["def"].update(c_dpos)
                    glob["open"].update(c_opos)
                return took, level
        best = max(best, len(took))
    raise BuildRefused(f"{skeleton}: {best} of {n} pairs under the caps from {len(cand)} eligible; not padded")


def balanced_order(pool: list[str], pairs: dict[str, dict]) -> list[str]:
    """The pool reordered so every prefix is near-balanced on four margins: arity (half and half), the definite's gold
    position within its arity, the open's "unclear" position within its arity, and yes/no among three-option
    definites. Each step takes the pair that leaves the smallest sum of squared shortfalls and excesses against
    the margins' targets (n x share); ties go to the lowest ``sha256('witness-v1|train|<pair>')``."""
    facts = {p: pair_facts(pairs[p]["definite"], pairs[p]["open"]) for p in pool}

    def keys(f: dict) -> list[tuple]:
        k = [("arity", f["arity"]), ("def_pos", f["arity"], f["def_pos"]), ("open_pos", f["arity"], f["open_pos"])]
        if f["arity"] == 3:
            k.append(("def_gold3", f["def_gold"]))
        return k

    share = {}
    for a in (3, 4):
        share[("arity", a)] = 0.5
        for i in range(a):
            share[("def_pos", a, i)] = share[("open_pos", a, i)] = 0.5 / a
    share[("def_gold3", "yes")] = share[("def_gold3", "no")] = 0.25
    left = sorted(pool, key=lambda p: (h("train", p), p))
    taken = Counter()
    out: list[str] = []
    while left:
        n = len(out) + 1

        def cost(p: str) -> float:
            t = taken.copy()
            t.update(keys(facts[p]))
            return sum((t[k] - share[k] * n) ** 2 for k in share)

        best = min(left, key=cost)  # min keeps the first (lowest hash) among equal costs
        out.append(best)
        taken.update(keys(facts[best]))
        left.remove(best)
    return out


# ---------------------------------------------------------------------------------------------------- controls


def reused_controls(fit_skeletons: set, rows_by_id: dict) -> tuple[list[str], dict]:
    """The earlier pilot's 32 controls, with the three reuse conditions checked; refuses on any miss."""
    from agentrun_bridge.openai import _chat_candidates, _label_distribution

    sel = json.loads(git_blob(CONTROLS_SRC["commit"], CONTROLS_SRC["selection"]))
    keys = sel["chosen"]["audit_control"]
    ids = [k.removeprefix("control:") for k in keys]
    manifest = git_blob(CONTROLS_SRC["manifest_commit"], CONTROLS_SRC["manifest"])
    if sha256_bytes(manifest) != CONTROLS_SRC["manifest_sha256"]:
        raise BuildRefused("the earlier pilot's manifest is not its pinned sha256")
    cand = {r["key"] for r in json.loads(manifest)["rows"] if r.get("role") == "audit_control"}
    answers = {a["key"]: a for a in json.loads(git_blob(CONTROLS_SRC["commit"], CONTROLS_SRC["parent_answers"]))
               if a["key"] in set(keys)}
    problems = []
    for k, rid in zip(keys, ids):
        r = rows_by_id.get(rid)
        if k not in cand:
            problems.append(f"{rid}: not a control candidate of the pinned manifest")
        if r is None:
            problems.append(f"{rid}: not in the rows")
            continue
        if r["arity"] != 3:
            problems.append(f"{rid}: arity {r['arity']}")
        if not train_seed_ok(r["seed"]):
            problems.append(f"{rid}: seed {r['seed']} is not a training seed")
        if r["skeleton"] in fit_skeletons:
            problems.append(f"{rid}: skeleton {r['skeleton']} is a fit skeleton")
        a = answers.get(k)
        p = _label_distribution(_chat_candidates(a["response"]), ["A", "B", "C"]) if a and a.get("response") else None
        if p is None:
            problems.append(f"{rid}: no CW answer in the earlier parent read")
        else:
            best = max(p.values())
            choice = next(lab for lab in ["A", "B", "C"] if p[lab] == best)
            if choice != r["answer"]:
                problems.append(f"{rid}: CW chose {choice}, gold {r['answer']}")
    if len(ids) != N_CONTROLS or len(set(ids)) != N_CONTROLS:
        problems.append(f"{len(set(ids))} distinct controls, not {N_CONTROLS}")
    if problems:
        raise BuildRefused(f"controls not reusable: {problems[:6]}")
    return ids, {"reused": True, "why": "all 32 train-side, outside the fit skeletons, CW-correct in the earlier "
                                        "parent read", "compositions": sorted({composition_of(i) for i in ids})}


def control_skeletons() -> list[str]:
    sel = json.loads(git_blob(CONTROLS_SRC["commit"], CONTROLS_SRC["selection"]))
    return sorted({k.removeprefix("control:").split("/")[1] for k in sel["chosen"]["audit_control"]})


# ---------------------------------------------------------------------------------------------------- retention


def retention_rows(pair_tokens: int) -> tuple[list[dict], dict]:
    """CW's training rows that carry a training seed (the bmin rows' ``/<seed>#<k>`` ids), in hash order: the largest
    prefix whose calibrated tokens stay within RETENTION_SHARE_MAX of the fit's (pairs + retention). A seedless row is
    not eligible: every trained row must pass the seed allowlist."""
    raw = git_blob(RETENTION_SRC["commit"], RETENTION_SRC["path"])
    rows = [json.loads(x) for x in raw.decode().splitlines() if x.strip()]
    seeded = []
    for r in rows:
        m = re.search(r"/(\d+)#\d+$", r["id"])
        if m and train_seed_ok(int(m.group(1))):
            seeded.append({**r, "seed": int(m.group(1))})
    seeded.sort(key=lambda r: (h("retention", r["id"]), r["id"]))
    took, used = [], 0
    for r in seeded:
        t = cal_tokens_free(r)
        if (used + t) / (pair_tokens + used + t) > RETENTION_SHARE_MAX:
            break
        took.append({"id": r["id"], "seed": r["seed"], "source": r["source"], "messages": r["messages"],
                     "tools": r.get("tools") or [], "est_tokens": est_tokens_free(r), "cal_tokens": t})
        used += t
    return took, {"blob_sha256": sha256_bytes(raw), "rows_in_file": len(rows), "seeded_eligible": len(seeded),
                  "taken": len(took), "cal_tokens": used, "share": used / (pair_tokens + used),
                  "seedless_excluded": len(rows) - len(seeded)}


# ---------------------------------------------------------------------------------------------------- build


ROW_FIELDS = ("id", "pair", "endpoint", "arity", "app", "skeleton", "seed", "renderer", "prompt", "answer", "gold",
              "options", "asked", "evidence", "numbers", "irrelevant", "ids", "case", "policy", "outcome",
              "reachable", "removed", "witnesses")


def slim(r: dict) -> dict:
    return {k: r[k] for k in ROW_FIELDS if k in r}


def build(rows_path: Path, expect_sha: str = EXACT["rows_sha256"]) -> tuple[dict, dict, dict]:
    data = Path(rows_path).read_bytes()
    got = sha256_bytes(data)
    if got != expect_sha:
        raise BuildRefused(f"{rows_path}: sha256 {got} is not the pinned {expect_sha}")
    rows = [json.loads(x) for x in data.decode().splitlines() if x.strip()]
    rows_by_id = {r["id"]: r for r in rows}
    pairs = pairs_of(rows)
    code = load_exact_code()
    skeletons = sorted({r["skeleton"] for r in rows})
    if len(skeletons) != N_FIT_SKELETONS + N_CHECK_SKELETONS:
        raise BuildRefused(f"{len(skeletons)} skeletons")

    ctl_sk = control_skeletons()
    rest = sorted((s for s in skeletons if s not in ctl_sk), key=lambda s: (h("check-skeleton", s), s))
    check_sk = sorted(ctl_sk + rest[:N_CHECK_SKELETONS - len(ctl_sk)])
    fit_sk = sorted(s for s in skeletons if s not in check_sk)

    controls, ctl_report = reused_controls(set(fit_sk), rows_by_id)
    ctl_comps = set(ctl_report["compositions"])

    elig = Counter(v["definite"]["skeleton"] for v in pairs.values() if eligible(v["definite"], v["open"]))
    fit_draw = {s: draw_pairs(pairs, s, FIT_PAIRS_PER_SKELETON, set()) for s in fit_sk}
    gc = global_caps(CHECK_PAIRS_PER_SKELETON)
    check_draw = {s: draw_pairs(pairs, s, CHECK_PAIRS_PER_SKELETON, ctl_comps, gc) for s in check_sk}
    fit_pool = [p for s in fit_sk for p in fit_draw[s][0]]
    check = [p for s in check_sk for p in check_draw[s][0]]
    relax = {"fit": {s: fit_draw[s][1] for s in fit_sk}, "check": {s: check_draw[s][1] for s in check_sk}}

    # every row: labels agree with the independent enumerator, the letter is the gold, the seed is a training seed
    problems = []
    used_rows = [pairs[p][e] for p in fit_pool + check for e in ("definite", "open")] + [rows_by_id[i] for i in controls]
    for r in used_rows:
        reach = code["table_enum"].reached(r["policy"], r["evidence"])
        reach2 = code["core"].Policy(r["policy"]).reachable(r["evidence"])
        if set(reach) != set(reach2):
            problems.append(f"{r['id']}: enumerators disagree")
        if r["options"][code["render"].LETTERS.index(r["answer"])] != r["gold"]:
            problems.append(f"{r['id']}: answer letter is not the gold option")
        if not train_seed_ok(r["seed"]):
            problems.append(f"{r['id']}: seed {r['seed']} is not a training seed")
        if r["skeleton"] in fit_sk and r["id"] in set(controls):
            problems.append(f"{r['id']}: control in a fit skeleton")
    if problems:
        raise BuildRefused(f"row checks: {problems[:6]}")

    trained = list(fit_pool)  # rule v3: both fits train every pool pair, in pool order
    body_tokens = [cal_tokens_exact(pairs[p][e]) for p in trained for e in ("definite", "open")]
    retention, ret_report = retention_rows(sum(body_tokens))
    lengths = [r["cal_tokens"] for r in retention] + body_tokens  # the fits' body order: retention, then the pairs
    budget = fit_budget(lengths)
    parity_cand = sorted(fit_pool, key=lambda p: (h("parity", p), p))
    parity: list[str] = []
    for a in (3, 4):
        for p in parity_cand:
            if pairs[p]["definite"]["arity"] == a and len([x for x in parity if rows_by_id[x]["arity"] == a]) < N_PARITY_ROWS // 2:
                parity.append(pairs[p]["definite" if len(parity) % 2 == 0 else "open"]["id"])

    def pair_entry(p: str, role: str) -> dict:
        d, o = pairs[p]["definite"], pairs[p]["open"]
        e = {"pair": p, "skeleton": d["skeleton"], "composition": composition_of(p), "definite": d["id"],
             "open": o["id"], **pair_facts(d, o)}
        if role == "fit":
            e["est_tokens"] = est_tokens_exact(d) + est_tokens_exact(o)
        return e

    reserve = {"version": VERSION, "rule": "any later GRPO or output-weight fit excludes every row of these "
                                           "skeletons and compositions, anchors and mates included",
               "check_skeletons": check_sk, "control_compositions": sorted(ctl_comps),
               "policy_keys": sorted({code["core"].Policy(r["policy"]).key for r in rows
                                      if r["skeleton"] in check_sk or composition_of(r["id"]) in ctl_comps})}
    reserve_bytes = (json.dumps(reserve, indent=1, sort_keys=True) + "\n").encode()

    ref_rows = sorted({r["id"] for r in used_rows})
    manifest = {
        "version": VERSION, "kind": "witness-pilot-manifest", "rule": RULE,
        "sources": {"exact": {**EXACT, "rows_sha256": got}, "controls": CONTROLS_SRC,
                    "retention": {**RETENTION_SRC, "blob_sha256": ret_report["blob_sha256"]}},
        "split": {"rule": "check = the reused controls' skeletons + the lowest sha256('witness-v1|check-skeleton|<s>') "
                          "of the rest up to 8; fit = the other 8",
                  "fit_skeletons": fit_sk, "check_skeletons": check_sk},
        "selection_rule": {"order": "sha256('witness-v1|pair|<pair>') ascending",
                           "eligible": "open half has two distinct recorded witnesses; definite half leaves at least "
                                       "one policy variable unstated",
                           "caps_per_skeleton": {"fit": caps_for(FIT_PAIRS_PER_SKELETON),
                                                 "check": caps_for(CHECK_PAIRS_PER_SKELETON)},
                           "check_global_position_caps": global_caps(CHECK_PAIRS_PER_SKELETON)["cap"],
                           "relax_levels": [list(x) for x in RELAX_LEVELS], "relax_used": relax,
                           "check_excludes_compositions": sorted(ctl_comps)},
        "eligible_pairs": {"total": sum(elig.values()), "fit_skeletons": sum(elig[s] for s in fit_sk),
                           "check_skeletons": sum(elig[s] for s in check_sk), "by_skeleton": dict(sorted(elig.items()))},
        "fit_pool": [pair_entry(p, "fit") for p in fit_pool],
        "train": {"order_rule": "every pool pair in pool order (definite, open), after the retention rows; the same "
                                "bodies and order in both fits",
                  "pairs": trained, "trained_tokens_pinned": budget["tokens"], "token_tolerance": TOKEN_TOLERANCE,
                  "retention_share_max": RETENTION_SHARE_MAX,
                  "budget": {"anchor": FIT_ANCHOR, "time": FIT_TIME, "pack": PACK, **budget},
                  "calibration": {"exact_chars_per_token": CAL_EXACT_CHARS_PER_TOKEN,
                                  "free_chars_per_token": CAL_FREE_CHARS_PER_TOKEN,
                                  "template_tokens_per_message": TEMPLATE_TOKENS_PER_MESSAGE}},
        "check": [pair_entry(p, "check") for p in check],
        "controls": {"ids": controls, **ctl_report},
        "parity_rows": parity,
        "retention": {"rows": retention, **{k: v for k, v in ret_report.items()}},
        "u_rule": "int.from_bytes(sha256('witness-v1|u|<row id>')[:8], 'big') / 2**64, one per trained body, "
                  "shared by both fits",
        "reserve_sha256": sha256_bytes(reserve_bytes),
        "rows": {i: slim(rows_by_id[i]) for i in ref_rows},
    }
    report = {"eligible_pairs": manifest["eligible_pairs"], "fit_pool": len(fit_pool), "check": len(check),
              "controls": len(controls), "trained_pairs": len(trained), "trained_tokens_pinned": budget["tokens"],
              "max_h100_s": budget["max_h100_s"], "fit_ttl_s": budget["fit_ttl_s"],
              "retention": {k: v for k, v in ret_report.items()}, "fit_skeletons": fit_sk, "check_skeletons": check_sk,
              "balance": balance_report(manifest)}
    return manifest, reserve, report


def balance_report(m: dict) -> dict:
    out = {}
    for name, entries in (("fit_pool", m["fit_pool"]), ("check", m["check"]),
                          ("trained", [e for e in m["fit_pool"] if e["pair"] in set(m["train"]["pairs"])])):
        out[name] = {"arity": dict(Counter(e["arity"] for e in entries)),
                     "def_gold3": dict(Counter(e["def_gold"] for e in entries if e["arity"] == 3)),
                     "def_pos": {f"{a}:{k}": v for (a, k), v in sorted(Counter((e["arity"], e["def_pos"]) for e in entries).items())},
                     "open_pos": {f"{a}:{k}": v for (a, k), v in sorted(Counter((e["arity"], e["open_pos"]) for e in entries).items())},
                     "skeletons": len({e["skeleton"] for e in entries})}
    return out


def dumps(obj) -> bytes:
    return (json.dumps(obj, indent=1, sort_keys=True) + "\n").encode()


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    p.add_argument("--rows", required=True)
    p.add_argument("--out", required=True)
    p.add_argument("--reserve-out", required=True)
    p.add_argument("--report")
    a = p.parse_args(argv)
    try:
        manifest, reserve, report = build(Path(a.rows))
    except BuildRefused as e:
        print(json.dumps({"refused": e.msg}))
        return 2
    mb, rb = dumps(manifest), dumps(reserve)
    Path(a.out).write_bytes(mb)
    Path(a.reserve_out).write_bytes(rb)
    if a.report:
        Path(a.report).write_text(json.dumps(report, indent=1, sort_keys=True) + "\n")
    print(json.dumps({"manifest_sha256": sha256_bytes(mb), "reserve_sha256": sha256_bytes(rb), **{
        k: report[k] for k in ("fit_pool", "check", "controls", "trained_pairs", "trained_tokens_pinned", "max_h100_s",
                               "fit_ttl_s")},
        "eligible_pairs": report["eligible_pairs"]["total"]}))
    return 0


if __name__ == "__main__":
    sys.exit(main())
