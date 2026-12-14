"""SOUP-2: what its rebuild pins, and the zero-GPU verifier that checks the pins.

SOUP-2 is the uniform average of RFT-1's five training fits. RFT-1's stage 1 runs once (recipe/rft1.py); its JEV-3c fit
runs five times on that one stage-1 merge, at training seeds 42, 43, 44, 45 and 46 (``brier_local.py --seed``; every
other setting is rft1_fit.json's), each fit is folded onto the stage-1 merge, and ``recipe/soup2_merge.py`` averages
the five folds with weight 1/5 each (fp32 accumulate, cast back to bf16): the stage-1 merge plus the mean of the five
fits' deltas. ``recipe/run_stage.py order soup2`` prints the commands, and ``bash recipe/soup2_chain.sh`` runs this
verifier and then every stage. The seeds were fixed before any of the fits ran; no member was chosen by its result.

    python3 recipe/soup2.py verify [--receipt FILE] [--no-split]

``verify`` runs RFT-1's verifier (the rows, split, stage-1 config and the fit's configuration), then checks that the five
fits differ only in their seed, that their schedule is RFT-1's, and that the merge script the original soup ran is the
shipped one by sha256. The original runs' digests are COMPARISON values, reported beside a rebuild and never gated.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(Path(__file__).resolve().parent))
import rft1  # noqa: E402  (recipe/rft1.py: stage 1, the fit, their pins and verifier)

SEEDS = (42, 43, 44, 45, 46)
WEIGHTS = [0.2] * 5
# The merge the original soup ran on Modal (the same arithmetic as recipe/soup2_merge.py), by sha256.
MERGE_SCRIPT = {"path": "modal_launch/soup2_merge_modal.py",
                "sha256": "e36d0293f6206061d52a264d8971f1f50d7c41da441f4b7f022d6f34b9a36a51"}
LOCAL_MERGE = "recipe/soup2_merge.py"
COMPARISON = {
    "label": "SOUP-2 (RFT-1 s42..s46, uniform 1/5)",
    "stage1": rft1.COMPARISON["stage1"],
    "fit": {},
    # each fit's fold, by serving digest (the SOUP-2 recipe card)
    "fits": {"s42": "e4997fbf2a3655f278b6518a28b3ff3f6db0eb94118ce6b29b26d9f07338075f",
             "s43": "ce1915c5ab70f51a060c8168f8765ce7e597b0c4bb155b69053f01d37d581d18",
             "s44": "2b7392960d9859d56b9c1083fcf5975d545042bf93d8b52f24837530ebde2358",
             "s45": "3299bb9c0047ee77a3bfe3397ecd5ee050363c7f2667f576d7a449d9aa54524c",
             "s46": "3c3996b371584f71285bd14f7b56292f92885c2080ea38fd6f6c31eb02b047cb"},
    "soup": {"dir_sha256": "7ad09c828ff962ad7fb8b9db1622cdd6397ade5f729b1706a9af9d7ac63772de",
             "served_weights": "20261210-soup2-rft1-5fit-uniform-Qwen3.8-27B@sha256:"
                               "eb147a9e00a1d4565f35ea64531920a8e0343d7ed3cc60634195f6077bea70fd",
             "delta_l2_vs_s42": 4.783663, "record": "SOUP-2 merge record (Modal, CPU, 381.1 s)"},
}


def seed_fits(root: Path = ROOT) -> dict:
    """The five fits' configurations (brier_train.cfg_for at rft1_fit.json's settings, the seed replaced) against
    RFT-1's FIT_CFG with only the seed changed, and their schedule (it does not depend on the seed) against RFT-1's."""
    from dataclasses import asdict

    import brier_rows as br
    import brier_train as btr

    fs = rft1.fit_settings(root)
    items, ret = br.read_rows((root / rft1.BUNDLE["path"]).read_bytes())
    trained, _held = btr.split_holdout(items)
    out, ok = {}, True
    for s in SEEDS:
        cfg = btr.cfg_for(trained, ret, loss_over=fs["loss_over"], **{**fs["train"], "seed": s})
        plan = btr.schedule([it["id"] for it in trained], [r["id"] for r in ret], cfg)
        sha = hashlib.sha256(json.dumps(plan, sort_keys=True).encode()).hexdigest()
        cfg_ok = json.loads(json.dumps(asdict(cfg))) == {**rft1.FIT_CFG, "seed": s}
        out[f"s{s}"] = {"cfg_ok": cfg_ok, "schedule_sha256": sha, "schedule_ok": sha == rft1.SCHEDULE["sha256"]}
        ok = ok and cfg_ok and sha == rft1.SCHEDULE["sha256"]
    return {"ok": ok, "fits": out}


def merge_script(root: Path = ROOT) -> dict:
    path = root / MERGE_SCRIPT["path"]
    got = hashlib.sha256(path.read_bytes()).hexdigest() if path.is_file() else None
    return {"ok": got == MERGE_SCRIPT["sha256"] and (root / LOCAL_MERGE).is_file(), "sha256": got,
            "pin": MERGE_SCRIPT["sha256"]}


def verify(root: Path = ROOT, with_split: bool = True) -> dict:
    receipt = {"soup2_verify": 1, "rft1": rft1.verify(root, with_split=with_split), "seed_fits": seed_fits(root),
               "merge_script": merge_script(root), "seeds": list(SEEDS), "weights": WEIGHTS,
               "comparison_only": COMPARISON}
    receipt["ok"] = all(receipt[k]["ok"] for k in ("rft1", "seed_fits", "merge_script"))
    return receipt


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("cmd", choices=("verify",))
    ap.add_argument("--receipt", default="", help="also write the receipt here")
    ap.add_argument("--no-split", action="store_true", help="skip Halo's split check (recorded in the receipt)")
    args = ap.parse_args(argv)
    receipt = verify(ROOT, with_split=not args.no_split)
    text = json.dumps(receipt, indent=1, sort_keys=True) + "\n"
    if args.receipt:
        Path(args.receipt).write_text(text)
    print(text, end="")
    return 0 if receipt["ok"] else 1


if __name__ == "__main__":
    sys.exit(main())
