#!/usr/bin/env python3
"""Track J3 — Multi-Primitive Clean Brier Calibration Rows Builder (noul/bool, score 0..2 & 0..3, pick allowNone).

Closes the 0% bool/Noul, 0% score, and 0% pick(allowNone) calibration gap in BA4's clean Brier dataset.
Matches `bridge/agentrun_bridge/openai.py::openai_run_judge` prompt formatting BYTE-FOR-BYTE.

Cleanliness & Split Contract:
  - Sources strictly from `worlds/halo_worlds/banks/*/train_texts_qwen38.jsonl` (Qwen/Qwen3.8-27B, Apache-2.0)
    via `recipe/jev_track/splits.py` (`split="train"` for training, `split="eval"` for local eval).
  - ZERO 1017 / Fireworks text, ZERO teacher items, ZERO heldout/eval/fenced files touched.
  - Verified with `recipe/clean_rows.py check --brier` (refused == 0 on noul+score) AND `clean_rows.BankText`
    (refused == 0 across all noul, score, and pick(allowNone) items).
"""
from __future__ import annotations

import argparse
import hashlib
import json
import subprocess
import sys
from collections import Counter
from pathlib import Path
from typing import Any

WT = Path(__file__).resolve().parents[2]
for _sub in ("bridge", "halo_env", "worlds", "recipe", "modal_launch"):
    _p = str(WT / _sub)
    if _p not in sys.path:
        sys.path.insert(0, _p)

from agentrun_bridge.openai import JUDGE_SYSTEM, LETTERS  # noqa: E402
from recipe.jev_track import splits as jev_splits  # noqa: E402


# --- Exact openai_run_judge prompt renderers (verified against bridge/agentrun_bridge/openai.py) -------------------

def render_judge_messages(state: Any, instructions: str, lines: list[str], labels: list[str]) -> list[dict[str, str]]:
    user = (
        f"Record:\n{json.dumps(state, ensure_ascii=False, indent=1)}\n\n"
        f"Question: {instructions}\n"
        + "".join(f"{line}\n" for line in lines)
        + f"Answer with exactly one of: {', '.join(labels)}."
    )
    return [
        {"role": "system", "content": JUDGE_SYSTEM},
        {"role": "user", "content": user},
    ]


def render_noul_prompt(state: Any, instructions: str, c_true: str | None = None, c_false: str | None = None) -> list[dict[str, str]]:
    lines: list[str] = []
    if c_true:
        lines.append(f"Answer yes when: {c_true}")
    if c_false:
        lines.append(f"Answer no when: {c_false}")
    return render_judge_messages(state, instructions, lines, ["yes", "no"])


def render_score_prompt(state: Any, instructions: str, levels: list[str]) -> list[dict[str, str]]:
    labels = [str(i) for i in range(len(levels))]
    lines = ["Levels:"] + [f"{i}. {text}" for i, text in enumerate(levels)]
    return render_judge_messages(state, instructions, lines, labels)


def render_choice_prompt(state: Any, instructions: str, options: list[str], criteria: dict[str, str]) -> list[dict[str, str]]:
    labels = list(LETTERS[: len(options)])
    lines = ["Options:"] + [
        f"{lab}. {opt}" + (f": {criteria[opt]}" if criteria.get(opt) else "")
        for lab, opt in zip(labels, options)
    ]
    return render_judge_messages(state, instructions, lines, labels)


# --- 1. Bool / Noul specifications over clean qwen38 clusters -----------------------------------------------------

NOUL_SPECS: list[dict[str, Any]] = [
    {
        "id": "orders.policy_defect",
        "app": "orders",
        "question": "orders.policy_defect",
        "state_key": "policy_text",
        "instructions": "According to this text, does the shop refund a defective item that comes from a department excluded from returns?",
        "c_true": "The shop gives the money back for an item with a defect, also when its department is excluded.",
        "c_false": "The shop gives no money back for an item with a defect when its department is excluded.",
        "yes_labels": {"yes"},
        "no_labels": {"no"},
        "unclear_labels": set(),
    },
    {
        "id": "support.outage",
        "app": "support",
        "question": "support.topic",
        "state_key": "body",
        "instructions": "Is the customer reporting that the product is completely unusable for their whole organization right now?",
        "c_true": "the whole organization cannot use the product right now",
        "c_false": "partial issue, single user, billing/sales/access question, or non-outage request",
        "yes_labels": {"outage"},
        "no_labels": {"billing", "technical", "account_access", "sales"},
        "unclear_labels": {"unclear"},
    },
    {
        "id": "claims.uninhabitable",
        "app": "claims",
        "question": "claims.hardship",
        "state_key": "note",
        "instructions": "Does the claimant report that their home is currently uninhabitable?",
        "c_true": "the residence cannot be lived in right now",
        "c_false": "only minor inconvenience or partial essential loss while still livable",
        "yes_labels": {"uninhabitable"},
        "no_labels": {"inconvenience", "essential_loss"},
        "unclear_labels": {"unclear"},
    },
    {
        "id": "rentals.emergency",
        "app": "rentals",
        "question": "rentals.issue",
        "state_key": "message",
        "instructions": "Is this rental maintenance request an immediate emergency?",
        "c_true": "urgent hazard or loss of essential utility requiring immediate dispatch",
        "c_false": "routine maintenance or minor tenant-handled item",
        "yes_labels": {"emergency"},
        "no_labels": {"routine", "tenant_job"},
        "unclear_labels": {"unclear"},
    },
    {
        "id": "library.unusable",
        "app": "library",
        "question": "library.condition",
        "state_key": "report",
        "instructions": "Is the returned library item completely unusable and beyond repair?",
        "c_true": "unusable, destroyed, or missing essential pages",
        "c_false": "fine or damaged but still usable/repairable",
        "yes_labels": {"unusable"},
        "no_labels": {"fine", "damaged"},
        "unclear_labels": {"unclear"},
    },
    {
        "id": "grants.delivered",
        "app": "grants",
        "question": "grants.report",
        "state_key": "report",
        "instructions": "Does the grantee report that all agreed deliverables were fully delivered?",
        "c_true": "all agreed outputs have been fully delivered",
        "c_false": "not delivered or only partially delivered",
        "yes_labels": {"delivered"},
        "no_labels": {"not_delivered", "partial"},
        "unclear_labels": {"unclear"},
    },
    {
        "id": "claims.proven",
        "app": "claims",
        "question": "claims.proof",
        "state_key": "note",
        "instructions": "Is the claim loss fully proven by the documentation described?",
        "c_true": "complete documentary proof submitted confirming the loss",
        "c_false": "no proof or only partial documentation provided",
        "yes_labels": {"proven"},
        "no_labels": {"none", "partial"},
        "unclear_labels": {"unclear"},
    },
    {
        "id": "fleet.damage",
        "app": "fleet",
        "question": "fleet.incident",
        "state_key": "report",
        "instructions": "Does the incident report physical damage to the vehicle or shipment?",
        "c_true": "reports physical damage to vehicle or cargo",
        "c_false": "clean run or schedule delay without physical damage",
        "yes_labels": {"damage"},
        "no_labels": {"clean", "delay"},
        "unclear_labels": {"unclear"},
    },
    {
        "id": "repairs.accept",
        "app": "repairs",
        "question": "repairs.reply",
        "state_key": "message",
        "instructions": "Does the customer explicitly accept the repair quote?",
        "c_true": "customer approves or accepts proceeding with the quoted repair",
        "c_false": "customer declines the quote or only asks a question",
        "yes_labels": {"accept"},
        "no_labels": {"decline", "question"},
        "unclear_labels": {"unclear"},
    },
]


# --- 2. Ordinal score specifications (0..2 three-level AND 0..3 four-level) ---------------------------------------

SCORE_SPECS: list[dict[str, Any]] = [
    {
        "id": "library.condition.score3",
        "app": "library",
        "question": "library.condition",
        "state_key": "report",
        "instructions": "Rate the physical damage severity of the returned library item from 0 to 2.",
        "levels": [
            "fine condition with no notable damage",
            "damaged but still readable or repairable",
            "completely unusable or beyond repair",
        ],
        "label_to_level": {"fine": 0, "damaged": 1, "unusable": 2},
    },
    {
        "id": "claims.hardship.score3",
        "app": "claims",
        "question": "claims.hardship",
        "state_key": "note",
        "instructions": "Rate the claimant's living hardship severity from 0 to 2.",
        "levels": [
            "minor inconvenience only",
            "loss of an essential household item or service",
            "residence rendered uninhabitable",
        ],
        "label_to_level": {"inconvenience": 0, "essential_loss": 1, "uninhabitable": 2},
    },
    {
        "id": "claims.proof.score3",
        "app": "claims",
        "question": "claims.proof",
        "state_key": "note",
        "instructions": "Rate the completeness of documentary proof for the claim from 0 to 2.",
        "levels": [
            "no supporting documentation provided",
            "partial or incomplete supporting documentation",
            "loss fully proven with complete documentation",
        ],
        "label_to_level": {"none": 0, "partial": 1, "proven": 2},
    },
    {
        "id": "grants.report.score3",
        "app": "grants",
        "question": "grants.report",
        "state_key": "report",
        "instructions": "Rate delivery completion of the funded grant outputs from 0 to 2.",
        "levels": [
            "outputs not delivered",
            "outputs partially delivered",
            "all agreed outputs fully delivered",
        ],
        "label_to_level": {"not_delivered": 0, "partial": 1, "delivered": 2},
    },
    {
        "id": "grants.reference.score3",
        "app": "grants",
        "question": "grants.reference",
        "state_key": "note",
        "instructions": "Rate the referee's level of endorsement from 0 to 2.",
        "levels": [
            "no opinion or declines to endorse",
            "expresses reservations or mixed endorsement",
            "clearly supportive endorsement",
        ],
        "label_to_level": {"no_opinion": 0, "reservations": 1, "supportive": 2},
    },
    {
        "id": "grants.interest.score3",
        "app": "grants",
        "question": "grants.interest",
        "state_key": "disclosure",
        "instructions": "Rate the conflict-of-interest severity in this disclosure from 0 to 2.",
        "levels": [
            "no conflict of interest",
            "minor or indirect association",
            "direct financial or personal conflict of interest",
        ],
        "label_to_level": {"none": 0, "minor": 1, "direct": 2},
    },
    {
        "id": "rentals.condition.score3",
        "app": "rentals",
        "question": "rentals.condition",
        "state_key": "inspection",
        "instructions": "Rate the move-out property condition issue severity from 0 to 2.",
        "levels": [
            "property is in good order",
            "property needs cleaning only",
            "property has physical damage",
        ],
        "label_to_level": {"in_order": 0, "needs_cleaning": 1, "damaged": 2},
    },
    {
        "id": "rentals.issue.score3",
        "app": "rentals",
        "question": "rentals.issue",
        "state_key": "message",
        "instructions": "Rate the urgency of this rental maintenance issue from 0 to 2.",
        "levels": [
            "minor task handled by the tenant",
            "routine landlord maintenance request",
            "urgent emergency requiring immediate action",
        ],
        "label_to_level": {"tenant_job": 0, "routine": 1, "emergency": 2},
    },
    # 4-level 0..3 ordinal scale built from clean non-overlapping qwen38 clusters in rentals!
    {
        "id": "rentals.severity.score4",
        "app": "rentals",
        "question": None,  # multi-question mapping inside rentals
        "state_key": "report",
        "instructions": "Rate the property maintenance or inspection severity from 0 to 3.",
        "levels": [
            "in good order with no action needed",
            "minor cleaning or tenant-handled task",
            "routine maintenance or non-emergency damage",
            "immediate emergency hazard or critical failure",
        ],
        "multi_source": [
            ("rentals.condition", "in_order", 0),
            ("rentals.condition", "needs_cleaning", 1),
            ("rentals.issue", "routine", 2),
            ("rentals.issue", "emergency", 3),
        ],
        "unclear_source": ("rentals.issue", "unclear"),
    },
]


# --- 3. Pick (allowNone=True) specifications with full cyclic rotations -------------------------------------------

PICK_SPECS: list[dict[str, Any]] = [
    {
        "id": "support.pick_team",
        "app": "support",
        "question": "support.topic",
        "instructions": "Select the candidate team that best handles this support request, or none if none fits.",
        "candidates": [
            ("billing", "Billing desk: invoices, duplicate charges, VAT, and payment methods"),
            ("technical", "Technical engineering: software bugs, crashes, imports, and API failures"),
            ("account_access", "Identity & access: logins, MFA lockouts, workspace roles, and invitations"),
        ],
        "omitted_labels": ["sales"],  # clear text whose true category is NOT among the 3 candidates -> none_of_these!
    },
    {
        "id": "claims.pick_cause",
        "app": "claims",
        "question": "claims.cause",
        "instructions": "Select the coverage cause that best matches the claimant's note, or none if none fits.",
        "candidates": [
            ("sudden_damage", "Sudden accidental damage: unexpected physical event"),
            ("theft", "Theft or burglary: stolen property"),
        ],
        "omitted_labels": ["gradual"],
    },
    {
        "id": "grants.pick_change",
        "app": "grants",
        "question": "grants.change",
        "instructions": "Select the budget-change category that best matches the grantee's request, or none if none fits.",
        "candidates": [
            ("price_change", "Price change: revised unit cost for the same item"),
            ("substitution", "Substitution: replacing one planned item with an alternative"),
        ],
        "omitted_labels": ["removal"],
    },
    {
        "id": "library.pick_request",
        "app": "library",
        "question": "library.request",
        "instructions": "Select the library circulation action matching this patron note, or none if none fits.",
        "candidates": [
            ("renew", "Renewal: extend the current loan period"),
            ("lost_report", "Lost item report: patron reports the borrowed item is lost"),
        ],
        "omitted_labels": ["return_claim"],
    },
    {
        "id": "fleet.pick_complaint",
        "app": "fleet",
        "question": "fleet.complaint",
        "instructions": "Select the fleet complaint queue that best fits this message, or none if none fits.",
        "candidates": [
            ("damaged_goods", "Damaged goods: crushed packaging or ruined shipment"),
            ("late", "Late arrival: shipment missed delivery window"),
        ],
        "omitted_labels": ["driver_conduct"],
    },
    {
        "id": "repairs.pick_cause",
        "app": "repairs",
        "question": "repairs.cause",
        "instructions": "Select the failure cause matching this repair intake note, or none if none fits.",
        "candidates": [
            ("defect", "Manufacturing defect: inherent hardware or workmanship fault"),
            ("accident", "Accidental damage: drop, spill, or impact"),
        ],
        "omitted_labels": ["wear"],
    },
]


def _row_uid(row: dict[str, Any]) -> str:
    h = hashlib.sha256(row["text"].encode("utf-8")).hexdigest()[:8]
    return f"{row['seed']}_{h}"


def _pick_even(rows: list[dict[str, Any]], cap: int) -> list[dict[str, Any]]:
    if cap <= 0 or len(rows) <= cap:
        return rows
    # Deterministic evenly spaced subsample
    step = len(rows) / cap
    return [rows[int(i * step)] for i in range(cap)]


def build_noul_items(split: str = "train", per_bucket: int = 12) -> list[dict[str, Any]]:
    items: list[dict[str, Any]] = []
    for sp in NOUL_SPECS:
        app_rows = jev_splits.texts_for_app(sp["app"], split, question=sp["question"])
        yes_r = _pick_even([r for r in app_rows if r["intended"] in sp["yes_labels"]], per_bucket)
        no_r = _pick_even([r for r in app_rows if r["intended"] in sp["no_labels"]], per_bucket)
        unc_r = _pick_even([r for r in app_rows if r["intended"] in sp["unclear_labels"]], per_bucket)

        for idx, (kind, row, y, gold_lab, clear) in enumerate(
            [("yes", r, [1.0, 0.0], "yes", True) for r in yes_r]
            + [("no", r, [0.0, 1.0], "no", True) for r in no_r]
            + [("unclear", r, [0.5, 0.5], None, False) for r in unc_r]
        ):
            # Vary bare sift-style noul (no c_true/c_false lines) on 1/3 of rows so BOTH judge:bool and sift/verify formats train!
            bare = (idx % 3 == 2)
            state = {sp["state_key"]: row["text"]}
            msgs = render_noul_prompt(
                state,
                sp["instructions"],
                None if bare else sp["c_true"],
                None if bare else sp["c_false"],
            )
            iid = f"jev/j3/noul/{sp['id']}/{split}/{kind}/{_row_uid(row)}"
            items.append({
                "kind": "item",
                "id": iid,
                "family_id": f"jev.j3.noul.{sp['id']}",
                "primitive": "sift:noul" if bare else "judge:bool",
                "seed": int(row["seed"]),
                "unclear": not clear,
                "clear": clear,
                "arity": 2,
                "options": ["yes", "no"],
                "gold": gold_lab or "unclear",
                "y": y,
                "rows": [
                    {
                        "id": f"{iid}/r0",
                        "rotation": 0,
                        "perm": [0, 1],
                        "labels": ["yes", "no"],
                        "gold_letter": gold_lab,
                        "prompt": msgs,
                    }
                ],
            })
    return items


def build_score_items(split: str = "train", per_level: int = 8) -> list[dict[str, Any]]:
    items: list[dict[str, Any]] = []
    for sp in SCORE_SPECS:
        k = len(sp["levels"])
        labels = [str(i) for i in range(k)]
        selected: list[tuple[str, dict[str, Any], list[float], str | None, bool]] = []

        if "multi_source" in sp:
            for qname, intended, lv in sp["multi_source"]:
                cand = _pick_even(jev_splits.texts_for_app(sp["app"], split, question=qname, intended=intended), per_level)
                for r in cand:
                    y = [1.0 if j == lv else 0.0 for j in range(k)]
                    selected.append((f"lv{lv}", r, y, str(lv), True))
            uq, ui = sp["unclear_source"]
            for r in _pick_even(jev_splits.texts_for_app(sp["app"], split, question=uq, intended=ui), per_level):
                selected.append(("unclear", r, [1.0 / k] * k, None, False))
        else:
            app_rows = jev_splits.texts_for_app(sp["app"], split, question=sp["question"])
            for intended, lv in sp["label_to_level"].items():
                cand = _pick_even([r for r in app_rows if r["intended"] == intended], per_level)
                for r in cand:
                    y = [1.0 if j == lv else 0.0 for j in range(k)]
                    selected.append((f"lv{lv}", r, y, str(lv), True))
            unc = _pick_even([r for r in app_rows if r["intended"] == "unclear"], per_level)
            for r in unc:
                selected.append(("unclear", r, [1.0 / k] * k, None, False))

        for kind, row, y, gold_lab, clear in selected:
            state = {sp["state_key"]: row["text"]}
            msgs = render_score_prompt(state, sp["instructions"], sp["levels"])
            iid = f"jev/j3/score/{sp['id']}/{split}/{kind}/{_row_uid(row)}"
            items.append({
                "kind": "item",
                "id": iid,
                "family_id": f"jev.j3.score.{sp['id']}",
                "primitive": f"judge:score{k}",
                "seed": int(row["seed"]),
                "unclear": not clear,
                "clear": clear,
                "arity": k,
                "options": labels,
                "gold": gold_lab or "unclear",
                "y": y,
                "rows": [
                    {
                        "id": f"{iid}/r0",
                        "rotation": 0,
                        "perm": list(range(k)),
                        "labels": labels,
                        "gold_letter": gold_lab,
                        "prompt": msgs,
                    }
                ],
            })
    return items


def build_pick_items(split: str = "train", per_bucket: int = 8) -> list[dict[str, Any]]:
    items: list[dict[str, Any]] = []
    for sp in PICK_SPECS:
        app_rows = jev_splits.texts_for_app(sp["app"], split, question=sp["question"])
        cand_map = {f"item_{i}": desc for i, (_, desc) in enumerate(sp["candidates"])}
        base_options = list(cand_map.keys()) + ["none_of_these"]
        base_criteria = {**cand_map, "none_of_these": "none of the items fits"}
        k = len(base_options)
        rot_labels = list(LETTERS[:k])

        selected: list[tuple[str, dict[str, Any], str, bool]] = []
        for i, (intended, _) in enumerate(sp["candidates"]):
            opt_name = f"item_{i}"
            for r in _pick_even([x for x in app_rows if x["intended"] == intended], per_bucket):
                selected.append((opt_name, r, opt_name, True))
        # Positive none_of_these from omitted clear category!
        for omitted in sp["omitted_labels"]:
            for r in _pick_even([x for x in app_rows if x["intended"] == omitted], per_bucket):
                selected.append((f"none_omitted_{omitted}", r, "none_of_these", True))
        # Positive none_of_these from ambiguous unclear texts!
        for r in _pick_even([x for x in app_rows if x["intended"] == "unclear"], per_bucket):
            selected.append(("none_unclear", r, "none_of_these", False))

        for kind, row, gold_opt, clear in selected:
            state = {"request": row["text"], "candidates": cand_map}
            gold_idx = base_options.index(gold_opt)
            iid = f"jev/j3/pick/{sp['id']}/{split}/{kind}/{_row_uid(row)}"
            rot_rows = []
            for r_idx in range(k):
                perm = [(s + r_idx) % k for s in range(k)]
                rot_opts = [base_options[p] for p in perm]
                rot_crit = {o: base_criteria[o] for o in rot_opts}
                gold_letter = rot_labels[perm.index(gold_idx)]
                msgs = render_choice_prompt(state, sp["instructions"], rot_opts, rot_crit)
                rot_rows.append({
                    "id": f"{iid}/r{r_idx}",
                    "rotation": r_idx,
                    "perm": perm,
                    "labels": rot_labels,
                    "gold_letter": gold_letter,
                    "prompt": msgs,
                })
            items.append({
                "kind": "item",
                "id": iid,
                "family_id": f"jev.j3.pick.{sp['id']}",
                "primitive": "pick:allowNone",
                "seed": int(row["seed"]),
                "unclear": not clear,
                "clear": clear,
                "arity": k,
                "options": base_options,
                "gold": gold_opt,
                "y": [1.0 if o == gold_opt else 0.0 for o in base_options],
                "rows": rot_rows,
            })
    return items


def build_all_j3_rows(
    out_dir: Path,
    clean_rows_script: Path,
    *,
    split: str = "train",
    noul_per_bucket: int = 12,
    score_per_level: int = 8,
    pick_per_bucket: int = 8,
) -> dict[str, Any]:
    jev_splits.require_clean_bank(f"jev-track:j3:{split}")
    noul_items = build_noul_items(split=split, per_bucket=noul_per_bucket)
    score_items = build_score_items(split=split, per_level=score_per_level)
    pick_items = build_pick_items(split=split, per_bucket=pick_per_bucket)

    # Filter out any rare coincidental 1017 8-word overlap via clean_rows.BankText BEFORE emitting!
    noul_score = noul_items + score_items
    all_items = noul_score + pick_items
    bt_all = jev_splits.clean_rows_banktext_check(all_items)
    if bt_all["refused"] > 0:
        bad_ids = set(bt_all["by_reason"].keys())
        noul_items = [x for x in noul_items if x["id"] not in bad_ids]
        score_items = [x for x in score_items if x["id"] not in bad_ids]
        pick_items = [x for x in pick_items if x["id"] not in bad_ids]
        noul_score = noul_items + score_items
        all_items = noul_score + pick_items

    out_dir.mkdir(parents=True, exist_ok=True)
    p_ns = out_dir / f"j3_noul_score_{split}.jsonl"
    p_pk = out_dir / f"j3_pick_{split}.jsonl"
    p_all = out_dir / f"j3_all_{split}.jsonl"

    def _dump(path: Path, rows: list[dict]) -> str:
        path.write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in rows), encoding="utf-8")
        return hashlib.sha256(path.read_bytes()).hexdigest()

    sha_ns = _dump(p_ns, noul_score)
    sha_pk = _dump(p_pk, pick_items)
    sha_all = _dump(p_all, all_items)

    # 1. Fail-closed clean_rows.py check --brier on noul + score!
    cp = subprocess.run([sys.executable, "-B", str(clean_rows_script), "check", "--brier", str(p_ns)], capture_output=True, text=True)
    rep = json.loads(cp.stdout.strip()) if cp.stdout.strip() else {}
    if cp.returncode != 0 or (rep.get("brier") or {}).get("refused") != 0:
        raise SystemExit(f"J3 clean_rows.py check --brier FAILED (rc={cp.returncode}): {rep} {cp.stderr}")

    # 2. Fail-closed BankText check on ALL items (including pick)!
    bt_final = jev_splits.clean_rows_banktext_check(all_items)
    if bt_final["refused"] != 0:
        raise SystemExit(f"J3 BankText check FAILED: {bt_final}")

    return {
        "track": "J3",
        "split": split,
        "counts": {
            "noul": len(noul_items),
            "score": len(score_items),
            "pick": len(pick_items),
            "total_items": len(all_items),
            "total_rotation_rows": sum(len(it["rows"]) for it in all_items),
            "by_primitive": dict(Counter(it["primitive"] for it in all_items)),
            "filtered_coincidental_overlap": bt_all["refused"],
        },
        "files": {
            "noul_score": {"path": str(p_ns), "sha256": sha_ns},
            "pick": {"path": str(p_pk), "sha256": sha_pk},
            "all": {"path": str(p_all), "sha256": sha_all},
        },
        "clean_rows_noul_score": rep["brier"],
        "banktext_all": {"rows": bt_final["rows"], "refused": bt_final["refused"]},
    }


def main() -> int:
    ap = argparse.ArgumentParser(description="Build Track J3 clean multi-primitive Brier calibration rows.")
    ap.add_argument("--out-dir", type=Path, required=True)
    ap.add_argument("--split", choices=["train", "eval"], default="train")
    ap.add_argument("--clean-rows-script", type=Path, default=WT / "recipe/clean_rows.py")
    args = ap.parse_args()
    summary = build_all_j3_rows(args.out_dir, args.clean_rows_script, split=args.split)
    print(json.dumps(summary, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
