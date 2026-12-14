"""The trained-token mix of a training file, per group, measured through Halo's own data path.

``measure_groups`` runs a training file through what Halo's SFT script runs before the trainer
(recipe/verify/halo_text.py, the PACKCHECK path): the yaml's tokenizer and chat template, Halo's loader and its seeded
train/test split, the chat-template tokenize (a row over max_length is dropped), bfd packing and the completion-only
packing collator. For every group it reports rows, rows dropped for length, tokens and trained (unmasked) tokens, for the
train split as packed and for the whole file (both splits). Each packed row is attributed to its source row by its token
sequence and its packed trained count must equal the row's count alone; any disagreement is a problem. R4DOSE
(recipe/r4dose.py) groups rows into replay and script; this module's CLI groups them as the freeze reports them.

The CLI's groups: a self-replay row counts under its prompt's stratum (from the replay prompts file, by id), and any
other row under its ``source``. It refuses a self-replay row whose id is not a prompt.

    HALO_ROOT=<halo> python3 recipe/token_mix.py --file ROWS.jsonl --prompts PROMPTS.jsonl [--config SFT.yaml]

The file is a replay rows file, or judge_sft's combined file. It prints one JSON line last; exit 1 on a refusal or a
failed consistency check. The line also reports what ``halo_env.r4bank_guard`` finds in the file (``r4bank_guard``),
report only: rung 3's J3 rows name R4BANK siblings and stay as they are (lead 17:05 ruling, as sft_gate). Rung 4's
builder, recipe/r4dose.py, refuses on the same rule.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import sys
import tempfile
from pathlib import Path

RECIPE = Path(__file__).resolve().parent
sys.path[:0] = [str(RECIPE), str(RECIPE / "verify")]
import judge_rows as jr  # noqa: E402

sys.path.insert(0, str(RECIPE.parent / "halo_env"))
from halo_env import r4bank_guard  # noqa: E402

CONFIG = RECIPE / "qwen3.8-27b" / "judge_sft.yaml"


class MixRefused(ValueError):
    """The file can't be grouped: nothing is measured."""


def sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def rows_of(data: bytes) -> list[dict]:
    return [json.loads(line) for line in data.decode().split("\n") if line.strip()]  # not splitlines: U+2028 is text


def measure_groups(halo, built: bytes, group: dict[str, str], names: tuple[str, ...]) -> dict:
    """``built``'s trained tokens per group (``group`` maps row id to one of ``names``), for the packed train split
    and the whole file. ``problems`` lists any row whose packed count differs from its count alone, or that the packs
    hold other than once."""
    zero = lambda: {g: {"rows": 0, "dropped_over_max_length": 0, "tokens": 0, "trained": 0} for g in names}  # noqa: E731
    whole, train_alone, problems = zero(), zero(), []
    alone, by_tokens = {}, {}
    with tempfile.TemporaryDirectory() as tmp:
        path = Path(tmp) / "messages.jsonl"
        path.write_bytes(built)
        ds = halo.load([path])
        packs, _, collator = halo.prepare(ds)
        for split in ("train", "test"):
            for row in ds[split]:
                g = group[row["id"]]
                tok = halo.tokenize_row(row)
                into = (whole, train_alone) if split == "train" else (whole,)
                for counts in into:
                    counts[g]["rows"] += 1
                if not halo.kept(tok):
                    for counts in into:
                        counts[g]["dropped_over_max_length"] += 1
                    continue
                n = halo.trained(tok["input_ids"])
                for counts in into:
                    counts[g]["tokens"] += len(tok["input_ids"])
                    counts[g]["trained"] += n
                if split == "train":
                    alone[row["id"]] = n
                    by_tokens.setdefault(tuple(tok["input_ids"]), []).append(row["id"])
        packed = zero()
        seen: dict[tuple, int] = {}
        bs = halo.sft.per_device_train_batch_size
        rows = [packs[i] for i in range(len(packs))]
        for start in range(0, len(rows), bs):
            batch_rows = rows[start:start + bs]
            batch = collator(batch_rows)
            ids, labels = batch["input_ids"].reshape(-1).tolist(), batch["labels"].reshape(-1).tolist()
            at = 0
            for n in (n for row in batch_rows for n in row["seq_lengths"]):
                seg, lab = tuple(ids[at:at + n]), labels[at:at + n]
                at += n
                owners = by_tokens.get(seg)
                if not owners:
                    problems.append(f"a packed row of {n} tokens matches no train row")
                    continue
                rid = owners[min(seen.get(seg, 0), len(owners) - 1)]
                seen[seg] = seen.get(seg, 0) + 1
                trained = sum(1 for x in lab if x != -100)
                packed[group[rid]]["rows"] += 1
                packed[group[rid]]["tokens"] += n
                packed[group[rid]]["trained"] += trained
                if trained != alone[rid]:
                    problems.append(f"row {rid}: {trained} tokens trained packed, {alone[rid]} alone")
        packed_ids = sum(seen.values())
        if packed_ids != len(alone):
            problems.append(f"the packs hold {packed_ids} rows, the train split keeps {len(alone)}")
        for g in names:
            packed[g]["dropped_over_max_length"] = train_alone[g]["dropped_over_max_length"]
    return {"built_sha256": sha256_bytes(built), "collator": type(collator).__name__, "packs": len(rows),
            "train_packed": packed, "whole_file": whole, "per_row_trained": alone, "problems": problems}


def freeze_groups(rows: list[dict], prompts: list[dict]) -> tuple[dict[str, str], tuple[str, ...]]:
    """A self-replay row's group is its prompt's stratum; any other row's is its source. Names in file order."""
    stratum = {p["id"]: p["stratum"] for p in prompts}
    group, problems = {}, []
    for row in rows:
        rid = row.get("id")
        if rid in group:
            problems.append(f"row id {rid!r} repeats")
        elif row.get("source") == jr.REPLAY_SOURCE:
            if rid in stratum:
                group[rid] = stratum[rid]
            else:
                problems.append(f"self-replay row {rid!r} is not a replay prompt")
        else:
            group[rid] = str(row.get("source"))
    if problems:
        raise MixRefused("; ".join(problems[:20]))
    return group, tuple(dict.fromkeys(group.values()))


def with_shares(counts: dict) -> dict:
    total = sum(c["trained"] for c in counts.values())
    return {"total_trained": total,
            "share": {g: (c["trained"] / total if total else None) for g, c in counts.items()}}


def mix(halo, data: bytes, prompts: bytes) -> dict:
    rows = rows_of(data)
    group, names = freeze_groups(rows, rows_of(prompts))
    got = measure_groups(halo, data, group, names)
    got.pop("per_row_trained")
    return {"file_sha256": sha256_bytes(data), "prompts_sha256": sha256_bytes(prompts), "rows": len(rows),
            "groups": list(names), "collator": got["collator"],
            "train_packed": got["train_packed"], "train_packed_trained": with_shares(got["train_packed"]),
            "whole_file": got["whole_file"], "whole_file_trained": with_shares(got["whole_file"]),
            "problems": got["problems"]}


def guard_report(data: bytes, path: Path | None = None) -> dict:
    """r4bank_guard's findings on a file, report only: ``{"conflicts": n, "first": [...]}``, or ``{"refused": why}``
    when the guard has no usable manifest."""
    try:
        found = r4bank_guard.conflicts(rows_of(data), path)
    except r4bank_guard.Refused as e:
        return {"refused": str(e)}
    return {"conflicts": len(found), "first": found[:5]}


def main(argv=None) -> int:
    p = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    p.add_argument("--file", type=Path, required=True)
    p.add_argument("--prompts", type=Path, required=True)
    p.add_argument("--config", type=Path, default=CONFIG)
    a = p.parse_args(argv)
    from halo_text import HaloText

    halo = HaloText(a.config)
    try:
        if halo.problems:
            raise MixRefused("; ".join(halo.problems))
        result = mix(halo, a.file.read_bytes(), a.prompts.read_bytes())
    except MixRefused as e:
        print(json.dumps({"refused": str(e), "problems": [str(e)]}))
        return 1
    result["r4bank_guard"] = guard_report(a.file.read_bytes(), a.file)
    result["config_sha256"] = sha256_bytes(Path(a.config).read_bytes())
    result["cpu_differences"] = halo.cpu_differences
    print(json.dumps(result))
    return 1 if result["problems"] else 0


if __name__ == "__main__":
    sys.exit(main())
