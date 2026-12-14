"""EXACT-BRIER-CAL's training rows (CPU only, no model call): train-world judge items at every rotation, plus
DOSE3's own training rows for retention.

    python3 -B modal_launch/brier_rows.py --out <rows.jsonl> [--manifest <manifest.json>]

**Items.** One item per choice row of ``worlds/judge_rows/judge-labels.jsonl`` (sha256 pinned): the exact judge
request a train-split script's ``models.classify`` sends through ``openai_run_judge`` on a train seed (400,000 to
400,099), with the halo_worlds generator's own label for the text: ``b.label`` (a clear text, its option) or
``b.unsure`` (an ambiguous text, the ``unclear`` option). The seven yes/no rows are left out: a yes/no question has
fixed labels, so it has no rotation and a letter offset could fit it.

Each row's request is parsed back into (record, question, criteria) and re-rendered through calib's renderer
(``calib_rows.Renderer``, the bridge's own request captured at ``_post``); a row whose re-render is not byte-equal to
its stored system and user messages is refused. Then calib's ``rotations`` (here with letters past D) renders the item at all K cyclic
rotations of its options (rotation r moves the list r places left: slot s shows option ``(s + r) % K``), so the gold
option sits at every letter once. The item's target ``y`` is over its options in the stored order: one-hot on the
label's option (``unclear`` for an ambiguous text).

**Guards; a row with any conflict is left out, and the kept rows must then show none:** ``r4bank_guard.conflicts``
(the 18 held-out procedures and r4bank's family, seed and path rule), ``r5bank_guard.Guard().conflicts`` (r5bank's
training conflicts and judged texts) and ``train_fence.conflicts`` (FRESH-BLOCK), r4dose.guard's three, each on the
row as stored and again on every rendered rotation (the stored row's fields with the rotation's messages). An option
whose meaning refers to the others (``judge_rows.catch_alls``) refuses the build: rotating it in front of the clear
options would make it read wrong.

**Retention.** DOSE3's training file as DOSE3 trained it, ``recipe/qwen3.8-27b/data/dose3/messages.jsonl`` (sha256
pinned, 383 rows: 280 self-replay, 103 b-min gated scripts), every row unchanged. A guard conflict there refuses the
build (it is DOSE3's own file; nothing is dropped from it).

The output file is JSON lines: items first (``kind: "item"``, id order), then retention rows (``kind: "retention"``,
file order). Two builds are byte-equal.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import sys
from collections import Counter
from pathlib import Path

HERE = Path(__file__).resolve().parent
WORK = HERE.parent
for _p in (HERE, WORK / "bridge", WORK / "halo_env", WORK / "worlds", WORK / "recipe", WORK):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

VERSION = "brier-cal-v1"
LETTERS = "ABCDEFGHIJKLMNOPQRSTUVWXYZ"
UNCLEAR = "unclear"
SOURCE = {"path": "results/clean-step2/labels/judge-labels.jsonl",
          "sha256": "da9ff6aee2b1006665fc0ff44849ac51d5c7b1101808178ca3647048856c118f", "rows": 1191}
RETENTION = {"path": "recipe/qwen3.8-27b/data/dose3/messages.jsonl",
             "sha256": "acef93dfdb79106b63522f54235bc737df90ab01212b0c6bf65bf82380eb93a0", "rows": 277,
             "sources": {"self-replay": 201, "bmin-self-gated": 76}}
RECORD_HEAD = "Record:\n"
QUESTION_SEP = "\n\nQuestion: "
ANSWER_HEAD = "\nAnswer with exactly one of: "


class RowsRefused(SystemExit):
    """The build stops: nothing is written."""


def sha256(b: bytes) -> str:
    return hashlib.sha256(b).hexdigest()


def pinned(pin: dict) -> bytes:
    raw = (WORK / pin["path"]).read_bytes()
    if sha256(raw) != pin["sha256"]:
        raise RowsRefused(f"{pin['path']} is not sha256 {pin['sha256']}")
    return raw


def jsonl(raw: bytes) -> list[dict]:
    return [json.loads(line) for line in raw.decode("utf-8").split("\n") if line.strip()]


# ------------------------------------------------------------------------------------------------- parse


def parse_request(user: str, options: list[str]) -> tuple[object, str, dict]:
    """(state, instructions, criteria in ``options`` order) from the bridge's choice request text. The parse is only
    a proposal: :func:`item_of` keeps it only when the bridge re-renders it to the same bytes."""
    if not user.startswith(RECORD_HEAD) or QUESTION_SEP not in user:
        raise ValueError("not a Record/Question request")
    cut = user.index(QUESTION_SEP)  # json.dumps escapes newlines in strings, so the record has no blank line
    state = json.loads(user[len(RECORD_HEAD):cut])
    tail = user[cut + len(QUESTION_SEP):]
    labels = list(LETTERS[:len(options)])
    end = f"{ANSWER_HEAD}{', '.join(labels)}."
    if not tail.endswith(end):
        raise ValueError(f"the request does not end with {end!r}")
    tail = tail[:-len(end)]
    head = f"\nOptions:\n{labels[0]}. {options[0]}"
    k = tail.rfind(head)
    if k < 0:
        raise ValueError("no options block in the stored order")
    instructions, block = tail[:k], tail[k + len("\nOptions:\n"):]
    criteria, pos = {}, 0
    for i, (lab, opt) in enumerate(zip(labels, options)):
        start = f"{lab}. {opt}"
        if not block.startswith(start, pos):
            raise ValueError(f"option line {lab} is not {opt!r}")
        pos += len(start)
        nxt = block.find(f"\n{labels[i + 1]}. {options[i + 1]}", pos) if i + 1 < len(options) else len(block)
        if nxt < 0:
            raise ValueError(f"no line after {lab}")
        rest = block[pos:nxt]
        if rest and not rest.startswith(": "):
            raise ValueError(f"option line {lab} has {rest[:20]!r} after its name")
        criteria[opt] = rest[2:] if rest else ""
        pos = nxt + 1
    return state, instructions, criteria


def worlds_judge_rows():
    """worlds/tools/judge_rows.py, the builder of the source rows (recipe/ has another module of that name)."""
    import importlib.util

    mod = sys.modules.get("brier_worlds_judge_rows")
    if mod is None:
        spec = importlib.util.spec_from_file_location("brier_worlds_judge_rows", WORK / "worlds/tools/judge_rows.py")
        mod = importlib.util.module_from_spec(spec)
        sys.modules[spec.name] = mod
        spec.loader.exec_module(mod)
    return mod


def bare(messages: list[dict]) -> list[dict]:
    return [{"role": m["role"], "content": m["content"]} for m in messages]


def item_of(row: dict, renderer) -> dict:
    """One item from one stored choice row, or ValueError: the row re-rendered byte-equal, its label's option at its
    stored letter, then every cyclic rotation through calib's ``rotations``."""
    jr = worlds_judge_rows()
    prov = json.loads(row["provenance"]) if isinstance(row["provenance"], str) else row["provenance"]
    options, gold = list(prov["options"]), prov["option"]
    if prov.get("question_type") != "choice":
        raise ValueError(f"{row['id']}: a {prov.get('question_type')} question has no rotation")
    if len(set(options)) != len(options) or gold not in options or len(options) < 2:
        raise ValueError(f"{row['id']}: options {options} with gold {gold!r}")
    if bool(prov.get("unclear")) != (gold == UNCLEAR):
        raise ValueError(f"{row['id']}: unclear {prov.get('unclear')!r} with gold {gold!r}")
    msgs = row["messages"]
    if [m["role"] for m in msgs] != ["system", "user", "assistant"] or \
            msgs[2]["content"] != LETTERS[options.index(gold)]:
        raise ValueError(f"{row['id']}: the stored answer is not the gold option's letter")
    if any(m.get(k) not in (None, []) for m in msgs for k in ("thinking", "tool_calls", "tool_call_id")):
        raise ValueError(f"{row['id']}: a message carries thinking or tool fields")
    state, instructions, criteria = parse_request(msgs[1]["content"], options)
    if jr.catch_alls({"criteria": criteria}):
        raise RowsRefused(f"{row['id']}: a catch-all option ({sorted(jr.catch_alls({'criteria': criteria}))}) cannot "
                          f"rotate in front of the clear options")
    if renderer.messages(state, instructions, criteria) != bare(msgs[:2]):
        raise ValueError(f"{row['id']}: the bridge does not re-render the stored request")
    half = {"id": row["id"], "options": options, "definitions": criteria, "state": state, "question": instructions,
            "gold": gold}
    rots = rotations(half, renderer)
    k = len(options)
    if rots[0]["messages"] != bare(msgs[:2]) or rots[0]["gold_letter"] != msgs[2]["content"]:
        raise ValueError(f"{row['id']}: rotation 0 is not the stored request")
    rows = []
    for r, rot in enumerate(rots):
        perm = [(s + r) % k for s in range(k)]
        if rot["rotation"] != r or rot["options"] != [options[p] for p in perm] or \
                rot["labels"] != list(LETTERS[:k]) or rot["gold_letter"] != LETTERS[perm.index(options.index(gold))]:
            raise ValueError(f"{row['id']}: rotation {r} is not cyclic rotation {r}")
        rows.append({"id": f"{row['id']}/r{r}", "rotation": r, "perm": perm, "labels": rot["labels"],
                     "gold_letter": rot["gold_letter"], "prompt": rot["messages"]})
    return {"kind": "item", "id": row["id"], "family_id": row["family_id"], "seed": prov["seed"],
            "unclear": gold == UNCLEAR, "clear": gold != UNCLEAR, "arity": k, "options": options, "gold": gold,
            "y": [1.0 if o == gold else 0.0 for o in options], "rows": rows}


def rotations(half: dict, renderer) -> list[dict]:
    """calib_rows.rotations with letters past D (calib's own stop at four options; a five-option item needs E). Equal
    to calib's for every item of four options or fewer (a test)."""
    names = half["options"]
    out = []
    for r in range(len(names)):
        rot = names[r:] + names[:r]
        crit = {n: half["definitions"][n] for n in rot}
        msgs = renderer.messages(half["state"], half["question"], crit)
        labels = list(LETTERS[:len(rot)])
        out.append({"id": f"{half['id']}/r{r}", "half": half["id"], "rotation": r, "options": rot,
                    "texts": [f"{n}: {crit[n]}" for n in rot], "labels": labels,
                    "gold_letter": labels[rot.index(half["gold"])], "messages": msgs})
    return out


def rotation_rows(item: dict, row: dict) -> list[dict]:
    """Each rendered rotation as a training row for the guards: the stored row's fields, the rotation's messages
    with its gold letter."""
    out = []
    for r in item["rows"]:
        msgs = [dict(m, thinking=None, tool_calls=None, tool_call_id=None) for m in r["prompt"]]
        msgs.append({"role": "assistant", "content": r["gold_letter"], "thinking": None, "tool_calls": None,
                     "tool_call_id": None})
        out.append({**row, "id": r["id"], "messages": msgs})
    return out


# ------------------------------------------------------------------------------------------------- guards


class Guards:
    """r4dose.guard's three refusals (DOSE3's own data path), as lists, on rows as trained: r4bank_guard,
    r5bank_guard, train_fence."""

    def __init__(self):
        from halo_env import r4bank_guard, r5bank_guard, train_fence

        self.r4, self.fence = r4bank_guard, train_fence
        self.r5 = r5bank_guard.Guard()

    def conflicts(self, rows: list[dict], path: str | None = None) -> dict[str, list[str]]:
        return {"r4bank_guard": list(self.r4.conflicts(rows, path)),
                "r5bank_guard": list(self.r5.conflicts(rows, path)),
                "train_fence": list(self.fence.conflicts(rows, path))}

    def record(self) -> dict:
        return {"r4bank_manifest_sha256": sha256(Path(self.r4.MANIFEST).read_bytes()), "r5bank": self.r5.record(),
                "train_fence_blocks": list(self.fence.FENCED_TRAIN_BLOCKS)}


def count(found: dict[str, list[str]]) -> int:
    return sum(len(v) for v in found.values())


# ------------------------------------------------------------------------------------------------- build


def build(guards: Guards | None = None, renderer=None) -> tuple[bytes, dict]:
    """The rows file and its manifest, or RowsRefused."""
    import calib_rows as cr

    src = jsonl(pinned(SOURCE))
    if len(src) != SOURCE["rows"]:
        raise RowsRefused(f"{SOURCE['path']} has {len(src)} rows, not {SOURCE['rows']}")
    ret = jsonl(pinned(RETENTION))
    got = Counter(r.get("source") for r in ret)
    if len(ret) != RETENTION["rows"] or dict(got) != RETENTION["sources"]:
        raise RowsRefused(f"{RETENTION['path']}: {len(ret)} rows {dict(got)}, not {RETENTION['rows']} "
                          f"{RETENTION['sources']}")
    guards = guards or Guards()
    renderer = renderer or cr.Renderer()
    left_out: dict[str, list[str]] = {"yes_no": [], "render": []}
    items, by_id = [], {}
    for row in src:
        prov = json.loads(row["provenance"])
        if prov.get("question_type") != "choice":
            left_out["yes_no"].append(row["id"])
            continue
        try:
            it = item_of(row, renderer)
        except ValueError as e:
            left_out["render"].append(f"{row['id']}: {str(e)[:160]}")
            continue
        items.append(it)
        by_id[it["id"]] = row
    if left_out["render"]:
        raise RowsRefused(f"{len(left_out['render'])} rows do not re-render: {left_out['render'][:3]}")
    # a row with any conflict, as stored or at any rotation, is left out
    hits: dict[str, Counter] = {}
    kept = []
    for it in items:
        row = by_id[it["id"]]
        found = guards.conflicts([row] + rotation_rows(it, row))
        n = {k: len(v) for k, v in found.items() if v}
        if n:
            hits[it["id"]] = Counter(n)
        else:
            kept.append(it)
    final_rows = [r for it in kept for r in rotation_rows(it, by_id[it["id"]])]
    after = guards.conflicts(final_rows, SOURCE["path"])
    if count(after):
        raise RowsRefused(f"the kept rows still conflict: { {k: v[:2] for k, v in after.items() if v} }")
    ret_found = guards.conflicts(ret, RETENTION["path"])
    if count(ret_found):
        raise RowsRefused(f"DOSE3's rows conflict: { {k: v[:2] for k, v in ret_found.items() if v} }")
    kept.sort(key=lambda it: it["id"])
    lines = [json.dumps(it, ensure_ascii=False, sort_keys=True) for it in kept]
    lines += [json.dumps({"kind": "retention", **r}, ensure_ascii=False) for r in ret]  # key order as DOSE3's file
    data = ("\n".join(lines) + "\n").encode("utf-8")
    by_guard = Counter()
    for c in hits.values():
        by_guard.update(c.keys())
    arity = Counter(it["arity"] for it in kept)
    manifest = {
        "kind": "brier-rows", "version": VERSION, "rows_sha256": sha256(data), "bytes": len(data),
        "source": SOURCE, "retention": {**RETENTION, "kept": len(ret)},
        "items": {"kept": len(kept), "clear": sum(it["clear"] for it in kept),
                  "unclear": sum(it["unclear"] for it in kept), "by_arity": {str(k): v for k, v in sorted(arity.items())},
                  "rotation_rows": sum(it["arity"] for it in kept),
                  "gold_letters": dict(sorted(Counter(r["gold_letter"] for it in kept for r in it["rows"]).items()))},
        "left_out": {"yes_no": len(left_out["yes_no"]), "guard": len(hits),
                     "guard_by_check": dict(sorted(by_guard.items())), "guard_ids": sorted(hits)},
        "guards": {**guards.record(), "kept_rows_conflicts": 0, "retention_conflicts": 0},
        "families": len({it["family_id"] for it in kept}),
        "seeds": [min(it["seed"] for it in kept), max(it["seed"] for it in kept)],
    }
    return data, manifest


def read_rows(data: bytes) -> tuple[list[dict], list[dict]]:
    """(items, retention rows) from a rows file, in file order; any other kind refuses."""
    items, ret = [], []
    for row in jsonl(data):
        kind = row.pop("kind", None)
        if kind == "item":
            items.append(row)
        elif kind == "retention":
            ret.append(row)
        else:
            raise RowsRefused(f"a row of kind {kind!r}")
    return items, ret


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--out", required=True)
    ap.add_argument("--manifest")
    a = ap.parse_args(argv)
    data, m = build()
    out = Path(a.out)
    tmp = out.with_suffix(out.suffix + ".tmp")
    tmp.write_bytes(data)
    tmp.replace(out)
    if a.manifest:
        Path(a.manifest).write_text(json.dumps(m, indent=1, sort_keys=True) + "\n")
    print(json.dumps({k: m[k] for k in ("rows_sha256", "items", "left_out")} | {"left_out": {
        k: v for k, v in m["left_out"].items() if k != "guard_ids"}}, sort_keys=True))
    return 0


if __name__ == "__main__":
    sys.exit(main())
