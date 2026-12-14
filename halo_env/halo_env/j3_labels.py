"""J3-LABELS (R20): the J3 judge-rows and the yes/no probe with their abstention option named "unclear" or "ambiguous".

Every J3 row and probe item names its abstention option "unclear" with one fixed (canonical) description. P names it
after the task's wording: "unclear" where the task names that label, "ambiguous" where it only says "genuinely
ambiguous" (results/j3labels/family-wording.json; .647 ambiguous by prompt wording, 50/50 on the choice questions P
actually labels). Ruling R20: a fixed 50/50, stratified, with the description varied independently of the label.

ROWS (results/j3rows/judge-rows.jsonl, read only):
- Description. Choice rows (judge/composed/<family>) of a family that is not an R4BANK held-out procedure's
  (r4bank_guard) and has P strings: half keep the canonical string, half get one of P's verbatim abstention
  descriptions from the same composed family in the composed train screen (e10e06d), picked by seed (``p_pool`` says
  what counts as verbatim). Every other row keeps the canonical string (counted by reason). Yes/no rows (judge/j3) keep
  theirs.
- Label. Inside every cell of (source, truth class, abstention slot, answer letter, yes/no form, description kind,
  the P string's own word), half "unclear" and half "ambiguous".
- Halves (``halves``): a cell's ids sorted by sha256(SALT + tag + id), assigned alternately, starting with the side
  that has fewer so far over the whole file. Each cell then differs by at most 1, and the file by at most 1.
- A row changes in its abstention option line only ("D. unclear: <canonical>" -> "D. ambiguous: <description>"); the
  answer letter, the slot, the other options and the record are unchanged.

PROBE (results/j3rows/yesno-probe.jsonl, read only): each of the 102 items under every RENDERING, the criteria key
renamed in place (same slot), the truth renamed on open items, ``abstain`` the item's own label, id suffixed
"#<rendering>", one file per rendering: unclear and ambiguous with the canonical description (binding), unsure with
the canonical description, unclear-bare / ambiguous-bare with no description, and unclear-seen / ambiguous-seen with the
P string on the most rows, verbatim (report only).

    python -m halo_env.j3_labels --out results/j3labels
"""

from __future__ import annotations

import argparse
import collections
import hashlib
import json
import re
import sys
from pathlib import Path
from typing import Any

WORK = Path(__file__).resolve().parents[2]
ROWS = WORK / "results" / "j3rows" / "judge-rows.jsonl"
PROBE = WORK / "results" / "j3rows" / "yesno-probe.jsonl"
CENSUS = WORK / "results" / "j3labels" / "census.json"
FAMILY_WORDING = WORK / "results" / "j3labels" / "family-wording.json"
TRAJECTORIES = WORK / "results" / "bakeoff" / "Qwen-Qwen3.8-27B" / "wf-composed-screen" / \
    "emit-js_composed-judged__Qwen-Qwen3.8-27B__train0.trajectories.jsonl"
SALT = "j3-label-v2|"
UNCLEAR = "unclear"
LABELS = ("unclear", "ambiguous")  # the binding pair, 50/50
# The abstention keys whose descriptions are P's pool: the census's labels but "open", which is also an ordinary option
# name (a status), so a criteria entry under it is not known to be an abstention option.
P_LABELS = ("unclear", "ambiguous")
CANONICAL = "The text does not settle it: it fits two of the answers equally well, or what would decide it is missing."
RENDERINGS = {  # name: (label, description: "canonical", "bare" or "seen", binding)
    "unclear": ("unclear", "canonical", True),
    "ambiguous": ("ambiguous", "canonical", True),
    "unsure": ("unsure", "canonical", False),
    "unclear-bare": ("unclear", "bare", False),
    "ambiguous-bare": ("ambiguous", "bare", False),
    # report only (lead 17:56): ONE P string that is in the training rows, the most used, verbatim, at each label: the
    # same-text description swap (canonical vs a seen P string) at a fixed label
    "unclear-seen": ("unclear", "seen", False),
    "ambiguous-seen": ("ambiguous", "seen", False),
}
OPTION_LINE = re.compile(r"^([A-Z])\. unclear: (.*)$", re.M)
_CRITERIA = re.compile(r"\bcriteria\s*:\s*\{([^{}]*)\}")
_ENTRY = re.compile(r"""(?:^|[,{\s])["']?(%s)["']?\s*:\s*(\S)""" % "|".join(P_LABELS))
_LITERAL = re.compile(r"""(["'])([^"'\\\n]*)\1\s*(?=,|$)""")


def _sha(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def _h(tag: str, item_id: str) -> str:
    return _sha(f"{SALT}{tag}|{item_id}".encode())


def _lines(text: str) -> list[str]:
    """JSONL lines split on "\n" only: writers use ensure_ascii=False, so a text may hold U+2028, U+2029 or U+0085 raw,
    where str.splitlines() would split it. Blank lines (the trailing one) are dropped."""
    return [line for line in text.split("\n") if line.strip()]


def _jsonl(path: Path) -> list[dict]:
    return [json.loads(line) for line in _lines(path.read_text())]


def _write(path: Path, rows: list[dict]) -> str:
    body = "".join(json.dumps(r, ensure_ascii=False) + "\n" for r in rows)
    path.write_text(body)
    return _sha(body.encode())


# --- ids -------------------------------------------------------------------------------------------------------------


def check_train_id(item_id: str) -> None:
    """A J3 row or probe item id names a train family (composed rows: checked against halo_worlds) or the J3 brief set."""
    parts = item_id.split("/")
    if "dev" in parts:
        raise ValueError(f"{item_id}: a dev id")
    if parts[:2] == ["judge", "composed"]:
        if str(WORK / "worlds") not in sys.path:
            sys.path.insert(0, str(WORK / "worlds"))
        import halo_worlds

        try:
            split = halo_worlds.get(parts[2]).split
        except Exception:  # noqa: BLE001 - an unknown family is not a train family either
            split = None
        if split != "train":
            raise ValueError(f"{item_id}: {parts[2]} is not a train family (split {split})")
    elif parts[:2] != ["judge", "j3"] and not (parts[0] == "probe" and parts[1].startswith("j3.")):
        raise ValueError(f"{item_id}: not a J3 judge-row or probe id")


def held_out_family(family: str) -> bool:
    """True when ``family`` is (a variant of) one of R4BANK's held-out procedures."""
    from halo_env import r4bank_guard

    return r4bank_guard.named_procedure({"family": family}) is not None


# --- P's verbatim descriptions ---------------------------------------------------------------------------------------


def script_descriptions(script: str, sent: set[str]) -> tuple[list[str], collections.Counter]:
    """The abstention descriptions of one script, verbatim: inside a ``criteria: {...}`` object with no nested braces,
    the value of an abstention key (P_LABELS) that is a single '...' or "..." literal on one line with no backslash,
    not empty, for a label in ``sent`` (the labels the script's runs sent the judge). Everything else is counted."""
    found, refused = [], collections.Counter()
    for crit in _CRITERIA.finditer(script):
        body = crit.group(1)
        for entry in _ENTRY.finditer(body):
            label = entry.group(1)
            literal = _LITERAL.match(body, entry.start(2))
            if literal is None:
                refused["not a plain one-line literal"] += 1
            elif not literal.group(2).strip():
                refused["empty"] += 1
            elif label not in sent:
                refused["label never sent to the judge"] += 1
            else:
                found.append(literal.group(2))
    return found, refused


def _sent(trajectory: dict) -> set[str]:
    return {o for run in trajectory["record"].get("runs") or [] for call in run.get("judge_calls") or []
            for q in call["questions"].values() if q["type"] == "choice" for o in q["options"]}


def p_pool(path: Path = TRAJECTORIES) -> tuple[dict[str, list[str]], dict]:
    """``{family: sorted distinct verbatim descriptions}`` over P's composed TRAIN trajectories, R4BANK held-out
    procedures' families left out; and the counts of what was refused."""
    pool: dict[str, set[str]] = collections.defaultdict(set)
    refused: collections.Counter = collections.Counter()
    held_counts: collections.Counter = collections.Counter()
    held: set[str] = set()
    for line in _lines(path.read_text()):
        t = json.loads(line)
        if "meta" in t:
            continue
        if t.get("split") != "train":
            raise ValueError("P's descriptions are read from train trajectories only")
        family = t["family_id"]
        if held_out_family(family):
            held.add(family)
            found, why = script_descriptions(t["record"].get("script") or "", _sent(t))
            held_counts["strings_not_used"] += len(found)
            held_counts.update(why)
            continue
        found, why = script_descriptions(t["record"].get("script") or "", _sent(t))
        pool[family].update(found)
        refused.update(why)
    return {f: sorted(v) for f, v in sorted(pool.items())}, {"refused": dict(refused), "held_out_families": len(held),
                                                             "in_held_out_families_counted_not_read": dict(held_counts)}


def p_word(text: str) -> str:
    """Which abstention word P's own description carries: ambiguous, unclear, both or neither."""
    a, u = (bool(re.search(rf"\b{w}\b", text, re.I)) for w in ("ambiguous", "unclear"))
    return "both" if a and u else "ambiguous" if a else "unclear" if u else "neither"


# --- rows ------------------------------------------------------------------------------------------------------------


def parse_row(row: dict) -> dict:
    """The row's strata: source, abstention slot, answer letter, truth class, yes/no form, family."""
    user, answer = row["messages"][1]["content"], row["messages"][2]["content"].strip()
    lines = OPTION_LINE.findall(user)
    if len(lines) != 1:
        raise ValueError(f"{row['id']}: not exactly one unclear option line")
    slot, description = lines[0]
    if description != CANONICAL:
        raise ValueError(f"{row['id']}: the abstention description is not the canonical J3 string")
    options = dict(re.findall(r"^([A-Z])\. ([^:\n]+)", user, re.M))
    if answer not in options:
        raise ValueError(f"{row['id']}: answer {answer!r} is not an option letter")
    parts = row["id"].split("/")
    choice = parts[:2] == ["judge", "composed"]
    form = "choice" if choice else ("meanings" if re.search(r"^[A-Z]\. yes: ", user, re.M) else "bare")
    return {"source": "choice" if choice else "yesno", "slot": slot, "answer": answer,
            "class": "open" if answer == slot else "clear", "form": form, "family": parts[2] if choice else None}  # fmt: skip


def halves(ids_by_cell: dict, a: str, b: str, tag: str, margin: Any = None) -> dict[str, str]:
    """Each cell split between ``a`` and ``b``: its ids in sha256(SALT + tag + id) order, alternately. A cell starts
    with the side that has fewer so far in its ``margin(cell)`` group, then over the whole, then ``a``. Cells differ by
    at most 1, and each margin group and the whole by at most its odd cells' imbalance (in practice 1)."""
    out: dict[str, str] = {}
    total = {a: 0, b: 0}
    group: dict = collections.defaultdict(lambda: {a: 0, b: 0})
    for cell in sorted(ids_by_cell, key=repr):
        g = group[margin(cell) if margin else None]
        first = min((a, b), key=lambda side: (g[side], total[side], side != a))
        order = (first, b if first == a else a)
        for n, item_id in enumerate(sorted(ids_by_cell[cell], key=lambda i: _h(tag, i))):
            side = order[n % 2]
            out[item_id] = side
            total[side] += 1
            g[side] += 1
    return out


def relabel_row(row: dict, label: str, description: str = CANONICAL) -> dict:
    out = json.loads(json.dumps(row))
    user = out["messages"][1]["content"]
    if len(OPTION_LINE.findall(user)) != 1:
        raise ValueError(f"{row['id']}: not exactly one unclear option line")
    out["messages"][1]["content"] = OPTION_LINE.sub(lambda m: f"{m.group(1)}. {label}: {description}", user)
    return out


def assign_rows(rows: list[dict], pool: dict[str, list[str]]) -> dict[str, dict]:
    """Per row id: strata, description kind (canonical / p_string, with why canonical), description, label."""
    info = {r["id"]: parse_row(r) for r in rows}
    eligible = collections.defaultdict(list)
    for rid, s in info.items():
        s["kind"], s["why"] = "canonical", None
        if s["source"] == "yesno":
            s["why"] = "yes/no row"
        elif held_out_family(s["family"]):
            s["why"] = "R4BANK held-out procedure's family"
        elif not pool.get(s["family"]):
            s["why"] = "no P description in the family"
        else:
            eligible[(s["family"], s["class"], s["slot"], s["answer"])].append(rid)
    kinds = halves(eligible, "p_string", "canonical", "kind")  # half the eligible rows (lead, Q5 (a))
    for rid, kind in kinds.items():
        info[rid]["kind"] = kind
        if kind == "canonical":
            info[rid]["why"] = "drawn canonical"
    for rid, s in info.items():
        if s["kind"] == "p_string":
            strings = pool[s["family"]]
            s["description"] = strings[int(_h("pick", rid), 16) % len(strings)]
            s["p_word"] = p_word(s["description"])
        else:
            s["description"], s["p_word"] = CANONICAL, None
    cells = collections.defaultdict(list)
    for rid, s in info.items():
        cells[(s["source"], s["class"], s["slot"], s["answer"], s["form"], s["kind"], s["p_word"])].append(rid)
    # margin: source, class, description kind and the P string's word, the cells' coarse strata (R20's balance)
    for rid, label in halves(cells, *LABELS, "label", margin=lambda c: (c[0], c[1], c[5], c[6])).items():
        info[rid]["label"] = label
    return info


# --- probe -----------------------------------------------------------------------------------------------------------


def most_used(used: collections.Counter) -> tuple[str, int]:
    """The P string on the most rows (a tie goes to the first in code-point order) and its count."""
    return min(used.items(), key=lambda kv: (-kv[1], kv[0]))


def render_probe(item: dict, rendering: str, seen: str | None = None) -> dict:
    label, description, binding = RENDERINGS[rendering]
    if description == "seen" and not seen:
        raise ValueError(f"the {rendering} rendering needs the seen P string")
    out = json.loads(json.dumps(item))
    ((_, question),) = out["request"]["questions"].items()
    if question["criteria"].get(UNCLEAR) != CANONICAL:
        raise ValueError(f"{item['id']}: no unclear option with the canonical description")
    text = {"canonical": CANONICAL, "bare": "", "seen": seen}[description]
    question["criteria"] = {(label if k == UNCLEAR else k): (text if k == UNCLEAR else v) for k, v in question["criteria"].items()}
    if out["truth"] == UNCLEAR:
        out["truth"] = label
    out.update(id=f"{item['id']}#{rendering}", source_id=item["id"], abstain=label, rendering=rendering, binding=binding)
    return out


# --- build -----------------------------------------------------------------------------------------------------------


def _tally(info: dict, *keys: str) -> dict:
    c = collections.Counter(tuple(str(s[k]) for k in keys) for s in info.values())
    out: dict = {}
    for key, n in sorted(c.items()):
        d = out
        for part in key[:-1]:
            d = d.setdefault(part, {})
        d[key[-1]] = n
    return out


def build(out: Path, rows_path: Path = ROWS, probe_path: Path = PROBE, trajectories: Path = TRAJECTORIES) -> dict:
    rows, probe = _jsonl(rows_path), _jsonl(probe_path)
    for item in [*rows, *probe]:
        check_train_id(item["id"])
    pool, pool_counts = p_pool(trajectories)
    info = assign_rows(rows, pool)
    new_rows = [relabel_row(r, info[r["id"]]["label"], info[r["id"]]["description"]) for r in rows]
    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    used = collections.Counter(s["description"] for s in info.values() if s["kind"] == "p_string")
    seen, uses = most_used(used)
    probes = {}
    for name, (label, description, binding) in RENDERINGS.items():
        items = [render_probe(i, name, seen) for i in probe]
        probes[name] = {"file": f"yesno-probe.{name}.jsonl", "sha256": _write(out / f"yesno-probe.{name}.jsonl", items),
                        "label": label, "description": description, "binding": binding, "n": len(items),
                        "by_class": dict(collections.Counter(i["class"] for i in items))}  # fmt: skip
    manifest = {
        "salt": SALT, "labels": list(LABELS), "canonical": CANONICAL,
        "p_strings_on": "half the eligible choice rows: not an R4BANK held-out procedure's family, P strings in the family (lead, Q5 (a))",
        "alternatives_considered_not_used": ["a P string on every eligible choice row (500/500): description kind would equal not-a-sibling",
                                             "a free hash draw: 883/951, not stratified", "the census share (unclear 99.4%): the wrong population"],
        "alternative_considered": {"file": str(FAMILY_WORDING.relative_to(WORK)), "sha256": _sha(FAMILY_WORDING.read_bytes()),
                                   "share_by_prompt_wording": json.loads(FAMILY_WORDING.read_text())["implied_share"]["main"],
                                   "ruling": "R20: 50/50, the share of choice questions P actually labels"},
        "inputs": {str(p.relative_to(WORK)): _sha(p.read_bytes()) for p in (rows_path, probe_path, trajectories, CENSUS)},
        "p_pool": {"families": len(pool), "strings": sum(len(v) for v in pool.values()), **pool_counts,
                   "strings_used": len(used), "families_used": len({s["family"] for s in info.values() if s["kind"] == "p_string"})},
        "rows": {"file": "judge-rows.jsonl", "sha256": _write(out / "judge-rows.jsonl", new_rows), "n": len(new_rows),
                 "by_label": _tally(info, "label"),
                 "by_source_kind_label": _tally(info, "source", "kind", "label"),
                 "choice_by_kind_sibling": _tally({k: {**v, "sibling": v["why"] == "R4BANK held-out procedure's family"}
                                                   for k, v in info.items() if v["source"] == "choice"}, "kind", "sibling"),
                 "canonical_why": _tally({k: s for k, s in info.items() if s["kind"] == "canonical"}, "why"),
                 "by_p_word_label": _tally({k: s for k, s in info.items() if s["kind"] == "p_string"}, "p_word", "label"),
                 "by_source_class_label": _tally(info, "source", "class", "label"),
                 "by_answer_label": _tally(info, "answer", "label"),
                 "by_slot_label": _tally(info, "slot", "label"),
                 "by_form_label": _tally(info, "form", "label")},
        "probe": probes,
        "seen_p_string": {"string": seen, "uses_in_rows": uses, "family": min(s["family"] for s in info.values() if s["description"] == seen),
                          "rule": "the P string on the most rows; a tie goes to the first in code-point order", "renderings": ["unclear-seen", "ambiguous-seen"],
                          "binding": False},
    }  # fmt: skip
    (out / "manifest.json").write_text(json.dumps(manifest, indent=1, ensure_ascii=False) + "\n")
    return manifest


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--out", required=True)
    args = parser.parse_args(argv)
    print(json.dumps(build(Path(args.out)), indent=1, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))
