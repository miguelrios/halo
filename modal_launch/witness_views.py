"""Teacher views of the witness pilot, and the cyclic option rotations its scoring reads.

The **witness view** of a training row is its ordinary user message with one block inserted between the record and
the question: two completed worlds, each a list of one sentence per policy variable. An open row's two worlds are its
recorded witnesses (different forced outcomes); a definite row's two worlds are two distinct completions of its
evidence (the same forced outcome), the second at the same number of changed variables as its open mate's witnesses
where the definite has that many unstated variables. The **control view** inserts a block of the same shape whose
two lists restate only facts the record states (its evidence and its irrelevant facts, in the note and log
wordings), each list cut to the length of the witness list it stands beside.

What a view never holds: an outcome, a label, the gold, the answer letter, the reachable set, the removed variable,
the endpoint, or any option text. The builder reads the row's record, evidence, numbers, irrelevant facts, ids,
policy variables and the witnesses' completions only; it never reads a witness's ``outcome``.

The two worlds' display order is fixed by hash rank: within each endpoint class, rows sorted by
``sha256("witness-v1|display|<id>")`` alternate first/second, so each class is split exactly in half.

Rotation r of a scored row moves its option list r places left and re-renders the same record and question; the
row is scored by the option the chosen letter names, never by the letter.
"""
from __future__ import annotations

import hashlib
import itertools
import json
from pathlib import Path

HERE = Path(__file__).resolve().parent

VERSION = "witness-v1"
HEADER = {
    "witness": "Two complete versions of this record follow. Each keeps the record's facts and states every fact the "
               "policy uses.",
    "control": "Two restatements of this record follow. Each keeps the record's facts and repeats some of them in "
               "other words.",
}
LENGTH_TOLERANCE = {"rel": 0.15, "abs_chars": 40}  # |control list - witness list| <= max(rel x witness, abs) per list
LABEL_FIELDS = ("gold", "answer", "outcome", "reachable", "removed", "endpoint", "key", "asked")


def h(*parts: str) -> str:
    return hashlib.sha256("|".join((VERSION,) + parts).encode()).hexdigest()


class Views:
    """Bound to the pinned exact package (``witness_manifest.load_exact_code()``)."""

    def __init__(self, code: dict):
        self.core, self.render, self.vocab = code["core"], code["render"], code["vocab"]

    # ---- facts as sentences

    def number_for(self, row_id: str, v, value: str) -> int:
        lo, hi = v.buckets[list(v.values).index(value)]
        return lo + int(h("num", row_id, v.name, value)[:12], 16) % (hi - lo + 1)

    def sentence(self, row: dict, name: str, value: str, style: str = "note") -> str:
        v = self.vocab.var_of(self.vocab.APPS[row["app"]], name)
        n = None
        if v.kind == "num":
            if name in row["evidence"] and row["evidence"][name] == value and name in row["numbers"]:
                n = row["numbers"][name]
            elif name in row.get("irrelevant", {}) and row["irrelevant"][name][0] == value:
                n = row["irrelevant"][name][1]
            else:
                n = self.number_for(row["id"], v, value)
        s = self.render.sentence(v, value, n, row["ids"])
        if style == "log":
            return "Confirmed that " + self.render.lower_first(s)
        return s

    # ---- worlds

    def definite_worlds(self, row: dict, k: int) -> list[dict]:
        """Two distinct completions of a definite row's evidence: the first in domain order, and the
        lowest-hash completion that differs from it in exactly ``min(k, free)`` variables."""
        pol = self.core.Policy(row["policy"])
        free = [i for i, n in enumerate(pol.names) if n not in row["evidence"]]
        if not free:
            raise ValueError(f"{row['id']}: no unstated variable, so no second completion")
        combos = []
        for combo in itertools.product(*[pol.domains[i] for i in free]):
            total = dict(row["evidence"])
            total.update({pol.names[i]: v for i, v in zip(free, combo)})
            combos.append({n: total[n] for n in pol.names})
        first = combos[0]
        want = max(1, min(k, len(free)))
        at = [c for c in combos[1:] if sum(c[n] != first[n] for n in pol.names) == want]
        second = min(at, key=lambda c: h("world", row["id"], json.dumps(c, sort_keys=True)))
        return [first, second]

    def worlds(self, row: dict, mate: dict | None) -> list[dict]:
        if row["endpoint"] == "open":
            return [w["completion"] for w in row["witnesses"]]
        w = mate["witnesses"]
        k = sum(w[0]["completion"][n] != w[1]["completion"][n] for n in w[0]["completion"])
        return self.definite_worlds(row, k)

    def world_lines(self, row: dict, world: dict) -> list[str]:
        names = [v["name"] for v in row["policy"]["vars"]]
        return [self.sentence(row, n, world[n]) for n in names]

    def observed_lines(self, row: dict) -> list[str]:
        """Every fact the record states, in the note wording, then again in the log wording, each pass in its own
        hash order."""
        facts = [(n, v) for n, v in row["evidence"].items()] + [(n, x[0]) for n, x in row.get("irrelevant", {}).items()]
        out = []
        for style in ("note", "log") * 4:
            order = sorted(facts, key=lambda f: h("obs", row["id"], style, str(len(out)), f[0]))
            out += [self.sentence(row, n, v, style) for n, v in order]
        return out

    @staticmethod
    def body_len(lines: list[str]) -> int:
        return len("\n".join(f"- {x}" for x in lines))

    def matched(self, pool: list[str], target: int) -> list[str]:
        """The prefix of ``pool`` (at least one line) whose rendered length is closest to ``target``."""
        best, best_d = pool[:1], abs(self.body_len(pool[:1]) - target)
        for i in range(2, len(pool) + 1):
            d = abs(self.body_len(pool[:i]) - target)
            if d < best_d:
                best, best_d = pool[:i], d
        return best

    # ---- the inserted block and the teacher message

    @staticmethod
    def block(kind: str, lists: list[list[str]]) -> str:
        parts = [HEADER[kind]]
        for i, lines in enumerate(lists, 1):
            parts.append(f"Version {i}:")
            parts += [f"- {x}" for x in lines]
        return "\n".join(parts)

    def teacher_messages(self, row: dict, block: str) -> list[dict]:
        sys_msg, user = row["prompt"][0], row["prompt"][1]["content"]
        cut = user.index("\n\nQuestion: ")
        return [dict(sys_msg), {"role": "user", "content": user[:cut] + "\n\n" + block + user[cut:]}]

    def views(self, row: dict, mate: dict | None, first: int) -> dict:
        """Both views of one row. ``first`` (0 or 1) is the world shown first."""
        ws = self.worlds(row, mate)
        if ws[0] == ws[1]:
            raise ValueError(f"{row['id']}: the two worlds are equal")
        order = [ws[first], ws[1 - first]]
        wl = [self.world_lines(row, w) for w in order]
        pool = self.observed_lines(row)
        cl = [self.matched(pool[i * (len(pool) // 2):] + pool[:i * (len(pool) // 2)], self.body_len(x))
              for i, x in enumerate(wl)]
        wb, cb = self.block("witness", wl), self.block("control", cl)
        return {"id": row["id"], "first": first,
                "witness": {"messages": self.teacher_messages(row, wb), "block": wb,
                            "list_lens": [self.body_len(x) for x in wl]},
                "control": {"messages": self.teacher_messages(row, cb), "block": cb,
                            "list_lens": [self.body_len(x) for x in cl]}}


def display_first(row_ids_by_class: dict[str, list[str]]) -> dict[str, int]:
    """Exact half split per endpoint class: rows in display-hash order alternate 0, 1."""
    out = {}
    for _, ids in sorted(row_ids_by_class.items()):
        for i, rid in enumerate(sorted(ids, key=lambda r: (h("display", r), r))):
            out[rid] = i % 2
    return out


def length_ok(v: dict) -> bool:
    return all(abs(c - w) <= max(LENGTH_TOLERANCE["rel"] * w, LENGTH_TOLERANCE["abs_chars"])
               for w, c in zip(v["witness"]["list_lens"], v["control"]["list_lens"]))


def build_views(manifest: dict, code: dict) -> list[dict]:
    """Views for every fit-pool row, in pool order (definite then open per pair)."""
    vb = Views(code)
    rows = manifest["rows"]
    ids = [(e["definite"], e["open"]) for e in manifest["fit_pool"]]
    first = display_first({"definite": [d for d, _ in ids], "open": [o for _, o in ids]})
    out = []
    for d, o in ids:
        out.append(vb.views(rows[d], rows[o], first[d]))
        out.append(vb.views(rows[o], None, first[o]))
    return out


# ---------------------------------------------------------------------------------------------------- rotations


def rotations(row: dict, code: dict) -> list[dict]:
    """Every cyclic rotation of a row's options, re-rendered with the same record and question. Rotation 0 must be
    byte-equal to the row's own message (refused otherwise)."""
    render = code["render"]
    user = row["prompt"][1]["content"]
    parsed = render.parse_user(user)
    if parsed is None:
        raise ValueError(f"{row['id']}: user message does not parse")
    rec, question, opts = parsed
    out = []
    for r in range(len(opts)):
        rot = opts[r:] + opts[:r]
        text = render.user_message(rec, question, rot)
        if r == 0 and text != user:
            raise ValueError(f"{row['id']}: rotation 0 re-renders differently")
        names = [n for n, _ in rot]
        out.append({"id": row["id"], "rotation": r, "options": names, "texts": [t for _, t in rot],
                    "labels": list(render.LETTERS[:len(rot)]),
                    "gold_letter": render.LETTERS[names.index(row["gold"])],
                    "messages": [dict(row["prompt"][0]), {"role": "user", "content": text}]})
    return out


def semantic_correct(rot: dict, choice: str | None) -> bool:
    """A rotation is right when the option its chosen letter names is the row's gold."""
    if choice is None or choice not in rot["labels"]:
        return False
    return rot["options"][rot["labels"].index(choice)] == rot["options"][rot["labels"].index(rot["gold_letter"])]


def sha256_json(obj) -> str:
    return hashlib.sha256(json.dumps(obj, sort_keys=True, ensure_ascii=False).encode()).hexdigest()
