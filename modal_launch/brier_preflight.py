"""EXACT-BRIER-CAL's CPU preflight (lead 12-06): before any GPU, 100% of the rows file through the fit's own data
path, and any problem refuses the launch.

    CALIB_TOKENIZER_DIR=<Qwen3.8-27B tokenizer@37561816> HALO_ROOT=<halo> \\
        python -B modal_launch/brier_preflight.py --rows <rows.jsonl> [--expect-sha <sha256>]

On the items (``brier_rows``):

- ``items``: every item whole: R == arity rows, rotation r's ``perm`` the cyclic ``(s + r) % K``, its labels the
  first K letters, its gold letter the gold option's slot, ``y`` one-hot on the gold option, ``clear`` iff the gold is
  not ``unclear``;
- ``judge_position`` (the lead's check on top of the SFT path's): each rotation's prompt is one system and one user
  turn; the user turn's options block lists exactly the rotation's options under its letters, in order, and ends
  ``Answer with exactly one of: A, B, ...`` with exactly those letters; rendered as the scorer renders it (the served
  template, generation prompt, thinking off) it ends at the assistant header with the empty think block, so its last
  token is the one answer position; the same prompt with its gold letter answered renders those ids, then the gold
  letter's own token. Each legal letter is a bare single token (``witness_modal.letter_token_ids``' convention), so
  the row's legal-letter set is exactly its K letter ids;
- ``r5bank_guard`` / ``train_fence`` / ``r4bank_guard``: 0 conflicts on every rotation row as trained.

On the retention rows (DOSE3's file, unchanged), lane-pareto's ``recipe/train_preflight`` pieces that fit them:
``message_shape`` and ``r5bank_guard`` (with the FRESH-BLOCK fence); then every row through the fit's own retention
path (``twin_train.retention_row``: Halo's ``tokenize_training_conversation`` and completion mask under the SFT
template), each with at least one trained token.

Prints one line ``PREFLIGHT <json>`` last (counts and token totals only, no row text) and exits 0 iff ``ok``.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
WORK = HERE.parent
for _p in (HERE, WORK / "recipe", WORK / "halo_env", WORK / "worlds", WORK / "bridge"):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

import brier_rows as br  # noqa: E402

GEN_TAIL = "<|im_start|>assistant\n<think>\n\n</think>\n\n"  # the served template's generation prompt, thinking off
SERVED_REL = "jinja-templates/qwen3/qwen3.8-reasoning-effort.jinja"  # bake_train's served_template, under HALO_ROOT
SFT_REL = "templates/qwen3.8-sft-thinking-off.jinja"  # bake_train's sft_template, under modal_launch
MARKER = "<|im_start|>assistant\n"


def letter_ids(tok, letters) -> dict[str, int]:
    """witness_modal.letter_token_ids' convention (a bare single-token id that decodes to the label), supporting
    letters A..Z as well as fixed Jev labels ('yes', 'no', '0'..'9')."""
    out = {}
    for letter in letters:
        i = tok.convert_tokens_to_ids(letter)
        if not isinstance(i, int) or i == tok.unk_token_id or tok.decode([i]) != letter:
            raise ValueError(f"letter {letter!r} has no bare single-token id (got {i!r})")
        out[letter] = i
    return out


def item_problems(items: list[dict], *, allow_fixed_labels: bool = False) -> list[str]:
    out = []
    for it in items:
        k, opts, rows = it["arity"], it["options"], it["rows"]
        fixed = allow_fixed_labels and len(rows) == 1
        if fixed:
            if len(opts) != k or k < 2 or rows[0]["rotation"] != 0 or rows[0]["perm"] != list(range(k)):
                out.append(f"{it['id']}: invalid fixed-label item arity={k} opts={len(opts)} rows={len(rows)}")
                continue
            y = it["y"]
            if len(y) != k or any(v < 0 for v in y) or abs(sum(y) - 1.0) > 1e-5:
                out.append(f"{it['id']}: fixed-label target {y} is not a probability distribution")
            if rows[0]["labels"] != list(opts):
                out.append(f"{rows[0]['id']}: fixed-label labels {rows[0]['labels']} != options {opts}")
            continue
        if len(opts) != k or len(rows) != k or sorted(r["rotation"] for r in rows) != list(range(k)):
            out.append(f"{it['id']}: arity {k}, {len(opts)} options, rotations {[r['rotation'] for r in rows]}")
            continue
        if allow_fixed_labels and it.get("primitive") == "pick:allowNone":
            if it["y"] != [1.0 if o == it["gold"] else 0.0 for o in opts] or it["gold"] not in opts:
                out.append(f"{it['id']}: pick target {it['y']} mismatch for gold {it['gold']!r}")
        elif it["y"] != [1.0 if o == it["gold"] else 0.0 for o in opts] or it["clear"] == (it["gold"] == br.UNCLEAR) or \
                it["unclear"] != (it["gold"] == br.UNCLEAR):
            out.append(f"{it['id']}: target {it['y']} / clear {it['clear']} for gold {it['gold']!r}")
        for r in rows:
            perm = [(s + r["rotation"]) % k for s in range(k)]
            if r["perm"] != perm or r["labels"] != list(br.LETTERS[:k]) or \
                    r["gold_letter"] != br.LETTERS[perm.index(opts.index(it["gold"]))]:
                out.append(f"{r['id']}: perm {r['perm']} / labels {r['labels']} / gold letter {r['gold_letter']}")
    return out


def options_block_problems(it: dict, r: dict) -> list[str]:
    """The user turn lists exactly the rotation's options under its letters, in order, and asks for those letters."""
    user = r["prompt"][1]["content"]
    labels = r["labels"]
    if not user.endswith(f"{br.ANSWER_HEAD}{', '.join(labels)}."):
        return [f"{r['id']}: the request does not end with its {len(labels)} letters"]
    shown = [it["options"][p] for p in r["perm"]]
    try:
        _, _, crit = br.parse_request(user, shown)
    except ValueError as e:
        return [f"{r['id']}: options block: {e}"]
    if list(crit) != shown:
        return [f"{r['id']}: options block lists {list(crit)}, not {shown}"]
    extra = br.LETTERS[len(labels)] if len(labels) < len(br.LETTERS) else None
    if extra and f"\n{extra}. " in user[user.rfind("\nOptions:\n"):]:
        return [f"{r['id']}: a letter past {labels[-1]} in the options block"]
    return []


def judge_position_problems(items: list[dict], tok, served: str, ids: dict[str, int], *, allow_fixed_labels: bool = False) -> tuple[list[str], list[int]]:
    import calib_tok as ct

    out, lengths = [], []
    for it in items:
        for r in it["rows"]:
            p = r["prompt"]
            if [m["role"] for m in p] != ["system", "user"]:
                out.append(f"{r['id']}: turns {[m['role'] for m in p]}")
                continue
            user = p[1]["content"]
            if allow_fixed_labels and "\nOptions:\n" not in user:
                if not user.endswith(f"{br.ANSWER_HEAD}{', '.join(r['labels'])}."):
                    out.append(f"{r['id']}: fixed-label request does not end with its labels {r['labels']}")
            else:
                out += options_block_problems(it, r)
            a = ct.render_ids(tok, served, p, generation_prompt=True, thinking_off=True)
            text = tok.decode(a)
            if not text.endswith(GEN_TAIL) or text.count("<|im_start|>") != 3:
                out.append(f"{r['id']}: the rendered prompt does not end at the one answer position")
            check_labs = r["labels"] if (allow_fixed_labels and r.get("gold_letter") is None) else [r["gold_letter"]]
            for lab in check_labs:
                b = ct.render_ids(tok, served, p + [{"role": "assistant", "content": lab}], thinking_off=True)
                if b[:len(a)] != a or len(b) <= len(a) or b[len(a)] != ids[lab]:
                    out.append(f"{r['id']}: answering {lab} does not put its token at the answer position")
            if sorted(ids[x] for x in r["labels"]) != sorted(set(ids[x] for x in r["labels"])):
                out.append(f"{r['id']}: two letters share a token")
            lengths.append(len(a))
    return out, lengths


def guard_rows(items: list[dict]) -> list[dict]:
    rows = []
    for it in items:
        for r in it["rows"]:
            msgs = [dict(m, thinking=None, tool_calls=None, tool_call_id=None) for m in r["prompt"]]
            msgs.append({"role": "assistant", "content": r["gold_letter"], "thinking": None, "tool_calls": None,
                         "tool_call_id": None})
            rows.append({"id": r["id"], "family_id": it["family_id"], "seed": it["seed"], "messages": msgs})
    return rows


def retention_problems(ret: list[dict], tok, sft: str, path: Path) -> tuple[list[str], dict]:
    import train_preflight as tp
    import twin_train as tt
    from halo.data.turn_markers import resolve_eos_token_ids

    dose3 = br.jsonl(br.pinned(br.RETENTION))
    out = [] if ret == dose3 and [list(r) for r in ret] == [list(r) for r in dose3] else \
        [f"the retention rows are not DOSE3's file {br.RETENTION['sha256'][:12]} row for row"]
    out += [f"message_shape: {x}" for x in tp.message_shape_problems(ret)]
    out += [f"r5bank_guard: {x}" for x in tp.r5bank_problems(ret, path)]
    import copy

    tsft = copy.deepcopy(tok)
    tsft.chat_template = sft
    eos = resolve_eos_token_ids(tsft)
    total, labelled = 0, 0
    for r in ret:
        try:
            ids, labels = tt.retention_row(tsft, r, eos, MARKER, sft)
        except Exception as e:  # noqa: BLE001 - every row's failure is reported
            out.append(f"retention_row {r.get('id')}: {type(e).__name__}: {str(e)[:120]}")
            continue
        total += len(ids)
        labelled += sum(x != -100 for x in labels)
    return out, {"tokens": total, "labelled": labelled, "eos_token_ids": sorted(eos)}


def run(rows_path: Path, expect_sha: str | None = None) -> dict:
    import calib_tok as ct

    raw = Path(rows_path).read_bytes()
    rec: dict = {"rows_sha256": hashlib.sha256(raw).hexdigest(), "problems": {}, "counts": {}}

    def add(stage, items):
        rec["counts"][stage] = len(items)
        if items:
            rec["problems"][stage] = list(items)[:20] + ([f"... {len(items) - 20} more"] if len(items) > 20 else [])

    if expect_sha and rec["rows_sha256"] != expect_sha:
        add("rows_sha256", [f"the rows file is {rec['rows_sha256']}, not {expect_sha}"])
    items, ret = br.read_rows(raw)
    rec.update(items=len(items), rotation_rows=sum(len(it["rows"]) for it in items), retention_rows=len(ret),
               clear=sum(it["clear"] for it in items))
    add("items", item_problems(items))
    halo = Path(os.environ.get("HALO_ROOT") or WORK.parent / "halo")
    if str(halo) not in sys.path:
        sys.path.insert(0, str(halo))
    tok = ct.load_tokenizer()
    served = (halo / SERVED_REL).read_text()
    sft = (HERE / SFT_REL).read_text()
    rec["templates"] = {"served_sha256": hashlib.sha256(served.encode()).hexdigest(),
                        "sft_sha256": hashlib.sha256(sft.encode()).hexdigest()}
    ids = letter_ids(tok, br.LETTERS[:max(it["arity"] for it in items)])
    rec["letter_ids"] = ids
    probs, lengths = judge_position_problems(items, tok, served, ids)
    add("judge_position", probs)
    rec["prompt_tokens"] = {"total": sum(lengths), "min": min(lengths), "max": max(lengths)}
    g = br.Guards()
    found = g.conflicts(guard_rows(items), str(rows_path))
    for k, v in found.items():
        add(k, v)
    rp, rt = retention_problems(ret, tok, sft, Path(rows_path))
    add("retention", rp)
    rec["retention_tokens"] = rt
    rec["ok"] = not rec["problems"]
    return rec


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--rows", required=True)
    ap.add_argument("--expect-sha")
    a = ap.parse_args(argv)
    rec = run(Path(a.rows), a.expect_sha)
    print("PREFLIGHT " + json.dumps(rec, sort_keys=True))
    return 0 if rec["ok"] else 1


if __name__ == "__main__":
    sys.exit(main())
