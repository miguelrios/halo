"""SPAN-PANEL (2026-12-05, after review 2040a): the fixed eval panel bake_r4_sft scores every K updates. N held-out
rows of a gated dose, each with its token ids, the positions Halo's completion-only collator trains, and the positions
that touch the text the gate edit inserted (the edited span).

Held-out rows: the gated selection's targets the dose did not put in its training file, in the dose's own script order
(recipe/r4dose.py script_order at the dose's seed: family round-robin by priority), first N. A selection holds one
target per prompt, so no panel prompt is a trained prompt. Each row is built from its target as r4dose builds a script
row, and that conversion must give the dose's own rows back, byte for byte, for every target the dose kept.

The edited span is the diff between the gated reply and its original, as the dose build has it: recipe/gate_edit.py's
sidecar-exact inverse (unedit) gives each site's span in the edited script and the read it wraps; the inserted text is
the site minus that read (the opening parenthesis, the confidence condition and fallback, the closing parenthesis), as
review 2040a counted it. Removing it must give back the original script and reply whose sha256s the target's ``gate``
records (``script_sha256_before``, ``reply_sha256_before``); a row where it does not is refused.

Token positions come from Halo's own data path on CPU (recipe/verify/halo_text.py: the yaml's tokenizer and chat
template, the per-row tokenize and the completion-only collator). A token is in the span when its bytes overlap an
inserted byte of the reply (a token crossing a span boundary counts once). Refused unless the reply occurs once in the
tokenized text, the byte-level decode is the tokenizer's own decode, every labeled position's label is its token id and
every span token is labeled.

``share`` (SFT-DOSE3, lead 12-05): the dose's edit-token share, the same span tokens counted over every script row the
dose trains, divided by all trained tokens; for the packed train split (Halo's seeded split of the built file, as it
trains) and for the whole file. The trained totals must equal the dose record's own ``measured`` counts. It exits 1
under EDIT_FLOOR on the train split and writes nothing.

    HALO_ROOT=<halo> HALO_NODE=<node> python3 recipe/span_panel.py panel --dose DOSE/r4dose.json \
        --rows DOSE/messages.jsonl --targets GATE_SELECT_DIR --n 8 --out PANEL.json [--config ...r4_sft.yaml]
    HALO_ROOT=<halo> HALO_NODE=<node> python3 recipe/span_panel.py share --dose DOSE/r4dose.json \
        --rows DOSE/messages.jsonl --targets GATE_SELECT_DIR --out DOSE/edit-share.json [--config ...r4_sft.yaml]
"""

from __future__ import annotations

import argparse
import hashlib
import json
import sys
from pathlib import Path

RECIPE = Path(__file__).resolve().parent
sys.path[:0] = [str(RECIPE), str(RECIPE / "verify")]
import gate_edit as ge  # noqa: E402
import judge_rows as jr  # noqa: E402
import r4dose  # noqa: E402
import token_mix as tm  # noqa: E402

EDIT_FLOOR = 0.01  # = modal_launch/bake_train.py EDIT_SHARE_FLOOR (lead 12-05; GATE's dose was 0.54%)
KIND, VERSION = "span-panel", 1  # = modal_launch/panel_eval.py PANEL_KIND, PANEL_VERSION
RULE = ("the gated selection's targets not in the dose's training file, in the dose's script order at its seed, first "
        "n; span = tokens overlapping the text the gate edit inserted (site minus its read)")


class PanelRefused(ValueError):
    pass


def sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def row_of(t: dict, source: str) -> dict:
    """The script row r4dose.targets_input makes of target ``t``."""
    return {"id": f"bmin/{t['prompt_id']}#{t['subseed']}", "source": source, "tools": "null",
            "messages": [jr.message(m["role"], m["content"]) for m in t["messages"]] + [jr.message("assistant", t["reply"])]}


def inserted_ranges(t: dict) -> tuple[list[list[int]], int]:
    """(``[[start, end], ...]`` character ranges of the reply that the gate edit inserted, sites), from the inverse
    editor's sidecar; PanelRefused unless removing them gives the original script and reply the target records."""
    reply = t["reply"]
    script = ge.script_of(reply)
    u = ge.unedit({"s": script})["s"]
    if not u["isolable"] or not u["sites"]:
        raise PanelRefused(f"{t['prompt_id']}: the edit is not isolable ({u['why']}, {u['sites']} sites)")
    ranges = []
    for site in sorted(u["sidecar"], key=lambda x: x["start"]):
        st, en, read = site["start"], site["end"], site["read"]
        text = script[st:en]
        if not (text.startswith("(") and text.endswith(read + ")")):
            raise PanelRefused(f"{t['prompt_id']}: site {text[:80]!r} is not (<condition> ? ... : <read>)")
        ranges += [[st, en - 1 - len(read)], [en - 1, en]]
    off = _remove(script, ranges)
    gate = t.get("gate") or {}
    if off != u["off"] or sha256_bytes(off.encode()) != gate.get("script_sha256_before"):
        raise PanelRefused(f"{t['prompt_id']}: the script minus the inserted text is not the original script")
    core = script.strip("\n")
    if reply.count(core) != 1:
        raise PanelRefused(f"{t['prompt_id']}: the script occurs {reply.count(core)} times in the reply")
    shift = reply.index(core) - (len(script) - len(script.lstrip("\n")))
    out = [[a + shift, b + shift] for a, b in ranges]
    if sha256_bytes(_remove(reply, out).encode()) != gate.get("reply_sha256_before"):
        raise PanelRefused(f"{t['prompt_id']}: the reply minus the inserted text is not the original reply")
    return out, u["sites"]


def _remove(text: str, ranges: list[list[int]]) -> str:
    out, at = [], 0
    for a, b in sorted(ranges):
        out.append(text[at:a])
        at = b
    return "".join(out) + text[at:]


def byte_decoder() -> dict[str, int]:
    """GPT-2's byte-level alphabet, inverted: printable bytes stand for themselves, the rest for 256 + n."""
    keep = [*range(ord("!"), ord("~") + 1), *range(ord("\u00a1"), ord("\u00ac") + 1), *range(ord("\u00ae"), ord("\u00ff") + 1)]
    chars, n = {b: b for b in keep}, 0
    for b in range(256):
        if b not in chars:
            chars[b] = 256 + n
            n += 1
    return {chr(c): b for b, c in chars.items()}


def token_bytes(tokenizer, ids: list[int]) -> list[bytes]:
    """Each token's bytes under a byte-level BPE vocabulary (an added token is its content)."""
    dec = byte_decoder()
    added = {i: t.content for i, t in tokenizer.added_tokens_decoder.items()}
    out = []
    for i, tok in zip(ids, tokenizer.convert_ids_to_tokens(ids)):
        if i in added:
            out.append(added[i].encode())
        elif all(c in dec for c in tok):
            out.append(bytes(dec[c] for c in tok))
        else:
            raise PanelRefused(f"token {i} {tok!r} is not byte-level")
    return out


def span_positions(halo, row: dict, reply: str, ranges: list[list[int]]) -> dict:
    """The row's ``input_ids``, ``labeled`` and ``span`` positions through Halo's data path."""
    tok = halo.tokenize_row(row)
    if not halo.kept(tok):
        raise PanelRefused(f"{row['id']}: over max_length")
    ids = list(tok["input_ids"])
    labels = halo.collator([{"input_ids": ids, "seq_lengths": [len(ids)]}])["labels"].reshape(-1).tolist()
    labeled = [i for i, x in enumerate(labels) if x != -100]
    if any(labels[i] != ids[i] for i in labeled) or not labeled or labeled[0] < 1:
        raise PanelRefused(f"{row['id']}: the collator's labels are not the token ids at the labeled positions")
    parts = token_bytes(halo.tokenizer, ids)
    text = b"".join(parts)
    if text.decode("utf-8") != halo.tokenizer.decode(ids, skip_special_tokens=False, clean_up_tokenization_spaces=False):
        raise PanelRefused(f"{row['id']}: the byte-level decode is not the tokenizer's decode")
    rb = reply.encode()
    if text.count(rb) != 1:
        raise PanelRefused(f"{row['id']}: the reply occurs {text.count(rb)} times in the tokenized text")
    base = text.index(rb)
    spans = [(base + len(reply[:a].encode()), base + len(reply[:b].encode())) for a, b in ranges]
    span, covered, at = [], set(), 0
    for i, p in enumerate(parts):
        lo, hi = at, at + len(p)
        at = hi
        hit = [(a, b) for a, b in spans if lo < b and a < hi]
        if hit:
            span.append(i)
            covered.update(x for a, b in hit for x in range(max(a, lo), min(b, hi)))
    if covered != {x for a, b in spans for x in range(a, b)}:
        raise PanelRefused(f"{row['id']}: the span tokens do not cover every inserted byte")
    if not set(span) <= set(labeled):
        raise PanelRefused(f"{row['id']}: {len(set(span) - set(labeled))} span tokens are masked (not trained)")
    return {"input_ids": ids, "labeled": labeled, "span": span}


def _inputs(dose_path: Path, rows_path: Path, targets_dir: Path, config: Path):
    """(dose bytes, dose, rows bytes, {row id: training row}, targets, {row id: target}), refused unless they belong
    together and the dose's kept script rows are its targets' rows byte for byte."""
    dose_bytes = Path(dose_path).read_bytes()
    dose = json.loads(dose_bytes)
    rows_bytes = Path(rows_path).read_bytes()
    if sha256_bytes(rows_bytes) != (dose.get("built") or {}).get("sha256"):
        raise PanelRefused("--rows is not the dose's built file")
    sel_bytes = (Path(targets_dir) / "selection.json").read_bytes()
    body = (Path(targets_dir) / "targets.jsonl").read_bytes()
    facts = dose.get("targets") or {}
    if (sha256_bytes(sel_bytes), sha256_bytes(body)) != (facts.get("selection_sha256"), facts.get("targets_sha256")):
        raise PanelRefused("--targets is not the selection the dose was built from")
    if facts.get("source") != r4dose.GATED_SOURCE:
        raise PanelRefused(f"the dose's source is {facts.get('source')!r}: the edited span needs a gated dose")
    if sha256_bytes(Path(config).read_bytes()) != dose.get("config_sha256"):
        raise PanelRefused(f"{Path(config).name} is not the yaml the dose was measured with")
    trained = {r["id"]: r for r in tm.rows_of(rows_bytes)}
    targets = tm.rows_of(body)
    by_id = {row_of(t, facts["source"])["id"]: t for t in targets}
    kept = (dose.get("scripts_kept") or {}).get("ids") or []
    for i in kept:
        if i not in by_id or i not in trained or jr.dumps([row_of(by_id[i], facts["source"])]) != jr.dumps([trained[i]]):
            raise PanelRefused(f"{i}: the target's row is not the dose's row, byte for byte")
    return dose_bytes, dose, rows_bytes, trained, targets, by_id


def edit_share(halo, dose_path: Path, rows_path: Path, targets_dir: Path, config: Path) -> dict:
    """The dose's edit-token share (module doc); PanelRefused when the trained totals are not the dose's measured ones
    or a kept script's edit can't be mapped."""
    dose_bytes, dose, rows_bytes, trained, _, by_id = _inputs(dose_path, rows_path, targets_dir, config)
    kept = dose["scripts_kept"]["ids"]
    split = halo.load([rows_path])
    train_ids = {r["id"] for r in split["train"]}
    if train_ids | {r["id"] for r in split["test"]} != set(trained):
        raise PanelRefused("Halo's split is not the rows file's rows")
    per_row, n = {}, {"whole_file": 0, "train_packed": 0}
    for rid, row in trained.items():
        tok = halo.tokenize_row(row)
        k = halo.trained(tok["input_ids"]) if halo.kept(tok) else 0
        n["whole_file"] += k
        n["train_packed"] += k if rid in train_ids else 0
    span = {"whole_file": 0, "train_packed": 0}
    for rid in kept:
        t = by_id[rid]
        ranges, sites = inserted_ranges(t)
        pos = span_positions(halo, trained[rid], t["reply"], ranges)
        per_row[rid] = {"sites": sites, "span": len(pos["span"]), "trained": len(pos["labeled"]),
                        "split": "train" if rid in train_ids else "test"}
        span["whole_file"] += len(pos["span"])
        span["train_packed"] += len(pos["span"]) if rid in train_ids else 0
    m = dose.get("measured") or {}
    want = {key: sum(g["trained"] for g in (m.get(key) or {}).values()) for key in ("whole_file", "train_packed")}
    if want != n:
        raise PanelRefused(f"trained tokens {n} are not the dose record's measured {want}")
    share = {key: span[key] / n[key] for key in n}
    return {"kind": "edit-share", "version": 1, "floor": EDIT_FLOOR, "dose_sha256": sha256_bytes(dose_bytes),
            "rows_sha256": sha256_bytes(rows_bytes), "config_sha256": dose["config_sha256"],
            "gate": {"t": ge.T, "version": ge.VERSION, "unedit_sha256": ge.UNEDIT_SHA256},
            "rule": "tokens overlapping the text the gate edit inserted (site minus its read), over all trained tokens",
            "scripts": len(kept), "span": span, "trained": n, "share": share, "per_row": per_row,
            "cpu_differences": halo.cpu_differences}


def build(halo, dose_path: Path, rows_path: Path, targets_dir: Path, n: int, config: Path, trained_n: int = 0,
          at_most: bool = False) -> dict:
    """The panel: ``n`` held-out rows (group ``held_out``: a target the training file lacks, or a row of Halo's seeded
    test split of it, which trains nothing), then ``trained_n`` rows the dose trains (group ``trained``), each in the
    dose's script order. ``at_most``: fewer held-out rows than ``n`` is not a refusal (a dose that keeps every target
    leaves only its test-split rows held out)."""
    dose_bytes, dose, rows_bytes, trained, targets, by_id = _inputs(dose_path, rows_path, targets_dir, config)
    facts = dose["targets"]
    rows = [row_of(t, facts["source"]) for t in targets]
    order = r4dose.script_order(rows, dose["seed"], {r["id"]: by_id[r["id"]]["family_id"] for r in rows})
    test_ids = {r["id"] for r in halo.load([rows_path])["test"]}
    held = [r for r in order if r["id"] not in trained or r["id"] in test_ids]
    in_train = [r for r in order if r["id"] in trained and r["id"] not in test_ids]
    if (len(held) < n and not at_most) or len(in_train) < trained_n or not (held[:n] or in_train[:trained_n]):
        raise PanelRefused(f"{len(held)} held-out and {len(in_train)} trained rows; {n} and {trained_n} asked")
    out = []
    for group, r in [("held_out", r) for r in held[:n]] + [("trained", r) for r in in_train[:trained_n]]:
        t = by_id[r["id"]]
        ranges, sites = inserted_ranges(t)
        pos = span_positions(halo, r, t["reply"], ranges)
        out.append({"id": r["id"], "group": group, "family_id": t["family_id"], "sites": sites, "ranges": ranges,
                    "reply_sha256": t["reply_sha256"], "reply_sha256_before": t["gate"]["reply_sha256_before"],
                    "row_sha256": sha256_bytes(jr.dumps([r])), **pos})
    return {"kind": KIND, "version": VERSION, "rule": RULE, "n": n,
            "dose_sha256": sha256_bytes(dose_bytes), "rows_sha256": sha256_bytes(rows_bytes),
            "selection_sha256": facts["selection_sha256"], "targets_sha256": facts["targets_sha256"],
            "config": Path(config).name, "config_sha256": dose["config_sha256"],
            "model": f"{halo.model_args.model_name_or_path}@{halo.model_args.model_revision}",
            "gate": {"t": ge.T, "version": ge.VERSION, "unedit_sha256": ge.UNEDIT_SHA256},
            "ids": [r["id"] for r in out], "held_out": len(held),
            "test_split_ids": sorted(r["id"] for r in out if r["id"] in test_ids),
            "tokens": {"labeled": sum(len(r["labeled"]) for r in out), "span": sum(len(r["span"]) for r in out)},
            "cpu_differences": halo.cpu_differences, "rows": out}


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    sub = ap.add_subparsers(dest="cmd", required=True)
    for name in ("panel", "share"):
        p = sub.add_parser(name)
        p.add_argument("--dose", type=Path, required=True)
        p.add_argument("--rows", type=Path, required=True)
        p.add_argument("--targets", type=Path, required=True)
        p.add_argument("--out", type=Path, required=True)
        p.add_argument("--config", type=Path, default=r4dose.CONFIG)
        if name == "panel":
            p.add_argument("--n", type=int, required=True, help="held-out rows")
            p.add_argument("--trained", type=int, default=0, help="rows the dose trains, scored beside them")
            p.add_argument("--at-most", action="store_true", help="fewer held-out rows than --n is not a refusal")
    a = ap.parse_args(argv)
    from halo_text import HaloText

    halo = HaloText(a.config)
    try:
        if halo.problems:
            raise PanelRefused("; ".join(halo.problems))
        ds = halo.load([a.rows])
        halo.prepare(ds)  # the collator the labels go through
        if a.cmd == "share":
            rec = edit_share(halo, a.dose, a.rows, a.targets, a.config)
            if rec["share"]["train_packed"] < EDIT_FLOOR:
                raise PanelRefused(f"edit-token share {rec['share']['train_packed']} is under {EDIT_FLOOR}")
            a.out.write_text(json.dumps(rec, indent=1) + "\n")
            print(json.dumps({k: rec[k] for k in ("scripts", "span", "trained", "share", "dose_sha256")}))
            return 0
        panel = build(halo, a.dose, a.rows, a.targets, a.n, a.config, a.trained, a.at_most)
    except PanelRefused as e:
        print(json.dumps({"refused": str(e)}))
        return 1
    a.out.parent.mkdir(parents=True, exist_ok=True)
    a.out.write_text(json.dumps(panel, separators=(",", ":")) + "\n")
    print(json.dumps({k: panel[k] for k in ("n", "ids", "held_out", "tokens", "dose_sha256")}))
    return 0


if __name__ == "__main__":
    sys.exit(main())
