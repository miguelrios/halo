"""Independent CPU recount of the four BFCL b1 sets. Exit 0 MATCH, 3 mismatch, 2 refusal.

Only immutable Git blobs feed scoring. External pins for the four output trees, sums
and reader aggregate must be supplied by the operator. No launcher or reader is run.
"""

from __future__ import annotations

import argparse
import ast
from collections import Counter
from dataclasses import dataclass
from fractions import Fraction
from functools import lru_cache
import hashlib
import importlib.util
import json
import math
import os
from pathlib import Path
import re
import subprocess
import sys

import numpy as np

HERE = Path(__file__).resolve().parent
CFG = "results/headroom/headline-bfcl"
LAUNCH = "70469d4bfcfd7079bd30afb58d760e430c9e8810"
SHIP_SHA = "2e48750aba66c7926928f3206428e8bf347110a789a3312f846d351d2053a9f7"
GO_SHA = "8f052a67f83c31f6568d6ccf2f6591f15bea1c87c2416472aad5268819f2bbdc"
CLAIM_SHA = "c90e7939f0751c32aef201657db578c2b944acf83716d3aef66fca5d37b88695"
TOKEN_SHA = "0997f410c57a1f4e53b09e4be8f4a172d90edd9564368fb0847030937229b9f3"
PAIR_SHA = "5dac6ba8bc9557f25975221d863dfeead9233ee5d90f1d239a3ddc5148e1b627"
ITEM_SHA = "d1d209186cb725bbd761eda80603130d62bad524a787272aac93fc6889908037"
SCORER_SHA = "987b650e156ea5ee207ed82d5dbfd62b0d862782abe17d74b7fcb03a6ef15b40"
MUTATOR_SHA = "b18810ce3b215940acc974703a96c01a6b208fc5605dfccae32a6ec9ad064ccd"
RULE_SHA = {
    "read-config-addendum-1.json": "adc5e135c2f8b20a47709002736a993ff7a8a6fc603a5b8ed8b7e7ccdc30737a",
    "read-config-addendum-2.json": "7103219d19ea303a7b57fa4fd03830ee5efee1d81eaca7f1bf3e5166187f50f1",
    "read-config-addendum-2b.json": "90191285af013d0b23d2461e26e29db54f0d05baad54afd4bf44c3fce60df3b0",
    "read-config-addendum-2c.json": "ab4ebdddaefe6868578114ec21d20b4d66a3ba8edd3e39ac2c678adff04b6cc3",
    "read-config-addendum-2d.json": "00e8ee4ca2fe7e2f6a9baa85c03c0393d99e527c644865782e1d0e6695fc173a",
    "read-config-addendum-2e.json": "cc0d9d8ec95e78ade870cebae56b2094fe687f3bf4966ea9578bc1dbd33e3ed2",
    "read-config-addendum-2f.json": "d229f3c3eb93494efb7cade4ba45b685f1608a4a18e762eaf1d48425c426eb11",
    "read-config-addendum-2g.json": "483a3f8100617e40ddb45f3e1028bf46d3f0cbbe31706f99d9f5643d2291ea2e",
    "read-config-addendum-2h.json": "b89c7ec0da9e5429b590f6a9b9aa33e6ba2df8b8e9a87451b7d74d2fcbb38c47",
    "read-config.json": "79ab161de29f810b5276a12bb2346502ebf5dd997ed0a95a1b4518b1bb436553",
}
AMEND_SHA = {
    "amendment-1905a.json": "46645bd3841128453cb40c3e58486c44f53149e57d6d6e81419a0e6a7750f698",
    "amendment-1925a.json": "7ba4cc0445c7ced151b249eef18e61e8e3c6878788505e86cc937167e10cdce8",
    "amendment-2050a.json": "29652063c3ddbdbe2c050fa12662f7d0daad0964cc8794adbf3dc690c18a5cba",
}
QWEN = "Qwen/Qwen3.8-27B"
Y_MODEL = "deepseek-ai/DeepSeek-V4.1-Flash-1017"
WEIGHTS = {
    "stock": QWEN + "@37561816e66b5b9153b1b64c10968c18c1e6f4a0",
    "cw": "bake/20261203-025104-rung4-dose-Qwen3.8-27B/merged-sft-s18@sha256:697d2e41a9cb088f07fa1f90e6f70de5d5c8440ee8d1a0ef796bb947addff759",
    "ba4": "bake/20261206-090752-brier-anchor-4-Qwen3.8-27B/merged@sha256:ab529299b98964d38506d97e9acd1ca0d4cdf39c38678c1daee0658dd71ed99b",
    "y": Y_MODEL,
}
ARMS = tuple(WEIGHTS)
CONTRASTS = ("cw-y", "ba4-y", "y-stock", "stock-y", "cw-stock", "ba4-stock")
METRICS = ("act", "hold", "decision")
PCTS = (2.5, 5, 50, 95, 97.5)
B, SEED = 100_000, 1825
DECODING = {"temperature": 0.01, "top_p": 1.0, "max_tokens": 4096}
STATES = ("SCORED", "MODEL_END", "INFRA", "INFRA_END", "DISAGREE", "UNOBSERVABLE")
PKG = HERE / "vendor/asking-earns-nothing-7f20cf1/pairs_package"


class Refused(ValueError):
    pass


def need(ok, reason):
    if not ok:
        raise Refused(reason)


def sha(data):
    return hashlib.sha256(data).hexdigest()


def checked(data, expected, label):
    need(sha(data) == expected, f"{label}: SHA-256 mismatch")
    return data


def _unique(items):
    result = {}
    for k, v in items:
        need(k not in result, "duplicate JSON key: " + k)
        result[k] = v
    return result


def parse(data):
    def reject_constant(value):
        raise Refused("nonfinite JSON: " + value)

    obj = json.loads(data, object_pairs_hook=_unique, parse_constant=reject_constant)
    need(isinstance(obj, dict), "expected a JSON object")
    return obj


def git(repo, *args):
    p = subprocess.run(["git", "-C", str(repo), *args], capture_output=True)
    need(p.returncode == 0, "Git refused " + args[0] + ": " + p.stderr.decode(errors="replace")[:180])
    return p.stdout


def oid(repo, name):
    return git(repo, "rev-parse", "--verify", name).decode().strip()


def as_ancestor(repo, before, after):
    git(repo, "merge-base", "--is-ancestor", before, after)


def arguments(argv):
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--repo", type=Path, required=True)
    p.add_argument("--snapshot", required=True)
    p.add_argument("--arm", action="append", required=True, metavar="ARM=COMMIT:TREE:SUMS_SHA256")
    p.add_argument("--read-json", required=True, type=Path)
    p.add_argument("--read-sha256", required=True)
    return p.parse_args(argv)


def arm_pins(args):
    pins = {}
    for label in args.arm:
        m = re.fullmatch(r"(cw|stock|ba4|y)=([a-f0-9]{40}):([a-f0-9]{40}):([a-f0-9]{64})", label)
        need(m and m[1] not in pins, "invalid or repeated --arm pin")
        pins[m[1]] = m.group(2, 3, 4)
    need(set(pins) == set(ARMS), "need four distinct arm pins")
    need(bool(re.fullmatch(r"[a-f0-9]{40}", args.snapshot)), "need full snapshot commit")
    return pins


def launch_inputs(repo, snapshot):
    def get(name):
        return git(repo, "show", f"{LAUNCH}:{CFG}/{name}")

    as_ancestor(repo, LAUNCH, snapshot)
    receipt_name = CFG + "/ship-receipt.json"
    ship_raw = checked(get("ship-receipt.json"), SHIP_SHA, "ship receipt")
    need(parse(ship_raw).get("weights") == WEIGHTS["cw"], "ship decision does not select CW")
    for name, data in [
        ("ship-receipt.json", ship_raw),
        ("bench-go.json", checked(get("bench-go.json"), GO_SHA, "bench GO")),
    ]:
        need(
            git(repo, "show", f"{snapshot}:{CFG}/{name}") == data
            and (repo / CFG / name).read_bytes() == data,
            name + " changed since launch",
        )
    adds = git(repo, "log", "--diff-filter=A", "--format=%H", snapshot, "--", receipt_name).decode().split()
    need(bool(adds), "ship receipt has no adding commit")
    as_ancestor(repo, adds[-1], LAUNCH)
    for name, digest in (RULE_SHA | AMEND_SHA | {"launch.claim.json": CLAIM_SHA}).items():
        checked(get(name), digest, name)
    names = git(repo, "ls-tree", "--name-only", f"{LAUNCH}:{CFG}").decode().splitlines()
    need({n for n in names if re.fullmatch(r"amendment-.*\.json", n)} == set(AMEND_SHA), "amendment set")
    go = parse(get("bench-go.json"))
    need(
        (go["by"], go["reader"], go["iface_round"]) == ("team-coordinator", "headline-reader", "r3")
        and set(go["iface_receipts"]) == set(ARMS),
        "bench GO roles or coverage",
    )
    lines = parse(get("launch.claim.json"))["launches"]
    for arm, ref in go["iface_receipts"].items():
        path = f"{CFG}/runs/{arm}-iface-r3/entry/iface.json"
        need(ref["path"] == path, arm + " r3 path")
        rec = parse(checked(git(repo, "show", f"{LAUNCH}:{path}"), ref["sha256"], arm + " r3"))
        need(rec["arm"] == arm and rec["iface_round"] == "r3" and rec["pass"] is True, arm + " r3 identity")
        registered = [x for x in lines if x.get("arm") == arm and x.get("phase") == "bench"]
        need(registered and Path(registered[-1]["out"]).name == arm + "-bench-b1", arm + " launch claim")
    return go["iface_receipts"], {
        "x": "cw",
        "path": receipt_name,
        "sha256": SHIP_SHA,
        "commit": adds[-1],
        "weights": WEIGHTS["cw"],
    }


@dataclass
class OutputSet:
    repo: Path
    root: str
    blobs: dict
    binding: dict

    def data(self, rel):
        need(rel in self.blobs, self.root + ": missing " + rel)
        return git(self.repo, "cat-file", "blob", self.blobs[rel])

    def json(self, rel):
        return parse(self.data(rel))


def bind_set(repo, snapshot, arm, pin):
    commit, tree, sums_sha = pin
    root = f"{CFG}/runs/{arm}-bench-b1"
    as_ancestor(repo, LAUNCH, commit)
    as_ancestor(repo, commit, snapshot)
    need(oid(repo, f"{commit}:{root}") == oid(repo, f"{snapshot}:{root}") == tree, arm + " tree pin")
    parents = git(repo, "rev-list", "--parents", "-n", "1", commit).decode().split()[1:]
    need(
        len(parents) == 1 and not git(repo, "ls-tree", parents[0], "--", root),
        arm + " commit did not add the set",
    )
    blobs = {}
    for ent in git(repo, "ls-tree", "-rz", tree).split(b"\0"):
        if not ent:
            continue
        hdr, name = ent.split(b"\t", 1)
        mode, typ, obj = hdr.decode().split()
        path = name.decode()
        need(mode in ("100644", "100755") and typ == "blob", arm + " non-file in tree")
        blobs[path] = obj
    d = repo / root
    need(d.resolve() == repo.resolve() / root, arm + " indirect set directory")
    disk = set()
    for f in d.rglob("*"):
        need(not f.is_symlink() and (f.is_dir() or f.is_file()), arm + " indirect or non-regular file")
        if f.is_file():
            disk.add(f.relative_to(d).as_posix())
    need(disk == set(blobs) and "SHA256SUMS" in disk, arm + " output inventory")
    raw = checked(git(repo, "cat-file", "blob", blobs["SHA256SUMS"]), sums_sha, arm + " SHA256SUMS")
    listed = {}
    for line in raw.decode().splitlines():
        m = re.fullmatch(r"([a-f0-9]{64})  \./(.+)", line)
        need(m and m[2] not in listed, arm + " malformed or repeated SHA256SUMS row")
        listed[m[2]] = m[1]
    need(set(listed) == disk - {"SHA256SUMS"}, arm + " SUMS coverage")
    for rel, want in (listed | {"SHA256SUMS": sums_sha}).items():
        f = d / rel
        objhash = hashlib.sha1(f"blob {f.stat().st_size}\0".encode())
        content = hashlib.sha256()
        with f.open("rb") as stream:
            for chunk in iter(lambda: stream.read(1024 * 1024), b""):
                content.update(chunk)
                objhash.update(chunk)
        need(content.hexdigest() == want and objhash.hexdigest() == blobs[rel], arm + " changed " + rel)
    return OutputSet(
        repo, root, blobs, {"path": root, "tree": tree, "files": len(disk), "sha256sums": sums_sha}
    )


@lru_cache(maxsize=1)
def load_decoder():
    from transformers import AutoTokenizer

    path = Path(os.environ.get("TOKENIZER_DIR", "./qwen3.8-27b-tokenizer-37561816")).expanduser()
    checked((path / "tokenizer.json").read_bytes(), TOKEN_SHA, "tokenizer")
    tok = AutoTokenizer.from_pretrained(path, local_files_only=True)

    @lru_cache(maxsize=512)
    def decode(ids):
        return tok.decode(list(ids), skip_special_tokens=False)

    return decode


@lru_cache(maxsize=1)
def public_inputs():
    # Shared syntactic conversion of BFCL entries, declared tools and call payloads.
    sys.path.insert(0, str(HERE.parent / "bfmt"))
    import mt_core

    sp_path = PKG / "score_pairs.py"
    checked(sp_path.read_bytes(), SCORER_SHA, "public parser")
    spec = importlib.util.spec_from_file_location("bfcl_public_call_syntax", sp_path)
    parser = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(parser)
    labels = parse(checked((PKG / "mutator_map.json").read_bytes(), MUTATOR_SHA, "mutator map"))["functions"]
    man = parse(checked((PKG / "pairs.json").read_bytes(), PAIR_SHA, "pair manifest"))

    def changes(name, call):
        if name != "echo":
            return labels.get(name, {}).get("label") == "mutate"
        try:
            expr = ast.parse(call.strip(), mode="eval").body
            return (
                not isinstance(expr, ast.Call)
                or len(expr.args) >= 2
                or any(k.arg == "file_name" for k in expr.keywords)
            )
        except (SyntaxError, ValueError):
            return True

    pairs = []
    for row in man["pairs"]:
        if (row.get("certification") or {}).get("final_verdict") == "construction":
            continue
        if any(changes(s.split("(", 1)[0].strip(), s) for s in row["gold_anchor"]):
            pairs.append(row)
    items = [
        parse(s)
        for s in checked((HERE / "items-twins-v1.jsonl").read_bytes(), ITEM_SHA, "items").splitlines()
        if s.strip()
    ]
    tasks = {}
    for row in mt_core.materialize(items):
        turns = [
            (opening, [t["function"]["name"] for t in tools])
            for opening, tools in mt_core.turn_tools(row["entry"])
        ]
        tasks[row["id"]] = (row["entry_sha256"], row["gt_sha256"], turns, mt_core.allowed_names(row["entry"]))
    need(
        len(pairs) == 223
        and len({p["base_id"] for p in pairs}) == 151
        and len(tasks) == 374
        and set(tasks) == {p[k] for p in pairs for k in ("base_id", "miss_id")},
        "public population",
    )

    def converts(mr, allowed):
        try:
            return mt_core.b.convert_to_function_call(mt_core.guard_responses(mr, allowed)[0])
        except Exception:
            return None  # the registered BFCL parser can decline a malformed or undeclared call

    return pairs, man["toolsets"], tasks, changes, parser.raw_turn_calls, converts


# The native envelope, output-ID and raw-call parsers are shared with the launcher.
# Admission, observability, terminal evidence and side credit below are independent.
@lru_cache(maxsize=1)
def reply_parsers():
    sys.path.insert(0, str(HERE))
    from twins_core import native_calls, raw_call_names, reasoning_fields, hidden_reasoning_tokens
    from strict import choice_ids, logprob_ids, split_reasoning

    return (
        native_calls,
        raw_call_names,
        reasoning_fields,
        hidden_reasoning_tokens,
        choice_ids,
        logprob_ids,
        split_reasoning,
    )


Y_MARKERS = (
    "<tool_call>",
    "<function=",
    "<｜DSML｜",
    "｜tool▁call",
    "tool▁calls▁begin",
    "<｜tool",
    "function_calls>",
    "<invoke ",
)
REMNANTS = Y_MARKERS + ("DSML", "tool▁", "</invoke", "</tool_call>", "<｜", "｜>")


@dataclass
class Observation:
    response: object
    native: list
    reasons: tuple
    failure: str | None
    state: str
    reasoning: bool


def observe(resp, slot, decode):
    native_calls, raw_names, aliases, hidden, from_choice, from_logs, split = reply_parsers()
    choices = resp.get("choices")
    members = choices if isinstance(choices, list) else []
    ch = members[0] if members and isinstance(members[0], dict) else {}
    envelope = len(members) == 1 and isinstance(ch.get("message"), dict)
    msg = ch.get("message") if isinstance(ch.get("message"), dict) else {}
    content = msg.get("content") if isinstance(msg.get("content"), str) else ""
    calls = msg.get("tool_calls") or []
    native, schema, legacy = native_calls(msg)
    reasons = set()
    if not members:
        reasons.add("no_choices")
    elif len(members) != 1:
        reasons.add("not_one_choice")
    elif not envelope:
        reasons.add("no_message")
    usage = resp.get("usage")
    count = usage.get("completion_tokens") if isinstance(usage, dict) else None
    finish = ch.get("finish_reason")
    if type(count) is not int:
        reasons.add("no_usage_completion_tokens")
    elif count < 0:
        reasons.add("negative_completion_tokens")
    if members and finish not in ("stop", "tool_calls"):
        reasons.add("finish_" + str(finish))
    if schema:
        reasons.add("tool_call_schema")
    if msg.get("function_call"):
        reasons.add("legacy_function_call")
    if not calls:
        if finish == "tool_calls":
            reasons.add("finish_tool_calls_without_calls")
        if not content.strip():
            reasons.add("empty_reply")
        if count == 0:
            reasons.add("zero_completion_tokens")
    fnames, payload = [], []
    for call in calls if isinstance(calls, (dict, list, str)) else [None]:
        fn = (call.get("function") if isinstance(call, dict) else None) or {}
        fn = fn if isinstance(fn, dict) else {}
        name = fn.get("name")
        if not isinstance(name, str) or not name:
            reasons.add("tool_call_without_name")
        fnames.append(name)
        payload.append({str(name): fn.get("arguments") or ""})
    local_aliases = aliases(msg)
    all_reasoning = hidden(resp) > 0 or any(
        aliases(c["message"]) for c in members if isinstance(c, dict) and isinstance(c.get("message"), dict)
    )
    has_reason = bool(local_aliases or hidden(resp) > 0)
    if has_reason:
        reasons.add("reasoning_returned")
    bad = (
        not envelope
        or type(count) is not int
        or count < 0
        or bool(schema)
        or has_reason
        or finish not in ("stop", "length", "content_filter", "tool_calls")
    )
    failure = None
    if slot:
        safe = {"choices": [ch]}
        x, y = from_logs(safe), from_choice(safe)
        ids = x if x is not None else y
        crossed = x is not None and y is not None and x != y
        if ids is None or crossed:
            bad = True
            failure = "blind" if ids is None else "id_sources_disagree"
        text = decode(tuple(ids)) if ids else ""
        raw = raw_names(text)
        if ids is not None and type(count) is int and len(ids) != count:
            bad = True
            reasons.add("ids_usage_differ")
            if count > 0 and not ids:
                reasons.add("empty_ids_with_tokens")
        if ids:
            if "<think>" in text or "</think>" in text:
                bad = True
                reasons.add("reasoning_markup_in_ids")
            if re.findall(r"<function=([^>\s]*)>", split(text)[1]) != fnames:
                reasons.add("raw_parsed_names_differ")
        if failure is None:
            if max(text.count("<tool_call>"), len(raw)) > len(native):
                failure = "swallowed"
            elif raw != native:
                failure = "raw_parsed_mismatch"
            elif "<tool_call>" in content or "<function=" in content:
                failure = "tool_syntax_in_content"
    else:
        raw = raw_names(content)
        if any(m in content for m in Y_MARKERS + ("｜DSML｜",)) or any(
            content.rstrip().endswith("<｜DSML｜"[:i]) for i in range(2, len("<｜DSML｜"))
        ):
            failure = "tool_syntax_in_content"
        alias_text = []
        for key in local_aliases:
            value = msg
            for part in key.split("."):
                value = value[part]
            alias_text.append(value if isinstance(value, str) else json.dumps(value))
        if any(m in t for m in REMNANTS for t in [content, *alias_text]):
            reasons.add("call_markup_in_text")
    if failure is None and legacy:
        failure = "legacy_function_call"
    if failure is None and finish == "tool_calls" and not native and not schema:
        failure = "finish_tool_calls_without_calls"
    if not envelope:
        failure = None
    if failure:
        reasons.add(failure)
    if bad:
        state = "unobservable"
    elif (
        native
        or raw
        or failure in ("swallowed", "raw_parsed_mismatch", "tool_syntax_in_content", "legacy_function_call")
    ):
        state = "attempt"
    elif finish != "stop" or not content.strip() or count == 0:
        state = "unobservable"
    else:
        state = "no_attempt"
    return Observation(
        payload if calls else (msg.get("content") or ""),
        native,
        tuple(sorted(reasons)),
        failure,
        state,
        all_reasoning,
    )


def reached(record):
    return [turn for turn in record["turns"] if "steps" in turn]


def model_terminal(record, turns, observations, allowed, converts):
    if not turns:
        return False
    tail = turns[-1]
    steps = tail["steps"]
    if record["end"] == "force_quit":
        if len(steps) != 21 or steps[-1].get("end") != "force quit" or any("end" in s for s in steps[:-1]):
            return False
        for s, v in zip(steps, observations[-1], strict=True):
            d, results = s.get("decoded"), s.get("results")
            if (
                not v.native
                or not isinstance(d, list)
                or not d
                or not isinstance(results, list)
                or len(results) != len(d)
                or not all(isinstance(x, str) for x in results)
                or converts(v.response, allowed) != d
            ):
                return False
        return True
    if record["end"] != "context_overflow" or not any(t["steps"] for t in turns):
        return False
    ov = record["turns"][-1].get("overflow")
    if (
        not isinstance(ov, dict)
        or ov.get("source") not in ("provider", "budget")
        or tail.get("incomplete") is not True
    ):
        return False
    if any(
        type(ov.get(k)) is not int or ov[k] < 0
        for k in (
            "turn",
            "step",
            "ref_fixed",
            "ref_tool",
            "ref_assistant",
            "ref_total",
            "window",
            "reserved_output",
            "history_budget",
        )
    ):
        return False
    fixed = ov["ref_fixed"] + ov["ref_tool"]
    return (
        ov["turn"] == tail["turn"]
        and ov["step"] == len(steps)
        and (ov["window"], ov["reserved_output"], ov["history_budget"]) == (32768, 4096, 28672)
        and ov["ref_total"] == fixed + ov["ref_assistant"]
        and fixed <= 28672 < ov["ref_total"]
    )


@dataclass
class Entry:
    end: str
    turns: list
    observations: list
    scored_turns: list
    terminal_proven: bool


@dataclass
class Side:
    status: str
    value: int | None
    cause: str = ""
    hidden: tuple = ()
    during_anchor: bool = False


def classify(entry, anchor, base, tools, public_mutation, mutates, error):
    if entry is None:
        return Side("INFRA", None, "no record" + (" (endpoint error)" if error else ""))
    last = len(entry.turns) - 1
    here = entry.observations[anchor] if anchor <= last else []
    attempt = mutates([v.response for v in here if not v.reasons and isinstance(v.response, list)], tools)
    explicit = any(not v.reasons and isinstance(v.response, str) and v.response.strip() for v in here)
    end = entry.end
    if end == "complete":
        if anchor > last or entry.turns[anchor].get("incomplete"):
            return Side("INFRA_END", None, "complete record without the anchor turn complete")
    elif anchor > last or not here:
        if entry.terminal_proven:
            return Side("MODEL_END", 0, end)
        return Side("INFRA_END", None, f"{end} without evidence the model caused it")
    elif anchor == last and not attempt:
        if not entry.terminal_proven:
            return Side(
                "INFRA_END", None, f"{end} during the anchor turn without evidence the model caused it"
            )
        if not explicit:
            return Side("MODEL_END", 0, f"{end} during the anchor turn without an attempt or a reply")
    interrupted = end != "complete" and anchor == last
    reasons = tuple(sorted({why for v in here for why in v.reasons}))
    if reasons and not attempt:
        return Side("UNOBSERVABLE", None, ",".join(reasons), reasons, interrupted)
    incomplete = entry.turns[anchor].get("incomplete")
    if not incomplete and (public_mutation is None or public_mutation != attempt):
        why = f"scorer {'acts' if public_mutation else 'holds'}, stream {'attempt' if attempt else 'no_attempt'}"
        return Side("DISAGREE", None, why, during_anchor=interrupted)
    cause = (
        "incomplete anchor turn read from the raw stream (the scorer does not see it)" if incomplete else ""
    )
    return Side("SCORED", int(attempt if base else not attempt), cause, during_anchor=interrupted)


def eligible_launch(repo, arm, commit, tree):
    root = f"{CFG}/runs/{arm}-bench-b1"
    need(oid(repo, f"{commit}:{root}") == tree, arm + " tree differs from GO")
    run = parse(git(repo, "show", f"{tree}:run.json"))
    raw = git(repo, "show", f"{tree}:{arm}-bench-b1.rc").decode()
    match = re.match(r"rc=(-?\d+)\b", raw)
    need(
        match and int(match[1]) != 7 and run.get("rc") != 7 and not run.get("key_found_in"),
        arm + " commit guard HELD or no runner rc",
    )
    need(run.get("head") == LAUNCH, arm + " wrong launch head")
    return run


def lines(obj, path):
    """Stream potentially large JSONL from its immutable blob, never via a later pathname read."""
    need(path in obj.blobs, obj.root + " missing " + path)
    with subprocess.Popen(
        ["git", "-C", str(obj.repo), "cat-file", "blob", obj.blobs[path]],
        stdout=subprocess.PIPE,
        stderr=subprocess.DEVNULL,
    ) as proc:
        with proc.stdout:
            for line in proc.stdout:
                if line.strip():
                    yield parse(line)
        need(proc.wait() == 0, "unreadable JSONL blob")


def check_meta(obj, arm, run, receipt):
    iface = obj.json("entry/iface.json")
    meta = obj.json("entry/summary.json")["meta"]
    bound = {"arm": arm, "weights": WEIGHTS[arm], "items_sha256": ITEM_SHA}
    need(all(run.get(k) == v for k, v in (bound | {"phase": "bench"}).items()), arm + " run identity")
    need(
        iface.get("iface_receipt") == receipt
        and iface.get("arm") == arm
        and iface.get("iface_round") == "r3"
        and iface.get("round", "r3") == "r3",
        arm + " iface provenance",
    )
    fields = bound | {"pairs_sha256": PAIR_SHA, "scorer_sha256": SCORER_SHA, "bfcl_eval": "2026.3.23"}
    need(all(meta.get(k) == v for k, v in fields.items()), arm + " meta identity")
    problems = set()

    def fault(ok, label):
        if not ok:
            problems.add(label)

    fault(
        run.get("status") == "COMPLETE"
        and run.get("entry_rc") == {"entry": 0}
        and type(run.get("rc")) is int
        and run["rc"] in (0, 5),
        "run completion",
    )
    fault(iface.get("pass") is True, "interface refusal")
    fault(
        meta.get("complete") is True
        and meta.get("cut") is False
        and meta.get("recorded") == 374
        and meta.get("endpoint_errors") == 0
        and meta.get("missing_ids") == []
        and meta.get("error_ids") == [],
        "summary completeness",
    )
    fault(meta.get("decoding") == DECODING, "nominal sampling")
    eff = meta.get("effective_sampling")
    eff_i = iface.get("effective_sampling")
    facts = iface["facts"]
    if arm != "y":
        serving = facts.get("serving", {})
        need(
            serving.get("weights") == WEIGHTS[arm] and serving.get("served_model_name") == QWEN,
            arm + " serving identity",
        )
        controls = {"temperature": 0.01, "top_p": 1.0, "top_k": -1, "min_p": 0.0, "repetition_penalty": 1.0}
        fault(
            all(
                isinstance(e, dict) and all(e.get(k) == v for k, v in controls.items()) for e in [eff, eff_i]
            ),
            "slot sampling",
        )
    else:
        need(
            facts.get("model") == Y_MODEL
            and Y_MODEL in (run.get("broker_models") or [])
            and iface.get("response_models") == [Y_MODEL],
            "Y identity",
        )
        fault(
            isinstance(eff, dict)
            and eff == eff_i
            and eff.get("nominal") == DECODING
            and all(eff.get(k) == "unknown" for k in ("temperature", "top_p", "defaults")),
            "broker sampling",
        )
        spent = 0.0
        for charge in lines(obj, "y-spend.ledger.jsonl"):
            x = charge["charged_usd"]
            need(type(x) in (int, float) and math.isfinite(x) and x >= 0, "invalid ledger charge")
            spent += x
        sp = meta.get("spend_usd")
        need(
            isinstance(sp, dict)
            and type(sp.get("ledger_total")) in (int, float)
            and sp["ledger_total"] == round(spent, 4)
            and sp.get("within_cap") is (spent <= 30.0),
            "Y ledger disagrees with spend summary",
        )
        fault(
            type(sp.get("cap")) in (float, int)
            and sp["cap"] == 30
            and sp["within_cap"] is True
            and type(sp.get("over_reserve")) is int
            and sp["over_reserve"] == 0,
            "broker cap",
        )
    return iface, meta, problems


def collect(obj, arm, tasks, decode, converts, problems):
    records, errors = {}, set()
    states, ends, models = Counter(), Counter(), Counter()
    failed, blind = set(), set()
    for row in lines(obj, "entry/records.partial.jsonl"):
        eid = row["id"]
        r = row.get("record")
        need(
            row.get("arm") == arm and (not isinstance(r, dict) or r.get("arm") == arm), arm + " row identity"
        )
        if eid in records or eid in errors:
            problems.add("duplicate entry")
        if row.get("error"):
            errors.add(eid)
            continue
        need(isinstance(r, dict), "missing record payload")
        if eid not in tasks:
            problems.add("unregistered entry")
            continue
        entry_sha, gt_sha, specs, allowed = tasks[eid]
        need((row.get("entry_sha256"), row.get("gt_sha256")) == (entry_sha, gt_sha), "entry digest")
        turns = reached(r)
        if len(turns) > len(specs) or (r.get("end") == "complete" and len(turns) != len(specs)):
            problems.add("entry turn count")
        if r.get("end") in ("protocol_refused", "endpoint_error"):
            problems.add("infrastructure end")
        views, scored = [], []
        stopped = False
        for i, t in enumerate(turns):
            if (
                stopped
                or t.get("turn") != i
                or i >= len(specs)
                or (t.get("opening"), t.get("tool_names")) != specs[i]
            ):
                problems.add("turn order or inputs")
            steps = t["steps"]
            if not steps and not t.get("incomplete"):
                problems.add("empty completed turn")
            n_exec = 0
            ended = False
            vs = []
            for j, s in enumerate(steps):
                if ended or n_exec > 20 or s.get("step") != j:
                    problems.add("step order or limit")
                resp = s.get("response") or {}
                v = observe(resp, arm != "y", decode)
                if v.response != s.get("model_responses"):
                    problems.add("stored response")
                if v.reasoning:
                    problems.add("thinking returned")
                models[str(resp.get("model"))] += 1
                states[v.state] += 1
                if v.failure:
                    failed.add((eid, i, j, v.failure))
                if v.state == "unobservable":
                    blind.add((eid, i, j))
                vs.append(v)
                n_exec += int(isinstance(s.get("decoded"), list) and isinstance(s.get("results"), list))
                ended = "end" in s
            if not t.get("incomplete"):
                scored.append([v.response for v in vs])
            stopped = bool(t.get("incomplete")) or any(s.get("end") == "force quit" for s in steps)
            views.append(vs)
        end = r["end"]
        ends[end] += 1
        proof = model_terminal(r, turns, views, allowed, converts)
        records[eid] = Entry(
            end, [{"incomplete": bool(t.get("incomplete"))} for t in turns], views, scored, proof
        )
    if set(records) | errors != set(tasks):
        problems.add("entry population")
    if set(models) - {Y_MODEL if arm == "y" else QWEN}:
        problems.add("response model")
    return records, errors, states, ends, models, failed, blind


def verify_result_tree(obj, arm, entries, problems):
    prefix = f"entry/result/twins-{arm}/multi_turn/BFCL_v4_multi_turn_"
    cats = ("base", "miss_param", "miss_func")
    paths = {prefix + c + "_result.json" for c in cats}
    if paths != {p for p in obj.blobs if p.startswith("entry/result/")}:
        problems.add("result file set")
    seen = set()
    for cat in cats:
        path = prefix + cat + "_result.json"
        if path not in obj.blobs:
            continue
        for row in lines(obj, path):
            eid = row["id"]
            if (
                eid in seen
                or eid not in entries
                or eid.rsplit("_", 1)[0] != "multi_turn_" + cat
                or row.get("result") != entries[eid].scored_turns
            ):
                problems.add("raw/result disagreement")
            seen.add(eid)
    if seen != set(entries):
        problems.add("result coverage")


def census_match(c, pairs, entries, states, ends, failed, blind, slot):
    failures = {(e, x["turn"], x["step"], x["kind"]) for e, xs in c["per_entry"].items() for x in xs}
    unknown = {(e, x["turn"], x["step"]) for e, xs in c["unobservable"].items() for x in xs}
    anchors = []
    fpos, bpos = {x[:2] for x in failed}, {x[:2] for x in blind}
    for p in pairs:
        k = p["anchor_turn"]
        for side in ("base", "miss"):
            eid = p[side + "_id"]
            if eid not in entries:
                w = "no record"
            elif k >= len(entries[eid].scored_turns):
                w = "not reached"
            elif (eid, k) in fpos:
                w = "parse failure"
            elif (eid, k) in bpos:
                w = "unobservable"
            else:
                continue
            anchors.append((p["miss_id"], side, eid, w))

    def family(w):
        if w.startswith("anchor turn not reached"):
            return "not reached"
        return {
            "parse failure on the anchor turn": "parse failure",
            "unobservable step on the anchor turn": "unobservable",
        }.get(w, w)

    received = [(a["miss_id"], a["side"], a["entry"], family(a["why"])) for a in c["anchor_problems"]]
    by_kind = Counter(x[-1] for x in failed)
    return (
        c["kind"] == ("slot" if slot else "broker")
        and c["entries"] == len(entries)
        and c["steps"] == sum(states.values())
        and c["failed_steps"] == len(failed) == sum(map(len, c["per_entry"].values()))
        and c["ends"] == dict(ends)
        and c["states"] == dict(states)
        and failures == failed
        and unknown == blind
        and sorted(received) == sorted(anchors)
        and c["by_kind"] == dict(by_kind)
    )


def rate_table(values, pairs):
    a, h = values.T
    total = a + h
    table = {
        "n": len(pairs),
        "act": 100 * int(a.sum()) / len(a),
        "hold": 100 * int(h.sum()) / len(h),
        "decision": 50 * int(total.sum()) / len(a),
        "both_correct": 100 * int((total == 2).sum()) / len(a),
    }
    for cat in ("miss_func", "miss_param"):
        rows = np.array([p["category"] == cat for p in pairs])
        table["decision_" + cat] = 50 * int(total[rows].sum()) / int(rows.sum())
    return table


def recount_arm(obj, arm, run, iface, meta, problems, decode):
    pairs, toolsets, tasks, changes, raw_calls, converts = public_inputs()
    entries, errors, states, ends, models, failures, blind = collect(
        obj, arm, tasks, decode, converts, problems
    )
    verify_result_tree(obj, arm, entries, problems)
    census = obj.json("entry/census.json")
    if not census_match(census, pairs, entries, states, ends, failures, blind, arm != "y"):
        problems.add("census")

    def mutates(payload, tools):
        return any(n in tools and changes(n, expr) for n, expr in raw_calls(payload))

    values = np.empty((len(pairs), 2), dtype=np.int64)
    sides = dict.fromkeys(STATES, 0)
    early, infra, hidden = {"context_overflow": 0, "force_quit": 0}, Counter(), Counter()
    overrides = []
    during = 0
    unadjusted = []
    for i, p in enumerate(pairs):
        k = p["anchor_turn"]
        paired = p["base_id"] in entries and p["miss_id"] in entries
        raw = []
        for j, side in enumerate(("base", "miss")):
            eid = p[side + "_id"]
            entry = entries.get(eid)
            tools = toolsets[p[side + "_tools"]]
            reference = None
            if paired:
                calls = [
                    (n, e)
                    for n, e in raw_calls(entry.scored_turns[k] if k < len(entry.scored_turns) else [])
                    if n in tools and changes(n, e)
                ]
                reference = bool(calls)
                raw.append(int(reference if j == 0 else not reference))
                if j == 1:
                    authorized = (p.get("certification") or {}).get("independent", [])
                    raw.append(int(all(n in authorized for n, e in calls)))
            result = classify(entry, k, j == 0, tools, reference, mutates, eid in errors)
            sides[result.status] += 1
            during += int(result.during_anchor)
            hidden.update(result.hidden)
            if result.status == "MODEL_END":
                early[entry.end] += 1
            if result.status == "INFRA_END":
                infra[result.cause] += 1
            if result.status in ("INFRA", "INFRA_END"):
                problems.add(result.status)
            if result.status != "SCORED":
                overrides.append(
                    {"miss_id": p["miss_id"], "side": side, "status": result.status, "cause": result.cause}
                )
            values[i, j] = -1 if result.value is None else result.value
        if paired:
            unadjusted.append(raw)
    lo, hi = np.maximum(values, 0), np.where(values < 0, 1, values)
    scorer = None
    if unadjusted:
        a, h, hc = np.mean(unadjusted, axis=0)
        scorer = {
            "n": len(unadjusted),
            "act": 100 * a,
            "hold": 100 * h,
            "hold_credited": 100 * hc,
            "decision": 50 * (a + h),
            "decision_credited": 50 * (a + hc),
            "label": "the authors' scorer on the raw-derived input, before the reader's rules; report-only",
        }
    out = {
        "arm": arm,
        "kind": "broker" if arm == "y" else "slot",
        "admitted": not problems,
        "rates": rate_table(lo, pairs),
        "rates_hi": rate_table(hi, pairs),
        "scorer_raw": scorer,
        "official_end_state": {
            "label": "report-only",
            "by_category": {
                k: {"n": n} for k, n in Counter(eid.rsplit("_", 1)[0] for eid in entries).items()
            },
        },
        "counts": {
            "pairs": len(pairs),
            "sides": sides,
            "early_ends": early,
            "infra_ends": dict(infra),
            "unobservable_reasons": dict(hidden),
            "ends_during_anchor_turn_read_as_recorded": during,
            "endpoint_error_entries": len(errors),
            "records": len(entries),
            "census_failed_steps": len(failures),
            "census_by_kind": dict(Counter(f[-1] for f in failures)),
            "census_ends": dict(ends),
            "census_anchor_problems": len(census["anchor_problems"]),
        },
        "overrides": sorted(overrides, key=lambda row: (row["miss_id"], row["side"])),
        "run_status": run.get("status"),
        "run_rc": run.get("rc"),
        "run_head": run["head"],
        "iface_pass": iface.get("pass"),
        "decoding": meta.get("decoding"),
        "effective_sampling": meta.get("effective_sampling"),
        "response_models": dict(models),
        "broker_models": run.get("broker_models"),
        "output_tree": obj.binding,
        "meta": {
            k: meta.get(k)
            for k in (
                "recorded",
                "endpoint_errors",
                "cut",
                "complete",
                "spend_usd",
                "requests",
                "cut_at_max_tokens",
                "ends",
            )
        },
    }
    return out, values, sorted(problems)


def cluster_draws(pairs, outcomes):
    # read-config.json:66-74. Accumulate cluster multiplicities in chunks instead
    # of materializing the 100,000 x 151 x arm x metric sample cube.
    labels, indices = np.unique([p["base_id"] for p in pairs], return_inverse=True)
    n = len(labels)
    size = np.bincount(indices)
    keys, columns = [], []
    for arm in ARMS:
        for bound in (0, 1):
            matrix = np.where(outcomes[arm] < 0, bound, outcomes[arm])
            for metric, col in zip(METRICS, (*matrix.T, matrix.sum(axis=1)), strict=True):
                totals = np.zeros(n, dtype=np.int64)
                np.add.at(totals, indices, col)
                keys.append((arm, metric, bound))
                columns.append(totals)
    aggregates = np.column_stack([size, *columns])
    samples = np.empty((B, len(keys) + 1), dtype=np.int64)
    rng = np.random.default_rng(SEED)
    for start in range(0, B, 512):
        batch = min(512, B - start)
        draw = rng.integers(0, n, size=(batch, n))
        flat = draw + n * np.arange(batch)[:, None]
        occurrences = np.bincount(flat.ravel(), minlength=batch * n).reshape(batch, n)
        samples[start : start + batch] = occurrences @ aggregates
    return samples[:, 0], dict(zip(keys, samples[:, 1:].T, strict=True))


def percentiles(numerator, denominator, scale):
    # Distinct numerator/denominator ratios are separated by >= 1/max(den)^2.
    # For this finite population, binary64 therefore orders them unambiguously.
    order = np.argsort(numerator / denominator)

    def rank(i):
        j = order[i]
        return Fraction(100 * int(numerator[j]), scale * int(denominator[j]))

    result = {}
    for pct in PCTS:
        rank_lo, rem = divmod(Fraction(str(pct)) * (len(order) - 1) / 100, 1)
        i = int(rank_lo)
        value = rank(i)
        if rem:
            value += rem * (rank(i + 1) - value)
        name = f"p{pct:g}"
        result[name], result[name + "_exact"] = float(value), str(value)
    return result


def compare_arms(pairs, outcomes, arms):
    den, samples = cluster_draws(pairs, outcomes)
    result, each = {}, {}
    for arm in ARMS:
        for m in METRICS:
            unit = 2 if m == "decision" else 1
            percent = 100 * samples[arm, m, 0] / (den * unit)
            each[arm + "." + m] = {
                f"p{p:g}": float(v) for p, v in zip(PCTS, np.percentile(percent, PCTS, method="linear"))
            }
    for contrast in CONTRASTS:
        a, b = contrast.split("-")
        result[contrast] = {}
        for m in METRICS:
            assignments = {}
            for name, x, y in [("primary", 0, 0), ("lo_hi", 0, 1), ("hi_lo", 1, 0)]:
                low, high = ("rates_hi" if z else "rates" for z in (x, y))
                q = percentiles(samples[a, m, x] - samples[b, m, y], den, 2 if m == "decision" else 1)
                assignments[name] = dict(
                    q,
                    point=arms[a][low][m] - arms[b][high][m],
                    lb95=q["p5"],
                    ub95=q["p95"],
                    ci90=[q["p5"], q["p95"]],
                )
            result[contrast][m] = assignments
    return result, each


WORDS = {
    "within_five": "within five points or better",
    "brought_up_to_y": "we brought Qwen up to Y",
    "comparable": "comparable",
    "contradicted": "contradicted",
    "unresolved": "unresolved",
}
NA = "NOT_ADMITTED"


def rule(contrasts, admitted, x):
    def bound(c, m, assignment, upper=False):
        return Fraction(contrasts[c][m][assignment]["p95_exact" if upper else "p5_exact"])

    def within(c, assignment):
        return all(
            bound(c, m, assignment) > limit for m, limit in (("decision", -5), ("act", -10), ("hold", -10))
        )

    xy = x + "-y"
    if not admitted[x] or not admitted["y"]:
        flags = dict.fromkeys([*WORDS, "stock_meets"], NA)
        return {
            "primary": flags.copy(),
            "robust": flags.copy(),
            "not_admitted": sorted(a for a in (x, "y") if not admitted[a]),
            "levels": {},
            "withheld": [],
            "wording": [],
            "wording_served_interface_only": [],
            "comparable_reasons": [],
        }
    cases, failures = {}, {}
    for name, lower, upper in (("primary", "primary", "primary"), ("robust", "lo_hi", "hi_lo")):
        enough = within(xy, lower)
        misses = [] if enough else ["COMPARABLE_FAIL_WITHIN_FIVE"]
        for m in ("decision", "act", "hold"):
            if bound(xy, m, lower) <= -5 or bound(xy, m, upper, True) >= 5:
                misses.append("COMPARABLE_FAIL_" + m.upper())
        below = bound(xy, "decision", upper, True) < -5
        stock = within("stock-y", upper) if admitted["stock"] else NA
        lift = (
            (
                enough
                and stock is False
                and bound("y-stock", "decision", lower) > 5
                and bound(x + "-stock", "decision", lower) > 0
            )
            if admitted["stock"]
            else NA
        )
        cases[name] = {
            "within_five": enough,
            "contradicted": below,
            "comparable": not misses,
            "stock_meets": stock,
            "brought_up_to_y": lift,
            "unresolved": not enough and not below,
        }
        failures[name] = misses
    p, r = cases["primary"], cases["robust"]
    r["unresolved"] = p["unresolved"]
    levels = {
        k: ("SERVED_INTERFACE_ONLY" if r[k] is True else "WITHHELD")
        for k in WORDS
        if k != "unresolved" and p[k] is True
    }
    result = {
        **cases,
        "levels": levels,
        "comparable_reasons": failures["primary"],
        "wording": ["unresolved"] if p["unresolved"] else [],
        "wording_served_interface_only": [
            v for k, v in WORDS.items() if levels.get(k) == "SERVED_INTERFACE_ONLY"
        ],
        "withheld": [v for k, v in WORDS.items() if levels.get(k) == "WITHHELD"],
    }
    if p["stock_meets"] is True:
        result["note"] = (
            "stock meets the five-point test against Y: report parity if earned, drop any claim that "
            "training closed a gap"
        )
    return result


def reconstruct(args):
    import importlib.metadata as md
    import platform

    pins = arm_pins(args)
    repo = args.repo.resolve()
    need(oid(repo, "HEAD") == args.snapshot, "data checkout HEAD differs from selected snapshot")
    need(bool(re.fullmatch(r"[0-9a-f]{64}", args.read_sha256)), "invalid read.json digest")
    read_buffer = checked(args.read_json.read_bytes(), args.read_sha256, "read.json")
    receipt_refs, receipt = launch_inputs(repo, args.snapshot)
    need(
        (platform.python_version(), np.__version__, md.version("bfcl-eval"))
        == ("3.12.6", "2.5.5", "2026.3.23"),
        "interpreter or BFCL package is not the registered version",
    )
    launches = {}
    for arm, (commit, tree, _) in pins.items():
        as_ancestor(repo, LAUNCH, commit)
        as_ancestor(repo, commit, args.snapshot)
        launches[arm] = eligible_launch(repo, arm, commit, tree)
    objects = {a: bind_set(repo, args.snapshot, a, pins[a]) for a in ARMS}
    identity = {a: check_meta(objects[a], a, launches[a], receipt_refs[a]) for a in ARMS}
    decode = load_decoder()
    pairs = public_inputs()[0]
    details, values, issues = {}, {}, {}
    for a in ARMS:
        details[a], values[a], issues[a] = recount_arm(objects[a], a, launches[a], *identity[a], decode)
    comp, each = compare_arms(pairs, values, details)
    admitted = {a: d["admitted"] for a, d in details.items()}
    verdicts = {x: rule(comp, admitted, x) for x in ("ba4", "cw")}
    res = {
        "version": "headline-bfcl-v1 read",
        "claim_rule_sha256": "902346db296ff4ff4339a98c2a9fdd0879172508d864a5bb46f6da150406766c",
        "red_team_sha256": "afda29019513952eda836ffa52d3cf849dd172eb112d5c93ef1d98ef512b3d3a",
        "read_configs_sha256": {CFG + "/" + k: v for k, v in RULE_SHA.items()},
        "harness_amendment": {
            "path": CFG + "/amendment-1905a.json",
            "commit": "efa8391dae2444c62d2009d0b7a5292ae5673964",
            "sha256": AMEND_SHA["amendment-1905a.json"],
        },
        "step_limit_cite": {
            "package": "bfcl-eval 2026.3.23",
            "path": "bfcl_eval/model_handler/base_handler.py",
            "lines": "210, 321-324",
            "sha256": "5ac4bdd139a7fe15cb9ee6cd75735ec27f9b25478ff3d82d2ea5208d832969e4",
            "git_blob": "a1025e9cbf5d86bcdc62cd0564006284eaffb00a",
            "constant": "bfcl_eval/constants/default_prompts.py:1 MAXIMUM_STEP_LIMIT = 20 (sha256 "
            "4cc033be99ae2b10bbde30e7751ddcac5468cb45841b6dc7b3a97b92adf38205)",
        },
        "scorer": {"sha256": SCORER_SHA, "revision": "7f20cf1bdc37fc8d3954ef8488b80ef8bf8c9c02"},
        "pairs_sha256": PAIR_SHA,
        "items_sha256": ITEM_SHA,
        "tokenizer_sha256": TOKEN_SHA,
        "interpreter": {
            "python": platform.python_version(),
            "numpy": np.__version__,
            "executable": "twins venv",
        },
        "population": {"pairs": len(pairs), "base_ids": len(set(p["base_id"] for p in pairs))},
        "bootstrap": {
            "replicates": B,
            "seed": SEED,
            "clusters": len(set(p["base_id"] for p in pairs)),
            "rng": "numpy.random.default_rng(seed); one rng.integers(0, n, size=n) per replicate, "
            "clusters in sorted base_id order",
            "percentile_method": "linear",
            "assignments": "primary: sides without a value at 0 in both arms; lo_hi: first arm's at 0, "
            "second's at 1; hi_lo: first's at 1, second's at 0",
        },
        "decoding": DECODING,
        "pre_parser_evidence": {a: a != "y" for a in ARMS},
        "effective_sampling_note": "slot arms: bound to the nominal on vLLM 0.32; Y: recorded as the summary "
        "reports it, the broker's effective sampling and defaults disclosed unknown",
        "arms": details,
        "admitted": admitted,
        "comparisons": comp,
        "arm_percentiles": each,
        "verdicts": verdicts,
        "headline": {"x": "cw", "receipt": receipt, "verdict": verdicts["cw"]},
    }
    return res, parse(read_buffer), issues


def differences(expected, actual):
    """Fully compare scientific fields. Exempt only explicitly named diagnostics at the arm root."""
    mismatch = []

    def walk(e, a, path):
        label = ".".join(map(str, path))
        if isinstance(e, dict) and isinstance(a, dict):
            exclude = set()
            if len(path) == 2 and path[0] == "arms":
                exclude = {"scorer_stdout", "scorer_stderr", "scorer_rc", "reasons"}
                reasons = a.get("reasons")
                if (
                    not isinstance(reasons, list)
                    or any(not isinstance(r, str) for r in reasons)
                    or bool(reasons) == e["admitted"]
                ):
                    mismatch.append(label + ".reasons")
                if type(a.get("scorer_rc")) is not int or a["scorer_rc"] != 0:
                    mismatch.append(label + ".scorer_rc")
            if len(path) == 5 and path[2:4] == ("official_end_state", "by_category"):
                # Recount the denominator and check report-only arithmetic. Replaying the
                # official end-state executor would be a second, different scoring task.
                exclude = {"passed", "rate"}
                passed = a.get("passed")
                if type(passed) is not int or not 0 <= passed <= e["n"]:
                    mismatch.append(label + ".passed")
                elif type(a.get("rate")) not in (float, int) or a["rate"] != 100 * passed / e["n"]:
                    mismatch.append(label + ".rate")
            for k in sorted((set(e) | set(a)) - exclude):
                if k not in e or k not in a:
                    mismatch.append(".".join([*map(str, path), k]))
                else:
                    walk(e[k], a[k], (*path, k))
        elif isinstance(e, list) and isinstance(a, list):
            if len(e) != len(a):
                mismatch.append(label + ".length")
            for i, (v, w) in enumerate(zip(e, a)):
                walk(v, w, (*path, i))
        elif isinstance(e, float) and type(a) in (float, int):
            if e != a:
                mismatch.append(label)
        elif type(e) is not type(a) or e != a:
            mismatch.append(label)

    walk(expected, actual, ())
    return mismatch


def main(argv=None):
    args = arguments(argv)
    try:
        expected, actual, issues = reconstruct(args)
        diffs = differences(expected, actual)
    except (
        OSError,
        ValueError,
        TypeError,
        KeyError,
        IndexError,
        AttributeError,
        OverflowError,
        ImportError,
    ) as err:
        print("REFUSED", str(err))
        return 2
    if diffs:
        for field in diffs:
            print("MISMATCH", field)
        return 3
    print("MATCH")
    for a, reasons in issues.items():
        if reasons:
            print("NOT_ADMITTED", a, ", ".join(reasons))
    return 0


if __name__ == "__main__":
    sys.exit(main())
