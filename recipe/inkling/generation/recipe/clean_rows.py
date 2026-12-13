"""Filter verifier output against the same normalized whole-text and eight-word exclusion sets.
Only SHA-256 digests of excluded text are distributed.
"""
import argparse
import gzip
import hashlib
import json
import re
import sys
from pathlib import Path
HERE = Path(__file__).resolve().parents[1]
sys.path.insert(0,str(HERE/"worlds"))
from halo_worlds import bank
from halo_worlds.compose.script import UNCLEAR as UNCLEAR_TEXT
def _strings(value) -> list[str]:
    if isinstance(value, str):
        return [value]
    if isinstance(value, dict):
        return [s for v in value.values() for s in _strings(v)]
    if isinstance(value, list):
        return [s for v in value for s in _strings(v)]
    return []


def _spec_by_question() -> dict[str, dict]:
    return {s["question"]: s for s in bank.SPECS.values()}


def _request(user: str) -> tuple[object, str, list[tuple[str, str]]] | None:
    """(state, question, [(option, criterion)]) of a bridge choice request, or None when it is not one."""
    head, sep = "Record:\n", "\n\nQuestion: "
    if not user.startswith(head) or sep not in user:
        return None
    cut = user.index(sep)
    try:
        state = json.loads(user[len(head):cut])
    except ValueError:
        return None
    tail = user[cut + len(sep):]
    if "\nOptions:\n" not in tail:
        return None
    question, block = tail.split("\nOptions:\n", 1)
    opts = [tuple(m.groups()) for m in re.finditer(r"^[A-Z]\. ([a-z_]+)(?:: (.*))?$", block, re.M)]
    return state, question, [(o, c or "") for o, c in opts]


def refusals_of_request(user: str, specs: dict[str, dict], override: dict[str, str] | None = None) -> list[str]:
    parsed = _request(user)
    if parsed is None:
        return []
    _, question, options = parsed
    spec = specs.get(question)
    if spec is None:
        return ["question not the generator's"]
    want = {**spec["options"], bank.UNCLEAR: UNCLEAR_TEXT, **(override or {})}
    if any(want.get(o) != c for o, c in options):
        return ["options not the spec's"]
    return []


def _row_texts(row: dict) -> list[str]:
    if row.get("kind") == "item":
        return [m["content"] for r in row.get("rows", []) for m in r["prompt"]]
    return [m["content"] for m in row.get("messages", []) if isinstance(m.get("content"), str)]



def check(path):
    hashes=json.loads(gzip.decompress((HERE/"exclusions.json.gz").read_bytes()))
    whole,runs=set(hashes["whole"]),set(hashes["runs"])
    digest=lambda text:hashlib.sha256(text.encode()).hexdigest()
    rows=[json.loads(line) for line in path.read_bytes().splitlines()]
    refused=0
    for row in rows:
        bad="judge/teacher/" in row.get("id","")
        for text in _row_texts(row):
            bad |= bool(refusals_of_request(text,_spec_by_question()))
            parsed=_request(text)
            for s in [text,*(_strings(parsed[0]) if parsed else [])]:
                words=bank.norm(s).split()
                if not words: continue
                windows=[" ".join(words[i:i+8]) for i in range(len(words)-7)]
                bad |= digest(" ".join(words)) in whole or sum(digest(u) in runs for u in windows)>len(windows)/2
        refused+=bool(bad)
    print(json.dumps({"rows":len(rows),"refused":refused}))
    return int(bool(refused))
if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("command",choices=["check"])
    p.add_argument("--sft",type=Path,required=True)
    raise SystemExit(check(p.parse_args().sft))
