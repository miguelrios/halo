#!/usr/bin/env python3
"""Write one open-model rewording of each composed family's task text into compose/paraphrases.json.

    python tools/paraphrase_composed.py --base_url http://HOST/v1 --model MODEL [--only SUBSTR] [--limit N] [--jobs N]

The key, if the endpoint needs one, comes from OPENAI_API_KEY. A family whose stored paraphrase still matches its
template is skipped, so the run is resumable. A rewording is kept only when `paraphrase.problems()` is empty; each
family gets up to --tries attempts, and the reasons for a rejection go back to the model. Use an open-weights model:
every row of this file becomes public training text.
"""
from __future__ import annotations

import argparse
import json
import os
import re
import sys
import urllib.request
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from halo_worlds import compose  # noqa: E402
from halo_worlds.compose import paraphrase  # noqa: E402

SYSTEM = """You reword task instructions for an operations team. You get one instruction and write it again in your own words.

The meaning must not change at all:
- keep every rule, condition, threshold and action, and keep the rules in the same order of precedence;
- copy every tool name, field name (words_with_underscores), quoted value such as 'needs_review', and number exactly as written;
- do not add advice, examples, or anything the original does not say; do not leave anything out.

The wording must change everywhere, including inside each rule: different sentence structure and vocabulary, written the way a different person would brief a colleague. Apart from the names and values above, do not reuse more than three or four words in a row from the original. For example "If the number of days from the order's placed_on to today is greater than max_days: cancel the order (cancel_order); decision 'expired'" can become "An order placed more than max_days days before today (compare placed_on with today) gets cancelled through cancel_order, and the decision is 'expired'". You may turn a list into prose or prose into a list, merge or split sentences, and change the order of explanation where the rule order stays clear. Start with the instruction itself: no title, no greeting, no narrator, and no sentence about who is writing or why. Plain text only: no markdown headings, bold or code fences, and no long dashes as punctuation. Reply with the reworded instruction and nothing else."""

STYLES = ("terse, clipped phrases", "full explanatory sentences, patient in tone", "formal and impersonal, third person",
          "informal, the way one would say it out loud", "compact prose paragraphs with no list")
FRAMING = re.compile(r"auditor|new hire|hand(?:ing)? ?over|trainer|trainee|\bhey\b|\bhi\b|checklist|standard operating|\bSOP\b|colleague|\bI\b|\bmy\b", re.I)


def framing(template: str, text: str) -> list[str]:
    """Words that set a scene the instruction never had (a greeting, a title, a narrator)."""
    return sorted({m.group(0).lower() for m in FRAMING.finditer(text) if m.group(0).lower() not in template.lower()})


def chat(base_url: str, model: str, messages: list, timeout: float) -> str:
    body = json.dumps({"model": model, "messages": messages, "temperature": 0.8, "max_tokens": 8192}).encode()
    headers = {"Content-Type": "application/json"}
    if os.environ.get("OPENAI_API_KEY"):
        headers["Authorization"] = f"Bearer {os.environ['OPENAI_API_KEY']}"
    req = urllib.request.Request(base_url.rstrip("/") + "/chat/completions", data=body, headers=headers)
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        return (json.load(resp)["choices"][0]["message"]["content"] or "").strip()


def reword(family, args) -> tuple[str, dict | None, list]:
    template = family.task
    style = STYLES[int(paraphrase.digest(family.id), 16) % len(STYLES)]
    messages = [{"role": "system", "content": SYSTEM},
                {"role": "user", "content": f"Register: {style}.\n\nInstruction:\n{template}"}]
    found: list = []
    for _ in range(args.tries):
        try:
            text = chat(args.base_url, args.model, messages, args.timeout)
        except Exception as exc:  # a transport failure is one lost attempt, not a lost run
            found = [f"request failed: {type(exc).__name__}"]
            continue
        text = paraphrase.clean(text)
        found = paraphrase.problems(template, text) + [f"remove the framing word {w!r}" for w in framing(template, text)]
        if not found:
            return family.id, {"text": text, "model": args.model, "template": paraphrase.digest(template)}, []
        messages = messages[:2] + [{"role": "assistant", "content": text},
                                   {"role": "user", "content": "That version cannot be used: " + "; ".join(found[:8]) + ". Write it again and fix this."}]
    return family.id, None, found


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--base_url", required=True)
    ap.add_argument("--model", required=True)
    ap.add_argument("--only", default="")
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--jobs", type=int, default=4)
    ap.add_argument("--tries", type=int, default=4)
    ap.add_argument("--timeout", type=float, default=300.0)
    ap.add_argument("--redo", action="store_true", help="replace current paraphrases too")
    ap.add_argument("--out", default=str(paraphrase.PATH))
    ap.add_argument("--drop-other-models", action="store_true",
                    help="drop every stored paraphrase another model wrote before writing (one writer per file)")
    args = ap.parse_args()

    out = Path(args.out)
    rows = json.loads(out.read_text()) if out.exists() else {}
    others = sorted({v.get("model") for v in rows.values()} - {args.model}, key=str)
    if others:  # one writer per file: another model's rows would be kept (skipped as current) or survive a failed try
        if not args.drop_other_models:
            raise SystemExit(f"{out.name} holds paraphrases by {others}, not {args.model}: rerun with --drop-other-models "
                             "to start this writer's set from none of them")
        rows = {k: v for k, v in rows.items() if v.get("model") == args.model}
        print(f"dropped every paraphrase by {others}", flush=True)
    families = {f.id: f for f in compose.composed()}
    rows = {k: v for k, v in rows.items() if k in families and v["template"] == paraphrase.digest(families[k].task)}
    todo = [f for f in families.values() if args.only in f.id and (args.redo or f.id not in rows)]
    if args.limit:
        todo = todo[:: max(1, len(todo) // args.limit)][: args.limit]
    failed = {}
    with ThreadPoolExecutor(args.jobs) as pool:
        for n, (fid, row, found) in enumerate(pool.map(lambda f: reword(f, args), todo), 1):
            if row:
                rows[fid] = row
            else:
                failed[fid] = found
            if n % 10 == 0 or n == len(todo):
                out.write_text(json.dumps(dict(sorted(rows.items())), indent=1, ensure_ascii=False) + "\n")
                print(f"{n}/{len(todo)} done, {len(failed)} without a usable rewording", flush=True)
    for fid, found in failed.items():
        print(f"FAILED {fid}: {'; '.join(found[:4])}")
    print(f"{len(rows)} of {len(families)} families have a paraphrase")
    return 1 if failed else 0


if __name__ == "__main__":
    sys.exit(main())
