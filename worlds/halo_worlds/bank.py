"""Judged texts come from two sources that never mix: hand-written ones for evaluation, model-written ones for training.

The texts in the app modules were written by hand and are test-only: dev and held-out families use them, and so does
every item of a train family whose seed is at or above `core.TRAIN_SEED_LIMIT`. Items that training may see (a train
family, a seed below the limit) draw from `banks/<app>/train_texts_<writer>.jsonl` instead (`WRITERS`, `HALO_TEXT_BANK`;
the 1017 bank by default, which may not train a released model): texts a model wrote for
a given answer, kept only when the same model, asked the question blind, gave that answer back. Each row carries its
provenance. `tools/write_train_texts.py` writes the files; nothing here calls a model.

A question registers a `spec` so the writer knows what to ask for:

    id        "<app>.<key>", also the key of its rows
    about     one line on the business the text comes from
    source    what the text is ("a message the customer sent in", "the 'statement' field of a claim")
    question  the question a judge is asked about the text
    options   {answer: criteria}
    eval      {answer: [texts]} and `unclear`: [((a, b), text)], the hand-written texts
    slots     {placeholder: sample value} for texts that are templates ("{item}")
    extra     further labels a judge answers with one of the options: {label: {"as": option, "brief": what the text says}}
    also      {second yes/no question on the same text: the label for which its answer is yes}
    only      the labels training draws, when that is not all of them (the writer writes no others)
    lengths, voices, details   the writer's brief choices, when a message's defaults do not suit the text
    slot_note what the placeholders stand for, for the writer; `all_slots`: every placeholder must occur

Not every bank text is a judged one. The scenery of a training world that an evaluation family judges elsewhere
goes through the same files: expense descriptions (`billing.expense`, judged by a dev family) and the sentences of
the shop's return policy (`orders.policy_*`, judged by a held-out family).

The hand-written texts are at version 2 and frozen. Version 1 is the state before commit 4aa2330; that commit
reworded the ambiguous texts of orders `defect` and support `churn`, the "no" texts of the bookings video question
and one inventory note, because they lacked or contradicted the fact the question turns on. Results measured before
4aa2330 refer to version 1. No text changes after a model's answers have been read.
"""
from __future__ import annotations

import json
import os
import random
import re
from pathlib import Path

ROOT = Path(__file__).with_name("banks")
# Who wrote a bank: `banks/<app>/train_texts_<writer>.jsonl`, one file per writer model. The active writer is
# HALO_TEXT_BANK when set, else the one named in the committed `banks/WRITER` file, else the writer the recorded runs
# used; a remote container that mounts the tree therefore reads the same bank without any environment. A writer whose output may not train a released model is kept
# for reproducing the record and refused by any build of training data (`require_trainable`).
WRITERS: dict[str, dict] = {
    "1017": {"model": "deepseek-ai/DeepSeek-V4.1-Flash-1017", "train": False,
             "why": "served through Fireworks AI, whose terms bar training a model on its output (owner's decision, 2026-12-09)"},
    "qwen38": {"model": "Qwen/Qwen3.8-27B", "train": True, "why": "the base model itself; its outputs are Apache-2.0"},
}
DEFAULT_WRITER = "qwen38"


class Untrainable(SystemExit):
    """A build of training data was asked to read a bank whose writer's output may not train a released model."""


def writer() -> str:
    committed = ROOT / "WRITER"
    name = os.environ.get("HALO_TEXT_BANK") or (committed.read_text().strip() if committed.exists() else DEFAULT_WRITER)
    if name not in WRITERS:
        raise SystemExit(f"HALO_TEXT_BANK={name!r} names no known writer ({', '.join(sorted(WRITERS))})")
    return name


def file_name(name: str | None = None) -> str:
    return f"train_texts_{name or writer()}.jsonl"


def require_trainable(purpose: str) -> str:
    """The active writer, or Untrainable when its output may not train a released model."""
    name = writer()
    if not WRITERS[name]["train"]:
        raise Untrainable(f"{purpose}: the {name} bank ({WRITERS[name]['model']}) may not train a released model: "
                          f"{WRITERS[name]['why']}. Set HALO_TEXT_BANK to a trainable writer "
                          f"({', '.join(k for k, v in sorted(WRITERS.items()) if v['train'])}).")
    return name


FILE = file_name()  # the writer at import; path() and rows() ask writer() each time
UNCLEAR = "unclear"
EVAL_TEXTS_VERSION = 2  # hand-written texts as of commit 4aa2330; frozen
SPECS: dict[str, dict] = {}
_ROWS: dict[str, dict[str, list]] | None = None


def register(spec: dict) -> dict:
    assert spec["id"] not in SPECS or SPECS[spec["id"]] is spec, spec["id"]
    SPECS[spec["id"]] = spec
    return spec


def labels(spec: dict) -> list[str]:
    return list(spec.get("only") or list(spec["options"]) + list(spec.get("extra", {})) + [UNCLEAR])


def norm(text: str) -> str:
    return re.sub(r"[^a-z0-9{}]+", " ", text.lower()).strip()


def eval_texts(spec: dict) -> list[str]:
    return [t for texts in spec["eval"].values() for t in texts] + [t for _, t in spec.get("unclear", ())]


def path(app: str) -> Path:
    return ROOT / app / file_name()


def rows(reload: bool = False) -> dict[str, dict[str, list]]:
    """{question id: {label: [text] or, for unclear, [((a, b), text)]}} from every app's file."""
    global _ROWS
    if _ROWS is None or reload:
        _ROWS = {}
        for file in sorted(ROOT.glob(f"*/{file_name()}")):
            for line in file.read_text().splitlines():
                row = json.loads(line)
                if row.get("model", WRITERS[writer()]["model"]) != WRITERS[writer()]["model"]:
                    raise SystemExit(f"{file}: a row written by {row['model']}, not {WRITERS[writer()]['model']}")
                item = (tuple(row["between"]), row["text"]) if row["intended"] == UNCLEAR else row["text"]
                _ROWS.setdefault(row["question"], {}).setdefault(row["intended"], []).append(item)
    return _ROWS


REPRODUCE = "HALO_REPRODUCE_RECORD"  # "1": an untrainable writer's train texts may be drawn, to reproduce a recorded run


def _train_draw(question: str) -> None:
    """Every draw for an item training may see (a train family below the seed limit), local or in a container, refuses
    an untrainable writer's bank unless HALO_REPRODUCE_RECORD=1 says the run only reproduces a recorded one."""
    if os.environ.get(REPRODUCE) != "1":
        require_trainable(f"a training-world draw ({question})")


def _no_fallback(question: str, label: str) -> None:
    """A trainable writer's bank has no text for a label: the hand-written texts are evaluation's, so stop."""
    if WRITERS[writer()]["train"]:
        raise SystemExit(f"{file_name()}: no text for {question} / {label}; a training item never falls back to the "
                         "hand-written evaluation texts")


def draw(b, rng, question: str, label: str, pool):
    """One text for `label` of a question: from the train file for an item training may see, else from `pool`.

    `pool` is the hand-written sequence for that label; a train row has the same shape, and either way exactly one
    `rng.choice` is spent, so the rest of an item does not depend on which source was used.
    """
    if getattr(b, "texts", "eval") == "train":
        _train_draw(question)
        written = rows().get(question, {}).get(label)
        if written:
            return rng.choice(written)
        _no_fallback(question, label)
        b.notes.setdefault("hand_written_texts", []).append((question, label))  # no train text yet: tests fail on this
    return rng.choice(pool)


def sample(b, rng, question: str, label: str, pool, k: int, salt: str = "") -> list:
    """`k` different texts for `label`, like `rng.sample(pool, k)`. The hand-written pick is always made, so `rng`
    is spent the same way for both sources; a train item then picks from the train file, seeded by that pick and
    `salt` (something else the item already fixed, so that few hand-written picks do not mean few train picks)."""
    picked = rng.sample(pool, k)
    if getattr(b, "texts", "eval") == "train":
        _train_draw(question)
        written = rows().get(question, {}).get(label)
        if written and len(written) >= k:
            return random.Random("|".join([question, salt, *picked])).sample(written, k)
        _no_fallback(question, label)
        b.notes.setdefault("hand_written_texts", []).append((question, label))
    return picked


def missing() -> list[tuple[str, str]]:
    """Registered (question, label) pairs with no train text, which makes train items fall back to hand-written ones."""
    have = rows()
    return [(qid, label) for qid, spec in sorted(SPECS.items()) for label in labels(spec) if not have.get(qid, {}).get(label)]
