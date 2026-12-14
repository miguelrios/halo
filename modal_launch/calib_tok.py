"""Token counting for calib-sft-v1, shared by the builder (offline), the driver (checks) and the Modal fit and score
slots, so every count comes from the same code.

- ``prompt_ids`` is ``drift.prompt_ids``: ``apply_chat_template(tokenize=True)`` returns a ``BatchEncoding`` (a
  ``UserDict``, not a ``dict``) on transformers 5.x, and ``list()`` of it would give its keys.
- ``tools_value`` normalizes a body's tools: None stays None, a list stays a list, a JSON string is decoded and must
  give a list or null. Anything else is refused, as transformers itself refuses it at render time.
- The frozen tokenizer is Qwen/Qwen3.8-27B at revision 37561816 (tokenizer files only, no weights). ``load_tokenizer``
  refuses any file whose sha256 differs from ``TOKENIZER_FILES``.

Imports at module scope are stdlib and ``drift`` (itself stdlib-only), so the slot images carry it without the
model stack.
"""
from __future__ import annotations

import hashlib
import json
import math
import os
import re
from pathlib import Path

from drift import prompt_ids  # noqa: F401  (re-exported: the one reader of tokenized encodings)

TOKENIZER_REPO = "Qwen/Qwen3.8-27B"
TOKENIZER_REVISION = "37561816e66b5b9153b1b64c10968c18c1e6f4a0"
TOKENIZER_FILES = {
    "chat_template.jinja": "af16f654968d47d09a6c604e00370b12dbc21f76456f59c9e98b82e84d9f6375",
    "merges.txt": "a9d356d7bdf1ef4949e3e748e95b8e10ad9d4e2e838eddc38a0a7b6b94d1db8d",
    "tokenizer.json": "0997f410c57a1f4e53b09e4be8f4a172d90edd9564368fb0847030937229b9f3",
    "tokenizer_config.json": "207c03c41a06a9c3b0cc527d8a56115159c1eac6b59a4ffae85b646e773d074e",
    "vocab.json": "ce99b4cb2983d118806ce0a8b777a35b093e2000a503ebde25853284c9dfa003",
}
TOKENIZER_ENV = "CALIB_TOKENIZER_DIR"
SFT_TEMPLATE_REL = "templates/qwen3.8-sft-thinking-off.jinja"  # relative to modal_launch
EST_CHARS_PER_TOKEN = 3.17
EST_TEMPLATE_TOKENS_PER_MESSAGE = 8
TOKEN_FLOOR = 64  # no calib body renders below this many tokens (the shortest is about 190)
TOKEN_SUM_TOLERANCE = 0.20  # a slot's real total must sit within 20% of the chars/3.17 estimate


class TokRefused(ValueError):
    pass


def sha256_file(p: Path) -> str:
    return hashlib.sha256(p.read_bytes()).hexdigest()


def tokenizer_problems(d: Path) -> list[str]:
    out = []
    for name, want in TOKENIZER_FILES.items():
        p = d / name
        if not p.is_file():
            out.append(f"no {name} in {d}")
        elif sha256_file(p) != want:
            out.append(f"{name} sha256 {sha256_file(p)[:12]} is not the pinned {want[:12]}")
    return out


SUMS_FILE = "SHA256SUMS"


def sums_problems(d: Path) -> list[str]:
    """The shared tokenizer directory's ``SHA256SUMS``: well formed, listing every pinned file at its pinned sum, and
    every file it lists matching its line."""
    f = d / SUMS_FILE
    if not f.is_file():
        return [f"no {SUMS_FILE} in {d}"]
    listed: dict[str, str] = {}
    for line in f.read_text().splitlines():
        if not line.strip():
            continue
        m = re.fullmatch(r"([0-9a-f]{64}) [ *]([^/\s]+)", line)
        if not m:
            return [f"{SUMS_FILE}: malformed line {line[:80]!r}"]
        listed[m.group(2)] = m.group(1)
    out = [f"{SUMS_FILE} lists {n} as {listed.get(n)!r}, not the pinned {w[:12]}"
           for n, w in TOKENIZER_FILES.items() if listed.get(n) != w]
    for n, want in listed.items():
        p = d / n
        if not p.is_file() or sha256_file(p) != want:
            out.append(f"{n} does not match its {SUMS_FILE} line")
    return out


def load_tokenizer(d: str | Path | None = None, *, sums: bool = True):
    """The frozen tokenizer from a directory holding the pinned files (``$CALIB_TOKENIZER_DIR`` by default, the shared
    read-only directory). ``sums``: the directory's ``SHA256SUMS`` is verified first (a slot loading from a model
    snapshot, which has none, passes ``sums=False`` and still checks every pinned file)."""
    from transformers import AutoTokenizer

    d = Path(d or os.environ.get(TOKENIZER_ENV) or "")
    if not str(d) or not d.is_dir():
        raise TokRefused(f"no tokenizer directory (set {TOKENIZER_ENV} to the {TOKENIZER_REPO}@{TOKENIZER_REVISION[:8]} "
                         "tokenizer files)")
    p = (sums_problems(d) if sums else []) + tokenizer_problems(d)
    if p:
        raise TokRefused("; ".join(p))
    tok = AutoTokenizer.from_pretrained(str(d))
    if not getattr(tok, "is_fast", False):
        raise TokRefused("the tokenizer did not load as a fast tokenizer")
    return tok


def sft_template(here: Path | None = None) -> str:
    return ((here or Path(__file__).resolve().parent) / SFT_TEMPLATE_REL).read_text()


def tools_value(tools):
    """None or a list. A string is JSON-decoded first (witness retention rows carry "null"); any other value, or a
    string that decodes to neither a list nor null, is refused."""
    if isinstance(tools, str):
        try:
            tools = json.loads(tools)
        except ValueError:
            raise TokRefused(f"tools string is not JSON: {tools[:40]!r}") from None
    if tools is None or isinstance(tools, list):
        return tools or None
    raise TokRefused(f"tools must be a list or null, not {type(tools).__name__}")


def render_ids(tok, template: str, messages: list[dict], tools=None, *, generation_prompt: bool = False,
               thinking_off: bool = False) -> list[int]:
    kw = {"enable_thinking": False} if thinking_off else {}
    enc = tok.apply_chat_template(messages, tools=tools_value(tools), chat_template=template, tokenize=True,
                                  add_generation_prompt=generation_prompt, **kw)
    ids = prompt_ids(enc)
    if not ids or not all(type(i) is int for i in ids):
        raise TokRefused(f"the template rendered no token ids ({ids[:3]!r})")
    return ids


def token_lengths(tok, template: str, rows: list[dict]) -> list[int]:
    """Each row's token count, prompt and completion, in row order (the packer's lengths)."""
    return [len(render_ids(tok, template, r["messages"], r.get("tools"))) for r in rows]


def halo_lengths(tok, template: str, rows: list[dict], eos_token_ids) -> list[int]:
    """Each row's token count as Halo's SFT trainer tokenizes it (``tokenize_training_conversation`` under the SFT
    template, the final turn closed at a terminator), read by ``prompt_ids``. Halo must be importable (the bake image;
    on the CPU, HALO_ROOT on the path). The slot refuses unless these equal ``token_lengths``."""
    from halo.data.chat_render import tokenize_training_conversation

    saved = tok.chat_template
    tok.chat_template = template
    try:
        out = []
        for r in rows:
            row = {"messages": r["messages"], "tools": tools_value(r.get("tools"))}
            ids = prompt_ids(tokenize_training_conversation(tok, r["messages"], row, frozenset(eos_token_ids),
                                                            conversation_field="messages", tools_field="tools"))
            if not ids or not all(type(i) is int for i in ids):
                raise TokRefused(f"{r.get('id')}: Halo's tokenization gave no token ids ({ids[:3]!r})")
            out.append(len(ids))
        return out
    finally:
        tok.chat_template = saved


def trained_tokens(tok, template: str, rows: list[dict], eos_token_ids, marker: str) -> list[list[int]]:
    """The token ids Halo's SFT trains in each row (its completion-only labels under the packed span policy, from the
    assistant marker to the terminator), in row order. Needs Halo and torch."""
    import torch
    from halo.data.completion_spans import PACKED_SPAN_POLICY, build_training_labels
    from halo.data.chat_render import tokenize_training_conversation

    saved = tok.chat_template
    tok.chat_template = template
    try:
        out = []
        for r in rows:
            row = {"messages": r["messages"], "tools": tools_value(r.get("tools"))}
            ids = prompt_ids(tokenize_training_conversation(tok, r["messages"], row, frozenset(eos_token_ids),
                                                            conversation_field="messages", tools_field="tools"))
            x = torch.tensor([ids])
            lab = build_training_labels(x, tok, marker, True, attention_mask=torch.ones_like(x),
                                        eos_token_ids=frozenset(eos_token_ids), span_policy=PACKED_SPAN_POLICY)
            out.append([i for i, v in zip(ids, lab[0].tolist()) if v != -100])
        return out
    finally:
        tok.chat_template = saved


TRAINED_SCAFFOLD = ("<|im_start|>", "assistant", "\n", "<think>", "\n\n", "</think>", "\n\n")  # the rule's 7 tokens


def mask_problems(tok, rows: list[dict], trained: list[list[int]], eos_id: int) -> list[str]:
    """Review addendum 1ca9ffdd's "one unmasked answer letter and one end token per row", as the rule reads it: every row
    trains exactly the pinned 7-token scaffold (the assistant marker and the empty thinking block the template
    writes), then exactly its own answer letter's single token, then exactly one end token, and nothing else."""
    if len(trained) != len(rows) or not trained:
        return [f"{len(trained)} label rows for {len(rows)} bodies"]
    scaffold = trained[0][:-2]
    if tuple(tok.decode([i]) for i in scaffold) != TRAINED_SCAFFOLD:
        return [f"trained scaffold {[tok.decode([i]) for i in scaffold]!r} is not the rule's {list(TRAINED_SCAFFOLD)}"]
    p = []
    for r, t in zip(rows, trained):
        letter = r["messages"][-1]["content"]
        want = tok.convert_tokens_to_ids(letter)
        if t[:-2] != scaffold or len(t) != len(scaffold) + 2 or t[-2] != want or t[-1] != eos_id \
                or t.count(eos_id) != 1 or tok.decode([t[-2]]) != letter:
            p.append(f"{r.get('id')}: trained tokens {[tok.decode([i]) for i in t]!r}")
    return p


def estimate(rows: list[dict]) -> int:
    """The offline estimate: characters / 3.17 plus 8 template tokens per message."""
    return sum(math.ceil(sum(len(m.get("content") or "") for m in r["messages"]) / EST_CHARS_PER_TOKEN)
               + EST_TEMPLATE_TOKENS_PER_MESSAGE * len(r["messages"]) for r in rows)


def length_guard(rows: list[dict], lengths: list[int]) -> list[str]:
    """The slot guard before any fit: every row at or above the floor, the total within 20% of the estimate."""
    p = []
    if len(lengths) != len(rows):
        return [f"{len(lengths)} lengths for {len(rows)} rows"]
    low = [r.get("id") for r, n in zip(rows, lengths) if not (isinstance(n, int) and n >= TOKEN_FLOOR)]
    if low:
        p.append(f"{len(low)} rows below {TOKEN_FLOOR} tokens, e.g. {low[0]}")
    est, got = estimate(rows), sum(lengths)
    if not est or abs(got - est) > TOKEN_SUM_TOLERANCE * est:
        p.append(f"real total {got} is not within {TOKEN_SUM_TOLERANCE:.0%} of the estimate {est}")
    return p


def record_tokens(tok, state: dict) -> int:
    """Tokens of a record as the bridge prints it (``json.dumps(indent=1, ensure_ascii=False)``)."""
    return len(tok.encode(json.dumps(state, ensure_ascii=False, indent=1), add_special_tokens=False))


def prompt_tokens(tok, template: str, messages: list[dict]) -> int:
    """Tokens of a rotation-0 prompt (system and user, no answer, no generation prompt) under the SFT template: the
    count both the builder and the fit slot take for a pair's delta."""
    return len(render_ids(tok, template, [m for m in messages if m["role"] != "assistant"]))
