"""PACKCHECK: judge_sft's packed rows keep each training row to itself, measured on CPU through Halo's own data path.

judge_sft.yaml packs (``packing: true``, bfd, ``flash_attention_2``), so replay rows and judge rows share packed
sequences. This runs a small combined file (replay rows, then judge rows, as ``judge_rows.combine`` writes it) through
what Halo's ``scripts/training/sft.py`` runs before the trainer: the yaml parsed by Halo's parser, the real tokenizer and
model config at the pinned revision with the yaml's chat template, ``load_datasets``, then ``_prepare_text_data`` (the
chat-template tokenize, ``coordinated_pack``, and ``select_data_collator``). No model is loaded and no GPU is used.

It checks, on every collated batch:
- the collator is the one Halo selects for this config (``DataCollatorForCompletionOnlyLMWithPacking``), not TRL's;
- no ``attention_mask`` is handed over, so nothing pads one across rows;
- ``position_ids`` restart at 0 at each row's first token (the attention layers' row boundaries under flash varlen);
- ``cu_seq_lens_q``/``cu_seq_lens_k`` and ``seq_idx`` mark the same boundaries (the linear-attention layers': Qwen3.8
  has gated delta-net layers, whose conv and recurrent state cross rows without them);
- each row's first token trains nothing, and a judge row trains only its own answer turn.

Two things differ from the GPU image, both stated in the output: the CPU venv lacks the GPU-only optimizer package
``gram_newton_schulz`` (stubbed so the script imports; nothing here calls it), and the linear-attention kernels
(``causal_conv1d``, ``fla``) that Halo requires before it packs this family. Their availability is set to the image's,
after checking that recipe/runtime_lock.json pins both at or above Halo's floor; the CPU processor's video half needs
torchvision, so the tokenizer is loaded directly from the same repo files.

    HALO_ROOT=<halo checkout> python3 recipe/verify/packcheck.py   # one JSON line; exit 1 on any failed check
"""

from __future__ import annotations

import json
import sys
import tempfile
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from halo_text import RECIPE, HaloText  # noqa: E402

CONFIG = RECIPE / "qwen3.8-27b" / "judge_sft.yaml"
COLLATOR = "DataCollatorForCompletionOnlyLMWithPacking"
SHAPE = {"packing": True, "packing_strategy": "bfd", "padding_free": False, "tree_packing": False,
         "train_on_completions_only": True, "attn_implementation": "flash_attention_2", "max_length": 8192,
         "context_parallel_size": 1, "pipeline_parallel_size": 1}
TOOLS = [{"type": "function", "function": {"name": "get_weather", "description": "Current weather in a city.",
                                           "parameters": {"type": "object", "properties": {"city": {"type": "string"}},
                                                          "required": ["city"]}}}]


def sample_rows(jr) -> bytes:
    """Replay rows (plain and tool-call replies, tools offered) then one-token judge rows, as judge_sft trains them."""
    replay = []
    for i in range(8):
        if i % 2:
            call = {"id": "call_0", "type": "function",
                    "function": {"name": "get_weather", "arguments": json.dumps({"city": f"City{i}"})}}
            last = jr.message("assistant", "", [call])
        else:
            last = jr.message("assistant", f"Answer number {i}. " * (3 + i))
        replay.append({"id": f"r{i}", "source": jr.REPLAY_SOURCE, "tools": json.dumps(TOOLS),
                       "messages": [jr.message("user", f"Question {i}: the weather in City{i}?"), last]})
    judge = [{"id": f"j{i}", "source": "oracle-label", "tools": "null",
              "messages": [jr.message("system", "Answer with one option letter."),
                           jr.message("user", f"Text {i}. Is the customer leaving? A) yes B) no C) unclear"),
                           jr.message("assistant", "ABC"[i % 3])]} for i in range(12)]
    return jr.combine(jr.dumps(replay), jr.dumps(judge))


def run() -> dict:
    halo = HaloText(CONFIG)
    import judge_rows as jr
    import torch

    problems = list(halo.problems)
    shape, tokenizer, sft = halo.shape, halo.tokenizer, halo.sft
    if shape != SHAPE:
        problems.append(f"judge_sft.yaml's packing shape changed: {shape}")
    with tempfile.TemporaryDirectory() as tmp:
        path = Path(tmp) / "messages.jsonl"
        path.write_bytes(sample_rows(jr))
        train, _, collator = halo.prepare(halo.load([path]))
        if type(collator).__name__ != COLLATOR:
            problems.append(f"Halo selected {type(collator).__name__}, not {COLLATOR}")
        rows = [train[i] for i in range(len(train))]

    im_end = tokenizer.convert_tokens_to_ids("<|im_end|>")
    docs = mixed = 0
    bs = sft.per_device_train_batch_size
    for start in range(0, len(rows), bs):
        group = rows[start:start + bs]
        batch = collator(group)
        lengths = [n for row in group for n in row["seq_lengths"]]
        bounds = torch.tensor([0, *lengths]).cumsum(0)
        ids, labels = batch["input_ids"].reshape(-1), batch["labels"].reshape(-1)
        pos = batch["position_ids"].reshape(-1) if "position_ids" in batch else torch.arange(len(ids))
        where = f"batch {start // bs}"
        if "attention_mask" in batch:
            problems.append(f"{where}: an attention_mask is handed over")
        if not torch.equal(pos, torch.cat([torch.arange(n) for n in lengths])):
            problems.append(f"{where}: position_ids don't restart at 0 at every row")
        for key in ("cu_seq_lens_q", "cu_seq_lens_k"):
            if key not in batch or not torch.equal(batch[key].to(bounds.dtype), bounds):
                problems.append(f"{where}: {key} doesn't mark the row boundaries")
        seq_idx = torch.cat([torch.full((n,), k) for k, n in enumerate(lengths)])
        if "seq_idx" not in batch or not torch.equal(batch["seq_idx"].reshape(-1).to(seq_idx.dtype), seq_idx):
            problems.append(f"{where}: seq_idx doesn't number the rows")
        kinds = set()
        for k, n in enumerate(lengths):
            s, e = int(bounds[k]), int(bounds[k + 1])
            docs += 1
            if labels[s] != -100:
                problems.append(f"{where} row {k}: its first token trains")
            text = tokenizer.decode(ids[s:e])
            judge = "Answer with one option letter." in text
            kinds.add(judge)
            if judge:
                trained = ids[s:e][labels[s:e] != -100].tolist()
                answer = tokenizer.decode(trained)
                if trained[-1] != im_end or not answer.removesuffix("<|im_end|>").rstrip().endswith(("A", "B", "C")) \
                        or "Is the customer leaving" in answer:
                    problems.append(f"{where} row {k}: a judge row trains {answer!r}")
        mixed += kinds == {True, False}
    if not mixed:
        problems.append("no packed batch holds both replay and judge rows; the sample doesn't test the case")
    return {"collator": type(collator).__name__, "packed_batches": -(-len(rows) // bs), "rows": docs,
            "batches_mixing_replay_and_judge": mixed, "yaml": shape, "lock": halo.lock, "stubbed": halo.stub.made,
            "kernels": "causal_conv1d and fla availability set to the image's", "problems": problems}


if __name__ == "__main__":
    result = run()
    print(json.dumps(result))
    sys.exit(1 if result["problems"] else 0)
