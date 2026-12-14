"""Fit-slot trainer for twin-margin-cpo: the CW-parent LoRA on the twin objective (``twin_loss``), one GPU.

Halo's ``halo launch sft`` trains token cross-entropy on packed rows and cannot express a loss that compares two rows,
so this loop is the twin pilot's own. It runs inside the fit slot (``twin_modal.fit_remote``) on CW loaded through
Halo's adapter loader, and on CPU in the tests on a tiny random Qwen3.5 of the same code path.

- **Twins.** ``build_twins`` pairs each open trained row with the definite row of the same pair at the same rotation.
  Both prompts must carry the identical options block (same options in the same slots); the open row's target must be
  the "unclear" option and the definite row's another option. Every trained row is in exactly one twin.
- **Steps.** Each epoch orders the twins by ``sha256(version|order|epoch|twin id)`` (ids carry no target), takes
  ``twins_per_step`` twins (14: 36 steps per epoch) per optimizer step in micro-batches of ``micro_twins`` (7, so two
  forwards per step), and spreads the retention rows over the epoch's steps by the same kind of hash. Both halves of
  a twin are always in the same micro-batch. No packing: each half is its own right-padded row, so it sees only its
  own prompt, and the answer position is its last real token (exact under right padding).
- **Rendering.** A twin half is rendered exactly as the scorer renders it (``render_prompt``: the served template,
  generation prompt, thinking off); the trained position is the last prompt token. A retention row goes through
  Halo's own SFT tokenization and completion mask (``retention_row``), so its loss is the one Halo's SFT computes for
  that row.
- **Reference.** Before the first update, CW's legal-letter log-probabilities on every definite half are read ONCE
  from the same model with the adapter disabled (bit-for-bit CW), digested into the receipt, and reused by every
  epoch (``ReferenceCache``; a second build refuses).
- **Optimizer.** AdamW (HF Trainer defaults: betas .9/.999, eps 1e-8, no weight decay), gradient-norm clip 1.0,
  linear warmup then cosine to zero (HF's ``get_cosine_schedule_with_warmup``). Seed, LoRA init digest, schedule
  digest and reference digest are in the receipt, with the loss curve and the adapter digest.
- **Preflight (guard b).** After 3 real optimizer steps, the measured rate projects the whole fit and the attempt;
  a projection over the cap or the slot TTL, or a peak memory over 76 GB, is BUDGET-STOP before step 4.
- **Stops.** A non-finite loss or the slot deadline is INCOMPLETE: stop before the next update, no retry, nothing
  saved.
"""
from __future__ import annotations

import hashlib
import json
import math
import re
import time
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Callable

import torch

import drift  # prompt_ids: apply_chat_template's ids (BatchEncoding is a UserDict, not a dict)
import twin_control as tc
import twin_rule as tr
import twin_loss as tl

VERSION = "twin-v1"
LETTERS = "ABCD"
TARGETS = ("q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj")


class TwinRefused(ValueError):
    """The trained rows do not form twins: nothing trains."""


@dataclass(frozen=True)
class TrainCfg:
    epochs: int = 3
    learning_rate: float = 1.0e-4
    warmup_steps: int = 2
    twins_per_step: int = 14  # pairs per optimizer step: 36 steps per epoch over 504 twins
    micro_twins: int = 7  # pairs per forward; 2 forwards per step
    seed: int = 42
    lora_r: int = 64
    lora_alpha: int = 128
    targets: tuple[str, ...] = TARGETS
    max_grad_norm: float = 1.0
    ref_batch: int = 8
    gradient_checkpointing: bool = True
    loss: tl.LossCfg = field(default_factory=tl.LossCfg)


def h(*parts) -> str:
    return hashlib.sha256("|".join(str(p) for p in parts).encode()).hexdigest()


# ---------------------------------------------------------------------------------------------------- twins

_OPTION = re.compile(r"^([A-D])\. (.*)$", re.M)


def options_block(prompt: list[dict]) -> str:
    user = [m for m in prompt if m["role"] == "user"]
    if not user or "\nOptions:\n" not in user[-1]["content"]:
        raise TwinRefused("a prompt has no options block")
    c = user[-1]["content"]
    return c[c.rindex("\nOptions:\n"):]


def build_twins(trained: list[dict]) -> list[dict]:
    """The manifest's trained rows (id, half, rotation, gold_letter, messages) as twins, sorted by id."""
    rows = {r["id"]: r for r in trained}
    if len(rows) != len(trained):
        raise TwinRefused("duplicate trained row ids")
    twins, used = [], set()
    for r in trained:
        pair, kind = r["half"].rsplit("/", 1)
        if kind not in ("O", "D"):
            raise TwinRefused(f"{r['id']}: half kind {kind!r} is neither O nor D")
        if r["id"] != f"{r['half']}/r{r['rotation']}":
            raise TwinRefused(f"{r['id']}: id is not <half>/r<rotation>")
        if r["messages"][-1] != {"role": "assistant", "content": r["gold_letter"]}:
            raise TwinRefused(f"{r['id']}: the assistant turn is not the gold letter")
        if kind == "D":
            continue
        did = f"{pair}/D/r{r['rotation']}"
        d = rows.get(did)
        if d is None:
            raise TwinRefused(f"{r['id']}: no definite row {did}")
        po, pd = r["messages"][:-1], d["messages"][:-1]
        block = options_block(po)
        if block != options_block(pd) or po[0] != pd[0]:
            raise TwinRefused(f"{r['id']}: the twin's halves differ in system prompt or options block")
        opts = _OPTION.findall(block)
        labels = [lab for lab, _ in opts]
        k = len(labels)
        if labels != list(LETTERS[:k]) or k not in (3, 4):
            raise TwinRefused(f"{r['id']}: option letters {labels}")
        u, dd = LETTERS.index(r["gold_letter"]), LETTERS.index(d["gold_letter"])
        if u >= k or dd >= k or u == dd:
            raise TwinRefused(f"{r['id']}: targets u={u} d={dd} at arity {k}")
        if not opts[u][1].startswith("unclear:") or opts[dd][1].startswith("unclear:"):
            raise TwinRefused(f"{r['id']}: the open target is not the unclear option, or the definite target is")
        twins.append({"id": f"{pair}/r{r['rotation']}", "pair": pair, "rotation": r["rotation"], "arity": k,
                      "u": u, "d": dd, "open": r["id"], "def": did, "open_prompt": po, "def_prompt": pd})
        used |= {r["id"], did}
    if used != set(rows):
        raise TwinRefused(f"{len(set(rows) - used)} trained rows are in no twin")
    return sorted(twins, key=lambda t: t["id"])


# ---------------------------------------------------------------------------------------------------- trained file

PARTS = ("twin", "retention")


def trained_file(trained: list[dict], retention: list[dict]) -> bytes:
    """The exact rows a fit trains on, as one JSONL file: calib's trained rows (both halves of every twin) sorted by
    id, then the retention rows in the rule's order, each line the row with ``part`` added. The fit slot writes these
    bytes to its volume and trains on what it reads back from that file; its receipt's ``rows_sha256`` is that file's
    sha256 (lane-h2's screen_export refuses rows whose file sha is not the fit receipt's)."""
    lines = [dict(r, part="twin") for r in sorted(trained, key=lambda r: r["id"])]
    lines += [dict(r, part="retention") for r in retention]
    if any("part" in r for r in trained + retention):
        raise TwinRefused("a row already carries a part key")
    return b"".join(json.dumps(x, sort_keys=True, ensure_ascii=False, separators=(",", ":")).encode() + b"\n"
                    for x in lines)


def read_trained(data: bytes) -> tuple[list[dict], list[dict], str]:
    """(twins, retention rows, sha256 of ``data``): the fit's inputs from a trained file's own bytes."""
    rows = [json.loads(x) for x in data.decode("utf-8").splitlines() if x.strip()]
    if not rows or any(not isinstance(r, dict) or r.get("part") not in PARTS for r in rows):
        raise TwinRefused("a trained file line is not a row of a known part")
    strip = lambda r: {k: v for k, v in r.items() if k != "part"}  # noqa: E731
    twins = build_twins([strip(r) for r in rows if r["part"] == "twin"])
    return twins, [strip(r) for r in rows if r["part"] == "retention"], hashlib.sha256(data).hexdigest()


def trained_from_path(path: Path) -> tuple[list[dict], list[dict], str]:
    """The fit slot's read: the file as written on the volume, hashed from its bytes, never from parsed rows."""
    return read_trained(Path(path).read_bytes())


# ---------------------------------------------------------------------------------------------------- rendering


def rule_constants() -> dict:
    return tr.constants()


def retention_source(pin: dict | None = None) -> tuple[list[dict], dict]:
    """The rule's retention rows: witness v3.1's manifest, its file sha256, its retention blob and its row count
    all as pinned (calib is judge-only and carries none)."""
    pin = pin or rule_constants()["retention"]
    path = Path(__file__).resolve().parent.parent / pin["source"]
    raw = path.read_bytes() if path.is_file() else b""
    if hashlib.sha256(raw).hexdigest() != pin["manifest_sha256"]:
        raise TwinRefused(f"{pin['source']} is not the pinned manifest {pin['manifest_sha256'][:8]}")
    ret = json.loads(raw)["retention"]
    if ret.get("blob_sha256") != pin["blob_sha256"] or len(ret.get("rows") or []) != pin["rows"]:
        raise TwinRefused(f"retention blob {str(ret.get('blob_sha256'))[:8]} with {len(ret.get('rows') or [])} rows is "
                          f"not the pinned {pin['blob_sha256'][:8]} with {pin['rows']}")
    return ret["rows"], {k: pin[k] for k in ("source", "manifest_sha256", "blob_sha256", "rows")}


def retention_row(tok, row: dict, eos_token_ids: frozenset[int], marker: str, template: str) -> tuple[list[int], list[int]]:
    """A retention row exactly as Halo's SFT trains it: ``tokenize_training_conversation`` (tools read by
    ``resolve_row_tools``: the manifests' ``"null"`` is no tools; the last turn closed at a terminator) under
    ``template``, the SFT template, named by the caller and refused unless it is the tokenizer's own chat template
    (Halo's render reads that one: a stock thinking-on template would otherwise render silently), and
    ``build_training_labels`` with the packed-SFT span policy and the assistant marker (the marker, the think block,
    the answer and its terminator are trained; everything else is -100). Returns (ids, labels)."""
    from halo.data.chat_render import tokenize_training_conversation
    from halo.data.completion_spans import PACKED_SPAN_POLICY, build_training_labels

    if not template or tok.chat_template != template:
        raise TwinRefused(f"{row.get('id')}: the tokenizer's chat template is not the SFT template the caller named")
    enc = tokenize_training_conversation(tok, row["messages"], {"messages": row["messages"], "tools": row.get("tools")},
                                         eos_token_ids, conversation_field="messages", tools_field="tools")
    ids = drift.prompt_ids(enc)
    labels = build_training_labels(torch.tensor([ids]), tok, marker, True, eos_token_ids=eos_token_ids,
                                   span_policy=PACKED_SPAN_POLICY)[0].tolist()
    if not any(x != tl.IGNORE for x in labels):
        raise TwinRefused(f"{row.get('id')}: no trained token under Halo's completion mask")
    return ids, labels


# ---------------------------------------------------------------------------------------------------- schedule


def steps_per_epoch(n_twins: int, cfg: TrainCfg) -> int:
    return math.ceil(n_twins / cfg.twins_per_step)


def schedule(twin_ids: list[str], retention_ids: list[str], cfg: TrainCfg) -> list[dict]:
    """Every optimizer step of the fit: its epoch, twin ids and retention row ids."""
    steps = []
    for e in range(cfg.epochs):
        order = sorted(twin_ids, key=lambda i: (h(VERSION, "order", e, i), i))
        chunks = [order[i:i + cfg.twins_per_step] for i in range(0, len(order), cfg.twins_per_step)]
        ret = sorted(retention_ids, key=lambda i: (h(VERSION, "retention", e, i), i))
        by_step: list[list[str]] = [[] for _ in chunks]
        for j, rid in enumerate(ret):
            by_step[j * len(chunks) // len(ret)].append(rid)
        steps += [{"epoch": e, "twins": c, "retention": r} for c, r in zip(chunks, by_step)]
    return steps


def step_tokens(st: dict, seqs: dict[str, list[int]], ret_seqs: dict, by_id: dict, cfg: TrainCfg) -> int:
    """Tokens one step forwards and backwards: each micro-batch's rows at its longest row (right padding), plus each
    retention row whole."""
    n = 0
    for j in range(0, len(st["twins"]), cfg.micro_twins):
        rows = [seqs[by_id[x][k]] for x in st["twins"][j:j + cfg.micro_twins] for k in ("open", "def")]
        n += len(rows) * max(len(r) for r in rows)
    return n + sum(len(ret_seqs[r][0]) for r in st["retention"])


def lr_at(step: int, total: int, cfg: TrainCfg) -> float:
    """HF ``get_cosine_schedule_with_warmup`` (one half cycle) at 0-based ``step``."""
    if step < cfg.warmup_steps:
        return cfg.learning_rate * step / max(1, cfg.warmup_steps)
    progress = (step - cfg.warmup_steps) / max(1, total - cfg.warmup_steps)
    return cfg.learning_rate * max(0.0, 0.5 * (1.0 + math.cos(math.pi * progress)))


# ---------------------------------------------------------------------------------------------------- forwards


def pad_batch(seqs: list[list[int]], pad_id: int, device) -> tuple[torch.Tensor, torch.Tensor]:
    n = max(len(s) for s in seqs)
    ids = torch.tensor([s + [pad_id] * (n - len(s)) for s in seqs], device=device)
    mask = torch.tensor([[1] * len(s) + [0] * (n - len(s)) for s in seqs], device=device)
    return ids, mask


def answer_logits(model, seqs: list[list[int]], pad_id: int, device) -> torch.Tensor:
    """[N, V] logits at each row's last real position, right padded (only those positions are projected)."""
    ids, mask = pad_batch(seqs, pad_id, device)
    last = torch.tensor([len(s) - 1 for s in seqs], device=device)
    keep, where = torch.unique(last, return_inverse=True)
    out = model(input_ids=ids, attention_mask=mask, logits_to_keep=keep, use_cache=False).logits
    return widen(out[torch.arange(len(seqs), device=device), where])


def widen(x: torch.Tensor) -> torch.Tensor:
    """bf16/fp16 logits to float32 for the loss; float32 and float64 stay as they are."""
    return x.float() if x.dtype in (torch.bfloat16, torch.float16) else x


def letter_tensors(twins: list[dict], letter_ids: list[int], device) -> tuple[torch.Tensor, torch.Tensor]:
    ids = torch.tensor([letter_ids] * len(twins), device=device)
    mask = torch.tensor([[j < t["arity"] for j in range(4)] for t in twins], device=device)
    return ids, mask


def letter_lp(model, twins, seqs, letter_ids, pad_id, device, batch: int, half: str = "def") -> dict[str, list[float]]:
    """Legal-letter log-probabilities on one half of every twin from ``model`` as it stands; a masked slot is -inf.
    The batches are the twins in order, ``batch`` at a time, so a half's values do not depend on the other half."""
    out = {}
    with torch.no_grad():
        for i in range(0, len(twins), batch):
            chunk = twins[i:i + batch]
            logits = answer_logits(model, [seqs[t[half]] for t in chunk], pad_id, device)
            ids, mask = letter_tensors(chunk, letter_ids, device)
            lp = tl.letter_logprobs(logits, ids, mask)
            out.update({t[half]: lp[j].tolist() for j, t in enumerate(chunk)})
    return out


def definite_letter_lp(model, twins, seqs, letter_ids, pad_id, device, batch: int) -> dict[str, list[float]]:
    return letter_lp(model, twins, seqs, letter_ids, pad_id, device, batch, "def")


class ReferenceCache:
    """CW's definite-half letter log-probabilities, read ONCE per run with the adapter disabled, digested, and reused
    by every epoch. A second build in the same run refuses (review 0525a addendum: a per-epoch rebuild breaks the cap)."""

    def __init__(self):
        self.values: dict[str, list[float]] | None = None
        self.open_values: dict[str, list[float]] | None = None
        self.receipt: dict | None = None

    def build(self, model, twins, seqs, letter_ids, pad_id, device, batch: int, with_open: bool = False) -> dict:
        """The one pass: the definite halves (the KL references), then, for the control arm only, the open halves
        (with the definites, the masses its targets are drawn from), each in its own batches."""
        if self.values is not None:
            raise TwinRefused("the CW reference was already built in this run; it is never rebuilt")
        t = time.monotonic()
        with model.disable_adapter():
            self.values = letter_lp(model, twins, seqs, letter_ids, pad_id, device, batch, "def")
            if with_open:
                self.open_values = letter_lp(model, twins, seqs, letter_ids, pad_id, device, batch, "open")
        halves = ("def", "open") if with_open else ("def",)
        self.receipt = {"rows": len(self.values), "sha256": ref_digest(self.values), "passes": 1,
                        "forward_tokens": sum(len(seqs[t[h]]) for t in twins for h in halves),
                        "s": round(time.monotonic() - t, 3)}
        if with_open:
            self.receipt.update(open_rows=len(self.open_values), open_sha256=ref_digest(self.open_values))
        return self.receipt


def ref_digest(ref: dict[str, list[float]]) -> str:
    body = {k: [None if math.isinf(x) else round(x, 6) for x in v] for k, v in sorted(ref.items())}
    return hashlib.sha256(json.dumps(body, sort_keys=True, separators=(",", ":")).encode()).hexdigest()


ARM_KEYS = ("sign", "row_open", "row_def")  # the control's own targets (review 0525a §4.2); S carries none (sign +1)


def arm_twins(twins: list[dict], targets: dict) -> list[dict]:
    """The control's twins: each with its pinned sign and its CW-drawn row labels (``twin_control``)."""
    return [dict(t, sign=targets["sign"][t["id"]], row_open=targets["row_label"][t["open"]],
                 row_def=targets["row_label"][t["def"]]) for t in twins]


def twin_batch(model, chunk: list[dict], seqs, ref, letter_ids, pad_id, device) -> dict:
    """One micro-batch: both halves of every twin in one forward."""
    logits = answer_logits(model, [seqs[t["open"]] for t in chunk] + [seqs[t["def"]] for t in chunk], pad_id, device)
    ids, mask = letter_tensors(chunk, letter_ids, device)
    n = len(chunk)
    b = {"open_logits": logits[:n], "def_logits": logits[n:],
         "ref_def_lp": torch.tensor([ref[t["def"]] for t in chunk], device=device, dtype=logits.dtype),
         "letter_ids": ids, "letter_mask": mask,
         "u": torch.tensor([t["u"] for t in chunk], device=device),
         "dstar": torch.tensor([t["d"] for t in chunk], device=device)}
    armed = {k for k in ARM_KEYS if any(k in t for t in chunk)}
    if armed and not all(k in t for t in chunk for k in ARM_KEYS):
        raise TwinRefused(f"a micro-batch mixes armed and unarmed twins ({sorted(armed)})")
    for k in sorted(armed):
        b[k] = torch.tensor([t[k] for t in chunk], device=device)
    return b


def retention_part(model, ids: list[int], labels: list[int], cfg: tl.LossCfg, device) -> torch.Tensor:
    """One retention row's weighted CE over its labelled tokens (Halo's mask), the row's token mean: the HF causal-LM
    loss Halo's SFT trainer computes for that row alone. Only positions that predict a labelled token are projected."""
    pos = [j - 1 for j, x in enumerate(labels) if x != tl.IGNORE and j > 0]
    t_ids = torch.tensor([ids], device=device)
    keep = torch.tensor(pos, device=device)
    logits = widen(model(input_ids=t_ids, logits_to_keep=keep, use_cache=False).logits)
    target = torch.tensor([[labels[p + 1] for p in pos]], device=device)
    return cfg.w_ret / cfg.n_ret * tl.retention_ce(logits, target).sum()


# ---------------------------------------------------------------------------------------------------- fit


def attach_lora(base, cfg: TrainCfg):
    from peft import LoraConfig, get_peft_model

    for c in {id(x): x for x in (base.config, getattr(base.config, "text_config", None)) if x is not None}.values():
        if hasattr(c, "use_cache"):
            c.use_cache = False  # no KV cache in training: it only adds memory toward the 76 GB ceiling
    if cfg.gradient_checkpointing:
        base.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
        base.enable_input_require_grads()
    torch.manual_seed(cfg.seed)
    pc = LoraConfig(r=cfg.lora_r, lora_alpha=cfg.lora_alpha, lora_dropout=0.0, target_modules=list(cfg.targets),
                    bias="none", task_type="CAUSAL_LM")
    return get_peft_model(base, pc)


def load_parent(path: str, device_map: str | None = None):
    """CW as the merge and the scorer read it: Halo's loader, causal LM, bf16, the full VLM (``text_only=False``), so
    the adapter's keys land under ``model.language_model.layers`` as CW stores them."""
    from halo.checkpoint.tools import adapter_merge as am

    return am.load_task_base_model(path, "causal_lm", torch.bfloat16, device_map, am.DEFAULT_NUM_LABELS, text_only=False)


LANGUAGE_LAYERS = "base_model.model.model.language_model.layers."  # CW's VLM layout under PEFT


def lora_key_problems(model) -> list[str]:
    """Why the adapter's trainable tensors are not all under CW's language-model layers (empty when they are): a
    text-only load names them ``model.layers.*``, which Halo's streaming merge onto CW cannot map, and a vision-tower
    target would train the encoder."""
    names = [n for n, p in model.named_parameters() if p.requires_grad]
    if not names:
        return ["no trainable tensors"]
    off = [n for n in names if not n.startswith(LANGUAGE_LAYERS) or "lora_" not in n]
    return [f"{len(off)} of {len(names)} trainable tensors are off {LANGUAGE_LAYERS}*, e.g. {off[0]}"] if off else []


def params_digest(model) -> str:
    """sha256 over the trainable (LoRA) tensors in name order: the init's digest before step 1."""
    hs = hashlib.sha256()
    for n, p in sorted((n, p) for n, p in model.named_parameters() if p.requires_grad):
        hs.update(n.encode())
        hs.update(p.detach().to("cpu", torch.float64).numpy().tobytes())
    return hs.hexdigest()


@dataclass(frozen=True)
class Preflight:
    """Guard (b): after ``steps`` real optimizer steps, project the fit and the attempt, and stop before the next step
    if the projection breaks the cap, the slot's own TTL, or the memory ceiling. Pricing follows review 0525a §4.6:
    the measured worst per-token rate of the preflight steps x ``rate_factor`` on every remaining step's actual
    tokens, plus ``step_allowance_s`` per step and ``save_allowance_s``; the attempt adds this slot's stop margin and
    the score slot's whole reservation, then x1.05, ceilinged."""
    steps: int = 3
    cap_h100_s: int = 4500
    max_peak_bytes: int = 76 * 10 ** 9
    rate_factor: float = 1.25
    step_allowance_s: float = 1.0
    save_allowance_s: float = 120.0
    stop_margin_s: int = 17
    score_reservation_h100_s: int = 1198  # the score TTL (1,181 s, lead change 7) + this slot's stop margin
    gpus: int = 1


def project(pf: Preflight, *, elapsed_s: float, measured: list[dict], remaining_tokens: list[int],
            ttl_s: float) -> dict:
    """The remaining steps priced at the worst per-token rate of preflight steps 2..n: step 1 carries one-off CUDA,
    allocator and checkpointing warmup (101 s against 9-11 s on the twin v2 PC), so its rate is recorded and not
    projected; its wall time stays in ``elapsed_s``, which the projection charges in full."""
    rates = [m["s"] / m["tokens"] for m in measured]
    rate = max(rates[1:] if len(rates) > 1 else rates)
    rest = sum(pf.rate_factor * rate * n + pf.step_allowance_s for n in remaining_tokens) + pf.save_allowance_s
    fit_wall = elapsed_s + rest
    attempt = math.ceil(1.05 * (pf.gpus * (fit_wall + pf.stop_margin_s) + pf.score_reservation_h100_s))
    return {"rate_s_per_token": rate, "warmup_rate_s_per_token": rates[0], "remaining_steps": len(remaining_tokens),
            "projected_fit_wall_s": round(fit_wall, 1), "projected_attempt_h100_s": attempt, "ttl_s": ttl_s,
            "cap_h100_s": pf.cap_h100_s}


def fit(model, twins: list[dict], retention: list[dict], cfg: TrainCfg, *, render_prompt: Callable,
        render_retention: Callable, letter_ids: list[int], pad_id: int, device, slot_start: float, ttl_s: float,
        out_dir: Path | None, preflight: Preflight | None = None, peak_bytes: Callable[[], int] = lambda: 0,
        clock: Callable[[], float] = time.monotonic, log: Callable = print, arm: str = "student",
        control_seed: int | None = None, processing_class=None) -> dict:
    """Train ``model`` (a PEFT model on CW) on the twins. Returns the receipt; its ``status`` is COMPLETE (adapter
    saved to ``out_dir``), INCOMPLETE (deadline or a non-finite loss: stop, no retry, nothing saved) or BUDGET-STOP
    (the preflight's projection: stop before the next step, nothing saved). A saved adapter carries
    ``processing_class`` (CW's tokenizer, as Halo's SFT saves it), which the merge's tokenizer identity check loads."""
    if out_dir is not None and processing_class is None:
        raise TwinRefused("an adapter is saved with its tokenizer: pass processing_class with out_dir")
    if arm not in ("student", "control") or (arm == "control") != (control_seed is not None):
        raise TwinRefused(f"arm {arm!r} with control seed {control_seed!r}: the student takes none, the control its own")
    if any(k in t for t in twins for k in ARM_KEYS):
        raise TwinRefused("twins arrive unarmed; the control's targets are drawn here from the CW pass")
    if cfg.loss.n_twins != len(twins) or cfg.loss.n_ret != len(retention):
        raise TwinRefused(f"loss denominators {cfg.loss.n_twins}/{cfg.loss.n_ret} are not the fit's "
                          f"{len(twins)} twins / {len(retention)} retention rows")
    deadline = slot_start + ttl_s
    rec: dict = {"version": VERSION, "arm": arm, "cfg": json.loads(json.dumps(asdict(cfg))), "twins": len(twins),
                 "retention_rows": len(retention), "status": None, "error": None, "steps": [],
                 "seed": cfg.seed, "pairs_per_step": cfg.twins_per_step, "micro_twins": cfg.micro_twins,
                 "grad_accumulation": math.ceil(cfg.twins_per_step / cfg.micro_twins)}
    seqs = {}
    for t in twins:
        seqs[t["open"]], seqs[t["def"]] = render_prompt(t["open_prompt"]), render_prompt(t["def_prompt"])
    ret_seqs = {r["id"]: render_retention(r) for r in retention}
    by_id = {t["id"]: t for t in twins}
    plan = schedule(list(by_id), list(ret_seqs), cfg)
    toks = [step_tokens(st, seqs, ret_seqs, by_id, cfg) for st in plan]
    rec.update({"steps_per_epoch": steps_per_epoch(len(twins), cfg), "total_steps": len(plan),
                "schedule_sha256": hashlib.sha256(json.dumps(plan, sort_keys=True).encode()).hexdigest(),
                "tokens": {"twin_rows": sum(len(v) for v in seqs.values()),
                           "retention": sum(len(s) for s, _ in ret_seqs.values()),
                           "retention_labelled": sum(sum(x != tl.IGNORE for x in lab) for _, lab in ret_seqs.values()),
                           "per_step": toks, "per_epoch_padded": sum(toks) // max(1, cfg.epochs)}})
    rec["lora_init_sha256"] = params_digest(model)
    model.train()
    cache = ReferenceCache()
    rec["reference"] = cache.build(model, twins, seqs, letter_ids, pad_id, device, cfg.ref_batch,
                                   with_open=arm == "control")
    ref = cache.values
    if arm == "control":
        cw_lp = {**cache.values, **cache.open_values}
        targets = tc.control_targets(twins, cw_lp, control_seed)
        twins = arm_twins(twins, targets)
        by_id = {t["id"]: t for t in twins}
        rec["control"] = {"seed": control_seed, "sha256": targets["sha256"], "cw_lp_sha256": targets["cw_lp_sha256"],
                          "directions_plus": sum(v == 1 for v in targets["pair_direction"].values()),
                          "signs_plus": sum(v == 1 for v in targets["sign"].values()),
                          "labels_equal_gold": sum(targets["row_label"][t["open"]] == t["u"] for t in twins)
                          + sum(targets["row_label"][t["def"]] == t["d"] for t in twins),
                          "targets": targets, "cw_lp": cw_lp}
    params = [p for p in model.parameters() if p.requires_grad]
    opt = torch.optim.AdamW(params, lr=cfg.learning_rate, betas=(0.9, 0.999), eps=1e-8, weight_decay=0.0)
    measured = []
    for i, st in enumerate(plan):
        if clock() > deadline:
            rec.update(status="INCOMPLETE", error=f"deadline before step {i + 1} of {len(plan)}")
            break
        if preflight is not None and i == preflight.steps:
            pj = project(preflight, elapsed_s=clock() - slot_start, measured=measured, remaining_tokens=toks[i:],
                         ttl_s=ttl_s)
            pj["peak_bytes"] = int(peak_bytes())
            rec["preflight"] = pj
            why = []
            if pj["projected_attempt_h100_s"] > preflight.cap_h100_s:
                why.append(f"projected attempt {pj['projected_attempt_h100_s']} H100-s > cap {preflight.cap_h100_s}")
            if pj["projected_fit_wall_s"] > ttl_s:
                why.append(f"projected fit {pj['projected_fit_wall_s']} s > slot TTL {ttl_s}")
            if pj["peak_bytes"] > preflight.max_peak_bytes:
                why.append(f"peak memory {pj['peak_bytes']} B > {preflight.max_peak_bytes}")
            if why:
                rec.update(status="BUDGET-STOP", error="; ".join(why))
                break
        t_step = clock()
        lr = lr_at(i, len(plan), cfg)
        for g in opt.param_groups:
            g["lr"] = lr
        parts = {"margin": 0.0, "twin": 0.0, "kl": 0.0, "retention": 0.0}
        finite = True
        for j in range(0, len(st["twins"]), cfg.micro_twins):
            chunk = [by_id[x] for x in st["twins"][j:j + cfg.micro_twins]]
            loss, p = tl.twin_objective(twin_batch(model, chunk, seqs, ref, letter_ids, pad_id, device), cfg.loss)
            if not bool(torch.isfinite(loss)):
                finite = False
                break
            loss.backward()
            for k in ("margin", "twin", "kl"):
                parts[k] += float(p[k].detach())
        for rid in st["retention"] if finite else []:
            loss = retention_part(model, *ret_seqs[rid], cfg.loss, device)
            if not bool(torch.isfinite(loss)):
                finite = False
                break
            loss.backward()
            parts["retention"] += float(loss.detach())
        if not finite:
            rec.update(status="INCOMPLETE", error=f"non-finite loss at step {i + 1}: stopped, no retry")
            opt.zero_grad(set_to_none=True)
            break
        gnorm = float(torch.nn.utils.clip_grad_norm_(params, cfg.max_grad_norm))
        opt.step()
        opt.zero_grad(set_to_none=True)
        s = clock() - t_step
        measured.append({"step": i + 1, "s": s, "tokens": toks[i]})
        row = {"step": i + 1, "epoch": st["epoch"], "lr": lr, "grad_norm": gnorm, **parts, "loss": sum(parts.values()),
               "tokens": toks[i], "s": round(s, 3), "twin_ids": st["twins"], "retention_ids": st["retention"]}
        rec["steps"].append(row)
        log(json.dumps({k: v for k, v in row.items() if k not in ("twin_ids", "retention_ids")}))
    if rec["status"] is None:
        rec["status"] = "COMPLETE" if len(rec["steps"]) == len(plan) else "INCOMPLETE"
    rec["complete"] = rec["status"] == "COMPLETE"
    rec["loss_curve"] = [r["loss"] for r in rec["steps"]]
    rec["peak_bytes"] = int(peak_bytes())
    rec["fit_s"] = round(clock() - slot_start, 1)
    if rec["complete"] and out_dir is not None:
        out_dir.mkdir(parents=True, exist_ok=False)
        model.save_pretrained(str(out_dir))
        processing_class.save_pretrained(str(out_dir))
        rec["adapter_sha256"] = {p.name: hashlib.sha256(p.read_bytes()).hexdigest()
                                 for p in sorted(out_dir.iterdir()) if p.is_file() and p.name.startswith("adapter_")}
        rec["adapter_digest"] = params_digest(model)
        rec["lora_modules"] = sum(1 for n, _ in model.named_modules() if n.endswith("lora_A.default"))
    return rec
