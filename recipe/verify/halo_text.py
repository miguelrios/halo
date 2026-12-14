"""Halo's own text-SFT data path on CPU, as ``scripts/training/sft.py`` runs it before the trainer, for checks that
measure what a packed training file trains (packcheck.py, r4dose.py). No model is loaded and no GPU is used.

``HaloText(config)`` parses the SFT yaml with Halo's parser and loads the pinned revision's tokenizer (with the yaml's
chat template) and model config. ``load`` reads JSONL files with Halo's ``load_datasets``; ``prepare`` runs
``_prepare_text_data`` (the chat-template tokenize, ``coordinated_pack`` and ``select_data_collator``); ``tokenize_row``
is the same per-row tokenizer ``prepare`` maps, and ``trained`` counts the tokens the collator leaves unmasked in one
row.

Two things differ from the GPU image, both reported in ``cpu_differences``: the CPU venv lacks the GPU-only optimizer
package ``gram_newton_schulz`` (stubbed so the script imports; nothing here calls it), and the linear-attention kernels
(``causal_conv1d``, ``fla``) Halo requires before it packs Qwen3.8. Their availability is set to the image's after
checking that recipe/runtime_lock.json pins both at or above Halo's floor. The processor's video half needs
torchvision, so the tokenizer is loaded directly from the same repo files. Needs HALO_ROOT.
"""

from __future__ import annotations

import importlib.abc
import importlib.machinery
import importlib.util
import json
import os
import sys
import types
from pathlib import Path

WORK = Path(__file__).resolve().parents[2]
RECIPE = WORK / "recipe"
LOCK = RECIPE / "runtime_lock.json"
STUBS = {"gram_newton_schulz"}  # GPU-only optimizer package; scripts/training/sft.py imports it via the trainer
FLA_FLOOR = (0, 2, 2)  # halo/models/segment_markers.py GDN_SEGMENT_AWARE_BACKENDS: "fla>=0.2.2"
LABEL_IGNORE = -100


class _Stub(importlib.abc.MetaPathFinder, importlib.abc.Loader):
    def __init__(self):
        self.made: list[str] = []

    def find_spec(self, name, path, target=None):
        return importlib.machinery.ModuleSpec(name, self, is_package=True) if name.split(".")[0] in STUBS else None

    def create_module(self, spec):
        module = types.ModuleType(spec.name)
        module.__path__, module.__file__ = [], f"<stub {spec.name}>"

        def attr(name):
            if name.startswith("__"):
                raise AttributeError(name)
            return type(name, (), {})

        module.__getattr__ = attr
        self.made.append(spec.name)
        return module

    def exec_module(self, module):
        pass


def _load(name: str, path: Path):
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def _version(text: str) -> tuple[int, ...]:
    return tuple(int("".join(c for c in part if c.isdigit()) or 0) for part in text.split(".")[:3])


def _walk(obj):
    if isinstance(obj, dict):
        for key, value in obj.items():
            if isinstance(value, str):
                yield key, value
            else:
                yield from _walk(value)
    elif isinstance(obj, list):
        for value in obj:
            yield from _walk(value)


class HaloText:
    def __init__(self, config: Path):
        halo = Path(os.environ["HALO_ROOT"])
        for p in (str(RECIPE), str(halo)):
            if p not in sys.path:
                sys.path.insert(0, p)
        self.stub = next((f for f in sys.meta_path if isinstance(f, _Stub)), None)
        if self.stub is None:
            self.stub = _Stub()
            sys.meta_path.append(self.stub)
        from transformers import AutoConfig, AutoTokenizer, GenerationConfig
        from trl import SFTConfig

        import halo.models.segment_markers as markers
        from halo.configs.parallelism_arguments import ParallelismArguments
        from halo.configs.script_arguments import ModelArguments
        from halo.configs.sft import SFTScriptArguments
        from halo.data.pipeline.text_rows import build_chat_row_processor, text_render_kwargs
        from halo.data.turn_markers import resolve_eos_token_ids
        from halo.model_loading.tokenizer_setup import load_chat_template, set_run_chat_template

        self.problems: list[str] = []
        self.config_path = Path(config)
        parse = _load("check_configs", WORK / "halo_env" / "scripts" / "check_configs.py").parse
        self.args, self.sft, self.model_args, self.dist = parse(
            self.config_path, (SFTScriptArguments, SFTConfig, ModelArguments, ParallelismArguments))
        a, s, m, d = self.args, self.sft, self.model_args, self.dist
        self.shape = {"packing": s.packing, "packing_strategy": s.packing_strategy, "padding_free": s.padding_free,
                      "tree_packing": a.tree_packing, "train_on_completions_only": a.train_on_completions_only,
                      "attn_implementation": m.attn_implementation, "max_length": s.max_length,
                      "context_parallel_size": d.context_parallel_size,
                      "pipeline_parallel_size": d.pipeline_parallel_size}

        pins = {name: v for name, v in _walk(json.loads(LOCK.read_text()))
                if name in ("causal-conv1d", "flash-linear-attention")}
        if set(pins) != {"causal-conv1d", "flash-linear-attention"} or _version(pins["flash-linear-attention"]) < FLA_FLOOR:
            self.problems.append(f"runtime_lock.json must pin causal-conv1d and flash-linear-attention>=0.2.2: {pins}")
        self.lock = pins
        markers.GDN_SEGMENT_AWARE_BACKENDS = tuple((name, lambda: True) for name, _ in markers.GDN_SEGMENT_AWARE_BACKENDS)

        rev = m.model_revision
        self.tokenizer = AutoTokenizer.from_pretrained(m.model_name_or_path, revision=rev)
        cwd = os.getcwd()
        os.chdir(WORK)  # chat_template is a path from the launch directory
        try:
            set_run_chat_template(self.tokenizer, load_chat_template(a.chat_template))
        finally:
            os.chdir(cwd)
        self.model_config = AutoConfig.from_pretrained(m.model_name_or_path, revision=rev)
        for c in {id(self.model_config): self.model_config,
                  id(self.model_config.get_text_config()): self.model_config.get_text_config()}.values():
            c._attn_implementation = m.attn_implementation  # as the policy load sets it
        self.generation = GenerationConfig.from_pretrained(m.model_name_or_path, revision=rev)
        if markers.find_unmarked_sequence_mixer(self.model_config) is not None:
            self.problems.append("Halo finds a sequence mixer no segment marker reaches: "
                                 f"{markers.find_unmarked_sequence_mixer(self.model_config)}")
        self.sft_script = _load("halo_sft_script", halo / "scripts" / "training" / "sft.py")
        eos = resolve_eos_token_ids(self.tokenizer, self.model_config, self.generation)
        # The same processor prepare_chat_text_split maps (halo/entrypoints/data_setup.py).
        self.tokenize_row = build_chat_row_processor(
            tokenizer=self.tokenizer, max_length=s.max_length, eos_token_ids=eos, **text_render_kwargs(a))
        self.collator = None

    @property
    def cpu_differences(self) -> dict:
        return {"stubbed": list(self.stub.made), "kernels": "causal_conv1d and fla availability set to the image's",
                "tokenizer": "AutoTokenizer from the processor's repo files"}

    def load(self, paths: list[Path], test_size=None):
        from halo.data.sources.loading import load_datasets

        return load_datasets([str(p) for p in paths], self.args.test_size if test_size is None else test_size, None,
                             conversation_field=self.args.conversation_field,
                             template_columns={"tools_field": self.args.tools_field})

    def prepare(self, ds):
        """``(train packs, eval packs, collator)``, as Halo's SFT script builds them."""
        parallel = types.SimpleNamespace(is_cp_mode=False, cp_size=1, pp_size=1)
        train, evaluation, _, collator = self.sft_script._prepare_text_data(
            ds, None, self.args, self.sft, self.model_args, self.tokenizer, self.tokenizer, parallel,
            self.model_config, self.generation)
        self.collator = collator
        return train, evaluation, collator

    def kept(self, tokenized: dict) -> bool:
        from halo.data.pipeline.rejected_rows import is_valid_example

        return is_valid_example(tokenized)

    def trained(self, input_ids: list[int]) -> int:
        """Tokens the collator leaves unmasked in a pack holding this row alone (its masking is per row: packcheck)."""
        batch = self.collator([{"input_ids": list(input_ids), "seq_lengths": [len(input_ids)]}])
        return int((batch["labels"] != LABEL_IGNORE).sum())
