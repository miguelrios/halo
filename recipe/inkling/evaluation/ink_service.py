"""Inkling serving side only. Import the unchanged typed client by digest."""
import hashlib
import importlib.util
import json
import sys
import threading
from collections import Counter
from pathlib import Path

HOME = Path(__file__).resolve().parent
CLIENT = "751c3b870f4328a6290ed42f9bf806f2d6bb941c6953a671189b7afccceda25d"
MANIFEST = "3fe9a21a2c7da122f27f54e6dfb75371871dc684a7e438d997770ee9468e506c"
MINI = "thinkingmachines/Inkling-2-Mini"
REV = "5703cc202c340ac1bfcaa761345d5fd4cfc1d21c"
OFF = {"reasoning_effort": "none"}
EXTRA = {"chat_template_kwargs": OFF, "return_tokens_as_token_ids": False}
_binding = None


def digest(data):
    return hashlib.sha256(data).hexdigest()


def client(path=HOME / "ink_openai.py"):
    if path.is_symlink() or digest(path.read_bytes()) != CLIENT:
        raise RuntimeError("prefill_v1 mismatch")
    spec = importlib.util.spec_from_file_location("agentrun_bridge.ink_openai", path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def specials(path):
    a=json.loads((path/'tokenizer.json').read_bytes())
    b=json.loads((path/'tokenizer_config.json').read_bytes())
    table={x['content']:int(x['id']) for x in a.get('added_tokens',[]) if x.get('special')}
    for i,x in b.get('added_tokens_decoder',{}).items():
        if x.get('special'):
            assert table.setdefault(x['content'],int(i))==int(i)
    pair={k:table.get(k) for k in ['<|message_model|>','<|content_text|>']}
    assert list(pair.values())==[200001,200004],pair
    return pair


def preflight(api, base, tokenizer, models):
    """Require all routes to agree before any writer call. Tokenize only."""
    if not __debug__ or sys.flags.optimize or not models or len(set(models)) != len(models):
        raise RuntimeError("strict execution and nonempty distinct routes required")
    ids = specials(tokenizer)
    if list(ids) != list(api.INKLING_HEADER):
        raise RuntimeError("tokenizer labels changed")
    for model in models:
        result = api._post(base.removesuffix("/v1"), {
            "model": model, "prompt": "".join(ids), "add_special_tokens": False,
        }, "EMPTY", 30, path="/tokenize")
        if result["tokens"] != list(ids.values()):
            raise RuntimeError("served tokenizer differs from public tokenizer")
    return ids


def bind(api, base, model, ids):
    global _binding
    if _binding is not None:
        raise RuntimeError("a pass is still bound")
    counts = Counter()
    lock = threading.Lock()
    opts = dict(api_key="EMPTY", extra_body=EXTRA)
    node = api.openai_run_node(base, model, **opts)
    judge = api.openai_run_judge(base, model, logprobs=True, tokenizer_specials=ids, fallback="text",
                                top_logprobs=20, **opts)

    def counted(request):
        with lock:
            counts["asked"] += len(request["questions"])
        try:
            result = judge(request)
        except Exception:
            with lock:
                counts["failed_groups"] += 1
            raise
        with lock:
            counts["answered"] += len(result["answers"])
            counts["uncalibrated"] += sum(s == "uncalibrated" for s in result.get("confidence_source", {}).values())
        return result

    _binding = node, counted
    return counts


def adapters():
    if _binding is None:
        raise RuntimeError("no verified route bound")
    return _binding


def unbind():
    global _binding
    _binding = None
