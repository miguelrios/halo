"""Bind the serving contract, keeping both evaluator source and native checks intact."""
import json
from pathlib import Path
import ink_service as svc
from halo_env import backends, eval as he, eval_command as ec, serving

BASE = "http://127.0.0.1:8000/v1"
VERSION = "0.34.0rc1.dev1133+g647a76866"
NAMES = dict(stock=svc.MINI, adapter="ink-adapter")
CLIENT = "ink_service:adapters"


def attest(snapshot, argv, model, weights, version):
    """The whole launch argv is separately bound. Native normalize_args only stores the first LoRA target."""
    if version != VERSION or model not in NAMES.values():
        raise ValueError("unexpected engine or route")
    spec = ec.load_spec()
    pinned = ec.pinned_facts(spec)
    pinned.update(served_model_name=model, max_model_len=32768)
    facts = ec.serving_facts(spec, argv, weights, snapshot, version, snapshot/"chat_template.jinja")
    return serving.parse(json.dumps(facts))


def options(role, mode, root, sequence, sampling, facts):
    """Parse the spec's argv without touching an item or making an HTTP request."""
    if not __debug__ or mode not in ("workflow","code") or role not in NAMES:
        raise ValueError("unexpected pass")
    if facts["served_model_name"]!=NAMES[role] or facts["vllm_version"]!=VERSION or facts["max_model_len"]!=32768:
        raise ValueError("identity mismatch")
    spec = ec.load_spec()
    name = ec.spec_eval(spec, ec.HEADLINE_EVAL, mode)
    row = spec["evals"][name]
    argv = list(row["argv"])
    tag = ("wf" if mode=="workflow" else "js") + f"-s{sampling}"
    if type(sequence) is not int or type(sampling) is not int or sampling<0:
        raise ValueError("seed type")
    for k,v in {"--model":NAMES[role],"--tag":tag,"--seed":str(sequence),
                "--chat_template_kwargs":json.dumps(svc.OFF),"--node_extra_body":json.dumps(svc.EXTRA)}.items():
        assert argv.count(k)==1
        argv[argv.index(k)+1]=v
    argv = ["--base_url",BASE,*argv,"--engine","lite","--sampling_seed",str(sampling),
            "--serving",json.dumps(facts,sort_keys=True),"--out",str(root),"--node_adapters",CLIENT,
            "--final_number_set"]
    args = he.parse_args(argv)
    assert args.sampling_seed==sampling and args.seed==sequence and args.model==NAMES[role]
    assert args.tag==tag and args.engine=="lite" and args.final_number_set and not args.first_reply_from
    assert not args.items_manifest and args.train_block is None and args.worlds=="halo_worlds"
    assert args.mode==("emit" if mode=="workflow" else "codemode")
    assert args.max_workers==16 and args.codemode_timeout==30 and args.request_timeout==300
    assert args.max_turns==2 and args.max_tokens==4096 and args.temperature==0.6
    assert args.node_adapters==CLIENT and not json.loads(args.extra_body)
    assert json.loads(args.chat_template_kwargs)==svc.OFF and json.loads(args.node_extra_body)==svc.EXTRA
    assert serving.parse(args.serving)==facts
    # Only the four serving-related metadata fields change. No check, cell, prompt, or denominator is replaced.
    row["meta_fixed"].update(node_adapters=CLIENT,judge_adapter=backends.judge_adapter_name(CLIENT,args.mode),
                             node_extra_body=args.node_extra_body,chat_template_kwargs=svc.OFF)
    spec["serving"]["pinned"]["facts"]=facts.copy()
    return spec, name, args, argv


def live(args, *, get=None):
    # One engine. vLLM may omit the context length on the LoRA card only.
    fetch = serving._get if get is None else get
    observed = {}
    def paired_get(url):
        value = fetch(url)
        if url != args.base_url.rstrip("/") + "/models":
            return value
        cards = value["data"]
        if sorted(c["id"] for c in cards) != sorted(NAMES.values()):
            raise ValueError("expected exactly the matched stock and adapter endpoints")
        by_id = {c["id"]: c for c in cards}
        base, adapter = by_id[NAMES["stock"]], by_id[NAMES["adapter"]]
        limit = base.get("max_model_len")
        declared = serving.parse(args.serving)["max_model_len"]
        if type(limit) is not int or limit != declared:
            raise ValueError("base context length missing or inconsistent")
        supplied = adapter.get("max_model_len")
        if supplied is not None and (type(supplied) is not int or supplied != limit):
            raise ValueError("adapter context length inconsistent with base")
        if adapter.get("parent") not in (None, base["id"], base.get("root")):
            raise ValueError("adapter parent inconsistent with base")
        if supplied is not None:
            return value
        observed.update(base_id=base["id"], base_max_model_len=limit, adapter_max_model_len=None)
        return dict(value, data=[dict(c, max_model_len=limit) if c is adapter else c for c in cards])

    meta={}
    he.add_serving(meta,args,get=paired_get)
    if observed:
        meta["serving_reported"]["shared_context_evidence"] = observed
    ids=meta["serving_reported"]["model_ids"]
    if sorted(ids)!=sorted(NAMES.values()):
        raise ValueError("expected exactly the matched stock and adapter endpoints")
    return meta
