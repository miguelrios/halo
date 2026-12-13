"""Structural pass receipts. Never consume success counts in this module."""
import hashlib
import json
from pathlib import Path
import ink_options as ops
from halo_env import eval_command as ec, backends

def fingerprint(items):
    # Same cross-mode fields as the selection gate. Text differs by executor.
    fields=('family_id','prompt_seed','unseen_seeds','slice')
    ids=[[row[k] for k in fields] for row in sorted(items,key=lambda row:(row['family_id'],row['prompt_seed']))]
    return hashlib.sha256(json.dumps(ids, ensure_ascii=False, sort_keys=True, separators=(",", ":")).encode() + b"\n").hexdigest()

def diag(errors, msg):
    errors.append(json.dumps(msg,ensure_ascii=False,sort_keys=True,default=str))

def defects(eps,traj):
    errors=[]
    for ident,ep in eps.items():
        # The native invalidation flags are the only episode data used here.
        missing=ident not in traj or "record" not in traj[ident]
        if ep.get("invalid") or ep.get("solved") is None or missing:
            rec=(traj.get(ident) or {}).get('record') or {}
            diag(errors,dict(id=ident,invalid=bool(ep.get("invalid")),errored=ep.get("solved") is None,
                             error=ep.get('error'),missing=missing,infrastructure=rec.get('infra_error'),
                             checks=[dict(turn=j,stage=a.get('stage'),errors=a.get('errors'),
                                          compiler_fault=a.get('compiler_fault'))
                                     for j,a in enumerate(rec.get('attempts') or [],1)
                                     if a.get('compiler_fault') or a.get('stage')=='infra_error']))
    return errors

def digest_file(path):
    h=hashlib.sha256()
    with path.open('rb') as f:
        for buf in iter(lambda:f.read(8<<20),b''):
            h.update(buf)
    return h.hexdigest()

def identity(spec,name,args,live,meta):
    expected=dict(live,model=args.model,base_url_host=ops.BASE.split('//')[1].split('/')[0],
                  seed=args.seed,sampling_seed=args.sampling_seed,final_number_set=True)
    errors=[]
    for k,v in expected.items():
        if meta.get(k)!=v:
            diag(errors,dict(field=k,expected=v,received=meta.get(k)))
    return errors

def envelope(contract,attempt,stage,role,seed,mode):
    return dict(contract=contract,attempt=attempt,stage=stage,role=role,seed=seed,mode=mode,
                items=None,stamp=None,trace=None,problems=[])

def structural(contract,attempt,role,mode,spec,name,args,live):
    """Run the unchanged checker in the container. Only this envelope leaves the worker."""
    assert args.seed in ec.FINAL_BLOCKS and args.final_number_set and args.model==ops.NAMES[role]
    assert ec.spec_eval(spec,ec.HEADLINE_EVAL,mode)==name
    row=envelope(contract,attempt,args.seed,role,args.sampling_seed,mode)
    stem=Path(args.out)/args.tag
    es=ec._evalspec()
    worlds=backends.load_worlds('halo_worlds')
    row['stamp']=digest_file(stem.with_suffix(".json"))
    row['trace']=digest_file(stem.with_suffix(".trajectories.jsonl"))
    ok,line,(meta,eps,traj)=ec.check_final(spec,args.seed,stem,worlds,es,name)
    errors=row["problems"]
    if not ok:
        errors.append(line)
        errors.extend(defects(eps,traj))
    errors.extend(identity(spec,name,args,live,meta))
    if not errors:
        row["items"]=fingerprint(es.stored_items(eps,traj,worlds))
    return row
