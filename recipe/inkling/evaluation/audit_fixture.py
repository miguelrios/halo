"""Print deterministic final-mode plans and a synthetic score without opening evaluation items."""
import argparse
import json
from pathlib import Path
import sys
from types import SimpleNamespace

p=argparse.ArgumentParser(description=__doc__)
p.add_argument("--runtime", type=Path, required=True)
p.add_argument("--wrapper", type=Path, required=True)
a=p.parse_args()
sys.path[:0]=[str(a.wrapper), *(str(a.runtime/name) for name in ("halo_env","worlds","bridge"))]
import ink_options
from halo_env import eval_command as ec

class Family:
    def __init__(self, judged):
        self.questions = ["eligible"] if judged else []
    def sample(self, seed):
        return SimpleNamespace(expected=lambda: {"writes":[1] if seed%2 else []})

def cases():
    eps, traj = {}, {}
    for i,(label,rate,solved) in enumerate([("plumbing",0.5,False),("judged",0.75,False),("plumbing",1.0,True)]):
        key=str(i)
        seeds=[10,11,12,13]
        eps[key]=dict(solved=solved,split="train",compile={"pass_rate":rate},slice="ambiguous" if i==2 else "")
        traj[key]={"record":dict(family_id=label,ambiguous=i==1,prompt_seed=i,unseen_seeds=seeds,
                   runs=[dict(seed=n,passed=j<int(4*rate)) for j,n in enumerate(seeds)])}
    return eps,traj

def main():
    plans={}
    for role,name in ink_options.NAMES.items():
        facts=dict(weights="fixture", served_model_name=name, dtype="bfloat16",max_model_len=32768,
                   chat_template_sha256="a"*64,vllm_version=ink_options.VERSION, launch_args={},sampling_defaults={})
        for mode in ("workflow","code"):
            for seed in range(12,18):
                spec,key,args,argv=ink_options.options(role,mode,Path("fixture"),17,seed,facts)
                plans[f"{role}/{mode}/{seed}"]=dict(argv=argv,fields=vars(args),mode_spec=spec["evals"][key],
                                                    serving=spec["serving"]["pinned"])
    cells=ec._evalspec().cells(*cases(),SimpleNamespace(get=lambda key: Family(key=="judged")))
    result=ec.headline(cells)
    if result != (5,8):
        raise ValueError(f"Wrong fixture headline {result}")
    print(json.dumps(dict(plans=plans,cells=cells,headline=result),sort_keys=True,default=str,separators=(",",":")))

if __name__=="__main__":
    main()
