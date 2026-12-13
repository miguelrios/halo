"""Reproduce the released training prompts from their family, world seed and Qwen bank."""
import gzip
import hashlib
import json
import os
import sys
from collections import defaultdict
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path[:0] = [str(HERE / 'worlds'), str(HERE / 'recipe'), str(HERE.parents[2] / 'halo_env')]
os.environ['HALO_TEXT_BANK'] = 'qwen38'
from halo_worlds import bank, compose, families
from halo_env.js_surface import JS_SYSTEM_PROMPT, render_js_user_prompt
from halo_env.prompt import TaskSpec, ToolSpec
import filter_write_rows
import runtime_options

def render(task, catalog):
    kind = task['bucket']
    if kind in ('runtime_options', 'filter_write'):
        module = runtime_options if kind == 'runtime_options' else filter_write_rows
        template = next(t for t in module.TEMPLATES if t[0] == task['template_app'])
        spec = module.spec_of(module.task_of(template, task['seed']))
    else:
        family = catalog[task['family_id']]
        tools = tuple(ToolSpec(name=t.name, description=getattr(t, 'description', '') or '',
                               parameters=t.parameters, returns=getattr(t, 'returns', None),
                               effect=getattr(t, 'effect', 'write')) for t in family.tools)
        spec = TaskSpec(family_id=family.id, request=family.task,
                        inputs=family.sample(task['seed']).inputs, input_schema=family.input_schema,
                        output_schema=family.output_schema, tools=tools, app=family.app)
    return JS_SYSTEM_PROMPT, render_js_user_prompt(spec)

def main():
    bank.require_trainable('prompt reconstruction')
    catalog = {f.id:f for f in [*compose.families('train'), *families('train')]}
    buf = gzip.decompress((HERE / 'tasks.jsonl.gz').read_bytes())
    if hashlib.sha256(buf).hexdigest() != '0c766f96b07a93bea8a2be60be96e15f94e260e7bd23fc5cc5d3a6a2e4b6bba1':
        raise ValueError('Filtered task pool changed')
    index = defaultdict(set)
    for task in map(json.loads, buf.splitlines()):
        key = render(task, catalog)
        if tuple(turn['content'] for turn in task['messages']) != key:
            raise ValueError('A task differs from its canonical Qwen-bank rendering')
        index[key].add(task['task_id'])
    data = HERE.parent / 'data'
    rows = (data / 'training.jsonl').read_bytes()
    if hashlib.sha256(rows).hexdigest() != '9c871cf098568835610f9dc894e748812dfa5c8c4614044d231bb33e2650dbc5':
        raise ValueError('Training rows changed')
    used = set()
    for row in map(json.loads, rows.splitlines()):
        system, user, assistant = row['messages']
        ids = index[(system['content'], user['content'])]
        if len(ids) != 1 or assistant['role'] != 'assistant':
            raise ValueError('A training conversation cannot be bound to one task')
        used.update(ids)
    if len(used) != len(rows.splitlines()) or len(used) != 563:
        raise ValueError('The published set must contain exactly 563 distinct training tasks')
    print('742 task frames reconstructed; 563/563 training inputs reproduced')

if __name__ == '__main__':
    main()
