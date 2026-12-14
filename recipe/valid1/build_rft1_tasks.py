#!/usr/bin/env python3
"""Build clean split=='train' RFT-1 task prompt manifest (ZERO dev/heldout/probe/1017 overlap)."""
from __future__ import annotations

import collections
import hashlib
import json
import os
import subprocess
import sys
from pathlib import Path

DOSE3_WT = Path(__file__).resolve().parents[2]  # the checkout: recipe/, worlds/, halo_env/
for sub in ("worlds", "halo_env", "bridge", "recipe"):
    p = str(DOSE3_WT / sub)
    if p not in sys.path:
        sys.path.insert(0, p)

import clean_rows as cr  # noqa: E402
import filter_write_rows as fwr  # noqa: E402
import halo_worlds  # noqa: E402
import runtime_options as rtopts  # noqa: E402
from halo_env import js_surface  # noqa: E402
from halo_env.prompt import TaskSpec, ToolSpec  # noqa: E402
from halo_worlds import compose  # noqa: E402


def _tool_specs(tools) -> tuple[ToolSpec, ...]:
    return tuple(
        ToolSpec(
            name=t.name,
            description=getattr(t, "description", "") or "",
            parameters=t.parameters,
            returns=getattr(t, "returns", None),
            effect=getattr(t, "effect", "write"),
        )
        for t in tools
    )


def _load_para_strings(commit: str, relpath: str) -> set[str]:
    raw = subprocess.check_output(["git", "-C", str(DOSE3_WT), "show", f"{commit}:{relpath}"])
    data = json.loads(raw)
    out: set[str] = set()
    def rec(x):
        if isinstance(x, str) and len(x) >= 20:
            out.add(x)
        elif isinstance(x, dict):
            for v in x.values():
                rec(v)
        elif isinstance(x, list):
            for v in x:
                rec(v)
    rec(data)
    return out


def main() -> int:
    out_dir = Path(os.environ.get("RFT1_OUT", "rft1-build"))
    out_dir.mkdir(parents=True, exist_ok=True)
    out_jsonl = out_dir / "rft1_tasks.jsonl"

    tasks: list[dict] = []

    # 1. halo_worlds core split=='train' (20 families x 4 seeds = 80 tasks; disjoint from local Part A seeds 901..912)
    core_train = [f for f in halo_worlds.families() if getattr(f, "split", None) == "train"]
    assert len(core_train) == 20, f"expected 20 core train families, got {len(core_train)}"
    for fam in core_train:
        tools = _tool_specs(fam.tools)
        is_judged = bool(getattr(fam, "questions", None))
        for sd in (201, 202, 203, 204):
            inst = fam.sample(sd)
            spec = TaskSpec(
                family_id=fam.id,
                request=fam.task,
                inputs=inst.inputs,
                input_schema=fam.input_schema,
                output_schema=fam.output_schema,
                tools=tools,
                app=fam.app,
            )
            tasks.append({
                "task_id": f"core/{fam.id}/s{sd}",
                "bucket": "core_judged" if is_judged else "core_plumbing",
                "family_id": fam.id,
                "app": fam.app,
                "seed": sd,
                "k_samples": 8,
                "messages": [
                    {"role": "system", "content": js_surface.JS_SYSTEM_PROMPT},
                    {"role": "user", "content": js_surface.render_js_user_prompt(spec)},
                ],
            })

    # 2. halo_worlds.compose split=='train' (120 plumbing + 108 judged = 228 tasks)
    by_tpl_plumb: dict[str, list] = collections.defaultdict(list)
    comp_judged = []
    for fam in compose.families():
        assert getattr(fam, "split", None) == "train", f"non-train compose family: {fam.id}"
        if getattr(fam, "questions", None):
            comp_judged.append(fam)
        else:
            tpl = fam.id.split("__", 1)[0]
            by_tpl_plumb[tpl].append(fam)

    selected_plumb = []
    for tpl in sorted(by_tpl_plumb.keys()):
        fams = sorted(by_tpl_plumb[tpl], key=lambda f: f.id)
        selected_plumb.extend(fams[:2])  # 2 per template x 60 templates = 120

    for idx, fam in enumerate(selected_plumb):
        sd = 301 + idx
        inst = fam.sample(sd)
        spec = TaskSpec(
            family_id=fam.id,
            request=fam.task,
            inputs=inst.inputs,
            input_schema=fam.input_schema,
            output_schema=fam.output_schema,
            tools=_tool_specs(fam.tools),
            app=fam.app,
        )
        tasks.append({
            "task_id": f"compose_plumb/{fam.id}/s{sd}",
            "bucket": "compose_plumbing",
            "family_id": fam.id,
            "app": fam.app,
            "seed": sd,
            "k_samples": 8,
            "messages": [
                {"role": "system", "content": js_surface.JS_SYSTEM_PROMPT},
                {"role": "user", "content": js_surface.render_js_user_prompt(spec)},
            ],
        })

    for idx, fam in enumerate(sorted(comp_judged, key=lambda f: f.id)):
        sd = 501 + idx
        inst = fam.sample(sd)
        spec = TaskSpec(
            family_id=fam.id,
            request=fam.task,
            inputs=inst.inputs,
            input_schema=fam.input_schema,
            output_schema=fam.output_schema,
            tools=_tool_specs(fam.tools),
            app=fam.app,
        )
        tasks.append({
            "task_id": f"compose_judged/{fam.id}/s{sd}",
            "bucket": "compose_judged",
            "family_id": fam.id,
            "app": fam.app,
            "seed": sd,
            "k_samples": 8,
            "messages": [
                {"role": "system", "content": js_surface.JS_SYSTEM_PROMPT},
                {"role": "user", "content": js_surface.render_js_user_prompt(spec)},
            ],
        })

    # 3. Synthetic runtime_options (6 apps x 6 fresh seeds 7000..7005 = 36 tasks, K=16)
    for j in range(6):
        for t in rtopts.TEMPLATES:
            sd = 7000 + j
            tk = rtopts.task_of(t, sd)
            spec = rtopts.spec_of(tk)
            tasks.append({
                "task_id": f"rtopts/{tk['family_id']}",
                "bucket": "runtime_options",
                "family_id": tk["family_id"],
                "app": tk["app"],
                "seed": sd,
                "template_app": t[0],
                "k_samples": 16,
                "messages": [
                    {"role": "system", "content": js_surface.JS_SYSTEM_PROMPT},
                    {"role": "user", "content": js_surface.render_js_user_prompt(spec)},
                ],
            })

    # 4. Synthetic filter_write (6 apps x 6 fresh seeds 8000..8005 = 36 tasks, K=16)
    for j in range(6):
        for t in fwr.TEMPLATES:
            sd = 8000 + j
            tk = fwr.task_of(t, sd)
            spec = fwr.spec_of(tk)
            tasks.append({
                "task_id": f"filter_write/{tk['family_id']}",
                "bucket": "filter_write",
                "family_id": tk["family_id"],
                "app": tk["app"],
                "seed": sd,
                "template_app": t[0],
                "k_samples": 16,
                "messages": [
                    {"role": "system", "content": js_surface.JS_SYSTEM_PROMPT},
                    {"role": "user", "content": js_surface.render_js_user_prompt(spec)},
                ],
            })

    # Fail-closed clean-room audit on all prompts!
    p1017 = _load_para_strings("4c9933bc9", "worlds/halo_worlds/compose/paraphrases.json")
    pds = _load_para_strings("4c9933bc9", "worlds/halo_worlds/compose/paraphrases.deepseek-v4-flash.json")
    hits_1017 = hits_ds = hits_kw = 0
    for row in tasks:
        txt = "\n".join(m["content"] for m in row["messages"])
        low = txt.lower()
        if any(s in txt for s in p1017):
            hits_1017 += 1
        if any(s in txt for s in pds):
            hits_ds += 1
        if "deepseek" in low or "1017" in low:
            hits_kw += 1
    assert hits_1017 == 0 and hits_ds == 0 and hits_kw == 0, f"dirty prompts: {hits_1017}, {hits_ds}, {hits_kw}"

    out_jsonl.write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in tasks), encoding="utf-8")
    sha = hashlib.sha256(out_jsonl.read_bytes()).hexdigest()
    by_bucket = dict(collections.Counter(r["bucket"] for r in tasks))
    total_samples = sum(r["k_samples"] for r in tasks)
    meta = {
        "tasks": len(tasks),
        "total_samples": total_samples,
        "by_bucket": by_bucket,
        "sha256": sha,
        "hits_1017": hits_1017,
        "hits_ds": hits_ds,
        "hits_kw": hits_kw,
    }
    (out_dir / "tasks_manifest.json").write_text(json.dumps(meta, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(meta, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
