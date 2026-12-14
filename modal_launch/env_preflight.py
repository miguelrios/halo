"""CPU-only env-backend preflight for env GRPO (lead E-BAKE18): before the vLLM server starts, the bridge runner the
env will build (same spec and runner_kwargs) validates and dry-runs every few-shot workflow, and the js format's
compiler is present. Fails fast with each refusal's code and message instead of ~4 min of server start and a
"failed the dry run" from inside torchrun.

    python env_preflight.py '<runner_kwargs json>' [format]

Prints one ``PREFLIGHT {json}`` line; exit 0 only when every example validates and dry-runs.
"""

from __future__ import annotations

import json
import sys


def _issues(errors) -> list[str]:
    return [f"{e.get('code')}: {e.get('message')}" if isinstance(e, dict) else str(e) for e in errors or []]


def preflight(runner_kwargs: dict, fmt: str = "js", runner_spec: str = "agentrun_bridge:Runner") -> dict:
    from halo_env import backends
    from halo_env.compile_core import CompileCore
    from halo_env.prompt import load_fewshot

    core = CompileCore(runner=runner_spec, runner_kwargs=runner_kwargs, node_adapters="none:none", format=fmt)
    out: dict = {"runner": runner_spec, "runner_kwargs": runner_kwargs, "format": fmt, "examples": []}
    try:
        core.require_compiler()
        out["compiler"] = "ok"
    except Exception as error:  # noqa: BLE001 - reported, then the preflight fails
        out["compiler"] = f"{type(error).__name__}: {error}"
    runner = core.runner
    for ex in load_fewshot():
        wf = backends.attach_result_schemas(ex.workflow, {t.name: t.returns for t in ex.task.tools})
        inputs, tools = dict(ex.task.inputs), [t.name for t in ex.task.tools]
        checked = runner.validate(wf, inputs, tools=tools)
        row = {"family": ex.task.family_id, "validate": bool(checked.get("ok"))}
        if row["validate"]:
            dry = runner.dry_run(wf, inputs)
            row.update(dry_run=bool(dry.get("ok")), status=(dry.get("report") or {}).get("status"),
                       errors=_issues(dry.get("errors")))
        else:
            row.update(dry_run=False, status="invalid", errors=_issues(checked.get("errors")))
        out["examples"].append(row)
    close = getattr(runner, "close", None)
    if close:
        close()
    out["ok"] = out["compiler"] == "ok" and bool(out["examples"]) and all(r["dry_run"] for r in out["examples"])
    return out


def main(argv: list[str]) -> int:
    kwargs = json.loads(argv[1]) if len(argv) > 1 else {}
    fmt = argv[2] if len(argv) > 2 else "js"
    out = preflight(kwargs, fmt)
    print("PREFLIGHT " + json.dumps(out), flush=True)
    return 0 if out["ok"] else 1


if __name__ == "__main__":
    sys.exit(main(sys.argv))
