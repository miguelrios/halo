"""Derive each tool's result schema from observed results and write halo_worlds/returns.json.

    python3.12 tools/gen_returns.py          # rewrite the file
    python3.12 tools/gen_returns.py --check  # exit 1 if the file is stale

Results are observed by running the reference solvers on fixed seeds; tools no solver calls are driven with
arguments drawn from the world's own rows. The file is generated, never edited by hand.
"""

import json
import pathlib
import random
import sys

ROOT = pathlib.Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

import halo_worlds  # noqa: E402
from halo_worlds import ToolError  # noqa: E402

TARGET = ROOT / "halo_worlds" / "returns.json"
SEEDS = range(60)
_NAMES = {str: "string", bool: "boolean", int: "integer", float: "number", type(None): "null"}


def infer(value) -> dict:
    if isinstance(value, dict):
        return {"type": "object", "properties": {k: infer(v) for k, v in value.items()}, "required": sorted(value)}
    if isinstance(value, list):
        schema = None
        for element in value:
            schema = merge(schema, infer(element))
        return {"type": "array", "items": schema or {}}
    return {"type": _NAMES[type(value)]}


def _types(schema: dict) -> list:
    kind = schema.get("type", [])
    return kind if isinstance(kind, list) else [kind]


def merge(a: dict | None, b: dict) -> dict:
    if a is None or not a:
        return b
    if not b:
        return a
    kinds = sorted(set(_types(a)) | set(_types(b)))
    out: dict = {"type": kinds[0] if len(kinds) == 1 else kinds}
    if "object" in kinds:
        pa, pb = a.get("properties", {}), b.get("properties", {})
        out["properties"] = {k: merge(pa.get(k), pb[k]) if k in pb else pa[k] for k in list(pa) + [k for k in pb if k not in pa]}
        both = [s for s in (a, b) if "object" in _types(s)]
        out["required"] = sorted(set.intersection(*(set(s.get("required", [])) for s in both)))
    if "array" in kinds:
        out["items"] = merge(a.get("items"), b.get("items", {})) if "items" in a or "items" in b else {}
    return out


def _guess_args(rng: random.Random, tool, world) -> dict:
    strings = {}
    for rows in world.tables.values():
        for row in rows:
            for key, value in row.items():
                if isinstance(value, str):
                    strings.setdefault(key, []).append(value)
    ids = strings.get("id", ["X-1"])
    args = {}
    for name, spec in tool.parameters["properties"].items():
        if name not in tool.parameters["required"] and rng.random() < 0.5:
            continue
        if "enum" in spec:
            args[name] = rng.choice(spec["enum"])
        elif spec["type"] == "integer":
            args[name] = max(spec.get("minimum", 1), rng.choice((1, 2, 5, 100)))
        elif spec["type"] == "boolean":
            args[name] = rng.random() < 0.5
        elif spec["type"] == "array":
            args[name] = []
        elif name in strings and not name.endswith("_id"):
            args[name] = rng.choice(strings[name])
        elif name.endswith("_id") or name == "id":
            stem = name[:-3]
            close = [i for i in ids if any(stem.startswith(t.rstrip("s")[:4]) for t, rows in world.tables.items() if any(r["id"] == i for r in rows))]
            args[name] = rng.choice(close or ids)
        else:
            args[name] = rng.choice(("2026-05-04", "note", "new value"))
    return args


def build() -> dict:
    out: dict = {}
    for app in halo_worlds.APPS:
        seen: dict[str, dict | None] = {name: None for name in app.tools}
        worlds = []
        for fam in app.families:
            for seed in SEEDS:
                item = fam.sample(seed)
                world = item.fresh_world()
                real = world.call

                def recording(tool, args=None, real=real):
                    result = real(tool, args)
                    seen[tool] = merge(seen[tool], infer(result))
                    return result

                world.call = recording
                fam.solve(world, item.inputs, item.oracle_judge)
                if seed < 12:
                    worlds.append(item)
        rng = random.Random(f"returns:{app.name}")
        for name in sorted(seen):  # widen what the solvers showed, and cover the tools no solver calls
            hits = 0
            for attempt in range(4000 if seen[name] is None else 400):
                world = worlds[attempt % len(worlds)].fresh_world()
                try:
                    seen[name] = merge(seen[name], infer(world.call(name, _guess_args(rng, app.tools[name], world))))
                    hits += 1
                except ToolError:
                    continue
                if hits >= 25:
                    break
            if seen[name] is None:
                raise SystemExit(f"could not get a successful call of {app.name}.{name}; extend _guess_args")
        out[app.name] = {name: seen[name] for name in sorted(seen)}
    return out


def main() -> int:
    text = json.dumps(build(), indent=1, sort_keys=True) + "\n"
    if "--check" in sys.argv:
        if not TARGET.exists() or TARGET.read_text() != text:
            print("halo_worlds/returns.json is stale; run tools/gen_returns.py", file=sys.stderr)
            return 1
        return 0
    TARGET.write_text(text)
    print(f"wrote {TARGET.relative_to(ROOT)}: {sum(len(v) for v in json.loads(text).values())} tools")
    return 0


if __name__ == "__main__":
    sys.exit(main())
