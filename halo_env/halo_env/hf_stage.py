"""Stage a dataset card and its data as the directory a Hugging Face dataset repo would hold. Nothing is uploaded.

    python -m halo_env.hf_stage --card halo_env/cards/sft-q3b-js --data <build dir> --out <new dir>

The card directory holds ``README.md`` (with Hub front matter) and ``manifest.json``. The build directory holds the
data files the front matter's ``configs`` name. The stage refuses, and writes nothing, when:

- the README has no front matter, or the front matter names no license or no data file;
- a data file the configs name is missing, or its sha256 differs from the card's (``files[name]``, else
  ``candidate.rows_sha256``): the stage publishes the rows the card describes, or nothing;
- a staged file names this machine (``fork_tree.scan``);
- a row's answer model has no generated_with name (``HOSTED``, ``ORG``), or the rows' per-model counts differ from
  the card's.

The stage copies README.md, manifest.json and the data files, writes ``STAGED.json`` beside the directory (what was
staged, each file's sha256, the models that generated rows and how many) and prints the upload command. Running that
command is a publication, and needs the lead's authorization and a named repo.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import re
import shutil
from pathlib import Path
from typing import Any

from halo_env.fork_tree import scan

FRONT = re.compile(r"\A---\n(.*?)\n---\n", re.S)


class StageError(SystemExit):
    pass


def front_matter(readme: str) -> dict[str, list[str]]:
    """The front matter's ``license`` list and every file its configs' ``data_files`` name (the only keys the stage
    reads), in any form the Hub takes: a path, a list of paths, or ``- split: ... / path: ...`` entries."""
    import yaml  # huggingface_hub, which uploads the staged directory, depends on PyYAML

    m = FRONT.match(readme)
    if not m:
        raise StageError("README.md has no front matter")
    try:
        doc = yaml.safe_load(m.group(1)) or {}
    except yaml.YAMLError as exc:
        raise StageError(f"README.md front matter is not YAML: {exc}") from exc

    def paths(value: Any) -> list[str]:
        if isinstance(value, str):
            return [value]
        if isinstance(value, dict):
            return paths(value.get("path"))
        if isinstance(value, list):
            return [p for v in value for p in paths(v)]
        return []

    licenses = doc.get("license") or []
    return {"license": [licenses] if isinstance(licenses, str) else [str(x) for x in licenses],
            "data_files": [p for cfg in doc.get("configs") or [] if isinstance(cfg, dict) for p in paths(cfg.get("data_files"))]}


def _sha(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


# The names the submission's generated_with list uses (lead, gap 6): our teacher by its hub id and the service we
# called, a third-party model by org/model and the open dataset its answers come from.
HOSTED = {"deepseek-ai/DeepSeek-V4.1-Flash-1017": "hosted OpenAI-compatible API"}
ORG = {"DeepSeek-R1-0528": "deepseek-ai", "Qwen3-235B-A22B": "Qwen"}  # Nemotron records these without an org prefix


def generated_with(manifest: dict[str, Any], rows: list[dict[str, Any]]) -> dict[str, int]:
    """Rows per model that wrote the trained answer, named for the generated_with list, most first. Read from the rows
    (``teacher_model`` and ``source``), and refused unless the per-model counts equal the card's
    (``renders.qwen.by_teacher_model``) and every model has a name."""
    counts: dict[str, int] = {}
    raw: dict[str, int] = {}
    for r in rows:
        model = r.get("teacher_model")
        if not model:
            continue  # composed rows: a program wrote the answer
        raw[model] = raw.get(model, 0) + 1
        kind, _, dataset = str(r.get("source", "")).partition(":")
        hub = model if "/" in model else f"{ORG[model]}/{model}" if model in ORG else None
        if kind == "teacher" and model in HOSTED:
            label = f"{model} ({HOSTED[model]})"
        elif kind == "general" and hub and dataset:
            label = f"{hub} (answers in {dataset})"
        else:
            raise StageError(f"row {r.get('id')}: no generated_with name for {model!r} from source {r.get('source')!r}")
        counts[label] = counts.get(label, 0) + 1
    card = ((manifest.get("renders") or {}).get("qwen") or {}).get("by_teacher_model") or {}
    if raw != card:
        raise StageError(f"the rows' models {dict(sorted(raw.items()))} are not the card's {dict(sorted(card.items()))}")
    return dict(sorted(counts.items(), key=lambda kv: (-kv[1], kv[0])))


def stage(card: Path, data: Path, out: Path) -> dict[str, Any]:
    if out.exists():
        raise StageError(f"{out} exists; the stage writes a new directory")
    readme = (card / "README.md").read_text(encoding="utf-8")
    manifest = json.loads((card / "manifest.json").read_text(encoding="utf-8"))
    fm = front_matter(readme)
    problems = []
    if not fm["license"]:
        problems.append("the front matter names no license")
    if not fm["data_files"]:
        problems.append("the front matter's configs name no data file")
    want = manifest.get("files") or {}
    rows_sha = (manifest.get("candidate") or {}).get("rows_sha256")
    for name in fm["data_files"]:
        path = data / name
        if not path.is_file():
            problems.append(f"{name}: not in {data.name}")
            continue
        got, expected = _sha(path), want.get(name) or rows_sha  # the file's own record first, the rows' otherwise
        if not expected:
            problems.append(f"{name}: the card records no sha256 for it")
        elif got != expected:
            problems.append(f"{name}: sha256 {got[:12]} is not the card's {expected[:12]}")
    files = [(card / "README.md", "README.md"), (card / "manifest.json", "manifest.json")]
    files += [(data / n, n) for n in fm["data_files"] if (data / n).is_file()]
    for src, name in files:
        if hits := scan(name, src.read_bytes(), {}):
            problems.append(f"{name}: names this machine: {', '.join(hits[:5])}")
    if problems:
        raise StageError("the stage is refused:\n" + "\n".join(f"- {p}" for p in problems))
    rows = [json.loads(line) for n in fm["data_files"] if n.endswith(".jsonl")
            for line in (data / n).read_text(encoding="utf-8").split("\n") if line.strip()]  # fmt: skip
    models = generated_with(manifest, rows)
    out.mkdir(parents=True)
    for src, name in files:
        (out / name).parent.mkdir(parents=True, exist_ok=True)  # a config's files may sit in a folder (grpo/train.jsonl)
        shutil.copyfile(src, out / name)
    return {"card": card.name, "rows_sha256": rows_sha, "license": fm["license"],
            "files": {name: {"bytes": (out / name).stat().st_size, "sha256": _sha(out / name)} for _, name in files},
            "generated_with_models": models,
            "upload": f"hf upload <repo> {out} . --repo-type dataset   # needs the lead's authorization and a named repo"}  # fmt: skip


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    p.add_argument("--card", required=True, help="the card directory (README.md, manifest.json)")
    p.add_argument("--data", required=True, help="the build directory holding the data files")
    p.add_argument("--out", required=True, help="a new directory to stage into")
    a = p.parse_args(argv)
    out = Path(a.out).resolve()
    staged = stage(Path(a.card), Path(a.data), out)
    Path(f"{out}.STAGED.json").write_text(json.dumps(staged, indent=1) + "\n")
    print(json.dumps({k: staged[k] for k in ("card", "rows_sha256", "license", "generated_with_models")}))
    print(staged["upload"])
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
