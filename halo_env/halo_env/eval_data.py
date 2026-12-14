"""The submitted ``eval_data`` (submission.yaml ``finetune.eval_data``): the held-out eval's items, rendered.

    python -m halo_env.eval_data --out <dir>

Writes ``eval_data.jsonl`` (one row per item: the spec's item fields plus the system and user messages the model is
sent) and ``eval_data.json`` (which spec eval and executor, its argv, items_sha256, the system prompt). The eval is the
held-out one on the headline executor, workflow mode (``heldout_wf``); its items and prompts equal code mode's. The items are rebuilt from the
worlds with ``evalspec.bank`` and must equal ``spec.json``'s held-out eval item for item, or nothing is written.

Held-out families only (lead G-R1, 12-02): train-family items sit at Jaccard 0.8 or more to training rows and dev items
are the hill climb's guardrail, so any row whose family the worlds don't list under ``heldout_family`` is refused,
whatever split the row itself names.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
from collections import Counter
from pathlib import Path
from typing import Any, Iterable, Mapping

from halo_env.eval_command import HEADLINE_EVAL, HEADLINE_EXECUTOR, ROOT, SPEC, _evalspec, load_spec, spec_eval

HELDOUT_SPLIT = "heldout_family"


def guard_heldout_only(rows: Iterable[Mapping[str, Any]], worlds: Any) -> None:
    """Refuse unless every row is a held-out family's item, by the worlds' split and by the row's own label."""
    held = {f.id for f in worlds.families(HELDOUT_SPLIT)}
    bad = Counter(r["family_id"] for r in rows if r["family_id"] not in held or r.get("split") != HELDOUT_SPLIT)
    if bad:
        raise SystemExit(f"eval_data holds held-out families only: {sum(bad.values())} item(s) from other families: "
                         + ", ".join(f"{fid} ({n})" for fid, n in sorted(bad.items())))  # fmt: skip


def _sha(text: str) -> str:
    return hashlib.sha256(text.encode()).hexdigest()


def rendered(spec: Mapping[str, Any], worlds: Any, name: str, evalspec: Any = None, *, heldout_only: bool = False
             ) -> tuple[list[dict[str, Any]], str]:  # fmt: skip
    """Eval ``name``'s items with their prompts, checked against spec.json. Returns ``(rows, system_prompt)``. ``name``
    is a spec eval or an item bank (``banks``, e.g. v3_wf), whose items its manifest lists, in its order."""
    from halo_env import dataset
    from halo_env.codemode_mode import CodemodeCore

    es = evalspec or _evalspec()
    banks = spec.get("banks") or {}
    want = banks[name] if name in banks and name not in spec["evals"] else spec["evals"][name]
    meta, splits = want["meta_fixed"], want["splits"]
    if want.get("item_order") == "manifest":
        built = dataset.bank_rows(worlds, want, format=meta["format"])
        items, system, _rows = es.manifest_items(meta, dataset.bank_worlds(want, worlds), dataset.load_manifest(want["manifest"]["path"]))
    else:
        items, _found, system = es.bank(meta, worlds, splits)
        built = None
    if heldout_only:
        guard_heldout_only(items, worlds)
    if items != want["items"] or es.sha256(es.canon(items)) != want["items_sha256"]:
        raise SystemExit(f"today's {name} items differ from spec.json ({want['items_sha256'][:12]})")
    if _sha(system) != want["system_prompt_sha256"]:
        raise SystemExit(f"today's system prompt differs from spec.json's {name} eval")
    core = CodemodeCore(worlds=meta["worlds"], run_judge=es._refuse, run_node=es._refuse, k_unseen=meta["k_unseen"])
    if built is None:
        built, _ = dataset.eval_rows(worlds, splits, meta["n_per_family"], seed=meta["seed"], k_unseen=meta["k_unseen"],
                                     mode="compile", ambiguous_n=meta["ambiguous_n"], format=meta["format"])  # fmt: skip
    prompts = {r["id"]: core.user_prompt(r) for r in built}
    out = []
    for item in items:
        user = prompts[item["id"]]
        if _sha(user) != item["user_prompt_sha256"]:
            raise SystemExit(f"{item['id']}: user prompt differs from spec.json")
        out.append({**item, "messages": [{"role": "system", "content": system}, {"role": "user", "content": user}],
                    "user_prompt": user})  # fmt: skip
    if heldout_only:
        guard_heldout_only(out, worlds)
    return out, system


def rows(spec: Mapping[str, Any], worlds: Any, evalspec: Any = None) -> tuple[list[dict[str, Any]], str]:
    """The headline (held-out) eval's items with their prompts, held-out families only."""
    return rendered(spec, worlds, headline(spec), evalspec, heldout_only=True)


def headline(spec: Mapping[str, Any]) -> str:
    """The spec eval eval_data exports: the held-out eval on the headline executor (``heldout_wf``)."""
    return spec_eval(spec, HEADLINE_EVAL, HEADLINE_EXECUTOR)


def export(spec: Mapping[str, Any], worlds: Any, out_dir: str | Path, *, evalspec: Any = None) -> dict[str, Any]:
    """Write eval_data.jsonl and eval_data.json under ``out_dir``; returns the header."""
    data, system = rows(spec, worlds, evalspec)
    name = headline(spec)
    want = spec["evals"][name]
    header = {"eval": name, "executor": want.get("executor", "code"), "spec": "halo_env/cards/eval-q3b/spec.json", "argv": want["argv"], "splits": want["splits"],
              "items": len(data), "items_sha256": want["items_sha256"], "system_prompt": system,
              "families": dict(sorted(Counter(r["family_id"] for r in data).items()))}  # fmt: skip
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    (out / "eval_data.jsonl").write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in data), encoding="utf-8")
    (out / "eval_data.json").write_text(json.dumps(header, indent=1, ensure_ascii=False) + "\n", encoding="utf-8")
    return header


def _ensure_codemode() -> None:
    """The codemode core checks for Node 22.19+ and pi-codemode when it is built, even to render prompts: set them up
    as the eval command does (HALO_NODE, else a Node on PATH at the floor, else the pinned download; pi-codemode is
    vendored and checked, never installed)."""
    from halo_env import eval_command

    if not os.environ.get("HALO_NODE") or not (eval_command.HALO_ENV / "codemode_host" / "node_modules").is_dir():
        os.environ.update({k: v for k, v in eval_command.setup_node().items() if not os.environ.get(k)})


def main(argv: list[str] | None = None) -> int:
    from halo_env import backends

    p = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    p.add_argument("--out", default=str(ROOT / "results" / "eval_data"))
    a = p.parse_args(argv)
    _ensure_codemode()
    header = export(load_spec(), backends.load_worlds("halo_worlds"), a.out)
    print(json.dumps({k: header[k] for k in ("eval", "executor", "items", "items_sha256")}))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

__all__ = ["SPEC", "export", "guard_heldout_only", "headline", "rendered", "rows"]
