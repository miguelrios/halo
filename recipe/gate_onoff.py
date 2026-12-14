"""BT-GATE's gate on/off replay of one recorded session (review 1105a finding 1, 1220a item 1). The OFF arm is each
script with exactly the editor's sites reverted, ``(<base>.confidence < T ? "unclear" : <read>)`` back to ``<read>``
(recipe/gate_edit.py ``unedit``, gate_unedit.mjs at its pin, sidecar-exact: accepted only when the pinned editor on the
OFF script gives the script back byte for byte), replayed on the same recorded answers, posteriors included. A script
with no site, and a non-isolable one (its sites can't be matched to the editor's; ``why`` records it), is its own OFF
script and ties by construction: no on/off credit.

    PYTHONPATH=halo_env:worlds:bridge python -B recipe/gate_onoff.py SESSION.trajectories.jsonl --out DIR --tag TAG \\
        [halo_env.replay arguments: --worlds, --runner, --quiet, --max_workers]

1. Every script halo_env.replay would replay (``load_rows`` of the session, recorded) is un-edited; ``DIR/TAG.unedit.json``
   holds the un-edit's pin and parser, the session's sha256, per script sha256 its sites, thresholds and residual
   confidence and posterior reads, and ``off_scripts`` (script sha256 -> OFF script).
2. ``halo_env.replay SESSION --arms js --recorded --off_scripts DIR/TAG.unedit.json --out DIR --tag TAG`` and the rest:
   the tau-off pass (gate on, the session reproduced) and the gate-off pass (each OFF script).
"""

from __future__ import annotations

import argparse
import hashlib
import json
import sys
from pathlib import Path

RECIPE = Path(__file__).resolve().parent
sys.path.insert(0, str(RECIPE))
import gate_edit as ge  # noqa: E402

sys.path.insert(0, str(RECIPE.parent / "halo_env"))
from halo_env import replay  # noqa: E402

KIND = "gate-unedit"


def unedit_record(session: Path) -> dict:
    rows, _sources = replay.load_rows([session], recorded=True)
    scripts = {replay.script_sha256(r["script"]): r["script"] for r in rows}
    got = ge.unedit(scripts)
    return {"kind": KIND, "unedit_sha256": ge.UNEDIT_SHA256, "parser": ge.PARSER,
            "source": {session.name: hashlib.sha256(session.read_bytes()).hexdigest()}, "rows": len(rows),
            "scripts": {k: {f: v[f] for f in ("parse", "isolable", "why", "sites", "sidecar", "thresholds", "residual")}
                        for k, v in got.items()},
            "off_scripts": {k: v["off"] for k, v in got.items()}}


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("session", type=Path)
    ap.add_argument("--out", required=True, type=Path)
    ap.add_argument("--tag", required=True)
    a, rest = ap.parse_known_args(argv)
    if any(x.startswith(("--off_scripts", "--tau", "--arms", "--oracle")) for x in rest):
        ap.error("the on/off replay sets --arms, --recorded and --off_scripts itself, and takes no --tau or --oracle")
    rec = unedit_record(a.session)
    a.out.mkdir(parents=True, exist_ok=True)
    f = a.out / f"{a.tag}.unedit.json"
    f.write_text(json.dumps(rec, indent=1, sort_keys=True) + "\n")
    sites = sum(v["sites"] for v in rec["scripts"].values())
    print(f"gate_onoff: {len(rec['scripts'])} scripts, {sum(1 for v in rec['scripts'].values() if v['sites'])} with a gate "
          f"site, {sites} sites reverted, {sum(1 for v in rec['scripts'].values() if not v['isolable'])} non-isolable "
          "(their own OFF script)", file=sys.stderr)
    replay.main([str(a.session), "--arms", "js", "--recorded", "--off_scripts", str(f), "--out", str(a.out), "--tag", a.tag, *rest])


if __name__ == "__main__":
    main()
