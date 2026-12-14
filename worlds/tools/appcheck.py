"""Development check for one app module: reference solver + oracle judge on many seeds, plus variety stats.

    python3.12 tools/appcheck.py orders 0-299
"""

import collections
import importlib
import pathlib
import sys

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent.parent))

from halo_worlds.__main__ import parse_seeds  # noqa: E402


def main() -> int:
    module = importlib.import_module(f"halo_worlds.apps.{sys.argv[1]}")
    seeds = parse_seeds(sys.argv[2] if len(sys.argv) > 2 else "0-299")
    bad = 0
    for fam in module.app.families:
        failed, cases, prints, noop = [], collections.Counter(), set(), 0
        for seed in seeds:
            item = fam.sample(seed)
            again = fam.sample(seed)
            assert item.to_json(True) == again.to_json(True), f"{fam.id} seed {seed} is not deterministic"
            cases[item.case] += 1
            prints.add(item.fingerprint)
            world = item.fresh_world()
            try:
                result = item.check(world, fam.solve(world, item.inputs, item.oracle_judge))
                if not result.passed:
                    failed.append((seed, item.case, result.failures()[0]))
            except Exception as error:  # a solver crash is a failure to report, not to hide
                failed.append((seed, item.case, repr(error)))
            noop += not any(e for e in item.expected()["writes"])
        bad += len(failed)
        print(f"{fam.id:<42} {fam.split:<14} pass {len(seeds) - len(failed)}/{len(seeds)}  unique {len(prints)}/{len(seeds)}  no-write items {noop}")
        print(f"    cases: {dict(sorted(cases.items()))}")
        for seed, case, why in failed[:3]:
            print(f"    FAIL seed {seed} [{case}]: {why}")
    return 1 if bad else 0


if __name__ == "__main__":
    sys.exit(main())
