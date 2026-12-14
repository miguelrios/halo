"""The final table's named rows: ``python halo_env/scripts/named_rows.py commands|score-final|table ...``.

Puts this tree's packages on the path and runs ``halo_env.named_rows``; see that module for the rows.
"""

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(ROOT / "halo_env"), str(ROOT / "worlds"), str(ROOT / "bridge")]

from halo_env.named_rows import main  # noqa: E402

if __name__ == "__main__":
    raise SystemExit(main())
