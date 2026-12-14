"""The eval command (submission.yaml ``finetune.eval_command``): ``python halo_env/scripts/eval_command.py --weights <model>``.

Puts this tree's packages on the path and runs ``halo_env.eval_command``; see that module for what it does.
"""

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(ROOT / "halo_env"), str(ROOT / "worlds"), str(ROOT / "bridge")]

from halo_env.eval_command import main  # noqa: E402

if __name__ == "__main__":
    raise SystemExit(main())
