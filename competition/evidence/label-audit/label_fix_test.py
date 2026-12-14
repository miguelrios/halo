"""Checks for the draft label-fix.patch (library `residency`, one `local` text). Never applies it in a repository.

It exports the two files at aa6b8b4f with `git show` into a fixed scratch folder, applies the patch there, and reads
the residency block with `ast` (the block is literal data), so nothing from the worlds package is imported or run.

What the tests can show from code: the patched text sits under `local`, carries the bank's own `local` cue for "the
address on file", and no longer names a former address; every other text, pool size and position is unchanged, so
every other world's draws are the same. Whether a judge now reads it as `local` is a model question; it is not asked here.
"""
from __future__ import annotations

import ast
import pathlib
import re
import shutil
import subprocess
import unittest

REPO = pathlib.Path("<work checkout>")
COMMIT = "aa6b8b4f"
PATCH = pathlib.Path("<scratch>/label-fix.patch")
SCRATCH = pathlib.Path("<scratch>/fix/test-tree")
LIB = "worlds/halo_worlds/compose/apps/library.py"
BANK = "worlds/halo_worlds/bank.py"

OLD = "Lease document shows the old riverside address, no end date on it."
NEW = "Lease document for the same riverside flat as on file, no end date on it."
# Words that place the member at an address they have left: the cue that makes a `local` text read as a move.
FORMER = re.compile(r"\b(old|former|formerly|previous|previously|used to|ex-)\b", re.IGNORECASE)
ON_FILE = "as on file"  # the bank's own `local` wording for "the address has not changed" ("Same house ... as on file.")


def export(side: str, patched: bool) -> pathlib.Path:
    root = SCRATCH / side
    if root.exists():
        shutil.rmtree(root)
    for rel in (LIB, BANK):
        out = root / rel
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_bytes(subprocess.run(["git", "-C", str(REPO), "show", f"{COMMIT}:{rel}"], check=True,
                                       capture_output=True).stdout)  # fmt: skip
    if patched:
        subprocess.run(["git", "apply", str(PATCH)], cwd=root, check=True, capture_output=True)
    return root


def residency(root: pathlib.Path) -> dict:
    tree = ast.parse((root / LIB).read_text(encoding="utf-8"))
    for node in ast.walk(tree):
        if isinstance(node, ast.Dict):
            for k, v in zip(node.keys, node.values):
                if isinstance(k, ast.Constant) and k.value == "residency":
                    return ast.literal_eval(v)
    raise AssertionError("no residency block")


def flagged(block: dict) -> list[tuple[str, str]]:
    """Texts under a label other than `moved_away` that name a former address."""
    return [(label, t) for label, (_, texts) in block["options"].items() if label != "moved_away"
            for t in texts if FORMER.search(t)]  # fmt: skip


class LabelFix(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.orig_root = export("orig", patched=False)
        cls.new_root = export("patched", patched=True)
        cls.orig = residency(cls.orig_root)
        cls.new = residency(cls.new_root)

    def test_original_template_is_the_only_one_that_breaks_the_rule(self):
        self.assertEqual(flagged(self.orig), [("local", OLD)])

    def test_patched_bank_has_no_definite_text_naming_a_former_address(self):
        self.assertEqual(flagged(self.new), [])

    def test_patched_text_sits_under_local_at_the_same_slot(self):
        local = self.new["options"]["local"][1]
        self.assertEqual(local[5], NEW)
        self.assertEqual(self.orig["options"]["local"][1][5], OLD)
        self.assertNotIn(OLD, [t for _, (_, ts) in self.new["options"].items() for t in ts])

    def test_patched_text_uses_the_banks_own_local_cue(self):
        self.assertIn(ON_FILE, NEW)
        others = [t for i, t in enumerate(self.new["options"]["local"][1]) if i != 5]
        self.assertTrue(any(ON_FILE in t for t in others), "the cue must be one the bank already uses for local")
        self.assertIn("no end date", NEW)  # the criterion's own words: "lives in the service area with no end date"

    def test_every_other_draw_is_unchanged(self):
        before = (self.orig_root / LIB).read_text(encoding="utf-8")
        after = (self.new_root / LIB).read_text(encoding="utf-8")
        self.assertEqual(after.count(NEW), 1)
        self.assertEqual(after.replace(NEW, OLD), before)
        self.assertEqual({k: len(v[1]) for k, v in self.new["options"].items()}, {"local": 8, "moved_away": 8, "temporary": 8})
        self.assertEqual(self.new["unclear"], self.orig["unclear"])

    def test_text_version_moves_to_3(self):
        line = next(l for l in (self.new_root / BANK).read_text(encoding="utf-8").splitlines() if l.startswith("EVAL_TEXTS_VERSION"))
        self.assertTrue(line.startswith("EVAL_TEXTS_VERSION = 3 "), line)


if __name__ == "__main__":
    unittest.main()
