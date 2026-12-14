"""The final-number set: reserved evaluation seeds that nothing samples outside an explicit opt-in."""

import pathlib
import sys
import threading
import unittest

ROOT = pathlib.Path(__file__).resolve().parent.parent
sys.path[:0] = [str(ROOT)]

import halo_worlds  # noqa: E402
from halo_worlds import compose, core  # noqa: E402

RESERVED = [1_900_000, 1_950_123, 1_999_999, 1_121_600_001, 1_127_999_999]
FREE = [0, 999_999, 1_000_000, 1_899_999, 2_000_000, 1_064_000_001, 1_121_600_000, 1_128_000_000]


class FinalNumberSet(unittest.TestCase):
    def families(self):
        return [halo_worlds.get("orders.complaint_triage"), halo_worlds.get("support.churn_risk"), compose.composed()[0]]

    def test_bounds(self):
        self.assertEqual((core.FINAL_PROMPT_SEEDS.start, core.FINAL_PROMPT_SEEDS.stop), (1_900_000, 2_000_000))
        self.assertEqual((core.FINAL_UNSEEN_SEEDS.start, core.FINAL_UNSEEN_SEEDS.stop), (1_121_600_001, 1_128_000_000))

    def test_a_reserved_seed_is_refused(self):
        for family in self.families():
            for seed in RESERVED:
                with self.assertRaisesRegex(ValueError, "final-number set"):
                    family.sample(seed)

    def test_seeds_next_to_the_set_still_sample(self):
        for family in self.families():
            for seed in FREE:
                self.assertEqual(family.sample(seed).seed, seed)

    def test_opt_in_opens_it_and_closes_again(self):
        family = self.families()[0]
        with core.final_number_set():
            first = family.sample(1_900_000).fingerprint
            with core.final_number_set():
                pass
            self.assertEqual(family.sample(1_900_000).fingerprint, first)  # an inner exit does not close the outer one
        with self.assertRaises(ValueError):
            family.sample(1_900_000)
        with self.assertRaises(RuntimeError):
            with core.final_number_set():
                raise RuntimeError("boom")
        with self.assertRaises(ValueError):  # closed after an error too
            family.sample(1_900_000)

    def test_opt_in_covers_worker_threads(self):
        family, got = self.families()[0], []
        with core.final_number_set():
            worker = threading.Thread(target=lambda: got.append(family.sample(1_121_600_001).seed))
            worker.start()
            worker.join()
        self.assertEqual(got, [1_121_600_001])

    def test_sample_case_cannot_walk_into_it(self):
        family = self.families()[0]
        case = next(iter(family.cases(50)))
        with self.assertRaisesRegex(ValueError, "final-number set"):
            family.sample_case(case, 1_900_000 // 4096 + 1)  # walks seeds from 1,900,544


if __name__ == "__main__":
    unittest.main()
