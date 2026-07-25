"""Ensure BalancedSampler reports exactly what its iterator yields."""

import sys
import unittest
from pathlib import Path


CLEAN_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(CLEAN_ROOT))

from dataset import BalancedSampler  # noqa: E402


class BalancedSamplerContractTest(unittest.TestCase):
    def test_non_divisible_total_has_no_phantom_batch(self):
        sampler = BalancedSampler(
            {0: list(range(38214)), 1: list(range(38214, 38672))},
            batch_size=200,
        )
        yielded = list(iter(sampler))
        self.assertEqual(len(sampler), 193 * 200)
        self.assertEqual(len(yielded), len(sampler))
        self.assertEqual(len(yielded) // 200, 193)

    def test_small_group_matches_actual_output(self):
        sampler = BalancedSampler(
            {0: list(range(1000)), 1: list(range(1000, 1050))},
            batch_size=200,
        )
        yielded = list(iter(sampler))
        self.assertEqual(len(yielded), len(sampler))
        self.assertEqual(len(sampler), 5 * 150)


if __name__ == "__main__":
    unittest.main()
