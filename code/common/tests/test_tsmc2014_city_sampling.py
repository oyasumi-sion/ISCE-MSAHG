import sys
import unittest
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from prepare_tsmc2014_city import deterministic_user_sample


class DeterministicUserSamplingTest(unittest.TestCase):
    def test_exact_fraction_and_order_independence(self):
        users = [str(value) for value in range(101)]
        forward = deterministic_user_sample(users, 0.70, 2023)
        reverse = deterministic_user_sample(list(reversed(users)), 0.70, 2023)
        self.assertEqual(forward, reverse)
        self.assertEqual(len(forward), 70)
        self.assertEqual(forward, sorted(forward, key=int))

    def test_seed_changes_membership(self):
        users = [str(value) for value in range(100)]
        first = deterministic_user_sample(users, 0.70, 2023)
        second = deterministic_user_sample(users, 0.70, 2024)
        self.assertNotEqual(first, second)

    def test_full_fraction_preserves_all_users(self):
        self.assertEqual(
            deterministic_user_sample(["9", "2", "5"], 1.0, 2023),
            ["2", "5", "9"],
        )

    def test_invalid_fraction_rejected(self):
        for fraction in (0.0, -0.1, 1.01):
            with self.assertRaises(ValueError):
                deterministic_user_sample(["1"], fraction, 2023)


if __name__ == "__main__":
    unittest.main()
