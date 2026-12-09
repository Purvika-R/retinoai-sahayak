import unittest

import numpy as np

from core.simulation import TEST_CONFUSION, simulate_camp

UNIFORM = [0.2, 0.2, 0.2, 0.2, 0.2]


class SimulationTests(unittest.TestCase):
    def test_rejects_bad_prevalence(self):
        with self.assertRaises(ValueError):
            simulate_camp(100, [0.5, 0.5, 0.5, 0, 0])

    def test_counts_add_up(self):
        r = simulate_camp(500, UNIFORM)
        self.assertEqual(r["referred"] + r["cleared"], 500)
        self.assertEqual(sum(r["people_by_grade"]), 500)

    def test_perfect_model_catches_all_referable(self):
        r = simulate_camp(2000, UNIFORM, confusion=np.eye(5) * 100)
        self.assertEqual(r["sensitivity"], 1.0)
        self.assertEqual(r["missed"], 0)
        # with a perfect model, the only false referrals are Mild cases
        self.assertEqual(r["false_referrals"], r["people_by_grade"][1])

    def test_stricter_rule_refers_fewer_people(self):
        loose = simulate_camp(2000, UNIFORM, confusion=TEST_CONFUSION, refer_from_grade=1)
        strict = simulate_camp(2000, UNIFORM, confusion=TEST_CONFUSION, refer_from_grade=2)
        self.assertLessEqual(strict["referred"], loose["referred"])

    def test_specialist_days_round_up(self):
        r = simulate_camp(100, UNIFORM, specialist_per_day=7)
        self.assertEqual(r["specialist_days"], -(-r["referred"] // 7))


if __name__ == "__main__":
    unittest.main()