"""CPU tests for bounded motion-ranked MSR dilation."""
import unittest
import numpy as np
from scripts.ltx25_msr_full import adaptive_holds, window_holds
from scripts.ltx25_motion_desmear import recovery_indices


class AdaptiveDilationTests(unittest.TestCase):
    def test_budgets_and_exact_recovery(self):
        rng = np.random.default_rng(20261226)
        for n in range(2, 50):
            for budget in (65, 73, 81):
                for scores in (rng.random(n)*20, np.zeros(n)):
                    holds = adaptive_holds(scores, budget)
                    self.assertEqual(len(holds), n)
                    self.assertLessEqual(sum(holds), min(budget, sum(window_holds(n))))
                    self.assertEqual((sum(holds)-1)%8, 0)
                    self.assertEqual(np.repeat(np.arange(n), holds)[recovery_indices(holds)].tolist(), list(range(n)))

    def test_motion_priority_and_static_clip(self):
        scores = np.ones(45)
        scores[12:36] = 20
        holds = adaptive_holds(scores, 73)
        self.assertEqual(sum(holds), 73)
        self.assertEqual(holds[12:36], [2]*24)
        self.assertEqual(sum(h == 2 for h in holds[:-1]), 28)
        static = adaptive_holds(np.zeros(45), 73)
        self.assertEqual(static[:-1], [1]*44)
        self.assertEqual(sum(static), 49)

    def test_invalid_scores(self):
        for scores in ([1, float("nan")], [1, -1], [1], np.ones((2,2))):
            with self.assertRaises(ValueError):
                adaptive_holds(scores)


if __name__ == "__main__":
    unittest.main()
