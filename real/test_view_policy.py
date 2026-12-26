"""Mechanism tests with controlled inputs, separate from paper measurements."""
import unittest

import numpy as np

from experiment import NROUND, fit_loop
from check_replay import check_rounds, read_replay


class ClosedLoop(unittest.TestCase):
    def setUp(self):
        # V0 is the initial first choice. V1 always wins under this reward.
        self.x = np.array([[[1., 0.], [0., 1.]]])
        self.reads = []

    def reward(self, indices):
        self.reads.append(indices.copy())
        return indices.astype(float)

    def run_loop(self, mode="loop", judge=None, reward=None):
        return fit_loop(self.x, reward or self.reward, self.x,
                        judge or (lambda indices: float(indices[0])),
                        seed=11, fold=0, mode=mode, lr=.25)

    def test_next_pair_depends_on_accepted_weights(self):
        weights, log, pairs = self.run_loop()
        self.assertTrue(log[0]["accepted"])
        self.assertFalse(np.array_equal(weights[0][2], weights[1][2]))
        self.assertEqual([int(row[0, 0]) for row in pairs[:2]], [0, 1])
        self.assertEqual(len(self.reads), 2 * NROUND)
        self.assertTrue(all(row[0, 0] != row[0, 1] for row in pairs))

    def test_fixed_sampler_still_trains(self):
        _, log, pairs = self.run_loop("fixed")
        self.assertTrue(log[0]["accepted"])
        self.assertTrue(all(row[0, 0] == 0 for row in pairs))

    def test_failed_validation_restores_weights(self):
        weights, log, pairs = self.run_loop(judge=lambda indices: 0.)
        self.assertTrue(all(not item["accepted"] and item["update_norm"] > 0 for item in log))
        self.assertTrue(all(row[0, 0] == 0 for row in pairs))
        for first, last in zip(weights[0], weights[-1]):
            np.testing.assert_array_equal(first, last)

    def test_ties_cannot_train(self):
        _, log, pairs = self.run_loop(reward=lambda indices: np.ones(len(indices)))
        self.assertTrue(all(t["pairs"] == 0 and t["update_norm"] == 0 for t in log))
        self.assertTrue(all(row[0, -1] == -1 for row in pairs))

    def test_changed_decision_is_detected(self):
        _, study = read_replay()
        check_rounds(study)
        step = study["runs"]["M1"][5]
        step["accepted"] = not step["accepted"]
        with self.assertRaisesRegex(ValueError, "M1/R6"):
            check_rounds(study)


if __name__ == "__main__":
    unittest.main()
