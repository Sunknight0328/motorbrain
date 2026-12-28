import unittest
from dataclasses import replace

import numpy as np

from arm import Batch, COMMANDS, L1, L2, choose, tip
from benchmark import scenes


def fixture():
    return Batch(np.zeros((1, len(COMMANDS), 4, 2)), np.zeros((1, 2)),
                 np.array([[1.0, 1.0]]), np.array([0.1]))


class TestController(unittest.TestCase):
    def test_forward_kinematics(self):
        q = np.array([[0, 0], [0, np.pi], [np.pi/2, -np.pi/2]])
        np.testing.assert_allclose(tip(q), [[L1 + L2, 0], [L1 - L2, 0], [L2, L1]], atol=1e-13)

    def test_four_settings(self):
        for name, batch in scenes(128, 925):
            with self.subTest(setting=name):
                full = choose(batch, conditional=False)
                sparse = choose(batch, conditional=True)
                np.testing.assert_array_equal(sparse.action, full.action)
                np.testing.assert_array_equal(sparse.cost, full.cost)
                self.assertTrue(np.all(sparse.scored <= full.scored))
                self.assertLess(sparse.scored.sum(), full.scored.sum())

    def test_scalar_reference(self):
        for _, batch in scenes(6, 12):
            got = choose(batch, conditional=True)
            for i, row in enumerate(batch.xy):
                candidates = []
                for j, path in enumerate(row):
                    if any(np.linalg.norm(p - batch.obstacle[i]) <= batch.radius[i] for p in path):
                        continue
                    d2 = [sum((p - batch.target[i]) ** 2) for p in path]
                    value = d2[-1] + 0.0005 * sum(COMMANDS[j] ** 2)
                    value += 0.10 * sum(d2[1:-1]) / len(d2[1:-1])
                    candidates.append((value, j))
                expected, action = min(candidates, default=(np.inf, -1))
                self.assertEqual(action, got.action[i])
                self.assertAlmostEqual(expected, got.cost[i])

    def test_all_blocked(self):
        batch = replace(fixture(), obstacle=np.zeros((1, 2)))
        for conditional in (True, False):
            got = choose(batch, conditional=conditional)
            self.assertEqual(got.action[0], -1)
            self.assertTrue(np.isposinf(got.cost[0]))
            self.assertEqual(got.scored[0], 0)

    def test_boundary_touch_and_index_tie(self):
        batch = fixture()
        batch.xy[0, 12, 1] = [0.25, 0.0]  # zero-speed command grazes the closed disk
        batch = replace(batch, obstacle=np.array([[0.5, 0.0]]), radius=np.array([0.25]))
        for conditional in (True, False):
            got = choose(batch, conditional=conditional)
            self.assertEqual(got.eligible[0], 24)
            self.assertEqual(got.action[0], 7)  # smallest of four equal-effort commands

    def test_path_cost_changes_winner(self):
        batch = fixture()
        batch.xy[0, 12, 1] = [0.8, 0.0]
        got = choose(batch, conditional=True)
        self.assertEqual(got.action[0], 7)
        self.assertGreater(got.scored[0], 1)

    def test_invalid_inputs(self):
        with self.assertRaises(ValueError):
            choose(replace(fixture(), radius=np.array([-1.0])), conditional=True)
        batch = fixture()
        batch.xy[0, 0, 1, 0] = np.nan
        with self.assertRaises(ValueError):
            choose(batch, conditional=True)


if __name__ == "__main__":
    unittest.main()
