import csv
import importlib.util
import unittest
from collections import Counter
from pathlib import Path
from statistics import median

import numpy as np

from arm import Batch, COMMANDS, choose
from plot_reaches import plot


class ReachEvidence(unittest.TestCase):
    def test_effort_uses_actual_velocities(self):
        distance = np.ones((1, 25, 3, 2))
        distance[0, 0] = 0.0
        batch = Batch(distance, np.zeros((1, 2)), np.array([[2., 2.]]), np.array([0.1]))
        for conditional in (False, True):
            fine = choose(batch, conditional=conditional, commands=COMMANDS/4)
            self.assertEqual(fine.action[0], 0)
            self.assertAlmostEqual(fine.cost[0], 0.0005 * (1.5**2 + 1.5**2) / 16)
            with self.assertRaises(ValueError):
                choose(batch, conditional=conditional, commands=COMMANDS[:3])

    def test_published_pairs_and_figure(self):
        root = Path(__file__).parent
        with (root / "reaches.csv").open(encoding="utf-8") as source:
            rows = list(csv.DictReader(source))
        self.assertEqual(plot(rows), (root / "reaches.svg").read_text(encoding="utf-8"))
        pairs = {}
        for row in rows:
            key = row["scene"], row["radius_mm"], row["angle_deg"]
            pairs.setdefault(key, {})[row["policy"]] = row
            self.assertEqual(int(row["full_scores"]) + int(row["rejected"]), int(row["rounds"]) * 25)
            self.assertLessEqual(int(row["conditional_scores"]), int(row["full_scores"]))
            if row["scene"] != "open":
                self.assertGreater(float(row["min_gap_mm"]), 0)
        outcomes, extra = Counter(), []
        for pair in pairs.values():
            base, fine = pair["fixed"], pair["fine"]
            outcomes[base["outcome"], fine["outcome"]] += 1
            if base["outcome"] == fine["outcome"] == "reached":
                extra.append(int(fine["rounds"]) - int(base["rounds"]))
            if fine["outcome"] == "timeout":
                self.assertEqual((fine["scene"], fine["fine_rounds"]), ("wide", "0"))
        self.assertEqual(outcomes, {("reached", "reached"): 41,
                                    ("timeout", "reached"): 52, ("timeout", "timeout"): 3})
        self.assertEqual(median(extra), 2)
        for key, total in [("rounds", 5867), ("full_scores", 138172), ("conditional_scores", 9264)]:
            self.assertEqual(sum(int(r[key]) for r in rows), total)

    @unittest.skipUnless(importlib.util.find_spec("mujoco"), "optional MuJoCo simulation")
    def test_controller_with_and_without_refinement(self):
        from reach_suite import MODEL, episode, grid, mj

        model = mj.MjModel.from_xml_string(MODEL)
        np.testing.assert_array_equal(grid("fine", 0.100), COMMANDS / 4)
        np.testing.assert_array_equal(grid("fine", 0.101), COMMANDS)
        self.assertEqual(episode(model, 300, -120, "open", "fixed").outcome, "timeout")
        self.assertEqual(episode(model, 300, -120, "open", "fine").outcome, "reached")
        stuck = episode(model, 600, 30, "wide", "fine")
        self.assertEqual((stuck.outcome, stuck.fine_rounds), ("timeout", 0))
