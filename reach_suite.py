"""Paired, headless MuJoCo evaluation on a fixed polar grid."""

import csv
from dataclasses import asdict, dataclass
from itertools import product
from pathlib import Path

import mujoco as mj
import numpy as np

from arm import Batch, COMMANDS, choose
from mujoco_demo import MODEL, advance, rollouts

RADII_MM = (300, 450, 600)
ANGLES_DEG = (-120, -90, -60, -30, 30, 60, 90, 120)
LIMIT, EXECUTE = 60, 4
TOLERANCE = 0.025
SCENES = ("open", "midpoint", "arc", "wide")
POLICIES = ("fixed", "fine")


@dataclass(frozen=True)
class Run:
    radius_mm: int
    angle_deg: int
    scene: str
    policy: str
    outcome: str
    rounds: int
    fine_rounds: int
    final_error_mm: float
    min_gap_mm: float | None
    rejected: int
    full_scores: int
    conditional_scores: int


def grid(policy, error):
    if policy not in POLICIES:
        raise ValueError("unknown velocity policy")
    return COMMANDS / 4 if policy == "fine" and error <= 0.100 else COMMANDS


def episode(model, radius_mm, angle_deg, scene, policy, limit=LIMIT):
    """Run both selectors at every visited state, then execute their common action."""
    if limit < 1:
        raise ValueError("an episode needs at least one planning round")
    state = mj.MjData(model)
    state.qpos[:] = [-0.25, 0.65]
    mj.mj_forward(model, state)
    start = state.site("tip").xpos[:2].copy()
    theta = np.deg2rad(angle_deg)
    target = radius_mm / 1000 * np.array([np.cos(theta), np.sin(theta)])
    if scene not in SCENES:
        raise ValueError("unknown scene")
    # Put the open scene's disk outside the 700 mm workspace.
    arc = 0.65 * np.array([np.cos(theta / 2), np.sin(theta / 2)])
    centre = {
        "open": np.array([2., 0.]),
        "midpoint": (start + target) / 2,
        "arc": arc, "wide": arc,
    }[scene]
    radius = 0.100 if scene == "wide" else 0.045
    gap = np.linalg.norm(start - centre) - radius
    error = np.linalg.norm(start - target)
    if gap <= 0 or np.linalg.norm(target - centre) <= radius or error < TOLERANCE:
        raise ValueError("invalid start or target")
    fine = rejected = full_scores = conditional_scores = 0
    outcome = "timeout"
    for cycle in range(1, limit + 1):
        commands = grid(policy, error)
        fine += int(policy == "fine" and error <= 0.100)
        trace = rollouts(model, state, commands)
        batch = Batch(trace[None], target[None], centre[None], np.array([radius]))
        full = choose(batch, conditional=False, commands=commands)
        sparse = choose(batch, conditional=True, commands=commands)
        if full.action[0] != sparse.action[0] or full.cost[0] != sparse.cost[0]:
            raise AssertionError("conditional scoring changed the decision")
        if not (sparse.scored[0] <= full.scored[0] == full.eligible[0]):
            raise AssertionError("invalid score count")
        rejected += len(commands) - int(full.eligible[0])
        full_scores += int(full.scored[0])
        conditional_scores += int(sparse.scored[0])
        action = sparse.action[0]
        if action < 0:
            outcome = "blocked"
            break
        for step in range(1, EXECUTE + 1):
            actual = advance(model, state, commands[action])
            if not np.all(np.abs(actual - trace[action, step]) <= 1e-10):
                raise AssertionError("executed tip deviates from simulated rollout")
            gap = min(gap, np.linalg.norm(actual - centre) - radius)
            if gap <= 0:
                raise AssertionError("sampled tip entered exclusion disk")
        error = np.linalg.norm(actual - target)
        if error < TOLERANCE:
            outcome = "reached"
            break
    return Run(radius_mm, angle_deg, scene, policy, outcome, cycle, fine,
               round(float(error * 1000), 3),
               round(float(gap * 1000), 6) if scene != "open" else None,
               rejected, full_scores, conditional_scores)


def report(runs):
    print(f"MuJoCo {mj.__version__}, NumPy {np.__version__}")
    for policy in POLICIES:
        selected = [r for r in runs if r.policy == policy]
        print(policy)
        for scene in SCENES:
            rows = [r for r in selected if r.scene == scene]
            hits = sum(r.outcome == "reached" for r in rows)
            print(f"  {scene}: {hits}/{len(rows)} reached")
        print("  median terminal error (mm):", np.median([r.final_error_mm for r in selected]))
        print("  matching decisions:", sum(r.rounds for r in selected))
        print("  path scores (full, conditional):", sum(r.full_scores for r in selected),
              sum(r.conditional_scores for r in selected))


def main():
    model = mj.MjModel.from_xml_string(MODEL)
    runs = [episode(model, *args) for args in product(RADII_MM, ANGLES_DEG, SCENES, POLICIES)]
    report(runs)
    with Path("reaches.csv").open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=asdict(runs[0]), lineterminator="\n")
        writer.writeheader()
        writer.writerows(map(asdict, runs))


if __name__ == "__main__":
    main()
