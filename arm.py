"""Batched finite-horizon action selection for a planar two-joint arm."""

from dataclasses import dataclass
from itertools import product

import numpy as np

L1, L2 = 0.40, 0.30  # metres
DT, STEPS = 0.02, 12
COMMANDS = np.array(list(product(np.linspace(-1.5, 1.5, 5), repeat=2)))  # rad/s


@dataclass(frozen=True)
class Batch:
    xy: np.ndarray        # (B, A, T, 2) sampled tip positions, including the start
    target: np.ndarray    # (B, 2)
    obstacle: np.ndarray  # (B, 2) excluded disk centre
    radius: np.ndarray    # (B,)


@dataclass(frozen=True)
class Decision:
    action: np.ndarray  # -1 if no command is feasible
    cost: np.ndarray
    eligible: np.ndarray
    scored: np.ndarray


def tip(q):
    """Forward kinematics for (..., 2) shoulder and relative elbow angles."""
    a, b = q[..., 0], q[..., 0] + q[..., 1]
    return np.stack((L1 * np.cos(a) + L2 * np.cos(b),
                     L1 * np.sin(a) + L2 * np.sin(b)), axis=-1)


def predict(q):
    """Cheap kinematic rollout used only by the synthetic benchmark."""
    times = DT * np.arange(STEPS + 1)
    return tip(q[:, None, None, :] + times[:, None] * COMMANDS[:, None, :])


def norm2(v):
    return v[..., 0] ** 2 + v[..., 1] ** 2


def path_cost(batch, rows, actions):
    """Nonnegative mean squared tracking loss over the intermediate samples."""
    delta = batch.xy[rows, actions, 1:-1] - batch.target[rows, None]
    return 0.10 * norm2(delta).mean(axis=-1)


def choose(batch, *, conditional, commands=COMMANDS):
    """Minimise (cost, command index). Both modes check every exclusion sample."""
    xy = batch.xy
    if xy.ndim != 4 or xy.shape[1] != len(COMMANDS) or xy.shape[2] < 3 or xy.shape[3] != 2:
        raise ValueError("expected a tip trace for each command with at least 3 samples")
    n = len(xy)
    if (batch.target.shape != (n, 2) or batch.obstacle.shape != (n, 2)
            or batch.radius.shape != (n,) or np.any(batch.radius < 0)):
        raise ValueError("invalid target or obstacle")
    if not all(np.isfinite(a).all() for a in (xy, batch.target, batch.obstacle, batch.radius)):
        raise ValueError("non-finite input")

    if commands.shape != COMMANDS.shape or not np.isfinite(commands).all():
        raise ValueError("expected 25 finite pairs of joint velocities")
    clearance2 = norm2(xy - batch.obstacle[:, None, None])
    allowed = np.all(clearance2 > batch.radius[:, None, None] ** 2, axis=2)
    lower = norm2(xy[:, :, -1] - batch.target[:, None]) + 0.0005 * norm2(commands)
    lower[~allowed] = np.inf
    exact = np.full_like(lower, np.inf)
    pending = allowed.copy()
    if conditional:
        # Score one legal incumbent per nonempty row. A bound equal to its
        # score can still tie, so keep that candidate for the index tie-break.
        rows = np.flatnonzero(allowed.any(axis=1))
        first = lower[rows].argmin(axis=1)
        best = lower[rows, first] + path_cost(batch, rows, first)
        exact[rows, first] = best
        pending[rows] = lower[rows] <= best[:, None]
        pending[rows, first] = False
    rows, acts = np.nonzero(pending)
    exact[rows, acts] = lower[rows, acts] + path_cost(batch, rows, acts)
    winner = exact.argmin(axis=1)
    cost = exact[np.arange(n), winner]
    winner[~allowed.any(axis=1)] = -1
    return Decision(winner, cost, allowed.sum(axis=1), np.isfinite(exact).sum(axis=1))
