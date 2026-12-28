"""Paired benchmark. The public demo generates its own four synthetic settings."""

import argparse
from statistics import median
from time import perf_counter_ns, process_time_ns

import numpy as np

from arm import Batch, choose, predict, tip


def scenes(n, seed):
    rng = np.random.default_rng(seed)
    for name in ("close", "far", "obstructed", "near-boundary"):
        q = rng.uniform(-2.5, 2.5, (n, 2))
        xy = predict(q)
        target = tip(q + rng.uniform(-0.30, 0.30, q.shape))
        centre = np.full((n, 2), 2.0)
        radius = np.full(n, 0.05)
        if name == "far":
            target = tip(rng.uniform(-np.pi, np.pi, q.shape))
        if name == "obstructed":
            centre = (tip(q) + target) / 2
            radius = np.linalg.norm(target - tip(q), axis=1) * 0.18
        if name == "near-boundary":
            angle = rng.uniform(0, 2 * np.pi, n)
            centre = tip(q) + 0.051 * np.stack((np.cos(angle), np.sin(angle)), axis=1)
        yield name, Batch(xy, target, centre, radius)


def measure(batch, pairs):
    # Calibrate equal inner loop counts outside the timer. On some Windows
    # systems the CPU clock advances in roughly 16 ms increments.
    start = perf_counter_ns()
    full = choose(batch, conditional=False)
    partial = choose(batch, conditional=True)
    elapsed_ns = max(1, perf_counter_ns() - start)
    loops = max(1, min(1500, round(180_000_000 / elapsed_ns)))
    for field in ("action", "cost", "eligible"):
        np.testing.assert_array_equal(getattr(full, field), getattr(partial, field))
    timings = []
    for i in range(pairs):
        elapsed = {}
        for mode in ((False, True) if i % 2 == 0 else (True, False)):
            start = process_time_ns()
            for _ in range(loops):
                choose(batch, conditional=mode)
            elapsed[mode] = (process_time_ns() - start) / (1e6 * loops)
        timings.append((elapsed[False], elapsed[True]))
    return full, partial, timings


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--trials", type=int, default=512, help="trials per setting")
    parser.add_argument("--pairs", type=int, default=6, help="paired timing repetitions")
    parser.add_argument("--seed", type=int, default=123)
    args = parser.parse_args()
    if args.trials < 1 or args.pairs < 1:
        parser.error("trial and pair counts must be positive")

    print("setting          decisions  full scores  conditional  full ms  cond ms")
    total = kept = 0
    all_pairs = np.zeros((args.pairs, 2))
    for name, batch in scenes(args.trials, args.seed):
        full, partial, times = measure(batch, args.pairs)
        all_pairs += times
        required, used = full.scored.sum(), partial.scored.sum()
        total += required
        kept += used
        t_full, t_cond = np.median(times, axis=0)
        print(f"{name:<16} {len(full.action):>9} {required:>12} {used:>12}"
              f" {t_full:>8.2f} {t_cond:>8.2f}")
    print(f"Matched {4 * args.trials} decisions and winning costs.")
    print(f"Skipped {total-kept:,} of {total:,} legal path scores ({1-kept/total:.2%}).")
    valid = [(a, b) for a, b in all_pairs if a > 0 and b > 0]
    if len(valid) == args.pairs:
        print(f"Median paired CPU time saved: {median(1-b/a for a,b in valid):+.2%}")
    else:
        print("CPU timer resolution too low. Increase --trials.")


if __name__ == "__main__":
    main()
