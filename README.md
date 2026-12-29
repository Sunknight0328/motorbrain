# MotorBrain · Two-joint arm control

**41 → 93 successful reaches in 96 paired MuJoCo cases.** The original velocity grid often left the tip just outside a 25 mm goal. A finer grid near the target recovered 52 timeouts and kept all 41 previous successes. Both policies consider 25 commands per round.

This independent, AI-assisted public experiment tests two different changes. Finer commands improve reachability on this grid. Conditional scoring reduces the work required to choose a command. The original project's separate figures appear [below](#original-project-and-scope).

![MuJoCo target grid with 41 shared successes, 52 additional reaches with refinement and 3 shared timeouts, all with a wide exclusion disk.](reaches.svg)

## What changed and what still fails

The baseline tries five joint velocities spaced 0.75 rad/s apart on each axis. Inside **100 mm** of a goal, the new policy divides each velocity by four. This decreases the spacing to 0.1875 rad/s and also lowers the maximum speed. The effort penalty uses the actual commanded velocities. Each round predicts 240 ms of motion and executes the first 80 ms.

| Measurement | Fixed grid | Near-goal refinement |
| --- | ---: | ---: |
| Reached below 25 mm within 60 rounds | 41 / 96 | 93 / 96 |
| Median terminal tip error over all cases | 27.08 mm | 21.53 mm |
| Planning rounds, including failures | 3,932 | 1,935 |
| Legal paths scored by exhaustive selection | 93,658 | 44,514 |
| Legal paths scored by conditional selection | 5,448 | 3,816 |

**Trade-off.** Across the 41 cases both policies solved, the median paired change was **two extra planning rounds**. A smaller step can slow an already successful approach. In one open case (300 mm, −120°), the baseline timed out at 29.77 mm. Refinement reached 21.78 mm in 25 rounds.

**Failure analysis.** Both policies timed out on three 600 mm targets (−120°, −90°, +30°) with the wide disk. None entered the 100 mm switching range. A finer final approach cannot resolve these cases. A future experiment could compare longer-horizon routing around the disk.

**Scoring check.** At all **5,867** planning rounds, exhaustive and conditional selection returned identical actions and costs on the same rollouts. Conditional selection skipped 93.30% of legal path scores (138,172 → 9,264). Both selectors still simulate every candidate. This count alone establishes no CPU speedup.

### Reproduce the comparison

```sh
python -m pip install -r requirements.txt "mujoco==3.17.0"
python reach_suite.py
python plot_reaches.py
python -m unittest -v
```

[The suite](reach_suite.py) writes [all 192 episode records](reaches.csv). [The plotter](plot_reaches.py) reads that CSV. The recorded run used NumPy 2.5.5 and MuJoCo 3.17.0. Tests check the saved results and rerun representative cases with MuJoCo installed.

Each policy starts at rest at joint angles (−0.25, 0.65) radians. The same 24 targets repeat across four layouts. The midpoint disk sits halfway from the initial tip to the target. The arc disk sits 650 mm from the shoulder at half the target angle. Both have a 45 mm radius. The wide arc increases it to 100 mm. The open layout keeps the disk outside the workspace. The arc layouts were added to stress the initial open and midpoint comparison.

Every executed tip sample must match its predicted position and stay outside the disk. Sampling every 20 ms leaves motion between samples and link collisions unchecked. These cases share one starting posture and deterministic dynamics. Results describe this small grid only.

## Watch one trajectory

![Slowed MuJoCo replay of a two-joint arm reaching a target in eight planning rounds, with tip error falling from 557.3 to 23.9 mm.](replay.gif)

Each frame shows an executed MuJoCo pose at a 20 ms simulation interval, played at one eighth speed. The orange path traces the tip, with circles at planning boundaries. The hatched disk excludes sampled **tip** positions only. A link may pass through it. The score counter compares the number of full path evaluations with the number of eligible commands in the current round.

To regenerate the GIF after installing MuJoCo, run the following from the repository root. [The rendering script](render_replay.py) observes the original demonstration while it runs, excluding candidate rollouts from the executed trajectory.

```sh
python -m pip install "matplotlib>=3.7" "Pillow>=10"
python render_replay.py
```

## Run the public demo

Use Python 3.10 or newer in a virtual environment. The kinematic benchmark and nine tests require only NumPy. The simulation test skips when MuJoCo is absent.

```sh
python -m pip install -r requirements.txt
python -m unittest -v
python benchmark.py
```

For a separate, headless [MuJoCo simulation](mujoco_demo.py), run the following in the same environment.

```sh
python -m pip install "mujoco>=3.3,<4"
python mujoco_demo.py
```

The simulation rolls out 25 velocity commands for 240 ms each, applies the first 80 ms of the winner and replans. It checks that both selectors agree and that executed tip positions match the chosen rollout. In a local run with MuJoCo 3.17.0, the arm reached a 25 mm tolerance in eight decisions. Tip error fell from 557.3 mm to 23.9 mm and the exclusion check rejected three candidate rollouts.

## Why the selected action stays the same

For a legal command, [the controller](arm.py) decomposes the objective into two parts.

1. The **lower bound** is the squared final tip error plus 0.0005 times the squared command norm.
2. The **remaining cost** is 0.10 times the mean squared tip error at intermediate samples.

The remaining cost cannot be negative. The conditional selector scores a legal command with the smallest bound first. If another command's bound already exceeds that exact score, the other command cannot win. Equal bounds stay eligible and exact ties go to the lowest command index. A row with no legal action returns -1 and infinite cost. The simulator stops on that sentinel.

## Synthetic benchmark

The default run uses 512 trials in each setting, seed 123, and the same precomputed kinematic trajectories for both selectors. The numbers below count **individual legal commands** whose intermediate path cost was computed.

| Setting | Exhaustive | Conditional |
| --- | ---: | ---: |
| Nearby targets | 12,800 | 665 |
| Distant target distribution | 12,800 | 1,620 |
| Disk halfway to target | 10,100 | 564 |
| Tip starts 1 mm from disk | 7,544 | 627 |
| Total | 43,244 | 3,476 |

Both selectors matched on all **2,048 decisions and winning costs**. Conditional scoring skipped 91.96% of legal path scores. This fraction measures work avoided in one part of the selector. The code still computes all trajectories, disk checks and bounds.

[The timing harness](benchmark.py) alternates execution order, warms up both selectors and measures repeated calls with the process CPU clock. It reports median times per batch and the median fractional time saved over paired runs. Try `python benchmark.py --trials 2048 --pairs 10` to explore sensitivity to batch size. Timing includes feasibility checks and excludes trajectory generation, physics and I/O. Hardware, timer resolution and NumPy versions affect timing.

## Original project and scope

The 2026 MotorBrain project reported agreement on 24,320 trials across four settings. On its 10,240 main trials, 85.08% of rounds avoided full scoring and controller CPU time fell by 6.36% against a streamlined baseline with matching storage.

This repository contains a new AI-assisted demonstration of that design question. The original implementation and trial logs are unavailable here. The model, objective and synthetic inputs were constructed independently. The benchmark counts skipped command scores, whereas the original report counted rounds. The two percentages have different denominators.

The disk check covers sampled tip positions only. Links and motion between samples could cross the disk. The simulated arm is a teaching example with no hardware interface or physical safety guarantee.
