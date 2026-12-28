# MotorBrain · Conditional action scoring

Can a two-joint robot arm skip expensive trajectory scores without changing its next command? This project compares an exhaustive controller with one that uses a lower bound to rule out uncompetitive commands. Both check every candidate trajectory against the same exclusion disk.

![Slowed MuJoCo replay of a two-joint arm reaching a target in eight planning rounds, with tip error falling from 557.3 to 23.9 mm.](replay.gif)

Each frame shows an executed MuJoCo pose at a 20 ms simulation interval, played at one eighth speed. The orange path traces the tip, with circles at planning boundaries. The hatched disk excludes sampled **tip** positions only. A link may pass through it. The score counter compares the number of full path evaluations with the number of eligible commands in the current round.

To regenerate the GIF after installing MuJoCo, run the following from the repository root. [The rendering script](render_replay.py) observes the original demonstration while it runs, excluding candidate rollouts from the executed trajectory.

```sh
python -m pip install "matplotlib>=3.7" "Pillow>=10"
python render_replay.py
```

## Run the public demo

Use Python 3.10 or newer in a virtual environment. The benchmark and seven tests require only NumPy.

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
