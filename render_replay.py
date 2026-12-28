"""Capture the unmodified MuJoCo demo and render its executed poses to a GIF."""

from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path
from unittest.mock import patch

import matplotlib
import numpy as np
from PIL import Image, ImageDraw, ImageFont

import mujoco_demo as demo


@dataclass
class Pose:
    time: float
    points: np.ndarray
    turn: int


def capture():
    """Observe the controller and plant. Rollout probes are separate MjData objects."""
    plans, poses = [], []
    rollouts, choose, advance = demo.rollouts, demo.choose, demo.advance
    plant = None

    def record(state, turn):
        p = np.array([state.body("upper").xpos[:2], state.body("lower").xpos[:2],
                      state.site("tip").xpos[:2]])
        poses.append(Pose(state.time, p, turn))

    def forecast(model, current):
        nonlocal plant
        plant = current
        if not poses:
            record(current, 1)
        return rollouts(model, current)

    def score(batch, *, conditional):
        decision = choose(batch, conditional=conditional)
        if conditional:
            plans.append((batch, decision))
        return decision

    def step(model, state, command):
        output = advance(model, state, command)
        if state is plant:
            record(state, len(plans))
        return output

    with patch.object(demo, "rollouts", forecast), patch.object(demo, "choose", score), \
            patch.object(demo, "advance", step):
        demo.run()  # Includes the exhaustive and conditional agreement checks.

    np.testing.assert_allclose(np.diff([p.time for p in poses]), demo.DT, atol=1e-12)
    for pose in poses:
        lengths = np.linalg.norm(np.diff(pose.points, axis=0), axis=1)
        np.testing.assert_allclose(lengths, [demo.L1, demo.L2], atol=1e-12)
    return poses, plans


# The same transform is applied to both world axes. The origin is the shoulder.
W, H, SCALE, PX = 856, 448, 3, 490
PAPER, INK, MUTED = "#FAF8F2", "#172F36", "#506365"
ORANGE, RUST, SAGE = "#EB5424", "#AF3C17", "#A7B5AD"
LINE, GRID = "#C3CBC4", "#E3E5DC"


def world(point):
    return 92 + PX * point[0], 323 - PX * point[1]


@lru_cache(None)
def font(size, style):
    filename = {"body": "DejaVuSans", "bold": "DejaVuSans-Bold",
                "mono": "DejaVuSansMono"}[style]
    path = Path(matplotlib.get_data_path()) / "fonts" / "ttf" / (filename + ".ttf")
    return ImageFont.truetype(str(path), size * SCALE)


def draw_frame(poses, plans, errors, index):
    img = Image.new("RGB", (W * SCALE, H * SCALE), PAPER)
    pen = ImageDraw.Draw(img)

    def xy(p):
        return tuple(round(v * SCALE) for v in p)

    def label(x, y, text, size=13, color=INK, style="body", anchor="lm"):
        pen.text(xy((x, y)), text, fill=color, font=font(size, style), anchor=anchor)

    def path(points, color=INK, width=1):
        pen.line([xy(p) for p in points], color, round(width * SCALE), joint="curve")

    def dot(p, radius, color, stroke=None, width=1):
        x, y = p
        pen.ellipse([xy((x-radius, y-radius)), xy((x+radius, y+radius))],
                    color, stroke, round(width * SCALE))

    pose = poses[index]
    batch, result = plans[pose.turn - 1]
    label(30, 33, "MotorBrain", 24, style="bold")
    label(203, 34, "MuJoCo  /  Two-joint arm", 14, MUTED)
    label(825, 34, "Slowed replay of simulation   /   0.125×", 14, MUTED, anchor="rm")
    path([(30, 60), (826, 60)], LINE)
    path([(517, 78), (517, 418)], LINE)

    # The grid and scale bar use metres, as in the MuJoCo model.
    for k in range(-1, 9):
        path([world((k/10, -0.1)), world((k/10, 0.5))], LINE if k == 0 else GRID)
    for k in range(-1, 6):
        path([world((-0.1, k/10)), world((0.8, k/10))], LINE if k == 0 else GRID)
    path([(49, 100), (49, 108), (98, 108), (98, 100)], MUTED, 1.5)
    label(73, 93, "0.1 m", 11, MUTED, "mono", "mm")

    centre = world(batch.obstacle[0])
    r = PX * batch.radius[0]
    dot(centre, r, "#E8E8DF", MUTED, 1.5)
    for offset in np.arange(-r + 2, r - 1, 5):
        half = np.sqrt((r - 1)**2 - offset**2)
        delta = np.array([[offset-half, offset+half], [offset+half, offset-half]])
        path(centre + delta / np.sqrt(2), SAGE, 1.0)

    target = world(batch.target[0])
    trail = [world(p.points[-1]) for p in poses[:index+1]]
    if index:
        path(trail, ORANGE, 3.5)
    for j, p in enumerate(trail):
        if j == 0 or (j + 1 < len(poses) and poses[j].turn != poses[j+1].turn):
            dot(p, 3.7, PAPER, ORANGE, 2)

    shoulder, elbow, tip = [world(p) for p in pose.points]
    path([shoulder, elbow], INK, 19)
    path([elbow, tip], INK, 14)
    path([shoulder, elbow], MUTED, 2)
    path([elbow, tip], MUTED, 1.5)
    for p, radius in ((shoulder, 15), (elbow, 13), (tip, 8)):
        dot(p, radius, INK)
        dot(p, radius * 0.60, PAPER)
        dot(p, radius * 0.29, INK)
    dot(target, 10, None, ORANGE, 1.7)
    dot(target, 5, ORANGE, PAPER, 1.3)

    dot((53, 412), 5, ORANGE)
    label(66, 412, "Target", 13)
    path([(148, 412), (170, 412)], ORANGE, 3)
    label(182, 412, "Tip path", 13)
    dot((287, 412), 6, "#E8E8DF", MUTED, 1.5)
    label(301, 412, "Tip exclusion zone", 13)

    label(548, 94, "TIP ERROR", 13, MUTED, "bold")
    reading = f"{errors[index]:.1f}"
    label(545, 139, reading, 45, INK, "bold")
    label(557 + font(45, "bold").getlength(reading)/SCALE, 146, "mm", 20, MUTED)
    ymax = 100 * np.ceil(max(errors) / 100)
    for val in (ymax, ymax / 2, 0):
        y = 276 - 88 * val / ymax
        label(575, y, f"{val:.0f}", 12, MUTED, "mono", "rm")
        path([(586, y), (825, y)], GRID if val else LINE)
    curve = [(586 + 239 * p.time / poses[-1].time, 276 - 88 * e / ymax)
             for p, e in zip(poses[:index+1], errors)]
    if index:
        path(curve, ORANGE, 2.5)
    dot(curve[-1], 4, ORANGE)
    label(586, 293, "0 s", 11, MUTED, "mono")
    label(825, 293, f"{poses[-1].time:.2f} s", 11, MUTED, "mono", "rm")
    rows = [("Simulation time", f"{pose.time:.2f} s"),
            ("Planning round", f"{pose.turn} / {len(plans)}"),
            ("Path scores / eligible", f"{result.scored[0]} / {result.eligible[0]}")]
    for i, (name, value) in enumerate(rows):
        y = 338 + 37*i
        path([(548, y-19), (825, y-19)], LINE)
        label(548, y, name, 14, MUTED)
        label(825, y, value, 16, INK, "mono", "rm")
    return img.resize((W, H), Image.Resampling.LANCZOS)


def main():
    poses, plans = capture()
    errors = [1e3*np.linalg.norm(p.points[-1] - plans[p.turn-1][0].target[0]) for p in poses]
    frames = [draw_frame(poses, plans, errors, i) for i in range(len(poses))]
    palette = frames[-1].quantize(192)
    gif = [frame.quantize(palette=palette, dither=Image.Dither.NONE) for frame in frames]
    duration = round(1000 * demo.DT * 8)
    gif[0].save("replay.gif", save_all=True, append_images=gif[1:],
                duration=[duration]*(len(poses)-1) + [1280], loop=0, disposal=1)
    print(f"Saved {len(poses)} samples with {duration} ms frame intervals and a final hold.")


if __name__ == "__main__":
    main()
