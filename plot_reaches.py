"""Render every paired result with the Python standard library."""
import csv
from collections import Counter
from pathlib import Path


def plot(rows):
    ink = "#172f36"
    colors = ["#4f655f", "#007869", "#bd4422", "#704985"]
    labels = ["Both reached", "Fine only", "Both missed", "Fixed only"]
    outcomes = {}
    for row in rows:
        key = row["scene"], int(row["radius_mm"]), int(row["angle_deg"]), row["policy"]
        if key in outcomes:
            raise ValueError("duplicate result")
        outcomes[key] = row["outcome"] == "reached"
    scenes = ["open", "midpoint", "arc", "wide"]
    titles = ["Open", "Midpoint", "Arc", "Wide arc"]
    radii = sorted({k[1] for k in outcomes})
    angles = sorted({k[2] for k in outcomes})
    if len(outcomes) != 192 or len(radii) != 3 or len(angles) != 8:
        raise ValueError("expected 96 pairs")
    out = ['<svg xmlns="http://www.w3.org/2000/svg" width="960" height="384" viewBox="0 0 960 384">',
           '<rect width="960" height="384" rx="12" fill="#faf8f2"/>',
           f'<g font-family="Arial, sans-serif" fill="{ink}">']

    def text(x, y, word, size=16, bold=400, anchor="start"):
        out.append(f'<text x="{x}" y="{y}" text-anchor="{anchor}" font-size="{size}" '
                   f'font-weight="{bold}">{word}</text>')

    def mark(x, y, val):
        if val == 0:
            out.append(f'<circle cx="{x}" cy="{y}" r="7" stroke="{colors[val]}" stroke-width="2.5" fill="none"/>')
        elif val == 1:
            out.append(f'<rect x="{x-8}" y="{y-8}" width="16" height="16" rx="3" fill="{colors[val]}"/>')
        else:
            out.append(f'<path d="M{x-7} {y-7}l14 14m-14 0l14 -14" stroke="{colors[val]}" stroke-width="4"/>')

    text(30, 42, "Which targets benefited from finer control?", 27, 700)
    text(930, 42, "MuJoCo    /    96 paired cases", 16, 400, "end")
    text(30, 73, "Each marker compares the same target and exclusion disk. A reach ends below 25 mm of tip error.", 17)
    counts = Counter()
    for i, scene in enumerate(scenes):
        x0 = 176 + i*190
        text(x0+80, 121, titles[i], 19, 700, "middle")
        for j, angle in enumerate(angles):
            x = x0 + j*23
            text(x, 148, str(angle), 11, 400, "middle")
            for k, radius in enumerate(radii):
                y = 177 + k*36
                if i == j == 0:
                    text(31, y+6, str(radius) + " mm", 17, 700)
                hit = tuple(outcomes[scene, radius, angle, p] for p in ("fixed", "fine"))
                val = [(True, True), (False, True), (False, False), (True, False)].index(hit)
                counts[val] += 1
                mark(x, y, val)
    text(30, 119, "Target angle (°)", 14)
    text(30, 148, "Target radius", 14)
    out.append('<path d="M30 283H930" stroke="#bac7c5"/>')
    for j in range(4):
        x = 44 + 225*j
        mark(x, 316, j)
        text(x+20, 322, f"{labels[j]}  {counts[j]}", 17, 700)
    text(30, 360, "Fixed uses one velocity grid. Fine quarters the velocity steps within 100 mm of the target.", 16)
    out.append("</g></svg>")
    return "\n".join(out) + "\n"


if __name__ == "__main__":
    with Path("reaches.csv").open(encoding="utf-8", newline="") as source:
        Path("reaches.svg").write_text(plot(csv.DictReader(source)), encoding="utf-8", newline="\n")
