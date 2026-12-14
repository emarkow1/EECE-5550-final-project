"""Figure: how the line-of-sight sensor stops each ray at the first occupied
cell, so cells behind an obstacle stay unknown even when they are in range.

Run:
    python sensor_demo.py                    # opens a window
    python sensor_demo.py --save sensor.png  # save the figure
"""
import argparse

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.colors import ListedColormap
from matplotlib.lines import Line2D
from matplotlib.patches import Circle, Patch

from occupancy import BeliefGrid
from sensor import Sensor


def example_world(size=31):
    """Small map (True = free): a wall to the upper right of the robot and a
    pillar to its lower left. Returns (truth, robot position)."""
    truth = np.ones((size, size), dtype=bool)
    truth[[0, -1], :] = truth[:, [0, -1]] = False   # outer walls
    truth[6:9, 17:27] = False                       # wall
    truth[19:22, 9:12] = False                      # pillar
    return truth, (size // 2, size // 2)


def trace(ray, pos, truth):
    """Split one ray into the cells it reveals and the cells it never reaches.
    Returns (seen, blocked, hit): hit is the occupied cell that stopped it, or None."""
    H, W = truth.shape
    seen, blocked, hit = [], [], None
    for dr, dc in ray:
        cell = (pos[0] + dr, pos[1] + dc)
        if not (0 <= cell[0] < H and 0 <= cell[1] < W):
            break
        if hit is None:
            seen.append(cell)
            if not truth[cell]:
                hit = cell
        else:
            blocked.append(cell)
    return seen, blocked, hit


def pick_example_ray(sensor, pos, truth):
    """The ray that stops at an obstacle with the most cells hidden behind it."""
    best, best_len = None, -1
    for ray in sensor.rays:
        seen, blocked, hit = trace(ray, pos, truth)
        if hit is not None and len(blocked) > best_len:
            best, best_len = ray, len(blocked)
    return best


def _cells_to_xy(pos, cells):
    """Polyline through cell centres, starting at the robot (x = col, y = row)."""
    pts = [pos] + list(cells)
    return [c for _, c in pts], [r for r, _ in pts]


def figure(radius=12, size=31):
    truth, pos = example_world(size)
    sensor = Sensor.disk(radius)
    rows, cols, occupied = sensor.sense(pos, truth)
    belief = BeliefGrid(truth.shape)
    belief.update(rows, cols, occupied)

    # Cells inside the sensor's range, and which of them were observed.
    in_range = np.zeros(truth.shape, dtype=bool)
    rr, cc = np.nonzero(sensor.mask)
    rr, cc = rr + pos[0] - radius, cc + pos[1] - radius
    ok = (rr >= 0) & (rr < size) & (cc >= 0) & (cc < size)
    in_range[rr[ok], cc[ok]] = True
    observed = np.zeros(truth.shape, dtype=bool)
    observed[rows, cols] = True
    shadow = in_range & ~observed

    fig, axes = plt.subplots(1, 3, figsize=(15, 5.4))
    for ax in axes:
        ax.set_xticks(np.arange(-0.5, size, 1), minor=True)
        ax.set_yticks(np.arange(-0.5, size, 1), minor=True)
        ax.grid(which="minor", color="0.85", lw=0.3)
        ax.tick_params(which="both", length=0, labelbottom=False, labelleft=False)

    def draw_robot(ax):
        ax.plot(pos[1], pos[0], "o", ms=10, mfc="dodgerblue", mec="black", zorder=10)

    # 1. True map and sensor range.
    ax = axes[0]
    ax.imshow(truth, cmap="gray", vmin=0, vmax=1)
    ax.add_patch(Circle((pos[1], pos[0]), radius + 0.5, fill=False, ls="--", lw=1.5,
                        color="dodgerblue"))
    draw_robot(ax)
    ax.set_title("1. True map and sensor range")

    # 2. Every ray: solid until it stops, dashed through the cells it never reaches.
    ax = axes[1]
    ax.imshow(truth, cmap="gray", vmin=0, vmax=1, alpha=0.35)
    example = pick_example_ray(sensor, pos, truth)
    for ray in sensor.rays:
        seen, blocked, hit = trace(ray, pos, truth)
        x, y = _cells_to_xy(pos, seen)
        ax.plot(x, y, color="tab:green", lw=0.6, alpha=0.7)
        if blocked:
            bx, by = _cells_to_xy(seen[-1], blocked)
            ax.plot(bx, by, color="0.55", lw=0.5, ls=":", alpha=0.8)
        if hit is not None:
            ax.plot(hit[1], hit[0], "s", ms=3, color="tab:red", alpha=0.8)
    # Highlight one ray as a worked example.
    seen, blocked, hit = trace(example, pos, truth)
    for (r, c) in seen[:-1]:
        ax.add_patch(plt.Rectangle((c - 0.5, r - 0.5), 1, 1, color="tab:green", alpha=0.45))
    ax.add_patch(plt.Rectangle((hit[1] - 0.5, hit[0] - 0.5), 1, 1, color="tab:red", alpha=0.8))
    for (r, c) in blocked:
        ax.add_patch(plt.Rectangle((c - 0.5, r - 0.5), 1, 1, fill=False, hatch="////",
                                   ec="tab:purple", lw=0.8))
    x, y = _cells_to_xy(pos, seen)
    ax.plot(x, y, color="darkgreen", lw=2.5)
    bx, by = _cells_to_xy(seen[-1], blocked)
    ax.plot(bx, by, color="tab:purple", lw=2, ls="--")
    draw_robot(ax)
    ax.set_title("2. Rays stop at the first occupied cell")
    ax.legend(handles=[
        Line2D([], [], color="tab:green", lw=2, label="ray: cells revealed"),
        Line2D([], [], marker="s", ls="", color="tab:red", label="occupied cell that stops it"),
        Line2D([], [], color="tab:purple", lw=2, ls="--", label="beyond the hit: never reached"),
    ], loc="lower right", fontsize=8, framealpha=0.95)

    # 3. What the robot learns from this one scan.
    ax = axes[2]
    # 0 unknown, 1 seen free, 2 seen occupied, 3 in range but hidden (shadow)
    img = np.zeros(truth.shape, dtype=int)
    img[belief.free()] = 1
    img[belief.occupied()] = 2
    img[shadow] = 3
    cmap = ListedColormap(["0.6", "white", "black", "#c9a3e6"])
    ax.imshow(img, cmap=cmap, vmin=0, vmax=3)
    ax.add_patch(Circle((pos[1], pos[0]), radius + 0.5, fill=False, ls="--", lw=1.5,
                        color="dodgerblue"))
    draw_robot(ax)
    ax.set_title(f"3. Robot's map: {shadow.sum()} in-range cells stay unknown")
    ax.legend(handles=[
        Patch(fc="white", ec="0.5", label="seen free"),
        Patch(fc="black", label="seen occupied"),
        Patch(fc="#c9a3e6", label="in range, hidden behind an obstacle"),
        Patch(fc="0.6", label="out of range (unknown)"),
    ], loc="lower right", fontsize=8, framealpha=0.95)

    fig.suptitle("Line-of-sight sensing: occupied cells block the ray, so the cells behind "
                 "them are not revealed", fontsize=13)
    fig.tight_layout(rect=(0, 0, 1, 0.95))
    return fig


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--radius", type=int, default=12, help="sensor radius in cells (default 12)")
    ap.add_argument("--save", default=None, help="save the figure to this file instead of showing it")
    args = ap.parse_args()
    fig = figure(args.radius)
    if args.save:
        fig.savefig(args.save, dpi=150, bbox_inches="tight")
        print("saved", args.save)
    else:
        plt.show()
