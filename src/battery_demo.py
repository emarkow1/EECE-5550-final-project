"""Animated battery demo: the robot explores from charging station S0, its battery
drains as it moves, and it drives back to the nearest station to recharge to 100%
whenever it couldn't make another move and still get home.

The robot still picks exploration moves at random (like the demo in main.py).
Swap choose_move() for a frontier planner later; the battery check, return trip,
and visual stay the same.

Run:
    python battery_demo.py                       # first sample map, opens a window
    python battery_demo.py --map 1 --capacity 120
    python battery_demo.py --save battery.gif    # save a GIF for slides
"""
import argparse
import glob
import os

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.animation import FuncAnimation, PillowWriter
from matplotlib.patches import Rectangle

from battery import Battery, dist_to_stations, path_cost, path_to_station
from main import build_unknown_map, downsample, get_stations, load_map
from sensor import Sensor, bresenham
from stations import nearest_free, plot_stations

MOVES = [(-1, 0), (1, 0), (0, -1), (0, 1), (-1, -1), (-1, 1), (1, -1), (1, 1)]


def choose_move(pos, passable, radius, rng, tries=30):
    """Yield random straight-line moves through known-free cells (placeholder for a real planner)."""
    H, W = passable.shape
    for _ in range(tries):
        dr, dc = MOVES[rng.integers(len(MOVES))]
        n = int(rng.integers(1, radius + 1))
        cand = (pos[0] + dr * n, pos[1] + dc * n)
        if not (0 <= cand[0] < H and 0 <= cand[1] < W):
            continue
        line = bresenham(*pos, *cand)
        if all(passable[p] for p in line):
            yield line


def simulate(map_path, scale=8, radius=8, capacity=None, reserve=2.0, steps=120,
             cells_per_frame=2, charge_frames=8, seed=14, cost=None):
    """Run the robot and record one snapshot per animation frame.

    capacity: battery size in energy units (cells travelled when cost is all ones).
              Default 0.4 * (rows + cols) of the downsampled map.
    reserve:  energy always kept in hand on top of the trip home.
    cost:     optional terrain-cost array the size of the downsampled map.
    """
    rng = np.random.default_rng(seed)
    truth = downsample(load_map(map_path), scale)
    stations = [nearest_free(truth, (r // scale, c // scale)) for r, c in get_stations(map_path, load_map(map_path))]
    if capacity is None:
        capacity = 0.4 * sum(truth.shape)
    belief = build_unknown_map(truth)
    sensor = Sensor.disk(radius)
    battery = Battery(capacity)

    pos = stations[0]
    belief.update(*sensor.sense(pos, truth))
    trail, frames = [pos], []
    stats = dict(energy=0.0, recharges=0, min_level=1.0)

    def snap(mode):
        frames.append(dict(pos=pos, n_trail=len(trail), level=battery.fraction, mode=mode,
                           energy=stats["energy"], recharges=stats["recharges"],
                           belief=(belief.prob() * 255).astype(np.uint8)))

    def walk(path, mode):
        nonlocal pos
        for i, nxt in enumerate(path[1:], 1):
            e = path_cost([pos, nxt], cost)
            battery.drain(e)  # raises if the robot is ever stranded
            stats["energy"] += e
            stats["min_level"] = min(stats["min_level"], battery.fraction)
            pos = nxt
            trail.append(pos)
            belief.update(*sensor.sense(pos, truth))
            if i % cells_per_frame == 0 or i == len(path) - 1:
                snap(mode)

    snap("Docked at S0")
    moves, stuck = 0, 0
    while moves < steps and stuck < 5:
        passable = belief.free()
        dist, nxt = dist_to_stations(passable, stations, cost)
        for line in choose_move(pos, passable, radius, rng):
            # Energy check: after this move, can the robot still reach a station?
            if battery.level - path_cost(line, cost) - dist[line[-1]] >= reserve:
                walk(line, "Exploring")
                moves += 1
                stuck = 0
                break
        else:
            # No safe move left: drive to the nearest station and recharge.
            home = path_to_station(pos, nxt)
            s = stations.index(home[-1])
            if len(home) > 1:
                walk(home, f"Returning to S{s}")
            elif battery.fraction > 0.999:
                stuck += 1  # full battery at a station and still nowhere to go
                continue
            stats["recharges"] += 1
            start = battery.level
            for k in range(1, charge_frames + 1):
                battery.level = start + (battery.capacity - start) * k / charge_frames
                snap(f"Charging at S{s}")

    free_true = truth.sum()
    explored = (belief.free() & truth).sum() / free_true
    summary = dict(capacity=capacity, energy=stats["energy"], recharges=stats["recharges"],
                   min_battery=stats["min_level"], explored=explored, frames=len(frames))
    return truth, stations, trail, frames, summary


def animate(truth, stations, trail, frames, summary, interval=60):
    fig = plt.figure(figsize=(13, 7.5))
    gs = fig.add_gridspec(2, 3, width_ratios=[1, 1, 0.16], height_ratios=[3, 1.1],
                          hspace=0.3, wspace=0.12)
    ax_t, ax_b, ax_bat = fig.add_subplot(gs[0, 0]), fig.add_subplot(gs[0, 1]), fig.add_subplot(gs[0, 2])
    ax_h = fig.add_subplot(gs[1, :])

    tr = np.array(trail)
    ax_t.imshow(truth, cmap="gray")
    ax_t.set_title("True map")
    belief_img = ax_b.imshow(255 - frames[0]["belief"], cmap="gray", vmin=0, vmax=255)
    ax_b.set_title("Robot's map")
    path_lines, robots = [], []
    for ax in (ax_t, ax_b):
        plot_stations(ax, stations)
        path_lines.append(ax.plot([], [], "r-", lw=1)[0])
        robots.append(ax.plot([], [], "o", ms=8, mfc="dodgerblue", mec="black", zorder=7)[0])
        ax.axis("off")

    # Battery gauge
    ax_bat.set_xlim(0, 1)
    ax_bat.set_ylim(0, 1.08)
    ax_bat.axis("off")
    ax_bat.add_patch(Rectangle((0.15, 0), 0.7, 1, fill=False, lw=2))
    ax_bat.add_patch(Rectangle((0.35, 1.0), 0.3, 0.04, color="black"))  # battery tip
    fill = ax_bat.add_patch(Rectangle((0.15, 0), 0.7, 1, color="limegreen"))
    pct = ax_bat.text(0.5, -0.07, "", ha="center", va="top", fontsize=13, weight="bold")
    ax_bat.set_title("Battery")

    # Battery history
    E = np.array([f["energy"] for f in frames])
    L = np.array([f["level"] for f in frames]) * 100
    ax_h.set_xlim(0, max(E[-1], 1))
    ax_h.set_ylim(0, 105)
    ax_h.set_xlabel("Energy used")
    ax_h.set_ylabel("Battery %")
    ax_h.grid(alpha=0.3)
    hist, = ax_h.plot([], [], color="tab:blue")

    status = fig.suptitle("", fontsize=13)

    def color(level):
        return "limegreen" if level > 0.5 else "orange" if level > 0.2 else "red"

    def update(i):
        f = frames[i]
        n = f["n_trail"]
        belief_img.set_data(255 - f["belief"])
        for line, dot in zip(path_lines, robots):
            line.set_data(tr[:n, 1], tr[:n, 0])
            dot.set_data([f["pos"][1]], [f["pos"][0]])
        fill.set_height(f["level"])
        fill.set_color(color(f["level"]))
        pct.set_text(f"{f['level'] * 100:.0f}%")
        hist.set_data(E[:i + 1], L[:i + 1])
        status.set_text(f"{f['mode']}   |   energy used {f['energy']:.0f}   |   recharges {f['recharges']}")
        return []

    anim = FuncAnimation(fig, update, frames=len(frames), interval=interval, repeat=False)
    return fig, anim


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--map", type=int, default=0, help="index of the map in 'sample maps' (default 0)")
    ap.add_argument("--capacity", type=float, default=None, help="battery capacity in energy units")
    ap.add_argument("--steps", type=int, default=120, help="number of exploration moves")
    ap.add_argument("--radius", type=int, default=8, help="sensor radius in (downsampled) cells")
    ap.add_argument("--scale", type=int, default=8, help="map downsampling factor")
    ap.add_argument("--seed", type=int, default=14)
    ap.add_argument("--save", default=None, help="save the animation as a GIF instead of showing it")
    args = ap.parse_args()

    maps = sorted(glob.glob(os.path.join(os.path.dirname(os.path.abspath(__file__)), "sample maps", "*.png")))
    out = simulate(maps[args.map], scale=args.scale, radius=args.radius, capacity=args.capacity,
                   steps=args.steps, seed=args.seed)
    s = out[-1]
    print(f"capacity {s['capacity']:.0f} | energy used {s['energy']:.0f} | recharges {s['recharges']} | "
          f"lowest battery {s['min_battery'] * 100:.0f}% | explored {s['explored'] * 100:.0f}% | {s['frames']} frames")
    fig, anim = animate(*out)
    if args.save:
        anim.save(args.save, writer=PillowWriter(fps=15))
        print("saved", args.save)
    else:
        plt.show()
