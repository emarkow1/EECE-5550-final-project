"""Frontier-exploration demo: the robot starts docked at charging station S0 and
explores with one of the frontier-selection strategies in robot.py, checking
before every trip that it can still get home, and returning to the nearest
station to recharge when it can't.

Strategies: nearest, lowest_energy, max_info_gain (see Robot.choose_frontier).

Run:
    python explore_demo.py                                  # nearest frontier, opens a window
    python explore_demo.py --strategy max_info_gain --capacity 300
    python explore_demo.py --terrain patches --strategy lowest_energy
    python explore_demo.py --strategy all                   # compare all three side by side
    python explore_demo.py --save explore.gif               # save a GIF for slides
"""
import argparse
import glob
import os

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.animation import FuncAnimation, PillowWriter
from matplotlib.patches import Rectangle

from battery import Battery
from main import build_unknown_map, downsample, get_stations, load_map
from robot import STRATEGIES, Robot
from sensor import Sensor
from stations import nearest_free, plot_stations

LABELS = {"nearest": "Nearest frontier", "lowest_energy": "Lowest energy",
          "max_info_gain": "Highest information gain"}


def random_terrain(truth, n_patches=6, low=2.0, high=5.0, seed=0):
    """Terrain cost: 1 everywhere plus n_patches round patches of rough ground
    costing between low and high, seeded so every strategy sees the same map."""
    rng = np.random.default_rng(seed)
    H, W = truth.shape
    cost = np.ones(truth.shape)
    rr, cc = np.ogrid[:H, :W]
    for _ in range(n_patches):
        r, c = rng.integers(H), rng.integers(W)
        rad = rng.integers(min(H, W) // 10, min(H, W) // 5)
        patch = (rr - r) ** 2 + (cc - c) ** 2 <= rad ** 2
        cost[patch] = np.maximum(cost[patch], rng.uniform(low, high))
    return cost


def load_world(map_path, scale=8, terrain="flat", seed=0):
    """Downsampled true map, its charging stations, and a terrain cost (or None)."""
    full = load_map(map_path)
    truth = downsample(full, scale)
    stations = [nearest_free(truth, (r // scale, c // scale)) for r, c in get_stations(map_path, full)]
    cost = random_terrain(truth, seed=seed) if terrain == "patches" else None
    return truth, stations, cost


def simulate(truth, stations, strategy="nearest", cost=None, radius=8, capacity=None,
             reserve=2.0, max_steps=500, min_size=5, cells_per_frame=2, charge_frames=8,
             record=True):
    """Run Robot.explore and, if record, keep one snapshot per animation frame.

    capacity: battery size in energy units; default 0.4 * (rows + cols), which
              is too small to cover the whole map from one station.
    Returns (robot, stats, frames).
    """
    if capacity is None:
        capacity = 0.4 * sum(truth.shape)
    robot = Robot(Sensor.disk(radius), stations[0], build_unknown_map(truth), cost=cost,
                  battery=Battery(capacity), stations=stations)
    robot.move(robot.position, truth)  # first scan, still docked
    frames = []
    count = {"moves": 0}

    def snap(mode):
        b = robot.belief
        frames.append(dict(
            pos=robot.position, n_trail=len(robot.trail), level=robot.battery.fraction,
            mode=mode, energy=robot.stats["energy"], recharges=robot.stats["recharges"],
            belief=(b.prob() * 255).astype(np.uint8), frontier=b.frontier_cells(),
            target=robot.target))

    def on_move(rb, mode):
        count["moves"] += 1
        if count["moves"] % cells_per_frame == 0:
            snap("Exploring" if mode == "exploring" else "Returning to charge")

    def on_step(rb, event, path):
        if event == "recharged":
            s = rb.stations.index(rb.position)
            start = frames[-1]["level"] if frames else 1.0
            for k in range(1, charge_frames + 1):
                snap(f"Charging at S{s}")
                frames[-1]["level"] = start + (1.0 - start) * k / charge_frames
        elif event == "done":
            snap("Done: no reachable frontier left")

    if record:
        robot.on_move = on_move
        snap("Docked at S0")
    stats = robot.explore(truth, strategy, reserve=reserve, min_size=min_size,
                          max_steps=max_steps, callback=on_step if record else None)
    stats["capacity"] = capacity
    return robot, stats, frames


def _draw_terrain(ax, truth, cost):
    """True map, with rough terrain tinted orange when there is a cost map."""
    ax.imshow(truth, cmap="gray")
    if cost is not None and np.any(cost != 1):
        tint = np.ma.masked_where((cost == 1) | ~truth, cost)
        ax.imshow(tint, cmap="Oranges", alpha=0.6, vmin=1, vmax=cost.max())


def animate(truth, stations, robot, frames, strategy, cost=None, interval=60):
    """Animate one run: true map, robot's map with frontiers, battery gauge and history."""
    fig = plt.figure(figsize=(13, 7.5))
    gs = fig.add_gridspec(2, 3, width_ratios=[1, 1, 0.16], height_ratios=[3, 1.1],
                          hspace=0.3, wspace=0.12)
    ax_t, ax_b, ax_bat = fig.add_subplot(gs[0, 0]), fig.add_subplot(gs[0, 1]), fig.add_subplot(gs[0, 2])
    ax_h = fig.add_subplot(gs[1, :])

    tr = np.array(robot.trail)
    _draw_terrain(ax_t, truth, cost)
    ax_t.set_title("True map" + (" (orange = rough terrain)" if cost is not None else ""))
    belief_img = ax_b.imshow(255 - frames[0]["belief"], cmap="gray", vmin=0, vmax=255)
    # Frontier cells as a cyan overlay; transparent everywhere else.
    overlay = np.zeros(truth.shape + (4,))
    frontier_img = ax_b.imshow(overlay)
    ax_b.set_title("Robot's map (cyan = frontiers, x = target)")
    path_lines, robots = [], []
    for ax in (ax_t, ax_b):
        plot_stations(ax, stations)
        path_lines.append(ax.plot([], [], "r-", lw=1)[0])
        robots.append(ax.plot([], [], "o", ms=8, mfc="dodgerblue", mec="black", zorder=7)[0])
        ax.axis("off")
    target_mark, = ax_b.plot([], [], "x", color="magenta", ms=10, mew=2.5, zorder=8)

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
        overlay[:] = 0
        overlay[f["frontier"]] = (0.0, 0.85, 1.0, 1.0)
        frontier_img.set_data(overlay)
        for line, dot in zip(path_lines, robots):
            line.set_data(tr[:n, 1], tr[:n, 0])
            dot.set_data([f["pos"][1]], [f["pos"][0]])
        if f["target"] is not None and f["mode"] == "Exploring":
            target_mark.set_data([f["target"][1]], [f["target"][0]])
        else:
            target_mark.set_data([], [])
        fill.set_height(f["level"])
        fill.set_color(color(f["level"]))
        pct.set_text(f"{f['level'] * 100:.0f}%")
        hist.set_data(E[:i + 1], L[:i + 1])
        status.set_text(f"{LABELS[strategy]}   |   {f['mode']}   |   energy used {f['energy']:.0f}"
                        f"   |   recharges {f['recharges']}")
        return []

    anim = FuncAnimation(fig, update, frames=len(frames), interval=interval, repeat=False)
    return fig, anim


def compare(truth, stations, cost=None, **kwargs):
    """Run every strategy on the same map; print a table and plot the final maps."""
    results = {}
    for s in STRATEGIES:
        robot, stats, _ = simulate(truth, stations, s, cost=cost, record=False, **kwargs)
        results[s] = (robot, stats)

    print(f"\n{'strategy':16s}{'explored':>10s}{'distance':>10s}{'energy':>10s}"
          f"{'recharges':>11s}{'trips':>7s}")
    for s, (_, st) in results.items():
        print(f"{s:16s}{st['explored'] * 100:9.0f}%{st['distance']:10.0f}{st['energy']:10.0f}"
              f"{st['recharges']:11d}{st['frontiers_visited']:7d}")

    fig, axes = plt.subplots(1, len(STRATEGIES) + 1, figsize=(4.2 * (len(STRATEGIES) + 1), 4.8))
    _draw_terrain(axes[0], truth, cost)
    axes[0].set_title("True map")
    plot_stations(axes[0], stations)
    for ax, (s, (robot, st)) in zip(axes[1:], results.items()):
        ax.imshow(1 - robot.belief.prob(), cmap="gray", vmin=0, vmax=1)
        tr = np.array(robot.trail)
        ax.plot(tr[:, 1], tr[:, 0], "r-", lw=0.6)
        plot_stations(ax, stations)
        ax.set_title(f"{LABELS[s]}\nexplored {st['explored'] * 100:.0f}%, energy {st['energy']:.0f}, "
                     f"{st['recharges']} recharges", fontsize=10)
    for ax in axes:
        ax.axis("off")
    fig.suptitle(f"Battery capacity {next(iter(results.values()))[1]['capacity']:.0f}")
    fig.tight_layout(rect=(0, 0, 1, 0.94))  # leave room for the suptitle
    return fig, results


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--map", type=int, default=0, help="index of the map in 'sample maps' (default 0)")
    ap.add_argument("--strategy", default="nearest", choices=list(STRATEGIES) + ["all"],
                    help="frontier-selection strategy, or 'all' to compare them (default nearest)")
    ap.add_argument("--capacity", type=float, default=None,
                    help="battery capacity in energy units (default 0.4 * (rows + cols))")
    ap.add_argument("--reserve", type=float, default=2.0, help="energy always kept for the trip home")
    ap.add_argument("--terrain", default="flat", choices=["flat", "patches"],
                    help="flat: every cell costs 1; patches: random rough-terrain patches")
    ap.add_argument("--radius", type=int, default=8, help="sensor radius in (downsampled) cells")
    ap.add_argument("--scale", type=int, default=8, help="map downsampling factor")
    ap.add_argument("--max-steps", type=int, default=500, help="maximum frontier trips")
    ap.add_argument("--cells-per-frame", type=int, default=2, help="cells moved per animation frame")
    ap.add_argument("--seed", type=int, default=0, help="seed for the terrain patches")
    ap.add_argument("--save", default=None, help="save the figure (PNG for 'all', GIF otherwise)")
    args = ap.parse_args()

    maps = sorted(glob.glob(os.path.join(os.path.dirname(os.path.abspath(__file__)), "sample maps", "*.png")))
    truth, stations, cost = load_world(maps[args.map], args.scale, args.terrain, args.seed)
    common = dict(radius=args.radius, capacity=args.capacity, reserve=args.reserve,
                  max_steps=args.max_steps)

    if args.strategy == "all":
        fig, _ = compare(truth, stations, cost, **common)
        if args.save:
            fig.savefig(args.save, dpi=150, bbox_inches="tight")
            print("saved", args.save)
        else:
            plt.show()
    else:
        robot, s, frames = simulate(truth, stations, args.strategy, cost=cost,
                                    cells_per_frame=args.cells_per_frame, **common)
        print(f"{args.strategy} | capacity {s['capacity']:.0f} | explored {s['explored'] * 100:.0f}% | "
              f"distance {s['distance']:.0f} | energy {s['energy']:.0f} | recharges {s['recharges']} | "
              f"{s['frontiers_visited']} frontier trips | {len(frames)} frames")
        fig, anim = animate(truth, stations, robot, frames, args.strategy, cost)
        if args.save:
            anim.save(args.save, writer=PillowWriter(fps=15))
            print("saved", args.save)
        else:
            plt.show()
