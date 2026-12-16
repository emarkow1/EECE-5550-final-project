"""Frontier-exploration demo: the robot starts docked at charging station S0 and
explores with one of the frontier-selection strategies in robot.py, checking
before every trip that it can still get home, and returning to the nearest
station to recharge when it can't.

Strategies: nearest, lowest_energy, max_info_gain (see Robot.choose_frontier).

Run:
    python explore_demo.py                                  # nearest frontier, opens a window
    python explore_demo.py --strategy max_info_gain --capacity 300
    python explore_demo.py --terrain patches --strategy lowest_energy
    python explore_demo.py --terrain-file my_terrain.png --strategy all   # hand-painted terrain
    python explore_demo.py --strategy all                   # animate all three side by side
    python explore_demo.py --strategy all --save all.gif    # ... saved as a GIF
    python explore_demo.py --strategy all --save all.png    # still figure of the final maps
    python explore_demo.py --save explore.gif               # save a GIF for slides
"""
import argparse
import glob
import os

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.animation import FuncAnimation, PillowWriter
from matplotlib.patches import Rectangle
from PIL import Image

from battery import Battery
from occupancy import _dilate8
from main import build_unknown_map, downsample, get_stations, load_map
from robot import STRATEGIES, Robot
from sensor import Sensor
from stations import nearest_free, plot_stations

# Frontier colors, skipping the ones the animation already uses (red trail,
# magenta target, green stations, blue robot).
FRONTIER_COLORS = np.array([
    (1.00, 0.55, 0.00), (0.58, 0.40, 0.74), (0.00, 0.80, 0.85), (0.74, 0.74, 0.13),
    (0.55, 0.34, 0.29), (0.97, 0.51, 0.75), (1.00, 0.84, 0.00), (0.10, 0.55, 0.55),
])

# One line color per strategy in the explored % against energy plots.
CURVE_COLORS = ("tab:blue", "tab:orange", "tab:purple", "tab:green")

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


def load_terrain(path, shape, low=1.0, high=5.0):
    """Terrain cost from a file, resized to the grid shape (rows, cols).

    .npy: used as the cost directly, so every value must be > 0.
    Anything else is read as a grayscale image: black (0) costs low, white
    (255) costs high, and grays fall linearly in between.

    A file of a different size (e.g. painted over the full-resolution map) is
    area-averaged down to shape, so each grid cell gets the mean cost of the
    pixels it covers.
    """
    if path.lower().endswith(".npy"):
        cost = np.load(path).astype(np.float32)
    else:
        gray = np.asarray(Image.open(path).convert("L"), dtype=np.float32) / 255.0
        cost = low + gray * (high - low)
    if cost.ndim != 2:
        raise ValueError(f"Terrain {path} must be 2-D, got shape {cost.shape}.")
    if cost.shape != tuple(shape):
        cost = np.asarray(Image.fromarray(cost, mode="F").resize(
            (shape[1], shape[0]), Image.Resampling.BOX))
    if np.any(cost <= 0):
        raise ValueError(f"Terrain {path} has costs <= 0; every cell must cost more than 0.")
    return cost.astype(float)


def load_world(map_path, scale=8, terrain="flat", seed=0, terrain_file=None, terrain_max=5.0):
    """Downsampled true map, its charging stations, and a terrain cost (or None).

    terrain_file, if given, replaces terrain: see load_terrain."""
    full = load_map(map_path)
    truth = downsample(full, scale)
    stations = [nearest_free(truth, (r // scale, c // scale)) for r, c in get_stations(map_path, full)]
    if terrain_file:
        cost = load_terrain(terrain_file, truth.shape, high=terrain_max)
    elif terrain == "patches":
        cost = random_terrain(truth, seed=seed)
    else:
        cost = None
    return truth, stations, cost


def simulate(truth, stations, strategy="nearest", cost=None, radius=8, capacity=None,
             reserve=2.0, max_steps=500, min_size=5, cells_per_frame=2, charge_frames=8,
             record=True):
    """Run Robot.explore and, if record, keep one snapshot per animation frame.

    capacity: battery size in energy units; default 0.6 * (rows + cols), which
              is too small to cover the whole map from one station.
    Returns (robot, stats, frames). stats["history"] is always filled, record or
    not: a list of (energy used, fraction explored, battery fraction), one every
    cells_per_frame cells moved plus one either side of each recharge, for
    plotting exploration and battery level against energy.
    """
    if capacity is None:
        capacity = 0.6 * sum(truth.shape)
    robot = Robot(Sensor.disk(radius), stations[0], build_unknown_map(truth), cost=cost,
                  battery=Battery(capacity), stations=stations)
    robot.move(robot.position, truth)  # first scan, still docked
    frames = []
    count = {"moves": 0}
    # Frontiers can drift about one cell per cell moved between frames.
    colors = FrontierColors(tol=cells_per_frame + 2)
    n_free = truth.sum()
    history = []

    def explored():
        return float((robot.belief.free() & truth).sum() / n_free)

    def log():
        history.append((robot.stats["energy"], explored(), robot.battery.fraction))

    def snap(mode):
        b = robot.belief
        frames.append(dict(
            pos=robot.position, n_trail=len(robot.trail), level=robot.battery.fraction,
            mode=mode, energy=robot.stats["energy"], recharges=robot.stats["recharges"],
            belief=(b.prob() * 255).astype(np.uint8), frontiers=colors(b.frontiers(min_size=min_size), b.shape),
            target=robot.target, explored=explored()))

    def on_move(rb, mode):
        count["moves"] += 1
        arrived = mode == "returning" and rb.at_station()
        if count["moves"] % cells_per_frame == 0 or arrived:
            log()  # arrived: battery level just before it recharges
        if count["moves"] % cells_per_frame == 0:
            if record:
                snap("Exploring" if mode == "exploring" else "Returning to charge")

    def on_step(rb, event, path):
        if event == "recharged":
            log()  # back to full, at the same energy used
        if not record:
            return
        if event == "recharged":
            s = rb.stations.index(rb.position)
            start = frames[-1]["level"] if frames else 1.0
            for k in range(1, charge_frames + 1):
                snap(f"Charging at S{s}")
                frames[-1]["level"] = start + (1.0 - start) * k / charge_frames
        elif event == "done":
            snap("Done: no reachable frontier left")

    robot.on_move = on_move
    log()
    if record:
        snap("Docked at S0")
    stats = robot.explore(truth, strategy, reserve=reserve, min_size=min_size,
                          max_steps=max_steps, callback=on_step)
    log()
    stats["capacity"] = capacity
    stats["history"] = history
    return robot, stats, frames


class FrontierColors:
    """Gives each frontier a color that stays the same from frame to frame.

    Each call matches the current frontiers to the previous frame's by
    overlap. Frontiers drift as the robot scans, so each one is first widened
    by tol cells. A frontier keeps the color of the old frontier it overlaps
    most. When one splits, the bigger overlap keeps the color; when two merge,
    the result keeps the color of the one it overlaps most. A new frontier
    gets a color no current frontier is using.
    """

    def __init__(self, n_colors=len(FRONTIER_COLORS), tol=4):
        self.n_colors = n_colors
        self.tol = tol
        self.prev = None   # last label image
        self.next = 0      # where to start looking for a fresh color

    def __call__(self, frontiers, shape):
        """uint8 image: 0 off the frontiers, otherwise 1 + the frontier's color index."""
        # (overlap, frontier index, color) for every old color near each frontier.
        claims = []
        for i, f in enumerate(frontiers):
            if self.prev is None:
                break
            near = np.zeros(shape, dtype=bool)
            near[f.cells[:, 0], f.cells[:, 1]] = True
            for _ in range(self.tol):
                near = _dilate8(near)
            labels, counts = np.unique(self.prev[near], return_counts=True)
            claims += [(int(n), i, int(l) - 1) for l, n in zip(labels, counts) if l]

        # Strongest overlaps get first pick; each frontier and color is used once.
        color = {}
        used = set()
        for _, i, c in sorted(claims, key=lambda t: (-t[0], t[1])):
            if i not in color and c not in used:
                color[i] = c
                used.add(c)
        for i in range(len(frontiers)):
            if i not in color:
                c = self._fresh(used)
                color[i] = c
                used.add(c)

        out = np.zeros(shape, dtype=np.uint8)
        for i, f in enumerate(frontiers):
            out[f.cells[:, 0], f.cells[:, 1]] = 1 + color[i]
        self.prev = out
        return out

    def _fresh(self, used):
        """Next color not in used, cycling so recently freed colors come last.
        If every color is taken, reuse one."""
        for k in range(self.n_colors):
            c = (self.next + k) % self.n_colors
            if c not in used:
                break
        else:
            c = self.next % self.n_colors
        self.next = c + 1
        return c


def _draw_terrain(ax, truth, cost):
    """True map, with rough terrain tinted orange when there is a cost map."""
    ax.imshow(truth, cmap="gray")
    if cost is not None and np.any(cost != 1):
        tint = np.ma.masked_where((cost == 1) | ~truth, cost)
        ax.imshow(tint, cmap="Oranges", alpha=0.6, vmin=1, vmax=cost.max())


def _battery_color(level):
    return "limegreen" if level > 0.5 else "orange" if level > 0.2 else "red"


class _BeliefPanel:
    """The robot's map on one axis: belief, frontiers in their colors, the
    route so far, the robot, its stations and its current target."""

    def __init__(self, ax, truth, stations, trail, first_frame):
        self.trail = np.array(trail)
        self.belief_img = ax.imshow(255 - first_frame["belief"], cmap="gray", vmin=0, vmax=255)
        self.overlay = np.zeros(truth.shape + (4,))
        self.frontier_img = ax.imshow(self.overlay)
        # Lookup from frontier label to RGBA: label 0 is transparent.
        self.palette = np.zeros((len(FRONTIER_COLORS) + 1, 4))
        self.palette[1:, :3] = FRONTIER_COLORS
        self.palette[1:, 3] = 1.0
        plot_stations(ax, stations)
        self.line, = ax.plot([], [], "r-", lw=1)
        self.dot, = ax.plot([], [], "o", ms=8, mfc="dodgerblue", mec="black", zorder=7)
        self.target, = ax.plot([], [], "x", color="magenta", ms=10, mew=2.5, zorder=8)
        ax.axis("off")

    def update(self, f):
        n = f["n_trail"]
        self.belief_img.set_data(255 - f["belief"])
        self.overlay[:] = self.palette[f["frontiers"]]
        self.frontier_img.set_data(self.overlay)
        self.line.set_data(self.trail[:n, 1], self.trail[:n, 0])
        self.dot.set_data([f["pos"][1]], [f["pos"][0]])
        if f["target"] is not None and f["mode"] == "Exploring":
            self.target.set_data([f["target"][1]], [f["target"][0]])
        else:
            self.target.set_data([], [])


def animate(truth, stations, robot, frames, strategy, cost=None, interval=60):
    """Animate one run: true map, robot's map with frontiers, battery gauge and history."""
    fig = plt.figure(figsize=(13, 7.5))
    gs = fig.add_gridspec(2, 3, width_ratios=[1, 1, 0.16], height_ratios=[3, 1.1],
                          hspace=0.3, wspace=0.12)
    ax_t, ax_b, ax_bat = fig.add_subplot(gs[0, 0]), fig.add_subplot(gs[0, 1]), fig.add_subplot(gs[0, 2])
    ax_h = fig.add_subplot(gs[1, :])

    # True map, with the route and robot drawn on it too.
    tr = np.array(robot.trail)
    _draw_terrain(ax_t, truth, cost)
    ax_t.set_title("True map" + (" (orange = rough terrain)" if cost is not None else ""))
    plot_stations(ax_t, stations)
    true_line, = ax_t.plot([], [], "r-", lw=1)
    true_dot, = ax_t.plot([], [], "o", ms=8, mfc="dodgerblue", mec="black", zorder=7)
    ax_t.axis("off")

    panel = _BeliefPanel(ax_b, truth, stations, robot.trail, frames[0])
    ax_b.set_title("Robot's map (colors = frontiers, x = target)")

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

    def update(i):
        f = frames[i]
        n = f["n_trail"]
        panel.update(f)
        true_line.set_data(tr[:n, 1], tr[:n, 0])
        true_dot.set_data([f["pos"][1]], [f["pos"][0]])
        fill.set_height(f["level"])
        fill.set_color(_battery_color(f["level"]))
        pct.set_text(f"{f['level'] * 100:.0f}%")
        hist.set_data(E[:i + 1], L[:i + 1])
        status.set_text(f"{LABELS[strategy]}   |   {f['mode']}   |   energy used {f['energy']:.0f}"
                        f"   |   recharges {f['recharges']}")
        return []

    anim = FuncAnimation(fig, update, frames=len(frames), interval=interval, repeat=False)
    return fig, anim


def run_all(truth, stations, cost=None, record=False, **kwargs):
    """Run every strategy on the same map and print a comparison table.
    Returns {strategy: (robot, stats, frames)}; frames is empty unless record."""
    results = {s: simulate(truth, stations, s, cost=cost, record=record, **kwargs)
               for s in STRATEGIES}
    print(f"\n{'strategy':16s}{'explored':>10s}{'distance':>10s}{'energy':>10s}"
          f"{'recharges':>11s}{'trips':>7s}")
    for s, (_, st, _) in results.items():
        print(f"{s:16s}{st['explored'] * 100:9.0f}%{st['distance']:10.0f}{st['energy']:10.0f}"
              f"{st['recharges']:11d}{st['frontiers_visited']:7d}")
    return results


def _explored_axis(ax, e_max):
    """Empty explored % against energy used plot, shared by the still and the animation."""
    ax.set_xlim(0, max(e_max, 1))
    ax.set_ylim(0, 105)
    ax.set_xlabel("Energy used")
    ax.set_ylabel("Explored %")
    ax.grid(alpha=0.3)


def _battery_axis(ax, e_max):
    """Empty battery % against energy used plot, shared by the still and the animation."""
    ax.set_xlim(0, max(e_max, 1))
    ax.set_ylim(0, 105)
    ax.set_xlabel("Energy used")
    ax.set_ylabel("Battery %")
    ax.grid(alpha=0.3)


def _compare_grid(n):
    """Figure for n strategies: maps on top, explored % and battery % against
    energy used underneath."""
    fig = plt.figure(figsize=(4.2 * (n + 1), 8.4))
    gs = fig.add_gridspec(3, n + 1, height_ratios=[3, 1.2, 1.2], hspace=0.45, wspace=0.08,
                          top=0.87, bottom=0.07, left=0.05, right=0.98)
    return fig, gs


def plot_final(truth, stations, results, cost=None):
    """Still figure: the true map next to each strategy's final map and route,
    with explored % and battery % against energy used for each strategy underneath."""
    n = len(results)
    fig, gs = _compare_grid(n)
    axes = [fig.add_subplot(gs[0, k]) for k in range(n + 1)]
    _draw_terrain(axes[0], truth, cost)
    axes[0].set_title("True map")
    plot_stations(axes[0], stations)
    for ax, (s, (robot, st, _)) in zip(axes[1:], results.items()):
        ax.imshow(1 - robot.belief.prob(), cmap="gray", vmin=0, vmax=1)
        tr = np.array(robot.trail)
        ax.plot(tr[:, 1], tr[:, 0], "r-", lw=0.6)
        plot_stations(ax, stations)
        ax.set_title(f"{LABELS[s]}\nexplored {st['explored'] * 100:.0f}%, energy {st['energy']:.0f}, "
                     f"{st['recharges']} recharges", fontsize=10)
    for ax in axes:
        ax.axis("off")

    ax_h = fig.add_subplot(gs[1, :])
    ax_bh = fig.add_subplot(gs[2, :], sharex=ax_h)
    e_max = max(st["energy"] for _, st, _ in results.values())
    _explored_axis(ax_h, e_max)
    _battery_axis(ax_bh, e_max)
    for (s, (_, st, _)), c in zip(results.items(), CURVE_COLORS):
        E, X, L = np.array(st["history"]).T
        ax_h.plot(E, X * 100, color=c, lw=2, label=LABELS[s])
        ax_bh.plot(E, L * 100, color=c, lw=1.5, label=LABELS[s])
    ax_h.legend(loc="best")
    fig.suptitle(f"Battery capacity {next(iter(results.values()))[1]['capacity']:.0f}", fontsize=13)
    return fig


def animate_compare(truth, stations, results, cost=None, interval=60):
    """Animate every strategy side by side on a shared clock.

    One frame is the same amount of driving (cells_per_frame cells) or
    charging for every robot, so the panels show who gets where first. A run
    that finishes early holds its last frame. Below the maps, explored
    fraction and battery level are plotted against energy used for each strategy.
    """
    runs = list(results.items())
    n = len(runs)
    fig, gs = _compare_grid(n)

    ax_t = fig.add_subplot(gs[0, 0])
    _draw_terrain(ax_t, truth, cost)
    plot_stations(ax_t, stations)
    ax_t.set_title("True map" + ("\n(orange = rough terrain)" if cost is not None else ""))
    ax_t.axis("off")

    panels, titles = [], []
    for k, (s, (robot, _, frames)) in enumerate(runs):
        ax = fig.add_subplot(gs[0, k + 1])
        panels.append(_BeliefPanel(ax, truth, stations, robot.trail, frames[0]))
        titles.append(ax.set_title("", fontsize=10))

    ax_h = fig.add_subplot(gs[1, :])
    ax_bh = fig.add_subplot(gs[2, :], sharex=ax_h)
    e_max = max(fr[-1]["energy"] for _, (_, _, fr) in runs)
    _explored_axis(ax_h, e_max)
    _battery_axis(ax_bh, e_max)
    curves = []
    for (s, (_, _, frames)), c in zip(runs, CURVE_COLORS):
        E = np.array([f["energy"] for f in frames])
        X = np.array([f["explored"] for f in frames]) * 100
        L = np.array([f["level"] for f in frames]) * 100
        line, = ax_h.plot([], [], color=c, lw=2, label=LABELS[s])
        bline, = ax_bh.plot([], [], color=c, lw=1.5)
        curves.append((line, bline, E, X, L))
    ax_h.legend(loc="lower right")
    cap = runs[0][1][1]["capacity"]
    fig.suptitle(f"Battery capacity {cap:.0f}", fontsize=13)

    n_frames = max(len(fr) for _, (_, _, fr) in runs)

    def update(i):
        for (s, (_, _, frames)), panel, title, (line, bline, E, X, L) in zip(runs, panels, titles, curves):
            j = min(i, len(frames) - 1)
            f = frames[j]
            panel.update(f)
            title.set_text(f"{LABELS[s]}\n{f['mode'].split(':')[0]}  |  battery {f['level'] * 100:.0f}%\n"
                           f"energy {f['energy']:.0f}  |  explored {f['explored'] * 100:.0f}%  |  "
                           f"recharges {f['recharges']}")
            title.set_color(_battery_color(f["level"]) if f["level"] <= 0.2 else "black")
            line.set_data(E[:j + 1], X[:j + 1])
            bline.set_data(E[:j + 1], L[:j + 1])
        return []

    anim = FuncAnimation(fig, update, frames=n_frames, interval=interval, repeat=False)
    return fig, anim


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--map", type=int, default=0, help="index of the map in 'sample maps' (default 0)")
    ap.add_argument("--strategy", default="nearest", choices=list(STRATEGIES) + ["all"],
                    help="frontier-selection strategy, or 'all' to compare them (default nearest)")
    ap.add_argument("--capacity", type=float, default=None,
                    help="battery capacity in energy units (default 0.6 * (rows + cols))")
    ap.add_argument("--reserve", type=float, default=2.0, help="energy always kept for the trip home")
    ap.add_argument("--terrain", default="flat", choices=["flat", "patches"],
                    help="flat: every cell costs 1; patches: random rough-terrain patches")
    ap.add_argument("--terrain-file", default=None,
                    help="terrain cost from a file, overriding --terrain: a grayscale image "
                         "(black = cost 1, white = --terrain-max) or a .npy cost array; "
                         "resized to the grid, so it can be painted over the full-size map")
    ap.add_argument("--terrain-max", type=float, default=5.0,
                    help="cost of a white pixel in --terrain-file (default 5)")
    ap.add_argument("--radius", type=int, default=8, help="sensor radius in (downsampled) cells")
    ap.add_argument("--scale", type=int, default=8, help="map downsampling factor")
    ap.add_argument("--max-steps", type=int, default=500, help="maximum frontier trips")
    ap.add_argument("--cells-per-frame", type=int, default=2, help="cells moved per animation frame")
    ap.add_argument("--seed", type=int, default=0, help="seed for the terrain patches")
    ap.add_argument("--save", default=None,
                    help="save instead of showing: a .gif saves the animation; with --strategy all, "
                         "any other extension (e.g. .png) saves a still figure of the final maps")
    ap.add_argument("--dpi", type=int, default=60,
                    help="resolution of a saved GIF; the figure is 13 x 7.5 in (default 60)")
    ap.add_argument("--fps", type=int, default=15, help="frames per second of a saved GIF")
    args = ap.parse_args()

    maps = sorted(glob.glob(os.path.join(os.path.dirname(os.path.abspath(__file__)), "sample maps", "*.png")))
    truth, stations, cost = load_world(maps[args.map], args.scale, args.terrain, args.seed,
                                    args.terrain_file, args.terrain_max)
    common = dict(radius=args.radius, capacity=args.capacity, reserve=args.reserve,
                  max_steps=args.max_steps)

    if args.strategy == "all":
        still = bool(args.save) and not args.save.lower().endswith(".gif")
        results = run_all(truth, stations, cost, record=not still,
                          cells_per_frame=args.cells_per_frame, **common)
        if still:
            plot_final(truth, stations, results, cost).savefig(args.save, dpi=150, bbox_inches="tight")
            print("saved", args.save)
        else:
            fig, anim = animate_compare(truth, stations, results, cost)
            if args.save:
                anim.save(args.save, writer=PillowWriter(fps=args.fps), dpi=args.dpi)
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
            anim.save(args.save, writer=PillowWriter(fps=args.fps), dpi=args.dpi)
            print("saved", args.save)
        else:
            plt.show()
