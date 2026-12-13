"""Charging stations: fixed set points on each map.

Stations are stored in stations.json (next to this file), keyed by the map's
file name, as [row, col] pixel coordinates in the original map image:

    {
      "0a2a5a0a42a6684ab190757cd4a48579.png": [[120, 300], [540, 210]],
      ...
    }

Place them by clicking on the map:

    python stations.py pick "sample maps/<map>.png"

or view the saved ones:

    python stations.py show "sample maps/<map>.png"
"""
import argparse
import json
import os

import numpy as np

STATIONS_FILE = os.path.join(os.path.dirname(os.path.abspath(__file__)), "stations.json")


def nearest_free(truth, rc):
    """Closest free cell to rc (row, col). Returns rc itself if it is already free."""
    r, c = int(rc[0]), int(rc[1])
    H, W = truth.shape
    r, c = min(max(r, 0), H - 1), min(max(c, 0), W - 1)
    if truth[r, c]:
        return (r, c)
    free = np.argwhere(truth)
    if len(free) == 0:
        raise ValueError("map has no free cells")
    i = np.argmin((free[:, 0] - r) ** 2 + (free[:, 1] - c) ** 2)
    return (int(free[i, 0]), int(free[i, 1]))


def _read_all(path):
    if not os.path.exists(path):
        return {}
    with open(path) as f:
        return json.load(f)


def load_stations(map_path, truth=None, path=STATIONS_FILE):
    """Saved stations for this map as a list of (row, col) tuples ([] if none).

    If truth (bool array, True = free) is given, each station is checked:
    one that lands in a wall or off the map is moved to the nearest free cell
    and a warning is printed.
    """
    pts = [tuple(int(v) for v in p) for p in _read_all(path).get(os.path.basename(map_path), [])]
    if truth is None:
        return pts
    checked = []
    for p in pts:
        q = nearest_free(truth, p)
        if q != p:
            print(f"warning: station {p} is not on a free cell; moved to {q}")
        checked.append(q)
    return checked


def save_stations(map_path, stations, path=STATIONS_FILE):
    """Save (overwrite) the stations for this map, keeping other maps' entries."""
    data = _read_all(path)
    data[os.path.basename(map_path)] = [[int(r), int(c)] for r, c in stations]
    # One map per line so the file is easy to read and edit by hand.
    lines = [f"  {json.dumps(k)}: {json.dumps(v)}" for k, v in sorted(data.items())]
    with open(path, "w") as f:
        f.write("{\n" + ",\n".join(lines) + "\n}\n")


def random_stations(truth, n, rng=None, min_sep=0):
    """n random free cells, at least min_sep cells apart (best effort)."""
    rng = np.random.default_rng(rng)
    free = np.argwhere(truth)
    chosen = []
    for _ in range(1000 * n):
        if len(chosen) == n:
            break
        p = free[rng.integers(len(free))]
        if all(np.hypot(*(p - q)) >= min_sep for q in chosen):
            chosen.append(p)
    return [(int(r), int(c)) for r, c in chosen]


def plot_stations(ax, stations, **kwargs):
    """Draw stations as green squares, labelled S0, S1, ... on a matplotlib axis."""
    if not stations:
        return
    style = dict(marker="s", s=60, c="limegreen", edgecolors="black", zorder=5)
    style.update(kwargs)
    rows, cols = zip(*stations)
    ax.scatter(cols, rows, **style)
    for i, (r, c) in enumerate(stations):
        ax.annotate(f"S{i}", (c, r), xytext=(4, 4), textcoords="offset points",
                    color="black", fontsize=8, weight="bold", zorder=6)


def _pick(map_path):
    import matplotlib.pyplot as plt
    from main import load_map

    truth = load_map(map_path)
    fig, ax = plt.subplots(figsize=(8, 8))
    ax.imshow(truth, cmap="gray")
    plot_stations(ax, load_stations(map_path), c="lightgray")  # previous stations, for reference
    ax.set_title("Left-click to add stations, right-click to undo, Enter to save")
    clicks = plt.ginput(n=-1, timeout=0)  # (x, y) = (col, row)
    plt.close(fig)
    stations = [nearest_free(truth, (y, x)) for x, y in clicks]
    if not stations:
        print("no stations clicked; nothing saved")
        return
    save_stations(map_path, stations)
    print(f"saved {len(stations)} station(s) for {os.path.basename(map_path)}: {stations}")


def _show(map_path):
    import matplotlib.pyplot as plt
    from main import load_map

    truth = load_map(map_path)
    stations = load_stations(map_path, truth)
    fig, ax = plt.subplots(figsize=(8, 8))
    ax.imshow(truth, cmap="gray")
    plot_stations(ax, stations)
    ax.set_title(f"{len(stations)} station(s): {stations}")
    ax.axis("off")
    plt.show()


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description="Place or view charging stations on a map.")
    ap.add_argument("action", choices=["pick", "show"])
    ap.add_argument("map", help="path to a map image, e.g. \"sample maps/<name>.png\"")
    args = ap.parse_args()
    _pick(args.map) if args.action == "pick" else _show(args.map)
