from PIL import Image
import numpy as np
import networkx as nx
import matplotlib.pyplot as plt

from occupancy import BeliefGrid
from sensor import Sensor, bresenham
from robot import Robot
from stations import load_stations, random_stations, plot_stations


# Module-level helpers: stations.py and battery_demo.py import these directly.

def load_map(img_path, threshold=128):
    """Load a grayscale map image as a bool array, True = free."""
    return np.array(Image.open(img_path).convert("L")) > threshold


def downsample(truth, k):
    """Shrink a map by a factor k. A cell is free only if every pixel in its k x k block
    is free, so walls are never lost (they can only get slightly thicker)."""
    if k == 1:
        return truth
    H, W = truth.shape[0] // k * k, truth.shape[1] // k * k
    return truth[:H, :W].reshape(H // k, k, W // k, k).all(axis=(1, 3))


def build_unknown_map(truth, **kwargs):
    """Robot's internal map: same size as the true map, every cell at p = 0.5."""
    return BeliefGrid.from_image(truth, **kwargs)


def build_graph(occ):
    """8-connected grid graph over the free cells of a bool map (True = free)."""
    G = nx.Graph()
    rows, cols = occ.shape
    # Only half the neighbors are needed; the graph is undirected, so the other half is covered.
    offsets = [(0, 1, 1.0), (1, 0, 1.0), (1, 1, np.sqrt(2)), (1, -1, np.sqrt(2))]
    for r in range(rows):
        for c in range(cols):
            if not occ[r, c]:
                continue
            G.add_node((r, c))
            for dr, dc, w in offsets:
                nr, nc = r + dr, c + dc
                if 0 <= nr < rows and 0 <= nc < cols and occ[nr, nc]:
                    # Optional: block diagonal moves that cut a corner past an obstacle
                    if dr and dc and not (occ[r, nc] and occ[nr, c]):
                        continue
                    G.add_edge((r, c), (nr, nc), weight=w)
    return G


def get_stations(img_path, truth, n_default=2, seed=0):
    """Charging stations for this map: the saved set points from stations.json,
    or n_default random free cells (with a hint to save real ones) if none are saved."""
    stations = load_stations(img_path, truth)
    if not stations:
        stations = random_stations(truth, n_default, rng=seed, min_sep=min(truth.shape) // 4)
        print(f"no saved stations for this map; using random ones {stations}. "
              f"Place your own with: python stations.py pick \"{img_path}\"")
    return stations


class Map():
    """A map of the environment: the true occupancy grid, the robot's belief,
    the free-space graph, and the charging stations."""

    def __init__(self, img_path, threshold=128):
        self.img_path = img_path
        self.truth = load_map(img_path, threshold)
        self.belief = build_unknown_map(self.truth)
        self.graph = build_graph(self.truth)
        self.stations = get_stations(img_path, self.truth)

    def demo(self, radius=25, steps=40, seed=14):
        """Random-walk a robot from charging station S0, scanning each step, then plot truth vs. belief."""
        rng = np.random.default_rng(seed)
        truth, belief = self.truth, self.belief
        sensor = Sensor.disk(radius)

        pos = self.stations[0]  # the robot starts docked at the first station
        path = [pos]
        moves = [(-1, 0), (1, 0), (0, -1), (0, 1), (-1, -1), (-1, 1), (1, -1), (1, 1)]
        for _ in range(steps):
            belief.update(*sensor.sense(pos, truth))
            for _ in range(10):  # try a few random moves of up to `radius` cells
                dr, dc = moves[rng.integers(len(moves))]
                n = int(rng.integers(1, radius))
                cand = (pos[0] + dr * n, pos[1] + dc * n)
                in_bounds = 0 <= cand[0] < truth.shape[0] and 0 <= cand[1] < truth.shape[1]
                # Only accept the move if every cell along the straight line is free.
                if in_bounds and all(truth[p] for p in bresenham(*pos, *cand)):
                    pos = cand
                    path.append(pos)
                    break

        fig, axes = plt.subplots(1, 3, figsize=(15, 5))
        axes[0].imshow(truth, cmap="gray")
        axes[0].set_title("True map")
        axes[1].imshow(1 - belief.prob(), cmap="gray", vmin=0, vmax=1)
        axes[1].set_title("Belief (gray = p 0.5)")
        axes[2].imshow(belief.frontier_cells(), cmap="viridis")
        axes[2].set_title("Frontier cells")
        pr, pc = zip(*path)
        for ax in axes[:2]:
            ax.plot(pc, pr, "r-", lw=1)
        for ax in axes:
            plot_stations(ax, self.stations)
            ax.axis("off")
        plt.tight_layout()
        return fig, belief, self.stations


if __name__ == "__main__":
    import glob, os
    maps = sorted(glob.glob(os.path.join(os.path.dirname(__file__), "sample maps", "*.png")))
    map = Map(maps[0])

    plt.show()
