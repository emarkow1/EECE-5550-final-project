from collections import deque
from dataclasses import dataclass

import networkx as nx
import numpy as np
import matplotlib.pyplot as plt

_NEIGHBORS8 = [(-1, -1), (-1, 0), (-1, 1), (0, -1), (0, 1), (1, -1), (1, 0), (1, 1)]
# Half of the 8-neighborhood, as (dr, dc, step length). The graph is
# undirected, so the other half is covered by the reverse edges.
_HALF_NEIGHBORS8 = [(0, 1, 1.0), (1, 0, 1.0), (1, 1, np.sqrt(2)), (1, -1, np.sqrt(2))]


def octile_distance(a, b):
    """Shortest 8-connected grid distance between cells a and b, ignoring
    obstacles. An admissible A* heuristic for graphs from BeliefGrid.to_graph
    as long as unknown_cost >= 1."""
    dr, dc = abs(a[0] - b[0]), abs(a[1] - b[1])
    return max(dr, dc) + (np.sqrt(2) - 1) * min(dr, dc)


def _dilate8(mask):
    """8-connected binary dilation of a bool array (numpy-only)."""
    p = np.pad(mask, 1)
    out = np.zeros_like(mask)
    H, W = mask.shape
    for dr in (0, 1, 2):
        for dc in (0, 1, 2):
            out |= p[dr:dr + H, dc:dc + W]
    return out


def label8(mask):
    """Label the 8-connected components of a bool array (numpy-only).

    Returns (labels, n): labels is an int32 array with 0 for background and
    1..n for each component. Runs a BFS over only the True cells, so the cost
    scales with the number of True cells, not the grid size.
    """
    H, W = mask.shape
    labels = np.zeros(mask.shape, dtype=np.int32)
    n = 0
    for r0, c0 in np.argwhere(mask):
        if labels[r0, c0]:
            continue
        n += 1
        labels[r0, c0] = n
        queue = deque([(r0, c0)])
        while queue:
            r, c = queue.popleft()
            for dr, dc in _NEIGHBORS8:
                nr, nc = r + dr, c + dc
                if 0 <= nr < H and 0 <= nc < W and mask[nr, nc] and not labels[nr, nc]:
                    labels[nr, nc] = n
                    queue.append((nr, nc))
    return labels, n


@dataclass
class Frontier:
    """One connected set of frontier cells.

    cells:    (N, 2) int array of (row, col) for every cell in the frontier.
    centroid: (row, col) mean of the cells; may not lie on the frontier itself.
    goal:     (row, col) frontier cell closest to the centroid, a reachable-ish
              target to plan toward instead of the raw centroid.
    """
    id: int
    cells: np.ndarray
    centroid: tuple
    goal: tuple

    @property
    def size(self):
        return len(self.cells)


class BeliefGrid:
    """Robot's internal occupancy grid, stored as log-odds.

    Log-odds l = log(p / (1 - p)); l = 0 <=> p(occupied) = 0.5 (unknown).
    Observations are additive: l += l_occ for a hit, l += l_free for a miss.

    Defaults model a perfect sensor: a single observation pins a cell to
    p ~ 0 or p ~ 1. For a noisy sensor, use smaller magnitudes such as
    l_occ=0.85, l_free=-0.4.
    """

    def __init__(self, shape, l_occ=10.0, l_free=-10.0, l_clip=10.0):
        self.L = np.zeros(shape, dtype=np.float32)
        self.l_occ = l_occ
        self.l_free = l_free
        self.l_clip = l_clip

    @classmethod
    def from_image(cls, truth, **kwargs):
        """Create an all-unknown grid the same size as the true map."""
        return cls(truth.shape, **kwargs)

    @property
    def shape(self):
        return self.L.shape

    def prob(self):
        """p(occupied) for every cell."""
        return 1.0 / (1.0 + np.exp(-self.L))

    def update(self, rows, cols, occupied):
        """Fuse one scan.

        rows, cols: int index arrays of observed cells.
        occupied:   bool array of the same length (True = obstacle seen).
        """
        if len(rows) == 0:  # nothing observed
            return
        self.L[rows, cols] += np.where(occupied, self.l_occ, self.l_free).astype(np.float32)
        np.clip(self.L, -self.l_clip, self.l_clip, out=self.L)

    def unknown(self, eps=0.1):
        return np.abs(self.prob() - 0.5) < eps

    def free(self, thresh=0.2):
        return self.prob() < thresh

    def occupied(self, thresh=0.8):
        return self.prob() > thresh

    def entropy(self):
        """Shannon entropy of each cell in bits: 1 for p = 0.5, ~0 for a known cell.

        Summed over the cells a scan would observe, this is the expected
        information gain of that scan.
        """
        p = np.clip(self.prob(), 1e-12, 1 - 1e-12)
        return -(p * np.log2(p) + (1 - p) * np.log2(1 - p))

    def to_graph(self, free_thresh=0.2, occ_thresh=0.8, allow_unknown=False,
                 unknown_cost=1.0, include=(), cost=None):
        """Build an 8-connected nx.Graph over the traversable cells.

        Nodes are (row, col) tuples of Python ints. Edges are weighted by step
        length (1 or sqrt(2)), and diagonal moves that would cut the corner of
        a non-traversable cell are left out.

        free_thresh:   cells with p < free_thresh are traversable.
        allow_unknown: if True, every cell with p <= occ_thresh is
                       traversable, not just known-free ones.
        unknown_cost:  weight multiplier for edges touching a cell that is not
                       known-free. Values > 1 make paths prefer known space.
        include:       extra (row, col) cells to treat as traversable, e.g. a
                       frontier goal, which is unknown by definition.
        cost:          optional per-cell terrain cost array. Edge weights then
                       follow the energy model in battery.py:
                       length * (cost[u] + cost[v]) / 2. None = all ones, so
                       weight is distance.
        """
        free = self.free(free_thresh)
        passable = ~self.occupied(occ_thresh) if allow_unknown else free.copy()
        include = np.asarray(include, dtype=int).reshape(-1, 2)
        passable[include[:, 0], include[:, 1]] = True

        G = nx.Graph()
        G.add_nodes_from(map(tuple, np.argwhere(passable).tolist()))

        H, W = passable.shape
        for dr, dc, step in _HALF_NEIGHBORS8:
            # Slice [rs, cs] holds each edge's source cell; shifting by
            # (dr, dc) gives its destination, so both slices line up.
            rs = slice(0, H - dr)
            cs = slice(max(0, -dc), W - max(0, dc))
            rd = slice(dr, H)
            cd = slice(max(0, dc), W - max(0, -dc))
            ok = passable[rs, cs] & passable[rd, cd]
            if dr and dc:  # no corner cutting
                ok &= passable[rs, cd] & passable[rd, cs]
            r, c = np.nonzero(ok)
            r, c = r + rs.start, c + cs.start
            known = free[r, c] & free[r + dr, c + dc]
            w = np.full(r.shape, step)
            if cost is not None:
                w = w * (cost[r, c] + cost[r + dr, c + dc]) / 2.0
            w = np.where(known, w, w * unknown_cost)
            G.add_weighted_edges_from(zip(
                zip(r.tolist(), c.tolist()),
                zip((r + dr).tolist(), (c + dc).tolist()),
                w.tolist(),
            ))
        return G

    def frontier_cells(self, eps=0.1, free_thresh=0.2):
        """Unknown cells that border a known-free cell (8-connected)."""
        return self.unknown(eps) & _dilate8(self.free(free_thresh))

    def frontiers(self, min_size=1, eps=0.1, free_thresh=0.2):
        """Group frontier cells into 8-connected frontiers.

        Returns a list of Frontier objects, largest first. Frontiers smaller
        than min_size cells are dropped, which filters out noise such as
        single unknown pixels left between scan rays.
        """
        labels, _ = label8(self.frontier_cells(eps, free_thresh))
        # Group all labeled cells by component in one pass instead of
        # scanning the full grid once per label.
        idx = np.argwhere(labels > 0)
        lab = labels[idx[:, 0], idx[:, 1]]
        order = np.argsort(lab, kind="stable")
        idx, lab = idx[order], lab[order]
        groups = np.split(idx, np.flatnonzero(np.diff(lab)) + 1) if len(idx) else []
        out = []
        for cells in groups:
            k = int(labels[cells[0, 0], cells[0, 1]])
            if len(cells) < min_size:
                continue
            centroid = cells.mean(axis=0)
            goal = cells[np.argmin(((cells - centroid) ** 2).sum(axis=1))]
            out.append(Frontier(k, cells, tuple(centroid), tuple(int(v) for v in goal)))
        out.sort(key=lambda f: f.size, reverse=True)
        return out

    def plot(self, ax=None, frontiers=None, min_size=1, robot_pos=None, path=None,
             show_goals=True, title=None):
        """Draw the belief with each frontier overlaid in its own color.

        ax:        matplotlib Axes to draw on; a new figure is made if None.
        frontiers: list of Frontier to draw; computed with min_size if None.
        robot_pos: optional (row, col) drawn as a red dot.
        path:      optional list of (row, col) cells drawn as a red line.
        show_goals: mark each frontier's goal cell with an x.

        Returns the Axes.
        """
        if ax is None:
            _, ax = plt.subplots(figsize=(7, 7))
        if frontiers is None:
            frontiers = self.frontiers(min_size=min_size)

        # Belief: white = free, black = occupied, gray = unknown.
        ax.imshow(1 - self.prob(), cmap="gray", vmin=0, vmax=1, interpolation="nearest")

        colors = plt.get_cmap("tab10")
        for i, f in enumerate(frontiers):
            color = colors(i % 10)
            ax.scatter(f.cells[:, 1], f.cells[:, 0], s=2, color=color, marker="s",
                       linewidths=0, label=f"frontier {i} ({f.size} cells)")
            if show_goals:
                ax.scatter(f.goal[1], f.goal[0], s=60, color=color, marker="x", linewidths=2)

        if path:
            pr, pc = zip(*path)
            ax.plot(pc, pr, "r-", lw=1.5, label="path")
        if robot_pos is not None:
            ax.scatter(robot_pos[1], robot_pos[0], s=40, color="red", zorder=5, label="robot")

        ax.set_title(title or f"Belief with {len(frontiers)} frontier(s)")
        ax.axis("off")
        if frontiers or path or robot_pos is not None:
            leg = ax.legend(loc="upper right", fontsize="small")
            # Frontier cells are drawn tiny; enlarge only their legend swatches.
            for h in leg.legend_handles[:len(frontiers)]:
                h.set_sizes([30])
        return ax
