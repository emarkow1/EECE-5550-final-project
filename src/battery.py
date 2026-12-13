"""Battery model and energy-to-station planning on the grid.

Energy model (matches the proposal): moving between neighbouring cells u -> v costs
    w(u, v) = length(u, v) * (cost[u] + cost[v]) / 2
where length is 1 for side moves and sqrt(2) for diagonal moves, and cost is the
terrain cost per cell (all ones = energy is just distance travelled).
"""
import heapq

import numpy as np

# 8-connected moves (dr, dc, length)
MOVES = [(-1, 0, 1.0), (1, 0, 1.0), (0, -1, 1.0), (0, 1, 1.0),
         (-1, -1, 2 ** 0.5), (-1, 1, 2 ** 0.5), (1, -1, 2 ** 0.5), (1, 1, 2 ** 0.5)]


class Battery:
    """Battery with a fixed capacity B. Energy is in the same units as path cost."""

    def __init__(self, capacity):
        self.capacity = float(capacity)
        self.level = float(capacity)

    @property
    def fraction(self):
        return self.level / self.capacity

    def drain(self, energy):
        self.level -= energy
        if self.level < -1e-9:
            raise RuntimeError(f"battery ran out (level {self.level:.2f}): robot stranded")

    def charge(self, amount=None):
        """Add amount of energy (default: fill to full). Never exceeds capacity."""
        self.level = self.capacity if amount is None else min(self.capacity, self.level + amount)


def step_cost(a, b, cost=None):
    """Energy to move between two neighbouring cells a and b."""
    length = 2 ** 0.5 if (a[0] != b[0] and a[1] != b[1]) else 1.0
    if cost is None:
        return length
    return length * (cost[a] + cost[b]) / 2.0


def path_cost(path, cost=None):
    """Energy to follow a list of neighbouring cells."""
    return sum(step_cost(path[i], path[i + 1], cost) for i in range(len(path) - 1))


def dist_to_stations(passable, stations, cost=None):
    """Multi-source Dijkstra from every station over passable cells.

    passable: bool array, cells the robot may drive through (use the robot's
              known-free cells, not the true map).
    Returns (dist, nxt):
      dist[r, c] = minimum energy from (r, c) to the nearest station (inf if unreachable)
      nxt[r, c]  = flat index of the next cell on that path (-1 at a station / unreachable)
    """
    H, W = passable.shape
    dist = np.full((H, W), np.inf)
    nxt = np.full((H, W), -1, dtype=np.int64)
    heap = []
    for s in stations:
        if passable[s]:
            dist[s] = 0.0
            heap.append((0.0, s[0], s[1]))
    heapq.heapify(heap)
    while heap:
        d, r, c = heapq.heappop(heap)
        if d > dist[r, c]:
            continue
        for dr, dc, _ in MOVES:
            nr, nc = r + dr, c + dc
            if not (0 <= nr < H and 0 <= nc < W) or not passable[nr, nc]:
                continue
            # No cutting corners past an obstacle on diagonal moves (same rule as build_graph).
            if dr and dc and not (passable[r, nc] and passable[nr, c]):
                continue
            nd = d + step_cost((nr, nc), (r, c), cost)
            if nd < dist[nr, nc]:
                dist[nr, nc] = nd
                nxt[nr, nc] = r * W + c
                heapq.heappush(heap, (nd, nr, nc))
    return dist, nxt


def path_to_station(pos, nxt):
    """Follow nxt pointers from pos to the nearest station. Returns [pos, ..., station]."""
    W = nxt.shape[1]
    path = [pos]
    while nxt[path[-1]] != -1:
        i = int(nxt[path[-1]])
        path.append((i // W, i % W))
    return path
