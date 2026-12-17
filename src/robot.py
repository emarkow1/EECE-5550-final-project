from dataclasses import dataclass

from sensor import Sensor
from occupancy import BeliefGrid, Frontier, octile_distance
from battery import Battery, dist_to_stations, path_cost, path_to_station, step_cost, MOVES
import numpy as np
import networkx as nx

# Frontier-selection strategies understood by Robot.choose_frontier.
STRATEGIES = ("nearest", "lowest_energy", "max_info_gain")


@dataclass
class FrontierChoice:
    """The frontier a strategy picked, and how to get there.

    target:   cell of the frontier the robot drives to.
    path:     cells from the robot's position to target, both included.
    distance: path length in cells (diagonal steps count sqrt(2)).
    energy:   energy to follow path under the robot's terrain cost.
    gain:     expected information gain (bits) of a scan at target.
    cell_costs: {cell: path cost from the robot} for the frontier's reachable
              cells, in the strategy's own weight (distance or energy).
    """
    strategy: str
    frontier: Frontier
    target: tuple
    path: list
    distance: float
    energy: float
    gain: float
    cell_costs: dict

def euclidean_distance(a, b):
    if type(a) == tuple and type(b) == tuple:
        a, b = np.array(a), np.array(b)
    return np.linalg.norm(a - b)

class Robot():
    """A robot that can explore a map and update its belief about the environment."""

    def __init__(self, sensor: Sensor, initial_pos: tuple, initial_belief: BeliefGrid, cost=None,
                 battery: Battery = None, stations=()):
        """cost:     optional per-cell terrain cost array the robot plans with
                     (see battery.py). None means every cell costs 1, so energy = distance.
        battery:  optional Battery. None means unlimited energy (no checks).
        stations: (row, col) charging stations the robot can return to."""
        self.sensor = sensor
        self.position = tuple(int(v) for v in initial_pos)
        self.belief = initial_belief
        self.cost = cost
        self.battery = battery
        self.stations = [tuple(int(v) for v in s) for s in stations]
        # Frontier cells found to be out of range even on a full battery.
        self.out_of_range = set()
        self.trail = [self.position]
        self.target = None   # cell the robot is currently driving to
        # Optional hook on_move(robot, mode) called after every cell moved, with
        # mode "exploring" or "returning"; e.g. to record animation frames.
        self.on_move = None
        self.stats = dict(distance=0.0, energy=0.0, recharges=0, frontiers_visited=0)

    def move(self, new_pos: tuple, truth):
        """Move the robot to a new position, scan there, and fuse the scan into its belief."""
        self.position = new_pos
        self.belief.update(*self.sense(truth))

    def sense(self, truth):
        """Use the robot's sensor to scan the environment and update its belief."""
        return self.sensor.sense(self.position, truth)

    def plan_path(self, goal: tuple, **graph_kwargs):
        """Plan a path to the goal with A* over the robot's belief.

        Returns a list of (row, col) cells from the current position to goal,
        or None if the goal can't be reached through traversable cells. The
        start and goal are always added as nodes, so a frontier goal (an
        unknown cell) works. graph_kwargs go to BeliefGrid.to_graph.
        """
        start = tuple(int(v) for v in self.position)
        goal = tuple(int(v) for v in goal)
        G = self.belief.to_graph(include=[start, goal], **graph_kwargs)
        try:
            return nx.astar_path(G, start, goal, heuristic=octile_distance, weight="weight")
        except nx.NetworkXNoPath:
            return None
        

    def expected_gain(self, cell):
        """Expected information gain (bits) of scanning from cell.

        Simulates the sensor on the belief, treating every cell not known to be
        occupied as free, so known walls block rays and unknown space doesn't.
        Sums the entropy of every cell the scan would reach.
        """
        rows, cols, _ = self.sensor.sense(cell, ~self.belief.occupied())
        return float(self.belief.entropy()[rows, cols].sum())

    def choose_frontier(self, strategy="nearest", frontiers=None, min_size=5, exclude=()):
        """Pick the next frontier to explore.

        strategy:
          "nearest":       the frontier with the shortest path to any of its cells.
          "lowest_energy": the frontier with the cheapest path to any of its cells
                           under self.cost. Same as "nearest" while cost is None.
          "max_info_gain": the frontier whose goal cell (see Frontier) has the
                           highest expected_gain, ignoring travel cost. Ties go
                           to the shorter path. If the goal is excluded, the
                           remaining cell closest to the centroid stands in.
        frontiers: list of Frontier to choose from; computed with min_size if None.
        exclude:   frontier cells to ignore, e.g. ones known to be out of range.

        The path runs through known-free cells and only its last cell (the
        target) is unknown.

        Returns a FrontierChoice, or None if no frontier is reachable.
        """
        if strategy not in STRATEGIES:
            raise ValueError(f"unknown strategy {strategy!r}; expected one of {STRATEGIES}")
        if frontiers is None:
            frontiers = self.belief.frontiers(min_size=min_size)
        exclude = set(exclude)
        if not frontiers:
            return None

        start = tuple(int(v) for v in self.position)
        # Frontier cells are unknown, so add them to the graph explicitly.
        cells = np.concatenate([f.cells for f in frontiers])
        include = np.vstack([cells, [start]])
        cost = self.cost if strategy == "lowest_energy" else None
        G = self.belief.to_graph(include=include, cost=cost)
        # Drop edges between two unknown cells, so paths never pass through
        # unknown space and an unknown cell can only be a path's endpoint.
        free = self.belief.free()
        free[start] = True
        G.remove_edges_from([(u, v) for u, v in G.edges if not free[u] and not free[v]])
        # One Dijkstra from the robot scores every frontier cell at once.
        dist = nx.single_source_dijkstra_path_length(G, start, weight="weight")

        best = None  # (key, frontier, target, cell_costs); lowest key wins
        for f in frontiers:
            costs = {c: dist[c] for c in map(tuple, f.cells.tolist())
                     if c in dist and c not in exclude}
            if not costs:
                continue
            if strategy == "max_info_gain":
                goal = f.goal
                if goal not in costs:
                    goal = min(costs, key=lambda c: (c[0] - f.centroid[0]) ** 2
                                                    + (c[1] - f.centroid[1]) ** 2)
                key, target = (-self.expected_gain(goal), costs[goal]), goal
            else:
                target = min(costs, key=costs.get)
                key = costs[target]
            if best is None or key < best[0]:
                best = (key, f, target, costs)
        if best is None:
            return None

        _, f, target, costs = best
        # Octile distance times the cheapest cell cost never overestimates, so A*
        # stays optimal even with terrain costs below 1.
        scale = 1.0 if cost is None else float(np.min(cost))
        path = nx.astar_path(G, start, target, weight="weight",
                             heuristic=lambda u, v: scale * octile_distance(u, v))
        return FrontierChoice(
            strategy=strategy,
            frontier=f,
            target=target,
            path=path,
            distance=path_cost(path),
            energy=path_cost(path, self.cost),
            gain=self.expected_gain(target),
            cell_costs=costs,
        )

    # ---- battery ----------------------------------------------------------

    def home_costs(self):
        """(dist, nxt) from battery.dist_to_stations over known-free cells:
        energy from every cell to the nearest station, and the way there."""
        return dist_to_stations(self.belief.free(), self.stations, self.cost)

    def _home_cost(self, cell, dist):
        """Energy from cell to the nearest station. An unknown cell has no
        entry in dist, so go through its cheapest known-free neighbour."""
        if np.isfinite(dist[cell]):
            return float(dist[cell])
        H, W = dist.shape
        best = np.inf
        for dr, dc, _ in MOVES:
            n = (cell[0] + dr, cell[1] + dc)
            if 0 <= n[0] < H and 0 <= n[1] < W and np.isfinite(dist[n]):
                best = min(best, step_cost(cell, n, self.cost) + dist[n])
        return best

    def energy_needed(self, path, dist):
        """Energy to follow path and still be able to get home afterwards.

        The last cell of a frontier path is unknown and may turn out to be a
        wall, in which case the robot stops one cell short. So this covers both
        endings: arriving at path[-1], and stopping at path[-2]. Every cell
        before that lies on a known-free route back, so it's covered too.
        """
        need = path_cost(path, self.cost) + self._home_cost(path[-1], dist)
        if len(path) > 1:
            need = max(need, path_cost(path[:-1], self.cost) + self._home_cost(path[-2], dist))
        return need

    def can_afford(self, path, dist, reserve=0.0):
        """True if the battery covers energy_needed(path) with reserve to spare."""
        if self.battery is None:
            return True
        return self.battery.level - self.energy_needed(path, dist) >= reserve

    def at_station(self):
        return self.position in self.stations

    def walk(self, path, truth, mode="exploring"):
        """Follow path one cell at a time, draining the battery and scanning
        after each step. Stops early if the next cell turns out to be occupied.
        mode is passed to self.on_move. Returns the number of cells moved."""
        self.target = tuple(path[-1])
        moved = 0
        for nxt in path[1:]:
            nxt = tuple(nxt)
            if self.belief.occupied()[nxt]:
                break  # the unknown target was a wall
            e = float(path_cost([self.position, nxt], self.cost))
            if self.battery is not None:
                self.battery.drain(e)  # raises if the robot is ever stranded
            self.stats["energy"] += e
            self.stats["distance"] += path_cost([self.position, nxt])
            self.move(nxt, truth)
            self.trail.append(nxt)
            moved += 1
            if self.on_move is not None:
                self.on_move(self, mode)
        self.target = None
        return moved

    def return_and_recharge(self, truth, dist=None, nxt=None):
        """Drive to the nearest station over known-free cells and charge to full.
        Returns the path driven."""
        if nxt is None:
            dist, nxt = self.home_costs()
        if not np.isfinite(dist[self.position]):
            raise RuntimeError(f"no known route from {self.position} to a station")
        path = path_to_station(self.position, nxt)
        self.walk(path, truth, mode="returning")
        self.battery.charge()
        self.stats["recharges"] += 1
        return path

    # ---- exploration loop -------------------------------------------------

    def explore_step(self, truth, strategy="nearest", reserve=2.0, min_size=5):
        """One step of the proposal's loop:
        1. find frontiers  2. pick one with strategy  3. check the battery covers
        the trip plus the way home (with reserve to spare); if not, go back to the
        nearest station and recharge  4. travel to the frontier.

        If the trip is out of range even when leaving a station on a full
        battery, the target and every cell of its frontier at least as far away
        are skipped from then on, and the strategy picks again.

        Returns (event, path): event is "explored", "recharged" or "done"
        (no reachable frontier left), and path is the cells driven.
        """
        dist = nxt = None
        while True:
            choice = self.choose_frontier(strategy, min_size=min_size, exclude=self.out_of_range)
            if choice is None:
                return "done", []
            if self.battery is None:
                break
            if dist is None:
                dist, nxt = self.home_costs()
            if self.can_afford(choice.path, dist, reserve):
                break
            full_at_station = self.at_station() and self.battery.fraction > 0.999
            if not full_at_station:
                return "recharged", self.return_and_recharge(truth, dist, nxt)
            # Even a full battery can't make this trip: give up on the target
            # and the parts of its frontier that are no closer.
            far = choice.cell_costs[choice.target]
            self.out_of_range.update(c for c, d in choice.cell_costs.items() if d >= far)

        start = len(self.trail) - 1
        self.walk(choice.path, truth)
        self.stats["frontiers_visited"] += 1
        return "explored", self.trail[start:]

    def explore(self, truth, strategy="nearest", reserve=2.0, min_size=5, max_steps=500,
                callback=None):
        """Run explore_step until no reachable frontier is left or max_steps.

        callback(robot, event, path) is called after every step, e.g. to plot.
        Returns self.stats with "steps" and "explored" (fraction of the true
        free space the robot knows is free) added.
        """
        steps = 0
        while steps < max_steps:
            event, path = self.explore_step(truth, strategy, reserve, min_size)
            if callback is not None:
                callback(self, event, path)
            if event == "done":
                break
            steps += 1
        known = (self.belief.free() & truth).sum() / truth.sum()
        return dict(self.stats, steps=steps, explored=float(known))
