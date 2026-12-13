from sensor import Sensor
from occupancy import BeliefGrid, octile_distance
import numpy as np
import networkx as nx

def euclidean_distance(a, b):
    if type(a) == tuple and type(b) == tuple:
        a, b = np.array(a), np.array(b)
    return np.linalg.norm(a - b)

class Robot():
    """A robot that can explore a map and update its belief about the environment."""

    def __init__(self, sensor: Sensor, initial_pos: tuple, initial_belief: BeliefGrid):
        self.sensor = sensor
        self.position = initial_pos
        self.belief = initial_belief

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
        