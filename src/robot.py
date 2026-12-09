from sensor import Sensor
from occupancy import BeliefGrid

class Robot():
    """A robot that can explore a map and update its belief about the environment."""

    def __init__(self, sensor, initial_pos: tuple, initial_belief: BeliefGrid):
        self.sensor = sensor
        self.position = initial_pos
        self.belief = initial_belief

    def move(self, new_pos: tuple):
        """Move the robot to a new position."""
        self.position = new_pos
        self.belief.update(self.position)

    def sense(self, truth):
        """Use the robot's sensor to scan the environment and update its belief."""
        return self.sensor.sense(self.position, truth)

    def plan_path(self, goal: tuple):
        """Plan a path to the goal using the robot's belief about the environment."""
        # Implement path planning algorithm (e.g., A*, Dijkstra) based on self.belief
        pass