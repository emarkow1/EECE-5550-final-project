"computing costs for a given path, given a map and a set of stations"
import numpy as np
import networkx as nx
import matplotlib.pyplot as plt

from battery import dist_to_stations

def compute_costs(path, map, stations):
    """Compute the costs of a given path, given a map and a set of stations.

    Args:
        path (list): A list of (row, col) tuples representing the path.
        map (numpy.ndarray): The map as a boolean array.
        stations (list): A list of (row, col) tuples representing the stations.

    Returns:
        float: The total cost of the path.
    """
    if len(path) == 0:
        return 0.0
    if len(stations) == 0:
        raise ValueError("No stations provided for cost computation.")
    
    free_cells = np.argwhere(map)
    pts = np.array(path)
    station_pts = np.array(stations)
    n_rows, n_cols = map.shape
    
    # Boundary check for negative indices
    if np.any(pts < 0) or np.any(pts[:, 0] >= n_rows) or np.any(pts[:, 1] >= n_cols):
        raise ValueError("Path contains out-of-bounds coordinates.")
    
    # every cell, including the path
    blocked_cells = np.zeros_like(map, dtype=bool)
    if blocked_cells.shape != map.shape:
        raise ValueError("Blocked cells array must have the same shape as the map.")
    
    # Step validation: Ensure all path points are within the map and not blocked
    for r, c in pts:
        if not (0 <= r < n_rows and 0 <= c < n_cols):
            raise ValueError(f"Path point ({r}, {c}) is out of bounds.")
        if blocked_cells[r, c]:
            raise ValueError(f"Path point ({r}, {c}) is blocked.")
    
    # Path Length
    seg_length = np.sum(np.sqrt(np.sum(np.diff(pts, axis=0)**2, axis=1)))
    length_cost = seg_length.sum()
    
    # distance from each point in the path to the nearest station
    dist, nxt = dist_to_stations(map, stations)
    
    #length weighted penalty for distance to nearest station
    dist_cost = np.sum(dist[pts[:, 0], pts[:, 1]])
    print(f"Path length cost: {length_cost}, Distance to stations cost: {dist_cost}")
    return float(length_cost + dist_cost)