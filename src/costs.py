"computing costs for a given path, given a map and a set of stations"

def compute_costs(path, map, stations):
    """Compute the costs of a given path, given a map and a set of stations.

    Args:
        path (list): A list of (row, col) tuples representing the path.
        map (numpy.ndarray): The map as a boolean array.
        stations (list): A list of (row, col) tuples representing the stations.

    Returns:
        float: The total cost of the path.
    """
    total_cost = 0.0
    for i in range(len(path) - 1):
        r1, c1 = path[i]
        r2, c2 = path[i + 1]
        if not map[r1, c1] or not map[r2, c2]:
            raise ValueError(f"Path goes through an obstacle at {(r1, c1)} or {(r2, c2)}")
        # Compute the cost as the Euclidean distance between the two points
        cost = np.sqrt((r2 - r1) ** 2 + (c2 - c1) ** 2)
        total_cost += cost
    
    # Add a penalty for being far from stations
    for r, c in path:
        min_dist_to_station = min(np.sqrt((r - sr) ** 2 + (c - sc) ** 2) for sr, sc in stations)
        total_cost += min_dist_to_station * 0.1  # Penalty factor
    return total_cost