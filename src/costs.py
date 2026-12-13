"Compute costs for a grid path and a set of charging stations."
import numpy as np

from battery import dist_to_stations, path_cost

def compute_costs(path, map, stations, cost=None):
    """Compute a path cost plus the station-distance cost at every path cell.

    Args:
        path (list): 8-connected (row, col) grid points.
        map (numpy.ndarray): Boolean passability array, with True for free cells.
        stations (list): Charging station (row, col) coordinates.
        cost (numpy.ndarray, optional): Per-cell terrain cost array.

    Returns:
        float: Travel cost plus summed distance-to-nearest-station cost.
    """
    if len(path) == 0:
        return 0.0
    if len(stations) == 0:
        raise ValueError("No stations provided for cost computation.")
    if map.ndim != 2:
        raise ValueError("Map must be a two-dimensional array.")
    if cost is not None and cost.shape != map.shape:
        raise ValueError("Terrain cost array must have the same shape as the map.")

    n_rows, n_cols = map.shape
    pts = np.asarray(path)
    if pts.ndim != 2 or pts.shape[1] != 2:
        raise ValueError("Path must contain (row, col) coordinate pairs.")
    if not np.issubdtype(pts.dtype, np.integer):
        raise ValueError("Path coordinates must be integers.")

    if np.any(pts < 0) or np.any(pts[:, 0] >= n_rows) or np.any(pts[:, 1] >= n_cols):
        raise ValueError("Path contains out-of-bounds coordinates.")

    for r, c in pts:
        if not map[r, c]:
            raise ValueError(f"Path point ({r}, {c}) is blocked.")

    for start, end in zip(pts[:-1], pts[1:]):
        dr = int(end[0] - start[0])
        dc = int(end[1] - start[1])
        if abs(dr) > 1 or abs(dc) > 1:
            raise ValueError("Path points must be 8-connected grid neighbors.")
        if dr and dc and not (map[start[0], end[1]] and map[end[0], start[1]]):
            raise ValueError("Diagonal path step cuts a corner past an obstacle.")

    for station in stations:
        r, c = station
        if not (0 <= r < n_rows and 0 <= c < n_cols):
            raise ValueError(f"Station ({r}, {c}) is out of bounds.")
        if not map[r, c]:
            raise ValueError(f"Station ({r}, {c}) is blocked.")

    travel_cost = path_cost([tuple(point) for point in pts], cost)
    dist, _ = dist_to_stations(map, stations, cost)

    station_cost = sum(dist[r, c] for r, c in pts)
    print(f"Path length cost: {travel_cost}, Distance to stations cost: {station_cost}")
    return float(travel_cost + station_cost)