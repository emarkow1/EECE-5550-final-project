import numpy as np


def disk_mask(radius):
    """Bool (2r+1, 2r+1) array: True inside a circle of the given radius."""
    y, x = np.ogrid[-radius:radius + 1, -radius:radius + 1]
    return x * x + y * y <= radius * radius


def square_mask(half_width):
    """Bool (2h+1, 2h+1) array, all True."""
    n = 2 * half_width + 1
    return np.ones((n, n), dtype=bool)


def bresenham(r0, c0, r1, c1):
    """Grid cells on the line from (r0, c0) to (r1, c1), both ends included."""
    pts = []
    dr, dc = abs(r1 - r0), abs(c1 - c0)
    sr = 1 if r1 > r0 else -1
    sc = 1 if c1 > c0 else -1
    err = dr - dc
    r, c = r0, c0
    while True:
        pts.append((r, c))
        if r == r1 and c == c1:
            return pts
        e2 = 2 * err
        if e2 > -dc:
            err -= dc
            r += sr
        if e2 < dr:
            err += dr
            c += sc


def precompute_rays(mask):
    """Rays (lists of (dr, dc) offsets from the centre) covering every cell of the mask.

    A ray is cast to every mask cell, then any ray that is a prefix of a longer
    ray is dropped. Every mask cell is still the endpoint of some ray, so there
    are no gaps between rays. The mask must have odd side lengths; the robot
    sits at its centre.
    """
    if mask.shape[0] % 2 == 0 or mask.shape[1] % 2 == 0:
        raise ValueError("sensor mask must have odd dimensions")
    hr, hc = mask.shape[0] // 2, mask.shape[1] // 2
    rays = set()
    for r, c in zip(*np.nonzero(mask)):
        ray = bresenham(0, 0, int(r) - hr, int(c) - hc)[1:]  # drop the robot's own cell
        # Stop the ray where it leaves the mask (matters for non-convex masks).
        for i, (dr, dc) in enumerate(ray):
            if not mask[dr + hr, dc + hc]:
                ray = ray[:i]
                break
        if ray:
            rays.add(tuple(ray))
    prefixes = {ray[:i] for ray in rays for i in range(1, len(ray))}
    return [list(ray) for ray in sorted(rays - prefixes)]


class Sensor:
    """Line-of-sight sensor whose envelope is defined by a bool mask.

    Rays are precomputed once from the mask and reused for every scan.
    Each ray stops at the first occupied cell, which is reported as an obstacle;
    cells behind it stay unobserved.
    """

    def __init__(self, mask):
        self.mask = np.asarray(mask, dtype=bool)
        self.rays = precompute_rays(self.mask)

    @classmethod
    def disk(cls, radius):
        return cls(disk_mask(radius))

    def sense(self, pos, truth):
        """Scan the true map from pos.

        pos:   (row, col) of the robot.
        truth: bool array, True = free.
        Returns (rows, cols, occupied) arrays ready for BeliefGrid.update.
        """
        H, W = truth.shape
        r0, c0 = pos
        seen = {}
        if 0 <= r0 < H and 0 <= c0 < W:
            seen[(r0, c0)] = not truth[r0, c0]
        for ray in self.rays:
            for dr, dc in ray:
                r, c = r0 + dr, c0 + dc
                if not (0 <= r < H and 0 <= c < W):
                    break
                is_occ = not truth[r, c]
                seen[(r, c)] = is_occ
                if is_occ:
                    break  # occluded beyond this cell
        if not seen:
            empty = np.array([], dtype=int)
            return empty, empty, np.array([], dtype=bool)
        cells = np.array(list(seen.keys()), dtype=int)
        occupied = np.fromiter(seen.values(), dtype=bool, count=len(seen))
        return cells[:, 0], cells[:, 1], occupied
