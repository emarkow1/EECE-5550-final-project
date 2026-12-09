import numpy as np


def _dilate8(mask):
    """8-connected binary dilation of a bool array (numpy-only)."""
    p = np.pad(mask, 1)
    out = np.zeros_like(mask)
    H, W = mask.shape
    for dr in (0, 1, 2):
        for dc in (0, 1, 2):
            out |= p[dr:dr + H, dc:dc + W]
    return out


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

    def frontier(self, eps=0.1, free_thresh=0.2):
        """Unknown cells that border a known-free cell (8-connected)."""
        return self.unknown(eps) & _dilate8(self.free(free_thresh))
