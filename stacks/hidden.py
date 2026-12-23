"""Parts of the outline of a stack beyond which something nearer stands (Section 2.3 of the paper).

There the stack may extend behind the column or the goods in front of it. Two depth maps have to
agree on it, and columns are also found from the labels of SAM 3.
"""

import math

import numpy as np

OUTSIDE, INSIDE = 1.0, 0.8  # distance of the compared points from the outline, deg
NEARER = 0.88  # the outside counts as nearer below this share of the distance inside
COLUMN = 8  # bit of a column in the labels


def smooth(a, k=3):
    """Moving average along a closed line."""
    kernel = np.ones(2 * k + 1) / (2 * k + 1)
    closed = lambda c: np.r_[c[-k:], c, c[:k]]
    return np.stack([np.convolve(closed(c), kernel, "valid") for c in a.T], 1)


def behind(rays, camera_height, maps):
    """True for the points of the outline (rays, n x 3, frame of the plan) beyond which both
    depth maps (512 x 1024, any scale) are nearer by 12 %, unless this is the floor."""
    m = rays.mean(0) / np.linalg.norm(rays.mean(0))
    r = np.array([m[1], -m[0], 0.0]) / math.hypot(m[0], m[1])
    u = np.cross(r, m)
    P = np.c_[rays @ r, rays @ u] / (rays @ m)[:, None]
    S = smooth(P)
    t = np.roll(S, -2, 0) - np.roll(S, 2, 0)
    t /= np.maximum(np.hypot(*t.T), 1e-9)[:, None]
    area = np.sum(S[:, 0] * np.roll(S[:, 1], -1) - S[:, 1] * np.roll(S[:, 0], -1))
    normal = np.c_[t[:, 1], -t[:, 0]] * np.sign(area)
    scale = (1 + (P**2).sum(1))[:, None]

    def read(depth, shift):
        """Distance in the map and angle below the horizon, `shift` degrees outside the outline."""
        q = P + normal * math.radians(shift) * scale
        d = m + q[:, [0]] * r + q[:, [1]] * u
        longitude = np.arctan2(-d[:, 1], d[:, 0])
        below = np.arctan2(-d[:, 2], np.hypot(d[:, 0], d[:, 1]))
        h, w = depth.shape
        y = np.clip(((0.5 + below / math.pi) * h).astype(int), 0, h - 1)
        x = ((longitude / (2 * math.pi) + 0.5) * w).astype(int) % w
        return depth[y, x].astype(float), below

    nearer, floor = np.ones(len(P), bool), np.ones(len(P), bool)
    for depth in maps:
        a, below = read(depth, OUTSIDE)
        b, _ = read(depth, -INSIDE)
        c, below_c = read(depth, OUTSIDE + 0.8)
        nearer &= (a < NEARER * b) | (c < NEARER * b)
        # on the floor the distance changes with the angle as on a plane
        plane = np.maximum(np.sin(below_c), 1e-3) / np.maximum(np.sin(below), 1e-3)
        floor &= (below > math.radians(2)) & (np.abs(a / c / plane - 1) < 0.06)
        floor &= normal[:, 1] < -0.3
    hit = (nearer & ~floor).astype(float)
    return np.convolve(np.r_[hit[-3:], hit, hit[:3]], np.ones(7) / 7, "valid") > 0.5


def beside_column(rays, tiles):
    """True for the points of the outline next to a column (labels in distance.Tiles) whose foot
    is lower in the image than the stack beside it, so that it stands in front."""
    longitude = np.arctan2(-rays[:, 1], rays[:, 0])
    below = np.arcsin(np.clip(-rays[:, 2], -1, 1))
    middle = math.atan2(-rays[:, 1].mean(), rays[:, 0].mean())
    turn = np.angle(np.exp(1j * (longitude - middle)))
    half = (turn.min() + turn.max()) / 2
    hit = np.zeros(len(rays), bool)
    for j in range(len(rays)):
        side = 1 if turn[j] > half else -1
        for shift in (0.5, 1.0):
            labels, angle = tiles.column(longitude[j] + side * math.radians(shift))
            column = (labels & COLUMN) > 0
            k = int(np.clip(np.searchsorted(angle, below[j]), 0, len(angle) - 1))
            if not column[k]:
                continue
            end = np.flatnonzero(~column[k:])
            foot = angle[k + end[0] - 1] if len(end) else angle[-1]
            near = np.abs(turn - turn[j]) < math.radians(1.5)
            if foot > below[near].max() - math.radians(0.15):
                hit[j] = True
                break
    return hit
