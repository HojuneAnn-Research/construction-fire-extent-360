"""Upright box of a stack of whole sheets, or of goods that lean at a wall (Section 2.3 of the
paper).

The shape of a stack of whole sheets is known better than a generated one. An upright box is fitted
to

    outline     deviation of the outline from the edges of the projected box, one-sided where
                another object hides the stack
    direction   the straight edges of the sheets (sheet_edges.py), and the directions of the room
                and of the clearly seen stacks in it
    front       distance of the front read from the image (distance.py)
    width       one side is the width of one sheet (1.25 m) or of two sheets (2.50 m)

Goods cannot stand in a wall. A box that reaches 0.5 m or more into one is fitted again with one
side along this wall and its back at the wall (`fit_at_wall`).

    rays    outline of the stack as unit vectors (n x 3) in the frame of the plan: x to the middle
            of the panorama, y to the left, z up, camera at the origin
    hidden  True for the points of the outline beyond which something nearer stands (hidden.py)
    first   box of the fitted layers, scaled to the distance of the front (layers.box)
    seen    whether the floor is seen below at least a fifth of the stack (distance.factor)

A box is a dict with the centre c, the direction yaw, the sides L and W, the height h of its top and
the height base of its underside above the floor, the mean deviation from the outline in pixels, and
across, a measure of how few straight edges run along the box (0: most of them do).
"""

import math

import cv2
import numpy as np
from scipy.optimize import least_squares
from shapely.geometry import LineString, Polygon

PIXEL = 2 * math.pi / 4096
OUTLINE = 1.5  # deviation of the outline, pixels

# width of one and of two sheets (m) with their shares, log spread; length (m), log spread
WIDTHS, WIDTH_SPREAD = ((1.25, 0.85), (2.5, 0.15)), 0.04
LENGTH, LENGTH_SPREAD = 2.3, 0.3
ANY, ANY_SIDE, ANY_SPREAD = 0.15, 1.6, 0.6  # share of stacks of other sheets; side (m), log spread
START_SIZES = ((2.0, 1.25), (1.25, 2.0), (2.5, 1.25), (1.25, 2.5), (2.5, 2.0), (2.0, 2.5))

EDGE_SPREAD, EDGE_ERROR = 1.2, 8.0  # deg: spread of the edges, highest error of an edge that counts

# height of the underside, and distance of the first reading from the sheets (the edge of the
# pallet), each with its standard deviation in m
ON_PALLET = dict(base=(0.20, 0.07), front=(0.10, 0.10))
LEANING = dict(base=(0.02, 0.03), front=(0.0, 0.03))
DEPTH, ALONG = (0.30, 0.35), (1.25, 0.6)  # sides of leaning goods: median (m), log spread

STEP = np.array([0.3, 0.3, 0.1, 0.2, 0.2, 0.1, 0.05])
LOW = np.array([-40, -40, -99, math.log(0.05), math.log(0.05), 0.05, -0.02])
HIGH = np.array([40, 40, 99, math.log(8), math.log(8), 3.2, 0.4])


def soft(e):
    return np.sign(e) * np.sqrt(2 * (np.sqrt(1 + e * e) - 1))


def sides_of(h):
    """Inward normals and offsets of the sides of a convex polygon, and its area."""
    d = np.roll(h, -1, 0) - h
    n = np.c_[-d[:, 1], d[:, 0]] / (np.hypot(*d.T)[:, None] + 1e-12)
    area = np.sum(h[:, 0] * np.roll(h[:, 1], -1) - h[:, 1] * np.roll(h[:, 0], -1))
    n *= np.sign(area) if area else 1.0
    return n, (h * n).sum(1), abs(area) / 2


def convex(points):
    return cv2.convexHull(points.astype(np.float32))[:, 0].astype(float)


def front(p, directions):
    """Distance of the front of the box p in horizontal directions (n x 2). A direction that
    misses the box counts at its middle."""
    c, s = math.cos(p[2]), math.sin(p[2])
    near, far = np.full(len(directions), -1e9), np.full(len(directions), 1e9)
    for axis, side in (((c, s), p[3]), ((-s, c), p[4])):
        o, half = p[0] * axis[0] + p[1] * axis[1], math.exp(side) / 2
        v = directions[:, 0] * axis[0] + directions[:, 1] * axis[1]
        v = np.where(np.abs(v) < 1e-6, 1e-6, v)
        a, b = (o - half) / v, (o + half) / v
        near, far = np.maximum(near, np.minimum(a, b)), np.minimum(far, np.maximum(a, b))
    return np.maximum(np.where(far < near, (near + far) / 2, near), 0.05)


class Stack:
    """Readings of one stack, and the deviations of a box from them. A box is the vector p:
    centre, direction, log of both sides, height of the top, height of the underside."""

    def __init__(self, rays, hidden, first, camera_height, seen, kind):
        m = rays.mean(0) / np.linalg.norm(rays.mean(0))
        r = np.array([m[1], -m[0], 0.0]) / math.hypot(m[0], m[1])
        self.axes = m, r, np.cross(r, m)
        self.points = np.c_[rays @ r, rays @ self.axes[2]] / (rays @ m)[:, None]
        self.scale = OUTLINE * PIXEL * (1 + (self.points**2).sum(1))
        self.weight = math.sqrt(24 / len(rays))
        self.camera_height, self.base = camera_height, kind["base"]

        # points inside the convex outline: something in front of the stack hides it there
        n, o, area = sides_of(convex(self.points))
        notch = (self.points @ n.T - o).min(1) > max(0.04 * math.sqrt(area), 4 * PIXEL)
        self.hidden = hidden | notch

        base = min(self.base[0], 0.4 * first["h"])
        size = math.log(first["L"]), math.log(first["W"])
        self.first = np.array([*first["c"], first["yaw"], *size, first["h"], base])
        self.middle = math.atan2(m[1], m[0])
        self.turn = np.angle(np.exp(1j * (np.arctan2(rays[:, 1], rays[:, 0]) - self.middle)))
        a = np.linspace(*np.percentile(self.turn, [15, 85]), 9) + self.middle
        self.directions = np.c_[np.cos(a), np.sin(a)]
        distance, (gap, spread) = front(self.first, self.directions), kind["front"]
        self.distance = np.maximum(distance - gap, 0.3)
        spread = spread / float(np.median(distance))
        self.spread = math.hypot(0.03 if seen else 0.15, spread)

    def outline(self, p):
        """Distance of the outline from the edges of the projected box, positive inside."""
        c, s = math.cos(p[2]), math.sin(p[2])
        a, b = math.exp(p[3]) / 2, math.exp(p[4]) / 2
        foot = np.array([[a, b], [-a, b], [-a, -b], [a, -b]]) @ np.array([[c, s], [-s, c]]) + p[:2]
        z = np.array([p[6], max(p[5], p[6] + 0.03)]) - self.camera_height
        P = np.concatenate([np.c_[foot, np.full(4, h)] for h in z])
        m, r, u = self.axes
        depth = np.maximum(P @ m, 0.08)
        n, o, _ = sides_of(convex(np.c_[P @ r / depth, P @ u / depth]))
        e = (self.points @ n.T - o).min(1) / self.scale
        return np.where(self.hidden, np.minimum(e, 0.0), e)

    def common(self, p):
        """Deviations of the outline and of the distance of the front."""
        d = np.median(np.log(front(p, self.directions) / self.distance))
        return np.r_[soft(self.outline(p)) * self.weight, float(d) / self.spread]

    def result(self, p):
        L, W, yaw = math.exp(p[3]), math.exp(p[4]), p[2]
        if L < W:
            L, W, yaw = W, L, yaw + math.pi / 2
        e = np.minimum(np.abs(self.outline(p)) * OUTLINE, 20)
        c = float(p[0]), float(p[1])
        h, base, e = float(p[5]), float(p[6]), float(e.mean())
        return dict(c=c, yaw=float(yaw), L=float(L), W=float(W), h=h, base=base, deviation=e)


def edge_curve(edges):
    """How many edges run in the directions 0 to 90 deg, in steps of 0.1 deg, highest value 1."""
    curve = np.zeros(900)
    if edges is not None and len(edges):
        a, error, length = edges[edges[:, 1] < EDGE_ERROR, :3].T
        if len(a):
            s = np.sqrt(EDGE_SPREAD**2 + error**2)
            turn = (np.arange(0, 90, 0.1)[:, None] - a + 45) % 90 - 45
            curve = (length / s * np.exp(-0.5 * (turn / s) ** 2)).sum(1)
            curve /= curve.max()
    return curve


def fit(rays, hidden, first, edges, camera_height, seen, directions=()):
    """Box of a stack of whole sheets.

    directions: directions along which stacks are stored, as tuples of the direction (deg), its
    share and its spread (deg): the room (0.35, 5 deg), and the clearly seen stacks (together
    0.35, 4 deg)."""
    stack = Stack(rays, hidden, first, camera_height, seen, ON_PALLET)
    curve, start = edge_curve(edges), stack.first
    free = max(1 - sum(share for _, share, _ in directions), 0.05) / 90
    normal = lambda x, middle, spread: math.exp(-0.5 * ((x - middle) / spread) ** 2) / spread

    def along_edges(p):
        """-2 log of the share of the edges in the direction of a side."""
        if not curve.any():
            return 0.0
        a = math.degrees(p[2]) % 90
        y = np.interp(a, np.arange(901) / 10, np.r_[curve, curve[0]])
        return max(-2 * math.log((y + 0.04) / 1.04), 0.0)

    def along_others(p):
        """-2 log of a mixture: along one of the given directions, or in any direction."""
        if not directions:
            return 0.0
        a, density = math.degrees(p[2]), free
        for d, share, spread in directions:
            density += share * normal((a - d + 45) % 90 - 45, 0, spread) / 2.5066
        highest = free + max(share / (spread * 2.5066) for _, share, spread in directions)
        return max(-2 * math.log(density / highest), 0.0)

    def width(p):
        """-2 log of a mixture: one side has the width of one or two sheets, or any width."""
        density = 0.0
        for w, share in WIDTHS:
            for a, b in ((p[3], p[4]), (p[4], p[3])):
                one = normal(a, math.log(w), WIDTH_SPREAD)
                density += share / 2 * one * normal(b, math.log(LENGTH), LENGTH_SPREAD)
        other = math.log(ANY_SIDE)
        other = normal(p[3], other, ANY_SPREAD) * normal(p[4], other, ANY_SPREAD)
        density = (1 - ANY) * density + ANY * other
        return max(-2 * math.log(2 * density * WIDTH_SPREAD * LENGTH_SPREAD + 1e-12) + 4, 0.0)

    def residuals(p):
        prior = [math.sqrt(f(p)) for f in (along_edges, along_others, width)]
        base, spread = stack.base
        size = [(p[5] - start[5]) / 0.15, *((p[3:5] - start[3:5]) / 1.5)]
        return np.r_[stack.common(p), prior, (p[6] - base) / spread, size]

    # start directions: up to three peaks of the edges, the first box, the other directions
    peaks = [i for i in range(900) if curve[i - 1] <= curve[i] > max(curve[(i + 1) % 900], 0.25)]
    turns = [math.radians(i / 10) for i in sorted(peaks, key=lambda i: -curve[i])[:3]]
    turns += [start[2]] + [math.radians(d) for d, share, _ in directions if share >= 0.1]
    turn = lambda a: abs((a + math.pi / 4) % (math.pi / 2) - math.pi / 4)
    kept = []
    for a in turns:
        a %= math.pi / 2
        if all(turn(a - b) >= math.radians(1.5) for b in kept):
            kept.append(a)

    ahead, best = start[:2] / np.hypot(*start[:2]), None
    for a in kept:
        same = abs((start[2] - a + math.pi / 4) % math.pi - math.pi / 4) < math.pi / 4
        sizes = [start[3:5] if same else start[4:2:-1], *np.log(START_SIZES)]
        for size in sizes:
            p = np.array([*start[:2], a, *size, *start[5:]])
            f = float(np.median(np.log(front(p, stack.directions) / stack.distance)))
            p[:2] -= ahead * (math.exp(f) - 1) * np.median(stack.distance)
            p = np.clip(p, LOW + 1e-3, HIGH - 1e-3)
            options = dict(bounds=(LOW, HIGH), x_scale=STEP, diff_step=1e-3, max_nfev=25)
            r = least_squares(residuals, p, **options)
            if best is None or r.cost < best.cost:
                best = r
    return dict(stack.result(best.x), across=along_edges(best.x))


def fit_scene(stacks, camera_height, room_direction):
    """Boxes of all stacks of whole sheets of one image: first in the direction of the room, then
    also in the directions of the clearly seen stacks.

    stacks: list of dicts with rays, hidden, first, edges and seen; room_direction in rad."""

    def fitted(s, directions):
        reading = s["rays"], s["hidden"], s["first"], s["edges"], camera_height, s["seen"]
        return fit(*reading, directions)

    room = ((math.degrees(room_direction) % 90, 0.35, 5.0),)
    boxes = [fitted(s, room) for s in stacks]
    clear = lambda s, b: b["across"] < 1.5 and b["deviation"] < 3 and s["hidden"].mean() < 0.25
    clear = [k for k, (s, b) in enumerate(zip(stacks, boxes)) if clear(s, b)]
    out = []
    for k, s in enumerate(stacks):
        others = [math.degrees(boxes[j]["yaw"]) % 90 for j in clear if j != k]
        out.append(fitted(s, room + tuple((a, 0.35 / len(others), 4.0) for a in others)))
    return out


# --------------------------------------------------------------------------- goods at a wall
def reach(outline, b):
    """How far a box reaches behind the walls of the room (corners `outline`, n x 2), in m."""
    c, s = math.cos(b["yaw"]), math.sin(b["yaw"])
    foot = np.array([[1, 1], [-1, 1], [-1, -1], [1, -1]]) * [b["L"] / 2, b["W"] / 2]
    foot = foot @ np.array([[c, s], [-s, c]]) + b["c"]
    beyond = Polygon(foot).difference(Polygon(outline))
    if beyond.area < 0.02 * Polygon(foot).area:
        return 0.0
    walls = zip(outline, np.roll(outline, -1, 0))
    a, e = min(walls, key=lambda w: LineString(w).distance(beyond.centroid))
    n = np.array([e[1] - a[1], a[0] - e[0]]) / np.hypot(*(e - a))
    n = n if n @ a > 0 else -n
    return max(float(((foot - a) @ n).max()), 0.0)


def wall_in(direction, outline):
    """Distance and index of the wall of the room that a ray from the camera meets first."""
    best = math.inf, -1
    for i, (a, b) in enumerate(zip(outline, np.roll(outline, -1, 0))):
        M = np.c_[direction, a - b]
        if abs(np.linalg.det(M)) < 1e-9:
            continue
        t, u = np.linalg.solve(M, a)
        if 0 < t < best[0] and -1e-6 <= u <= 1 + 1e-6:
            best = float(t), i
    return best


def fit_at_wall(rays, hidden, first, outline, camera_height, seen):
    """Box of goods that lean at the wall of the room (corners `outline`, n x 2) behind them."""
    stack = Stack(rays, hidden, first, camera_height, seen, LEANING)
    unit = lambda a: np.array([math.cos(a), math.sin(a)])
    a = np.linspace(*np.percentile(stack.turn, [10, 90]), 9) + stack.middle
    met = [wall_in(unit(x), outline)[1] for x in a]
    k = max(set(met), key=met.count)
    corner, end = outline[k], outline[(k + 1) % len(outline)]
    along = (end - corner) / np.hypot(*(end - corner))
    normal = np.array([-along[1], along[0]])
    normal = normal if normal @ corner < 0 else -normal
    yaw, away = math.atan2(along[1], along[0]), float(np.hypot(*first["c"]))
    box = lambda x: np.array([x[0], x[1], yaw, *x[2:]])
    gap = lambda x: float((x[:2] - corner) @ normal - math.exp(x[3]) / 2)

    def residuals(x):
        size = (x[2] - math.log(ALONG[0])) / ALONG[1], (x[3] - math.log(DEPTH[0])) / DEPTH[1]
        height = (x[5] - stack.base[0]) / stack.base[1], (x[4] - first["h"]) / 0.15
        return np.r_[stack.common(box(x)), gap(x) / math.hypot(0.10, 0.04 * away), size, height]

    low = np.array([-40, -40, math.log(0.1), math.log(0.05), 0.05, -0.02])
    high = np.array([40, 40, math.log(6), math.log(1.2), 3.4, 0.4])
    step = np.array([0.3, 0.3, 0.2, 0.2, 0.1, 0.05])
    options = dict(bounds=(low, high), x_scale=step, diff_step=1e-3, max_nfev=40)
    ahead, best = unit(stack.middle), None
    for length in (0.6, 1.25, 2.2):
        for distance in (away, wall_in(ahead, outline)[0] - 0.3):
            x = [*(ahead * distance), math.log(length), math.log(DEPTH[0]), first["h"], 0.02]
            r = least_squares(residuals, np.clip(x, low + 1e-3, high - 1e-3), **options)
            if best is None or r.cost < best.cost:
                best = r
    x = best.x
    x[:2] += max(0.02 - gap(x), 0) * normal  # the back stands in front of the wall
    return stack.result(box(x))
