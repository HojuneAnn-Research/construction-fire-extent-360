"""Distance of a stack from three readings of the image (Section 2.3 of the paper).

The outline of a stack does not fix its distance, because a larger stack farther away has the same
outline. Its lower edge is not a point of the floor either: the sheets lie on a pallet or on
battens, or something hides their foot. In every direction of the outline the distance of the front
is read from

    the edge of the floor below the stack, camera height / tan(angle below the horizon)
    the depth map of DAP and the depth map of PanDA, in the lower third of the stack, with the scale
    and shift that put the floor and the ceiling at their heights

and the distance on which these readings agree best is taken. The median of its ratio to the
distance of the fitted shape is the factor by which layers.scaled moves the shape along the line of
sight.
"""

import math

import numpy as np

DIRECTIONS = np.linspace(-math.pi, math.pi, 360, endpoint=False)  # of the plan (room/plan.py)

# floor edge, DAP, PanDA: weight, and standard deviation of the log distance
WEIGHT = np.array([1.0, 0.7, 0.7])
SPREAD = np.array([0.04, 0.08, 0.10])

FLOOR = 1  # bit of the floor in the labels


class Tiles:
    """Labels of SAM 3 in perspective views around the camera.

    labels: n x size x size with the bits of room/network.py, yaw: direction of every view (deg),
    fov: its field of view (deg)."""

    def __init__(self, labels, yaw, fov):
        self.labels, self.yaw, self.size = labels, np.radians(yaw), labels.shape[1]
        self.f = self.size / 2 / math.tan(math.radians(fov) / 2)

    def column(self, longitude):
        """Labels in the direction of a longitude and their angles below the horizon."""
        turn = (longitude - self.yaw + math.pi) % (2 * math.pi) - math.pi
        k = int(np.abs(turn).argmin())
        x = round(self.f * math.tan(turn[k]) + self.size / 2 - 0.5)
        row = np.arange(self.size) + 0.5 - self.size / 2
        x = int(np.clip(x, 0, self.size - 1))
        return self.labels[k][:, x], np.arctan(row * math.cos(turn[k]) / self.f)


def runs(a, least):
    """First index of every run of at least `least` True values."""
    edge = np.flatnonzero(np.diff(np.r_[0, a.astype(np.int8), 0]))
    start, end = edge[::2], edge[1::2]
    return start[end - start >= least]


def floor_below(mask, tiles, floor, reach=4.0, least=6):
    """For every column of a mask (1024 x 2048, panorama): its longitude, the angle below the
    horizon of its lower edge, and the angle at which the floor begins within `reach` degrees
    below it (nan where no floor follows). floor: mask of the floor in the panorama, for the
    nadir."""
    height, width = mask.shape
    columns, longitudes, lower, begin = [], [], [], []
    for u in np.flatnonzero(mask.any(0)):
        v = height - 1 - int(np.argmax(mask[::-1, u]))
        edge = ((v + 1.0) / height - 0.5) * math.pi
        if edge <= math.radians(1.0):
            continue
        longitude = ((u + 0.5) / width - 0.5) * 2 * math.pi
        labels, angle = tiles.column(longitude)
        start = math.nan
        if edge < angle[-1] - math.radians(0.6):
            a = int(np.searchsorted(angle, edge - math.radians(0.35)))
            b = int(np.searchsorted(angle, edge + math.radians(reach)))
            first = runs((labels[a : b + least] & FLOOR) > 0, least)
            if len(first) and first[0] + a < len(angle):
                t = np.tan(angle)
                start = math.atan(t[a + first[0]] - 0.5 * (t[1] - t[0]))
        else:
            first = runs(floor[v + 1 : v + 4 + int(reach / 180 * height), u], 3)
            if len(first):
                start = ((v + 1 + first[0]) / height - 0.5) * math.pi
        columns.append(u), longitudes.append(longitude), lower.append(edge), begin.append(start)
    return np.array(columns, int), np.array(longitudes), np.array(lower), np.array(begin)


def front_in_depth(depth, mask, columns, share=0.34):
    """Distance along the floor in the lower third of the mask, from a depth map with 360
    directions and 512 rows (room/network.py)."""
    r = np.full(len(columns), np.nan)
    for j, u in enumerate(columns):
        longitude = ((u + 0.5) / mask.shape[1] - 0.5) * 2 * math.pi
        k = int(np.abs(np.angle(np.exp(1j * (DIRECTIONS - longitude)))).argmin())
        v = np.flatnonzero(mask[:, u])
        v = v[-max(3, int(round(share * len(v)))) :]
        rows = np.unique(np.clip(((v + 0.5) / 2).astype(int), 0, depth.shape[1] - 1))
        r[j] = np.median(depth[k][rows])
    return r


def agree(readings):
    """Distance on which most of the readings agree (n x 3, nan where missing), and its support."""
    with np.errstate(all="ignore"):
        x = np.log(readings)
    ok = np.isfinite(x)
    weight, x = WEIGHT * ok, np.where(ok, x, 0.0)
    best, distance = np.full(len(x), -1.0), np.full(len(x), np.nan)
    for j in range(x.shape[1]):
        near = np.exp(-0.5 * ((x - x[:, [j]]) / np.maximum(SPREAD, SPREAD[j])) ** 2) * ok
        support = np.where(ok[:, j], (weight * near).sum(1), -9.0)
        w = weight * near / SPREAD**2
        better = support > best + 1e-9
        distance[better] = np.exp((w * x).sum(1) / np.maximum(w.sum(1), 1e-9))[better]
        best[better] = support[better]
    return distance, best


def front_of_box(b, longitude):
    """Distance of the front of an upright box (layers.box) in the directions of the longitudes."""
    d = np.c_[np.cos(longitude), -np.sin(longitude)]
    u = np.array([math.cos(b["yaw"]), math.sin(b["yaw"])])
    near, far = np.full(len(d), -np.inf), np.full(len(d), np.inf)
    for axis, half in ((u, b["L"] / 2), (np.array([-u[1], u[0]]), b["W"] / 2)):
        with np.errstate(divide="ignore", invalid="ignore"):
            t = (np.asarray(b["c"]) @ axis + np.array([[-half], [half]])) / (d @ axis)
        near, far = np.maximum(near, t.min(0)), np.minimum(far, t.max(0))
    return np.where((far >= near) & (far > 0), np.maximum(near, 0.05), np.nan)


def factor(mask, b, camera_height, tiles, floor, dap, panda):
    """Factor of the distance of a fitted stack with the box b, and the share of its directions in
    which the floor is seen below it.

    The fit stands on the lower edge where the foot is seen; elsewhere the front of its box
    counts."""
    columns, longitude, lower, begin = floor_below(mask, tiles, floor)
    if len(columns) < 3:
        return 1.0, 0.0
    seen = np.isfinite(begin)
    on_floor = camera_height / np.tan(begin)
    maps = [front_in_depth(d, mask, columns) for d in (dap, panda)]
    distance, support = agree(np.c_[on_floor, maps[0], maps[1]])
    fitted = np.where(seen, camera_height / np.tan(lower), front_of_box(b, longitude))
    x = np.log(distance / fitted)
    ok = np.isfinite(x)
    if ok.sum() < 3:
        return 1.0, float(seen.mean())
    x, w = x[ok], support[ok]
    order = np.argsort(x)
    c = np.cumsum(w[order])
    return float(np.exp(x[order][np.searchsorted(c, c[-1] / 2)])), float(seen.mean())
