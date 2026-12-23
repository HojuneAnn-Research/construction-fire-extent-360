"""Shape of a stack from generated shapes and its outline in the image (Section 2.3 of the paper).

SAM 3D Objects completes a stack from one view, but the size of its shapes is not reliable. Every
sample is set upright on the floor and scaled so that its ends, its top and its bottom agree with
the outline in the panorama (`place`). The samples are cut into 16 horizontal layers, whose
rectangles give the start values and their spread (`start_values`). Size, place and rectangles are
then changed until the projected layers match the outline in a perspective view of the stack
(`fit`).

    view     perspective view centred on the stack, a dict with
                 mask    size x size, True on the stack
                 hidden  size x size, True on objects in front of the stack, or None
                 f       focal length in pixels
                 axes    3 x 3, left, upward and forward direction of the view in the frame below
    outline  outline in the panorama, a dict with one value per column of the stack
                 angle, upper, lower  azimuth of the column, angles below the horizon of both edges
                 left, right          azimuths of the ends
                 lower_hidden         True where another object hides the lower edge
                 ends_hidden          the same for both ends
                 contact              direction of the line in which the front meets the floor
    shapes   samples of SAM 3D Objects, dicts with points (voxel centres between -0.5 and 0.5),
             scale, R and t

Frame of this module: x to the middle of the panorama, y to the right, z up, camera at the origin.
Only `box` returns the frame of the plan (room/plan.py), in which y points to the left.
"""

import math

import cv2
import numpy as np
from scipy.ndimage import label
from scipy.optimize import least_squares, minimize

PIXEL = 2 * math.pi / 4096  # unit of all deviations from the outline, rad
LAYERS, POINTS = 16, 180  # number of layers, and of points on the outline

# Standard deviations of the changes. Whole stack: log of both sides and of the height, shift along
# and across the line of sight (m), direction. One layer: shift (m), direction, log of both sides.
WHOLE = np.array([0.3, 0.3, 0.1, 0.2, 0.2, math.radians(8)])
LAYER = np.array([0.02, 0.02, math.radians(1.5), 0.02, 0.02])
EQUAL = 0.05  # the sheets of a stack have equal sides: deviation of their log from the median

HIDDEN = 0.25  # share of hidden outline above which the stack takes the direction of the room


def wrap(a, period=2 * math.pi):
    return (a + period / 2) % period - period / 2


def turned(P, a):
    c, s = math.cos(a), math.sin(a)
    return P @ np.array([[c, s, 0], [-s, c, 0], [0, 0, 1]])


def largest_part(points):
    """Largest connected part of a shape of 64 x 64 x 64 voxels."""
    i = np.round((points + 0.5) * 64 - 0.5).astype(int) + 1
    grid = np.zeros((66, 66, 66), bool)
    grid[tuple(i.T)] = True
    parts, n = label(grid, np.ones((3, 3, 3)))
    if n < 2:
        return points
    return points[parts[tuple(i.T)] == np.bincount(parts.ravel())[1:].argmax() + 1]


def upright(shape, view):
    """Matrix from the voxels to the frame of the camera, with the most vertical axis set
    upright."""
    A = shape["R"] @ view["axes"]
    k = int(np.argmax(np.abs(A[:, 2])))
    a = A[k] * np.sign(A[k, 2])
    v = np.cross(a, [0.0, 0.0, 1.0])
    K = np.array([[0, -v[2], v[1]], [v[2], 0, -v[0]], [-v[1], v[0], 0]])
    return shape["scale"] * A @ (np.eye(3) + K + K @ K / (1 + a[2])).T


# ------------------------------------------------------------------- one shape on the outline
def in_columns(outline):
    """Outline in 12 to 40 equal parts of its width."""
    left, right = outline["left"], outline["right"]
    n = int(np.clip((right - left) / PIXEL / 4, 12, 40))
    k = np.clip(((outline["angle"] - left) / (right - left) * n).astype(int), 0, n - 1)
    parts = [k == j for j in range(n)]
    middle = lambda a: np.array([np.median(a[p]) if p.any() else np.nan for p in parts])
    hidden = np.array([p.any() and outline["lower_hidden"][p].mean() > 0.3 for p in parts])
    edges = middle(outline["upper"]), middle(outline["lower"])
    return left, right, *edges, hidden, outline["ends_hidden"]


def silhouette(P, left, right, n):
    """Ends, upper and lower edge of the points P as they are seen from the camera."""
    angle = wrap(np.arctan2(P[:, 1], P[:, 0]) - (left + right) / 2) + (left + right) / 2
    down = np.arctan2(-P[:, 2], np.hypot(P[:, 0], P[:, 1]))
    k = np.clip(((angle - left) / (right - left) * n).astype(int), -1, n) + 1
    upper, lower = np.full(n + 2, np.inf), np.full(n + 2, -np.inf)
    np.minimum.at(upper, k, down)
    np.maximum.at(lower, k, down)
    return angle.min(), angle.max(), upper[1:-1], lower[1:-1]


def deviation(P, target):
    """Deviation of the points P from the outline. Behind another object the stack may be larger."""
    left, right, upper, lower, hidden, ends = target
    a, b, top, bottom = silhouette(P, left, right, len(upper))
    a = max(a - left, 0) if ends[0] else a - left
    b = min(b - right, 0) if ends[1] else b - right
    ok = np.isfinite(top) & np.isfinite(upper)
    below = (bottom - lower)[ok]
    below = np.where(hidden[ok], np.minimum(below, 0), below)
    soft = lambda x: np.sum(2 * (np.sqrt(1 + (x / PIXEL) ** 2) - 1))
    edges = (soft((top - upper)[ok]) + soft(below)) / max(ok.sum(), 1)
    return 4 * soft(np.array([a, b])) + 8 * edges + 50 * (1 - ok.mean())


def place(shape, view, outline, camera_height, direction=None):
    """One shape upright on the floor, with the scale, place and direction that fit the outline
    best.

    The direction starts once from the line on the floor and once from the shape itself. With a
    given `direction` it is fixed. Returns the points, their direction and the remaining
    deviation."""
    target, points = in_columns(outline), largest_part(shape["points"])
    P = points @ upright(shape, view)
    P = P - (P.min(0) + P.max(0)) / 2
    P[:, 2] -= P[:, 2].min()
    middle = (points.min(0) + points.max(0)) / 2 * shape["scale"] @ shape["R"] + shape["t"]
    middle = (middle @ view["axes"])[:2]
    distance = np.hypot(*middle)
    ahead = middle / distance
    side = np.array([-ahead[1], ahead[0]])
    foot = P[P[:, 2] < 0.15 * np.ptp(P[:, 2])][:, :2]
    own = math.radians(cv2.minAreaRect(foot.astype(np.float32))[2])

    few = P
    if len(P) >= 12000:
        few = P[np.random.default_rng(0).choice(len(P), 12000, False)]
    steps = np.array([0.08, 0.04, 0.02, 0.06])  # log scale, distance, side (shares), direction
    turns = [wrap(outline["contact"] - own, math.pi / 2), 0.0]
    if direction is not None:
        steps, turns = steps[:3], [wrap(direction - own, math.pi / 2)]

    def moved(P, v):
        """Scaled and moved on the floor."""
        shift = distance * ((1 + v[1]) * ahead + v[2] * side)
        return P * math.exp(v[0]) + np.r_[shift, -camera_height]

    best = None
    for turn in turns:
        Q = turned(few, turn)

        def cost(v):
            if len(v) < 4:
                return deviation(moved(Q, v), target)
            change = 10 * (v[3] / math.radians(10)) ** 2
            return deviation(moved(turned(Q, v[3]), v), target) + change

        for scale in (-0.15, 0.0, 0.15):
            x = np.r_[scale, np.zeros(len(steps) - 1)]
            simplex = x + np.r_[np.zeros((1, len(x))), np.diag(steps)]
            options = dict(initial_simplex=simplex, xatol=1e-4, fatol=1e-3, maxiter=150 * len(x))
            r = minimize(cost, x, method="Nelder-Mead", options=options)
            if best is None or r.fun < best[0]:
                best = float(r.fun), turn + (r.x[3] if len(x) > 3 else 0.0), r.x
    cost, turn, v = best
    return moved(turned(P, turn), v), wrap(own + turn, math.pi / 2), cost


# --------------------------------------------------------------------------------- layers
def cut(P, direction, n=LAYERS):
    """Rectangles (x, y, direction, both sides) of the points P in n layers, and their height."""
    z, middle = P[:, 2], P[:, :2].mean(0)
    low, height = z.min(), np.ptp(z)
    layers = [[] for _ in range(n)]
    for level in np.unique(np.round(z, 5)):
        p = P[np.abs(z - level) < 1e-4][:, :2]
        if len(p) < 8:
            continue
        (x, y), (a, b), t = cv2.minAreaRect(((p - middle) * 100).astype(np.float32))
        t = math.radians(t)
        d = wrap(t - direction, math.pi / 2)
        if round((t - direction - d) / (math.pi / 2)) % 2:
            a, b = b, a
        k = min(int((level - low) / height * n), n - 1)
        layers[k].append(
            [x / 100 + middle[0], y / 100 + middle[1], direction + d, a / 100, b / 100]
        )
    R = np.array([np.median(r, 0) if r else np.full(5, np.nan) for r in layers])
    for column in R.T:
        gap = np.isnan(column)
        column[gap] = np.interp(np.flatnonzero(gap), np.flatnonzero(~gap), column[~gap])
    return R, height


def start_values(shapes, view, outline, camera_height, direction=None):
    """Layers of every shape, and the median of their heights."""
    placed = [place(s, view, outline, camera_height, direction) for s in shapes]
    placed = [p for p in placed if np.ptp(p[0][:, 2]) >= 1e-3] or placed  # shape without height
    first = min(placed, key=lambda p: p[2])[1]
    cuts = [cut(P, first + wrap(d - first, math.pi / 2)) for P, d, _ in placed]
    layers = np.array([c[0] for c in cuts])
    if direction is not None:
        layers[..., 2] = first
    return layers, float(np.median([c[1] for c in cuts]))


def corners(layers, z):
    """Eight corners of every layer. z: heights of the horizontal cuts from the camera."""
    c, s = np.cos(layers[:, 2:3]), np.sin(layers[:, 2:3])
    a = layers[:, 3:4] / 2 * np.array([1, -1, -1, 1])
    b = layers[:, 4:5] / 2 * np.array([1, 1, -1, -1])
    q = np.stack([a * c - b * s + layers[:, :1], a * s + b * c + layers[:, 1:2]], -1)
    level = lambda h: np.concatenate([q, np.broadcast_to(h[:, None, None], (*q.shape[:2], 1))], -1)
    return np.concatenate([level(z[:-1]), level(z[1:])], 1)


def projected(layers, z, view):
    """Convex outline of every layer in the view, in pixels."""
    X = corners(layers, z) @ view["axes"].T
    p = -X[..., :2] / np.maximum(X[..., 2:], 0.05) * view["f"] + len(view["mask"]) / 2 - 0.5
    return [q[cv2.convexHull(q.astype(np.float32), returnPoints=False)[:, 0]] for q in p]


def inside(polygons, points):
    """Distance of the points from the edge of the union of convex polygons, positive inside."""
    best = np.full(len(points), -1e9)
    for h in polygons:
        d = np.roll(h, -1, 0) - h
        n = np.c_[-d[:, 1], d[:, 0]] / (np.hypot(*d.T)[:, None] + 1e-12)
        area = np.sum(h[:, 0] * np.roll(h[:, 1], -1) - h[:, 1] * np.roll(h[:, 0], -1))
        n = n * np.sign(area)
        e = np.einsum("ij,kj->ki", n, points) - (h * n).sum(1)
        best = np.maximum(best, e.min(1))
    return best


def changed(v, mean, height, camera_height):
    """Layers and heights of their cuts after the changes v of the whole stack and of the layers."""
    whole, each = v[:6], v[6:].reshape(-1, 5)
    c, s = math.cos(mean[0, 2]), math.sin(mean[0, 2])
    axes = np.array([[c, s], [-s, c]])
    middle = mean[:, :2].mean(0)
    ahead = middle / np.hypot(*middle)
    side = np.array([-ahead[1], ahead[0]])
    q = (mean[:, :2] - middle) @ axes.T * np.exp(whole[:2])
    c, s = math.cos(whole[5]), math.sin(whole[5])
    q = q @ np.array([[c, s], [-s, c]]) + each[:, :2] * np.exp(whole[:2]).mean()
    q = q @ axes + middle + whole[3] * ahead + whole[4] * side
    z = np.linspace(0, height * math.exp(whole[2]), len(mean) + 1) - camera_height
    sides = mean[:, 3:] * np.exp(whole[:2] + each[:, 3:])
    return np.c_[q, mean[:, 2] + whole[5] + each[:, 2], sides], z


def contour(mask, n=POINTS):
    """N points at equal steps along the outline of the largest part of a mask."""
    count, parts, size, _ = cv2.connectedComponentsWithStats(mask.astype(np.uint8), connectivity=8)
    if count > 2:
        mask = parts == 1 + int(np.argmax(size[1:, 4]))
    lines = cv2.findContours(mask.astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)[0]
    c = max(lines, key=len)[:, 0].astype(float)
    s = np.r_[0, np.cumsum(np.hypot(*np.diff(c, axis=0).T))]
    t = np.linspace(0, s[-1], n, endpoint=False)
    return np.stack([np.interp(t, s, c[:, j]) for j in (0, 1)], 1)


def hidden_points(view, points):
    """True for points of the outline within three pixels of the panorama of an object in front."""
    if view["hidden"] is None or not view["hidden"].any():
        return np.zeros(len(points), bool)
    away = cv2.distanceTransform((~view["hidden"]).astype(np.uint8), cv2.DIST_L2, 5)
    p = points.astype(np.float32)
    away = cv2.remap(away, p[:, None, 0], p[:, None, 1], cv2.INTER_LINEAR).ravel()
    return away < 3 * view["f"] * PIXEL


def fit(view, outline, shapes, camera_height, direction=None):
    """Layers of a stack that match its outline: a dict of layers, z (heights of their cuts from the
    camera), deviation (median, pixels) and hidden (share of the outline).

    direction: main direction of the room, for a stack of which more than HIDDEN is hidden."""
    layers, height = start_values(shapes, view, outline, camera_height, direction)
    mean, n = np.median(layers, 0), layers.shape[1]
    points, pixel = contour(view["mask"]), view["f"] * PIXEL
    hidden = hidden_points(view, points)
    change = layers - mean
    change = change - np.median(change, 1, keepdims=True)
    change[..., 3:] /= mean[:, 3:]
    each = np.sqrt(LAYER**2 + (change**2).mean(0))
    whole = WHOLE if direction is None else np.r_[WHOLE[:5], math.radians(1)]

    def residuals(v):
        rectangles, z = changed(v, mean, height, camera_height)
        e = inside(projected(rectangles, z, view), points) / pixel
        e = np.where(hidden, np.minimum(e, 0), e)
        e = np.sign(e) * np.sqrt(8 * (np.sqrt(1 + e * e / 4) - 1)) * math.sqrt(100 / len(e))
        sides = np.log(rectangles[:, 3:])
        d = (sides - np.median(sides, 0)) / EQUAL
        d = np.sign(d) * np.sqrt(2 * (np.sqrt(1 + d * d) - 1))
        penalty = (v[6:].reshape(n, 5) / each).ravel() * 2 / math.sqrt(n)
        return np.r_[e, d.ravel(), v[:6] / whole, penalty]

    scale = np.r_[whole, each.ravel()]
    r = least_squares(residuals, np.zeros(6 + 5 * n), x_scale=scale, max_nfev=40, diff_step=1e-4)
    layers, z = changed(r.x, mean, height, camera_height)
    e = inside(projected(layers, z, view), points) / pixel
    e = np.where(hidden, np.minimum(e, 0), e)
    return dict(layers=layers, z=z, deviation=float(np.median(abs(e))), hidden=float(hidden.mean()))


# ------------------------------------------------------------------------------- after the fit
def straightened(stack):
    """Layers that lie more than half of the long side beside the middle one are put back to it:
    a sheet that is seen edge-on does not fix the place of every layer along the line of sight."""
    layers = stack["layers"].copy()
    c, s = math.cos(layers[0, 2]), math.sin(layers[0, 2])
    a, b = np.median(layers[:, 3:], 0)
    axis, long = (np.array([c, s]), a) if a >= b else (np.array([-s, c]), b)
    p = layers[:, :2] @ axis
    out = np.abs(p - np.median(p)) > 0.5 * long
    layers[out, :2] += (np.median(p) - p[out])[:, None] * axis
    return dict(stack, layers=layers)


def scaled(stack, k):
    """Stack scaled by k about the camera, which does not change its outline in the image."""
    layers = stack["layers"].copy()
    layers[:, [0, 1, 3, 4]] *= k
    return dict(stack, layers=layers, z=stack["z"] * k)


def box(stack, camera_height):
    """Upright box around the layers, in the frame of the plan: centre c, direction yaw, sides L
    and W, height h of the top above the floor."""
    q = corners(stack["layers"], stack["z"])[..., :2].reshape(-1, 2) * [1, -1]
    yaw = -float(stack["layers"][0, 2])
    u = np.array([math.cos(yaw), math.sin(yaw)])
    w = np.array([-u[1], u[0]])
    a, b = q @ u, q @ w
    c = u * (a.max() + a.min()) / 2 + w * (b.max() + b.min()) / 2
    h = float(stack["z"][-1] + camera_height)
    return dict(c=c, yaw=yaw, L=float(np.ptp(a)), W=float(np.ptp(b)), h=h)
