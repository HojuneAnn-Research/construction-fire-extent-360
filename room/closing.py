"""End of the room in every direction (Section 2.2 of the paper, two rules).

A construction floor has few doors, so the end of a room has to be defined. The two distances of
the network are W, at which the visible floor ends, and T, of the first wall or beam at the upper
level. The same rules are applied to the image and to the laser scan:

    1. An opening up to 4 m wide ends the room if a part of the wall hangs above it.
       It is looked for direction by direction (`find_openings`) and as a straight line between
       two points of the boundary (`close_gates`).
    2. A passage narrower than 2 m ends the room in any case (`cut_narrow_passages`).
"""

import math

import numpy as np
from shapely.geometry import Point, Polygon
import plan

WIDEST_OPENING = 4.0
NARROWEST_PASSAGE = 2.0
TABLE_STEP = 0.05
TABLE_BINS = 500
TABLE_DISTANCE = (np.arange(TABLE_BINS) + 0.5) * TABLE_STEP
WIDEST_GATE = 4.0
DROP = 0.2


def median_distance(p):
    """Distance at which half of the probability lies in front, for every direction."""
    c = np.concatenate(
        [
            np.zeros((plan.DIRECTIONS, 1)),
            np.cumsum(p / np.maximum(p.sum(1, keepdims=True), 1e-12), 1),
        ],
        1,
    )
    x = np.array(
        [
            np.interp(0.5, c[i] + 1e-9 * np.arange(plan.BINS + 1), np.arange(plan.BINS + 1))
            for i in range(plan.DIRECTIONS)
        ]
    )
    return plan.NEAREST * np.exp(x * plan.LOG_STEP)


def two_distances(P):
    return median_distance(P[1]), median_distance(P[2])


def close_openings(
    W,
    T,
    P=None,
    eps=0.07,
    off=0.03,
    wmax=WIDEST_OPENING,
    wmin=NARROWEST_PASSAGE,
    runmax=170,
    tol=(0.25, 0.10),
    share=0.5,
    pen=1.0,
    gates=True,
    ends=0,
):
    """(boundary, 1 where the wall above an opening ends the room / 2 where a narrow passage is
    cut, openings)."""
    W = np.asarray(W, float)
    T = np.asarray(T, float)
    W = np.where(np.isfinite(W), W, T)
    m = np.where(np.isfinite(T) & (T < W * (1 - eps) - off), T, np.nan)
    ok = np.isfinite(m)
    sol = np.isfinite(W) & ~ok
    op = [
        o
        for o in find_openings(W, m, ok, wmax)
        if o[1] <= runmax and (not ends or meets_wall(W, m, o) >= ends)
    ]
    d, _ = close_along_line(W.copy(), sol, m, ok, op)
    D, _ = without_columns(fill_gaps(d, np.isfinite(d)))
    how = np.zeros(plan.DIRECTIONS, int)
    if gates:
        z, o2 = close_gates(
            D, wall_table(T if P is None else P[2], tol), wmax=wmax, share=share, pen=pen
        )
        d = np.where(z < D - 1e-6, z, d)
        op = op + [x[:3] for x in o2]
    how[np.isfinite(d) & (d < W - 1e-6)] = 1
    if wmin:
        y = cut_narrow_passages(d, np.isfinite(d), wmin)[0]
        cut = np.isfinite(y) & (~np.isfinite(d) | (y < d - 0.05))
        d = np.where(cut, y, d)
        how[cut] = 2
    return d, how, op


def end_distribution(P, d, how, s=0.05):
    """Distribution of the end of the closed room: T in the closed openings, W elsewhere, and a
    narrow peak at the cut line in the narrow passages."""
    Q = np.array(P[1], float)
    Q /= np.maximum(Q.sum(1, keepdims=True), 1e-12)
    u = np.log(plan.MIDDLES)[None] - np.log(np.maximum(d, 0.3))[:, None]
    g = np.exp(-0.5 * (u / s) ** 2)
    g /= g.sum(1, keepdims=True)
    T = np.array(P[2], float)
    near = np.exp(-0.5 * (u / 0.25) ** 2)
    T = T * near
    T /= np.maximum(T.sum(1, keepdims=True), 1e-12)
    Q[how == 1] = np.where(
        np.isfinite(T[how == 1]) & (T[how == 1].sum(1, keepdims=True) > 0.5),
        T[how == 1],
        g[how == 1],
    )
    Q[how == 2] = g[how == 2]
    return Q


def wall_table(T, tol=(0.25, 0.10)):
    """1 where the wall above the opening is found at the distance r. T: distance (laser) or
    distribution (image)."""
    t = np.maximum(tol[0], tol[1] * TABLE_DISTANCE)
    if np.ndim(T) == 1:
        h = np.abs(TABLE_DISTANCE[None] - np.where(np.isfinite(T), T, 1e9)[:, None]) <= t
    else:
        c = np.concatenate(
            [
                np.zeros((plan.DIRECTIONS, 1)),
                np.cumsum(T / np.maximum(T.sum(1, keepdims=True), 1e-12), 1),
            ],
            1,
        )
        f = lambda r: np.clip(
            (np.log(np.maximum(r, 1e-3)) - math.log(plan.NEAREST)) / plan.LOG_STEP, 0, plan.BINS
        )
        a, b = f(TABLE_DISTANCE - t), f(TABLE_DISTANCE + t)
        g = np.arange(plan.BINS + 1)
        h = (
            np.array(
                [np.interp(b, g, c[i]) - np.interp(a, g, c[i]) for i in range(plan.DIRECTIONS)]
            )
            >= 0.5
        )
    return h.astype(float), np.ones((plan.DIRECTIONS, TABLE_BINS), bool)


def meets_wall(W, T, o, tol=(0.2, 0.25), look=3):
    """Number of ends (0 to 2) at which the wall above the opening meets a wall beside the
    opening."""
    a, m = o[:2]
    k = (a + np.arange(m)) % plan.DIRECTIONS
    g = np.flatnonzero(np.isfinite(T[k]))
    r0, r1 = T[k[g[0]]], T[k[g[-1]]]
    at = lambda i, r: any(
        np.isfinite(W[j % plan.DIRECTIONS])
        and abs(W[j % plan.DIRECTIONS] - r) < tol[1] * r + tol[0]
        for j in i
    )
    return int(at([a - q for q in range(1, look + 1)], r0)) + int(
        at([a + m - 1 + q for q in range(1, look + 1)], r1)
    )


def find_openings(
    d, top, beyond, wmax=4.0, gap=3, jump=(0.5, 0.12), least=2, drop=None, deep=DROP, dq=0.5
):
    """Runs of neighbouring directions in which floor is seen beyond the line where a wall hangs
    from the ceiling (top: its distance, beyond: True where floor is seen farther away): [(first
    direction, number, width)] of the runs at most wmax wide. The line may be interrupted over
    `gap` directions. drop: share of the ceiling height by which the wall hangs down; the median
    of a run is at least `deep`, so that a beam does not end the room."""
    ok = np.isfinite(top) & beyond
    out = []
    if not ok.any() or ok.all():
        return out
    P = plan.UNIT * np.where(np.isfinite(top), top, 0.0)[:, None]
    st = int(np.flatnonzero(~ok)[0])
    i = 0
    while i < plan.DIRECTIONS:
        if not ok[(st + i) % plan.DIRECTIONS]:
            i += 1
            continue
        j = i
        z = i + 1
        while z < plan.DIRECTIONS and z - j <= gap + 1:
            a, b = (st + j) % plan.DIRECTIONS, (st + z) % plan.DIRECTIONS
            if ok[b]:
                if abs(top[b] - top[a]) > jump[0] + jump[1] * top[a] * (z - j):
                    break
                j = z
            z += 1
        a, b = (st + i) % plan.DIRECTIONS, (st + j) % plan.DIRECTIONS
        w = (
            float(np.hypot(*(P[b] - P[a])))
            + 0.5 * (top[a] + top[b]) * 2 * math.pi / plan.DIRECTIONS
        )
        if (
            j - i + 1 >= least
            and w <= wmax
            and (
                drop is None
                or np.nanquantile(
                    drop[
                        [
                            (st + q) % plan.DIRECTIONS
                            for q in range(i, j + 1)
                            if ok[(st + q) % plan.DIRECTIONS]
                        ]
                    ],
                    dq,
                )
                >= deep
            )
        ):
            out.append((a, j - i + 1, w))
        i = j + 1
    return out


def close_along_line(d, solid, top, ok, R):
    """The room ends at the line of the wall over the openings R: straight between the walls on
    both sides where both are seen and fit the line, else along the line itself."""
    d, solid = d.copy(), solid.copy()
    P = plan.UNIT * np.where(np.isfinite(d), d, 0.0)[:, None]
    s0 = solid.copy()
    d0 = d.copy()
    for a, m, _ in R:
        k = (a + np.arange(m)) % plan.DIRECTIONS
        v = np.where(ok[k], top[k], np.nan)
        g = np.isfinite(v)
        r = np.interp(np.arange(m), np.flatnonzero(g), v[g])
        A = next(
            (
                (a - q) % plan.DIRECTIONS
                for q in (1, 2, 3)
                if s0[(a - q) % plan.DIRECTIONS]
                and abs(d0[(a - q) % plan.DIRECTIONS] - r[0]) < 0.25 * r[0] + 0.2
            ),
            None,
        )
        B = next(
            (
                (a + m - 1 + q) % plan.DIRECTIONS
                for q in (1, 2, 3)
                if s0[(a + m - 1 + q) % plan.DIRECTIONS]
                and abs(d0[(a + m - 1 + q) % plan.DIRECTIONS] - r[-1]) < 0.25 * r[-1] + 0.2
            ),
            None,
        )
        if A is not None and B is not None:
            c = chord(P[A], P[B], plan.UNIT[k])
            if np.isfinite(c).all() and np.median(np.abs(c / r - 1)) < 0.25:
                r = c
        d[k] = r
        solid[k] = False
    return d, solid


def chord(A, B, U):
    """Distance of the straight line from A to B in the directions U."""
    e = B - A
    den = U[:, 0] * e[1] - U[:, 1] * e[0]
    with np.errstate(divide="ignore", invalid="ignore"):
        r = (A[0] * e[1] - A[1] * e[0]) / den
    return np.where(r > 0, r, np.nan)


def best_gate(
    D,
    T,
    wmax=WIDEST_GATE,
    extra=2.0,
    wmin=0.4,
    deep=(0.7, 0.3),
    back=(0.1, 0.03),
    miss=0.05,
    share=0.75,
    know=0.5,
    span=170,
    least=3,
    pen=2.0,
    cut=0.5,
    full=0.55,
):
    """The gate with the most votes: (votes, width of the opening, first direction between the
    ends, number of directions, distances)."""
    P = plan.UNIT * D[:, None]
    hang, known = T
    I = np.arange(plan.DIRECTIONS)
    top = None
    for m in range(least + 1, span):
        J = (I + m) % plan.DIRECTIONS
        e = P[J] - P
        w = np.hypot(*e.T)
        g = np.flatnonzero((w <= wmax + extra) & (w >= wmin))
        if not len(g) or (top and m - 1 <= top[0]):
            continue
        k = (g[:, None] + np.arange(1, m)) % plan.DIRECTIONS
        U = plan.UNIT[k]
        den = U[..., 0] * e[g, 1][:, None] - U[..., 1] * e[g, 0][:, None]
        cr = P[g, 0] * e[g, 1] - P[g, 1] * e[g, 0]
        with np.errstate(divide="ignore", invalid="ignore"):
            r = cr[:, None] / den
        ok = np.isfinite(r) & (r > 0.05)
        x = np.where(ok, r, 99.0)
        d = D[k] - x
        dp = d > np.maximum(deep[0], deep[1] * x)
        h_ = np.abs(cr) / w[g]
        op = (
            (dp * x**2).sum(1) * plan.STEP / np.maximum(h_, 0.05)
        )  # width of the opening: part of the line with the boundary clearly behind it
        good = (
            ok.all(1)
            & (dp.mean(1) >= full)
            & ((d > -back[0] - back[1] * x).mean(1) >= 1 - miss)
            & (dp.sum(1) >= least)
            & (op <= wmax)
            & (op >= wmin)
        )
        if not good.any():
            continue
        g, k, x, dp, op = g[good], k[good], x[good], dp[good], op[good]
        b = np.minimum((x / TABLE_STEP).astype(int), TABLE_BINS - 1)
        h, kn = hang[k, b], known[k, b] & dp
        n = kn.sum(1)
        y = (h * kn).sum(1)
        z = ((h > 0) & kn).sum(1)
        v = y - pen * (n - z) - cut * np.where(dp, 0.0, np.maximum(d[good], 0.0)).sum(1)
        q = (n >= np.maximum(least, know * dp.sum(1))) & (z >= share * np.maximum(n, 1))
        v = np.where(q, v, -99.0)
        a = int(v.argmax())
        if v[a] > 0 and (top is None or v[a] > top[0]):
            top = (float(v[a]), float(op[a]), int(k[a, 0]), m - 1, x[a].copy())
    return top


def close_gates(D, T, most=12, **kw):
    """Closes the gates one after the other: (D, [(first direction, number, width, votes)])."""
    D = np.array(D, float)
    out = []
    for _ in range(most):
        t = best_gate(D, T, **kw)
        if t is None:
            break
        v, w, a, m, r = t
        k = (a + np.arange(m)) % plan.DIRECTIONS
        z = D[k] > r
        D[k[z]] = r[z]
        out.append((a, m, w, v))
    return D, out


def cut_narrow_passages(d, meas, w, own=0.65, strong=None):
    """What is seen through a passage narrower than w is left out: the visible floor is shrunk by w
    / 2, the part at the camera is kept and grown again with sharp corners.

    If the camera itself stands in a narrow space (corridor), w is at most the share `own` of the
    width of this space. strong: directions that count for the shape of the visible floor; the
    others are bridged by straight lines. Returns (boundary, measured directions, visible floor)."""
    from shapely.ops import unary_union

    ok = np.isfinite(d)
    if ok.sum() < 8:
        return np.asarray(d, float), meas & ok, None
    k = ok if strong is None or (ok & strong).sum() < 60 else ok & strong
    D, C = without_columns(fill_gaps(np.where(k, np.asarray(d, float), np.nan), k))
    V = Polygon(plan.UNIT * D[:, None]).buffer(0)
    V = V if V.geom_type == "Polygon" else max(V.geoms, key=lambda q: q.area)
    o = Point(0, 0)
    big = lambda g: g if g.geom_type == "Polygon" else max(g.geoms, key=lambda q: q.area)

    def core(x):
        """Part of the floor shrunk by x / 2 that lies at the camera, None if there is none."""
        E = V.buffer(-x / 2, join_style=1)
        g = [q for q in ([E] if E.geom_type == "Polygon" else list(E.geoms)) if q.area > 1e-4]
        if not g:
            return None
        q = min(g, key=lambda q: (round(q.distance(o), 2), -q.area))
        return q if q.distance(o) <= 0.75 * x else None

    lo, hi = 0.1, w / own  # width of the space in which the camera stands
    if core(hi) is None:
        for _ in range(6):
            m = (lo + hi) / 2
            if core(m) is None:
                hi = m
            else:
                lo = m
        x = min(w, own * lo)
    else:
        x = w
    e = core(x)
    if e is None:
        return np.where(ok, d, D), meas & ok, V
    R = big(e.buffer(x / 2 + 0.02, join_style=2, mitre_limit=2.5).intersection(V))
    if not R.covers(o):
        R = big(unary_union([R, o.buffer(0.3)]))
    R = Polygon(R.exterior)
    z = distance_to_outline(R) if R.covers(o) else D
    z = np.where(np.isfinite(z), z, D)
    cutoff = z < np.where(ok, np.asarray(d, float), D) - 0.05
    return np.where(cutoff, z, np.where(ok, d, D)), (meas & ok) | cutoff, R


def distance_to_outline(poly, far=200.0):
    """Distance from the camera to the first crossing of the boundary of a polygon that holds the
    camera."""
    E = np.array(poly.exterior.coords)
    A, B = E[:-1], E[1:]
    e = B - A
    out = np.full(plan.DIRECTIONS, np.nan)
    for i, u in enumerate(plan.UNIT):
        den = u[0] * e[:, 1] - u[1] * e[:, 0]
        with np.errstate(divide="ignore", invalid="ignore"):
            t = (A[:, 0] * e[:, 1] - A[:, 1] * e[:, 0]) / den
            s = (A[:, 0] * u[1] - A[:, 1] * u[0]) / den
        q = t[(t > 1e-6) & (s >= -1e-9) & (s <= 1 + 1e-9) & np.isfinite(t)]
        out[i] = q.min() if len(q) else np.nan
    return out


def fill_gaps(d, ok):
    """Distances in the directions without a value: straight line between the neighbours with a
    value (as seen from the camera)."""
    n = len(d)
    out = np.where(ok, d, np.nan)
    i = np.flatnonzero(ok)
    if len(i) < 3:
        return out
    for a, b in zip(i, np.r_[i[1:], i[0] + n]):
        m = b - a
        if m == 1:
            continue
        da, db, w = float(d[a % n]), float(d[b % n]), m * 2 * math.pi / n
        for k in range(1, m):
            t = k * 2 * math.pi / n
            out[(a + k) % n] = (
                da * db * math.sin(w) / (da * math.sin(t) + db * math.sin(w - t))
                if w < math.pi * 0.95
                else da + (db - da) * k / m
            )
    return out


def without_columns(d, width=1.5, step=0.5):
    """Narrow parts of the boundary (up to 1.5 m wide) that stand at least 0.5 m in front of the
    wall on both sides are columns: they stand in the room and do not end it. Returns the
    boundary without them and the columns (azimuth index of the middle, distance, width)."""
    d = d.copy()
    n = len(d)
    dt = 2 * math.pi / n
    C = []
    for _ in range(3):
        hit = False
        i = 0
        while i < n:
            if d[i - 1] - d[i] > step:
                for m in range(1, 46):
                    j = (i + m) % n
                    w = m * dt * float(np.median(d[[(i + k) % n for k in range(m)]]))
                    if w > width:
                        break
                    if d[j] - d[(j - 1) % n] > step:
                        k = [(i + q) % n for q in range(m)]
                        q = fill_gaps(d, ~np.isin(np.arange(n), k))[k]
                        if (q - d[k] > step * 0.6).all():
                            C.append((k[m // 2], float(np.median(d[k])), w))
                            d[k] = q
                            hit = True
                        break
            i += 1
        if not hit:
            break
    return d, C
