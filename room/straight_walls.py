"""Closed room with straight walls and sharp corners (Eq. 3 of the paper).

P gives for every direction the probability that the room ends in each distance bin. A wall at the
distance r in a direction is expected to leave out or to add the floor area

    e(r) = 1/2 dtheta sum_k p_k |r^2 - r_k^2| .

The room is the closed sequence of walls with the lowest expected area error plus a penalty for
every corner. It is found with the dynamic programme in straight_walls.c, which is compiled with gcc
at the first call. Walls are parallel or perpendicular to the main direction or to one of at most
two further directions. The space that a nearer wall hides is closed at right angles."""

import ctypes
import hashlib
import math
import os
import subprocess
import tempfile

import numpy as np
from shapely.geometry import Point, Polygon
import plan

# Settings of the straight walls. Lengths in m, angles in deg.
SETTINGS = dict(
    # penalty of a corner: lam * visible floor area + lam0 (m2)
    lam=0.002,
    lam0=0.06,
    # candidate walls: quantiles of the end of the room and separate maxima with at least the share
    # pk
    q=(0.25, 0.5, 0.75),
    pk=0.12,
    step=0.1,  # distance between candidate walls
    turn=6.0,  # the main direction is searched within this angle of the first estimate
    dstep=0.1,  # step used to compare the directions of the lines in the image
    lines=0.2,  # a direction from the image may cost this share more than the best one
    # walls that do not run along the main direction
    lobl=2.0,  # shortest oblique run of wall points
    fob=0.25,  # and its share of the size of the room
    ang=25.0,  # wall points within this angle belong to a main direction
    rad=25.0,  # an oblique wall is not seen at a smaller angle than this
    skew=2.5,  # an edge of the image turned by less than this counts as parallel
    ledge=3.0,  # shortest straight edge of the image that gives a wall
    obsup=5.0,  # an oblique wall needs an edge of the image within this angle
    obside=0.2,  # and within this share of its distance
    slant=3.0,  # shortest straight run of the boundary that gives a slanted wall
    frames=2,  # further pairs of wall directions
    fdev=4.0,  # their smallest angle to the main direction
    fstep=0.15,
    graze=0.15,  # a slanted wall is not used where it runs almost along the line of sight
    # joints between two walls
    jump=(0.4, 0.08),  # a smaller step in distance is one corner: m, share of the distance
    thick=0.1,  # thickness of a wall that ends in the room
    sliver=0.6,  # narrower parts and gaps of the outline are left out or closed
    faith=2.0,  # longest part of a chosen wall that the outline may miss
    acute=60.0,  # a sharper corner needs a wall point
    agap=1.0,  # within this distance of its tip
)
LIBRARY = None


def straight_room(P, ax=None, ed=None, **kw):
    """Closed room from the distribution P (360 x 144), or None.

    ax: main directions of the lines in the image with a surcharge on their cost, and ed:
    straight wall edges measured in the image (both from wall_lines.from_image). Returns a dict:
    a and R, angle and rotation of the frame along the walls; poly, outline of the room in this
    frame; W, walls as (normal, offset, kind, first direction, number); cost."""
    p = dict(SETTINGS, **kw)
    X = ExpectedError(P)
    D = X.quant(0.5)
    far = 1.5 * D.max() + 1.0
    Z = plan.UNIT * D[:, None]
    vis = Polygon(Z).buffer(0)
    lam = p["lam"] * vis.area + p["lam0"]
    m = np.ones(plan.DIRECTIONS, bool)
    th, w, _ = local_directions(Z, m)
    if not np.isfinite(th).any():
        return None
    a0 = main_direction(Z, w, th)
    K = [(np.arange(plan.DIRECTIONS), X.quant(q)) for q in p["q"]] + (
        [X.peaks(p["pk"])] if p["pk"] else []
    )
    I = np.concatenate([k[0] for k in K])
    RR = np.concatenate([k[1] for k in K])

    def at(a, step, obl=False):
        Rm = np.array([[math.cos(a), math.sin(a)], [-math.sin(a), math.cos(a)]])
        U = plan.UNIT @ Rm.T
        Q = Z @ Rm.T
        L = candidate_walls(U[I] * RR[:, None], p, step)
        if obl:
            for q, u, l, _ in oblique_walls(
                Q,
                m,
                th,
                w,
                a,
                [],
                [],
                p,
                math.sqrt(max(vis.area, 1.0)),
            ):
                n = np.array([-u[1], u[0]])
                b = float(n @ q)
                n, b = (n, b) if b > 0 else (-n, -b)
                if (
                    ed is None
                    or has_edge(ed, Rm, n, b, p)
                    or any(
                        abs(deviation(math.degrees(math.atan2(n[1], n[0]) + a - v))) < p["obsup"]
                        for v, _ in ax or ()
                    )
                ):
                    L.append((n, b, 2))
            if ed and p["skew"]:
                L += skewed_walls(ed, a, Rm, Q, D, dict(p, step=step))
            SL = slanted_runs(Z, D, a, p)
            L += [(Rm @ n, b, 2.5) for n, b in SL]
            if p["frames"]:
                # walls along further pairs of directions, taken from the lines of the image and
                # from the straight runs of the boundary
                F = []
                for b in [math.atan2(n[1], n[0]) for n, _ in SL] + [b for b, _ in ax or ()]:
                    if (
                        abs(deviation(math.degrees(b - a))) >= p["fdev"]
                        and all(abs(deviation(math.degrees(b - c))) >= p["fdev"] for c in F)
                        and len(F) < p["frames"]
                    ):
                        F.append(b)
                for b in F:
                    Rb = np.array([[math.cos(b), math.sin(b)], [-math.sin(b), math.cos(b)]])
                    Ub = plan.UNIT @ Rb.T
                    L += [
                        (Rm @ (Rb.T @ n), k, 2.2)
                        for n, k, _ in candidate_walls(
                            Ub[I] * RR[:, None], p, p["fstep"] * (step / p["step"])
                        )
                    ]
        z, c = solve(L, U, X, far, lam, p)
        return c, a, Rm, Q, U, L, z

    t = [at(a0 + math.radians(e), 0.4)[:2] for e in np.arange(-p["turn"], p["turn"] + 1e-9, 2.0)]
    a0 = min(t)[1]
    t = [at(a0 + math.radians(e), 0.25)[:2] for e in (-1.0, 0.0, 1.0)]
    c0, a0 = min(t)
    byline = False
    if ax and p["lines"]:
        c1, a1 = min(
            (lambda t: (t[0] * (1 + q), t[1]))(at(float(b), p["dstep"], True)[:2]) for b, q in ax
        )
        if c1 * (1 - p["lines"]) <= c0:
            a0, byline = a1, True
    cost, a, Rm, Q, U, L, z = at(a0, p["step"], True)
    W = settle(L, z, U, X)
    for _ in range(0 if byline else 3):
        e = fine_turn(W, Q, D, m)
        if abs(e) < 2e-4:
            break
        a += e
        Rm = np.array([[math.cos(a), math.sin(a)], [-math.sin(a), math.cos(a)]])
        Q = Z @ Rm.T
        U = plan.UNIT @ Rm.T
        W = settle(L, z, U, X)
    if len(W) < 3:
        return None
    q = outline(W, U, p)
    if q.is_empty or q.area < 0.5:
        return None
    poly = Polygon(q.exterior).simplify(0.02)
    r = dict(a=a, R=Rm, poly=poly, W=W, cost=cost, Q=Q)
    return blunt_corners(r, p)


class ExpectedError:
    """Expected area error of a boundary at the distance r in the direction i, Eq. (3)."""

    def __init__(s, P):
        P = np.maximum(np.asarray(P, float), 0.0)
        P = P / np.maximum(P.sum(1, keepdims=True), 1e-12)
        s.P = P
        u = plan.EDGES**2
        m = 0.5 * (u[1:] + u[:-1])
        s.C = np.concatenate([np.zeros((plan.DIRECTIONS, 1)), np.cumsum(P, 1)], 1)
        s.M = np.concatenate([np.zeros((plan.DIRECTIONS, 1)), np.cumsum(P * m, 1)], 1)
        s.T = s.M[:, -1]

    def quant(s, q):
        x = np.empty(plan.DIRECTIONS)
        for i in range(plan.DIRECTIONS):
            x[i] = np.interp(q, s.C[i] + 1e-12 * np.arange(plan.BINS + 1), np.arange(plan.BINS + 1))
        return plan.NEAREST * np.exp(x * plan.LOG_STEP)

    def cost(s, i, r):
        """I, r broadcast; r finite."""
        x = np.clip(
            (np.log(np.maximum(r, 1e-3)) - math.log(plan.NEAREST)) / plan.LOG_STEP,
            0,
            plan.BINS - 1e-9,
        )
        k = x.astype(int)
        f = (r * r - plan.EDGES[k] ** 2) / (plan.EDGES[k + 1] ** 2 - plan.EDGES[k] ** 2)
        f = np.clip(f, 0, 1)
        u = r * r
        c = s.C[i, k] + f * s.P[i, k]
        um = plan.EDGES[k] ** 2
        m = s.M[i, k] + f * s.P[i, k] * (um + 0.5 * f * (plan.EDGES[k + 1] ** 2 - um))
        return 0.5 * plan.STEP * (u * (2 * c - 1) - 2 * m + s.T[i])

    def peaks(s, t):
        """Distances of the separate maxima of the distribution that hold at least the share t (3
        bins)."""
        Q = s.P
        w = Q + np.pad(Q, ((0, 0), (1, 0)))[:, :-1] + np.pad(Q, ((0, 0), (0, 1)))[:, 1:]
        k = (
            (Q >= np.pad(Q, ((0, 0), (1, 0)))[:, :-1])
            & (Q > np.pad(Q, ((0, 0), (0, 1)))[:, 1:])
            & (w >= t)
        )
        i, j = np.nonzero(k)
        return i, plan.MIDDLES[j]


def candidate_walls(Q, p, step):
    """Offsets of candidate walls along the two main directions from the points Q."""
    L = []
    for o in (0, 1):
        v = Q[:, 1 - o]
        for sg in (1, -1):
            z = sg * v
            z = z[z > 0.1]
            if not len(z):
                continue
            h = np.unique(np.round(z / step).astype(int))
            n = np.array([0.0, sg]) if o == 0 else np.array([sg, 0.0])
            cnt = np.array([(np.abs(z - k * step) < step).sum() for k in h])
            h = h[(cnt >= 2) | (h == h.max())]
            L += [(n, k * step, o) for k in h if k > 0]
    return L


def slanted_runs(Z, D, a, p, tol=(0.05, 0.015), n0=12):
    """Straight runs of the boundary itself that are neither parallel nor at a right angle to the
    main direction a: (normal, offset, 2.5) of walls of at least slant metres.

    The boundary is split at jumps, and in every part the longest run within the tolerance of its
    line is taken, then the longest run beside it."""
    if not p["slant"]:
        return []
    st = np.hypot(*(np.roll(Z, -1, 0) - Z).T)
    lim = np.maximum(0.6, 8 * D * plan.STEP)
    br = np.flatnonzero(st > lim)
    L = []
    if len(br) == 0:
        parts = [np.arange(plan.DIRECTIONS + 1) % plan.DIRECTIONS]
    else:
        parts = [
            np.arange(i + 1, j + 1) % plan.DIRECTIONS
            for i, j in zip(br, np.r_[br[1:], br[0] + plan.DIRECTIONS])
        ]
    T = np.maximum(tol[0], tol[1] * D)

    def fit(k):
        P = Z[k]
        c = P.mean(0)
        u = np.linalg.svd(P - c, full_matrices=False)[2][0]
        n = np.array([-u[1], u[0]])
        return n, float(n @ c)

    def good(k):
        n, b = fit(k)
        return np.mean(np.abs(Z[k] @ n - b) <= T[k]) >= 0.9

    todo = [q for q in parts if len(q) >= n0]
    while todo:
        q = todo.pop()
        best = None
        m = len(q)
        for i in range(0, m - n0 + 1, 3):  # longest straight run that starts at i, in metres
            lo, hi = n0, m - i
            if best is not None and np.hypot(*(Z[q[m - 1]] - Z[q[i]])) <= best[0]:
                continue
            if not good(q[i : i + lo]):
                continue
            while hi - lo > 1:
                h = (lo + hi) // 2
                if good(q[i : i + h]):
                    lo = h
                else:
                    hi = h
            if hi == m - i and good(q[i : i + hi]):
                lo = hi
            l = float(np.hypot(*(Z[q[i + lo - 1]] - Z[q[i]])))
            if best is None or l > best[0]:
                best = (l, i, lo)
        if best is None or best[0] < p["slant"]:
            continue
        l, i, h = best
        n, b = fit(q[i : i + h])
        n, b = (n, b) if b > 0 else (-n, -b)
        dv = abs(deviation(math.degrees(math.atan2(n[1], n[0]) - a)))
        if dv >= p["skew"] and b > 0.1:
            L.append((n, b))
        todo += [x for x in (q[:i], q[i + h :]) if len(x) >= n0]
    return L


def solve(L, U, X, far, lam, p, turns=3):
    """Cheapest closed sequence of the candidate walls L: (wall of every direction, cost)."""
    A = np.array([n for n, _, _ in L])
    c = np.array([b for _, b, _ in L])
    S = len(L)
    inc = U @ A.T
    Um = U + np.roll(U, -1, 0)
    Um /= np.hypot(*Um.T)[:, None]
    inm = Um @ A.T
    lo = np.where(
        np.array([o >= 2 for _, _, o in L]), p["graze"], 0.01
    )  # a wall along the line of sight may be an error of the distance
    with np.errstate(divide="ignore", invalid="ignore"):
        r = np.where(inc > lo, c / inc, np.inf)
        rm = np.where(inm > 0.01, c / inm, np.inf)
    r = np.where(r > far, np.inf, r)
    rm = np.where(rm > 1.5 * far, 1e12, rm)
    ok = np.isfinite(r)
    E = np.where(ok, X.cost(np.arange(plan.DIRECTIONS)[:, None], np.where(ok, r, 1.0)), 1e6)
    en = np.where(np.array([o >= 2 for _, _, o in L]), lam, 0.0)
    B, g = np.unique(np.round(A, 3), axis=0, return_inverse=True)
    g = g.ravel().astype(np.int32)
    q = B @ B.T
    rel = np.where(q > 0.97, 1, np.where(q < -0.97, 0, 2)).astype(np.int32)
    z = np.zeros(plan.DIRECTIONS, np.int32)
    sg = rotation_sense(U)
    C_ = lambda x: np.ascontiguousarray(x, np.float64)
    library().dp(
        plan.DIRECTIONS,
        S,
        turns,
        C_(E),
        C_(rm),
        C_(Um),
        C_(A),
        C_(c),
        sg,
        g,
        np.ascontiguousarray(rel),
        len(B),
        lam,
        0.0,
        p["jump"][0],
        p["jump"][1],
        0.0,
        C_(en),
        z,
    )
    z = z.astype(int)
    cost = float(E[np.arange(plan.DIRECTIONS), z].sum())
    for i in range(plan.DIRECTIONS):
        a, b = z[i], z[(i + 1) % plan.DIRECTIONS]
        if a != b:
            cost += len(joint(A[a], c[a], A[b], c[b], Um[i], sg, p)) * lam + en[b]
    return z, cost


def settle(L, z, U, X):
    """Every wall at the offset with the lowest expected error."""
    W = []
    for l, i, n in runs(z):
        a, c, kd = L[l]
        j = np.arange(i, i + n) % plan.DIRECTIONS
        inc = np.maximum(U[j] @ a, 0.02)
        t = c * np.exp(np.linspace(-0.12, 0.12, 49))
        e = X.cost(j[:, None], np.minimum(t[None, :] / inc[:, None], 60.0)).sum(0)
        W.append((a, float(t[int(e.argmin())]), kd, i, n))
    return W


def corners(W, U, p, sight=()):
    """Vertices of the outline: neighbouring walls are joined , but a transition in sight ends
    along the line of sight, without a wall for the hidden space."""
    Um = U + np.roll(U, -1, 0)
    Um /= np.hypot(*Um.T)[:, None]
    V = []
    sg = rotation_sense(U)
    hid = []
    for k, (na, ca, _, i, n) in enumerate(W):
        nb, cb = W[(k + 1) % len(W)][:2]
        u = Um[(i + n - 1) % plan.DIRECTIONS]
        if na @ u < 1e-3 or nb @ u < 1e-3:
            if abs(na @ nb) < 0.97:
                V.append(np.linalg.solve(np.array([na, nb]), [ca, cb]))
            continue
        J = joint(na, ca, nb, cb, u, sg, p, p["thick"])
        if len(J) > 1:
            hid.append(k)
            J = [ca / (na @ u) * u, cb / (nb @ u) * u] if k in sight else J
        V += J
    return np.array(V), hid


def first_crossing(q, U):
    """Distance of the outline in the directions U, first crossing."""
    E = np.array(q.exterior.coords)
    a, b = E[:-1], E[1:]
    d = b - a
    den = U[:, :1] * d[None, :, 1] - U[:, 1:] * d[None, :, 0]
    with np.errstate(divide="ignore", invalid="ignore"):
        t = (a[None, :, 0] * d[None, :, 1] - a[None, :, 1] * d[None, :, 0]) / den
        s = (a[None, :, 0] * U[:, 1:] - a[None, :, 1] * U[:, :1]) / den
    t = np.where((np.abs(den) > 1e-12) & (s >= -1e-9) & (s <= 1 + 1e-9) & (t > 1e-6), t, np.inf)
    return t.min(1)


def remove_slivers(V, p):
    """Room in which the camera stands: parts and gaps narrower than sliver are left out or
    closed."""
    q = Polygon(V)
    q = q if q.is_valid else q.buffer(0)
    q = (
        max(q.geoms, key=lambda g: (g.covers(Point(0, 0)), g.area))
        if q.geom_type != "Polygon" and not q.is_empty
        else q
    )
    if p["sliver"] and not q.is_empty:
        t = q.buffer(-p["sliver"] / 2, join_style=2, mitre_limit=5.0).buffer(
            p["sliver"] / 2, join_style=2, mitre_limit=5.0
        )
        if t.geom_type != "Polygon" and not t.is_empty:
            t = min(t.geoms, key=lambda g: (round(g.distance(Point(0, 0)), 2), -g.area))
        if not t.is_empty and t.area > 0.5 * q.area:
            q = t
        t = (
            Polygon(q.exterior)
            .buffer(p["sliver"] / 2, join_style=2, mitre_limit=5.0)
            .buffer(-p["sliver"] / 2, join_style=2, mitre_limit=5.0)
        )
        if t.geom_type == "Polygon" and not t.is_empty:
            q = t
    return q


def outline(W, U, p):
    """Outline of the room.

    A wall drawn for the space that a nearer wall hides may lie behind other walls or cut them,
    and the outline then no longer passes through the walls that were chosen for the directions.
    If this concerns more than faith metres of a wall, such a transition is replaced by the line
    of sight, one after another, until the outline follows the chosen walls. Columns are narrower
    and stay out of the outline."""
    r = np.empty(plan.DIRECTIONS)
    for a, c, _, i, n in W:
        j = np.arange(i, i + n) % plan.DIRECTIONS
        r[j] = c / np.maximum(U[j] @ a, 1e-3)

    def lost(q):
        if q.is_empty:
            return 1e9, None
        z = first_crossing(q, U)
        w = np.abs(np.where(np.isfinite(z), z, 0.0) - r) > np.maximum(0.25, 0.05 * r)
        R_ = [
            (l, i, n)
            for l, i, n in runs(w.astype(int))
            if l
            and n * plan.STEP * np.median(r[np.arange(i, i + n) % plan.DIRECTIONS]) >= p["faith"]
        ]
        return sum(
            n * plan.STEP * float(np.median(r[np.arange(i, i + n) % plan.DIRECTIONS]))
            for _, i, n in R_
        ), (R_[0][1] if R_ else None)

    V, hid = corners(W, U, p)
    q = remove_slivers(V, p)
    if not p["faith"] or not hid:
        return q
    (best, at), S = lost(q), []
    while best > 0 and len(S) < len(hid):
        T = [
            (lost(remove_slivers(corners(W, U, p, S + [k])[0], p))[0], k) for k in hid if k not in S
        ]
        b, k = min(T)
        if b >= best - 1e-6 and at is not None:
            end = {k_: (W[k_][3] + W[k_][4]) % plan.DIRECTIONS for k_ in hid if k_ not in S}
            k = min(
                end,
                key=lambda k_: min(
                    (end[k_] - at) % plan.DIRECTIONS, (at - end[k_]) % plan.DIRECTIONS
                ),
            )  # no single change helps: the transition nearest to the first lost wall
        S.append(k)
        q = remove_slivers(corners(W, U, p, S)[0], p)
        best, at = lost(q)
    return q


def library():
    """Dynamic programme straight_walls.c, compiled once into the temporary folder."""
    global LIBRARY
    if LIBRARY is None:
        source = os.path.join(os.path.dirname(os.path.abspath(__file__)), "straight_walls.c")
        with open(source, "rb") as f:
            key = hashlib.md5(f.read()).hexdigest()[:10]
        target = os.path.join(tempfile.gettempdir(), f"straight_walls_{key}.so")
        if not os.path.exists(target):
            part = f"{target}.{os.getpid()}"
            flags = ["-O3", "-ffast-math", "-fno-finite-math-only", "-shared", "-fPIC"]
            subprocess.run(["gcc", *flags, source, "-o", part, "-lm"], check=True)
            os.replace(part, target)
        LIBRARY = ctypes.CDLL(target)
        real, whole = ctypes.c_double, ctypes.c_int
        reals, wholes = np.ctypeslib.ndpointer(np.float64), np.ctypeslib.ndpointer(np.int32)
        LIBRARY.dp.argtypes = (
            [whole, whole, whole]
            + [reals] * 5
            + [real, wholes, wholes, whole, real, real, real, real, real, reals, wholes]
        )
        LIBRARY.dp.restype = None
    return LIBRARY


def deviation(x):
    """Angle (deg) to the nearest multiple of 90 deg."""
    return (x + 45) % 90 - 45


def main_direction(Z, w, th):
    """Main direction of the walls from the directions of the wall points."""
    k = np.isfinite(th) & (w > 0)
    a0 = 0.25 * math.atan2((w[k] * np.sin(4 * th[k])).sum(), (w[k] * np.cos(4 * th[k])).sum())
    return sharpen(Z[k], w[k], th[k], a0)


def runs(z):
    """Runs of the same wall around the camera: (wall, first direction, number of directions)."""
    b = [i for i in range(plan.DIRECTIONS) if z[i] != z[i - 1]]
    if not b:
        return [(int(z[0]), 0, plan.DIRECTIONS)]
    return [
        (int(z[i]), i, ((b[(k + 1) % len(b)] - i - 1) % plan.DIRECTIONS) + 1)
        for k, i in enumerate(b)
    ]


def rotation_sense(U):
    """Sense in which the directions turn (+1 or -1)."""
    return float(
        np.sign(np.median(U[:, 0] * np.roll(U[:, 1], -1) - U[:, 1] * np.roll(U[:, 0], -1)))
    )


def joint(na, ca, nb, cb, u, sg, p, thick=0.0):
    """Corners between two walls that follow each other on the ray u. The nearer wall ends at the
    ray; the unseen space behind it is closed at right angles."""
    cr = lambda q: sg * (u[0] * q[1] - u[1] * q[0])
    ra, rb = ca / (na @ u), cb / (nb @ u)
    par = na @ nb > 0.97
    X = None if par else np.linalg.solve(np.array([na, nb]), [ca, cb])
    if not par and abs(ra - rb) < max(p["jump"][0], p["jump"][1] * min(ra, rb)):
        return [X]
    first = ra <= rb
    n, r, R = (na, ra, rb) if first else (nb, rb, ra)
    A, F = r * u, R * u
    side = -1 if first else 1  # side of the directions that see the nearer wall
    if par:
        if cr(n) * side > 0:
            V = [A, A + n * (n @ (F - A))]
        else:
            V = (
                [A, F - n * (n @ (F - A)), F]
                if not thick
                else [A, A + thick * n, F - n * (n @ (F - A)) + thick * n, F]
            )
    elif cr(X) * side > 0:
        V = [A, X] if not thick else [A, A + thick * n, X + thick * n]
    else:
        V = [A, A + n * (n @ (F - A)), F]
    return V if first else V[::-1]


def skewed_walls(ed, a, R, Q, D, p):
    """Candidate walls along the edges measured in the image (direction, offset, length) that are
    not parallel to the main directions: at the measured offset and at the offsets of the wall
    points near it."""
    L = []
    for phi, c, l, _ in ed:
        dv = abs((phi - math.degrees(a) + 45) % 90 - 45)
        if dv < p["skew"] or l < p["ledge"]:
            continue
        t = math.radians(phi)
        n = R @ np.array([-math.sin(t), math.cos(t)])
        n, c = (n, c) if c > 0 else (-n, -c)
        if c < 0.1:
            continue
        z = Q @ n
        w = np.maximum(0.5, 0.15 * c)
        h = np.unique(np.round(z[np.abs(z - c) < w] / p["step"]).astype(int))
        L += [(n, c, 2.5)] + [(n, k * p["step"], 2.5) for k in h if k > 0]
    return L


def has_edge(ed, R, n, b, p):
    """An oblique run of wall points (normal n, offset b) has a straight edge in the image:
    direction within obsup degrees, offset within the share obside."""
    for phi, c, l, _ in ed:
        t = math.radians(phi)
        e = R @ np.array([-math.sin(t), math.cos(t)])
        e, c = (e, c) if c > 0 else (-e, -c)
        if e @ n > math.cos(math.radians(p["obsup"])) and abs(c - b) < max(0.5, p["obside"] * b):
            return True
    return False


def fine_turn(W, Q, D, g, tol=(0.15, 0.03)):
    """Angle (rad) by which the frame has to be turned so that the points of all walls lie
    parallel to them."""
    A = B = 0.0
    for n, c, k, i, m in W:
        if k >= 2:
            continue
        j = np.arange(i, i + m) % plan.DIRECTIONS
        j = j[g[j]]
        v = Q[j] @ n - c
        s = Q[j] @ np.array([-n[1], n[0]])
        q = np.abs(v) < np.maximum(tol[0], tol[1] * D[j])
        if q.sum() < 4:
            continue
        w = np.minimum(D[j][q] * plan.STEP, 0.5)
        s, v = s[q] - np.average(s[q], weights=w), v[q] - np.average(v[q], weights=w)
        A += (w * s * v).sum()
        B += (w * s * s).sum()
    return float(np.clip(-A / B, -0.03, 0.03)) if B > 0.5 else 0.0


def blunt_corners(r, p):
    """A corner sharper than acute degrees is kept only where one of its two walls is seen up to
    agap m from it. Otherwise no wall is known at its tip, and the room is closed there at a
    right angle to the wall that follows a main direction, at the last wall point of the two
    walls."""
    V = r["poly"]
    q_ = np.asarray(r["Q"])
    rr = np.hypot(*q_.T) if len(q_) else np.zeros(0)
    for _ in range(4):
        E = np.array(V.exterior.coords)[:-1]
        n = len(E)
        sg = np.sign(np.sum(E[:, 0] * np.roll(E[:, 1], -1) - E[:, 1] * np.roll(E[:, 0], -1)))
        new = None
        for i in range(n):
            c = E[i]
            u, v = E[i - 1] - c, E[(i + 1) % n] - c
            lu, lv = np.hypot(*u), np.hypot(*v)
            if min(lu, lv) < 1e-6:
                continue
            u, v = u / lu, v / lv
            if u @ v <= math.cos(math.radians(p["acute"])) or sg * (u[1] * v[0] - u[0] * v[1]) <= 0:
                continue

            def last(w, l):
                if not len(q_):
                    return l
                t = (q_ - c) @ w
                z = np.abs((q_ - c) @ np.array([-w[1], w[0]]))
                k = (z < np.maximum(0.25, 0.05 * rr)) & (t >= 0) & (t <= l)
                return float(t[k].min()) if k.any() else l

            s, t = last(u, lu), last(v, lv)
            if min(s, t) <= p["agap"]:
                continue
            w, l, sw, o, m, so = (
                (u, lu, s, v, lv, t) if min(abs(u)) <= min(abs(v)) else (v, lv, t, u, lu, s)
            )
            f = float(o @ w)
            h = min(sw, so * f, l, m * f)
            D = V.difference(Polygon([c - 1e-3 * (w + o), c + h * w, c + h / f * o]).buffer(1e-4))
            D = max(D.geoms, key=lambda g: g.area) if D.geom_type != "Polygon" else D
            if D.covers(Point(0, 0)) and D.area > 0.5 * V.area:
                new = Polygon(D.exterior).simplify(0.02)
                break
        if new is None:
            break
        V = new
    r["poly"] = V
    return r


def local_directions(P, ok, win=3, jump=0.6):
    """Direction (rad, mod pi) and represented length of every wall point from its neighbours
    without a jump in between."""
    n = len(P)
    th = np.full(n, np.nan)
    w = np.zeros(n)
    st = np.hypot(*(np.roll(P, -1, 0) - P).T)
    r = np.hypot(*P.T)
    lim = np.maximum(jump, 8 * r * 2 * math.pi / n)
    cont = ok & np.roll(ok, -1) & (st < lim)  # cont[i]: i and i+1 belong to one surface
    for i in np.flatnonzero(ok):
        k = [i]
        for e in (1, -1):
            for q in range(1, win + 1):
                a = (i + e * (q - 1)) % n if e == 1 else (i - q) % n
                if not cont[a]:
                    break
                k.append((i + e * q) % n)
        if len(k) < 3:
            continue
        Q = P[k]
        c = Q - Q.mean(0)
        u = np.linalg.svd(c, full_matrices=False)[2][0]
        th[i] = math.atan2(u[1], u[0]) % math.pi
        w[i] = 0.5 * ((st[i] if cont[i] else 0) + (st[i - 1] if cont[i - 1] else 0))
    return th, w, cont


def sharpen(P, w, th, a0, span=8.0, step=0.25, bw=0.12):
    """Rotation near a0 (deg range span) at which the offsets of the walls are most concentrated."""
    best = (-1, a0)
    r = np.hypot(*P.T)
    w = w / np.maximum(r, 1.0)
    for e in np.arange(-span, span + 1e-9, step):
        a = a0 + math.radians(e)
        t = (th - a + math.pi / 4) % (math.pi / 2) - math.pi / 4
        ax = np.round((th - a - t) / (math.pi / 2)).astype(int) % 2
        x = P @ [math.cos(a), math.sin(a)]
        y = P @ [-math.sin(a), math.cos(a)]
        v = np.where(ax == 0, y, x)
        f = w * (abs(t) < math.radians(25))
        g = 0.0
        for o in (0, 1):
            q = ax == o
            if q.any():
                z = v[q]
                g += (
                    f[q][:, None]
                    * f[q][None]
                    * np.maximum(0, 1 - ((z[:, None] - z[None]) / bw) ** 2)
                ).sum()
        if g > best[0]:
            best = (g, a)
    return best[1]


def oblique_walls(Q, m, th, w, a0, X, Y, p, size):
    """Walls that are not parallel to the main directions: (point, direction, length, 'm') with
    at least lobl metres and a quarter of the size of the room."""
    r = np.hypot(*Q.T)
    left = m & np.isfinite(th)
    tol = np.maximum(0.3, 0.05 * r)
    t = (th - a0 + math.pi / 4) % (math.pi / 2) - math.pi / 4
    ax = np.round((th - a0 - t) / (math.pi / 2))
    ax = np.where(np.isfinite(ax), ax, 0).astype(int) % 2
    for o, q, L in ((1, Q[:, 0], X), (0, Q[:, 1], Y)):
        for c, _, _ in L:
            left &= ~((ax == o) & (abs(t) < math.radians(p["ang"])) & (abs(q - c) < tol))
    out = []
    need = max(p["lobl"], p["fob"] * size)
    for _ in range(4):
        if w[left].sum() < need:
            break
        best = (0.0, None)
        i = np.flatnonzero(left)
        P, W, T = Q[i], w[i], th[i] - a0
        for e in np.arange(-90, 90, 3.0):
            b = math.radians(e)
            f = abs((T - b + math.pi / 2) % math.pi - math.pi / 2) < math.radians(20)
            if abs((e + 45) % 90 - 45) < p["ang"] - 8 or not f.any():
                continue
            v = P @ [-math.sin(b), math.cos(b)]
            h = np.where(f, W, 0.0)
            S = (h[None] * (abs(v[:, None] - v[None]) < np.maximum(0.2, 0.03 * r[i])[None])).sum(1)
            k = S.argmax()
            if S[k] > best[0]:
                best = (float(S[k]), (b, v[k]))
        if best[1] is None or best[0] < need:
            break
        b, v0 = best[1]
        for _ in range(4):  # fit of the line
            v = P @ [-math.sin(b), math.cos(b)]
            f = (abs(v - v0) < np.maximum(0.25, 0.04 * r[i])) & (
                abs((T - b + math.pi / 2) % math.pi - math.pi / 2) < math.radians(25)
            )
            if W[f].sum() < need:
                break
            c = np.average(P[f], axis=0, weights=W[f] + 1e-9)
            u = np.linalg.svd((P[f] - c) * np.sqrt(W[f] + 1e-9)[:, None], full_matrices=False)[2][0]
            b = math.atan2(u[1], u[0])
            v0 = float(c @ [-math.sin(b), math.cos(b)])
        else:
            z = c / (np.hypot(*c) + 1e-9)
            left[i[f]] = False
            if abs(z[0] * u[1] - z[1] * u[0]) > math.sin(math.radians(p["rad"])):
                out.append((c, u, float(W[f].sum()), "m"))
            continue
        break
    return out


def to_world(r, xy):
    """Points from the frame of the room to the frame of the camera."""
    return np.asarray(xy) @ r["R"]
