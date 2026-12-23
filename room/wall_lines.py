"""Directions of the walls from the straight lines in the image (Section 2.2 of the paper).

Slab edges, beams and formwork joints run along the walls. The line segments of the levelled image
(line segment detector) are rows of an array S: normal of the plane through the camera and the
segment (3 values), length, and the unit vectors to both ends (3 + 3 values).
"""

import math

import numpy as np


def from_image(S, d, HC, H, long=5.0, n=3, same=1.0, pen=0.05):
    """(candidate main directions with a surcharge on their cost, straight wall edges) of one
    image: the directions of all lines, strongest first, and those of the longest wall edges.
    Every direction but the strongest has to lower the cost by pen."""
    W = wall_edges(wall_segments(S, d, HC, H))
    A = [a for a, _ in directions(S, d, HC, H, k=0.0)]
    for phi, _, l, _ in sorted(W, key=lambda q: -q[2])[:n]:
        if l >= long and all(abs((phi - b + 45) % 90 - 45) > same for b in A):
            A.append(phi % 90)
    return tuple((math.radians(a), pen * (i > 0)) for i, a in enumerate(A)), tuple(W)


def directions(S, d, HC, H, k=3.0, tol=0.2, n=3, bw=0.7, low=0.3, apart=4.0):
    """Up to n main directions (deg modulo 90) of the straight lines in the image with their
    height relative to the highest peak. Lines on the lower or upper edge of the walls count 1 +
    k times."""
    E = wall_segments(S, d, HC, H, tol)
    a, w = votes(S)
    a = np.r_[a, E[:, 0] % 90]
    w = np.r_[w, k * E[:, 1]]
    o = []
    if not len(a):
        return o
    g = np.arange(0, 90, 0.1)
    y = (w[None] * np.exp(-0.5 * (((g[:, None] - a[None] + 45) % 90 - 45) / bw) ** 2)).sum(1)
    y0 = y.max()
    for _ in range(n):
        h = y.max() / y0
        if h < low:
            break
        m = g[y.argmax()]
        for _ in range(3):
            z = (a - m + 45) % 90 - 45
            f = np.abs(z) < 1.5
            m = (m + np.average(z[f], weights=w[f] + 1e-12)) % 90
        o.append((float(m), float(h)))
        y = np.where(np.abs((g - m + 45) % 90 - 45) < apart, 0, y)
    return o


def wall_segments(S, d, HC, H, tol=0.2, m=7, frac=0.7, hmin=0.17, zmin=0.10):
    """Segments that lie on the lower or upper edge of the walls, with their position in metres:
    direction (deg modulo 180), weight, offset, both ends (m), 0 for the floor and 1 for the
    ceiling.

    A segment counts when its points, taken on the floor or on the ceiling, lie within `tol` of
    the boundary d."""
    d = np.asarray(d, float)
    n, l, p, q = S[:, :3], S[:, 3], S[:, 4:7], S[:, 7:10]
    h = np.hypot(n[:, 0], n[:, 1])
    k = (h > hmin) & (np.abs(n[:, 2]) > zmin)
    n, l, p, q, h = n[k], l[k], p[k], q[k], h[k]
    t = np.linspace(0, 1, m)[None, :, None]
    r = p[:, None] * (1 - t) + q[:, None] * t
    r /= np.linalg.norm(r, axis=2)[..., None]
    out = []
    i = (
        np.floor((np.arctan2(r[..., 1], r[..., 0]) + math.pi) / (2 * math.pi / 360)).astype(int)
        % 360
    )
    D = d[i]
    hz = np.hypot(r[..., 0], r[..., 1])
    for up, z0 in ((0, -HC), (1, 0.0 if H is None or not np.isfinite(H) else H - HC)):
        if not z0 or (up and z0 < 0.3):
            continue
        with np.errstate(divide="ignore", invalid="ignore"):
            rho = np.where(r[..., 2] * z0 > 0, z0 / r[..., 2] * hz, np.nan)
            ok = np.abs(rho / D - 1) < tol
        g = ok.mean(1) >= frac
        if not g.any():
            continue
        a, b = (x[g] / x[g][:, 2:3] * z0 for x in (p, q))
        u = b[:, :2] - a[:, :2]
        L = np.hypot(*u.T)
        e = L > 1e-3
        a, b, u, L = a[e], b[e], u[e], L[e]
        th = np.degrees(np.arctan2(u[:, 1], u[:, 0])) % 180
        nn = np.c_[-u[:, 1], u[:, 0]] / L[:, None]
        out.append(
            np.c_[
                th,
                (l[g] * h[g] ** 2)[e],
                (nn * a[:, :2]).sum(1),
                a[:, :2],
                b[:, :2],
                np.full(len(L), up),
            ]
        )
    return np.concatenate(out) if out else np.zeros((0, 8))


def wall_edges(E, need=2.0, dphi=1.5, dc=(0.15, 0.05), nmax=10):
    """Straight edges: segments with one direction and one offset. Returns [(direction deg modulo
    180, offset, covered length m, weight)]."""
    out = []
    E = E.copy()
    for _ in range(nmax):
        if not len(E):
            break
        ph, w, c = E[:, 0], E[:, 1], E[:, 2]
        df = (ph[:, None] - ph[None] + 90) % 180 - 90
        fl = np.where(np.abs(ph[:, None] - ph[None]) > 90, -1.0, 1.0)
        dcc = np.abs(c[:, None] - c[None] * fl)
        tol = np.maximum(dc[0], dc[1] * np.abs(c))[:, None]
        M = (np.abs(df) < dphi) & (dcc < tol)
        i = int((M * w[None]).sum(1).argmax())
        k = M[i]
        phi = ph[i] + np.average(((ph[k] - ph[i] + 90) % 180 - 90), weights=w[k])
        u = np.array([math.cos(math.radians(phi)), math.sin(math.radians(phi))])
        n = np.array([-u[1], u[0]])
        P0, P1 = E[k, 3:5], E[k, 5:7]
        mid = (P0 + P1) / 2
        off = float(np.average(mid @ n, weights=w[k]))
        iv = [tuple(sorted((float(a @ u), float(b @ u)))) for a, b in zip(P0, P1)]
        L = covered_length(iv)
        if L >= need:
            out.append(
                (
                    float(phi % 180),
                    off if phi % 180 == phi else -off if abs(phi % 180 - phi) == 180 else off,
                    float(L),
                    float(w[k].sum()),
                )
            )
        E = E[~k]
    return out


def covered_length(iv, gap=0.5):
    """Length covered by intervals, gaps up to gap closed."""
    iv = sorted(iv)
    t = 0.0
    a, b = iv[0]
    for c, d in iv[1:]:
        if c > b + gap:
            t += b - a
            a, b = c, d
        else:
            b = max(b, d)
    return t + b - a


def votes(S, zmin=0.14, hmin=0.17):
    """Direction (deg modulo 90) of every nearly horizontal segment and its weight."""
    h = np.hypot(S[:, 0], S[:, 1])
    k = (np.abs(S[:, 2]) > zmin) & (h > hmin)
    S, h = S[k], h[k]
    return np.degrees(np.arctan2(S[:, 0], -S[:, 1])) % 90.0, S[:, 3] * h**2
