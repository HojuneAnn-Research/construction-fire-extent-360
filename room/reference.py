"""End of the room in a laser scan or on a synthetic floor (Sections 2.2 and 3.1 of the paper).

The rules are those of closing.py, so that the image and the scan are treated alike. The points are
given as a dict of cells with the arrays

    k  direction of the plan, 0 to 359
    r  distance from the camera, m
    z  height above the floor, m
    c  class, see surfaces.py
    n  number of points in the cell

and the value `ceiling` (height of the ceiling, m).

    laser_room    closed room of a laser scan, against which the image is evaluated
    closed_room   closed room of a synthetic floor, the target of the first output of the network
    end_of_floor  distance at which the visible floor ends, the target of the second output
"""

import numpy as np

import closing
import plan
import surfaces as S

N = plan.DIRECTIONS
# surfaces that end the floor, and that hang down from the ceiling
SOLID = (S.WALL, S.DRYWALL, S.PARAPET, S.LIFT)
GLAZED = (S.WINDOW, S.PANEL)
END = SOLID + GLAZED + (S.COLUMN,)
UPPER_WALL = SOLID + GLAZED + (S.BEAM, S.FRAME)
HANGING = (S.WALL, S.DRYWALL, S.BEAM, S.WINDOW, S.PANEL)
LEVEL, HIGHEST = 0.85, 4.5  # upper level: share of the ceiling height, highest value (m)
UPSTAND = 0.5  # m, largest distance between the foot of a window front and its glass


def quantile(r, n, q):
    """Quantile of the distances r with the weights n."""
    o = np.argsort(r)
    c = np.cumsum(n[o])
    return float(r[o][np.searchsorted(c, q * c[-1])])


def directions(points):
    """The cells of every direction: distance, height, class, number of points."""
    o = np.argsort(points["k"], kind="stable")
    cut = np.searchsorted(points["k"][o], np.arange(N + 1))
    r, z, c, n = (points[x][o] for x in "rzcn")
    for b in range(N):
        a = slice(cut[b], cut[b + 1])
        yield b, r[a], z[a], c[a], n[a]


def boundary(points, tol=0.3, zmin=0.2, zmax=4.5, floor=0.45, q=0.02, least=8):
    """Nearest wall, window or column at or behind the farthest floor point of every direction.

    A lintel or a beam above an opening does not end the floor, because floor is seen behind it.
    Returns the distance, its kind ('wall', 'win', 'col', 'floor' or '') and the farthest floor."""
    d, kind, far = np.full(N, np.nan), np.full(N, "", dtype=object), np.full(N, np.nan)
    for b, r, z, c, n in directions(points):
        f = (c == S.FLOOR) & (np.abs(z) < floor + 0.05)
        if n[f].sum() >= 10:
            far[b] = quantile(r[f], n[f], 0.99)
        w = np.isin(c, END) & (z > zmin) & (z < zmax)
        w &= r > (far[b] - tol if np.isfinite(far[b]) else 0.0)
        if n[w].sum() >= least:
            d[b] = quantile(r[w], n[w], q)
            near = w & (r < d[b] + 0.15)
            votes = [n[near & np.isin(c, g)].sum() for g in (SOLID, GLAZED, (S.COLUMN,))]
            kind[b] = ("wall", "win", "col")[int(np.argmax(votes))]
        elif np.isfinite(far[b]):
            d[b], kind[b] = far[b], "floor"
    return d, kind.astype(str), far


def visible_end(points):
    """Distance W at which the visible floor ends. At a window front it ends at the upstand,
    about 0.35 m before the glass."""
    d, kind, far = boundary(points)
    k = (kind == "win") & np.isfinite(far) & (d > far) & (d - far <= UPSTAND)
    return np.where(k, far, d), kind


def upper_end(points, tol=0.025, least=4, q=0.05):
    """Distance T of the first wall, beam or door frame at the upper level."""
    height = points["ceiling"]
    level = min(LEVEL, HIGHEST / height)
    w = np.isin(points["c"], UPPER_WALL)
    w &= np.abs(points["z"] / height - level) <= max(tol, 0.051 / height)
    k, r, n = (points[x][w] for x in "krn")
    o = np.lexsort((r, k))
    k, r, n = k[o], r[o], n[o]
    out, cut = np.full(N, np.nan), np.searchsorted(k, np.arange(N + 1))
    for b in range(N):
        a = slice(cut[b], cut[b + 1])
        m = n[a].sum()
        if m >= least:
            c = np.cumsum(n[a])
            out[b] = r[a][min(np.searchsorted(c, q * m), len(c) - 1)]
    return out


def laser_room(points):
    """Closed room of a laser scan by the rules used for the image, and the directions in which
    the scan shows its end. The overlap is evaluated in these directions."""
    W, kind = visible_end(points)
    T = upper_end(points)
    d, how, _ = closing.close_openings(W, T, ends=1)
    seen = np.isfinite(d) & (np.isin(kind, ("wall", "win")) | (how > 0))
    return dict(distance=np.where(np.isfinite(d), d, np.nan), seen=seen, W=W, T=T, how=how)


# ---------------------------------------------------------------- targets on the synthetic floors
def hanging_part(points, tol=0.3, zlo=1.8, zhi=4.5, least=8):
    """Part of a wall or beam that hangs above visible floor, as the lintel of an opening: its
    distance and the height of its lower edge."""
    d, _, far = boundary(points)
    out, low = np.full(N, np.nan), np.full(N, np.nan)
    for b, r, z, c, n in directions(points):
        if not np.isfinite(far[b]):
            continue
        w = np.isin(c, HANGING) & (z > zlo) & (z < zhi) & (r < far[b] - tol)
        if np.isfinite(d[b]):
            w &= r < d[b] - tol
        if n[w].sum() < least:
            continue
        out[b] = quantile(r[w], n[w], 0.05)
        m = w & (np.abs(r - out[b]) < 0.25)
        low[b] = quantile(z[m], n[m], 0.05)
    return out, low


def gate_table(points, deep, tol=(0.25, 0.06), fill=0.6, least=3):
    """1 where points of a wall, beam or window frame fill at least the share `fill` of the
    heights between the share 1 - deep of the ceiling height and the ceiling, for every distance."""
    k, r, z, c, n = (points[x] for x in "krzcn")
    near = (c == S.CEILING) & (r < 8.0)
    height = quantile(z[near], n[near], 0.5) if near.any() else 3.0
    head = (1 - deep) * height
    levels = max(int(round((height - 0.15 - head) / 0.1)), 2)
    low = min(head, height - 0.35)
    step, bins = closing.TABLE_STEP, closing.TABLE_BINS
    w = np.isin(c, SOLID + GLAZED + (S.BEAM,)) & (z > low) & (z < height - 0.1) & (r < bins * step)
    j = np.clip(((z[w] - low) / 0.1).astype(int), 0, levels - 1)
    count = np.zeros((N, levels, bins))
    np.add.at(count, (k[w], j, (r[w] / step).astype(int)), n[w])
    total = np.concatenate((np.zeros((N, levels, 1)), np.cumsum(count, 2)), 2)
    d = (np.arange(bins) + 0.5) * step
    t = np.maximum(tol[0], tol[1] * d)
    a = np.clip(np.round((d - t) / step).astype(int), 0, bins)
    b = np.clip(np.round((d + t) / step).astype(int), 0, bins)
    hangs = ((total[:, :, b] - total[:, :, a] >= least).mean(1) >= fill).astype(float)
    return hangs, np.ones((N, bins), bool)


def closed_room(points, deep=1 / 6, narrow=2.0):
    """Closed room of a synthetic floor and the directions in which its end is known. A part of a
    wall that hangs down by at least the share `deep` of the ceiling height ends the room."""
    d, kind = visible_end(points)
    solid = np.isfinite(d) & np.isin(kind, ("wall", "win", "col"))
    line, low = hanging_part(points)
    height, ok = points["ceiling"], np.isfinite(line)
    op = closing.find_openings(d, line, ok, 4.0, drop=(height - low) / height, deep=deep)
    d, solid = closing.close_along_line(d, solid, line, ok, op)
    D, _ = closing.without_columns(closing.fill_gaps(d, np.isfinite(d)))
    z, more = closing.close_gates(D, gate_table(points, deep), wmax=3.0)
    d = np.where(z < D - 1e-6, z, d)

    ok = np.isfinite(d)
    opened = [(a + q) % N for a, m, *_ in op + more for q in range(m)]
    known = ok & (np.isin(kind, ("wall", "win")) | np.isin(np.arange(N), opened))
    z = closing.cut_narrow_passages(d, ok, narrow)[0]
    cut = np.isfinite(z) & (z < np.where(ok, d, 1e9) - 0.05) & ok
    z = np.where(ok, z, np.nan)
    return z, (known | cut) & np.isfinite(z)


def end_of_floor(points):
    """Distance at which the visible floor ends and its kind (1 wall, 2 window, 3 column, 4
    floor)."""
    d, kind, _ = boundary(points)
    code = {"wall": 1, "win": 2, "col": 3, "floor": 4}
    kind = np.array([code.get(k, 0) for k in kind], np.uint8)
    W, _ = visible_end(points)
    ok = np.isfinite(W)
    z = np.where(ok, closing.cut_narrow_passages(W, ok, 1.2)[0], np.nan)
    with np.errstate(invalid="ignore"):
        k = (kind == 2) & (d > z) & (d - z <= UPSTAND)
    return np.where(k, z, d), kind
