"""Stacks and the closed room.

A stack stands in the room if the room ends behind its front side in at least half of its
directions. A stack behind a closed opening belongs to another room. The room is then closed again
on the condition that it holds the floor up to every stack in it, because the camera sees this
floor. A stack is a dict with the keys c (centre x, y), yaw, L, W and h, all in metres and radians.
"""

import math

import numpy as np
import plan
import straight_walls

TOLERANCE = (0.25, 0.05)


def close_around_stacks(P, B=(), ax=None, ed=None, **kw):
    """Closed room and, for every stack of B, whether it stands in it."""
    r = straight_walls.straight_room(P, ax, ed, **kw)
    if not len(B):
        return r, []
    z = room_distance(r) if r is not None else np.zeros(plan.DIRECTIONS)
    z = np.where(np.isfinite(z), z, 0.0)
    ins = [stands_in_room(z, b) for b in B]
    return (
        straight_walls.straight_room(
            condition_on_stacks(P, [b for b, q in zip(B, ins) if q]), ax, ed, **kw
        )
        if any(ins)
        else r
    ), ins


def stands_in_room(z, b, least=0.5):
    a, e = crossing(b)
    i = np.flatnonzero(np.isfinite(a))
    return bool((z[i] >= a[i] - np.maximum(TOLERANCE[0], TOLERANCE[1] * a[i])).mean() >= least)


def condition_on_stacks(P, B, side=0.05):
    """Distribution on the condition that the stacks B stand in the room: it cannot end in front
    of the far side of one of them."""
    P = P / np.maximum(P.sum(1, keepdims=True), 1e-12)
    P = P.copy()
    for b in B:
        a, e = crossing(b)
        for i in np.flatnonzero(np.isfinite(e)):
            k = plan.EDGES[1:] > e[i] + side
            q = np.where(k, P[i], 0.0)
            if q.sum() < 1e-4:
                q = np.where(np.arange(plan.BINS) == int(np.argmax(k)), 1.0, 0.0)
            P[i] = q / q.sum()
    return P


def crossing(b):
    """Distance at which every direction enters and leaves the footprint of b (nan where it
    misses it)."""
    q = footprint(b)
    a, e = np.full(plan.DIRECTIONS, np.inf), np.full(plan.DIRECTIONS, -np.inf)
    inside = distance_to_footprint(b, np.zeros((1, 2)))[0] < 1e-9
    for i in range(4):
        A, B = q[i], q[(i + 1) % 4]
        d = B - A
        den = plan.UNIT[:, 0] * d[1] - plan.UNIT[:, 1] * d[0]
        with np.errstate(all="ignore"):
            r = (A[0] * d[1] - A[1] * d[0]) / den
            t = (A[0] * plan.UNIT[:, 1] - A[1] * plan.UNIT[:, 0]) / den
        k = (np.abs(den) > 1e-9) & (r > 0) & (t >= -1e-6) & (t <= 1 + 1e-6)
        a = np.where(k, np.minimum(a, r), a)
        e = np.where(k, np.maximum(e, r), e)
    k = np.isfinite(a)
    if not k.any():  # narrower than the step of the directions
        c = np.asarray(b["c"], float)
        i = (
            int(round((math.atan2(-c[1], c[0]) + math.pi) / (2 * math.pi) * plan.DIRECTIONS))
            % plan.DIRECTIONS
        )
        r = float(np.hypot(*c))
        a[i], e[i] = r - 0.1, r + 0.1
    if inside:
        a = np.where(e > 0, 0.05, a)
    return np.where(np.isfinite(a), a, np.nan), np.where(np.isfinite(e), e, np.nan)


def room_distance(r):
    """Distance of the closed room in the 360 directions."""
    q = np.asarray(outline_in_world(r), float)
    a, b = q[:-1], q[1:]
    e = b - a
    U = plan.UNIT[:, None, :]
    den = U[..., 0] * e[:, 1] - U[..., 1] * e[:, 0]
    with np.errstate(all="ignore"):
        t = (a[:, 0] * e[:, 1] - a[:, 1] * e[:, 0]) / den
        v = (a[:, 0] * U[..., 1] - a[:, 1] * U[..., 0]) / den
        k = (np.abs(den) > 1e-12) & (t > 0) & (v >= -1e-9) & (v <= 1 + 1e-9)
    return np.where(k, t, np.inf).min(1)


def outline_in_world(r):
    """Corners of the room in the frame of the camera."""
    pass
    return straight_walls.to_world(r, r["poly"].exterior.coords)


def move_out_of_walls(B, z, how):
    """A stack that is seen in front of a wall stands in the room. Where its foot is hidden its
    box may lie behind this wall: it is then scaled towards the camera until its far side stands
    at the wall, which keeps its outline in the image. Returns (boxes, factors)."""
    out, F = [], []
    D = np.array(z, float)
    A = [crossing(b) for b in B]
    ins = [stands_in_room(z, b) for b in B]
    for q, (n, f) in zip(ins, A):
        if q:
            k = np.isfinite(n) & (how == 0)
            D[k] = np.maximum(D[k], f[k])
    for b, q, (n, f) in zip(B, ins, A):
        k = np.isfinite(n)
        t = 1.0
        if not q and np.mean(how[k] == 0) >= 0.5:
            t = min(1.0, float(np.median((D / f)[k & (how == 0)])))
        F.append(t)
        out.append(
            b
            if t == 1.0
            else dict(b, c=np.asarray(b["c"], float) * t, L=b["L"] * t, W=b["W"] * t, h=b["h"] * t)
        )
    return out, F


def footprint(b):
    """Corners of the stack on the floor."""
    u = np.array([math.cos(b["yaw"]), math.sin(b["yaw"])])
    w = np.array([-u[1], u[0]])
    c = np.array(b["c"], float)
    return np.array(
        [
            c + s * b["L"] / 2 * u + t * b["W"] / 2 * w
            for s, t in ((1, 1), (-1, 1), (-1, -1), (1, -1))
        ]
    )


def distance_to_footprint(b, p):
    """Distance from point(s) p to the footprint of b."""
    u = np.array([math.cos(b["yaw"]), math.sin(b["yaw"])])
    w = np.array([-u[1], u[0]])
    q = np.atleast_2d(p) - np.array(b["c"], float)
    return np.hypot(np.maximum(abs(q @ u) - b["L"] / 2, 0), np.maximum(abs(q @ w) - b["W"] / 2, 0))
