"""Random construction floors for the training of the room network (Section 2.2 of the paper).

A floor is made of upright boxes: walls with doors, wide openings and windows, columns, beams,
stairs, stored goods on the floor and pipes below the ceiling. It is seen from one random camera
position, and the distance and the class of the first surface are computed for 360 x 512 rays
(cast_rays.c, compiled with gcc at the first call). The end of the room follows from the rules used
for the laser scans.

Usage:  python room/synthetic_floors.py <first seed> <number of floors> <out.npz>

The class numbers are those of surfaces.py.
"""

import ctypes
import hashlib
import math
import os
import subprocess
import sys
import tempfile
import time

import numpy as np

import plan
import reference
import surfaces as S

N, V = plan.DIRECTIONS, 512
LON = plan.ANGLE
TLA = np.tan(((np.arange(V) + 0.5) / V - 0.5) * math.pi)
LIB = None


def library():
    """Ray caster cast_rays.c, compiled once into the temporary folder."""
    global LIB
    if LIB is None:
        source = os.path.join(os.path.dirname(os.path.abspath(__file__)), "cast_rays.c")
        with open(source, "rb") as f:
            key = hashlib.md5(f.read()).hexdigest()[:10]
        target = os.path.join(tempfile.gettempdir(), f"cast_rays_{key}.so")
        if not os.path.exists(target):
            part = f"{target}.{os.getpid()}"
            subprocess.run(
                ["gcc", "-O3", "-ffast-math", "-shared", "-fPIC", source, "-o", part, "-lm"],
                check=True,
            )
            os.replace(part, target)
        LIB = ctypes.CDLL(target)
        D, I, P = ctypes.c_double, ctypes.c_int, np.ctypeslib.ndpointer
        LIB.cast.argtypes = [
            I,
            P(np.float64),
            P(np.int32),
            I,
            P(np.float64),
            I,
            P(np.float64),
            D,
            D,
            I,
            P(np.float64),
            P(np.float64),
            I,
            P(np.float64),
            P(np.float32),
            P(np.uint8),
        ]
        LIB.cast.restype = None
    return LIB


class Floor:
    """Boxes of a floor: middle, direction, half length, half width, foot and top; and their
    class."""

    def __init__(s):
        s.B, s.C, s.H, s.G = [], [], [], []

    def box(s, x0, y0, x1, y1, z0, z1, c):
        if x1 - x0 < 0.01 or y1 - y0 < 0.01 or z1 - z0 < 0.02:
            return
        s.B.append(((x0 + x1) / 2, (y0 + y1) / 2, 1.0, 0.0, (x1 - x0) / 2, (y1 - y0) / 2, z0, z1))
        s.C.append(c)

    def wall(s, p, q, t, ops, Hc, c):
        """Wall along x (p, q same y) or y, thickness t, openings (a, b, low, top, glass)
        measured along it."""
        ax = 0 if abs(q[0] - p[0]) >= abs(q[1] - p[1]) else 1
        a0, a1 = sorted((p[ax], q[ax]))
        o = p[1 - ax]
        put = lambda a, b, z0, z1, cc, th=t: s.box(
            *((a, o - th / 2, b, o + th / 2) if ax == 0 else (o - th / 2, a, o + th / 2, b)),
            z0,
            z1,
            cc,
        )
        x = a0
        for a, b, lo, top, gl in sorted(ops):
            a, b = max(a0 + a, x), min(a0 + b, a1)
            if b - a < 0.3:
                continue
            put(x, a, 0.0, Hc, c)
            put(a, b, 0.0, lo, S.PARAPET if lo < 1.3 and c == S.WALL and gl is not None else c)
            put(a, b, top, Hc, c)
            if gl:
                put(a, b, lo, top, S.WINDOW, 0.06)
            s.G.append(len(s.B))
            s.B.append(
                ((a + b) / 2, o, 1.0, 0.0, (b - a) / 2, 0.02, lo, top)
                if ax == 0
                else (o, (a + b) / 2, 1.0, 0.0, 0.02, (b - a) / 2, lo, top)
            )
            s.C.append(S.FRAME)  # the opening itself, left out of the first view
            x = b
        put(x, a1, 0.0, Hc, c)


def openings(r, L, Hc, kind):
    """Openings of an inner wall of the length L."""
    O = []
    r.random()  # not used: keeps the floors of the paper for the same seeds
    if kind == "wide" and L > 2.2:
        w = min(r.choice([r.uniform(1.4, 4.0), r.uniform(3.0, 9.0)], p=[0.65, 0.35]), L - 0.4)
        a = r.uniform(0.1, L - w - 0.1) if L - w > 0.3 else 0.1
        top = Hc if r.random() < 0.35 else Hc * (1 - r.uniform(0.05, 0.45))
        O.append((a, a + w, 0.0, top, None))
        return O
    n = 1 + r.poisson(L / 9.0)
    full = r.random() < 0.2
    for _ in range(n):
        w = r.choice(
            [r.uniform(0.7, 1.1), r.uniform(1.1, 2.2), r.uniform(2.2, 4.0)], p=[0.65, 0.2, 0.15]
        )
        a = r.uniform(0.05, max(L - w - 0.05, 0.06))
        top = Hc if full else min(r.uniform(1.95, 2.35), Hc - 0.05)
        if L > w + 0.2:
            O.append((a, a + w, 0.0, top, None))
    return O


def windows(r, L, Hc, st):
    """Windows of an outer wall of the length L, all of one kind st."""
    O = []
    x = r.uniform(0.3, st["gap"])
    while x + st["w"] < L - 0.2:
        if r.random() < 0.9:
            O.append(
                (
                    x,
                    x + st["w"],
                    st["lo"],
                    min(st["top"], Hc - 0.02),
                    bool(r.random() < st["glass"]),
                )
            )
        x += st["w"] + st["gap"]
    return O


def seen(x, y, a, b, z0, z1, c, HC):
    """Rough share of the image that a box covers."""
    d = max(math.hypot(x - c[0], y - c[1]), 0.35)
    w = 2 * math.atan(0.4 * (a + b) / d)
    return w * (math.atan((HC - z0) / d) - math.atan((HC - z1) / d)) / (2 * math.pi * 2.41)


def clutter(F, r, rooms, c, Hc, HC, kind):
    """Stored goods, tools and rubbish on the floor, tall things at the walls, pipes, cables and
    lamps below the ceiling. Amount: share of the image, drawn with the spread seen on the
    development sites."""
    ar = np.array([(q[2] - q[0]) * (q[3] - q[1]) for q in rooms])
    own = [q for q in rooms if q[0] < c[0] < q[2] and q[1] < c[1] < q[3]] or [
        rooms[int(ar.argmax())]
    ]

    def room(p):
        return own[0] if r.random() < p else rooms[r.choice(len(rooms), p=ar / ar.sum())]

    def free(x, y, a, b, h=0.0):
        return (
            max(abs(x - c[0]) - a / 2, abs(y - c[1]) - b / 2)
            >= 0.35 + 0.35 * min(h, 1.5) * r.random() + 0.15 * min(max(a, b), 3.0) * r.random()
        )

    goal = float(np.clip(np.exp(r.normal(math.log(0.048), 0.75)), 0.002, 0.2))
    s = 0.0
    mix = r.dirichlet([4.2, 1.2, 0.6, 0.8])
    for _ in range(320):  # on the floor
        if s >= goal:
            break
        x0, y0, x1, y1 = room(0.5)
        k = r.choice(4, p=mix)
        z0 = 0.0
        if k == 0:
            a, b, h = (
                np.exp(r.uniform(math.log(0.12), math.log(0.7))),
                np.exp(r.uniform(math.log(0.1), math.log(0.6))),
                np.exp(r.uniform(math.log(0.04), math.log(0.7))),
            )
        elif k == 1:
            a, b, h = (
                r.uniform(0.6, 1.5),
                r.uniform(0.5, 1.3),
                np.exp(r.uniform(math.log(0.12), math.log(1.9))),
            )
        elif k == 2:
            a, b, h = (
                r.uniform(1.5, 4.2),
                r.uniform(0.15, 1.3),
                np.exp(r.uniform(math.log(0.05), math.log(1.7))),
            )
        else:
            a, b, h = r.uniform(0.3, 3.0), r.uniform(0.03, 0.45), r.uniform(1.0, 2.7)
        h = min(h, Hc - 0.15)
        sw = r.random() < 0.5
        if sw:
            a, b = b, a
        if x1 - x0 < a + 0.15 or y1 - y0 < b + 0.15:
            continue
        x, y = r.uniform(x0 + a / 2, x1 - a / 2), r.uniform(y0 + b / 2, y1 - b / 2)
        wall = r.random() < (0.8 if k == 3 else 0.5)
        if wall and sw:
            x = r.choice([x0 + a / 2 + 0.02, x1 - a / 2 - 0.02])
        elif wall:
            y = r.choice([y0 + b / 2 + 0.02, y1 - b / 2 - 0.02])
        if not free(x, y, a, b, h):
            continue
        F.box(x - a / 2, y - b / 2, x + a / 2, y + b / 2, z0, h, S.GOODS)
        s += seen(x, y, a, b, z0, h, c, HC)
        t = r.uniform(-math.pi, math.pi) if not wall and r.random() < 0.5 else 0.0
        if t and len(F.B):
            q = F.B[-1]
            F.B[-1] = (q[0], q[1], math.cos(t), math.sin(t)) + q[4:]
    goal = float(np.clip(np.exp(r.normal(math.log(0.032), 0.9)), 0.0, 0.15))
    s = 0.0
    for _ in range(120):  # below the ceiling and at the walls
        if s >= goal:
            break
        x0, y0, x1, y1 = room(0.7)
        k = r.choice(3, p=(0.5, 0.35, 0.15))
        sw = r.random() < 0.5
        if k == 0:
            a, b, h = r.uniform(0.8, 9.0), r.uniform(0.04, 0.45), r.uniform(0.04, 0.45)
            g = r.uniform(0.0, 0.35)
            z1 = Hc - g
            z0 = max(z1 - h, 1.75)  # pipe, duct, cable tray
        elif k == 1:
            a, b = r.uniform(0.05, 0.6), r.uniform(0.05, 0.6)
            z1 = Hc
            z0 = Hc - r.uniform(0.05, min(0.8, Hc - 1.75))  # lamp, cable, hanging part
        else:
            a, b = r.uniform(0.2, 1.8), r.uniform(0.04, 0.35)
            z0 = r.uniform(0.5, 1.8)
            z1 = min(z0 + r.uniform(0.2, 1.1), Hc)  # box at the wall
        if z1 - z0 < 0.03:
            continue
        a = min(a, (x1 - x0 if not sw else y1 - y0) - 0.05)
        if a < 0.04:
            continue
        if sw:
            a, b = b, a
        if x1 - x0 < a + 0.02 or y1 - y0 < b + 0.02:
            continue
        x, y = r.uniform(x0 + a / 2, x1 - a / 2), r.uniform(y0 + b / 2, y1 - b / 2)
        if k == 2 and sw:
            x = r.choice([x0 + a / 2, x1 - a / 2])
        elif k == 2:
            y = r.choice([y0 + b / 2, y1 - b / 2])
        if k == 2 and not free(x, y, a, b):
            continue
        F.box(
            x - a / 2,
            y - b / 2,
            x + a / 2,
            y + b / 2,
            z0,
            z1,
            S.GOODS if k == 2 or r.random() < 0.7 else S.POST,
        )
        s += seen(x, y, a, b, z0, z1, c, HC)


def make(r):
    """Boxes, holes and outline of one floor and the camera, from the random generator r."""
    F = Floor()
    kind = r.choice(["rooms", "hall", "small", "corridor"], p=[0.3, 0.28, 0.14, 0.28])
    Hc = (
        float(np.clip(r.normal(2.85, 0.35), 2.2, 4.2))
        if kind != "hall"
        else float(np.clip(r.gamma(5.0, 0.75), 2.5, 8.0))
    )
    HC = float(np.clip(r.normal(1.58, 0.11), 1.25, 1.85))
    W, L = {
        "rooms": (r.uniform(8, 32), r.uniform(7, 22)),
        "hall": (
            np.exp(r.uniform(math.log(12), math.log(60))),
            np.exp(r.uniform(math.log(9), math.log(40))),
        ),
        "small": (r.uniform(3.5, 12), r.uniform(3, 9)),
        "corridor": (r.uniform(14, 45), r.uniform(8, 18)),
    }[kind]
    te, ti = r.uniform(0.2, 0.45), r.uniform(0.1, 0.26)
    ci = S.DRYWALL if r.random() < 0.25 else S.WALL
    st = dict(
        gap=r.uniform(0.5, 3.5),
        w=r.uniform(0.7, 3.2),
        lo=r.choice([0.0, r.uniform(0.3, 1.2)], p=[0.3, 0.7]),
        top=r.choice([Hc, r.uniform(1.9, 2.6)], p=[0.3, 0.7]),
        glass=r.choice([0.0, 0.5, 1.0], p=[0.3, 0.3, 0.4]),
    )
    st["top"] = max(st["top"], st["lo"] + 0.5)
    if r.random() < 0.12:
        st.update(
            gap=0.25, w=r.uniform(2.0, 5.0), lo=r.choice([0.0, 0.15, 1.0]), top=Hc
        )  # open or glazed front
    for p, q, Ln in (
        ((0, 0), (W, 0), W),
        ((0, L), (W, L), W),
        ((0, 0), (0, L), L),
        ((W, 0), (W, L), L),
    ):
        F.wall(p, q, te, windows(r, Ln, Hc, st) if r.random() < 0.75 else [], Hc, S.WALL)
    rooms = []
    pw = r.uniform(0.1, 0.9)

    def split(x0, y0, x1, y1, d):
        w, l = x1 - x0, y1 - y0
        mn = r.uniform(1.6, 4.5) if kind != "hall" else r.uniform(4, 10)
        go = {
            "rooms": 0.95 if d < 2 else 0.6,
            "hall": 0.55 if d < 2 else 0.2,
            "small": 0.6 if d < 1 else 0.3,
            "corridor": 0.95 if d < 2 else 0.6,
        }[kind]
        lx = w >= l
        if kind == "corridor" and d == 0:
            lx = False
            a = y0 + r.uniform(0.2, 0.7) * l
            b = min(a + r.uniform(1.05, 2.8), y1 - 1.5)
            cuts = [a, b]
        elif max(w, l) > 2 * mn and r.random() < go:
            cuts = [(x0 if lx else y0) + r.uniform(mn, max(w, l) - mn)]
        else:
            rooms.append((x0, y0, x1, y1))
            return
        e = [x0 if lx else y0] + cuts + [x1 if lx else y1]
        for c in cuts:
            ln = l if lx else w
            k = "wide" if r.random() < pw else "door"
            if r.random() < 0.12:
                ln_ = r.uniform(0.3, 0.8) * ln
                p, q = ((c, y0), (c, y0 + ln_)) if lx else ((x0, c), (x0 + ln_, c))
                F.wall(p, q, ti, [], Hc, ci)  # wall that ends in the room
            else:
                p, q = ((c, y0), (c, y1)) if lx else ((x0, c), (x1, c))
                F.wall(p, q, ti, openings(r, ln, Hc, k), Hc, ci)
        for a, b in zip(e[:-1], e[1:]):
            if kind == "corridor" and d == 0 and a == cuts[0] and b == cuts[1]:
                rooms.append((x0, a, x1, b))
            else:
                split(*((a, y0, b, y1) if lx else (x0, a, x1, b)), d + 1)

    split(te / 2, te / 2, W - te / 2, L - te / 2, 0)
    if r.random() < (0.85 if kind == "hall" else 0.35):  # columns and beams on a grid
        gx, gy = r.uniform(4, 9), r.uniform(4, 9)
        s1 = r.uniform(0.2, 0.65)
        s2 = s1 if r.random() < 0.6 else r.uniform(0.2, 0.9)
        ox, oy = r.uniform(1.5, gx), r.uniform(1.5, gy)
        X, Y = np.arange(ox, W - 1, gx), np.arange(oy, L - 1, gy)
        for x in X:
            for y in Y:
                if r.random() < 0.95:
                    F.box(x - s1 / 2, y - s2 / 2, x + s1 / 2, y + s2 / 2, 0, Hc, S.COLUMN)
        if r.random() < 0.55:
            h = r.uniform(0.08, 0.32) * Hc
            b = r.uniform(0.2, 0.45)
            for y in Y if r.random() < 0.5 else []:
                F.box(0, y - b / 2, W, y + b / 2, Hc - h, Hc, S.BEAM)
            for x in X if r.random() < 0.6 else []:
                F.box(x - b / 2, 0, x + b / 2, L, Hc - h, Hc, S.BEAM)
    elif r.random() < 0.35:
        h = r.uniform(0.06, 0.3) * Hc
        b = r.uniform(0.15, 0.45)
        g = r.uniform(2.0, 7.0)
        k = r.random() < 0.5
        for o in np.arange(r.uniform(0.8, g), (L if k else W) - 0.5, g):
            F.box(
                *((0, o - b / 2, W, o + b / 2) if k else (o - b / 2, 0, o + b / 2, L)),
                Hc - h,
                Hc,
                S.BEAM,
            )
    if kind == "hall" and r.random() < 0.5:
        a, b = r.uniform(2, 0.35 * W), r.uniform(2, 0.35 * L)
        x, y = r.uniform(1.5, W - a - 1.5) if W - a > 3 else 1.5, (
            r.uniform(1.5, L - b - 1.5) if L - b > 3 else 1.5
        )
        F.wall((x, y), (x + a, y), ti, openings(r, a, Hc, "door"), Hc, S.WALL)
        F.wall((x, y + b), (x + a, y + b), ti, [], Hc, S.WALL)
        F.wall((x, y), (x, y + b), ti, [], Hc, S.WALL)
        F.wall(
            (x + a, y),
            (x + a, y + b),
            ti,
            openings(r, b, Hc, "door") if r.random() < 0.5 else [],
            Hc,
            S.WALL,
        )
    if r.random() < 0.1:  # steel props
        g = r.uniform(1.0, 2.2)
        x0, y0, x1, y1 = rooms[r.integers(len(rooms))]
        for x in np.arange(x0 + 0.4, x1 - 0.2, g):
            for y in np.arange(y0 + 0.4, y1 - 0.2, g):
                F.box(x - 0.035, y - 0.035, x + 0.035, y + 0.035, 0, Hc, S.POST)
    if r.random() < 0.45:  # pilasters, niches and casings at the walls
        for _ in range(r.poisson(3.0)):
            x0, y0, x1, y1 = rooms[r.integers(len(rooms))]
            a, b = r.uniform(0.2, 0.8), r.uniform(0.08, 0.45)
            k = r.integers(4)
            x = r.uniform(x0, max(x1 - a, x0 + 0.01))
            y = r.uniform(y0, max(y1 - a, y0 + 0.01))
            F.box(
                *[
                    (x, y0, x + a, y0 + b),
                    (x, y1 - b, x + a, y1),
                    (x0, y, x0 + b, y + a),
                    (x1 - b, y, x1, y + a),
                ][k],
                0,
                Hc,
                S.WALL if r.random() < 0.8 else S.COLUMN,
            )
    if r.random() < 0.3:  # ducts and pipes below the ceiling
        for _ in range(r.integers(1, 4)):
            w, h, g = r.uniform(0.08, 0.6), r.uniform(0.06, 0.4), r.uniform(0.02, 0.3)
            top = Hc - g
            k = r.random() < 0.5
            o = r.uniform(0.6, (L if k else W) - 0.6)
            F.box(
                *(
                    (0.3, o - w / 2, W - 0.3, o + w / 2)
                    if k
                    else (o - w / 2, 0.3, o + w / 2, L - 0.3)
                ),
                max(top - h, 1.9),
                top,
                S.POST,
            )
    if r.random() < 0.08 and kind != "small":
        a = r.uniform(-0.7, 0.7)
        x0, y0, x1, y1 = rooms[r.integers(len(rooms))]
        l = r.uniform(1.5, 5.0)
        F.B.append(
            (r.uniform(x0, x1), r.uniform(y0, y1), math.cos(a), math.sin(a), l / 2, ti / 2, 0.0, Hc)
        )
        F.C.append(ci)  # wall at another angle
    hole = []
    stair = None
    if (
        r.random() < 0.17
    ):  # staircase: one or two flights going up, the opening of the flight going down
        R_ = [
            q
            for q in rooms
            if min(q[2] - q[0], q[3] - q[1]) > 2.1 and max(q[2] - q[0], q[3] - q[1]) > 3.6
        ]
        if R_:
            q = R_[r.integers(len(R_))]
            lx = q[2] - q[0] >= q[3] - q[1]
            fw = min(r.uniform(0.9, 1.3), 0.5 * min(q[2] - q[0], q[3] - q[1]) - 0.02)
            ln = max(q[2] - q[0], q[3] - q[1])
            st_ = r.uniform(0.25, 0.3)
            ri = r.uniform(0.165, 0.19)
            n = int(min((ln - 1.1) / st_, r.integers(7, 14)))
            off = r.uniform(0.05, max(ln - n * st_ - 1.0, 0.06))
            sd = r.random() < 0.5
            up = r.random() < 0.5

            def cell(u0, u1, v0, v1):
                return (
                    (
                        q[0] + u0,
                        (q[1] + v0) if sd else (q[3] - v1),
                        q[0] + u1,
                        (q[1] + v1) if sd else (q[3] - v0),
                    )
                    if lx
                    else (
                        (q[0] + v0) if sd else (q[2] - v1),
                        q[1] + u0,
                        (q[0] + v1) if sd else (q[2] - v0),
                        q[1] + u1,
                    )
                )

            for i in range(n):
                k = i if up else n - 1 - i
                z = ri * (k + 1)
                r.random()  # not used: keeps the floors of the paper for the same seeds
                F.box(
                    *cell(off + i * st_, off + (i + 1) * st_, 0.01, fw),
                    max(z - ri - 0.18, 0.0),
                    min(z, Hc - 0.05),
                    S.STAIRS,
                )
            if r.random() < 0.6:
                c_ = cell(off, off + n * st_, fw + 0.02, 2 * fw)
                hole.append(
                    (
                        (c_[0] + c_[2]) / 2,
                        (c_[1] + c_[3]) / 2,
                        1.0,
                        0.0,
                        (c_[2] - c_[0]) / 2,
                        (c_[3] - c_[1]) / 2,
                        0.0,
                        0.0,
                    )
                )
            stair = q
    if r.random() < 0.06 and not hole:
        a, b = r.uniform(1, 0.4 * W), r.uniform(1, 0.4 * L)
        x, y = r.uniform(0.5, W - a - 0.5), r.uniform(0.5, L - b - 0.5)
        hole = [(x + a / 2, y + b / 2, 1.0, 0.0, a / 2, b / 2, 0.0, 0.0)]
    ar = np.array([(b - a) * (d - c) for a, c, b, d in rooms])
    BB = np.array(F.B)
    lowb = (BB[:, 6] < 1.9) & (np.array(F.C) != S.FRAME)
    narrow_ = [q for q in rooms if min(q[2] - q[0], q[3] - q[1]) < 2.4]
    for _ in range(60):  # camera
        x0, y0, x1, y1 = (
            stair
            if stair is not None and r.random() < 0.6
            else (
                narrow_[r.integers(len(narrow_))]
                if len(narrow_) and r.random() < 0.5
                else rooms[r.choice(len(rooms), p=ar**0.5 / (ar**0.5).sum())]
            )
        )
        m = min(0.55, 0.36 * min(x1 - x0, y1 - y0))
        c = np.array([r.uniform(x0 + m, x1 - m), r.uniform(y0 + m, y1 - m)])
        if (
            np.maximum(
                np.abs(BB[lowb, 0] - c[0]) - BB[lowb, 4], np.abs(BB[lowb, 1] - c[1]) - BB[lowb, 5]
            )
            > 0.3
        ).all() and not any(
            abs(c[0] - q[0]) < q[4] + 0.3 and abs(c[1] - q[1]) < q[5] + 0.3 for q in hole
        ):
            break
    else:
        return None
    clutter(F, r, rooms, c, Hc, HC, kind)
    a = r.uniform(-math.pi, math.pi)
    ca, sa = math.cos(a), math.sin(a)
    B = np.array(F.B)
    H = np.array(hole).reshape(-1, 8)
    fl = r.random() < 0.5

    def turn(B):
        B = B.copy()
        x, y = B[:, 0] - c[0], B[:, 1] - c[1]
        B[:, 0], B[:, 1] = ca * x - sa * y, sa * x + ca * y
        u, v = B[:, 2].copy(), B[:, 3].copy()
        B[:, 2], B[:, 3] = ca * u - sa * v, sa * u + ca * v
        if fl:
            B[:, 1] *= -1
            B[:, 3] *= -1
        return B

    f = -1.0 if fl else 1.0
    O = np.array(
        [
            (nx * ca - ny * sa, f * (nx * sa + ny * ca), d)
            for nx, ny, d in (
                (1, 0, W - c[0] + te),
                (-1, 0, c[0] + te),
                (0, 1, L - c[1] + te),
                (0, -1, c[1] + te),
            )
        ]
    )
    return dict(
        B=turn(B),
        C=np.array(F.C, np.int32),
        H=turn(H),
        O=O,
        HC=HC,
        Hc=Hc,
        kind=kind,
    )


def cast(F, closed=False):
    """Distance and class of the first surface on every ray, with open or closed openings."""
    LIB = library()
    D = np.empty((N, V), np.float32)
    C = np.empty((N, V), np.uint8)
    a = lambda x: np.ascontiguousarray(x, np.float64)
    k = np.ones(len(F["C"]), bool) if closed else F["C"] != S.FRAME
    LIB.cast(
        int(k.sum()),
        a(F["B"][k]),
        np.ascontiguousarray(F["C"][k]),
        len(F["H"]),
        a(F["H"]),
        len(F["O"]),
        a(F["O"]),
        F["HC"],
        F["Hc"],
        N,
        a(np.cos(LON)),
        a(np.sin(LON)),
        V,
        a(TLA),
        D,
        C,
    )
    return D, C


def points(D, C, HC, Hc):
    """The rays as the points of a laser scan, see reference.py."""
    i, v = np.nonzero((D < 39.0) & (C != S.NOTHING))
    r = D[i, v].astype(float)
    return dict(
        k=i, r=r, z=HC - r * TLA[v], c=C[i, v].astype(int), n=np.full(len(i), 12.0), ceiling=Hc
    )


def axis(z):
    """Main direction of the outline of the closed room z (rad)."""
    P = np.c_[z * np.cos(LON), z * np.sin(LON)]
    e = np.roll(P, -1, 0) - P
    L = np.hypot(*e.T)
    a = np.arctan2(e[:, 1], e[:, 0])
    k = np.isfinite(L) & (L < 2.0)
    return float(np.angle((L[k] * np.exp(4j * a[k])).sum()) / 4)


def first(D, D2, HC):
    """First opening of every direction: distance, lower and upper edge (m), nan without one."""
    o = np.full((N, 3), np.nan, np.float32)
    M = D2 < D - 0.02
    for i in np.flatnonzero(M.any(1)):
        p = float(D2[i][M[i]].min())
        k = M[i] & (np.abs(D2[i] - p) < 0.02 * p + 0.02)
        z = HC - p * TLA[k]
        o[i] = p, z.min(), z.max()
    return o


def scene(seed):
    """One floor with its views and targets as a dict of arrays."""
    r = np.random.default_rng(seed)
    for _ in range(20):
        try:
            F = make(r)
        except ValueError:
            continue
        if F is None:
            continue
        HC, Hc = F["HC"], F["Hc"]
        D, C = cast(F)
        P = points(D, C, HC, Hc)
        if np.isfinite(reference.visible_end(P)[0]).sum() < 30:
            continue
        room, known = reference.closed_room(P)
        if known.sum() < 90:
            continue
        end, kind = reference.end_of_floor(P)
        behind, _ = cast(F, True)
        return dict(
            distance=np.minimum(D, 200.0).astype(np.float16),
            surface=C,
            opening=first(D, behind, HC),
            camera_height=np.float32(HC),
            ceiling_height=np.float32(Hc),
            closed_room=room.astype(np.float32),
            closed_room_known=known,
            end_of_floor=end.astype(np.float32),
            kind=kind,
            axis=np.float32(axis(room)),
            type=str(F["kind"]),
        )
    return None


if __name__ == "__main__":
    if len(sys.argv) != 4:
        sys.exit(__doc__)
    start, number, out = int(sys.argv[1]), int(sys.argv[2]), sys.argv[3]
    t = time.time()
    floors = [f for f in map(scene, range(start, start + number)) if f is not None]
    np.savez_compressed(out, **{k: np.stack([f[k] for f in floors]) for k in floors[0]})
    print(f"{len(floors)} floors in {time.time() - t:.0f} s")
