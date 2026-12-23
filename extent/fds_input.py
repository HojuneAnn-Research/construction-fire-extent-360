"""Input of the Fire Dynamics Simulator (FDS) from the closed room and its stacks.

Implements Section 2.5 of the paper. The room, the stacks and the first burning stack are the
same as in extent.py, so the simulation tests the two limits of the classes:

    room      straight walls along the cells, flat ceiling, concrete of 0.2 m
    opening   one doorway 2.0 m high, as wide as the fire needs for its air, far from the
              first burning stack
    stacks    heat release rate of Eq. (5) on the top and the sides, t2 growth in 60 s, until
              the foam is used up
    ignition  the largest stack of the group with the highest heat release rate at t = 0; every
              other stack when the hottest point of its surface reaches 376 deg C

Usage:  python extent/fds_input.py data/scenes_66.json scene_08047 out
"""

import math
import os
import sys

import cv2
import numpy as np
from matplotlib.path import Path

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import extent as ex

MESHES = 5  # along the room, one per process
DOOR_HEIGHT = 2.0  # m
OUTSIDE = 1.0  # m of open air modelled in front of the doorway
FOAM_DENSITY = 32.0  # kg/m3
HEAT_OF_COMBUSTION = 25000.0  # kJ/kg
END = 300.0  # s

HEADER = """\
&HEAD CHID='{name}', TITLE='{title}' /
&TIME T_END={end:.0f}. /
&DUMP DT_SLCF=2., DT_HRR=1., DT_DEVC=1., {smoke} /
&MISC TMPA=20. /"""

MATERIALS = """\
&REAC FUEL='POLYSTYRENE', C=8., H=8., HEAT_OF_COMBUSTION=25000., SOOT_YIELD=0.164, CO_YIELD=0.060, RADIATIVE_FRACTION=0.35 /
&MATL ID='CONCRETE', CONDUCTIVITY=1.33, SPECIFIC_HEAT=0.9, DENSITY=2300. /
&MATL ID='EPS', CONDUCTIVITY=0.035, SPECIFIC_HEAT=1.3, DENSITY=32. /
&SURF ID='CONC', MATL_ID='CONCRETE', THICKNESS=0.2, COLOR='GRAY 70', DEFAULT=.TRUE. /"""


def smooth_number(n):
    """Next number with the factors 2, 3 and 5 only, as the pressure solver of FDS prefers."""
    while True:
        m = n
        for p in (2, 3, 5):
            while m % p == 0:
                m //= p
        if m == 1:
            return n
        n += 1


def runs(v):
    """Start and end of the runs of True in a vector."""
    d = np.diff(np.r_[0, np.asarray(v).astype(np.int8), 0])
    return list(zip(np.flatnonzero(d == 1), np.flatnonzero(d == -1)))


def rectangles(mask):
    """Few rectangles (i0, i1, j0, j1) that cover a mask of cells."""
    out, active = [], {}
    for j in range(mask.shape[1] + 1):
        r = set(runs(mask[:, j])) if j < mask.shape[1] else set()
        for k in [k for k in active if k not in r]:
            out.append((*k, active.pop(k), j))
        for k in r:
            active.setdefault(k, j)
    return out


class Model:
    """Cells of the room, the stacks and the doorway."""

    def __init__(self, room, stacks, dx=0.2, first=None):
        self.room, self.stacks, self.dx = room, stacks, dx
        self.result = ex.predict(stacks, room)
        self.heat = [s.heat_release for s in stacks]
        self.first = max(self.result.group, key=lambda i: self.heat[i]) if first is None else first
        self._axes()
        self._doorway()
        self._cells()
        self._burning_area()

    # The grid is turned along the walls and shifted so that cell edges pass through the faces
    # of the first burning stack.
    def _axes(self):
        room, dx, s = self.room, self.dx, self.stacks[self.first]
        w = room.outline

        def extent(yaw):
            c, k = math.cos(yaw), math.sin(yaw)
            q = w @ np.array([[c, -k], [k, c]])
            return q.min(0), q.max(0)

        yaw = room.axis
        a, b = extent(yaw)
        if b[0] - a[0] < b[1] - a[1]:
            yaw += math.pi / 2
            a, b = extent(yaw)
        c, k = math.cos(yaw), math.sin(yaw)
        self.yaw, self.rotation = yaw, np.array([[c, -k], [k, c]])
        turn = (s.yaw - yaw + math.pi / 4) % (math.pi / 2) - math.pi / 4
        self.aligned = abs(turn) < math.radians(8)
        along = abs(math.cos(yaw - s.yaw)) > 0.7
        size = np.array([s.length, s.width] if along else [s.width, s.length])
        self.first_cells = np.maximum(np.round(size / dx), 1).astype(int)
        self.first_corner = np.array([s.x, s.y]) @ self.rotation - self.first_cells * dx / 2
        self.base = self.first_corner - np.ceil((self.first_corner - a) / dx) * dx - dx
        self.n = np.ceil((b - self.base) / dx).astype(int) + 1
        self.nz = max(int(round(room.ceiling_height / dx)), 8)

    def _sample(self, nx, ny, origin):
        """Centres of the cells on the floor plan and whether they lie in the room."""
        x = origin[0] + (np.arange(nx) + 0.5) * self.dx
        y = origin[1] + (np.arange(ny) + 0.5) * self.dx
        p = np.stack(np.meshgrid(x, y, indexing="ij"), -1) @ self.rotation.T
        w = self.room.outline
        inside = Path(np.vstack([w, w[:1]]), closed=True).contains_points(p.reshape(-1, 2))
        return inside.reshape(nx, ny), p

    def _doorway(self):
        """Doorway on the side of the grid where the room is close to it and far from the fire."""
        dx = self.dx
        floor, _ = self._sample(*self.n, self.base)
        self.door_height = int(round(DOOR_HEIGHT / dx))
        self.outside = int(round(OUTSIDE / dx))
        width = max(0.8, ex.opening(self.result.heat_release) / DOOR_HEIGHT**1.5)
        self.door_width = int(math.ceil(width / dx - 1e-6))
        fire = (self.first_corner + self.first_cells * dx / 2 - self.base) / dx
        best = None
        for tolerance in (4, 8, 14, 24):
            for side in range(4):
                if best is not None and best[-1] != tolerance:
                    break
                g = floor if side < 2 else floor.T
                g = g if side % 2 == 0 else g[::-1]
                depth = np.where(g.any(0), g.argmax(0), 9999)  # first floor cell of every row
                for j in range(len(depth) - self.door_width + 1):
                    v = depth[j : j + self.door_width]
                    if v.max() > v.min() + tolerance or v.min() > 900:
                        continue
                    p = np.array([v.min(), j + self.door_width / 2.0])
                    p = p if side % 2 == 0 else np.array([g.shape[0] - v.min(), p[1]])
                    p = p if side < 2 else p[::-1]
                    distance = math.hypot(*(p - fire)) * dx
                    score = min(distance, 6.0) - 1.5 * v.min() * dx - 0.2 * (v.max() - v.min())
                    if best is None or score > best[0]:
                        best = (score, side, j, int(v.max()), tolerance)
        _, self.side, self.door_start, self.door_depth, _ = best

    def _cells(self):
        dx, (n0, n1) = self.dx, self.n
        low, high = [0, 0], [0, 0]  # cells added before and after the room
        (low if self.side % 2 == 0 else high)[0 if self.side < 2 else 1] = self.outside
        nx = smooth_number(math.ceil((n0 + low[0] + high[0]) / MESHES)) * MESHES
        ny = smooth_number(int(n1 + low[1] + high[1]))
        # spare cells go to the side without the doorway
        if self.side == 1:
            low[0] += nx - (n0 + low[0] + high[0])
        if self.side == 3:
            low[1] += ny - (n1 + low[1] + high[1])
        self.nx, self.ny = nx, ny
        self.origin = self.base - np.array(low) * dx
        self.floor, p = self._sample(nx, ny, self.origin)

        # stacks: the first one is drawn parallel to the cells if it is turned by less than 8 deg
        self.owner = -np.ones((nx, ny), int)
        self.top = np.zeros((nx, ny), int)
        solid = ~self.floor
        order = [self.first] + [i for i in np.argsort(self.heat)[::-1] if i != self.first]
        for k in order:
            s = self.stacks[k]
            gap = np.hypot(p[..., 0] - s.x, p[..., 1] - s.y)
            if k == self.first and self.aligned:
                i, j = np.round((self.first_corner - self.origin) / dx).astype(int)
                cells = np.zeros((nx, ny), bool)
                cells[i : i + self.first_cells[0], j : j + self.first_cells[1]] = True
            else:
                box = ex.Stack(s.x, s.y, s.yaw, max(s.length, dx), max(s.width, dx), s.height)
                cells = box.distance_to(p.reshape(-1, 2)).reshape(nx, ny) < 1e-6
                if not cells.any():
                    cells[np.unravel_index(gap.argmin(), gap.shape)] = True
            cells &= self.owner < 0
            if not cells.any():  # hidden in another stack: the nearest free cell
                free = np.where((self.owner < 0) & self.floor, gap, np.inf)
                cells[np.unravel_index(free.argmin(), free.shape)] = True
            self.owner[cells] = k
            self.top[cells] = max(1, int(round(s.height / dx)))
            solid[cells] = False
        z = np.arange(self.nz)
        stack = (self.owner >= 0)[..., None] & (z < self.top[..., None])
        self.solid = np.repeat(solid[..., None], self.nz, 2) | stack

        # doorway and the open air in front of it
        across = self.side >= 2
        solid = self.solid.transpose(1, 0, 2) if across else self.solid
        owner = self.owner.T if across else self.owner
        self.door_start += low[0] if across else low[1]
        j = np.arange(solid.shape[1])
        a, b, out = self.door_start, self.door_start + self.door_width, self.outside
        near, door = (j >= a - out) & (j < b + out), (j >= a) & (j < b)
        opened = np.zeros(solid.shape, bool)
        through = out + self.door_depth + 1
        if self.side % 2 == 0:
            opened[out:through][:, door, : self.door_height] = True
        else:
            opened[-through:-out][:, door, : self.door_height] = True
        opened &= (owner < 0)[..., None]
        if self.side % 2 == 0:
            opened[:out][:, near] = True
        else:
            opened[-out:][:, near] = True
        solid[opened] = False
        self.wall = self.solid & ~stack

    def _burning_area(self):
        """Area of the free faces of every stack, over which its heat release rate is spread."""
        z = np.arange(self.nz)
        padded = np.pad(self.solid, 1)
        self.area = np.zeros(len(self.stacks))
        for k in range(len(self.stacks)):
            cells = (self.owner == k)[..., None] & (z < self.top[..., None])
            for axis, step in ((0, 1), (0, -1), (1, 1), (1, -1), (2, 1)):
                beside = np.roll(padded, -step, axis)[1:-1, 1:-1, 1:-1]
                self.area[k] += (cells & ~beside).sum() * self.dx**2

    def free_places(self, most=9):
        """Cells spread over the free floor, 1 m from walls and stacks where possible."""
        free = self.floor & (self.owner < 0)
        distance = cv2.distanceTransform(free.astype(np.uint8), cv2.DIST_L2, 5) * self.dx
        for limit in (1.0, 0.6, 0.3):
            cells = np.argwhere(distance >= limit)
            if len(cells) >= most:
                break
        if not len(cells):
            return []
        places = [cells[distance[tuple(cells.T)].argmax()]]
        while len(places) < min(most, len(cells)):
            gap = np.min([np.hypot(*(cells - q).T) for q in places], 0)
            places.append(cells[gap.argmax()])
        return places

    # ------------------------------------------------------------------ text of the input
    def lines(self, name, title="", end=END, smoke=False):
        out = HEADER.format(
            name=name,
            title=title or name,
            end=end,
            smoke="DT_SMOKE3D=0.5" if smoke else "SMOKE3D=.FALSE.",
        ).split("\n")
        dx, nx, ny, nz = self.dx, self.nx, self.ny, self.nz
        for k in range(MESHES):
            a, b = k * nx // MESHES * dx, (k + 1) * nx // MESHES * dx
            out.append(
                f"&MESH IJK={nx // MESHES},{ny},{nz}, "
                f"XB={a:.3f},{b:.3f},0.000,{ny * dx:.3f},0.000,{nz * dx:.3f} /"
            )
        out += MATERIALS.split("\n")
        for k in range(len(self.stacks)):
            out += self._burning(k)
        for k0, k1 in ((0, min(self.door_height, nz)), (min(self.door_height, nz), nz)):
            if k1 > k0:  # walls below and above the top of the doorway
                for r in rectangles(self.wall[:, :, k0]):
                    out.append(f"&OBST XB={self._box(r, k0, k1)}, SURF_ID='CONC' /")
        for k in range(len(self.stacks)):
            out += self._stack(k)
        out.append(self._open_side())
        return out + self._devices() + ["&TAIL /"]

    def _box(self, r, k0, k1):
        return ",".join(f"{v * self.dx:.2f}" for v in (*r, k0, k1))

    def _burning(self, k):
        """Growth with the square of time to the full rate in 60 s, until the foam is used up."""
        s = self.stacks[k]
        mass = FOAM_DENSITY * s.length * s.width * s.height
        used = max(mass * HEAT_OF_COMBUSTION / self.heat[k] + 40.0, 90.0)
        ramp = [(6 * i, (i / 10) ** 2) for i in range(11)] + [(used, 1.0), (used + 30, 0.0)]
        out = [f"&RAMP ID='R{k}', T={t:.0f}., F={f:.4f} /" for t, f in ramp]
        colour = "RED" if k == self.first else "ORANGE"
        rate = self.heat[k] / max(self.area[k], 1e-6)
        out.append(
            f"&SURF ID='S{k}', MATL_ID='EPS', THICKNESS=0.05, BACKING='INSULATED', "
            f"HRRPUA={rate:.1f}, RAMP_Q='R{k}', COLOR='{colour}' /"
        )
        return out

    def _stack(self, k):
        """Solid cells of a stack with its burning faces."""
        out = []
        colour = "RED" if k == self.first else "ORANGE"
        ignition = "" if k == self.first else f", DEVC_ID='IG_{k}'"
        cells, top = self.owner == k, int(self.top[self.owner == k].max())
        for r in rectangles(cells):
            out.append(f"&OBST XB={self._box(r, 0, top)}, SURF_ID='CONC', COLOR='{colour}' /")
            out.append(f"&VENT XB={self._box(r, top, top)}, SURF_ID='S{k}'{ignition} /")
        full = self.solid.all(2)
        beside = np.where(self.solid[:, :, 0], np.where(full, self.nz, self.solid.sum(2)), 0)
        for axis, step in ((0, 1), (0, -1), (1, 1), (1, -1)):
            height = np.roll(np.pad(beside, 1), -step, axis)[1:-1, 1:-1]
            free = np.where(cells & (height < top), height, -1)
            for z in np.unique(free[free >= 0]):
                m = free == z if axis == 0 else (free == z).T
                for i in np.flatnonzero(m.any(1)):
                    face = i + (1 if step > 0 else 0)
                    for a, b in runs(m[i]):
                        r = (face, face, a, b) if axis == 0 else (a, b, face, face)
                        box = self._box(r, z, top)
                        out.append(f"&VENT XB={box}, SURF_ID='S{k}'{ignition} /")
        return out

    def _open_side(self):
        dx, across = self.dx, self.side >= 2
        a = max((self.door_start - self.outside) * dx, 0.0)
        b = (self.door_start + self.door_width + self.outside) * dx
        b = min(b, (self.nx if across else self.ny) * dx)
        at = 0.0 if self.side % 2 == 0 else (self.ny if across else self.nx) * dx
        plane = (
            f"{a:.2f},{b:.2f},{at:.2f},{at:.2f}" if across else f"{at:.2f},{at:.2f},{a:.2f},{b:.2f}"
        )
        return f"&VENT XB={plane},0.00,{self.nz * dx:.2f}, SURF_ID='OPEN' /"

    def _devices(self):
        """Hot layer at the free places, every stack, and the gas in the doorway."""
        dx, nx, ny, top, out = self.dx, self.nx, self.ny, self.nz * self.dx, []
        for q, (i, j) in enumerate(self.free_places()):
            x, y = (i + 0.5) * dx, (j + 0.5) * dx
            line = f"XB={x:.2f},{x:.2f},{y:.2f},{y:.2f},0.00,{top:.2f}"
            out += [
                f"&DEVC ID='UT_{q}', QUANTITY='UPPER TEMPERATURE', {line} /",
                f"&DEVC ID='LH_{q}', QUANTITY='LAYER HEIGHT', {line} /",
                f"&DEVC ID='TC_{q}', QUANTITY='TEMPERATURE', XYZ={x:.2f},{y:.2f},{top - 0.3:.2f} /",
                f"&DEVC ID='TP_{q}', QUANTITY='TEMPERATURE', XYZ={x:.2f},{y:.2f},1.50 /",
                f"&DEVC ID='FF_{q}', QUANTITY='GAUGE HEAT FLUX', XYZ={x:.2f},{y:.2f},0.00, IOR=3 /",
            ]
        domain = f"XB=0.00,{nx * dx:.2f},0.00,{ny * dx:.2f},0.00,{top:.2f}"
        hottest = "QUANTITY='WALL TEMPERATURE', SPATIAL_STATISTIC='MAX'"
        n = range(len(self.stacks))
        for k in n:
            at = f"SURF_ID='S{k}', {domain}"
            out += [
                f"&DEVC ID='QS_{k}', QUANTITY='HRRPUA', SPATIAL_STATISTIC='SURFACE INTEGRAL', {at} /",
                f"&DEVC ID='HF_{k}', QUANTITY='GAUGE HEAT FLUX', SPATIAL_STATISTIC='MAX', {at} /",
                f"&DEVC ID='TS_{k}', {hottest}, {at} /",
            ]
        for k in n:
            if k != self.first:
                limit = self.stacks[k].properties.ignition_temperature
                at = f"SURF_ID='S{k}', {domain}, SETPOINT={limit:.0f}."
                out.append(f"&DEVC ID='IG_{k}', {hottest}, {at} /")
        out += [
            f"&SLCF PBZ={top - 0.3:.2f}, QUANTITY='TEMPERATURE' /",
            "&SLCF PBZ=1.50, QUANTITY='TEMPERATURE' /",
            "&SLCF PBZ=1.50, QUANTITY='VISIBILITY' /",
        ]
        # gas that leaves through the doorway, in its top cells: middle, quarter, three quarters
        across, w = self.side >= 2, self.door_width
        row = self.outside if self.side % 2 == 0 else (ny if across else nx) - 1 - self.outside
        for i, q in enumerate((w // 2, w // 4, 3 * w // 4)):
            cell = (self.door_start + q, row) if across else (row, self.door_start + q)
            x, y, z = ((c + 0.5) * dx for c in (*cell, self.door_height - 1))
            out.append(f"&DEVC ID='TD_{i}', QUANTITY='TEMPERATURE', XYZ={x:.2f},{y:.2f},{z:.2f} /")
        return out


def write(path, room, stacks, title="", dx=0.2, end=END, smoke=False):
    """Write one FDS input file and return the model."""
    model = Model(room, stacks, dx)
    name = os.path.splitext(os.path.basename(path))[0]
    os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
    with open(path, "w", encoding="ascii", newline="\n") as f:
        f.write("\n".join(model.lines(name, title, end, smoke)) + "\n")
    return model


if __name__ == "__main__":
    if len(sys.argv) < 4:
        sys.exit(__doc__)
    room, stacks = ex.read(ex.load(sys.argv[1])[sys.argv[2]]["image"])
    model = write(os.path.join(sys.argv[3], sys.argv[2] + ".fds"), room, stacks, sys.argv[2])
    r = model.result
    print(f"{sys.argv[2]}: {r.name}, {r.heat_release / 1000:.1f} MW, {r.gas_temperature:.0f} deg C")
    print(f"{model.nx} x {model.ny} x {model.nz} cells of {model.dx} m")
