"""Extent of a fire on a construction floor, from the closed room and the stacks in it.

Implements Section 2.4 of the paper:

    Eq. (5)  heat release rate of a burning stack
    Eq. (6)  heat flux on another stack (point source)
    Eq. (7)  ignition distance
    Eq. (8)  temperature of the hot gas below the ceiling

and the three classes of the extent:

    one stack        no other stack receives the ignition flux
    several stacks   the fire spreads to other stacks
    whole room       the hot gas reaches the ignition temperature of the foam

Units are m, kW, kW/m2 and degrees Celsius. Positions are given on the floor plan with the
camera at the origin.

Usage:  python extent/extent.py data/scenes_66.json
"""

import json
import math
import sys
from dataclasses import dataclass, field

import numpy as np

RADIATIVE_FRACTION = 0.35
AMBIENT = 20.0  # deg C
FIRE_DURATION = 300.0  # s, early phase of the fire
CONCRETE = 1.33e-3 * 2300.0 * 0.9  # k rho c, kW2 s / (m4 K2)
DOORWAY = (0.8, 2.0)  # m, width and height of the smallest opening
AIR_LIMIT = 1050.0  # kW per m^(5/2), largest fire that an opening supplies with air
EXTENTS = ("no stored boards", "one stack", "several stacks", "whole room")


@dataclass(frozen=True)
class Material:
    """Burning and ignition of a stored board."""

    heat_release: float  # peak heat release rate per unit area, kW/m2
    ignition_flux: float  # kW/m2
    ignition_temperature: float  # deg C


# A stack of unknown material is assumed to be expanded polystyrene (EPS).
MATERIALS = {
    "EPS": Material(377.0, 15.0, 376.0),
    "PU": Material(337.0, 14.5, 370.0),
    "PIR": Material(74.0, 21.0, 445.0),
    "phenolic": Material(58.0, 30.0, 524.0),
}


@dataclass
class Stack:
    """Upright box around stored boards that stand on the floor."""

    x: float
    y: float
    yaw: float  # direction of the side `length`, rad
    length: float
    width: float
    height: float
    material: str = "EPS"

    @property
    def properties(self):
        return MATERIALS[self.material]

    @property
    def heat_release(self):
        """Heat release rate with the top and all four sides burning, Eq. (5)."""
        area = self.length * self.width + 2 * self.height * (self.length + self.width)
        return self.properties.heat_release * area

    @property
    def ignition_distance(self):
        """Distance from the centre at which the flux falls to the ignition flux, Eq. (7)."""
        flux = self.properties.ignition_flux
        return math.sqrt(RADIATIVE_FRACTION * self.heat_release / (4 * math.pi * flux))

    def axes(self):
        along = np.array([math.cos(self.yaw), math.sin(self.yaw)])
        return along, np.array([-along[1], along[0]])

    def corners(self):
        along, across = self.axes()
        half = self.length / 2 * along, self.width / 2 * across
        signs = ((1, 1), (-1, 1), (-1, -1), (1, -1))
        return np.array([[self.x, self.y] + s * half[0] + t * half[1] for s, t in signs])

    def distance_to(self, points):
        """Distance from points on the floor to the footprint (0 inside)."""
        along, across = self.axes()
        d = np.atleast_2d(points) - np.array([self.x, self.y])
        u = np.maximum(np.abs(d @ along) - self.length / 2, 0)
        v = np.maximum(np.abs(d @ across) - self.width / 2, 0)
        return np.hypot(u, v)


@dataclass
class Room:
    """Closed room with straight walls."""

    outline: np.ndarray  # corners on the floor plan, n x 2
    ceiling_height: float
    # Distance of the first wall or column in 360 directions, None where nothing was seen.
    # Direction i points to (cos t, -sin t) with t = -180 deg + i. Used to find out whether a
    # wall or a column stands between two stacks.
    wall_distance: np.ndarray = None
    axis: float = 0.0  # direction of the main walls, rad (used for the FDS grid only)

    def __post_init__(self):
        self.outline = np.asarray(self.outline, float)

    @property
    def floor_area(self):
        x, y = self.outline.T
        return abs(np.dot(x, np.roll(y, -1)) - np.dot(y, np.roll(x, -1))) / 2

    @property
    def perimeter(self):
        return np.hypot(*(np.roll(self.outline, -1, 0) - self.outline).T).sum()

    @property
    def surface(self):
        """Area of floor, ceiling and walls without the doorway, A_T in Eq. (8)."""
        walls = self.perimeter * self.ceiling_height
        return 2 * self.floor_area + walls - DOORWAY[0] * DOORWAY[1]


class Screens:
    """Walls and columns as cells of a grid, to test whether one stands between two stacks."""

    CELL = 0.2  # m
    JOIN = 1.5  # m, neighbouring points of a wall up to this distance apart are joined

    def __init__(self, wall_distance):
        self.cells = set()
        if wall_distance is None:
            return
        d = np.array([np.nan if v is None else v for v in wall_distance], float)
        t = np.linspace(-math.pi, math.pi, len(d), endpoint=False)
        points = np.c_[d * np.cos(t), -d * np.sin(t)]
        for a, b in zip(points, np.roll(points, -1, 0)):
            if not np.isfinite(a).all():
                continue
            gap = np.linalg.norm(b - a)
            if np.isfinite(gap) and gap <= self.JOIN:
                n = max(2, int(gap / 0.05) + 1)
                line = a + np.linspace(0, 1, n)[:, None] * (b - a)
            else:
                line = a[None]
            self.cells.update(map(tuple, np.floor(line / self.CELL).astype(int)))

    def between(self, a, b):
        """True if a wall or a column stands between the stacks a and b."""
        if not self.cells:
            return False
        start, end = np.array([a.x, a.y]), np.array([b.x, b.y])
        p = start + (end - start) * np.linspace(0, 1, 161)[:, None]
        p = p[(a.distance_to(p) > self.CELL) & (b.distance_to(p) > self.CELL)]
        return any(tuple(c) in self.cells for c in np.floor(p / self.CELL).astype(int))


def flux(source, target):
    """Heat flux of the burning stack `source` on the nearest side of `target`, Eq. (6)."""
    r = max(float(target.distance_to([source.x, source.y])[0]), 0.1)
    return RADIATIVE_FRACTION * source.heat_release / (4 * math.pi * r**2)


def opening(heat_release):
    """Worst-case opening A_o sqrt(h_o): just enough air for the fire, at least one doorway."""
    width, height = DOORWAY
    return max(width * height * math.sqrt(height), heat_release / AIR_LIMIT)


def gas_temperature(heat_release, surface, duration=FIRE_DURATION):
    """Temperature of the hot gas below the ceiling, Eq. (8)."""
    if heat_release <= 0:
        return AMBIENT
    h_k = math.sqrt(CONCRETE / duration)
    x = heat_release**2 / (h_k * surface * opening(heat_release))
    return AMBIENT + 6.85 * x ** (1 / 3)


@dataclass
class Extent:
    """Result of `predict`."""

    level: int  # index of EXTENTS
    group: list  # stacks that burn together and release the most heat
    heat_release: float  # of this group, kW
    gas_temperature: float  # above this group, deg C
    groups: list = field(default_factory=list)
    flux: np.ndarray = None  # flux of stack i on stack j, kW/m2

    @property
    def name(self):
        return EXTENTS[self.level]


def link(stacks, room):
    """Flux between all stacks and the groups of stacks that ignite each other."""
    n = len(stacks)
    screens = Screens(room.wall_distance)
    q = np.zeros((n, n))
    for i, a in enumerate(stacks):
        for j, b in enumerate(stacks):
            if i != j and not screens.between(a, b):
                q[i, j] = flux(a, b)
    limit = np.array([s.properties.ignition_flux for s in stacks])
    linked = (q >= limit[None, :]) | (q.T >= limit[:, None])

    groups, seen = [], set()
    for i in range(n):
        if i in seen:
            continue
        group, todo = [], [i]
        while todo:
            k = todo.pop()
            if k not in seen:
                seen.add(k)
                group.append(k)
                todo += list(np.flatnonzero(linked[k]))
        groups.append(sorted(int(k) for k in group))
    return q, groups


def predict(stacks, room):
    """Extent that a fire can reach if nobody intervenes. `stacks` are those in this room."""
    if not stacks:
        return Extent(0, [], 0.0, AMBIENT)
    q, groups = link(stacks, room)
    total = [sum(stacks[i].heat_release for i in g) for g in groups]
    worst = int(np.argmax(total))
    temperature = gas_temperature(total[worst], room.surface)
    level = 2 if max(map(len, groups)) > 1 else 1
    if temperature >= min(s.properties.ignition_temperature for s in stacks):
        level = 3
    return Extent(level, groups[worst], total[worst], temperature, groups, q)


def read(scene):
    """Room and stacks from one entry of data/scenes_66.json (`image` or `laser`)."""
    room = Room(
        scene["outline"],
        scene["ceiling_height"],
        scene.get("wall_distance"),
        scene.get("axis", 0.0),
    )
    keys = ("x", "y", "yaw", "length", "width", "height")
    stacks = [
        Stack(*(s[k] for k in keys), material=s.get("material", "EPS"))
        for s in scene["stacks"]
        if s.get("in_room", True)
    ]
    return room, stacks


def load(path):
    with open(path, encoding="utf-8") as f:
        return json.load(f)


if __name__ == "__main__":
    if len(sys.argv) != 2:
        sys.exit(__doc__)
    same = 0
    for name, scene in load(sys.argv[1]).items():
        image, laser = (predict(*reversed(read(scene[k]))) for k in ("image", "laser"))
        same += image.level == laser.level
        print(f"{name}  image: {image.name:17s} laser scan: {laser.name}")
    print(f"same extent in {same} scenes")
