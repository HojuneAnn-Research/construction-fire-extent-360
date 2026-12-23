"""Training of the room network on synthetic floors (Section 2.2 of the paper).

The floors come from synthetic_floors.py. Their depth maps and labels receive errors of the size and
shape that the depth networks and SAM 3 show on the laser scans of the development sites, so the
network is trained without a photograph or a scan. The three released networks were trained on
32,000 floors, for 6000 steps with ten floors each, on one graphics card (seeds 0, 1 and 2).

Usage:  python room/training.py out.pt floors_*.npz --seed 0
"""

import argparse
import math
import os
import time

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

import network
import plan
import reference
import surfaces as S
from network import CEILING, COLUMN, DOOR, FLOOR, WALL, WINDOW

N, ROWS = plan.DIRECTIONS, network.ROWS
LEVEL, HIGHEST = 0.85, 4.5  # upper level: share of the ceiling height, highest value (m)
FAR = (math.log(plan.NEAREST), math.log(plan.FARTHEST))

# errors of the depth maps (PanDA, DAP, DA2) at bare walls of the development scans: offset, slope
# beyond
# 5 m and slope below 2.5 m for each of the three maps, one row per scan
DEPTH_ERRORS = os.path.join(os.path.dirname(os.path.abspath(__file__)), "depth_errors.npy")

ERRORS = dict(
    labels=(0.0, 1.0),  # share of the plan with errors of the labels, drawn between these values
    field=(0.4, 1.0),  # size of the smooth errors of the depth maps, drawn between these values
    blur=0.35,  # probability that a depth map is blurred, twice
    far=(0.8, 1.0, 1.0),  # share of the error that grows with the distance, for each map
)


def between(limits, x):
    """Value between two limits for x between 0 and 1."""
    return limits[0] + (limits[1] - limits[0]) * x


def level(normal):
    """Turns a normal field into one with equal shares between 0 and 1."""
    return 0.5 * (1 + torch.erf(normal / 2**0.5))


class SyntheticFloors:
    """Synthetic floors, kept in the main memory. `batch` moves some of them to the device and
    gives their depth maps and labels the errors of the real ones, in the form of network.Cues."""

    def __init__(self, files, device="cpu"):
        files = [np.load(f) for f in files]
        get = lambda k: torch.from_numpy(np.concatenate([f[k] for f in files]))
        move = lambda k: get(k).to(device)
        self.device = device
        self.true_distance, self.surface = get("distance"), get("surface")
        self.camera_height, self.ceiling_height = move("camera_height"), move("ceiling_height")
        self.opening = move("opening")  # first opening of every direction: distance, foot, top
        self.closed, self.known = move("closed_room"), move("closed_room_known")
        self.end, self.kind, self.axis = move("end_of_floor"), move("kind").long(), move("axis")
        self.n = len(self.camera_height)
        self.wall_errors = torch.tensor(np.load(DEPTH_ERRORS), device=device)
        self.exact = torch.zeros(256, dtype=torch.long, device=device)  # label without errors
        self.exact[[S.WALL, S.DRYWALL, S.PARAPET, S.WINDOW, S.PANEL]] = network.WALL
        self.exact[S.COLUMN] = network.COLUMN
        self.exact[S.FLOOR], self.exact[S.CEILING] = network.FLOOR, network.CEILING
        network.Cues.constants(self)
        parts = [torch.arange(a, min(a + 64, self.n)) for a in range(0, self.n, 64)]
        self.upper = torch.cat([self.upper_end(i) for i in parts])

    # random numbers on the device
    def uniform(self, *shape):
        return torch.rand(*shape, device=self.device)

    def normal(self, *shape):
        return torch.randn(*shape, device=self.device)

    def each_map(self, values):
        """One value for each of the three depth maps."""
        return torch.tensor(values, device=self.device)[None, :, None, None]

    def field(self, n, maps, nodes, rows):
        """Smooth random fields with nodes x rows support points and the standard deviation 1."""
        x = F.pad(self.normal(n, maps, nodes, rows), (0, 0, 2, 2), mode="circular")
        k = N // nodes
        size = ((nodes + 4) * k, ROWS)
        y = F.interpolate(x, size=size, mode="bicubic", align_corners=False)
        y = y[:, :, 2 * k : 2 * k + N]
        return y / y.flatten(2).std(2)[:, :, None, None].clamp(min=0.2)

    def upper_end(self, i):
        """Distance of the first wall or beam at the upper level."""
        D, C = self.true_distance[i].to(self.device).float(), self.surface[i].to(self.device).long()
        i = i.to(self.device)
        ceiling = self.ceiling_height[i][:, None, None]
        height = (self.camera_height[i][:, None, None] - D * self.slope) / ceiling
        upper = (HIGHEST / ceiling).clamp(max=LEVEL)
        solid = torch.zeros(256, dtype=torch.bool, device=self.device)
        solid[list(reference.UPPER_WALL)] = True
        hit = solid[C] & ((height - upper).abs() <= 0.022 + 0.004 * D / ceiling)
        hit = hit & (self.slope > -math.tan(math.radians(80.0)))
        t = torch.where(hit, D, torch.full_like(D, math.inf)).min(2)[0]
        return torch.where(torch.isfinite(t), t, torch.full_like(t, math.nan))

    def depth_maps(self, D, C, i):
        """The three depth maps of floors with the true distances D and the surfaces C."""
        n = len(i)
        # long distances are compressed
        limit = torch.exp(math.log(70.0) + self.uniform(n, 3, 1, 1))
        x = torch.log(D[:, None] / torch.sqrt(1 + (D[:, None] / limit) ** 4) ** 0.5)

        # an opening is read as a wall, more often by one map than by all three
        front, foot, top = self.opening[i][:, :, None].unbind(3)
        height = self.camera_height[i][:, None, None] - front * self.slope
        inside = (D > front) & (height >= foot - 0.05) & (height <= top + 0.05)
        shut = torch.where(inside, front, D)
        q = 0.45**0.5 * self.field(n, 1, 30, 4) + 0.55**0.5 * self.field(n, 3, 30, 4)
        q = q[..., ROWS // 2 : ROWS // 2 + 1]
        wrong = q > self.each_map([1.5, 2.4, 2.0]) - 1.3 * self.uniform(n, 3, 1, 1)
        x = torch.where(wrong, torch.log(shut)[:, None], x)

        # smooth errors of three sizes, partly the same in all maps
        e = 0.0
        for nodes, rows, size in ((90, 64, 0.02), (30, 20, 0.03), (8, 5, 0.035)):
            common, own = self.field(n, 1, nodes, rows), self.field(n, 3, nodes, rows)
            e = e + size * (0.45**0.5 * common + 0.55**0.5 * own)
        k = torch.exp(0.45 * self.normal(n, 3, 1, 1))
        k = torch.where(self.uniform(n, 3, 1, 1) < 0.15, 2.5 * k, k)
        k = k * between(ERRORS["field"], self.uniform(n, 1, 1, 1))
        e = e * k * self.each_map([1.0, 0.6, 0.9])

        # errors at bare walls, as on the development scans
        mean = self.wall_errors.mean(0)
        drawn = self.wall_errors[torch.randint(len(self.wall_errors), (n,), device=self.device)]
        w = (mean + (drawn - mean) * (1 + 0.2 * self.normal(n, 1))).view(n, 3, 3)
        w = w + torch.tensor([0.015, 0.04, 0.04], device=self.device) * self.normal(n, 3, 3)
        offset, far, near = w[:, :, :, None].unbind(2)
        far = far[..., None] * self.each_map(ERRORS["far"]) + self.each_map([0.0, 0.03, 0.03])
        far = far * F.relu(torch.log(D / 5.0))[:, None]
        wall = offset[..., None] + near[..., None] * F.relu(torch.log(2.5 / D))[:, None]
        flat = ((C == S.FLOOR) | (C == S.CEILING))[:, None]
        on_flat = 0.35 * e + 0.15 * wall + self.each_map([0.9, 0.6, 0.35]) * far
        y = x + torch.where(flat, on_flat, e + wall + far)
        y = y + 0.03 * (C == S.FLOOR)[:, None] * self.uniform(n, 1, 1, 1)

        # blur
        for _ in range(2):
            blurred = self.uniform(n, 3, 1, 1) < ERRORS["blur"]
            b = (torch.roll(y, 1, 2) + 2 * y + torch.roll(y, -1, 2)) / 4
            b = F.pad(b, (1, 1, 0, 0), mode="replicate")
            y = torch.where(blurred, (b[..., :-2] + 2 * b[..., 1:-1] + b[..., 2:]) / 4, y)

        # patches that are read too near
        patch = self.field(n, 3, 30, 20)
        patch = patch > self.each_map([1.35, 2.1, 2.3]) + 0.9 * self.uniform(n, 3, 1, 1)
        y = torch.where(patch, y - 0.45 * self.uniform(n, 3, 1, 1) - 0.1, y)
        return torch.exp(y)

    def names(self, C, D, i):
        """Labels that SAM 3 gives to the surfaces C at the distances D.

        Shares and spread are those of the development sites. Parts without a label form patches,
        and there are more of them far away and behind the end of the room."""
        n = len(i)
        ceiling = self.ceiling_height[i][:, None, None]
        height = self.camera_height[i][:, None, None] - D * self.slope
        end = torch.nan_to_num(self.closed[i], 1e9)[:, :, None]

        def rise(*points):
            """Share that grows with the distance, linear between the points."""
            share = torch.zeros_like(D)
            for (x0, y0), (x1, y1) in zip(points[:-1], points[1:]):
                share += (y1 - y0) * ((D - x0) / (x1 - x0)).clamp(0, 1)
            return share

        behind = (D > 1.1 * end).float()
        floor = rise((3.0, 0.0), (8.0, 0.08), (14.0, 0.23), (25.0, 0.58)) + 0.2 * behind
        above = rise((3.0, 0.0), (4.5, 0.05), (8.0, 0.22), (14.0, 0.5), (25.0, 0.7)) + 0.15 * behind
        wall = rise((6.0, 0.0), (14.0, 0.15), (25.0, 0.3)) + 0.1 * behind

        # one random value per scene
        u = lambda low=0.0, high=1.0: low + (high - low) * self.uniform(n, 1, 1)
        about = lambda mean, spread: mean + spread * self.normal(n, 1, 1)
        share = lambda median, spread: (median * torch.exp(about(0.0, spread))).clamp(0.002, 0.95)
        sometimes = lambda p, value: torch.where(u() < p, value, torch.zeros_like(value))

        # two fields of patches: where the label is missing, and where it is another one
        missing = 0.8**0.5 * self.field(n, 1, 30, 20) + 0.2**0.5 * self.field(n, 1, 90, 64)
        other = 0.7**0.5 * self.field(n, 1, 8, 5) + 0.3**0.5 * self.field(n, 1, 90, 64)
        missing, other = level(missing[:, 0]), level(other[:, 0])
        labels = torch.zeros_like(C)

        def give(surface, none, others, usual):
            """Label of a surface: none for the share `none`, one of `others` [(share, label)],
            or the usual one."""
            nonlocal labels
            label, start = torch.full_like(C, usual), 0.0
            for part, name in others:
                label = torch.where((other >= start) & (other < start + part), name, label)
                start = start + part
            labels = torch.where(C == surface, torch.where(missing < none, 0, label), labels)

        low, high = height < 0.2, height > ceiling - 0.35
        nearest = torch.where(low, FLOOR, torch.where(high, CEILING, 0))
        hanging = torch.where(height > ceiling - 1.0, CEILING, 0)
        door = torch.where(u() < 0.5, WALL + DOOR, DOOR)
        column = WALL + COLUMN
        give(
            S.WALL,
            share(0.05, 1.35) + wall,
            [(sometimes(0.1, u(0.2, 1.0)), column), (sometimes(0.08, u(0.05, 0.6)), door)],
            WALL,
        )
        give(
            S.DRYWALL,
            share(0.05, 1.4) + 1.3 * wall,
            [(sometimes(0.8, u(0.0, 0.9)), door), (sometimes(0.06, u(0.1, 0.6)), column)],
            WALL,
        )
        give(S.FLOOR, share(0.03, 1.1) + floor, [], FLOOR)
        give(S.CEILING, share(0.013, 1.1) + 0.6 * above, [], CEILING)
        give(S.GOODS, about(0.76, 0.12).clamp(0.35, 0.97), [(0.5, nearest), (0.27, WALL)], DOOR)
        give(S.COLUMN, share(0.2, 0.95), [(sometimes(0.25, u(0.05, 0.6)), WALL)], COLUMN)
        as_ceiling = lambda: torch.where(u() < 0.75, u(0.7, 1.0), u(0.0, 0.3))
        give(S.BEAM, u(0.05, 1.0), [(as_ceiling(), CEILING)], WALL)
        give(S.POST, about(0.52, 0.25).clamp(0.08, 0.97), [(0.85, hanging)], WALL)
        give(S.STAIRS, u(0.5, 1.0), [(0.5, FLOOR), (0.3, DOOR)], WALL)
        give(S.WINDOW, about(0.94, 0.05).clamp(0.7, 1.0), [], WALL)
        give(S.PANEL, about(0.94, 0.05).clamp(0.7, 1.0), [], WALL)
        give(S.PARAPET, share(0.35, 0.7), [(0.08, DOOR)], WALL)
        give(S.NOTHING, about(0.9, 0.1).clamp(0.5, 1.0), [], WALL)
        return labels

    def edges(self, labels, camera):
        """Edges as they are read from the labels of a panorama (floor_edge ... wall_top in
        network.Cues)."""
        n, big = len(labels), 10**6
        step, half = math.pi / ROWS, ROWS // 2
        row = torch.arange(ROWS, device=self.device)
        latitude = network.LATITUDE.to(self.device)
        nan = torch.full((n, N), math.nan, device=self.device)
        has = lambda bits: (labels & bits) > 0
        three = lambda m: m & torch.roll(m, 1, 2) & torch.roll(m, 2, 2)
        in_row = lambda: (self.uniform(n, N) - 0.2 * self.normal(n, N)) * step

        # end of the floor and of the ceiling: three rows of the label
        floor, ceiling = has(FLOOR), has(CEILING)
        floor[..., :half] = False
        ceiling[..., half:] = False
        first = torch.where(three(floor), row - 2, big).min(2)[0]
        last = torch.where(three(ceiling), row, -1).max(2)[0]
        angle = (latitude[first.clamp(max=ROWS - 1)] - in_row()).clamp(min=1e-3)
        floor_edge = torch.where(first < big, camera[:, None] / torch.tan(angle), nan)
        angle = (-latitude[last.clamp(min=0)] - in_row()).clamp(min=1e-3)
        ceiling_edge = torch.where(last >= 0, angle, nan)

        def beyond(edge, direction):
            """What the seven rows beyond an edge show: 2 wall, 3 window, 4 door, 5 column, 6
            ceiling, 7 floor, 1 nothing of these."""
            k = edge[:, :, None] + direction * torch.arange(1, 8, device=self.device)
            seen = labels.gather(2, k.clamp(0, ROWS - 1))
            part = lambda bits: ((seen & bits) > 0).float().mean(2)
            wall, column, window, door = map(part, (WALL, COLUMN, WINDOW, DOOR))
            what = torch.where(part(FLOOR) >= 0.4, 7, 1)
            what = torch.where(part(CEILING) >= 0.4, 6, what)
            opening = torch.where(window >= door, 3, 4)
            solid = torch.where(wall >= torch.maximum(window, door), 2, opening)
            what = torch.where(part(WALL | WINDOW | DOOR) >= 0.4, solid, what)
            return torch.where((column >= 0.4) & (column >= wall - 0.2), 5, what)

        floor_beyond = torch.where(first < big, beyond(first.clamp(max=ROWS - 1), -1), 0)
        ceiling_beyond = torch.where(last >= 0, beyond(last.clamp(min=0), 1), 0)

        # first wall below the ceiling: at least four rows, at most 16 degrees below the ceiling
        ceiling, row = ceiling[..., :half], row[:half]
        wall = has(WALL | COLUMN | WINDOW | DOOR)[..., :half] & ~ceiling
        moved = lambda k: torch.roll(wall, k, 2)
        wall = wall | (moved(1) & moved(-1)) | (moved(1) & moved(-2)) | (moved(2) & moved(-1))
        four = wall & moved(-1) & moved(-2) & moved(-3)
        four[..., -3:] = False
        begin = four & ~torch.roll(four, 1, 2)
        above = torch.where(ceiling, row, -big).cummax(2)[0]
        slope = torch.tan(-latitude[:half])
        near = (row - above <= int(16.0 / 180 * ROWS)) & (above >= 0)
        near = near & (slope >= 0.6 * slope[above.clamp(min=0)].clamp(max=28.6))
        top = torch.where(begin & near, row, big).min(2)[0]
        found, top = top < big, top.clamp(max=half - 1)
        end = torch.where(wall, big, row).flip(2).cummin(2)[0].flip(2).clamp(max=half)
        end = end.gather(2, top[:, :, None])[:, :, 0]
        above = above.gather(2, top[:, :, None])[:, :, 0].clamp(min=0)
        wall_top = [-latitude[above], 0.5 * step - latitude[top], (end - top) * step]
        wall_top = torch.rad2deg(torch.stack(wall_top, 2)) + 0.1 * self.normal(n, N, 3)
        wall_top = torch.where(found[:, :, None], wall_top, nan[:, :, None])
        return floor_edge, floor_beyond, ceiling_edge, ceiling_beyond, wall_top

    def batch(self, i):
        """Cues of the floors i as they would be read from an image, and the targets."""
        n, j = len(i), i.cpu()
        C = self.surface[j].to(self.device, non_blocking=True).long()
        D = self.true_distance[j].to(self.device, non_blocking=True).float().clamp(0.2, 150.0)
        D = torch.where(C == S.NOTHING, 12.0 + 48.0 * self.uniform(n, 1, 1), D)
        cues = network.Cues.__new__(network.Cues)
        cues.device = self.device
        cues.distance = self.depth_maps(D, C, i)

        # labels, moved by a pixel here and there; a part of the plan has the exact labels
        across = (0.55 * self.field(n, 1, 90, 64)[:, 0]).round().long()
        along = (0.5 * self.field(n, 1, 90, 64)[:, 0]).round().long()
        across = (torch.arange(N, device=self.device)[:, None] + across) % N
        along = (torch.arange(ROWS, device=self.device) + along).clamp(0, ROWS - 1)
        C = C.flatten(1).gather(1, (across * ROWS + along).flatten(1)).view(n, N, ROWS)
        labels = self.names(C, D, i)
        wrong = level(self.field(n, 1, 30, 20)[:, 0]) < between(
            ERRORS["labels"], self.uniform(n, 1, 1)
        )
        labels = torch.where(wrong | (C == S.GOODS), labels, self.exact[C])
        labels[..., network.VISIBLE :] = 0
        cues.labels = labels

        # height of the ceiling: 1.5 %, far off in one of twenty scenes
        cues.camera_height = self.camera_height[i]
        ceiling = self.ceiling_height[i] * (1 + 0.015 * self.normal(n))
        rare = self.uniform(n) < 0.05
        ceiling = torch.where(rare, ceiling * (0.85 + 0.35 * self.uniform(n)), ceiling)
        cues.ceiling_height = torch.maximum(ceiling, cues.camera_height + 0.3)

        edges = self.edges(labels, cues.camera_height)
        cues.floor_edge, cues.floor_beyond, cues.ceiling_edge, cues.ceiling_beyond = edges[:4]
        cues.wall_top, cues.axis = edges[4], self.axis[i]
        cues.closed, cues.known, cues.upper = self.closed[i], self.known[i], self.upper[i]
        cues.end, cues.kind = self.end[i], self.kind[i]
        cues.constants()
        return cues


def random_change(n, device, rng, kmin=0.85, kmax=1.2, noise=0.01, drop=0.15):
    """Random change of a batch: rotation, mirror, stretch of the floor along the two main
    directions of the room, scale of each depth map, and depth maps left out."""
    u = lambda *shape: torch.tensor(rng.random(shape), dtype=torch.float32, device=device)
    stretch = lambda: torch.exp(math.log(kmin) + u(n) * math.log(kmax / kmin))
    keep = (u(n, 3) > drop).float()
    keep[keep.sum(1) == 0] = 1.0
    return dict(
        rot=u(n) * 2 * math.pi,
        flip=torch.where(u(n) < 0.5, -1.0, 1.0),
        kx=stretch(),
        ky=stretch(),
        eps=torch.tensor(rng.normal(0, noise, (n, 3)), dtype=torch.float32, device=device),
        keep=keep,
    )


def target(cues, i, change):
    """Log distance of the closed room, of the end of the visible floor and of the wall at the
    upper level in the changed scene, each with the directions in which it is known."""
    q, stretch = network.view(cues, i, change)
    a = q.floor().long() % N
    b, f, near = (a + 1) % N, q - q.floor(), q.round().long() % N

    def at(v):
        """Value between two directions, unless there is a step between them."""
        v = torch.nan_to_num(v, 1.0).clamp(min=0.05)
        x, y = v.gather(1, a), v.gather(1, b)
        z = torch.where((x / y).log().abs() < 0.15, (1 - f) * x + f * y, v.gather(1, near))
        return torch.log(z * stretch)

    closed, end, upper = cues.closed[i], cues.end[i], cues.upper[i]
    kind = cues.kind[i]
    known = cues.known[i] & torch.isfinite(closed)
    seen = (kind >= 1) & (kind <= 3) & torch.isfinite(end)
    return [
        (at(v), k.gather(1, near))
        for v, k in ((closed, known), (end, seen), (upper, torch.isfinite(upper)))
    ]


def loss(output, targets, width=0.8):
    """Cross entropy of the distance of all three outputs, plus one minus the overlap of the
    floors for the closed room. Returns the loss and the overlap of every scene."""
    log_p = F.log_softmax(output.float(), 3)
    r = network.LOG_DISTANCE.to(output.device)[None, None, :]

    def entropy(k):
        y, known = targets[k]
        goal = torch.softmax(
            -0.5 * ((r - y.clamp(*FAR)[:, :, None]) / (width * plan.LOG_STEP)) ** 2, 2
        )
        return (-(goal * log_p[:, k]).sum(2) * known).sum(1) / known.sum(1).clamp(min=1)

    y, known = targets[0]
    p = log_p[:, 0].exp()
    inside = p.flip(2).cumsum(2).flip(2) - 0.5 * p  # probability that a cell lies in the room
    true = torch.sigmoid((y[:, :, None] - r) / (0.4 * plan.LOG_STEP))
    area = torch.exp(2 * r) * known[:, :, None]
    both = (area * inside * true).sum((1, 2))
    overlap = both / ((area * (inside + true)).sum((1, 2)) - both).clamp(min=1e-6)
    return entropy(0) + (1 - overlap) + entropy(1) + entropy(2), overlap.detach()


def train(floors, steps=6000, batch=10, rate=1.2e-3, seed=0, warm=200, every=500, average=0.998):
    """Trains one network and returns the running average of its weights."""
    torch.manual_seed(seed)
    rng, device = np.random.default_rng(seed), floors.device
    cuda = str(device).startswith("cuda")
    net = network.Network().to(device)
    mean = network.Network().to(device)
    mean.load_state_dict(net.state_dict())
    optimiser = torch.optim.AdamW(net.parameters(), lr=rate, weight_decay=0.03, betas=(0.9, 0.99))
    scaler = torch.amp.GradScaler("cuda", enabled=cuda)
    start, log = time.time(), []
    i = torch.arange(batch, device=device)
    for step in range(steps):
        cosine = 0.5 * (1 + math.cos(math.pi * step / steps))
        for g in optimiser.param_groups:
            g["lr"] = rate * (min(1.0, (step + 1) / warm) * cosine + 0.01)
        with torch.no_grad():
            cues = floors.batch(torch.tensor(rng.integers(0, floors.n, batch), device=device))
            change = random_change(batch, device, rng)
            x, y = network.project(cues, i, change), target(cues, i, change)
        net.train()
        with torch.autocast("cuda" if cuda else "cpu", enabled=cuda):
            output = net(x)
        value, overlap = loss(output, y)
        optimiser.zero_grad(set_to_none=True)
        scaler.scale(value.mean()).backward()
        scaler.unscale_(optimiser)
        nn.utils.clip_grad_norm_(net.parameters(), 1.0)
        scaler.step(optimiser)
        scaler.update()
        log.append((float(value.detach().mean()), float(overlap.mean())))
        with torch.no_grad():
            k = 1 - min(average, (step + 1) / (step + 20))
            for a, b in zip(mean.parameters(), net.parameters()):
                a.lerp_(b, k)
        if (step + 1) % every == 0 or step + 1 == steps:
            a, b = np.mean(log[-every:], 0)
            print(f"step {step + 1}  loss {a:.3f}  overlap {b:.3f}  {time.time() - start:.0f} s")
    return mean.eval()


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    p.add_argument("out")
    p.add_argument("floors", nargs="+")
    p.add_argument("--seed", type=int, nargs="+", default=[0])
    p.add_argument("--steps", type=int, default=6000)
    p.add_argument("--batch", type=int, default=10)
    p.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    a = p.parse_args()
    floors = SyntheticFloors(a.floors, a.device)
    networks = [train(floors, a.steps, a.batch, seed=s) for s in a.seed]
    torch.save([{k: v.half().cpu() for k, v in n.state_dict().items()} for n in networks], a.out)
