"""Network that combines the cues of one image into the end of the room (Section 2.2 of the paper).

All cues are projected onto the plan around the camera (plan.py). Each cell holds 46 values:

    27  share of the pixels of the three depth maps that fall into the cell, in nine bands of height
     9  labels of SAM 3 at the level of the floor (5) and of the ceiling (4)
     4  far edge of the floor and of the ceiling, at a wall or not
     2  first wall below the ceiling and the share of the height by which it hangs down
     4  distance, ceiling height above the camera, ceiling height, and one empty channel

A U-Net that is circular in the direction returns three distributions over the distance for every
direction: end of the closed room (used in training only), end of the visible floor, and first wall
or beam at the upper level (85 % of the ceiling height, at most 4.5 m above the floor).
"""

import math

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

import plan

N, R = plan.DIRECTIONS, plan.BINS
ROWS = 512  # rows of the panorama, top to bottom
LONGITUDE = torch.linspace(-math.pi, math.pi, N + 1)[:-1]
LATITUDE = ((torch.arange(ROWS) + 0.5) / ROWS - 0.5) * math.pi  # positive below the horizon
SLOPE = torch.tan(LATITUDE)
VISIBLE = int((LATITUDE < math.radians(59.0)).sum())  # rows above the tripod of the scanner
LOG_DISTANCE = math.log(plan.NEAREST) + (torch.arange(R) + 0.5) * plan.LOG_STEP
BANDS = torch.tensor([0.02, 0.12, 0.25, 0.40, 0.55, 0.70, 0.80, 0.865, 0.92, 0.985])
NB = len(BANDS) - 1  # bands of height, limits as shares of the ceiling height
CHANNELS = 3 * NB + 9 + 4 + 2 + 4

# labels of SAM 3, one bit each
FLOOR, CEILING, WALL, COLUMN, WINDOW, DOOR = 1, 2, 4, 8, 16, 32


class Cues:
    """Cues of one or more images as tensors.

    Every scene is a dict (see data/README.md for the files):

        camera_height, ceiling_height   m above the floor
        depth           3 x 360 x 512   PanDA, DAP and DA2, distance along the line of sight
        depth_fit       3 x 2           scale and shift that put floor and ceiling at their heights
        labels          360 x 512       bits FLOOR ... DOOR
        floor_edge      360             distance at which the floor ends, m
        ceiling_edge    360             elevation at which the ceiling ends, rad
        floor_beyond    360             what lies beyond the edge of the floor (2 to 5: a wall)
        ceiling_beyond  360             the same for the ceiling
        wall_top        360 x 3         end of the ceiling, begin and height of the first wall, deg
    """

    def __init__(self, scenes, device="cpu"):
        self.device = device
        cos = torch.cos(LATITUDE).numpy()
        distance = np.full((len(scenes), 3, N, ROWS), np.nan, np.float16)
        for i, s in enumerate(scenes):
            for j in range(3):
                scale, shift = s["depth_fit"][j][:2]
                if np.isfinite(scale):
                    d = np.clip(scale * s["depth"][j].astype(np.float32) + shift, 0.2, 80)
                    distance[i, j] = d * cos[None, :]
        t = lambda x, kind=np.float32: torch.tensor(np.stack(x).astype(kind), device=device)
        self.distance = torch.tensor(distance, device=device)  # along the floor
        self.labels = t([s["labels"] for s in scenes], np.uint8)
        self.camera_height = t([np.float32(s["camera_height"]) for s in scenes])
        ceiling = t([np.float32(s["ceiling_height"]) for s in scenes])
        self.ceiling_height = torch.maximum(ceiling, self.camera_height + 0.3)
        self.floor_edge = t([s["floor_edge"] for s in scenes])
        self.ceiling_edge = t([s["ceiling_edge"] for s in scenes])
        self.floor_beyond = t([s["floor_beyond"] for s in scenes], np.int64)
        self.ceiling_beyond = t([s["ceiling_beyond"] for s in scenes], np.int64)
        self.wall_top = t([s["wall_top"] for s in scenes])
        self.axis = torch.zeros(len(scenes), device=device)
        self.constants()

    def constants(self):
        for name in ("LONGITUDE", "SLOPE", "BANDS", "LOG_DISTANCE"):
            setattr(self, name.lower(), globals()[name].to(self.device))


def unchanged(n, device):
    """Change of a batch that leaves it as it is (see training.random_change)."""
    zero, one = torch.zeros(n, device=device), torch.ones(n, device=device)
    return dict(
        rot=zero,
        flip=one,
        kx=one,
        ky=one,
        eps=torch.zeros(n, 3, device=device),
        keep=torch.ones(n, 3, device=device),
    )


def view(cues, i, change):
    """Direction in the image (index, fraction) and stretch of the distance for the 360
    directions of the changed scene: rotation, mirror and stretch along the two main directions
    of the room."""
    axis = cues.axis[i][:, None]
    t = cues.longitude[None, :] * change["flip"][:, None] - change["rot"][:, None]
    x = torch.cos(t - axis) / change["kx"][:, None]
    y = torch.sin(t - axis) / change["ky"][:, None]
    longitude = torch.atan2(y, x) + axis
    stretch = 1 / torch.sqrt(x * x + y * y)
    return ((longitude + math.pi) / (2 * math.pi) * N).remainder(N), stretch


def project(cues, i, change):
    """Plan of the scenes i, a tensor of the size len(i) x 46 x 360 x 144."""
    device, n = cues.device, len(i)
    q, stretch = view(cues, i, change)
    j = q.round().long() % N
    camera, ceiling = cues.camera_height[i], cues.ceiling_height[i]
    above = (ceiling - camera)[:, None]

    # depth maps: share of the pixels of a band of height at every distance
    d = cues.distance[i[:, None], :, j].float().permute(0, 2, 1, 3).clone()
    d[..., VISIBLE:] = float("nan")
    height = (camera[:, None, None, None] - d * cues.slope) / ceiling[:, None, None, None]
    ok = torch.isfinite(d)
    r = torch.log(torch.where(ok, d, torch.ones_like(d)) * stretch[:, None, :, None])
    r = r + change["eps"][:, :, None, None]
    band = torch.where(ok, height, -torch.ones_like(height)).contiguous()
    band = torch.bucketize(band, cues.bands) - 1
    ok = ok & (band >= 0) & (band < NB)
    band = band.clamp(0, NB - 1)
    p = (r - math.log(plan.NEAREST)) / plan.LOG_STEP - 0.5
    low = p.floor()
    share, low = p - low, low.long()
    scene = torch.arange(n, device=device)[:, None, None, None]
    maps = torch.arange(3, device=device)[None, :, None, None]
    direction = torch.arange(N, device=device)[None, None, :, None]
    row = ((scene * 3 + maps) * NB + band) * N + direction
    cells = torch.zeros(n * 3 * NB * N * R, device=device)
    for step, weight in ((0, 1 - share), (1, share)):
        g = ok & (low + step >= 0) & (low + step < R)
        cells.index_add_(0, (row * R + (low + step).clamp(0, R - 1))[g], weight[g])
    count = torch.zeros(n * 3 * NB * N, device=device)
    count.index_add_(0, row[ok], torch.ones(int(ok.sum()), device=device))
    cells = cells.view(n, 3, NB, N, R) / count.view(n, 3, NB, N, 1).clamp(min=1.0)
    cells = (cells * change["keep"][:, :, None, None, None]).view(n, 3 * NB, N, R)

    # labels at the levels of the floor and of the ceiling
    log_r = cues.log_distance[None, None, :]
    distance = torch.exp(log_r) / stretch[:, :, None]
    labels = cues.labels[i[:, None], j].long()
    labels[..., VISIBLE:] = 0
    at = lambda angle: labels.gather(2, ((angle / math.pi + 0.5) * ROWS).long().clamp(0, ROWS - 1))
    floor = at(torch.atan(camera[:, None, None] / distance))
    top = at(-torch.atan(above[:, :, None] / distance))
    out = [(floor & b) > 0 for b in (FLOOR, WALL, COLUMN, DOOR)] + [floor == 0]
    out += [(top & b) > 0 for b in (CEILING, WALL, COLUMN)] + [top == 0]

    # edges and wall tops as narrow peaks over the distance
    def peak(d, width=0.04):
        ok = torch.isfinite(d)
        d = torch.log(torch.where(ok, d.clamp(min=0.05), torch.ones_like(d)) * stretch)
        g = torch.exp(-0.5 * ((log_r - d[:, :, None]) / width) ** 2)
        return torch.where(ok[:, :, None], g, torch.zeros(1, device=device))

    wall = lambda kind: ((kind >= 2) & (kind <= 5)).float()[:, :, None]
    edge, beyond = cues.floor_edge[i].gather(1, j), wall(cues.floor_beyond[i].gather(1, j))
    out += [peak(edge) * beyond, peak(edge) * (1 - beyond)]
    edge = above / torch.tan(cues.ceiling_edge[i].gather(1, j))
    beyond = wall(cues.ceiling_beyond[i].gather(1, j))
    out += [peak(edge) * beyond, peak(edge) * (1 - beyond)]

    t = cues.wall_top[i[:, None], j]
    a, b = (above / torch.tan(torch.deg2rad(t[..., k].clamp(0.5, 89.0))) for k in (0, 1))
    m = torch.sqrt(a * b)
    ok = (b / a <= 1.67) & torch.isfinite(a) & torch.isfinite(b)
    m = torch.where(ok, m, torch.full_like(m, float("nan")))
    lower_end = torch.tan(torch.deg2rad((t[..., 1] - t[..., 2]).clamp(-60, 89)))
    drop = (above - m * lower_end) / ceiling[:, None]
    top = peak(m, 0.06)
    out += [top, top * torch.nan_to_num(drop, 0.0).clamp(0, 1)[:, :, None]]

    one = torch.ones(n, N, R, device=device)
    out += [one * log_r / 2.0, one * (ceiling / camera - 1.6)[:, None, None]]
    out += [one * (ceiling / 3.0 - 1)[:, None, None], 0.0 * one]
    return torch.cat([cells, torch.stack([c.float() for c in out], 1)], 1)


class Conv(nn.Module):
    """Convolution, circular in the direction."""

    def __init__(s, a, b, k=3):
        super().__init__()
        s.c = nn.Conv2d(a, b, k)
        s.p = k // 2

    def forward(s, x):
        p = s.p
        x = F.pad(x, (0, 0, p, p), mode="circular")
        return s.c(F.pad(x, (p, p, 0, 0), mode="replicate"))


class Res(nn.Module):
    def __init__(s, a, b, drop=0.0):
        super().__init__()
        s.n1, s.c1 = nn.GroupNorm(8, a), Conv(a, b)
        s.n2, s.c2 = nn.GroupNorm(8, b), Conv(b, b)
        s.d = nn.Dropout2d(drop)
        s.s = nn.Conv2d(a, b, 1) if a != b else nn.Identity()

    def forward(s, x):
        y = s.c1(F.silu(s.n1(x)))
        return s.s(x) + s.c2(s.d(F.silu(s.n2(y))))


class Attention(nn.Module):
    """Attention between all cells of the coarsest plan. The position is given by the distance
    only, so that a rotation of the scene changes nothing but the order."""

    def __init__(s, c, r, na, heads=4):
        super().__init__()
        s.n1, s.n2 = nn.LayerNorm(c), nn.LayerNorm(c)
        s.q, s.o = nn.Linear(c, 3 * c), nn.Linear(c, c)
        s.m = nn.Sequential(nn.Linear(c, 2 * c), nn.SiLU(), nn.Linear(2 * c, c))
        s.pr = nn.Parameter(torch.zeros(1, 1, r, c))
        s.rel = nn.Parameter(torch.zeros(heads, na))
        s.h, s.na = heads, na

    def forward(s, x):
        n, c, a, r = x.shape
        y = (x.permute(0, 2, 3, 1) + s.pr).reshape(n, a * r, c)
        q, k, v = s.q(s.n1(y)).reshape(n, a * r, 3, s.h, c // s.h).permute(2, 0, 3, 1, 4)
        i = torch.arange(a, device=x.device)
        d = (i[:, None] - i[None, :]) % a
        d = torch.minimum(d, a - d)
        m = s.rel[:, d].repeat_interleave(r, 1).repeat_interleave(r, 2)
        z = F.scaled_dot_product_attention(q, k, v, attn_mask=m[None])
        y = y + s.o(z.transpose(1, 2).reshape(n, a * r, c))
        y = y + s.m(s.n2(y))
        return y.reshape(n, a, r, c).permute(0, 3, 1, 2)


class Network(nn.Module):
    def __init__(s, cin=CHANNELS, w=(32, 64, 96, 128, 160), drop=0.1, attention=2, nout=3):
        super().__init__()
        s.i = Conv(cin, w[0])
        s.pool = ((2, 2), (2, 2), (2, 2), (3, 2))
        s.d = nn.ModuleList([nn.Sequential(Res(w[k], w[k]), Res(w[k], w[k])) for k in range(4)])
        s.dn = nn.ModuleList([nn.Conv2d(w[k], w[k + 1], 1) for k in range(4)])
        middle = [Attention(w[4], R // 16, 15) for _ in range(attention)]
        s.b = nn.Sequential(Res(w[4], w[4], drop), *middle, Res(w[4], w[4], drop))
        up = lambda k: Res(w[k + 1] + w[k], w[k], drop if k > 1 else 0.0)
        s.u = nn.ModuleList([up(k) for k in range(4)])
        s.o = nn.Sequential(nn.GroupNorm(8, w[0]), nn.SiLU(), nn.Conv2d(w[0], nout, 1))

    def forward(s, x):
        x, kept = s.i(x), []
        for k in range(4):
            x = s.d[k](x)
            kept.append(x)
            x = s.dn[k](F.avg_pool2d(x, s.pool[k]))
        x = s.b(x)
        for k in (3, 2, 1, 0):
            x = F.interpolate(x, scale_factor=s.pool[k], mode="nearest")
            x = s.u[k](torch.cat([x, kept[k]], 1))
        return s.o(x)


def load(path, device="cpu"):
    """The three trained networks (one file, half precision)."""
    networks = []
    for weights in torch.load(path, map_location=device, weights_only=True):
        net = Network().to(device).eval()
        net.load_state_dict({k: v.float() for k, v in weights.items()})
        networks.append(net)
    return networks


@torch.no_grad()
def predict(networks, cues, scenes=None, views=8, seed=0):
    """Mean distribution over rotated and mirrored views and the networks, turned back to the
    directions of the image: len(scenes) x 3 x 360 x 144."""
    scenes = list(range(len(cues.labels))) if scenes is None else scenes
    rng, device = np.random.default_rng(seed), cues.device
    kinds = networks[0].o[2].out_channels
    out = torch.zeros(len(scenes), kinds, N, R)
    for a in range(0, len(scenes), 8):
        i = torch.tensor(scenes[a : a + 8], device=device)
        n, total = len(i), 0.0
        for k in range(views):
            change = unchanged(n, device)
            turn = torch.tensor(rng.integers(0, N, n), device=device) if k else torch.zeros(n)
            change["rot"] = turn.float().to(device) * 2 * math.pi / N
            change["flip"] = torch.full((n,), -1.0 if k % 2 else 1.0, device=device)
            x = project(cues, i, change)
            source = view(cues, i, change)[0].round().long() % N
            source = source[:, None, :, None].expand(-1, kinds, -1, R)
            for net in networks:
                p = F.softmax(net(x).float(), 3)
                total = total + torch.zeros_like(p).scatter_(2, source, p)
        out[a : a + 8] = (total / total.sum(3, keepdim=True).clamp(min=1e-9)).cpu()
    return out
