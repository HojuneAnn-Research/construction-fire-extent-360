"""One scene from the cues of the image to the extent of the fire and the FDS input.

    room     network, end of the room, straight walls (folder room)
    stacks   scene 08047: boxes of the sheet stacks from their outlines (folder stacks);
             the other scenes: boxes from data/scenes_66.json
    extent   groups of stacks that ignite each other, hot layer, class (folder extent)
    FDS      input file for the Fire Dynamics Simulator

Usage:  python examples/one_scene.py [scene_08047 | scene_08040 | scene_08052] [output folder]

The cues were read from the panorama beforehand: depth maps of PanDA, DAP and DA2, labels of SAM 3
and line segments (data/README.md). The script prints the result beside the values of the paper and
draws the plan.
"""

import json
import os
import sys

import cv2
import matplotlib
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
sys.path[:0] = [os.path.join(ROOT, folder) for folder in ("room", "stacks", "extent")]

import closing  # noqa: E402
import extent  # noqa: E402
import fds_input  # noqa: E402
import network  # noqa: E402
import sheet_box  # noqa: E402
import sheet_edges  # noqa: E402
import stacks_in_room  # noqa: E402
import straight_walls  # noqa: E402
import wall_lines  # noqa: E402

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

COLOURS = {1: "#2e8b57", 2: "#e08a1e", 3: "#c8201a"}


def closed_room(scene):
    """Distribution of the end of the closed room (360 x 144), and the lines of the image that give
    the directions of the walls."""
    networks = network.load(os.path.join(ROOT, "room", "weights", "room_network.pt"))
    P = network.predict(networks, network.Cues([scene]))[0].numpy()
    visible, upper = closing.two_distances(P)
    distance, how, _ = closing.close_openings(visible, upper, P, ends=1)
    P = closing.end_distribution(P, distance, how)
    heights = float(scene["camera_height"]), float(scene["ceiling_height"])
    return P, *wall_lines.from_image(scene["segments"], distance, *heights)


def sheet_stacks(scene, panorama, room_direction):
    """Boxes of the stacks of whole sheets, and of the other goods as they were fitted before."""
    box = lambda b: dict(c=np.array(b[:2]), yaw=b[2], L=b[3], W=b[4], h=b[5])
    masks = np.unpackbits(scene["masks"], axis=1).reshape(-1, 1024, 2048) > 0
    stacks = [
        dict(
            rays=r.astype(float),
            hidden=h,
            first=box(b),
            seen=s,
            edges=sheet_edges.edges(panorama, m),
        )
        for r, h, b, s, m in zip(*(scene[k] for k in ("rays", "hidden", "first", "seen")), masks)
    ]
    boxes = sheet_box.fit_scene(stacks, float(scene["camera_height"]), room_direction)
    return [dict(b, c=np.array(b["c"])) for b in boxes] + [box(b) for b in scene["other_boxes"]]


def draw(path, name, room, stacks, laser, result, reference):
    """Plan with the closed room and the stacks from the image and from the laser scan."""
    figure, ax = plt.subplots(figsize=(9, 6), constrained_layout=True)
    colour = COLOURS.get(result.level, "0.4")
    ax.fill(*room.outline.T, color="0.94", zorder=0)
    ax.plot(*np.r_[room.outline, room.outline[:1]].T, color="black", lw=2, label="Room, image")
    ax.plot(*np.r_[laser.outline, laser.outline[:1]].T, "k:", lw=1.5, label="Room, laser scan")
    for i, s in enumerate(stacks):
        kind = dict(facecolor=colour if i in result.group else "white", edgecolor="black", lw=1)
        ax.fill(*s.corners().T, **kind, zorder=3)
    ax.fill([], [], facecolor=colour, edgecolor="black", label="Stacks that burn together")
    ax.fill([], [], facecolor="white", edgecolor="black", label="Other stacks")
    ax.plot(0, 0, "k+", ms=10, ls="none", label="Camera")
    ax.set(xlabel="x (m)", ylabel="y (m)")
    ax.set_aspect("equal", adjustable="datalim")
    ax.set_title(f"{name}: {result.name} (laser scan: {reference.name})")
    ax.legend(loc="best", fontsize=8)
    figure.savefig(path, dpi=150)
    plt.close(figure)


def main(name="scene_08047", out="output"):
    scene = np.load(os.path.join(HERE, "scenes", name + ".npz"))
    with open(os.path.join(ROOT, "data", "scenes_66.json"), encoding="utf-8") as f:
        paper = json.load(f)[name]
    os.makedirs(out, exist_ok=True)

    # room without its stacks, then closed again around them
    P, directions, lines = closed_room(scene)
    empty = straight_walls.straight_room(P, directions, lines)
    if "rays" in scene:
        panorama = cv2.imread(os.path.join(HERE, "scenes", name + ".jpg"))[..., ::-1]
        boxes = sheet_stacks(scene, panorama, empty["a"])
    else:
        keys = dict(yaw="yaw", L="length", W="width", h="height")
        stored = paper["image"]["stacks"]
        boxes = [
            dict({k: b[v] for k, v in keys.items()}, c=np.array([b["x"], b["y"]])) for b in stored
        ]
    room, inside = stacks_in_room.close_around_stacks(P, boxes, directions, lines)
    outline = stacks_in_room.outline_in_world(room)[:-1]

    height = float(scene["ceiling_height"])
    distance = stacks_in_room.room_distance(empty)
    room = extent.Room(outline, height, distance, room["a"])
    stacks = [
        extent.Stack(*b["c"], b["yaw"], b["L"], b["W"], b["h"]) for b, k in zip(boxes, inside) if k
    ]
    result = extent.predict(stacks, room)

    laser, laser_stacks = extent.read(paper["laser"])
    reference = extent.predict(laser_stacks, laser)
    before = extent.predict(*reversed(extent.read(paper["image"])))
    print(f"{name}                      this run   paper    laser scan")
    areas = room.floor_area, extent.read(paper["image"])[0].floor_area, laser.floor_area
    print("  floor area (m2)          {:8.1f} {:8.1f} {:8.1f}".format(*areas))
    results = result, before, reference
    print(
        "  heat release (MW)        " + " ".join(f"{r.heat_release / 1000:8.2f}" for r in results)
    )
    print("  hot layer (deg C)        " + " ".join(f"{r.gas_temperature:8.0f}" for r in results))
    print("  extent                   " + ", ".join(r.name for r in results))

    draw(os.path.join(out, name + ".png"), name, room, stacks, laser, result, reference)
    fds_input.write(os.path.join(out, name + ".fds"), room, stacks, title=f"{name}, image")
    print(f"  plan and FDS input written to {out}")


if __name__ == "__main__":
    main(*sys.argv[1:])
