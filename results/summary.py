"""Prints the main numbers of the paper from the tables of this folder.

Usage:  python results/summary.py
"""

import os
from math import comb

import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
table = lambda name: pd.read_csv(os.path.join(HERE, name + ".csv"))
error = lambda a, b: 100 * float(np.median(np.abs(a / b - 1)))


def interval(values, group, draws=4000, seed=0):
    """95 % bootstrap interval of the median, with the groups drawn as a whole."""
    rng, parts = np.random.default_rng(seed), [v.to_numpy() for _, v in values.groupby(group)]
    draw = lambda: np.concatenate([parts[i] for i in rng.integers(0, len(parts), len(parts))])
    return np.percentile([np.median(draw()) for _ in range(draws)], [2.5, 97.5])


print("Rooms on the nine test sites: overlap with the laser scan, median errors in %")
rooms = table("rooms")
for name, r in rooms.groupby("method", sort=False):
    low, high = 100 * interval(r.overlap, r.site)
    errors = [error(r[k], r[k + "_laser"]) for k in ("floor_area", "length", "width", "ceiling")]
    line = f"{100 * r.overlap.median():3.0f} % ({low:.1f}-{high:.1f}), "
    line += (
        f"{100 * (r.overlap >= 0.8).mean():3.0f} % of the rooms from 80 %,  area, length, width, "
    )
    print(f"  {name:50s}", line + "height " + " ".join(f"{e:5.1f}" for e in errors))
own = rooms[rooms.method == "Proposed"]
trusted = own.expected_overlap >= 0.8
print(
    f"  accepted {trusted.sum()} rooms, median {100 * own.overlap[trusted].median():.0f} %;",
    end=" ",
)
print(f"flagged {(~trusted).sum()} rooms, median {100 * own.overlap[~trusted].median():.0f} %")

print("\nRooms in 53 photographs of a real 360 degree camera: overlap with the floor plan")
photos = table("rooms_real_camera")
for name, r in photos.groupby("method", sort=False):
    low, high = 100 * interval(r.overlap, r.floor)
    errors = [error(r[k], r[k + "_plan"]) for k in ("floor_area", "length", "width")]
    line = f"{100 * r.overlap.median():3.0f} % ({low:.1f}-{high:.1f}), "
    line += (
        f"{100 * (r.overlap >= 0.8).mean():3.0f} % of the rooms from 80 %,  area, length, width "
    )
    line += " ".join(f"{e:5.1f}" for e in errors)
    line += f"; first run, wrong camera height {100 * r.overlap_first_run.median():.0f} %"
    print(f"  {name:50s}", line)

print("\nStacks: median position error, error and bias of the ignition distance, volume")
stacks = table("stacks")
first, goods = stacks.test == "sites 00 and 08", stacks.type == "other goods"
for name, s in (
    ("sites 00 and 08, boards and insulation", stacks[first & ~goods]),
    ("sites 00 and 08, with other goods", stacks[first]),
    ("independent test, boards and insulation", stacks[~first]),
):
    a, b = s.ignition_distance, s.ignition_distance_laser
    print(f"  {name:40s}{len(s)} objects: {s.position_error.median():.2f} m,", end=" ")
    print(f"{error(a, b):.1f} %, {100 * (a / b - 1).median():+.1f} %,", end=" ")
    print(f"{error(s.volume, s.volume_laser):.0f} %; one size per type", end=" ")
    print(f"{error(s.ignition_distance_type, b):.1f} %")

print("\nExtent of the fire, reviewed outlines of SAM 3: image in columns, laser scan in rows")
extents = table("extents")
order = ["no stored boards", "one stack", "several stacks", "whole room"]
counts = pd.crosstab(extents.extent_laser, extents.extent_sam3_alone)
print(counts.loc[order, order].to_string())
for suffix, name in (("_sam3_alone", "SAM 3, reviewed"), ("", "with 13 stacks drawn by hand")):
    extent = extents["extent" + suffix]
    same = extent == extents.extent_laser
    parts = [f"{k}: {v.sum()} of {len(v)}" for k, v in same.groupby(extents.test, sort=False)]
    print(f"  {name}: {same.sum()} of {len(same)} scenes agree ({', '.join(parts)})")
    both = extents[(extent != order[0]) & (extents.extent_laser != order[0])]
    layer = (both["gas_temperature" + suffix] - both.gas_temperature_laser).abs().median()
    release = error(both["heat_release" + suffix], both.heat_release_laser)
    print(
        f"    {len(both)} scenes with stacks in both rooms: heat release rate of the group", end=" "
    )
    print(f"{release:.0f} %, hot layer {layer:.0f} deg C")

print("\nOther rooms or one typical size per type: scenes with the class of the laser scan")
compared = table("comparisons")
compared["same"] = compared.extent == compared.extent_laser
compared = compared[compared.missed_stacks_added == "no"]
variants = {k: v.set_index("scene") for k, v in compared.groupby(["room", "stacks"], sort=False)}
proposed = variants["Proposed", "from the image"].same


def mcnemar(same):
    """Exact test of the scenes in which only the proposed method or only the variant is right."""
    reference = proposed[same.index]
    worse, better = int((reference & ~same).sum()), int((~reference & same).sum())
    n, tail = worse + better, sum(comb(worse + better, i) for i in range(min(worse, better) + 1))
    return worse, better, min(1.0, 2 * tail / 2**n)


tests = {k: mcnemar(v.same) for k, v in variants.items() if "laser" not in " ".join(k).lower()}
del tests["Proposed", "from the image"]
corrected, largest = {}, 0.0  # Holm, for the five tests over all 66 scenes
five = sorted((k for k in tests if len(variants[k]) == 66), key=lambda k: tests[k][2])
for i, k in enumerate(five):
    largest = max(largest, (len(five) - i) * tests[k][2])
    corrected[k] = min(1.0, largest)
for k, v in variants.items():
    parts = [f"{name}: {s.sum()} of {len(s)}" for name, s in v.same.groupby(v.test, sort=False)]
    line = f"  {k[0]:20s} stacks {k[1]:19s} {v.same.sum()} of {len(v)} ({', '.join(parts)})"
    if k in tests:
        worse, better, p = tests[k]
        line += f"; {worse} worse, {better} better, p = {corrected.get(k, p):.3g}"
        line += " (Holm)" if k in corrected else ""
    print(line)

print("\nSimulations")
runs = table("simulations")
same = runs.extent == runs.extent_simulated
print(
    f"  the class of the equations agrees with FDS in {same.sum()} of {len(runs)} rooms;", end=" "
)
print("different: " + ", ".join(runs.scene[~same]))
print(table("simulation_checks").fillna("").to_string(index=False))
