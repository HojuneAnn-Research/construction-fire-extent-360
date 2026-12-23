"""Prints the main numbers of the paper from the tables of this folder.

Usage:  python results/summary.py
"""

import os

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
    line = f"{100 * r.overlap.median():3.0f} % ({low:.0f}-{high:.0f}), "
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

print("\nStacks: median position error, error and bias of the ignition distance, volume")
for name, s in table("stacks").groupby("test", sort=False):
    a, b = s.ignition_distance, s.ignition_distance_laser
    print(f"  {name:16s} {len(s)} objects: {s.position_error.median():.2f} m,", end=" ")
    print(f"{error(a, b):.1f} %, {100 * (a / b - 1).median():+.1f} %,", end=" ")
    print(f"{error(s.volume, s.volume_laser):.0f} %; one size per type", end=" ")
    print(f"{error(s.ignition_distance_type, b):.1f} %")

print("\nExtent of the fire: image in columns, laser scan in rows")
extents = table("extents")
order = ["no stored boards", "one stack", "several stacks", "whole room"]
print(pd.crosstab(extents.extent_laser, extents.extent).loc[order, order].to_string())
for column, name in (
    ("extent_sam3_alone", "SAM 3 alone"),
    ("extent", "with 13 stacks drawn by hand"),
):
    same = extents[column] == extents.extent_laser
    parts = [f"{k}: {v.sum()} of {len(v)}" for k, v in same.groupby(extents.test, sort=False)]
    print(f"  {name}: {same.sum()} of {len(same)} scenes agree ({', '.join(parts)})")

both = extents[(extents.extent != order[0]) & (extents.extent_laser != order[0])]
layer = (both.gas_temperature - both.gas_temperature_laser).abs().median()
print(f"  {len(both)} scenes with stacks in both rooms: heat release rate of the group", end=" ")
print(f"{error(both.heat_release, both.heat_release_laser):.0f} %, hot layer {layer:.0f} deg C")

print("\nSimulations")
runs = table("simulations")
same = runs.extent == runs.extent_simulated
print(
    f"  the class of the equations agrees with FDS in {same.sum()} of {len(runs)} rooms;", end=" "
)
print("different: " + ", ".join(runs.scene[~same]))
print(table("simulation_checks").fillna("").to_string(index=False))
