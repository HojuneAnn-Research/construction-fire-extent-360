"""Directions and distances of the plan around the camera.

The plan has 360 directions and 144 distances from 0.3 to 45 m on a logarithmic scale. Direction i
of the plan is the column of the panorama at the longitude ANGLE[i]; it points to UNIT[i] on the
floor plan, with the camera at the origin."""

import math

import numpy as np

DIRECTIONS = 360
STEP = 2 * math.pi / DIRECTIONS
ANGLE = np.linspace(-math.pi, math.pi, DIRECTIONS, endpoint=False)
UNIT = np.c_[np.cos(ANGLE), -np.sin(ANGLE)]

BINS, NEAREST, FARTHEST = 144, 0.3, 45.0
LOG_STEP = math.log(FARTHEST / NEAREST) / BINS
EDGES = NEAREST * np.exp(np.arange(BINS + 1) * LOG_STEP)
MIDDLES = NEAREST * np.exp((np.arange(BINS) + 0.5) * LOG_STEP)
