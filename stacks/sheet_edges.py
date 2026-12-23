"""Straight edges of the sheets inside the outline of a stack (Section 2.3 of the paper).

The edges of the sheets give the direction of a stack. A line segment in the image and the camera
span a plane, and a horizontal edge in this plane has one direction. Its uncertainty follows from
the length of the segment, its slope in the view and its height below the horizon.
"""

import math

import cv2
import numpy as np

SCALE = 22.8  # pixels of the view per degree
SHORTEST = 1.3  # deg


def direction_of(longitude, latitude):
    """Unit vector in the frame of the plan (x to the middle of the panorama, y to the left, z
    up)."""
    c = np.cos(latitude)
    return np.array([c * np.cos(longitude), -c * np.sin(longitude), np.sin(latitude)])


def view(panorama, mask):
    """Perspective view of a stack: image, mask, and the axes, scale and middle of the view."""
    height, width = panorama.shape[:2]
    v, u = np.nonzero(mask)
    longitude = ((u + 0.5) / mask.shape[1] - 0.5) * 2 * math.pi
    latitude = (0.5 - (v + 0.5) / mask.shape[0]) * math.pi
    middle = np.angle(np.exp(1j * longitude).mean())
    turn = np.angle(np.exp(1j * (longitude - middle)))
    middle += (turn.min() + turn.max()) / 2
    wide, high = np.ptp(turn) / 2, np.ptp(latitude) / 2
    forward = direction_of(middle, (latitude.min() + latitude.max()) / 2)
    right = np.array([-math.sin(middle), -math.cos(middle), 0.0])
    up = np.cross(right, forward)
    up = up if up[2] > 0 else -up

    x = min(math.tan(min(wide * 1.12 + math.radians(1.2), 1.15)), 2.2)
    y = min(math.tan(min(high * 1.25 + math.radians(1.2), 1.0)), 1.6)
    k = min(SCALE * 180 / math.pi, 750 / x, 750 / y)
    w, h = int(2 * x * k) + 1, int(2 * y * k) + 1
    X, Y = np.meshgrid((np.arange(w) - (w - 1) / 2) / k, (np.arange(h) - (h - 1) / 2) / k)
    d = forward + X[..., None] * right - Y[..., None] * up
    longitude = np.arctan2(-d[..., 1], d[..., 0])
    latitude = np.arctan2(d[..., 2], np.hypot(d[..., 0], d[..., 1]))

    def taken(image, how):
        a = (longitude / (2 * math.pi) + 0.5) * image.shape[1] - 0.5
        b = (0.5 - latitude / math.pi) * image.shape[0] - 0.5
        a, b = a.astype(np.float32), b.astype(np.float32)
        return cv2.remap(image, a, b, how, borderMode=cv2.BORDER_WRAP)

    inside = taken(mask.astype(np.uint8) * 255, cv2.INTER_LINEAR) > 127
    frame = (forward, right, up), k, ((w - 1) / 2, (h - 1) / 2)
    return taken(panorama, cv2.INTER_CUBIC), inside, frame


def edges(panorama, mask, margin=7):
    """Straight edges of a stack as an array with the columns direction (deg modulo 90, frame of
    the plan), its uncertainty (deg) and the length of the segment (deg)."""
    image, inside, ((forward, right, up), k, (cx, cy)) = view(panorama, mask)
    square = np.ones((2 * margin + 1, 2 * margin + 1), np.uint8)
    near = cv2.dilate(inside.astype(np.uint8), square) > 0
    grey = cv2.cvtColor(image, cv2.COLOR_RGB2GRAY)
    found = []
    for g in (grey, cv2.createCLAHE(3.0, (4, 4)).apply(grey)):
        segments = cv2.createLineSegmentDetector(cv2.LSD_REFINE_STD).detect(g)[0]
        for x0, y0, x1, y1 in [] if segments is None else segments.reshape(-1, 4):
            if math.hypot(x1 - x0, y1 - y0) < 0.9 * SHORTEST * SCALE:
                continue
            t = np.linspace(0, 1, 15)
            px = np.clip(np.round(x0 + t * (x1 - x0)).astype(int), 0, inside.shape[1] - 1)
            py = np.clip(np.round(y0 + t * (y1 - y0)).astype(int), 0, inside.shape[0] - 1)
            if near[py, px].mean() < 0.9:
                continue
            p, q = (
                forward + (x - cx) / k * right - (y - cy) / k * up for x, y in ((x0, y0), (x1, y1))
            )
            p, q = p / np.linalg.norm(p), q / np.linalg.norm(q)
            normal = np.cross(p, q)
            length = math.degrees(math.asin(min(np.linalg.norm(normal), 1.0)))
            normal /= np.linalg.norm(normal)
            m = (p + q) / np.linalg.norm(p + q)
            below = -math.asin(m[2])
            if below < math.radians(0.8) or math.hypot(normal[0], normal[1]) < 0.05:
                continue
            level = np.array([-m[1], m[0], 0.0]) / math.hypot(m[0], m[1])
            along = np.cross(normal, m)
            slope = math.atan2(abs(along[2]) / math.cos(below), abs(along @ level))
            error = max(math.radians(0.12), 0.75 / (length * SCALE / 2))
            s, a, b = math.sin(below), math.cos(slope), math.sin(slope)
            error *= s / (s * s * a * a + b * b + 1e-9)
            direction = math.degrees(math.atan2(-normal[0], normal[1])) % 90
            found.append((direction, math.degrees(error), length))
    return np.array(found).reshape(-1, 3)
