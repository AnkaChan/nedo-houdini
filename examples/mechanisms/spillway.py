"""Common dimensions of the flume and tool. All distances in metres."""

import numpy as np

HALF = 0.174
BANK = 0.54
SILL = 0.392
DROP = 0.49333333333
START = 0.59
TOE = 1.13
DECK = 0.425
WALL = 0.565
BASE = 1.78
BAFFLES = [(1.205, y, -0.211, 0.080, 0.090, 0.112) for y in [-0.39, -0.13, 0.13, 0.39]]
BAFFLES += [(1.438, y, -0.229, 0.069, 0.094, 0.076) for y in [-0.26, 0.0, 0.26]]
BAFFLES.append((1.66, 0, -0.238, 0.075, 1.08, 0.06))
AXIS = np.arctan2(0.6, 0.8)
CYCLE = 3.25
BIN = 0.61
DURATION = 12.0
FPS = 40


def width(x):
    return SILL + (BANK - SILL) * np.clip(
        np.maximum((-0.48 - x) / 0.4, (x - 0.44) / 0.6), 0.0, 1.0
    )


def bed_z(x):
    return -DROP * np.clip(x - START, 0.0, TOE - START)


def stroke(t, offset=0.0):
    from scipy.interpolate import PchipInterpolator

    knots = []
    for i, (start, level) in enumerate(
        ((0.103, 0.536), (0.044 + offset, 0.477), (-0.214, 0.368))
    ):
        final = i == 2
        path = [
            [0.0, start + 0.015, 0.934, -57, 0],
            [0.10, start + 0.015, 0.934, -57, 0],
            [0.47, start - 0.015, level + 0.204, -54, 0],
            [0.76, start, level + 0.056, -43, 0],
            [0.98, start + 0.046, level, -28, 0],
            [1.36, 0.155 if final else start + 0.176, level - 0.026, 12, 0],
            [1.64, 0.31 if final else start + 0.22, 0.779, 47, 0],
            [1.90, 0.41, 1.037, 52, 0],
            [2.26, 0.488, 1.028, 52, -37],
            [2.46, 0.488, 1.022, -35, -37],
            [2.68, 0.488, 1.01, -88, -37],
            [2.76, 0.488, 1.02, -88, -37],
        ]
        for k in path:
            if k[0] <= 1.90:
                target = np.interp(
                    k[2],
                    [-57, -43, -28, 12, 47, 52],
                    [0.088, 0.078, 0.063, -0.042, -0.112, -0.115],
                )
                k[4] = (
                    np.rad2deg(np.arcsin((BASE * 0.6 - target) / (BASE - k[1])) - AXIS)
                    if k[0] < 1.90
                    else 3.0
                )
            knots.append([k[0] + CYCLE * i, *k[1:]])
    knots.append([9.85, 0.615, 1.064, -50, -37])
    knots.append([13.0, 0.615, 1.064, -50, -37])
    knots = np.array(knots)
    return PchipInterpolator(knots[:, 0], knots[:, 1:])(t) * [
        1.0,
        1.0,
        np.pi / 180,
        np.pi / 180,
    ]
