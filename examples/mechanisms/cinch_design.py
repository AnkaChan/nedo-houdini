"""Geometry and open-loop finger targets shared by simulation and rendering."""

import os
from math import pi

import numpy as np

N = 80
SLOT = 2
R = 0.150
THICK = 0.0045
LIP = 0.0082
HEIGHT = 0.395
# One closed drawtape with a free bight through each slot.
ARC = 79
BIGHT = 27
STRIP = 2 * (ARC + BIGHT)
COLS = 3
SAMPLES = STRIP * COLS
WIDTH = 0.0085
LAYER = 0.00225
TAPE_MASS = 0.000034
FINGER = 0.011
HALF_GAP = float(os.getenv("GAP", ".0033"))
PAPER = 0.045
BALL_MASS = 0.019
CLOTH_MASS = float(os.getenv("FILM", "0.000032"))
RATE = int(os.getenv("RATE", "2880"))
FPS = 40
DURATION = 7.6
WARM = float(os.getenv("WARM", "1.0"))
BASE = 0.018
# Eight distal contact surfaces, four per side of each gripper.
TIPS = 0.011
HALF_LENGTH = 0.017
TIP_RADIUS = 0.004


def pads(s, d, opening):
    # Finger surfaces rotate from a cupped grasp to opposing flat faces.
    blend = np.clip((d - FINGER) / (PAPER - FINGER), 0.0, 1.0)
    pts = []
    for side in (-1, 1):
        for i, k in ((-1, -1), (-1, 1), (1, -1), (1, 1)):
            pts.append(
                [
                    s
                    * (
                        blend * (PAPER + TIPS) * (0.40 * i + 0.046)
                        + (1 - blend) * (0.0067 * i + 0.002)
                    ),
                    side
                    * (
                        blend * (PAPER + TIPS) * 0.732
                        + (1 - blend) * (TIPS + HALF_GAP)
                        + opening
                    ),
                    k * (blend * (PAPER + TIPS) * 0.489 + (1 - blend) * 0.011),
                ]
            )
    return np.asarray(pts)


def path(times, side, grip=0.171):
    from scipy.interpolate import PchipInterpolator

    reach = float(os.getenv("REACH", ".176"))
    pause = 0.0 if side == -1 else 1.10
    # Cartesian open-loop commands. Mirrored grippers transfer one item at a time.
    way = [
        [0, 0.322, 0.127, 0.579, PAPER, 0],
        [0.19 + pause, 0.322, 0.127, 0.579, PAPER, 0],
        [0.63 + pause, 0.189, 0.066, 0.708, PAPER, 0],
        [0.92 + pause, 0.056, 0.003, 0.636, PAPER, 0],
        [1.01 + pause, 0.025, -0.009, 0.61, PAPER, 0],
        [1.16 + pause, 0.018, -0.015, 0.60, PAPER, 0.045],
        [1.32 + pause, 0.035, -0.012, 0.631, PAPER, 0.045],
        [1.68 + pause, 0.272, 0.048, 0.613, PAPER, 0.025],
        [1.89 + pause, 0.31, 0.05, 0.535, FINGER, 0.018],
        [3.15, 0.307, 0.016, 0.335, FINGER, 0.032],
        [3.50, 0.221, 0.0, 0.298, FINGER, 0.032],
        [3.77, grip, 0.0, 0.298, FINGER, 0.032],
        [3.98, grip, 0.0, 0.298, FINGER, 0.0],
        [4.1, grip, 0.0, 0.298, FINGER, 0.0],
        [4.42, 0.206, 0.0, 0.358, FINGER, 0.0],
        [4.78, 0.197, 0.0, 0.469, FINGER, 0.0],
        [5.12, 0.150, 0.0, 0.615, FINGER, 0.0],
        [5.62, 0.117, 0.0, 0.789, FINGER, 0.0],
        [6.65, reach, 0.0, 0.895, FINGER, 0.0],
        [6.95, reach, 0.0, 0.895, FINGER, 0.0],
        [7.60, reach, 0.0, 0.895, FINGER, 0.0],
    ]
    if os.getenv("LETGO"):
        way[-1:] = [
            [7.12, reach, 0.0, 0.895, FINGER, 0.039],
            [7.6, reach + 0.035, 0.0, 0.867, FINGER, 0.041],
        ]
    table = np.array(way)
    t = PchipInterpolator(table[:, 0], table[:, 1:], axis=0)(times.clip(0, DURATION))
    t[:, 0] *= side
    return t


def liner():
    profile = []
    # Start at the outside hem and wrap the film over the rounded rim.
    for z in np.linspace(0.346, HEIGHT, 6):
        profile.append((0.165, z))
    for angle in np.linspace(0, pi, 5)[1:]:
        profile.append((R + 0.015 * np.cos(angle), HEIGHT + 0.015 * np.sin(angle)))
    for z in np.linspace(HEIGHT, 0.028, 31)[1:]:
        profile.append((0.135, z))
    profile.append((0.131, 0.023))
    x = []
    faces = []
    edges = []
    for j, (r, z) in enumerate(profile):
        for i in range(N):
            a = 2 * pi * i / N
            amp = 0.001 if j < 11 else 0.0045
            ripple = np.sin(13 * a + 0.3 * j) * amp + amp * 0.32 * np.cos(
                23 * a - 0.6 * j
            )
            radius = r if j == len(profile) - 1 else r + ripple * min(1, r / 0.1)
            x.append(
                [
                    radius * np.cos(a),
                    radius * np.sin(a),
                    z + 0.0013 * np.sin(7 * a + j * 0.1),
                ]
            )
            u = j * N + i
            v = j * N + (i + 1) % N
            edges.append([u, v, 1.0])
            if j:
                edges.extend([[u, u - N, 1.0], [u, v - N, 0.40], [v, u - N, 0.4]])
                faces.extend([[u, u - N, v - N], [u, v - N, v]])
                if j >= 2:
                    edges.append([u, u - 2 * N, 0.016])
            if j < 39:
                edges.append([u, j * N + (i + 2) % N, 0.012])
    # Reduce the number of vertices per ring toward the floor centre so
    # that the rest grid never starts below the contact thickness.
    from scipy.spatial import Delaunay

    boundary = len(x) - N
    for radius in np.arange(0.119, 0.006, -0.012):
        count = round(2 * pi * radius / 0.011)
        for a in 2 * pi * (np.arange(count) + 0.5) / count:
            x.append([radius * np.cos(a), radius * np.sin(a), 0.023])
    x.append([0, 0, 0.023])
    floor = Delaunay(np.asarray(x)[boundary:, :2]).simplices + boundary
    faces.extend(floor.tolist())
    rim = set()
    for tri in floor:
        for i, j in zip(tri, np.roll(tri, 1), strict=True):
            if max(i, j) >= boundary + N:
                rim.add((min(i, j), max(i, j)))
    edges.extend([[i, j, 1.0] for i, j in sorted(rim)])
    # Fold back the lip and weld it to the third row of the liner.
    # Slots omit the bottom wall only. No link bridges an aperture.
    start = len(x)
    for row in range(3):
        for i in range(N):
            a = 2 * pi * i / N
            x.append(
                np.array(x[row * N + i]) + 0.017 * np.array([np.cos(a), np.sin(a), 0])
            )

    def quad(a, b, c, d):
        faces.extend([[a, b, c], [a, c, d]])
        edges.extend(
            [[a, b, 2.4], [a, d, 2.4], [c, b, 2.4], [a, c, 1.25], [b, d, 1.25]]
        )

    for i in range(N):
        j = (i + 1) % N
        u, v = start + i, start + j
        if SLOT <= i % (N // 2) < N // 2 - SLOT:
            quad(i, j, v, u)
        for t in (0, N):
            quad(u + t, v + t, v + t + N, u + t + N)
        quad(u + 2 * N, v + 2 * N, j + 2 * N, i + 2 * N)
        edges.extend(
            [[u + N, v + N, 1.2], [u + 2 * N, v + 2 * N, 1.2], [u, u + 2 * N, 0.13]]
        )
    x = np.array(x)
    edge = np.array(edges)
    links = edge[:, :2].astype("i")
    rest = np.linalg.norm(x[links[:, 0]] - x[links[:, 1]], axis=1)
    band = (
        (links[:, 0] < N * 2)
        & (links[:, 1] < N * 2)
        & (
            (np.abs(links[:, 1] - links[:, 0]) == 1)
            | (np.abs(links[:, 1] - links[:, 0]) == N - 1)
        )
    )
    rest[band] *= float(os.getenv("ELASTIC", ".84"))
    edge[band, 2] = float(os.getenv("RIB", "3.0"))
    return x, np.array(faces, "i"), links, rest, edge[:, 2]


def drawtape():
    # Path starts on +X and travels counterclockwise. Each bight is
    # tangent to a horizontal run inside the sleeve on either side.
    from scipy.interpolate import CubicSpline

    points = []
    r = 0.1735
    for side in (1, -1):
        yz = np.array(
            [
                [-0.036, 0.355],
                [-0.027, 0.354],
                [-0.019, 0.348],
                [-0.016, 0.337],
                [-0.015, 0.30],
                [-0.013, 0.283],
                [-0.009, 0.276],
                [0, 0.273],
                [0.009, 0.276],
                [0.013, 0.283],
                [0.015, 0.30],
                [0.016, 0.337],
                [0.019, 0.348],
                [0.027, 0.354],
                [0.036, 0.355],
            ]
        )
        s = np.r_[0, np.cumsum(np.linalg.norm(np.diff(yz, axis=0), axis=1))]
        y, z = CubicSpline(s, yz)(np.linspace(0, s[-1], BIGHT, endpoint=False)).T
        points.extend(np.column_stack([side * np.sqrt(r * r - y * y), side * y, z]))
        a = np.arcsin(0.036 / r)
        arc = np.linspace(a, pi - a, ARC, endpoint=False)
        points.extend(
            np.column_stack(
                [side * r * np.cos(arc), side * r * np.sin(arc), 0.355 + 0 * arc]
            )
        )
    # Material rows follow the path. Only the initial shape is swept.
    # After construction all three vertices across the width move freely.
    center = np.asarray(points)
    radial = center.copy()
    radial[:, 2] = 0
    radial /= np.linalg.norm(radial, axis=1)[:, None]
    x = (
        center[:, None, :]
        + radial[:, None, :] * np.linspace(-WIDTH / 2, WIDTH / 2, COLS)[None, :, None]
    ).reshape(-1, 3)
    triangles = []
    edges = []
    for i in range(SAMPLES):
        j = (i + COLS) % SAMPLES
        edges.append((i, j, 1.0))
        # Elastic second-neighbor bending links across the narrow hem resist
        # folding the two free edges through each other.
        if i % COLS == 0:
            edges.append((i, i + 2, float(os.getenv("WEFT", ".55"))))
        if i % COLS < COLS - 1:
            triangles.extend([[i, j, j + 1], [i, j + 1, i + 1]])
            edges.extend([(i, i + 1, 0.85), (i, j + 1, 0.24), (i + 1, j, 0.24)])
    links = np.array(edges)[:, :2].astype("i")
    rest = np.linalg.norm(x[links[:, 0]] - x[links[:, 1]], axis=1)
    return x, np.array(triangles, "i"), links, rest, np.array(edges)[:, 2]
