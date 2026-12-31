"""One open-cuff quad mesh. Design measurements below are millimetres."""

import itertools

import numpy as np
from scipy.interpolate import CubicSpline
from scipy.spatial.transform import Rotation

X, Y, Z = np.eye(3)
WRIST = np.array([-0.087, -0.018, 0.0])


def unit(a):
    return a / np.linalg.norm(a, axis=-1, keepdims=True)


def mount(u, z):
    x = unit(np.cross(Y, z))
    frame = np.stack([x, np.cross(z, x), z], axis=-1)
    w = u + frame @ WRIST
    pitch = (
        0.398
        + 0.137 * np.clip((0.782 - u[:, 2]) / 0.207, 0.0, 1.0)
        + 0.24 * (u[:, 0] + 0.14)
    )
    right = (
        np.array([-0.715, 0.068, 0.462])
        + 0.411 * np.stack([np.sin(pitch), pitch * 0, np.cos(pitch)], 1)
        - 0.184 * Y
    )
    d = np.linalg.norm(w - right, axis=1, keepdims=True)
    along = unit(w - right)
    l = (0.317**2 - 0.288**2 + d * d) / (2 * d)
    pole = np.array([-0.60, -0.48, -1.0])
    elbow = (
        right
        + l * along
        + np.sqrt(0.317**2 - l * l)
        * unit(pole - along * np.sum(along * pole, axis=1, keepdims=True))
    )
    return frame, elbow, w


def rotate_cuff(d):
    # Rotate local -X toward the elbow without roll about the arm.
    a = np.cross(-X, d)
    return Rotation.from_rotvec(
        unit(a) * np.arccos((-d[..., 0]).clip(-1, 1))[..., None]
    ).as_matrix()


def glove(open_hand=False):
    points = []
    faces = []
    region = []
    weights = []

    def add(v, part=0, w=0.0):
        points.append(v)
        region.append(part)
        weights.append(w)
        return len(points) - 1

    def join(a, b, skip=()):
        assert len(a) == len(b)
        for i in range(len(a)):
            j = (i + 1) % len(a)
            if i not in skip:
                faces.append((a[i], b[i], b[j], a[j]))

    # Forty columns continue from the bell through the palm to the finger webs.
    prev = None
    for s, r in [
        (137, 64),
        (136, 66.8),
        (133, 68.3),
        (130, 66.9),
        (129, 64),
        (125, 63.8),
        (119, 63.3),
        (113, 63),
        (106, 62),
        (98, 61),
        (90, 60),
        (82, 58),
        (74, 56),
        (66, 53),
        (58, 50),
        (51, 48),
        (44, 46),
        (39, 45),
        (34, 46),
        (30, 45),
        (26, 41),
        (21, 40),
        (17, 42),
        (13, 42),
        (9, 39),
        (4, 36),
        (0, 36),
    ]:
        row = []
        for i in range(40):
            a = 2 * np.pi * (i - 8) / 40
            crinkle = np.exp(-(((s - 23) / 23) ** 2))
            wrinkle = crinkle * (
                1.9 * np.sin(4 * a + s * 0.2)
                + 1.4 * np.cos(7 * a - s * 0.27)
                + 0.6 * np.cos(10 * a)
            )
            dr = r + wrinkle + np.sin(5 * a + 0.018 * s) * 1.0
            dx = crinkle * (
                1.6 * np.cos(a * 2 + s * 0.1) + 1.3 * np.sin(a * 4 + s * 0.06)
            )
            row.append(
                add(
                    WRIST * 1000
                    + np.array([-s + dx, -dr * np.cos(a), dr * 1.03 * np.sin(a)]),
                    7 if s >= 129 else 6,
                    min(1.0, 0.51 + s / 108),
                )
            )
        if prev is not None:
            join(prev, row)
        prev = row
    palm = []
    for h, (x, cy, ry, width) in enumerate(
        [
            (-81, -18, 34, 36),
            (-75, -18, 31, 37),
            (-69, -18, 29, 39),
            (-63, -18, 28, 41),
            (-57, -18, 27, 43),
            (-51, -18, 26, 45),
            (-45, -19, 25, 46),
            (-39, -20, 23, 47),
            (-33, -21, 21, 48),
            (-27, -22, 19, 49),
            (-21, -23, 17, 49),
            (-15, -24, 14, 49),
            (-10, -24, 11.6, 49),
        ]
    ):
        row = []
        for i in range(40):
            t = (i - 8) * np.pi / 20
            # Rounded rectangular cross section at the four metacarpals.
            j = i if i <= 16 else 36 - i if 20 <= i <= 36 else None
            if j is not None:
                zn = (j - 8) / 8
                yn = (-1 if i <= 16 else 1) * (1 - 0.19 * zn**4)
                bulge = (
                    1.6 * np.cos((j - 2) * np.pi / 2) * np.exp(-(((x + 15) / 21) ** 2))
                )
                if i <= 16:
                    yn -= bulge / ry
            else:
                zn = 1.0 if i < 20 else -1.0
                yn = (i - 18) * 0.42 if i < 20 else (38 - i) * 0.42
            blend = np.clip((x + 81) / 55, 0.0, 1.0)
            z = width * ((1 - blend) * np.sin(t) + blend * zn)
            y = cy + ry * (-(1 - blend) * np.cos(t) + blend * yn)
            if not open_hand and x > -24 and y > -24:
                y = min(y, -np.sqrt(max(0.0, 13.45**2 - x * x)))
            row.append(add(np.array([x, y, z]), 0, max(0.0, 0.51 - (x + 87) / 81)))
        # Opening in the thenar surface for the thumb.
        join(prev, row, range(21, 27) if 4 <= h <= 8 else ())
        palm.append(row)
        prev = row
    bridges = []
    for b in range(5):
        j = 4 * b
        if b == 0:
            col = [row[0], row[39], row[38], row[37], row[36]]
        elif b == 4:
            col = row[16:21]
        else:
            col = (
                [row[j]]
                + [
                    add(np.array([-12.0, -24.0 + (k - 2) * 5.5, (b - 2) * 24.5]))
                    for k in (1, 2, 3)
                ]
                + [row[36 - j]]
            )
        bridges.append(col)
    for b in range(4):
        j = 4 * b
        prev = (
            row[j : j + 4]
            + bridges[b + 1][:4]
            + [row[36 - j - k] for k in range(4, 0, -1)]
            + bridges[b][4:0:-1]
        )
        radius = [9.65, 10.55, 10.8, 10.55][b]
        middle = (b - 1.5) * 24.5
        end = [1.17, 1.66, 1.94, 1.52][b]
        length = [61.0, 74.0, 81.0, 73.0][b]
        for k in range(21):
            t = min(k / 17, 1.0)
            phi = -1.73 + (end + 1.73) * t
            crease = (
                1.0
                - 0.095 * np.exp(-(((k - 6) / 0.72) ** 2))
                - 0.085 * np.exp(-(((k - 12) / 0.66) ** 2))
            )
            rad = radius * (1.02 - 0.087 * t + 0.045 * np.cos(t * 11)) * crease
            cap = [0.0, 0.46, 0.93, 1.37][max(k - 17, 0)]
            rr = rad * np.cos(cap)
            if open_hand:
                phi = -1.57 + t * 1.15
                c = np.array(
                    [
                        -5 + length * np.sin(t * 1.15) / 1.15,
                        -24 + length * (1.0 - np.cos(t * 1.15)) / 1.15,
                        middle * (1.0 + 0.12 * t),
                    ]
                )
            else:
                rc = 13.45 + rad + 0.75 * np.cos(6.28 * t) ** 2
                c = np.array(
                    [
                        rc * np.cos(phi),
                        rc * np.sin(phi),
                        middle * (1.0 - 0.106 * t) - 6.0 * t,
                    ]
                )
            outward = np.array([np.cos(phi), np.sin(phi), 0])
            c += np.cross(Z, outward) * rad * np.sin(cap)
            top = []
            for l in range(16):
                a = (l - 2) * np.pi / 8
                top.append(add(c + rr * (np.cos(a) * outward + np.sin(a) * Z), b + 1))
            join(prev, top)
            prev = top
        faces.append(tuple(reversed(prev)))
    # The thumb shares the thenar aperture with the palm.
    boundary = (
        [palm[3][i] for i in range(21, 27)]
        + [palm[h][27] for h in range(3, 8)]
        + [palm[8][i] for i in range(27, 21, -1)]
        + [palm[h][21] for h in range(8, 3, -1)]
    )
    p = np.asarray(points)
    center = p[boundary].mean(0)
    # Thumb pad opposes the curled fingers above the index, on the palmar
    # side of the shaft. Distances are in the wrist frame in millimetres.
    path = [
        center,
        [-47, 17, 29],
        [-40, 25, 38],
        [-29, 27, 46],
        [-18, 25, 51],
        [-8, 26.4, 53.1],
        [2, 26.15, 52.2],
        [10, 23.15, 50.35],
    ]
    if open_hand:
        path = [
            center,
            [-44, 16, 29],
            [-40, 23, 39],
            [-33, 29, 49],
            [-24, 34, 57],
            [-13, 39, 65],
            [1, 44, 71],
        ]
    arc = CubicSpline(np.arange(len(path)), path)
    prev = boundary
    # Match the winding of the palm boundary to the swept thumb.
    d = unit(arc(0, 1))
    e = unit(p[prev[0]] - center)
    e = unit(e - d * np.dot(d, e))
    for k in range(22):
        t = min(1.0, (k + 1) / 19)
        v = t * (len(path) - 1)
        d = unit(arc(v, 1))
        e = unit(e - d * np.dot(d, e))
        b = np.cross(e, d)
        cap = [0.0, 0.44, 0.95, 1.36][max(0, k - 18)]
        r = (
            16.3
            - 4.5 * t
            + 0.55 * np.sin(10 * t)
            - 1.2 * np.exp(-(((t - 0.7) / 0.046) ** 2))
        )
        c = arc(v) + d * r * np.sin(cap)
        new = []
        for l in range(len(prev)):
            a = l * 2 * np.pi / len(prev)
            point = c + r * np.cos(cap) * (np.cos(a) * e + np.sin(a) * b)
            if not open_hand:
                # The web fills the space between the thenar pad and the palm.
                web = np.exp(-(((t - 0.44) / 0.16) ** 2))
                point[1] -= web * max(0.0, c[1] - point[1]) * 0.22
            mix = 1.0 if open_hand else min(1.0, (k + 1) / 3.0)
            new.append(
                add(point * mix + (1 - mix) * (p[boundary[l]] + Y * 6 * (k + 1)), 5)
            )
        join(prev, new)
        prev = new
    faces.append(tuple(reversed(prev)))
    # Redistribute the first rings into the thumb web. The sweep has a
    # tight inside turn here. Smooth across the shared boundary as well.
    adj = [set() for _ in points]
    for face in faces:
        for i, j in zip(face, np.roll(face, 1)):
            adj[i].add(j)
            adj[j].add(i)
    pts = np.array(points)
    base = next(i for i, part in enumerate(region) if part == 5)
    patch = set(boundary) | set(range(base, base + 7 * len(boundary)))
    for i in boundary:
        patch.update(adj[i])
    for _ in range(7):
        old = pts.copy()
        for i in patch:
            weight = (
                0.55
                if i < base
                else min(0.62, (7 - (i - base) // len(boundary)) * 0.16)
            )
            pts[i] += weight * (old[list(adj[i])].mean(axis=0) - old[i])
    points = pts
    # Remove unused points inside the thumb aperture.
    ids = np.unique(np.concatenate(faces))
    reindex = np.zeros(len(points), int)
    reindex[ids] = np.arange(len(ids))
    return (
        np.array(points)[ids] * 0.001,
        [reindex[list(f)] for f in faces],
        np.array(region)[ids],
        np.array(weights)[ids],
    )


def triangles(faces):
    return np.array([(f[0], a, b) for f in faces for a, b in itertools.pairwise(f[1:])])


def normals(p, faces):
    t = triangles(faces)
    out = np.zeros_like(p)
    a, b, c = p[t].transpose(1, 0, 2)
    for i in t.T:
        np.add.at(out, i, np.cross(b - a, c - a))
    return unit(out)


def net(p, faces):
    links = {}
    neighbors = [set() for _ in p]
    for f in faces:
        for i, j in zip(f, np.roll(f, 1)):
            neighbors[i].add(j)
            neighbors[j].add(i)
            links[tuple(sorted((i, j)))] = 135.0
        if len(f) == 4:
            for i, j in zip(f[:2], f[2:]):
                links[tuple(sorted((i, j)))] = 50.0
    for i, s in enumerate(neighbors):
        for j in s:
            for k in s:
                if j >= k:
                    continue
                if unit(p[j] - p[i]) @ unit(p[k] - p[i]) < -0.88:
                    links.setdefault((j, k), 13.0)
    return np.array(list(links), dtype="i"), np.array(list(links.values()), dtype="f")


def save_skin(path):
    p, f, g, w = glove()
    np.savez(
        path,
        closed=p,
        open=glove(True)[0],
        idx=np.concatenate(f),
        offsets=np.cumsum([len(x) for x in f])[:-1],
        region=g,
        blend=w,
    )


if __name__ == "__main__":
    import sys

    save_skin(sys.argv[1])
