"""Render the loaded rear brake, preserving the original track bike."""

import numpy as np
from mathutils import Quaternion, Vector

from atelier import (
    TAU,
    Matrix,
    O,
    X,
    Y,
    Z,
    alloy,
    ball,
    bez,
    block,
    camera,
    disc,
    empty,
    gold,
    ink,
    ivory,
    key,
    mat,
    petrol,
    ring,
    rod,
    rubber,
    steel,
    studio,
    tube,
    unit,
)
from automaton import playback
from track import F, H, chain, frame, stand, transmission, wheel

shoe = mat("High grip rubber", "292526", 0.02, 0.68)
gun = mat("Gunmetal", "34424b", 0.68, 0.29)
red = mat("Anodized copper", "d44c20", 0.54, 0.24)
liner = mat("Cable jacket", "17252e", 0.08, 0.41)


def pivot(point, axis, r, ob=None):
    disc(point, r, 0.004, gold, ob, axis)
    disc(point + 0.0022 * axis, r * 0.71, 0.002, steel, ob, axis)
    disc(point + 0.0033 * axis, r * 0.39, 0.0006, ink, ob, axis, n=6)


def pose(name, q):
    ob = empty(name)
    ob.rotation_mode = "QUATERNION"
    for i, p in enumerate(q):
        ob.location = p[:3]
        ob.rotation_quaternion = (p[6], *p[3:6])
        key(ob, i + 1, "location", "rotation_quaternion")
    return ob


def centerline(q, wire):
    # The rod capsule frames use local +Z along the wire and the midpoint as origin.
    z = np.array([[Quaternion((v[6], *v[3:6])) @ Vector(Z) for v in row] for row in q])
    v = z * np.linalg.norm(np.diff(wire, axis=0), axis=1)[None, :, None] * 0.5
    start = q[:, :, :3] - v
    end = q[:, :, :3] + v
    return np.concatenate(
        [start[:, :1], 0.5 * (start[:, 1:] + end[:, :-1]), end[:, -1:]], axis=1
    )


def flex(name, path, r, m, n=12):
    direction = np.gradient(path, axis=1)

    def norm(a):
        return a / np.linalg.norm(a, axis=2, keepdims=True)

    tangent = norm(direction)
    ref = norm(np.cross(tangent, [0.2, 0.95, 0.27]))
    across = np.cross(tangent, ref)
    a = np.arange(n) * TAU / n
    rings = path[:, :, None] + r * (
        np.cos(a)[:, None] * ref[:, :, None] + np.sin(a)[:, None] * across[:, :, None]
    )
    faces = []
    for i in range(path.shape[1] - 1):
        for j in range(n):
            x = i * n + j
            y = i * n + (j + 1) % n
            faces.append((x, y, y + n, x + n))
    return playback(name, rings.reshape(len(path), -1, 3), faces, m, 0)


def lever(center, ob):
    # A fixed perch clamps around the bend and carries the lever axle.
    tube(
        bez(
            center - 0.066 * X,
            center - 0.034 * X + 0.006 * Z,
            center - 0.032 * X - 0.004 * Z,
            center,
        ),
        np.linspace(0.021, 0.014, 18),
        rubber,
    )
    for s in [-1, 1]:
        tube(
            [
                center - 0.039 * X + 0.012 * s * Y,
                center - 0.018 * X + 0.012 * s * Y,
                center + 0.012 * s * Y,
            ],
            [0.012, 0.011, 0.009],
            gun,
        )
        pivot(center + 0.021 * s * Y, s * Y, 0.008)
    disc(center, 0.006, 0.043, steel)
    tube([0.032 * Z, 0.013 * Z, O], [0.005, 0.007, 0.010], gun, ob)
    disc(0.032 * Z, 0.0068, 0.015, red, ob)
    pivot(0.032 * Z - 0.008 * Y, -Y, 0.0046, ob)
    path = bez(
        O, 0.047 * X - 0.018 * Z, 0.04 * X - 0.071 * Z, 0.019 * X - 0.109 * Z, 32
    )
    tube(path, np.linspace(0.011, 0.0056, len(path)), steel, ob, n=24)
    tube(path[8:-4] - np.linspace(0.009, 0.006, 20)[:, None] * Y, 0.0024, gun, ob)
    ball(path[-1], (0.008, 0.009, 0.006), ink, ob)
    for i in range(13, 25, 2):
        disc(path[i], 0.0079, 0.001, gun, ob, unit(path[i + 1] - path[i - 1]))
    for j in [0, 1, 2]:
        block(
            center + [-0.05 + 0.004 * j, -0.0205, 0.004],
            (0.002, 0.001, 0.012),
            gold if j == 0 else ivory,
            0.0003,
        )


def housing(d, line):
    pts = d["wire"]
    flex("Moving inner rod", line, 0.00165, steel)
    for a, b in [(1, 9), (20, 25)]:
        tube(pts[a : b + 1], 0.0042, liner, n=24)
        for k in [a, b]:
            p = pts[k]
            v = unit(pts[k + 1] - pts[k - 1])
            disc(p, 0.0056, 0.016, gun, axis=v)
            for s in [-1, 1]:
                disc(p + s * v * 0.006, 0.0058, 0.0016, gold, axis=v)
            disc(p, 0.00585, 0.005, red, axis=v)
    rod(pts[1], pts[1] - 0.025 * Z, 0.0053, gun)
    disc(pts[1] - 0.011 * Z, 0.006, 0.003, gold, axis=Z)
    for j in (9, 20):
        p = pts[j]
        rod(p, p + [0, 0.034, -0.025], 0.005, gun)
        ring(
            p + [0, 0.034, -0.025],
            0.0165,
            0.011,
            0.002,
            gun,
            axis=unit(pts[j + 1] - pts[j - 1]),
        )
    p = pts[25]
    rod(p, p + 0.073 * X, 0.0045, gun)
    for s in [-1, 1]:
        rod(p + 0.073 * X, p + 0.075 * X + s * 0.017 * Y, 0.005, steel)
        rod(
            p + 0.075 * X + s * 0.017 * Y,
            np.array([0.242, 0.019 * s, 0.798]),
            0.005,
            petrol,
        )


def caliper(d, arms, yoke):
    u, v = d["radial"], d["tangent"]
    q = d["poses"]
    rot = Matrix((v, Y, u)).transposed()
    block(O, (0.012, 0.023, 0.013), red, 0.003, yoke, rot)
    pivot(-v * 0.007, -v, 0.006, yoke)
    disc(u * 0.008, 0.004, 0.008, steel, yoke, u)
    for j, arm in enumerate(arms):
        s = 2 * j - 1
        axle = d["centers"][4 + j]
        # Bosses sit on the two seat stays.
        support = np.array([0.132, 0.044 * s, 0.629])
        rod(support, axle, 0.009, petrol)
        rod(support - 0.013 * v, support + 0.006 * v, 0.011, petrol)
        disc(axle, 0.012, 0.028, gun, axis=v)
        pivot(axle - 0.015 * v, -v, 0.009)
        # Forged caliper, swivelling pad holder and adjuster.
        path = np.array(
            [
                O,
                0.023 * u,
                0.048 * u,
                0.074 * u + s * 0.004 * Y,
                0.098 * u + s * 0.004 * Y,
                0.119 * u,
            ]
        )
        tube(path, [0.010, 0.007, 0.009, 0.006, 0.005, 0.006], alloy, arm, n=24)
        tube(path[2:] - 0.005 * v, 0.0018, gold, arm)
        disc(0.119 * u, 0.007, 0.018, gun, arm, v)
        pivot(0.119 * u - 0.01 * v, -v, 0.006, arm)
        a = 0.049 * u
        rod(a - s * 0.0145 * Y, a + s * 0.014 * Y, 0.004, steel, arm)
        disc(a + s * 0.010 * Y, 0.007, 0.005, gold, arm, n=6)
        disc(a + s * 0.014 * Y, 0.004, 0.004, ink, arm, n=6)
        block(a - s * 0.0128 * Y, (0.047, 0.004, 0.012), gun, 0.0014, arm, rot)
        block(a - s * 0.0104 * Y, (0.041, 0.001, 0.005), red, 0.0004, arm, rot)
        lug = np.array(
            [
                row[4 + j, :3]
                + np.array(
                    Quaternion((row[4 + j, 6], *row[4 + j, 3:6])) @ Vector(0.119 * u)
                )
                for row in q
            ]
        )
        flex("Straddle", np.stack([lug, q[:, 3, :3]], axis=1), 0.0015, steel)
    pads = playback("Rubber shoes", d["nodes"], d["tri"], shoe, 0)
    for poly in pads.data.polygons:
        poly.use_smooth = False
    mod = pads.modifiers.new("Mold edge", "BEVEL")
    mod.width = 0.00065
    mod.segments = 3


def build(d):
    hist = d["history"]
    q = d["poses"]
    wheel(F, False)
    rear = wheel(H, True)
    frame(rear_brake=True)
    stand()
    transmission(rear, hist)
    chain(hist)
    for i, p in enumerate(q[:, 1, :3]):
        rear.location = p
        key(rear, i + 1, "location")
    lever(d["centers"][2], pose("Hand lever", q[:, 2]))
    line = centerline(q[:, 6:], d["wire"])
    assert np.max(abs(line[0] - d["wire"])) < 0.00001
    if "wall" in d:
        from strand import cable

        cable(d, line, gun, petrol)
    else:
        housing(d, line)
    arms = [pose("Caliper arm", q[:, j]) for j in [4, 5]]
    if "wall" in d:
        from road_arch import arch, shoes

        arch(d, arms, flex)
        shoes(d, shoe)
    else:
        caliper(d, arms, pose("Cable hanger", q[:, 3]))
    studio(1.7)
    a = H + 0.331 * d["radial"]
    # Section camera clips the foreground tire to show both pad clearances.
    section = camera(
        "04 Rim section",
        H + 0.305 * d["radial"],
        H + 0.305 * d["radial"] - 0.32 * d["tangent"],
        88,
    )
    section.data.clip_start = 0.284
    section.data.type = "ORTHO"
    section.data.ortho_scale = 0.125
    return len(hist), [
        camera("00 Bike", (0.494, 0, 0.542), (1.39, -3.96, 1.41), 69),
        camera("01 Brake lever", (0.984, -0.19, 0.901), (1.135, -0.862, 1.071), 63),
        camera("02 Rim", a, a - 0.61 * d["tangent"] - 0.085 * Y + 0.041 * Z, 64),
        camera("03 Routing", (0.571, -0.082, 0.815), (0.746, -2.0, 1.61), 61),
        section,
    ]
