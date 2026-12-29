"""Articulated trainer rider. Pedal poses and fingertip coordinates come from NeDO."""

from itertools import pairwise
from math import cos, sin, sqrt

import numpy as np
from mathutils import Matrix

from atelier import (
    TAU,
    O,
    X,
    Y,
    Z,
    ball,
    block,
    camera,
    disc,
    empty,
    floor,
    gold,
    key,
    mat,
    rod,
    sections,
    spin,
    steel,
    tube,
    unit,
)
from caliper import build as brake
from ride_cameras import configure, drivetrain
from track import B, H

porcelain = mat("Pearl ceramic", "e6e9e3", 0.16, 0.27)
graphite = mat("Carbon composite", "212d34", 0.29, 0.37)
joint = mat("Black elastomer", "11191e", 0.09, 0.49)
trim = mat("Jade enamel", "0a8180", 0.49, 0.24)
amber = mat("Signal orange", "f46920", 0.29, 0.32)
visor = mat("Smoked visor", "081720", 0.59, 0.18)
light = mat("Optic", "54ebec", 0.21, 0.2)
shader = light.node_tree.nodes["Principled BSDF"]
shader.inputs["Emission Color"].default_value = (0.02, 0.64, 0.78, 1.0)
shader.inputs["Emission Strength"].default_value = 2.2


def shell(ob, profile, paint=porcelain, name="Fairing"):
    t = TAU * np.arange(48) / 48
    rings = [
        np.column_stack([np.cos(t) * rx + off, np.sin(t) * ry, np.full_like(t, z)])
        for z, rx, ry, off in profile
    ]
    sections(name, rings, paint, ob)


def joint_cap(ob, at, s, r, depth=1.0):
    y = s * Y
    ball(at, (r, r * 0.94, r), joint, ob)
    for h, rad, w, paint in [
        (0.69, 0.86, 0.27, graphite),
        (0.84, 0.80, 0.08, steel),
        (0.91, 0.735, 0.12, porcelain),
        (0.99, 0.48, 0.06, trim),
        (1.04, 0.36, 0.065, graphite),
        (1.085, 0.16, 0.03, gold),
    ]:
        disc(at + h * r * depth * y, rad * r, w * r, paint, ob, y, n=40)
    for i in range(3):
        v = 0.61 * r * (cos(i * TAU / 3) * X + sin(i * TAU / 3) * Z)
        disc(at + 0.985 * r * depth * y + v, 0.065 * r, 0.032 * r, graphite, ob, y, n=6)


def pose(ob, at, rot, i):
    q = rot.to_quaternion()
    if i and q.dot(ob.rotation_quaternion) < 0:
        q.negate()
    ob.rotation_mode = "QUATERNION"
    ob.rotation_quaternion = q
    ob.location = at
    key(ob, i + 1, "location", "rotation_quaternion")


def along(ob, a, b, i, ref=Y):
    z = unit(b - a)
    x = unit(np.cross(ref, z))
    pose(ob, a, Matrix((x, np.cross(z, x), z)).transposed(), i)


def bend(a, c, l, m, pole):
    axis = unit(c - a)
    span = np.linalg.norm(c - a)
    assert abs(l - m) < span < l + m, (a, c, l, m, span)
    u = unit(pole - axis * np.dot(axis, pole))
    x = (span**2 + l**2 - m**2) / (2 * span)
    return a + x * axis + sqrt(l * l - x * x) * u


def limb(name, L, r, s, proximal):
    ob = empty(name)
    rod(0.04 * L * Z, 0.962 * L * Z, r * 0.455, graphite, ob)
    profile = [
        (0.10, 0.51),
        (0.135, 0.62),
        (0.20, 0.67),
        (0.46, 0.79),
        (0.62, 0.95),
        (0.76, 1),
        (0.83, 0.94),
        (0.88, 0.77),
    ]
    if not proximal:
        profile = [
            (0.095, 0.49),
            (0.13, 0.60),
            (0.3, 0.63),
            (0.57, 0.94),
            (0.7, 1),
            (0.825, 0.93),
            (0.88, 0.70),
        ]
    shell(ob, [(u * L, w * r, w * r * 0.90, 0) for u, w in profile])
    for u, h, b, m in [
        (0.085, 0.56, 0.035, steel),
        (0.127, 0.63, 0.023, graphite),
        (0.16, 0.66, 0.014, amber),
        (0.891, 0.69, 0.031, graphite),
        (0.91, 0.68, 0.018, steel),
    ]:
        disc(u * L * Z, r * h, L * b, m, ob, Z)
    edge = np.array([s * r * w * 0.9 * Y + u * L * Z for u, w in profile[2:-1]])
    tube(edge, r * 0.095, trim, ob)
    for j in range(3):
        block(
            edge[-2] - (j * 0.043 + 0.015) * L * Z - s * 0.014 * r * Y,
            (r * 0.58, 0.07 * r, 0.018 * L),
            graphite,
            0.001,
            ob,
        )
    for sign in (-1, 1):
        rod(
            -0.45 * r * X + 0.32 * r * sign * Y + 0.065 * L * Z,
            -0.6 * r * X + 0.4 * r * sign * Y + 0.25 * L * Z,
            0.084 * r,
            steel,
            ob,
        )
    return ob


def body():
    trunk = empty("Thoracic frame")
    shell(
        trunk,
        [
            (0.01, 0.078, 0.115, 0),
            (0.09, 0.084, 0.108, 0),
            (0.25, 0.095, 0.117, 0),
            (0.42, 0.113, 0.155, 0),
            (0.484, 0.082, 0.135, 0),
        ],
        graphite,
    )
    for i in range(5):
        h = 0.086 + i * 0.029
        shell(
            trunk,
            [
                (h, 0.086 + i * 0.002, 0.114 + i * 0.001, 0),
                (h + 0.019, 0.093 + i * 0.002, 0.119 + i * 0.001, 0),
                (h + 0.024, 0.092 + i * 0.002, 0.117 + i * 0.001, 0),
            ],
            joint if i != 2 else trim,
        )
    shell(
        trunk,
        [
            (0.224, 0.080, 0.109, 0),
            (0.25, 0.10, 0.126, 0),
            (0.307, 0.117, 0.148, 0.002),
            (0.393, 0.129, 0.174, 0.008),
            (0.444, 0.12, 0.171, 0.005),
            (0.485, 0.093, 0.149, 0.001),
            (0.515, 0.068, 0.107, 0),
        ],
    )
    for s in (-1, 1):
        tube(
            [
                [-0.082, s * 0.064, 0.267],
                [-0.103, s * 0.071, 0.339],
                [-0.102, s * 0.071, 0.431],
                [-0.077, s * 0.067, 0.482],
            ],
            [0.015, 0.022, 0.021, 0.011],
            graphite,
            trunk,
        )
        for k in range(5):
            block(
                (-0.04, s * (0.142 + 0.005 * k), 0.328 + 0.018 * k),
                (0.076, 0.01, 0.009),
                graphite,
                0.003,
                trunk,
                Matrix.Rotation(0.25, 3, "Y"),
            )
        joint_cap(trunk, 0.474 * Z + s * 0.188 * Y, s, 0.073)
    block((-0.113, 0, 0.375), (0.036, 0.105, 0.148), trim, 0.017, trunk)
    for i in range(3):
        block(
            (-0.132, 0, 0.405 - i * 0.022),
            (0.004, 0.069, 0.009),
            light if not i else joint,
            0.0018,
            trunk,
        )
    for i in range(6):
        disc(
            (0, 0, 0.528 + i * 0.012),
            0.054 - 0.002 * i,
            0.009,
            graphite if i % 2 else steel,
            trunk,
            Z,
        )
    return trunk


def helmet():
    ob = empty("Head and optics")
    ball((-0.014, 0, 0.023), (0.117, 0.098, 0.125), porcelain, ob)
    ball((0.037, 0, 0.002), (0.099, 0.094, 0.087), graphite, ob)
    ball((0.05, 0, 0.009), (0.092, 0.092, 0.073), visor, ob)
    # Continuous dark brow with recessed turquoise optics.
    for s in [-1, 1]:
        t = np.linspace(0.13, 0.91, 18)
        tube(
            np.column_stack(
                [0.05 + 0.092 * np.cos(t), s * 0.092 * np.sin(t), 0.012 + 0.006 * t]
            ),
            0.0041,
            light,
            ob,
        )
        joint_cap(ob, np.array([-0.018, s * 0.073, 0.017]), s, 0.042)
        for k in range(3):
            block(
                (-0.081, s * 0.079, 0.026 - 0.014 * k),
                (0.028, 0.004, 0.006),
                graphite,
                0.002,
                ob,
            )
    ball((0.011, 0, 0.08), (0.127, 0.103, 0.071), porcelain, ob)
    for s in (-1, 1):
        t = np.linspace(-1.35, 0.76, 28)
        tube(
            np.column_stack(
                [
                    0.011 + 0.115 * np.sin(t),
                    s * 0.042 + 0 * t,
                    0.08 + 0.0645 * np.cos(t),
                ]
            ),
            0.006,
            trim,
            ob,
        )
    block((-0.128, 0, 0.036), (0.009, 0.058, 0.013), amber, 0.004, ob)
    return ob


def shoe(s):
    ob = empty("Clip-in shoe")
    # Origin is the spindle centre. Rubber sole rests on platform traction pins.
    block((-0.04, 0, 0.019), (0.247, 0.092, 0.016), joint, 0.007, ob)
    block((-0.04, 0, 0.028), (0.242, 0.094, 0.009), trim, 0.004, ob)
    a = TAU * np.arange(36) / 36
    rings = []
    for x, w, h in [
        (-0.159, 0.022, 0.036),
        (-0.143, 0.039, 0.082),
        (-0.093, 0.044, 0.091),
        (-0.052, 0.045, 0.089),
        (0.002, 0.049, 0.053),
        (0.056, 0.046, 0.039),
        (0.079, 0.029, 0.026),
        (0.084, 0.014, 0.017),
    ]:
        rings.append(
            np.column_stack(
                [np.full_like(a, x), w * np.cos(a), 0.029 + h * (0.5 + 0.5 * np.sin(a))]
            )
        )
    sections("Instep", rings, porcelain, ob)
    for x, z in [(-0.044, 0.106), (-0.007, 0.085), (0.022, 0.072)]:
        tube(
            [
                [x, -0.045, 0.04],
                [x, -0.037, z - 0.014],
                [x, 0, z],
                [x, 0.037, z - 0.014],
                [x, 0.045, 0.04],
            ],
            0.007,
            graphite,
            ob,
        )
    joint_cap(ob, np.array([-0.077, 0, 0.095]), s, 0.046)
    return ob


def hand(s, d):
    wrist = np.array([0.916, s * 0.244, 0.929])
    palm = np.array([0.975, s * 0.248, 0.896])
    ball(wrist, 0.034, graphite)
    rod(wrist, palm, 0.021, joint)
    block(palm, (0.108, 0.039, 0.084), graphite, 0.017)
    block(palm + s * 0.021 * Y, (0.093, 0.014, 0.076), porcelain, 0.006)
    block(palm + s * 0.029 * Y - 0.019 * X, (0.009, 0.002, 0.058), trim, 0.0009)
    for k in range(3):
        block(
            palm + s * 0.029 * Y + 0.012 * X + Z * (0.013 * k - 0.012),
            (0.021, 0.002, 0.004),
            joint,
            0.0008,
        )
    # Opposing thumb wraps the inner face of the drop.
    thumb = [
        wrist,
        [0.932, s * 0.227, 0.905],
        [0.949, s * 0.198, 0.891],
        [0.984, s * 0.18, 0.882],
        [1.002, s * 0.176, 0.899],
    ]
    for j, (a, b) in enumerate(pairwise(thumb)):
        rod(a, b, 0.012 if j > 1 else 0.014, porcelain)
        ball(b, 0.013 if j > 1 else 0.015, graphite)
    for j in range(4):
        base = np.array([1.019 - 0.004 * j, s * 0.25, 0.903 - 0.021 * j])
        joint_cap(None, base, s, 0.011)
        if s < 0 and j < 3:
            tips = d["tips"][:, j, :3]
        else:
            end = np.array([1.037 - 0.004 * j, s * 0.186, 0.902 - 0.021 * j])
            if j == 3:
                end = np.array([1.021, s * 0.189, 0.834])
            tips = [end]
        links = [empty("Phalanx") for _ in range(2)]
        anchor = np.array([1.044 - 0.004 * j, s * 0.251, base[2]])
        if j == 3:
            anchor[0] = 1.01
        rod(base, anchor, 0.0086, graphite)
        ball(anchor, 0.0095, joint)
        for k, L in enumerate([0.043, 0.038]):
            ob = links[k]
            rod(O, L * Z, 0.0078, graphite, ob)
            rod(0.006 * Z, (L - 0.007) * Z, 0.0092, porcelain, ob)
            rod(0.012 * Z, 0.014 * Z, 0.0094, trim, ob)
            ball(L * Z, 0.009, joint, ob)
            if not k:
                disc(L * Z, 0.0053, 0.019, steel, ob, Y)
        for i, end in enumerate(tips):
            mid = bend(anchor, end, 0.043, 0.038, X)
            along(links[0], anchor, mid, i, Z)
            along(links[1], mid, end, i, Z)
    return wrist


def rider(d):
    trunk = body()
    head = helmet()
    pelvis = empty("Pelvis")
    ball(O, (0.112, 0.144, 0.097), graphite, pelvis)
    for s in [-1, 1]:
        joint_cap(pelvis, s * 0.105 * Y, s, 0.07)
    parts = []
    for s in [-1, 1]:
        parts.append(
            (
                s,
                shoe(s),
                limb("Shank", 0.455, 0.066, s, False),
                limb("Thigh", 0.458, 0.082, s, True),
                limb("Forearm", 0.303, 0.049, s, False),
                limb("Upper arm", 0.327, 0.057, s, True),
                hand(s, d),
            )
        )
        joint_cap(parts[-1][3], O, s, 0.061)
        joint_cap(parts[-1][5], O, s, 0.05)
    for i, (angle, _) in enumerate(d["history"]):
        phase = angle + 1.29
        hip = np.array([0.247, 0.007 * cos(phase), 1.116 + 0.003 * sin(2 * phase)])
        lean = 0.858 + 0.017 * sin(2 * phase) + 0.003 * float(d["touch"][i, :3].sum())
        rot = Matrix.Rotation(lean, 3, "Y")
        pose(pelvis, hip, Matrix.Identity(3), i)
        pose(trunk, hip, rot, i)
        pose(
            head,
            hip + spin(0.643 * Z, lean) + 0.038 * Z,
            Matrix.Rotation(0.18 + 0.019 * cos(phase), 3, "Y"),
            i,
        )
        for s, foot, shin, thigh, lower, upper, wrist in parts:
            spindle = B - s * 0.17 * spin(X, phase) + s * 0.14 * Y
            pose(foot, spindle, Matrix.Rotation(-0.08, 3, "Y"), i)
            ankle = spindle + spin(np.array([-0.077, 0, 0.095]), -0.08)
            femur = hip + s * 0.105 * Y
            knee = bend(femur, ankle, 0.458, 0.455, X + s * 0.108 * Y)
            along(shin, ankle, knee, i)
            along(thigh, knee, femur, i)
            shoulder = hip + spin(0.474 * Z, lean) + s * 0.188 * Y
            elbow = bend(shoulder, wrist, 0.327, 0.303, -X + s * 0.49 * Y)
            along(lower, wrist, elbow, i)
            along(upper, elbow, shoulder, i)


def build(d):
    end, cams = brake(d)
    rider(d)
    floor.node_tree.nodes["Principled BSDF"].inputs["Base Color"].default_value = (
        0.042,
        0.065,
        0.073,
        1.0,
    )
    # Trainer, hand, brake, cable and chainring.
    cams[0].name = "Training reference"
    cams[1].name = "Blade reference"
    cams[3].name = "Jacket reference"
    for ca in [cams[0], cams[1], cams[3], cams[4]]:
        import bpy

        bpy.data.objects.remove(ca, do_unlink=True)
    views = [
        camera("00 Trainer", (0.502, 0, 0.842), (1.945, -4.32, 2.156), 46),
        camera("01 Fingers", (0.502, 0, 0.842), (1.945, -4.32, 2.156), 46),
        cams[2],
        camera("03 Cable", (0.733, -0.034, 0.9014), (0.695, -0.074, 0.931), 54),
        camera("04 Chainring", (0.417, -0.052, 0.332), (0.497, -0.737, 0.376), 114),
    ]

    views[3].data.clip_start = 0.002
    views[3].data.shift_x = 0.085
    configure(views, H, d["radial"], d["tangent"])
    drivetrain(views[0])
    dof = views[3].data.dof
    dof.use_dof = True
    dof.focus_distance = float(
        np.linalg.norm(np.array(views[3].location) - (0.737, -0.034, 0.9016))
    )
    dof.aperture_fstop = 32.0
    dof.aperture_blades = 8
    return end, views
