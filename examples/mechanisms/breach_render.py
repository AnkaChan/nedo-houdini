"""Blender Cycles. Particle caches and bucket collision geometry come from breach.py."""

import math
import os
import sys
from itertools import pairwise
from pathlib import Path

import bpy
import numpy as np
from mathutils import Matrix

sys.path.insert(0, str(Path(__file__).parent))
from atelier import (
    TAU,
    O,
    X,
    Y,
    Z,
    alloy,
    block,
    camera,
    disc,
    empty,
    floor,
    ink,
    ivory,
    mat,
    mesh,
    rod,
    rubber,
    steel,
    studio,
    tube,
    unit,
)
from spillway import BAFFLES, BASE, BIN, DECK, START, TOE, WALL, bed_z, width

root = Path(os.environ["OUT"])
clip = np.load(root / "wet.npz")
n = int(clip["count"])
positions = clip["pos"][:, :n]
poses = clip["tool"]
wet = np.load(root / "surface" / "wet.npy")
side = float(clip["half"])
yaw = float(clip["yaw"])
sc = studio(2.35)
sc.view_settings.exposure = -0.52
sc.render.use_persistent_data = True
sc.cycles.max_bounces = 7
sc.cycles.transmission_bounces = 5
sc.cycles.transparent_max_bounces = 6
sc.cycles.sample_clamp_indirect = 2.8
sc.render.resolution_x = int(os.getenv("WIDTH", "1600"))
sc.render.resolution_y = sc.render.resolution_x * 9 // 16
sc.render.image_settings.compression = 8
sc.cycles.samples = int(os.getenv("SPP", "28"))
prefs = bpy.context.preferences.addons["cycles"].preferences
prefs.compute_device_type = "OPTIX"
for d in prefs.get_devices_for_type("OPTIX"):
    d.use = d.type == "OPTIX"
sc.cycles.device = "GPU"
sc.cycles.denoiser = "OPTIX"
for ob in list(sc.objects):
    if ob.type == "LIGHT":
        ob.visible_glossy = ob.location.y < 0
    if ob.type == "MESH":
        ob.location.z = -0.42
floor.node_tree.nodes.get("Principled BSDF").inputs["Base Color"].default_value = (
    0.092,
    0.125,
    0.144,
    1,
)
yellow = mat("Saffron enamel", "F3A919", 0.23, 0.26)
yellow2 = mat("Sunlit trim", "FFC444", 0.13, 0.30)
black = mat("Basalt", "242F35", 0.26, 0.34)
graph = mat("Parkerized steel", "39454b", 0.72, 0.34)
glass = mat("Smoked cab glass", "264552", 0.45, 0.14)
quay = mat("Slate cast concrete", "8D9A9C", 0.0, 0.76)
bed = mat("Porcelain liner", "CFD7CC", 0.08, 0.44)
frame = mat("Deep blue frame", "194051", 0.36, 0.32)
amber = mat("Warning lamp", "FF6411", 0.1, 0.21)
water = mat("Water", "77D5EE", 0.0, 0.062)
wp = water.node_tree.nodes.get("Principled BSDF")
wp.inputs["IOR"].default_value = 1.333
wp.inputs["Transmission Weight"].default_value = 0.91
wp.inputs["Coat Weight"].default_value = 0.03
wp.inputs["Coat Roughness"].default_value = 0.09
sand = mat("Sand", "d59750", 0.0, 0.92)
nodes = sand.node_tree.nodes
nodes.get("Principled BSDF").inputs["Specular IOR Level"].default_value = 0.22
att = nodes.new("ShaderNodeAttribute")
att.attribute_name = "aggregate"
sand.node_tree.links.new(
    att.outputs["Color"], nodes.get("Principled BSDF").inputs["Base Color"]
)


def slab(profile, y, w, m, parent=None, r=0.004):
    """Extrude a counterclockwise XZ section across local Y."""
    pts = np.array(profile)
    if (
        np.sum(pts[:, 0] * np.roll(pts[:, 1], -1) - pts[:, 1] * np.roll(pts[:, 0], -1))
        < 0
    ):
        pts = pts[::-1]
    k = len(pts)
    v = [(a, b, c) for b in (y - w / 2, y + w / 2) for a, c in pts]
    faces = [tuple(range(k)), tuple(reversed(range(k, 2 * k)))]
    for i in range(k):
        j = (i + 1) % k
        faces.append((j, i, i + k, j + k))
    return mesh("Plate", v, faces, m, parent, False, r)


def label(msg, pos, width, m, parent):
    data = bpy.data.curves.new("Type", "FONT")
    data.body = msg
    data.align_x = data.align_y = "CENTER"
    data.extrude = 0.0006
    data.size = width
    data.space_character = 1.13
    ob = bpy.data.objects.new("Marking", data)
    bpy.context.collection.objects.link(ob)
    ob.parent = parent
    ob.location = pos
    ob.rotation_euler.x = math.pi / 2
    data.materials.append(m)
    return ob


def railing(a, b, count):
    a, b = np.array(a), np.array(b)
    for p in np.linspace(a, b, count):
        rod(p, p + Z * 0.13, 0.006, yellow)
        block(p + 0.008 * Z, (0.025, 0.025, 0.016), graph, 0.002)
    for h in (0.064, 0.13):
        rod(a + h * Z, b + h * Z, 0.006 if h < 0.1 else 0.008, yellow)


def concrete(material):
    tree = material.node_tree
    tex = tree.nodes.new("ShaderNodeTexCoord")
    noise = tree.nodes.new("ShaderNodeTexNoise")
    noise.inputs["Scale"].default_value = 63
    tree.links.new(tex.outputs["Object"], noise.inputs["Vector"])
    bump = tree.nodes.new("ShaderNodeBump")
    bump.inputs["Strength"].default_value = 0.43
    bump.inputs["Distance"].default_value = 0.002
    tree.links.new(noise.outputs["Fac"], bump.inputs["Height"])
    base = tree.nodes.get("Principled BSDF")
    tree.links.new(bump.outputs["Normal"], base.inputs["Normal"])
    ramp = tree.nodes.new("ShaderNodeValToRGB")
    for e, t, p in zip(ramp.color_ramp.elements, [0.66, 1.12], [0.2, 0.8]):
        e.position = p
        e.color = (*[k * t for k in base.inputs["Base Color"].default_value[:3]], 1)
    tree.links.new(noise.outputs["Fac"], ramp.inputs["Fac"])
    tree.links.new(ramp.outputs[0], base.inputs["Base Color"])


def tank():
    concrete(quay)
    concrete(bed)
    block((0.09, 0, -0.35), (3.55, 1.38, 0.116), frame, 0.025)
    block((0.09, 0, -0.406), (3.43, 1.29, 0.028), rubber, 0.01)
    # Longitudinal joints in the chute lining.
    for a, b in pairwise(
        [-1.52, -0.96, -0.48, 0.06, START, (START + TOE) / 2, TOE, 1.365, 1.74]
    ):
        slab(
            [(a, bed_z(a)), (b, bed_z(b)), (b, -0.301), (a, -0.301)],
            0,
            1.08,
            bed,
            r=0.0025,
        )
    for x, y, z, dx, dy, dz in BAFFLES:
        block((x, y, z), (dx, dy, dz), quay, 0.006)
    # Sloped wing walls. Section the front wall at bed level.
    for a, b in pairwise(
        [-1.52, -1.2, -0.88, -0.48, -0.02, 0.44, 0.74, 1.04, 1.39, 1.74]
    ):
        ya, yb = width(a), width(b)
        top = WALL
        footprint = [(a, ya), (b, yb), (b, BIN), (a, BIN)]
        v = [(x, y, z) for z in (-0.296, top) for x, y in footprint]
        mesh(
            "Abutment",
            v,
            [
                (3, 2, 1, 0),
                (4, 5, 6, 7),
                (0, 1, 5, 4),
                (1, 2, 6, 5),
                (2, 3, 7, 6),
                (3, 0, 4, 7),
            ],
            quay,
            None,
            False,
            0.005,
        )
        angle = math.atan2(yb - ya, b - a)
        block(
            ((a + b) / 2, (ya + yb) / 2 + 0.023, top + 0.004),
            (math.hypot(yb - ya, b - a), 0.052, 0.014),
            bed,
            0.002,
            None,
            Matrix.Rotation(angle, 3, "Z"),
        )
    for a, b in pairwise([-1.52, -0.88, -0.48, 0.44, START, 1.04, TOE, 1.74]):
        ya, yb = -width(a), -width(b)
        h, k = bed_z(a) + 0.001, bed_z(b) + 0.001
        v = [(a, ya, h), (b, yb, k), (b, -0.631, k), (a, -0.631, h)]
        mesh(
            "Section",
            v + [(x, y, -0.298) for x, y, _ in v],
            [
                (3, 2, 1, 0),
                (4, 5, 6, 7),
                (0, 1, 5, 4),
                (1, 2, 6, 5),
                (2, 3, 7, 6),
                (3, 0, 4, 7),
            ],
            quay,
            None,
            False,
            0.003,
        )
        slab(
            [(a, h), (b, k), (b, k - 0.043), (a, h - 0.043)],
            -0.637,
            0.023,
            frame,
            None,
            0.002,
        )
        rod((a, ya, h), (b, yb, k), 0.006, steel)
    for x in np.arange(-1.5, 1.74, 0.05):
        h = bed_z(x)
        length = 0.03 if abs(x * 4 - round(x * 4)) < 0.01 else 0.012
        block((x, -0.649, h - 0.005 - length / 2), (0.003, 0.002, length), ivory)
    for x, z in [(-1.57, WALL), (1.784, 0.095)]:
        block(
            (x, 0, (z - 0.299) / 2),
            (0.10 if x < 0 else 0.088, 1.266, z + 0.299),
            quay,
            0.007,
        )
        block((x, 0, z), (0.11, 1.28, 0.022), frame, 0.004)
        for y in [-0.6, 0.59]:
            block((x, y, (z - 0.29) / 2), (0.124, 0.077, z + 0.29), frame, 0.005)
    for x in [-1.46, -0.62, 0.11, 0.86, 1.62]:
        disc((x, -0.691, -0.351), 0.016, 0.005, steel)
        disc((x, -0.695, -0.351), 0.008, 0.006, black, n=6)
    label("N e D O     /     0 4", (-1.04, -0.692, -0.35), 0.052, ivory, None)
    # Behind the flume: open receiving bay, reinforced apron, track deck.
    block(
        (0.005, (BIN + 1.6) / 2, (DECK - 0.417) / 2),
        (1.57, 1.6 - BIN, DECK + 0.417),
        quay,
        0.006,
    )
    for x in (-0.803, 0.813):
        block((x, 1.12, 0.085), (0.046, 1.02, 0.995), quay, 0.006)
        block((x, 1.12, 0.585), (0.054, 1.02, 0.014), frame, 0.003)
    block((0.005, 1.624, 0.088), (1.63, 0.048, 1.004), quay, 0.007)
    railing((-0.77, 1.62, 0.59), (0.78, 1.62, 0.59), 9)
    block((1.49, 1.124, -0.026), (1.309, 1.031, 0.784), quay, 0.016)
    block((1.49, 1.124, 0.367), (1.324, 1.05, 0.026), frame, 0.006)
    for i in range(9):
        block((0.902 + i * 0.147, 1.124, 0.387), (0.145, 1.042, 0.014), quay, 0.002)
    for i in range(18):
        block(
            (0.889 + i * 0.07, 0.649, 0.395),
            (0.049, 0.041, 0.004),
            yellow if i % 2 == 0 else rubber,
            0.001,
        )
    # Gauge boards and access ladder.
    for x, y, z in [(-1.031, 0.533, 0.0), (1.584, 0.533, -0.266)]:
        block((x, y, z + 0.276), (0.069, 0.014, 0.546), ivory, 0.002)
        for i in range(27):
            block(
                (x - 0.009 * (i % 5 != 0), y - 0.008, z + 0.019 + i * 0.02),
                (0.056 if i % 5 == 0 else 0.034, 0.003, 0.009),
                amber if i % 10 < 5 else black,
            )
    for x in (1.281, 1.397):
        rod((x, 0.51, -0.25), (x, 0.51, 0.662), 0.006, steel)
        rod((x, 0.51, 0.662), (x, 0.607, 0.662), 0.006, steel)
        rod((x, 0.607, 0.662), (x, 0.607, WALL), 0.006, steel)
    for z in np.arange(-0.215, 0.66, 0.066):
        rod((1.281, 0.51, z), (1.397, 0.51, z), 0.005, steel)
    railing((1.468, 0.58, WALL + 0.01), (1.767, 0.58, WALL + 0.01), 3)
    # Form ties and expansion seals break up the large concrete faces.
    for a, b in pairwise(
        [-1.52, -1.2, -0.88, -0.48, -0.02, 0.44, 0.74, 1.04, 1.39, 1.74]
    ):
        for x in (a + 0.052, b - 0.052):
            for z in np.arange(0.108, 0.545, 0.195):
                disc((x, width(x) - 0.001, z), 0.008, 0.003, graph, n=12)
        for z in (0.097, 0.443) if b < 0.6 else ():
            disc(
                (b - 0.055, -0.632, -z / 2 - 0.022 + bed_z(b - 0.055)),
                0.008,
                0.003,
                graph,
                n=12,
            )
    for x in (-1.472, -1.2, -0.88, -0.48, -0.02, 0.44):
        block((x, -0.638, -0.168), (0.032, 0.014, 0.226), quay, 0.003)
    for x in (-1.336, -1.034, -0.682, -0.264, 0.219):
        disc((x, -0.635, -0.216), 0.024, 0.012, graph)
        disc((x, -0.643, -0.216), 0.018, 0.006, black)
        for dz in (-0.009, 0.0, 0.009):
            block((x, -0.647, -0.216 + dz), (0.029, 0.002, 0.003), steel)
    # Twin sluice headstocks and screw drives at the inlet.
    for y in (-0.574, 0, 0.574):
        block((-1.565, y, 0.725), (0.132, 0.076, 0.57), quay, 0.006)
        for x in (-1.623, -1.5):
            block((x, y, 0.786), (0.03, 0.086, 0.525), frame, 0.003)
    for z in (0.597, 1.028):
        block((-1.56, 0, z), (0.222, 1.308, 0.035), frame, 0.004)
        for i in range(32):
            block(
                (-1.56, (i - 15.5) * 0.04, z + 0.02), (0.21, 0.036, 0.009), steel, 0.001
            )
    for y in (-0.285, 0.285):
        block((-1.55, y, 0.692), (0.05, 0.514, 0.164), frame, 0.005)
        for z in (0.63, 0.742):
            block((-1.52, y, z), (0.02, 0.494, 0.014), steel, 0.002)
        for d in (-0.165, 0.165):
            block((-1.52, y + d, 0.693), (0.019, 0.017, 0.155), steel, 0.002)
        rod((-1.554, y, 0.745), (-1.554, y, 1.232), 0.013, steel)
        block((-1.554, y, 1.084), (0.123, 0.133, 0.075), yellow, 0.008)
        disc((-1.554, y, 1.136), 0.036, 0.049, graph, axis=Z)
        disc((-1.554, y + 0.105, 1.093), 0.039, 0.098, frame)
        for d in range(6):
            disc((-1.554, y + 0.071 + d * 0.014, 1.093), 0.042, 0.005, steel)
    for x in (-1.661, -1.454):
        railing((x, -0.636, 1.052), (x, 0.636, 1.052), 7)
    railing((-1.464, 0.58, 0.576), (-0.926, 0.58, 0.576), 4)


def track_assembly():
    root = empty("Crawler frame", (1.425, 1.075, 0.394))
    block((0, 0, 0.16), (0.739, 0.581, 0.155), black, 0.032, root)
    for s in [-1, 1]:
        y = s * 0.312
        for x in (-0.396, 0.396):
            disc((x, y, 0.141), 0.126, 0.134, rubber, root)
            disc((x, y, 0.141), 0.099, 0.148, graph, root)
            disc((x, y, 0.141), 0.055, 0.16, yellow, root)
            for k in range(8):
                a = k * TAU / 8
                disc(
                    (x + 0.073 * math.cos(a), y, 0.141 + 0.073 * math.sin(a)),
                    0.01,
                    0.151,
                    steel,
                    root,
                    n=8,
                )
        for x in np.linspace(-0.24, 0.24, 5):
            disc((x, y, 0.096), 0.060, 0.127, alloy, root)
            disc((x, y, 0.096), 0.031, 0.15, black, root)
        block((0, y, 0.158), (0.67, 0.142, 0.08), graph, 0.018, root)
        for k in range(2):
            for x in np.linspace(-0.37, 0.37, 15):
                block(
                    (x, y, 0.141 + (-1) ** k * 0.126),
                    (0.048, 0.179, 0.027),
                    rubber,
                    0.004,
                    root,
                )
            for a in np.linspace(0, math.pi, 8, endpoint=False) + math.pi / 16:
                a += math.pi * k
                block(
                    (
                        (-1) ** k * 0.396 + 0.126 * math.sin(a),
                        y,
                        0.141 + 0.126 * math.cos(a),
                    ),
                    (0.045, 0.179, 0.028),
                    rubber,
                    0.003,
                    root,
                    Matrix.Rotation(a, 3, "Y"),
                )
    disc((0, 0, 0.296), 0.303, 0.092, graph, root, Z)
    disc((0, 0, 0.33), 0.33, 0.038, yellow, root, Z)


def superstructure():
    root = empty("Upper chassis")
    root.rotation_euler.z = yaw
    block((1.78, 0, 0.792), (0.974, 0.746, 0.104), black, 0.034, root)
    block((1.80, 0, 0.85), (0.91, 0.712, 0.08), yellow, 0.027, root)
    block((2.021, 0, 0.992), (0.474, 0.704, 0.28), yellow, 0.068, root)
    block((2.023, 0, 1.129), (0.371, 0.634, 0.039), black, 0.015, root)
    block((2.03, -0.35, 1.027), (0.342, 0.02, 0.12), black, 0.009, root)
    label("NeDO", (2.03, -0.362, 1.027), 0.074, ivory, root)
    for k in range(8):
        block(
            (1.925 + k * 0.031, 0.102, 1.152), (0.016, 0.271, 0.012), graph, 0.003, root
        )
    disc((2.113, 0.22, 1.224), 0.025, 0.18, black, root, Z)
    disc((2.113, 0.22, 1.318), 0.032, 0.023, steel, root, Z)
    cab = [
        (1.306, 0.889),
        (1.319, 1.095),
        (1.401, 1.393),
        (1.725, 1.393),
        (1.768, 1.33),
        (1.768, 0.889),
    ]
    slab(cab, -0.223, 0.279, black, root, 0.022)
    slab(
        [
            (1.326, 0.969),
            (1.345, 1.103),
            (1.416, 1.367),
            (1.71, 1.367),
            (1.742, 1.311),
            (1.742, 0.969),
        ],
        -0.224,
        0.286,
        glass,
        root,
        0.009,
    )
    block((1.551, -0.372, 1.162), (0.018, 0.014, 0.392), rubber, 0.003, root)
    block((1.61, -0.381, 1.033), (0.061, 0.012, 0.014), steel, 0.003, root)
    block((1.562, -0.227, 1.407), (0.37, 0.309, 0.041), yellow2, 0.013, root)
    for y in [-0.344, -0.12]:
        block((1.363, y, 1.407), (0.052, 0.073, 0.046), black, 0.009, root)
        block((1.335, y, 1.407), (0.006, 0.057, 0.032), ivory, 0.004, root)
    disc((1.676, -0.229, 1.452), 0.029, 0.061, amber, root, Z)
    block((1.573, 0.239, 0.976), (0.404, 0.182, 0.194), yellow, 0.023, root)
    for x in [1.41, 1.71]:
        rod((x, 0.307, 1.024), (x, 0.307, 1.224), 0.008, ink, root)
    rod((1.41, 0.307, 1.224), (1.71, 0.307, 1.224), 0.009, ink, root)
    return root


def mount(parent, pt, r=0.062):
    for sign in (-1, 1):
        disc(pt + sign * 0.076 * Y, r, 0.021, graph, parent)
        disc(pt + sign * 0.089 * Y, r * 0.72, 0.012, steel, parent)
        disc(pt + sign * 0.099 * Y, r * 0.38, 0.013, black, parent, n=6)


def make_link(length, bent, parent):
    ob = empty("Boom" if bent else "Dipper", parent=parent)
    top = 0.262 if bent else 0.101
    bottom = 0.078 if bent else -0.078
    pts = [
        (-0.054, -0.031),
        (0.013, -0.092),
        (0.51 * length, bottom),
        (length, -0.056),
        (length + 0.063, -0.02),
        (length + 0.046, 0.05),
        (length, 0.069),
        (0.5 * length, top),
        (0.42 * length, top - 0.006),
        (0, 0.079),
        (-0.064, 0.049),
    ]
    slab(pts, 0, 0.129, yellow, ob, 0.013)
    for sign in (-1, 1):
        path = np.array(
            [
                (0.075, 0.070 * sign, 0.072),
                (0.43 * length, 0.070 * sign, top - 0.026),
                (0.49 * length, 0.070 * sign, top - 0.019),
                (0.93 * length, 0.070 * sign, 0.069),
            ]
        )
        tube(path, 0.009, black, ob)
        tube(path + 0.018 * Z, 0.005, alloy, ob)
    mount(ob, O)
    mount(ob, length * X)
    return ob


def make_bucket(parent):
    ob = empty("Scoop", parent=parent)
    edge = clip["edge"]
    for sign in [-1, 1]:
        slab(edge, sign * side, 0.012, graph, ob, 0.003)
        slab(
            [
                (0.038, -0.049),
                (-0.065, -0.127),
                (-0.079, -0.04),
                (-0.037, 0.041),
                (0.025, 0.038),
            ],
            sign * 0.077,
            0.026,
            black,
            ob,
        )
        disc((0, side * sign, 0), 0.028, 0.026, alloy, ob)
    for a, b in pairwise(edge):
        normal = 0.006 * unit(np.array([a[1] - b[1], b[0] - a[0]]))
        slab(
            [a - normal, b - normal, b + normal, a + normal],
            0,
            2 * side,
            graph,
            ob,
            0.0018,
        )
    block((0.15, 0, -0.291), (0.044, side * 2, 0.011), alloy, 0.0025, ob)
    for yy in np.linspace(-side + 0.025, side - 0.025, 6):
        block((0.158, yy, -0.294), (0.051, 0.025, 0.014), steel, 0.003, ob)
    for yy in np.linspace(-side + 0.035, side - 0.035, 4):
        tube([(a, yy, b) for a, b in edge[1:5]], 0.009, black, ob)
    return ob


def cylinder(parent):
    root = empty("Actuator", parent=parent)
    rod(O, X, 0.023, steel, root)
    rod(O, 0.549 * X, 0.035, yellow2, root)
    for x in [0.034, 0.519]:
        rod(x * X, (x + 0.031) * X, 0.038, graph, root)
    for pt in (O, X):
        disc(pt, 0.036, 0.055, black, root)
        disc(pt, 0.023, 0.066, alloy, root)
    tube(
        [
            (0.1, 0.026, 0.008),
            (0.15, 0.041, 0.018),
            (0.438, 0.041, 0.018),
            (0.45, 0.033, 0.016),
        ],
        0.006,
        rubber,
        root,
    )
    return root


def pose(ob, a, b, stretch=False):
    d = b - a
    ob.location = a
    ob.rotation_euler.y = -math.atan2(d[2], d[0])
    if stretch:
        ob.scale.x = np.linalg.norm(d)


def rig(q):
    u, z, theta, slew = q
    body.rotation_euler.z = yaw + slew
    body.location = BASE * np.array(
        [0.8 - math.cos(yaw + slew), 0.6 - math.sin(yaw + slew), 0]
    )
    start = np.array([1.58, 0, 0.922])
    end = u * X + z * Z
    distance = np.linalg.norm(end - start)
    x = (distance**2 + boom_len**2 - stick_len**2) / (2 * distance)
    h = math.sqrt(boom_len**2 - x * x)
    direction = unit(end - start)
    elbow = start + x * direction + h * np.cross(Y, direction)
    pose(boom, start, elbow)
    pose(stick, elbow, end)
    bucket.location = end
    bucket.rotation_euler.y = -theta

    def at(a, b, t, d):
        return a + t * (b - a) + d * np.cross(Y, unit(b - a))

    pose(
        lifts[0],
        start - 0.16 * X - 0.11 * Y,
        at(start, elbow, 0.51, -0.011) - 0.11 * Y,
        True,
    )
    pose(
        lifts[1],
        at(start, elbow, 0.47, 0.252) - 0.1 * Y,
        at(elbow, end, 0.156, 0.085) - 0.1 * Y,
        True,
    )
    attach = end + np.array(
        [
            -0.103 * math.cos(theta) + 0.074 * math.sin(theta),
            -0.111,
            -0.103 * math.sin(theta) - 0.074 * math.cos(theta),
        ]
    )
    pose(lifts[2], at(elbow, end, 0.33, 0.041) - 0.111 * Y, attach, True)


def triangles(name, v, f, material, smooth):
    data = bpy.data.meshes.new(name)
    data.vertices.add(len(v))
    data.vertices.foreach_set("co", np.asarray(v, "f").ravel())
    data.loops.add(3 * len(f))
    data.polygons.add(len(f))
    data.loops.foreach_set("vertex_index", np.asarray(f, "i").ravel())
    data.polygons.foreach_set("loop_start", np.arange(len(f), dtype="i") * 3)
    data.polygons.foreach_set("use_smooth", np.full(len(f), smooth))
    data.materials.append(material)
    data.update()
    ob = bpy.data.objects.new(name, data)
    bpy.context.collection.objects.link(ob)
    return ob


def particles():
    import bmesh

    bm = bmesh.new()
    bmesh.ops.create_icosphere(
        bm, subdivisions=1, radius=float(clip["size"][0]) * 0.524
    )
    bm.verts.index_update()
    v = np.array([tuple(v.co) for v in bm.verts])
    f = np.array([[v.index for v in face.verts] for face in bm.faces])
    bm.free()
    rng = np.random.default_rng(591)
    rotations = np.linalg.qr(rng.normal(size=(n, 3, 3)))[0]
    jitter = rng.uniform(0.80, 1.19, (n, len(v), 1))
    offsets = (v @ rotations * jitter).astype("f")
    face = (np.arange(n)[:, None, None] * len(v) + f).reshape(-1, 3)
    obj = triangles(
        "Sand", (positions[0, :, None, :] + offsets).reshape(-1, 3), face, sand, True
    )
    colors = obj.data.attributes.new("aggregate", "FLOAT_COLOR", "POINT")
    palette = np.array(
        [
            [0.68, 0.391, 0.133, 1],
            [0.54, 0.27, 0.078, 1],
            [0.87, 0.426, 0.131, 1],
            [0.84, 0.54, 0.24, 1],
            [0.54, 0.244, 0.092, 1],
            [0.73, 0.378, 0.155, 1],
        ],
        "f",
    )
    tint = palette[rng.integers(len(palette), size=n)]
    tint = 0.74 * tint + 0.26 * palette.mean(0)

    def update(i):
        colors.data.foreach_set(
            "color",
            np.repeat(
                tint * (1 - wet[i, :, None] * np.array([0.38, 0.47, 0.52, 0], "f")),
                len(v),
                axis=0,
            ).ravel(),
        )
        obj.data.vertices.foreach_set(
            "co", (positions[i, :, None, :] + offsets).ravel()
        )
        obj.data.update()

    return update


tank()
track_assembly()
body = superstructure()
boom_len = 1.173
stick_len = 0.983
boom = make_link(boom_len, True, body)
stick = make_link(stick_len, False, body)
bucket = make_bucket(body)
lifts = [cylinder(body) for _ in range(3)]
update = particles()
wide = camera("Flume", (0.15, 0.21, 0.66), (1.32, -6.64, 4.72), 47)
close = camera("Scour", (0.39, 0, 0.105), (0.73, -2.04, 3.86), 51)
folder = root / "frames"
folder.mkdir(exist_ok=True)
fluid = None
frames = list(range(len(poses)))
if os.getenv("PROOF"):
    frames = [int(v) for v in os.environ["PROOF"].split(",")]
    folder = root / "proof2"
    folder.mkdir(exist_ok=True)
for i in frames[int(os.getenv("WORKER", "0")) :: int(os.getenv("WORKERS", "1"))]:
    path = folder / f"{i:04}.png"
    if path.exists():
        continue
    sc.camera = wide if i < int(os.getenv("CUT", "352")) else close
    rig(poses[i])
    update(i)
    if fluid is not None:
        old = fluid.data
        bpy.data.objects.remove(fluid, do_unlink=True)
        bpy.data.meshes.remove(old)
    cache = np.load(root / "surface" / f"{i:04}.npz")
    fluid = triangles("Reservoir", cache["v"], cache["f"], water, True)
    sc.render.filepath = str(path)
    bpy.ops.render.render(write_still=True)
