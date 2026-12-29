"""One fixed camera. Driven fingers and the complete NeDO cache use the same clock."""

import math
import os
import sys
from pathlib import Path

import bpy
import numpy as np
from mathutils import Matrix, Vector

sys.path.insert(0, str(Path(__file__).parent))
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
    gold,
    ivory,
    mat,
    mesh,
    ring,
    rod,
    rubber,
    steel,
    studio,
    torus,
    unit,
)
from cinch_design import (
    BASE,
    COLS,
    HALF_LENGTH,
    HEIGHT,
    LIP,
    PAPER,
    STRIP,
    THICK,
    TIP_RADIUS,
    TIPS,
    WIDTH,
    N,
    R,
)
from cyclist import (
    bend,
    body,
    graphite,
    helmet,
    joint,
    joint_cap,
    limb,
    porcelain,
    trim,
)

root = Path(os.environ["RUN"])
cache = np.load(root / "sim.npz")
pos, objects, grip, pads = [cache[k] for k in ("pos", "body", "hands", "tips")]
rng = np.random.default_rng(42)
sc = studio(1.7)
sc.cycles.samples = int(os.getenv("SPP", "24"))
sc.render.resolution_x = int(os.getenv("WIDTH", "1440"))
sc.render.resolution_y = sc.render.resolution_x * 9 // 16
sc.render.image_settings.compression = 8
sc.cycles.denoiser = "OPTIX"
sc.cycles.device = "GPU"
sc.cycles.max_bounces = 7
sc.cycles.transparent_max_bounces = 6
prefs = bpy.context.preferences.addons["cycles"].preferences
prefs.compute_device_type = "OPTIX"
for d in prefs.get_devices_for_type("OPTIX"):
    d.use = d.type == "OPTIX"
for ob in list(sc.objects):
    if ob.type == "LIGHT":
        ob.data.energy *= 0.78 if ob.location.y < 0 else 0.7
        ob.visible_glossy = ob.location.y > 0
    if ob.type == "MESH":
        ob.location.z = -0.84
sc.world.node_tree.nodes["Background"].inputs["Strength"].default_value = 0.36
# Long highlights reveal small folds on the film.
strip_light = bpy.data.lights.new("Window", "AREA")
strip_light.energy = 23
strip_light.shape = "RECTANGLE"
strip_light.size = 0.19
strip_light.size_y = 1.36
sh = bpy.data.objects.new("Side window", strip_light)
bpy.context.collection.objects.link(sh)
sh.location = (1.03, -0.21, 0.66)
sh.rotation_euler = Vector((-1.03, 0.21, -0.18)).to_track_quat("-Z", "Y").to_euler()
sun = bpy.data.lights.new("Morning", "SUN")
sun.energy = 1.7
sun.color = (1, 0.86, 0.63)
sun.angle = 0.085
lamp = bpy.data.objects.new("Sunlight", sun)
bpy.context.collection.objects.link(lamp)
lamp.rotation_euler = Vector((1.0, 0.28, -1.28)).to_track_quat("-Z", "Y").to_euler()
sc.view_settings.exposure = -0.34


def pigment(
    name,
    a,
    b,
    scale,
    stretch=(1, 1, 1),
    rough=0.48,
    amount=0.13,
    bump=0.0007,
    metal=0.0,
):
    m = mat(name, a, metal, rough)
    tree = m.node_tree
    add = tree.nodes.new
    link = tree.links.new
    coord = add("ShaderNodeTexCoord")
    mul = add("ShaderNodeVectorMath")
    mul.operation = "MULTIPLY"
    mul.inputs[1].default_value = stretch
    link(coord.outputs["Object"], mul.inputs[0])
    noise = add("ShaderNodeTexNoise")
    noise.inputs["Scale"].default_value = scale
    noise.inputs["Detail"].default_value = 5.0
    noise.inputs["Roughness"].default_value = 0.71
    link(mul.outputs[0], noise.inputs[0])
    ramp = add("ShaderNodeValToRGB")
    for el, c, x in zip(ramp.color_ramp.elements, (a, b), (0.23, 0.77)):
        el.color = (*((k / 255) ** 2.2 for k in bytes.fromhex(c)), 1)
        el.position = x
    link(noise.outputs["Fac"], ramp.inputs[0])
    pr = tree.nodes["Principled BSDF"]
    link(ramp.outputs[0], pr.inputs["Base Color"])
    normal = add("ShaderNodeBump")
    normal.inputs["Distance"].default_value = bump
    normal.inputs["Strength"].default_value = amount
    link(noise.outputs["Fac"], normal.inputs["Height"])
    link(normal.outputs[0], pr.inputs["Normal"])
    return m


def plastic(name, colour, transparency):
    # A thin diffusely transmitting film. The crease field follows material coordinates.
    m = mat(name, colour, 0.0, 0.202)
    tree = m.node_tree
    bs = tree.nodes["Principled BSDF"]
    bs.inputs["IOR"].default_value = 1.48
    bs.inputs["Coat Weight"].default_value = 0.18
    bs.inputs["Coat Roughness"].default_value = 0.17
    nodes = tree.nodes.new
    link = tree.links.new
    uv = nodes("ShaderNodeTexCoord")
    normal = None
    for scale, ratio, dist, strength in [
        (14.0, 4.6, 0.0105, 0.82),
        (99.0, 1.8, 0.0015, 0.53),
    ]:
        warp = nodes("ShaderNodeVectorMath")
        warp.operation = "MULTIPLY"
        warp.inputs[1].default_value = (ratio, 0.78, 1.0)
        link(uv.outputs["UV"], warp.inputs[0])
        folds = nodes("ShaderNodeTexNoise")
        folds.inputs["Scale"].default_value = scale
        folds.inputs["Detail"].default_value = 2.4
        folds.inputs["Roughness"].default_value = 0.51
        folds.inputs["Distortion"].default_value = 0.46
        link(warp.outputs[0], folds.inputs[0])
        crease = nodes("ShaderNodeBump")
        crease.inputs["Strength"].default_value = strength
        crease.inputs["Distance"].default_value = dist
        link(folds.outputs["Fac"], crease.inputs["Height"])
        if normal is not None:
            link(normal, crease.inputs["Normal"])
        normal = crease.outputs[0]
    link(normal, bs.inputs["Normal"])
    translucent = nodes("ShaderNodeBsdfTranslucent")
    translucent.inputs["Color"].default_value = m.diffuse_color
    link(normal, translucent.inputs["Normal"])
    mix = nodes("ShaderNodeMixShader")
    mix.inputs[0].default_value = 0.24
    link(bs.outputs[0], mix.inputs[1])
    link(translucent.outputs[0], mix.inputs[2])
    veil = nodes("ShaderNodeMixShader")
    veil.inputs[0].default_value = transparency
    link(mix.outputs[0], veil.inputs[1])
    link(nodes("ShaderNodeBsdfTransparent").outputs[0], veil.inputs[2])
    link(veil.outputs[0], tree.nodes["Material Output"].inputs[0])
    return m


poly = plastic("Frosted kitchen liner", "CCD4D7", 0.33)
welt = plastic("Heat sealed sleeve", "F2EEEA", 0.07)
channel = plastic("Folded translucent cover", "EEEFF1", 0.67)
black = mat("Seam", "141C24", 0, 0.43)
enamel = mat("Sage enamel", "729890", 0.23, 0.31)
terra = mat("Red cloth tape", "E52421", 0.0, 0.39)
weave = terra.node_tree
shader = weave.nodes["Principled BSDF"]
shader.inputs["Sheen Weight"].default_value = 0.16
noise = weave.nodes.new("ShaderNodeTexNoise")
noise.inputs["Scale"].default_value = 1050.0
noise.inputs["Detail"].default_value = 1.2
weave.links.new(
    weave.nodes.new("ShaderNodeTexCoord").outputs["UV"], noise.inputs["Vector"]
)
bump = weave.nodes.new("ShaderNodeBump")
bump.inputs["Strength"].default_value = 0.28
bump.inputs["Distance"].default_value = 0.00015
weave.links.new(noise.outputs["Fac"], bump.inputs["Height"])
weave.links.new(bump.outputs["Normal"], shader.inputs["Normal"])

plaster = pigment("Limewash", "A6ADA8", "CCD2C8", 7, bump=0.0007)
oak = pigment("Ash", "775437", "D7A477", 7, (1, 25, 32), rough=0.39)
worktop = pigment("Quartz", "B2B4AB", "E5E1D2", 62, bump=0.0003)
paper = [
    pigment("Wastepaper", "ACA68D", "FDF9DF", 87, amount=0.51, bump=0.0014),
    pigment("Kraft", "8C502A", "E6A356", 93, amount=0.49, bump=0.0012),
]
sage = mat("Leaf", "2F603B", 0, 0.61)
pear = mat("Leaf", "688846", 0, 0.48)
cabinet = mat("Cabinet", "294343", 0.06, 0.42)
rust = mat("Earthenware", "A75330", 0.0, 0.61)


def room():
    # Utility island with an oak edge.
    block((0, -0.335, -0.030), (3.1, 1.20, 0.06), worktop, 0.012)
    block((0, -0.335, -0.087), (3.0, 1.164, 0.064), oak, 0.009)
    block((0, -0.33, -0.461), (2.81, 0.98, 0.727), cabinet, 0.016)
    block((0, 1.61, 0.64), (7, 0.16, 3.8), plaster)
    for k in range(-4, 5):
        x = k * 0.422
        block((x, 1.235, -0.365), (0.417, 0.52, 0.897), cabinet, 0.008)
        rod([x - 0.084, 0.951, -0.012], [x + 0.084, 0.951, -0.012], 0.007, gold)
        for t in [-0.071, 0.071]:
            rod([x + t, 0.952, -0.012], [x + t, 0.984, -0.012], 0.006, gold)
    block((0, 1.233, 0.094), (4.0, 0.586, 0.042), oak, 0.006)
    for j in range(10):
        for i in range(-8, 9):
            block(
                ((i + 0.5 * (j % 2)) * 0.265, 1.515, 0.16 + 0.091 * j),
                (0.262, 0.02, 0.088),
                worktop,
                0.002,
            )
    for x in [-1.04, 1.04]:
        for z in [0.72, 1.29]:
            block((x, 1.39, z), (0.87, 0.285, 0.031), oak, 0.005)
            for s in [-1, 1]:
                rod(
                    (x + s * 0.326, 1.28, z - 0.01),
                    (x + s * 0.326, 1.505, z - 0.164),
                    0.01,
                    graphite,
                )
        for k, m in enumerate([ivory, trim, rust]):
            d = 0.05 + k * 0.006
            p = np.array([x + (k - 1) * 0.168, 1.345, 0.736])
            disc(p + Z * d, d, 2 * d, m, axis=Z)
            disc(p + Z * (2 * d + 0.006), d + 0.003, 0.018, oak, axis=Z)
    for k in range(3):
        x = -0.877 + 0.080 * k
        block(
            [x, 1.425, 0.29],
            (0.211, 0.036, 0.34 + 0.074 * k),
            oak,
            0.022,
            rot=Matrix.Rotation(-0.19 + k * 0.176, 3, "Y"),
        )
    for i, (x, y, z, sz) in enumerate(
        [
            (0.838, 1.22, 0.117, 1.6),
            (-1.32, 1.23, 0.114, 1.4),
            (-0.91, 0.094, 0.001, 0.95),
        ]
    ):
        p = np.array([x, y, z])
        disc(
            p + 0.076 * sz * Z,
            0.089 * sz,
            0.152 * sz,
            ivory if i != 1 else rust,
            axis=Z,
        )
        torus(
            p + 0.148 * sz * Z,
            0.089 * sz,
            0.006 * sz,
            ivory if i != 1 else rust,
            axis=Z,
        )
        disc(p + 0.154 * sz * Z, 0.083 * sz, 0.005, oak, axis=Z)
        for _ in range(26):
            a = rng.uniform(0, TAU)
            h = rng.uniform(0.14, 0.37) * sz
            radial = X * math.cos(a) + Y * math.sin(a)
            normal = np.cross(Z, radial)
            reach = rng.uniform(0.05, 0.21) * sz
            v = []
            faces = []
            for j, t in enumerate(np.linspace(0, 1, 14)):
                u = (
                    p
                    + Z * (0.14 * sz + h * (1.63 * t - 0.79 * t * t))
                    + radial * reach * t**1.3
                )
                w = 0.031 * sz * math.sin(math.pi * t) ** 0.86
                v.extend((u - normal * w, u + 0.25 * w * Z, u + normal * w))
                if j:
                    for m in (3 * j - 3, 3 * j - 2):
                        faces.append((m, m + 1, m + 4, m + 3))
            mesh("Herb", v, faces, sage if rng.random() < 0.54 else pear, smooth=True)
    # Daylight from the left.
    for j in range(-2, 6):
        shade = block((-1.82, 0.51 * j, 0.98), (0.04, 0.04, 2.52), ivory)
        shade.visible_camera = False


def bin_geometry():
    # Fixed rounded lip and straight wall match the collision surfaces.
    ring(
        Z * (HEIGHT + 0.007) / 2,
        R + THICK,
        HEIGHT - 0.007,
        THICK * 2,
        enamel,
        axis=Z,
        n=144,
    )
    torus(Z * HEIGHT, R, LIP, enamel, axis=Z, n=144, k=22)
    disc(Z * (BASE - 0.005), R + 0.002, 0.010, black, axis=Z, n=128)
    disc(Z * 0.008, 0.149, 0.015, rubber, axis=Z, n=128)
    for z, r, w, m in [
        (0.022, 0.155, 0.009, steel),
        (0.029, 0.155, 0.003, graphite),
        (0.330, 0.155, 0.006, steel),
        (0.336, 0.155, 0.002, black),
    ]:
        ring(Z * z, r, w, 0.002, m, axis=Z, n=144)
    for a in TAU * np.arange(72) / 72:
        d = R * np.array([math.cos(a), math.sin(a), 0.0]) * 1.028
        rod(d + Z * 0.046, d + Z * 0.314, 0.0013, enamel, n=8)
    block((0, -0.155, 0.187), (0.088, 0.007, 0.047), graphite, 0.006)
    data = bpy.data.curves.new("Badge", "FONT")
    data.body = "N e D O"
    data.align_x = data.align_y = "CENTER"
    data.size = 0.018
    data.extrude = 0.00036
    badge = bpy.data.objects.new("Logotype", data)
    bpy.context.collection.objects.link(badge)
    badge.rotation_euler[0] = math.pi / 2
    badge.location = (0, -0.159, 0.187)
    data.materials.append(ivory)
    for s in [-1, 1]:
        disc([s * 0.038, -0.159, 0.187], 0.0018, 0.0015, gold)
    # A shallow front pedal and linkage.
    block((0, -0.159, 0.027), (0.091, 0.071, 0.016), steel, 0.006)
    for j in range(-3, 4):
        block((j * 0.011, -0.169, 0.035), (0.004, 0.038, 0.0025), rubber, 0.001)
    disc((0, -0.138, 0.027), 0.014, 0.116, graphite, axis=X)


def orient(obj, at, rotation):
    obj.location = at
    obj.rotation_mode = "QUATERNION"
    obj.rotation_quaternion = rotation.to_quaternion()


def align(obj, a, b, ref):
    z = unit(b - a)
    x = unit(np.cross(ref, z))
    orient(obj, a, Matrix((x, np.cross(z, x), z)).transposed())


def jaw(s):
    palm = empty("Wrist")
    ball(O, (0.037, 0.04, 0.04), joint, palm)
    block((-s * 0.027, -0.015, 0), (0.049, 0.084, 0.082), porcelain, 0.015, palm)
    block((-s * 0.049, -0.015, 0), (0.019, 0.074, 0.071), graphite, 0.007, palm)
    disc((s * 0.005, -0.032, 0), 0.026, 0.028, graphite, palm)
    disc((s * 0.005, -0.05, 0), 0.021, 0.009, steel, palm)
    disc((s * 0.005, -0.057, 0), 0.014, 0.007, trim, palm)
    disc((s * 0.005, -0.062, 0), 0.006, 0.005, joint, palm, n=8)
    links = []
    for row in range(2):
        for k in [-1, 1]:
            m = empty("Finger")
            # The distal links meet the tape with their own rounded surfaces.
            block(O, [2 * TIPS, 2 * TIPS, 2 * HALF_LENGTH], joint, TIP_RADIUS, m)
            block(
                [0, 0.011 if row else -0.011, 0.002],
                [0.017, 0.005, 0.026],
                porcelain,
                0.002,
                m,
            )
            first = empty("Proximal")
            block((0, 0, 0.5), (0.016, 0.017, 0.995), graphite, 0.003, first)
            lower = empty("Knuckle")
            block((0, 0, 0.5), (0.017, 0.018, 0.98), porcelain, 0.003, lower)
            wheel = empty("Hinge")
            disc(O, 0.011, 0.021, graphite, wheel, axis=Z, n=20)
            disc(O, 0.007, 0.023, steel, wheel, axis=Z, n=20)
            links.append((m, first, lower, wheel))

    def update(center, tips):
        wrist = center + np.array([0.125 * s, 0.023, 0.013])
        palm.location = wrist
        for n, (m, first, lower, wheel) in enumerate(links):
            row = n // 2
            j = n % 2
            a, b = tips[row * 4 + j], tips[row * 4 + 2 + j]
            mid = 0.5 * (a + b)
            align(m, mid, b, Y)
            m.scale.z = 1.0 + max(0.0, np.linalg.norm(b - a) - 0.0134) / (
                2 * HALF_LENGTH
            )
            root = wrist + np.array(
                [-0.034 * s, (2 * row - 1) * 0.032 - 0.019, (2 * j - 1) * 0.024 - 0.012]
            )
            knuckle = 0.48 * root + 0.52 * b + (2 * row - 1) * 0.019 * Y
            wheel.location = knuckle
            for obj, u, v in ((first, root, knuckle), (lower, knuckle, b)):
                align(obj, u, v, Z)
                obj.scale.z = np.linalg.norm(v - u)
        return wrist

    return update


def humanoid():
    thorax = body()
    head = helmet()
    pelvis = empty("Hip")
    ball(O, (0.145, 0.112, 0.099), graphite, pelvis)
    parts = []
    for s in (-1, 1):
        up = limb("Shoulder", 0.348, 0.058, s, True)
        fore = limb("Forearm", 0.333, 0.047, s, False)
        joint_cap(up, O, s, 0.052)
        parts.append((s, up, fore, jaw(s)))
        block([0.089 * s, 0.466, -0.125], [0.128, 0.134, 0.51], graphite, 0.04)

    def update(i):
        t = i / 40.0
        reach = math.exp(-(((t - 3.88) / 0.83) ** 4))
        yaw = -0.135 * math.exp(-(((t - 0.52) / 0.56) ** 2)) + 0.133 * math.exp(
            -(((t - 1.70) / 0.57) ** 2)
        )
        lean = 0.164 + 0.23 * reach + 0.04 * math.sin(t * 1.1)
        hip = np.array([0.0, 0.458, 0.175 - 0.037 * reach])
        pelvis.location = hip
        rot = Matrix.Rotation(-math.pi / 2 + yaw, 3, "Z") @ Matrix.Rotation(
            lean, 3, "Y"
        )
        orient(thorax, hip, rot)
        eye = hip + np.array(rot) @ (0.642 * Z) + 0.032 * Z
        head_angle = 0.37 + 0.23 * reach - 0.21 * min(1, max(0, (t - 4.9) / 1.22))
        orient(
            head,
            eye,
            Matrix.Rotation(-math.pi / 2 + 1.9 * yaw, 3, "Z")
            @ Matrix.Rotation(head_angle, 3, "Y"),
        )
        for j, (s, up, fore, hand) in enumerate(parts):
            shoulder = hip + np.array(rot) @ (0.474 * Z + s * 0.188 * Y)
            wrist = hand(grip[i, j, :3], pads[i, j * 8 : j * 8 + 8])
            pole = np.array([s * 0.85, 0.48, -0.61])
            elbow = bend(shoulder, wrist, 0.348, 0.333, pole)
            align(up, elbow, shoulder, X + 0.20 * Y)
            align(fore, wrist, elbow, X + 0.20 * Y)

    return update


def litter():
    import bmesh

    trash = []
    for j in [0, 1]:
        bm = bmesh.new()
        bmesh.ops.create_icosphere(bm, subdivisions=4, radius=1)
        bm.verts.index_update()
        v = np.array([tuple(v.co) for v in bm.verts])
        f = [[a.index for a in face.verts] for face in bm.faces]
        bm.free()
        # Fold lines in wastepaper, left faceted for sharp changes in normal.
        dirs = rng.normal(size=(14, 3))
        dirs /= np.linalg.norm(dirs, axis=1)[:, None]
        folds = np.exp(-np.abs(v @ dirs.T - rng.uniform(-0.75, 0.75, len(dirs))) * 28)
        shell = (
            PAPER
            * v
            * (
                1.027
                + rng.normal(0, 0.035, (len(v), 1))
                - 0.120 * folds.max(1)[:, None]
            )
        )
        obj = mesh("Crumpled paper", shell, f, paper[j])
        obj.data.materials.append(
            mat("Printed ink", "566A72" if j == 0 else "914121", 0, 0.78)
        )
        for face in obj.data.polygons:
            a, b, c = np.array(face.center) / PAPER
            if (
                a > 0.46
                and abs(b) < 0.58
                and abs(c) < 0.45
                and int((1 + c) * 21) % 4 == 0
            ) or (a < -0.39 and abs(c - 0.35) < 0.057):
                face.material_index = 1
        trash.append(obj)

    def update(i):
        for obj, q in zip(trash, objects[i]):
            obj.location = q[:3]
            obj.rotation_mode = "QUATERNION"
            obj.rotation_quaternion = (q[6], *q[3:6])

    return update


def liner():
    count = int(cache["count"])
    backing = count - 3 * N
    faces = cache["faces"]
    outer = (faces >= backing).any(axis=1)
    if os.getenv("CUTAWAY"):
        # Remove only the cover in the inspection view. Same cache and clock.
        faces = faces[~outer]
        outer = np.zeros(len(faces), bool)
    cloth = mesh(
        "Liner and folded sleeve", pos[0, :count], faces.tolist(), poly, smooth=True
    )
    cloth.data.materials.append(welt)
    cloth.data.materials.append(channel)
    mats = np.zeros(len(faces), np.int32)
    mats[(faces < 3 * N).all(axis=1)] = 1
    mats[outer] = 2
    cloth.data.polygons.foreach_set("material_index", mats)
    uv = cloth.data.uv_layers.new()
    j, i = np.divmod(np.where(faces >= backing, faces - backing, faces), N)
    i = np.where((i == 0) & (i.max(1, keepdims=True) == N - 1), N, i)
    uv.data.foreach_set("uv", np.stack([i / N, j * 0.011], axis=-1).astype("f").ravel())
    # All surface vertices and triangles come directly from the NeDO sheet.
    tf = cache["tape_faces"]
    tape = mesh("Cloth drawtape", pos[0, count:], tf.tolist(), terra, smooth=True)
    station, column = np.divmod(tf, COLS)
    station = np.where(
        (station == 0) & (station.max(1, keepdims=True) == STRIP - 1), STRIP, station
    )
    coords = np.stack([station * 0.0064, column * WIDTH / (COLS - 1)], axis=-1)
    tape.data.uv_layers.new().data.foreach_set("uv", coords.astype("f").ravel())
    edge = tape.modifiers.new("Fabric thickness", "SOLIDIFY")
    edge.thickness = 0.00032
    edge.offset = 0.0

    def update(i):
        p = pos[i]
        for obj, v in [(cloth, p[:count]), (tape, p[count:])]:
            obj.data.vertices.foreach_set("co", v.astype("f").ravel())
            obj.data.update()

    return update


room()
bin_geometry()
robot = humanoid()
trash_update = litter()
bag_update = liner()
aim = (0.0, 0.097, 0.491)
eye = (0.415, -2.36, 1.61)
if os.getenv("DETAIL"):
    aim = (0.158, -0.012, 0.329)
    eye = (0.536, -0.414, 0.405)
sc.camera = camera("Cinch", aim, eye, 67.0 if os.getenv("DETAIL") else 45.8)
sc.camera.data.dof.use_dof = not os.getenv("DETAIL")
sc.camera.data.dof.focus_distance = float(np.linalg.norm(np.array(eye) - aim))
sc.camera.data.dof.aperture_fstop = 5.4
ids = list(range(len(pos)))
proof = os.getenv("PROOF")
if proof:
    ids = list(map(int, proof.split(",")))


def audit_geometry():
    """Check evaluated finger and cloth meshes, including bevels and tape thickness."""
    from mathutils.bvhtree import BVHTree

    def tree(obj):
        evaluated = obj.evaluated_get(bpy.context.evaluated_depsgraph_get())
        me = evaluated.to_mesh()
        try:
            me.transform(evaluated.matrix_world)
            me.calc_loop_triangles()
            vertices = np.empty(3 * len(me.vertices), dtype="f")
            triangles = np.empty(3 * len(me.loop_triangles), dtype="i")
            me.vertices.foreach_get("co", vertices)
            me.loop_triangles.foreach_get("vertices", triangles)
            return BVHTree.FromPolygons(
                vertices.reshape(-1, 3), triangles.reshape(-1, 3), all_triangles=True
            )
        finally:
            evaluated.to_mesh_clear()

    fingers = [
        ob
        for ob in sc.objects
        if ob.type == "MESH"
        and ob.parent
        and ob.parent.name.startswith(("Finger", "Proximal", "Knuckle"))
    ]
    assert len(fingers) == 32
    for i in ids:
        robot(i)
        bag_update(i)
        bpy.context.view_layer.update()
        tape = tree(sc.objects["Cloth drawtape"])
        film = tree(sc.objects["Liner and folded sleeve"])
        assert not tape.overlap(film), ("tape/liner", i)
        for ob in fingers:
            tip = tree(ob)
            assert not tape.overlap(tip), ("tape/finger", i, ob.name)
            assert not film.overlap(tip), ("liner/finger", i, ob.name)
    print(f"Checked {len(ids)} frames against {len(fingers)} finger meshes", flush=True)


if os.getenv("AUDIT"):
    audit_geometry()
    ids = []

out = root / ("proof" if proof else "frames")
out.mkdir(exist_ok=True)
for i in ids[int(os.getenv("WORKER", "0")) :: int(os.getenv("WORKERS", "1"))]:
    output = out / f"{i:04d}.png"
    if not proof and output.exists():
        continue
    robot(i)
    bag_update(i)
    trash_update(i)
    sc.render.filepath = str(output)
    bpy.ops.render.render(write_still=True)
