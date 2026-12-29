"""Small indexed-mesh tools. All lengths are in metres, Z is up."""

from math import cos, pi, sin

import bpy
import numpy as np
from mathutils import Matrix, Vector
from mathutils.geometry import interpolate_bezier

TAU = 2 * pi
X, Y, Z = np.eye(3)
O = np.zeros(3)


def unit(v):
    return v / np.linalg.norm(v)


def mat(name, color, metal=0.0, rough=0.35):
    m = bpy.data.materials.new(name)
    m.use_nodes = True
    p = m.node_tree.nodes.get("Principled BSDF")
    m.diffuse_color = (*(v / 255 for v in bytes.fromhex(color)), 1.0)
    p.inputs["Base Color"].default_value = (*(v**2.2 for v in m.diffuse_color[:3]), 1.0)
    p.inputs["Metallic"].default_value = metal
    p.inputs["Roughness"].default_value = rough
    return m


bpy.ops.wm.read_factory_settings(use_empty=True)
ink = mat("Graphite", "222a30", 0.46, 0.32)
rubber = mat("Rubber", "171a1d", 0, 0.54)
steel = mat("Nickel", "c5cfd0", 0.86, 0.24)
alloy = mat("Brushed aluminium", "758086", 0.73, 0.34)
gold = mat("Champagne", "edb860", 0.76, 0.25)
bronze = mat("Bronze", "b16a32", 0.67, 0.33)
ivory = mat("Porcelain", "ffedd0", 0.12, 0.28)
orange = mat("Vermilion", "e75424", 0.26, 0.28)
petrol = mat("Bottle enamel", "09665f", 0.37, 0.23)
navy = mat("Peacock enamel", "073945", 0.45, 0.28)
floor = mat("Warm plaster", "c9c6bd", 0, 0.72)


def empty(name, at=O, parent=None):
    ob = bpy.data.objects.new(name, None)
    bpy.context.collection.objects.link(ob)
    ob.parent = parent
    ob.location = at
    ob.empty_display_size = 0.01
    return ob


def mesh(name, v, f, m, parent=None, smooth=False, bevel=0):
    data = bpy.data.meshes.new(name)
    data.from_pydata(v, [], f)
    data.materials.append(m)
    data.update()
    if smooth:
        data.polygons.foreach_set("use_smooth", np.ones(len(f), bool))
    obj = bpy.data.objects.new(name, data)
    bpy.context.collection.objects.link(obj)
    obj.parent = parent
    if bevel:
        b = obj.modifiers.new("Rolled edge", "BEVEL")
        b.width = bevel
        b.segments = 3
        b.harden_normals = True
        obj.modifiers.new("Faces", "WEIGHTED_NORMAL")
    return obj


def block(c, d, m, bevel=0, parent=None, rot=None):
    dim = np.array(d) / 2
    pts = (
        np.array(
            [
                (-1, -1, -1),
                (1, -1, -1),
                (1, 1, -1),
                (-1, 1, -1),
                (-1, -1, 1),
                (1, -1, 1),
                (1, 1, 1),
                (-1, 1, 1),
            ]
        )
        * dim
    )
    if rot is not None:
        pts = pts @ np.array(rot).T
    return mesh(
        "Block",
        pts + c,
        [(3, 2, 1, 0), (4, 5, 6, 7), (0, 1, 5, 4), (1, 2, 6, 5), (2, 3, 7, 6), (3, 0, 4, 7)],
        m,
        parent,
        bevel=bevel,
    )


def sections(name, rings, m, parent=None, caps=True, smooth=True, closed=False, bevel=0):
    n = len(rings[0])
    k = len(rings)
    faces = []
    for a in range(k if closed else k - 1):
        for i in range(n):
            j = (i + 1) % n
            b = (a + 1) % k
            faces.append((a * n + i, a * n + j, b * n + j, b * n + i))
    if caps:
        faces.extend([tuple(reversed(range(n))), tuple(range((k - 1) * n, k * n))])
    ob = mesh(name, np.vstack(rings), faces, m, parent, smooth, bevel)
    if caps:
        for i in (-1, -2):
            ob.data.polygons[i].use_smooth = False
        for e in ob.data.edges:
            if max(e.vertices) < n or min(e.vertices) >= (k - 1) * n:
                e.use_edge_sharp = True
    return ob


def tube(path, r, m, parent=None, n=16):
    p = np.asarray(path, float)
    radii = np.broadcast_to(r, len(p))
    tangent = np.gradient(p, axis=0)
    ref = np.eye(3)[np.argmin(np.abs(tangent[0]))]
    a = np.arange(n) * TAU / n
    rings = []
    for point, t, rad in zip(p, tangent, radii):
        z = unit(t)
        y = unit(np.cross(z, ref))
        ref = np.cross(y, z)
        rings.append(point + rad * (np.outer(np.cos(a), ref) + np.outer(np.sin(a), y)))
    return sections("Tube", rings, m, parent)


def rod(p, q, r, m, parent=None, n=24):
    return tube([p, q], r, m, parent, n)


def disc(c, r, w, m, parent=None, axis=Y, n=48):
    return rod(np.array(c) - axis * w / 2, np.array(c) + axis * w / 2, r, m, parent, n)


def ring(c, r, w, t, m, parent=None, n=96, axis=Y):
    u = unit(np.cross(axis, X if abs(axis[0]) < 0.9 else Z))
    v = np.cross(axis, u)
    a = np.arange(n) * TAU / n
    radial = np.outer(np.cos(a), u) + np.outer(np.sin(a), v)
    obj = sections(
        "Rim",
        [c + radial * rr + axis * h for rr, h in [(r, -w / 2), (r, w / 2), (r - t, w / 2), (r - t, -w / 2)]],
        m,
        parent,
        False,
        True,
        True,
    )
    for e in obj.data.edges:
        if e.vertices[0] // n == e.vertices[1] // n:
            e.use_edge_sharp = True
    return obj


def torus(c, r, t, m, parent=None, axis=Y, n=96, k=12):
    u = unit(np.cross(axis, X if abs(axis[0]) < 0.9 else Z))
    v = np.cross(axis, u)
    a = np.arange(n) * TAU / n
    radial = np.outer(np.cos(a), u) + np.outer(np.sin(a), v)
    return sections(
        "Bead",
        [c + radial * (r + t * cos(p)) + axis * (t * sin(p)) for p in np.arange(k) * TAU / k],
        m,
        parent,
        False,
        True,
        True,
    )


def ball(c, r, m, parent=None):
    a = np.arange(32) * TAU / 32
    return sections(
        "Dome",
        [
            c + np.array(r) * np.column_stack([np.cos(a) * cos(p), np.sin(a) * cos(p), np.full(32, sin(p))])
            for p in np.linspace(-1.568, 1.568, 17)
        ],
        m,
        parent,
    )


def bez(p, q, r, s, n=18):
    return np.array(interpolate_bezier(*map(Vector, [p, q, r, s]), n))


def spin(v, theta):
    return np.array(Matrix.Rotation(theta, 3, "Y")) @ v


def key(obj, frame, *channels):
    for ch in channels:
        obj.keyframe_insert(ch, frame=frame)


def animate_y(obj, values):
    for i, a in enumerate(values):
        obj.rotation_euler[1] = float(a)
        key(obj, i + 1, "rotation_euler")


def gear(radius, count, inner, width, material, parent, offset=0.0, bike=False):
    # Profile around a roller seat or a symmetric involute-like flank.
    profile = (
        [
            (0, -0.00412),
            (0.12, -0.00386),
            (0.21, -0.00317),
            (0.28, -0.00228),
            (0.35, 0.00035),
            (0.44, 0.004),
            (0.56, 0.004),
            (0.65, 0.00035),
            (0.72, -0.00228),
            (0.79, -0.00317),
            (0.88, -0.00386),
        ]
        if bike
        else [
            (0, -0.007),
            (0.18, -0.007),
            (0.24, -0.005),
            (0.29, 0.0002),
            (0.37, 0.00545),
            (0.63, 0.00545),
            (0.71, 0.0002),
            (0.76, -0.005),
            (0.82, -0.007),
        ]
    )
    p = np.array([(offset + (i + t) * TAU / count, h + radius) for i in range(count) for t, h in profile])
    vec = np.column_stack([np.sin(p[:, 0]), np.zeros(len(p)), np.cos(p[:, 0])])
    return sections(
        f"Sprocket {count}T",
        [
            vec * r + Y * y
            for r, y in [
                (p[:, 1, None], -width / 2),
                (p[:, 1, None], width / 2),
                (inner, width / 2),
                (inner, -width / 2),
            ]
        ],
        material,
        parent,
        False,
        False,
        True,
        0.00032 if bike else 0.00065,
    )


def studio(size):
    sc = bpy.context.scene
    sc.render.engine = "CYCLES"
    sc.render.fps = 60
    sc.cycles.samples = 14
    sc.cycles.use_denoising = True
    sc.cycles.max_bounces = 6
    sc.cycles.sample_clamp_indirect = 4.0
    sc.render.use_persistent_data = True
    sc.render.resolution_percentage = 100
    sc.render.image_settings.file_format = "PNG"
    sc.view_settings.view_transform = "AgX"
    sc.view_settings.look = "AgX - Medium High Contrast"
    sc.world = bpy.data.worlds.new("Cyclorama")
    sc.world.use_nodes = True
    sc.world.node_tree.nodes["Background"].inputs["Color"].default_value = (0.51, 0.57, 0.67, 1.0)
    sc.world.node_tree.nodes["Background"].inputs["Strength"].default_value = 0.58

    def softbox(pos, power, span, color):
        lamp = bpy.data.lights.new("Softbox", "AREA")
        lamp.energy = power * size**2
        lamp.shape = "DISK"
        lamp.size = span * size
        lamp.color = color
        o = bpy.data.objects.new("Softbox", lamp)
        bpy.context.collection.objects.link(o)
        o.location = Vector(pos) * size
        o.rotation_euler = (Vector((0, 0, 0.4 * size)) - o.location).to_track_quat("-Z", "Y").to_euler()

    softbox((-1.15, -1.8, 2.1), 112, 1.35, (1, 0.86, 0.72))
    softbox((1.5, 0.9, 1.65), 148, 1.2, (0.94, 0.97, 1))
    softbox((1.6, -1.6, 0.8), 48, 1.0, (0.78, 0.89, 1.0))
    softbox((-1.0, 1.0, 1.4), 70, 0.72, (1, 0.87, 0.7))
    block((0, 0, -0.025), (150, 150, 0.05), floor)
    return sc


def camera(name, aim, eye, lens):
    data = bpy.data.cameras.new(name)
    cam = bpy.data.objects.new(name, data)
    bpy.context.collection.objects.link(cam)
    cam.location = eye
    cam.rotation_euler = (Vector(aim) - Vector(eye)).to_track_quat("-Z", "Y").to_euler()
    cam.data.lens = lens
    cam.data.clip_start = 0.01
    return cam
