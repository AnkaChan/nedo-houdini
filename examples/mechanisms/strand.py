"""Hollow brake hose and helical meshes attached to rod material coordinates."""

import numpy as np

from atelier import TAU, X, Y, Z, mat, mesh, ring, rod, unit
from automaton import playback
from conduit import BORE, CABLE_RADIUS, SLEEVES, SUBDIV, smoothpath


def finish(name, hexcolor, metal, roughness, grain):
    paint = mat(name, hexcolor, metal, roughness)
    nt = paint.node_tree
    noise = nt.nodes.new("ShaderNodeTexNoise")
    coord = nt.nodes.new("ShaderNodeTexCoord")
    # Generated coordinates stay attached to the undeformed mesh.
    noise.inputs["Scale"].default_value = grain
    noise.inputs["Detail"].default_value = 2.0
    nt.links.new(coord.outputs["Generated"], noise.inputs["Vector"])
    bump = nt.nodes.new("ShaderNodeBump")
    bump.inputs["Strength"].default_value = 0.19
    bump.inputs["Distance"].default_value = 0.000007
    nt.links.new(noise.outputs["Fac"], bump.inputs["Height"])
    nt.links.new(bump.outputs["Normal"], nt.nodes["Principled BSDF"].inputs["Normal"])
    if name.startswith("Drawn steel"):
        # Vary surface finish along each wire. Rest-space coordinates are
        # preserved on all shape keys, including the Blender subframes.
        scale = nt.nodes.new("ShaderNodeVectorMath")
        scale.operation = "MULTIPLY"
        scale.inputs[1].default_value = (365.0, 160.0, 380.0)
        nt.links.new(coord.outputs["Generated"], scale.inputs[0])
        wear = nt.nodes.new("ShaderNodeTexNoise")
        wear.inputs["Scale"].default_value = 1.0
        wear.inputs["Detail"].default_value = 5.0
        wear.inputs["Roughness"].default_value = 0.67
        nt.links.new(scale.outputs[0], wear.inputs["Vector"])
        ramp = nt.nodes.new("ShaderNodeValToRGB")
        base = paint.diffuse_color[:3]
        ramp.color_ramp.elements[0].position = 0.24
        ramp.color_ramp.elements[0].color = (*[0.26 * v**2.2 for v in base], 1.0)
        ramp.color_ramp.elements[1].position = 0.71
        ramp.color_ramp.elements[1].color = (*[1.25 * v**2.2 for v in base], 1.0)
        nt.links.new(wear.outputs[0], ramp.inputs[0])
        nt.links.new(ramp.outputs[0], nt.nodes["Principled BSDF"].inputs["Base Color"])
    return paint


def unit_rows(v):
    return v / np.linalg.norm(v, axis=-1, keepdims=True)


def sleeve(path, paints):
    # The outer jacket, terminal, lip and bore belong to one annular manifold.
    axis = unit_rows(np.gradient(path, axis=0))
    arc = np.r_[0, np.cumsum(np.linalg.norm(np.diff(path, axis=0), axis=-1))]
    length = arc[-1]
    # axial station, radius and material of the face leading to the next ring
    mouth = [
        (0.0, BORE, 0),
        (0.0, 0.00293, 1),
        (0.0, 0.00312, 2),
        (0.00012, 0.00329, 2),
        (0.00012, 0.00464, 2),
        (0.00036, 0.00492, 2),
        (0.0011, 0.00504, 3),
        (0.00165, 0.00504, 2),
        (0.00178, 0.00496, 2),
        (0.002, 0.00496, 2),
        (0.00212, 0.00504, 2),
        (0.008, 0.00504, 2),
        (0.00816, 0.00492, 3),
        (0.0088, 0.00492, 2),
        (0.009, 0.00504, 2),
        (0.0102, 0.00504, 2),
        (0.0105, 0.00470, 4),
        (0.01052, 0.0042, 4),
    ]
    profile = mouth + [(s, 0.0042, 4) for s in arc if 0.0106 < s < length - 0.0106]
    profile += [
        (length - s, r, mouth[i - 1][2] if i else 0)
        for i, (s, r, _) in reversed(list(enumerate(mouth)))
    ]
    profile += [(s, BORE, 0) for s in arc[-2:0:-1]]
    n = 64
    angle = np.arange(n) * TAU / n
    rings = []
    faces = []
    ids = []
    ref = Z.copy()
    for i, (s, r, paint) in enumerate(profile):
        center = np.array([np.interp(s, arc, v) for v in path.T])
        t = unit(np.array([np.interp(s, arc, v) for v in axis.T]))
        b = unit(np.cross(t, ref))
        ref = np.cross(b, t)
        rings.append(
            center + r * (np.outer(np.cos(angle), ref) + np.outer(np.sin(angle), b))
        )
        for j in range(n):
            k = (j + 1) % n
            next_ring = (i + 1) % len(profile)
            faces.append((n * i + j, n * i + k, n * next_ring + k, n * next_ring + j))
            ids.append(paint)
    ob = mesh("Open jacket", np.vstack(rings), faces, paints[0], smooth=True)
    for m in paints[1:]:
        ob.data.materials.append(m)
    ob.data.polygons.foreach_set("material_index", np.array(ids, np.int32))
    for e in ob.data.edges:
        i, j = (v // n for v in e.vertices)
        if i == j and (
            profile[i][0] == profile[i - 1][0]
            or profile[i][0] == profile[(i + 1) % len(profile)][0]
        ):
            e.use_edge_sharp = True


def helical_wire(d, line):
    # Interpolate centre positions and cross-section roll from NeDO. The pitch
    # uses rest arc length. No animation clock enters the helix or the shader.
    q = d["poses"][:, 6:, 3:]
    x, y, z, w = q.transpose(2, 0, 1)
    local_x = np.stack(
        [1 - 2 * (y * y + z * z), 2 * (x * y + z * w), 2 * (x * z - y * w)], axis=-1
    )
    frames = unit_rows(
        np.concatenate(
            [local_x[:, :1], local_x[:, 1:] + local_x[:, :-1], local_x[:, -1:]], axis=1
        )
    )
    step = np.linalg.norm(np.diff(d["wire"], axis=0), axis=1)
    # Use more sections near the mouth in the macro view.
    stations = np.concatenate(
        [
            np.arange(0.0, 1.0, 1.0 / (36 if 16 <= j < 22 else 12)) + j
            for j in range(len(step))
        ]
        + [[len(step)]]
    )
    seg = np.minimum(stations.astype(int), len(step) - 1)
    u = stations - seg

    def interp(p):
        return (p[:, seg] * (1 - u[:, None]) + p[:, seg + 1] * u[:, None]).astype("f")

    p = interp(line)
    tang = unit_rows(np.gradient(p, stations, axis=1)).astype("f")
    b = unit_rows(np.cross(tang, interp(frames)))
    a = np.cross(b, tang)
    length = np.r_[0, np.cumsum(step)][seg] + u * step[seg]
    lay = TAU * length / 0.022
    # A central bundle and twelve separately meshed helices.
    from caliper import flex

    flex("Cable core", line, 0.001055, mat("Inner steel", "4d5961", 0.75, 0.39), 16)
    wires = [
        finish("Drawn steel " + str(i), c, 0.87, r, 2200.0)
        for i, (c, r) in enumerate(
            [("d3d4d0", 0.265), ("b0b8bf", 0.32), ("979eaa", 0.30), ("d2cabc", 0.29)]
        )
    ]
    n = 10
    phi = np.arange(n, dtype="f") * (TAU / n)
    faces = [
        (i * n + j, i * n + (j + 1) % n, (i + 1) * n + (j + 1) % n, (i + 1) * n + j)
        for i in range(len(stations) - 1)
        for j in range(n)
    ]
    faces.extend(
        [
            tuple(reversed(range(n))),
            tuple(range((len(stations) - 1) * n, len(stations) * n)),
        ]
    )
    for j, m in enumerate([0, 2, 1, 0, 3, 1, 2, 0, 1, 3, 0, 1]):
        phase = lay + TAU * j / 12.0
        radial = a * np.cos(phase[:, None]).astype("f") + b * np.sin(
            phase[:, None]
        ).astype("f")
        center = p + 0.00137 * radial
        across = unit_rows(
            np.cross(np.gradient(center, stations, axis=1), radial)
        ).astype("f")
        rings = center[:, :, None] + (CABLE_RADIUS - 0.00137) * (
            radial[:, :, None] * np.cos(phi[:, None])
            + across[:, :, None] * np.sin(phi[:, None])
        )
        playback(f"Lay {j + 1:02d}", rings.reshape(len(q), -1, 3), faces, wires[m], 0)


def cable(d, line, gun, petrol):
    pts = d["wire"]
    axis = smoothpath(pts)
    paints = [
        mat("Bore", "111819", 0.08, 0.54),
        mat("Polymer liner", "bdbfb5", 0.15, 0.42),
        finish("Ferrule", "9ba9ad", 0.85, 0.29, 230.0),
        finish("Brass collar", "cb9653", 0.74, 0.34, 170.0),
        finish("Bowden jacket", "182126", 0.1, 0.48, 350.0),
    ]
    for lo, hi in SLEEVES:
        sleeve(axis[lo * SUBDIV : hi * SUBDIV + 1], paints)
    helical_wire(d, line)
    # All supports start at the outer wall, leaving the lumen open.
    p = pts[2]
    rod(p - 0.006 * X - 0.004 * Z, p - 0.006 * X - 0.025 * Z, 0.0033, gun)
    for j, sign in [(18, 1), (40, -1)]:
        p = pts[j] + sign * 0.006 * X
        toward = unit(0.034 * Y - 0.025 * Z)
        rod(p + 0.004 * toward, p + 0.034 * Y - 0.025 * Z, 0.004, gun)
        ring(
            p + 0.034 * Y - 0.025 * Z,
            0.0165,
            0.011,
            0.002,
            gun,
            axis=unit(pts[j + 1] - pts[j - 1]),
        )
