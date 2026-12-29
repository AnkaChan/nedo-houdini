"""NeDO liner with a cloth drawtape in a folded sleeve, contact grippers and rigid litter."""

import math
import os
import sys
from pathlib import Path

import newton
import numpy as np
import warp as wp
from newton_neural.examples.nedo_scene import finish, xform
from newton_neural.nedo import SolverNeDO

from cinch_design import (
    BALL_MASS,
    BASE,
    BIGHT,
    CLOTH_MASS,
    COLS,
    DURATION,
    FPS,
    HALF_LENGTH,
    HEIGHT,
    LAYER,
    LIP,
    PAPER,
    RATE,
    SAMPLES,
    STRIP,
    TAPE_MASS,
    THICK,
    TIP_RADIUS,
    TIPS,
    WARM,
    N,
    R,
    drawtape,
    liner,
    pads,
    path,
)

SOFT = float(os.getenv("SOFT", "6."))

WALLK = float(os.getenv("WALLK", "440."))
WALLC = 0.65 * math.sqrt(WALLK * CLOTH_MASS)


@wp.func
def friction(n: wp.vec3, v: wp.vec3, d: float, k: float, c: float, mu: float):
    f = wp.vec3()
    if d > 0.0:
        vn = wp.dot(n, v)
        vt = v - vn * n
        load = wp.max(0.0, k * d - c * vn)
        f = load * (n - mu * vt / (wp.length(vt) + 0.01))
    return f


@wp.func
def wall(u: wp.vec3, v: wp.vec3, r: float, k: float, c: float):
    n = wp.normalize(wp.vec3(u[0], u[1], 0.0))
    h = wp.vec3(0.0, 0.0, 1.0)
    a = u - n * R - h * wp.clamp(u[2], 0.001, HEIGHT)
    b = u - n * R - h * HEIGHT
    d1 = THICK + r - wp.length(a)
    d2 = LIP + r - wp.length(b)
    load = friction(h, v, BASE + r - u[2], k, c, 0.39)
    if d1 > d2:
        load += friction(wp.normalize(a), v, d1, k, c, 0.30)
    else:
        load += friction(wp.normalize(b), v, d2, k, c, 0.19)
    return load


@wp.kernel
def springs(
    p: wp.array[wp.vec3],
    p0: wp.array[wp.vec3],
    dt: float,
    e: wp.array[wp.vec2i],
    rest: wp.array[float],
    scale: wp.array[float],
    forces: wp.array[wp.vec3],
):
    idx = wp.tid()
    i = e[idx][0]
    j = e[idx][1]
    d = p[j] - p[i]
    n = wp.normalize(d)
    dl = wp.length(d) - rest[idx]
    v = wp.dot(d - (p0[j] - p0[i]), n) / dt
    load = (
        wp.where(dl < 0.0, SOFT, 76.5) * scale[idx] * dl
        + 0.03025 * wp.sqrt(scale[idx]) * v
    ) * n
    wp.atomic_add(forces, i, load)
    wp.atomic_add(forces, j, -load)
    center = (p[i] + p[j]) * 0.5
    if center[2] > 0.336 and center[2] < 0.42 and scale[idx] > 0.10:
        vel = (center - 0.5 * (p0[i] + p0[j])) / dt
        support = 0.5 * wall(center, vel, 0.0041, WALLK * 0.48, WALLC * 0.48)
        wp.atomic_add(forces, i, support)
        wp.atomic_add(forces, j, support)


@wp.kernel
def film(
    p: wp.array[wp.vec3],
    p0: wp.array[wp.vec3],
    dt: float,
    q: wp.array[wp.transform],
    old: wp.array[wp.transform],
    pf: wp.array[wp.vec3],
    f: wp.array[wp.vec3],
    torque: wp.array[wp.vec3],
):
    i = wp.tid()
    a = p[i]
    v = (a - p0[i]) / dt
    load = CLOTH_MASS * (wp.vec3(0.0, 0.0, -9.81) - DAMP * v)
    load += wall(a, v, 0.0046, WALLK, WALLC)
    for j in range(2):
        center = wp.transform_get_translation(q[j])
        d = a - center
        if wp.length(d) < PAPER + 0.005:
            vc = (center - wp.transform_get_translation(old[j])) / dt
            rot = wp.transform_get_rotation(q[j]) * wp.quat_inverse(
                wp.transform_get_rotation(old[j])
            )
            w = 2.0 * wp.sign(rot[3]) * wp.vec3(rot[0], rot[1], rot[2]) / dt
            contact = friction(
                wp.normalize(d),
                v - vc - wp.cross(w, d),
                PAPER + 0.005 - wp.length(d),
                74.5,
                0.0475,
                0.47,
            )
            load += contact
            wp.atomic_add(f, j, -contact)
            wp.atomic_add(torque, j, wp.cross(d, -contact))
    wp.atomic_add(pf, i, load)


@wp.kernel
def paper_contact(
    q: wp.array[wp.transform],
    old: wp.array[wp.transform],
    dt: float,
    clock: wp.array[int],
    tips: wp.array2d[wp.vec3],
    f: wp.array[wp.vec3],
    torque: wp.array[wp.vec3],
    pressure: wp.array[float],
):
    j = wp.tid()
    index = clock[0]
    c = wp.transform_get_translation(q[j])
    v = (c - wp.transform_get_translation(old[j])) / dt
    rot = wp.transform_get_rotation(q[j]) * wp.quat_inverse(
        wp.transform_get_rotation(old[j])
    )
    w = 2.0 * wp.sign(rot[3]) * wp.vec3(rot[0], rot[1], rot[2]) / dt
    load = wp.vec3(0.0, 0.0, -BALL_MASS * 9.81) + wall(c, v, PAPER, 4200.0, 13.0)
    t = -0.000023 * w
    mag = float(0.0)  # noqa: UP018
    for k in range(16):
        d = c - tips[index, k]
        if wp.length(d) < PAPER + TIPS:
            n = wp.normalize(d)
            dv = (
                v + wp.cross(w, -PAPER * n) - (tips[index, k] - tips[index - 1, k]) / dt
            )
            force = friction(n, dv, PAPER + TIPS - wp.length(d), 950.0, 2.1, 0.84)
            load += force
            mag += wp.length(force)
            t += wp.cross(-PAPER * n, force)
    other = wp.transform_get_translation(q[1 - j])
    d = c - other
    dv = v - (other - wp.transform_get_translation(old[1 - j])) / dt
    load += friction(wp.normalize(d), dv, 2.0 * PAPER - wp.length(d), 2700.0, 6.0, 0.25)
    wp.atomic_add(f, j, load)
    wp.atomic_add(torque, j, t)
    pressure[j] = mag


@wp.func
def bary(q: wp.vec3, a: wp.vec3, b: wp.vec3, c: wp.vec3):
    # Closest point on a triangle, including its boundary and collapsed faces.
    ab = b - a
    ac = c - a
    n = wp.cross(ab, ac)
    den = wp.dot(n, n)
    if den > 1.0e-18:
        u = wp.dot(wp.cross(q - a, ac), n) / den
        v = wp.dot(wp.cross(ab, q - a), n) / den
        if u >= 0.0 and v >= 0.0 and u + v <= 1.0:
            return wp.vec3(1.0 - u - v, u, v)
    bc = c - b
    x = wp.clamp(wp.dot(q - a, ab) / wp.max(wp.dot(ab, ab), 1.0e-14), 0.0, 1.0)
    y = wp.clamp(wp.dot(q - a, ac) / wp.max(wp.dot(ac, ac), 1.0e-14), 0.0, 1.0)
    z = wp.clamp(wp.dot(q - b, bc) / wp.max(wp.dot(bc, bc), 1.0e-14), 0.0, 1.0)
    e = wp.length(q - a - x * ab)
    f = wp.length(q - a - y * ac)
    g = wp.length(q - b - z * bc)
    if e <= f and e <= g:
        return wp.vec3(1.0 - x, x, 0.0)
    if f <= g:
        return wp.vec3(1.0 - y, 0.0, y)
    return wp.vec3(0.0, 1.0 - z, z)


# Geometry is linearized at the start of each physical step. Both feature
# coordinates and the separating normal remain fixed during the NeDO iterations.
SKIN = float(os.getenv("SKIN", ".00265"))
STIFF = float(os.getenv("STIFF", "325"))
DAMP = float(os.getenv("DAMP", "21"))
FOLD = float(os.getenv("FOLD", ".14"))
HARD = float(os.getenv("HARD", "400"))
CAPACITY = 65536


@wp.kernel
def midpoint(p: wp.array[wp.vec3], edges: wp.array[wp.vec2i], out: wp.array[wp.vec3]):
    i = wp.tid()
    e = edges[i]
    out[i] = 0.5 * (p[e[0]] + p[e[1]])


@wp.func
def record_contact(
    ids: wp.vec4i,
    w: wp.vec4,
    d: wp.vec3,
    total: wp.array[int],
    features: wp.array[wp.vec4i],
    weights: wp.array[wp.vec4],
    normals: wp.array[wp.vec3],
):
    if wp.dot(d, d) < (SKIN + 0.0012) * (SKIN + 0.0012):
        slot = wp.atomic_add(total, 0, 1)
        if slot < CAPACITY:
            features[slot] = ids
            weights[slot] = w
            normals[slot] = wp.normalize(d)
        else:
            wp.atomic_max(total, 1, 1)


@wp.kernel
def vertex_face(
    grid: wp.uint64,
    p: wp.array[wp.vec3],
    faces: wp.array[wp.vec3i],
    cent: wp.array[wp.vec3],
    count: int,
    total: wp.array[int],
    features: wp.array[wp.vec4i],
    weights: wp.array[wp.vec4],
    normals: wp.array[wp.vec3],
):
    i = wp.tid()
    q = p[i]
    for j in wp.hash_grid_query(grid, q, 0.023):
        if j >= faces.shape[0]:
            continue
        t = faces[j]
        a = t[0]
        b = t[1]
        c = t[2]
        if a >= count or i == a or i == b or i == c:
            continue
        if wp.length(q - cent[j]) > 0.023:
            continue
        w = bary(q, p[a], p[b], p[c])
        d = q - (w[0] * p[a] + w[1] * p[b] + w[2] * p[c])
        record_contact(
            wp.vec4i(i, a, b, c),
            wp.vec4(1.0, -w[0], -w[1], -w[2]),
            d,
            total,
            features,
            weights,
            normals,
        )


@wp.kernel
def edge_edge(
    grid: wp.uint64,
    p: wp.array[wp.vec3],
    edges: wp.array[wp.vec2i],
    mids: wp.array[wp.vec3],
    offset: int,
    total: wp.array[int],
    features: wp.array[wp.vec4i],
    weights: wp.array[wp.vec4],
    normals: wp.array[wp.vec3],
):
    i = wp.tid()
    a = edges[i][0]
    b = edges[i][1]
    u = p[b] - p[a]
    uu = wp.dot(u, u)
    center = mids[i]
    for idx in wp.hash_grid_query(grid, center, 0.026):
        j = idx - offset
        if j <= i:
            continue
        c = edges[j][0]
        e = edges[j][1]
        if a == c or a == e or b == c or b == e:
            continue
        r = center - mids[j]
        if wp.dot(r, r) > 0.026 * 0.026:
            continue
        v = p[e] - p[c]
        vv = wp.dot(v, v)
        uv = wp.dot(u, v)
        det = uu * vv - uv * uv
        if det < 1.0e-18:
            continue
        ur = wp.dot(u, r)
        vr = wp.dot(v, r)
        s = (uv * vr - vv * ur) / det
        t = (uu * vr - uv * ur) / det
        if wp.abs(s) < 0.5 and wp.abs(t) < 0.5:
            d = r + s * u - t * v
            record_contact(
                wp.vec4i(a, b, c, e),
                wp.vec4(0.5 - s, 0.5 + s, t - 0.5, -0.5 - t),
                d,
                total,
                features,
                weights,
                normals,
            )


@wp.kernel
def contact_response(
    p: wp.array[wp.vec3],
    p0: wp.array[wp.vec3],
    dt: float,
    pf: wp.array[wp.vec3],
    total: wp.array[int],
    features: wp.array[wp.vec4i],
    weights: wp.array[wp.vec4],
    normals: wp.array[wp.vec3],
):
    i = wp.tid()
    if i >= total[0]:
        return
    ids = features[i]
    w = weights[i]
    n = normals[i]
    d = wp.vec3()
    dv = wp.vec3()
    for j in range(4):
        k = ids[j]
        d += w[j] * p[k]
        dv += w[j] * (p[k] - p0[k])
    depth = SKIN - wp.dot(d, n)
    if depth > 0.0:
        f = friction(n, dv / dt, depth, STIFF, 0.042, 0.105)
        f += n * HARD * wp.max(0.0, depth - SKIN + 0.0018)
        for j in range(4):
            wp.atomic_add(pf, ids[j], w[j] * f)


# Prevent a crease from turning inside out. Edge pairs sharing a vertex are
# excluded from edge contact, so they also need a local bending response.
CREASE = float(os.getenv("CREASE", "85"))


@wp.kernel
def hinges(p: wp.array[wp.vec3], pairs: wp.array[wp.vec4i], pf: wp.array[wp.vec3]):
    h = pairs[wp.tid()]
    a = h[0]
    b = h[1]
    c = h[2]
    d = h[3]
    e = p[b] - p[a]
    den = wp.max(wp.dot(e, e), 1.0e-9)
    s = wp.dot(p[c] - p[a], e) / den
    t = wp.dot(p[d] - p[a], e) / den
    u = p[c] - p[a] - s * e
    v = p[d] - p[a] - t * e
    x = wp.normalize(u)
    y = wp.normalize(v)
    length = wp.length(x - y)
    if length < 1.10:
        n = wp.normalize(x - y)
        gain = CREASE * 0.000049 * (1.10 - length)
        fc = (n - x * wp.dot(n, x)) * gain / wp.max(wp.length(u), 0.004)
        fd = -(n - y * wp.dot(n, y)) * gain / wp.max(wp.length(v), 0.004)
        wp.atomic_add(pf, c, fc)
        wp.atomic_add(pf, d, fd)
        wp.atomic_add(pf, a, (s - 1.0) * fc + (t - 1.0) * fd)
        wp.atomic_add(pf, b, -s * fc - t * fd)


def adjacent_triangles(faces):
    incident = {}
    for i, j, k in faces:
        for a, b, c in ((i, j, k), (j, k, i), (k, i, j)):
            incident.setdefault((min(a, b), max(a, b)), []).append(c)
    from itertools import combinations

    return np.array(
        [
            [a, b, c, d]
            for (a, b), ids in incident.items()
            for c, d in combinations(ids, 2)
        ],
        dtype="i",
    )


@wp.kernel
def sheet_bend(p: wp.array[wp.vec3], pf: wp.array[wp.vec3]):
    i = wp.tid()
    a = i - i % N + (i + N - 1) % N
    b = i - i % N + (i + 1) % N
    curv = FOLD * (p[a] + p[b] - 2.0 * p[i])
    wp.atomic_add(pf, i, 2.0 * curv)
    wp.atomic_add(pf, a, -curv)
    wp.atomic_add(pf, b, -curv)


@wp.kernel
def centers(p: wp.array[wp.vec3], faces: wp.array[wp.vec3i], cent: wp.array[wp.vec3]):
    i = wp.tid()
    f = faces[i]
    cent[i] = (p[f[0]] + p[f[1]] + p[f[2]]) / 3.0


@wp.kernel
def sleeve_contact(
    grid: wp.uint64,
    faces: wp.array[wp.vec3i],
    p: wp.array[wp.vec3],
    p0: wp.array[wp.vec3],
    dt: float,
    count: int,
    pf: wp.array[wp.vec3],
    mu: float,
    stiff: float,
    pressure: wp.array[float],
):
    # Distributed triangle reactions. Search by position, never by tape index.
    tid = wp.tid() % SAMPLES
    i = count + tid
    other = count + (tid + COLS) % SAMPLES
    mid = wp.tid() >= SAMPLES
    q = p[i]
    q0 = p0[i]
    if mid:
        q = 0.5 * (p[i] + p[other])
        q0 = 0.5 * (p0[i] + p0[other])
    load = wp.vec3()
    mag = float(0.0)  # noqa: UP018
    # Select a single closest nonlocal tape facet for each vertex.
    nearest = int(-1)  # noqa: UP018, RUF046
    distance = 2.0 * LAYER
    weights = wp.vec3()
    for j in wp.hash_grid_query(grid, q, 0.020):
        if j >= faces.shape[0]:
            continue
        face = faces[j]
        a = face[0]
        b = face[1]
        c = face[2]
        if a >= count:
            if mid:
                continue
            # Consecutive rows share a cell. Ignore them across the cyclic seam.
            diff = (tid / COLS - (a - count) / COLS + STRIP) % STRIP
            if diff <= 2 or diff >= STRIP - 1:
                continue
            if wp.length(q - p[a]) > 0.017:
                continue
            uv = bary(q, p[a], p[b], p[c])
            sep = wp.length(q - uv[0] * p[a] - uv[1] * p[b] - uv[2] * p[c])
            if sep < distance:
                distance = sep
                nearest = j
                weights = uv
            continue
        if wp.length(q - p[a]) > 0.030:
            continue
        w = bary(q, p[a], p[b], p[c])
        d = q - (w[0] * p[a] + w[1] * p[b] + w[2] * p[c])
        depth = 0.00395 - wp.length(d)
        if depth > 0.0:
            dv = (
                q
                - q0
                - w[0] * (p[a] - p0[a])
                - w[1] * (p[b] - p0[b])
                - w[2] * (p[c] - p0[c])
            )
            f = friction(wp.normalize(d), dv / dt, depth, stiff, 0.043, mu)
            load += f
            mag += wp.length(f)
            wp.atomic_add(pf, a, -w[0] * f)
            wp.atomic_add(pf, b, -w[1] * f)
            wp.atomic_add(pf, c, -w[2] * f)
    if nearest >= 0:
        face = faces[nearest]
        a = face[0]
        b = face[1]
        c = face[2]
        w = weights
        d = q - w[0] * p[a] - w[1] * p[b] - w[2] * p[c]
        dv = (
            q
            - q0
            - w[0] * (p[a] - p0[a])
            - w[1] * (p[b] - p0[b])
            - w[2] * (p[c] - p0[c])
        )
        f = friction(
            wp.normalize(d), dv / dt, 2.0 * LAYER - distance, 480.0, 0.059, 0.22
        )
        load += f
        wp.atomic_add(pf, a, -w[0] * f)
        wp.atomic_add(pf, b, -w[1] * f)
        wp.atomic_add(pf, c, -w[2] * f)
    if mid:
        wp.atomic_add(pf, i, 0.5 * load)
        wp.atomic_add(pf, other, 0.5 * load)
    else:
        wp.atomic_add(pf, i, load)
    wp.atomic_add(pressure, 4, mag)


@wp.kernel
def tape_contact(
    p: wp.array[wp.vec3],
    p0: wp.array[wp.vec3],
    dt: float,
    count: int,
    clock: wp.array[int],
    tips: wp.array2d[wp.vec3],
    pf: wp.array[wp.vec3],
    pressure: wp.array[float],
    mu: float,
    bend: float,
    shear: wp.array2d[wp.vec3],
):
    tid = wp.tid()
    i = count + tid
    a = p[i]
    v = (a - p0[i]) / dt
    load = TAPE_MASS * (wp.vec3(0.0, 0.0, -9.81) - 7.0 * v) + wall(
        a, v, LAYER, 850.0, 0.25
    )
    index = clock[0]
    # Two distinct phalanges on each side of the pinch. Include the sides
    # and end faces, so a strip slipping off an edge still feels the finger.
    for h in range(8):
        k = 4 * (h / 2) + h % 2
        slot = h * SAMPLES + tid
        shear[index % 2, slot] = wp.vec3()
        mid = 0.5 * (tips[index, k] + tips[index, k + 2])
        u = a - mid
        if wp.abs(u[0]) < 0.021 and wp.abs(u[1]) < 0.016 and wp.abs(u[2]) < 0.016:
            inner = wp.vec3(
                HALF_LENGTH - TIP_RADIUS, TIPS - TIP_RADIUS, TIPS - TIP_RADIUS
            )
            d = u - wp.vec3(
                wp.clamp(u[0], -inner[0], inner[0]),
                wp.clamp(u[1], -inner[1], inner[1]),
                wp.clamp(u[2], -inner[2], inner[2]),
            )
            depth = TIP_RADIUS + LAYER - wp.length(d)
            if depth > 0.0:
                prev = 0.5 * (tips[index - 1, k] + tips[index - 1, k + 2])
                rel = v - (mid - prev) / dt
                n = wp.normalize(d)
                vn = wp.dot(n, rel)
                normal = wp.max(0.0, 680.0 * depth - 0.106 * vn)
                vt = rel - n * vn
                trial = shear[(index - 1) % 2, slot] + dt * vt
                trial -= n * wp.dot(trial, n)
                elastic = trial * wp.min(
                    475.0, mu * normal / wp.max(wp.length(trial), 1.0e-10)
                )
                shear[index % 2, slot] = elastic / 475.0
                ft = elastic + 0.08 * vt
                load += normal * n - ft * wp.min(
                    1.0, mu * normal / wp.max(wp.length(ft), 1.0e-10)
                )
                wp.atomic_add(pressure, 2 + h / 4, normal)
    # Discrete curvature energy along warp and weft. No preferred world frame.
    for direction in range(2):
        step = COLS
        if direction == 1:
            if tid % COLS == 0 or tid % COLS == COLS - 1:
                continue
            step = 1
        left = count + (tid + SAMPLES - step) % SAMPLES
        right = count + (tid + step) % SAMPLES
        curvature = bend * (p[left] + p[right] - 2.0 * a)
        load += 2.0 * curvature
        wp.atomic_add(pf, left, -curvature)
        wp.atomic_add(pf, right, -curvature)
    wp.atomic_add(pf, i, load)


@wp.kernel
def fingertip_interior(
    p: wp.array[wp.vec3],
    p0: wp.array[wp.vec3],
    dt: float,
    faces: wp.array[wp.vec3i],
    clock: wp.array[int],
    tips: wp.array2d[wp.vec3],
    pf: wp.array[wp.vec3],
    pressure: wp.array[float],
    mu: float,
    shear: wp.array2d[wp.vec3],
):
    # Subdivide each cloth facet in barycentric coordinates. The vertices
    # already have separate friction histories. The extra samples resolve
    # sliding over a fillet even when all vertices clear the fingertip.
    j = wp.tid()
    ids = faces[j / 7]
    s = j % 7
    w = wp.vec3(1.0 / 3.0, 1.0 / 3.0, 1.0 / 3.0)
    if s < 6:
        w[s / 2] = 0.0
        w[(s / 2 + 1 + s % 2) % 3] = 2.0 / 3.0
    q = wp.vec3()
    dq = wp.vec3()
    for r in range(3):
        q += w[r] * p[ids[r]]
        dq += w[r] * (p[ids[r]] - p0[ids[r]])
    i = clock[0]
    for h in range(8):
        k = 4 * (h / 2) + h % 2
        slot = 8 * SAMPLES + j * 8 + h
        shear[i % 2, slot] = wp.vec3()
        mid = 0.5 * (tips[i, k] + tips[i, k + 2])
        u = q - mid
        if wp.abs(u[0]) < 0.021 and wp.abs(u[1]) < 0.016 and wp.abs(u[2]) < 0.016:
            inner = wp.vec3(
                HALF_LENGTH - TIP_RADIUS, TIPS - TIP_RADIUS, TIPS - TIP_RADIUS
            )
            d = u - wp.vec3(
                wp.clamp(u[0], -inner[0], inner[0]),
                wp.clamp(u[1], -inner[1], inner[1]),
                wp.clamp(u[2], -inner[2], inner[2]),
            )
            depth = TIP_RADIUS + 0.00155 - wp.length(d)
            if depth > 0.0:
                prev = 0.5 * (tips[i - 1, k] + tips[i - 1, k + 2])
                n = wp.normalize(d)
                rel = (dq - (mid - prev)) / dt
                vn = wp.dot(n, rel)
                normal = wp.max(0.0, 175.0 * depth - 0.016 * vn)
                vt = rel - n * vn
                trial = shear[(i - 1) % 2, slot] + dt * vt
                trial -= n * wp.dot(trial, n)
                elastic = trial * wp.min(
                    125.0, mu * normal / wp.max(wp.length(trial), 1.0e-10)
                )
                shear[i % 2, slot] = elastic / 125.0
                ft = elastic + 0.01 * vt
                load = normal * n - ft * wp.min(
                    1.0, mu * normal / wp.max(wp.length(ft), 1.0e-10)
                )
                for r in range(3):
                    wp.atomic_add(pf, ids[r], w[r] * load)
                wp.atomic_add(pressure, 2 + h / 4, normal)


@wp.kernel
def textile(
    p: wp.array[wp.vec3],
    p0: wp.array[wp.vec3],
    dt: float,
    edges: wp.array[wp.vec2i],
    lengths: wp.array[float],
    weights: wp.array[float],
    stiff: float,
    pf: wp.array[wp.vec3],
):
    # Longitudinal, transverse and diagonal shear springs.
    t = wp.tid()
    i = edges[t][0]
    j = edges[t][1]
    d = p[j] - p[i]
    n = wp.normalize(d)
    dl = wp.length(d) - lengths[t]
    axial = n * (
        stiff * weights[t] * dl
        + 0.066 * wp.sqrt(weights[t]) * wp.dot(n, d - p0[j] + p0[i]) / dt
    )
    wp.atomic_add(pf, i, axial)
    wp.atomic_add(pf, j, -axial)


@wp.kernel
def step_clock(clock: wp.array[int]):
    clock[0] += 1


class SurfaceContacts:
    """One spatial index for the sleeve, liner and drawtape."""

    def __init__(self, faces, count):
        self.faces = wp.array(faces, dtype=wp.vec3i)
        film_faces = faces[faces[:, 0] < count]
        surface = np.concatenate(
            [film_faces[:, [0, 1]], film_faces[:, [1, 2]], film_faces[:, [2, 0]]]
        )
        self.pairs = wp.array(adjacent_triangles(film_faces), dtype=wp.vec4i)
        self.surface = wp.array(
            np.unique(np.sort(surface, axis=1), axis=0), dtype=wp.vec2i
        )
        # A single grid and a single descriptor per CUDA replay. Face entries
        # precede edge entries. Queries filter by index before loading topology.
        self.points = wp.empty(len(faces) + len(self.surface), dtype=wp.vec3)
        self.cent = self.points[: len(faces)]
        self.mid = self.points[len(faces) :]
        self.grid = wp.HashGrid(32, 32, 48)
        self.grid.reserve(len(self.points))
        self.contacts_buf = [
            wp.zeros(2, dtype=int),
            wp.empty(CAPACITY, dtype=wp.vec4i),
            wp.empty(CAPACITY, dtype=wp.vec4),
            wp.empty(CAPACITY, dtype=wp.vec3),
        ]
        self.count = count

    def detect(self, p):
        self.contacts_buf[0][:1].zero_()
        wp.launch(midpoint, len(self.surface), [p, self.surface, self.mid])
        wp.launch(centers, len(self.faces), [p, self.faces, self.cent])
        self.grid.build(self.points, 0.019)
        wp.launch(
            edge_edge,
            len(self.surface),
            [
                self.grid.id,
                p,
                self.surface,
                self.mid,
                len(self.faces),
                *self.contacts_buf,
            ],
        )
        wp.launch(
            vertex_face,
            self.count,
            [
                self.grid.id,
                p,
                self.faces,
                self.cent,
                self.count,
                *self.contacts_buf,
            ],
        )


class Bag(SolverNeDO):
    def __init__(self, m, count, tip_pos, edges, rest, scales, tape, faces):
        super().__init__(
            m, iterations=9, precision="fp32", initialization="inertia-full"
        )
        self.surface_contacts = SurfaceContacts(faces, count)
        self.count = count
        self.tips = wp.array(tip_pos, dtype=wp.vec3)
        self.indices = wp.array(edges, dtype=wp.vec2i)
        self.rest = wp.array(rest, dtype=float)
        self.scales = wp.array(scales, dtype=float)
        links, lengths, weights = tape
        self.links = wp.array(links + count, dtype=wp.vec2i)
        self.lengths = wp.array(lengths, dtype=float)
        self.weights = wp.array(weights, dtype=float)
        self.facets = wp.array(faces[faces[:, 0] >= count], dtype=wp.vec3i)
        self.slide = float(os.getenv("SLIDE", ".01"))
        self.contact = float(os.getenv("CONTACT", "460"))
        self.bend = float(os.getenv("BEND", "8"))
        self.shear = wp.zeros((2, 8 * (SAMPLES + 7 * len(self.facets))), dtype=wp.vec3)
        self.clock = wp.zeros(1, dtype=int)
        self.mu = float(os.getenv("TAPE_MU", "1.05"))
        self.pressure = wp.zeros(5, dtype=float)
        self.k = float(os.getenv("K", "1000."))

    def advance(self, a, b, ctrl):
        wp.launch(step_clock, 1, [self.clock])
        self.surface_contacts.detect(a.particle_q)
        self.step(a, b, ctrl, None, 1 / RATE)

    def _evaluate_forces(self, state_in, state_out, control, contacts, dt):
        super()._evaluate_forces(state_in, state_out, control, contacts, dt)
        p = state_in.particle_q
        p0 = self.particle_q_prev
        body = [state_in.body_q, self.body_q_prev]
        pf = self.particle_forces
        forces = [pf, self.body_forces, self.body_torques]
        wp.launch(
            springs,
            len(self.rest),
            [p, p0, dt, self.indices, self.rest, self.scales, pf],
        )
        wp.launch(film, self.count, [p, p0, dt, *body, *forces])
        wp.launch(
            contact_response,
            CAPACITY,
            [p, p0, dt, pf, *self.surface_contacts.contacts_buf],
        )
        wp.launch(
            hinges,
            len(self.surface_contacts.pairs),
            [p, self.surface_contacts.pairs, pf],
        )
        wp.launch(sheet_bend, 41 * N, [p, pf])
        self.pressure.zero_()
        wp.launch(
            paper_contact,
            2,
            [
                *body,
                dt,
                self.clock,
                self.tips,
                self.body_forces,
                self.body_torques,
                self.pressure,
            ],
        )
        wp.launch(
            textile,
            len(self.links),
            [p, p0, dt, self.links, self.lengths, self.weights, self.k, pf],
        )
        wp.launch(
            tape_contact,
            SAMPLES,
            [
                p,
                p0,
                dt,
                self.count,
                self.clock,
                self.tips,
                pf,
                self.pressure,
                self.mu,
                self.bend,
                self.shear,
            ],
        )
        wp.launch(
            fingertip_interior,
            len(self.facets) * 7,
            [
                p,
                p0,
                dt,
                self.facets,
                self.clock,
                self.tips,
                pf,
                self.pressure,
                self.mu,
                self.shear,
            ],
        )
        wp.launch(
            sleeve_contact,
            2 * SAMPLES,
            [
                self.surface_contacts.grid.id,
                self.surface_contacts.faces,
                p,
                p0,
                dt,
                self.count,
                pf,
                self.slide,
                self.contact,
                self.pressure,
            ],
        )


def run(root):
    wp.set_device("cuda:0")
    b = newton.ModelBuilder(gravity=(0.0, 0.0, 0.0))
    x, faces, e, rest, scale = liner()
    for pt in x:
        b.add_particle(pos=wp.vec3(*pt), vel=wp.vec3(), mass=CLOTH_MASS, radius=0.0046)
    count = len(x)
    times = np.arange(round((DURATION + WARM) * RATE) + 1) / RATE - WARM
    hands = []
    fingers = []
    tape, tape_faces, links, lengths0, weights = drawtape()
    cable = np.linalg.norm(np.roll(tape, -COLS, axis=0) - tape, axis=1)
    for pt in tape:
        b.add_particle(pos=wp.vec3(*pt), vel=wp.vec3(), mass=TAPE_MASS, radius=LAYER)
    for s in (-1, 1):
        h = path(times, s)
        hands.append(h)
        fingers.append(np.array([row[:3] + pads(s, *row[3:]) for row in h]))
        inertia = 0.4 * BALL_MASS * PAPER**2
        b.add_body(
            xform=xform(*h[0, :3]),
            mass=BALL_MASS,
            inertia=wp.mat33(inertia, 0.0, 0.0, 0.0, inertia, 0.0, 0.0, 0.0, inertia),
            lock_inertia=True,
        )
    tip_pos = np.concatenate(fingers, axis=1).astype("f")
    model = finish(b)
    sim = Bag(
        model,
        count,
        tip_pos,
        e,
        rest,
        scale,
        (links, lengths0, weights),
        np.vstack([faces, tape_faces + count]),
    )
    a, z = model.state(), model.state()
    ctrl = model.control()

    def pair():
        sim.advance(a, z, ctrl)
        sim.advance(z, a, ctrl)

    pair()
    with wp.ScopedCapture() as cap:
        pair()
    for _ in range(round(WARM * RATE) // 2 - 1):
        wp.capture_launch(cap.graph)
    pos, body, pressure, stats = [], [], [], []
    for i in range(round(float(os.getenv("SEC", DURATION)) * FPS) + 1):
        p = a.particle_q.numpy()
        q = a.body_q.numpy()
        assert not sim.surface_contacts.contacts_buf[0].numpy()[1]
        pos.append(p)
        body.append(q)
        pressure.append(sim.pressure.numpy())
        tape = p[count:]
        lengths = np.linalg.norm(np.roll(tape, -COLS, axis=0) - tape, axis=1)
        hem = p[:N]
        stats.append(
            np.array(
                [
                    lengths.sum() / COLS,
                    (lengths / cable).max(),
                    np.linalg.norm(hem[:, :2], axis=1).max(),
                    hem[:, 2].mean(),
                    np.linalg.norm(np.roll(hem, -1, axis=0) - hem, axis=1).sum(),
                ]
            )
        )
        if i % 10 == 0 or i < 4 or i == round(DURATION * FPS):
            print(
                i,
                i / FPS,
                "line",
                np.round(stats[-1], 3),
                "grip",
                np.round(pressure[-1], 2),
                "balls",
                q[:, 2].round(3),
                "tapes",
                p[count + COLS * (BIGHT // 2) + 1 :: SAMPLES // 2, [0, 2]]
                .round(3)
                .ravel(),
                "hem",
                p[:N, 2].min().round(3),
                p[:N, 2].max().round(3),
                flush=True,
            )
        assert (
            np.isfinite(p).all()
            and np.abs(p).max() < 2.0
            and np.abs(q[:, :3]).max() < 2.0
        )
        if i / FPS >= DURATION:
            break
        for _ in range(RATE // (2 * FPS)):
            wp.capture_launch(cap.graph)
    sample = slice(round(WARM * RATE), None, RATE // FPS)
    np.savez(
        root / "sim.npz",
        pos=pos,
        body=body,
        hands=np.stack(hands, axis=1)[sample],
        tips=tip_pos[sample],
        pressure=pressure,
        stats=stats,
        faces=faces,
        edges=e,
        rest=rest,
        tape_faces=tape_faces,
        tape_edges=links,
        tape_rest=lengths0,
        tape_weights=weights,
        tape_k=sim.k,
        tape_bend=sim.bend,
        contact=sim.contact,
        tape_mu=sim.mu,
        slide=sim.slide,
        count=count,
        fps=FPS,
    )


if __name__ == "__main__":
    run(Path(sys.argv[1]))
