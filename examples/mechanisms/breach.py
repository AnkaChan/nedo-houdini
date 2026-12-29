"""Excavate a breach in an erodible embankment. Metres, Z up, flow along X."""

import math
import os
import sys
from pathlib import Path

import newton
import numpy as np
import warp as wp
from newton_neural.examples.nedo_scene import finish
from newton_neural.nedo import SolverNeDO

from spillway import (
    BAFFLES,
    BASE,
    BIN,
    DECK,
    DROP,
    DURATION,
    FPS,
    HALF,
    SILL,
    START,
    TOE,
    WALL,
    stroke,
    width,
)

RATE = 960
DX = 0.0216
# Paired controls retain the initial geometry and material of the 18 mm release.
CONTROL = os.getenv("SAND_CONTROL", "")
SLIDING_ONLY = CONTROL == "sliding"
DG = 0.018 if CONTROL else 0.012
GRAIN_RHO = 2190.0 if CONTROL else 2520.0
KN = 265000.0 if CONTROL else 410000.0
CN = 144.0 if CONTROL else 295.0
# Permanent indentation persists for the lifetime of a compressed pair.
YIELD_DEPTH = 0.0008
PLASTIC_FRACTION = 0.55
MAX_SET = 0.0012
PREROLL = 0.0 if CONTROL else 2.5
H = DX * 2.0
MW = 1000.0 * DX**3
MS = GRAIN_RHO * math.pi * DG**3 / 6.0
K = 315.0 / (64.0 * math.pi * H**3) * MW
G = 45.0 * MW / (math.pi * H**4)
WIDTH = 0.54
L = -1.52
R = 1.74
C = 0.8
S = 0.6

# Bucket section, in the vertical plane facing the machine. Pin at (0,0).
EDGE = np.array(
    [
        [0.058, 0.00],
        [-0.098, -0.018],
        [-0.158, -0.139],
        [-0.116, -0.249],
        [0.002, -0.288],
        [0.172, -0.288],
    ],
    "f",
)


@wp.func
def repel(d: float, n: wp.vec3, v: wp.vec3, mu: float):
    f = wp.vec3(0.0)
    if d > 0.0:
        vn = wp.dot(n, v)
        vt = v - vn * n
        mag = wp.max(0.0, 320000.0 * d - 510.0 * vn)
        f = mag * (n - mu * vt / (wp.length(vt) + 0.01))
    return f


# Tangential displacement at a sticking contact is carried across substeps.
# Use acceleration units for the contact laws of equal-mass grains.
KT = 88000.0
CT = 97.0
MU = 0.78
MAX_G = 48
MAX_W = 640
SKIN = 0.005


@wp.func
def shear(xi: wp.vec3, n: wp.vec3, vt: wp.vec3, normal: float, mu: float, dt: float):
    # Rotate the stored spring into the new tangent plane and integrate slip.
    x = xi - wp.dot(xi, n) * n + dt * vt
    limit = mu * normal
    x *= wp.min(1.0, limit / (KT * wp.length(x) + 1.0e-12))
    t = KT * x + CT * vt
    t *= wp.min(1.0, limit / (wp.length(t) + 1.0e-12))
    return x, t


@wp.func
def grain_contact(u: wp.vec3, dv: wp.vec3, history: wp.vec4, dt: float):
    xi = wp.vec3(history[0], history[1], history[2])
    permanent = float(0.0)  # noqa: UP018
    a = wp.vec3(0.0)
    x = wp.vec3(0.0)
    r = wp.length(u)
    if r < DG and r > 1.0e-7:
        n = u / r
        vn = wp.dot(dv, n)
        depth = DG - r
        if wp.static(not SLIDING_ONLY and DG < 0.015):
            # Bilinear loading curve, steeper unloading. No tensile force.
            permanent = wp.max(
                history[3], wp.min(MAX_SET, PLASTIC_FRACTION * (depth - YIELD_DEPTH))
            )
        if depth <= permanent:
            return wp.vec4(0.0, 0.0, 0.0, permanent), wp.vec3(0.0)
        normal = wp.max(0.0, KN * (depth - permanent) - CN * vn)
        x, t = shear(xi, n, dv - vn * n, normal, MU, dt)
        if wp.static(SLIDING_ONLY):
            vt = dv - vn * n
            t = normal * MU * vt / (wp.length(vt) + 0.0025)
        a = normal * n - t
    return wp.vec4(x[0], x[1], x[2], permanent), a


@wp.func
def contact(u: wp.vec3, dv: wp.vec3, xi: wp.vec3, dt: float):
    state, force = grain_contact(u, dv, wp.vec4(xi[0], xi[1], xi[2], 0.0), dt)
    return wp.vec3(state[0], state[1], state[2]), force


@wp.kernel
def neighbours(
    grid: wp.uint64,
    p: wp.array[wp.vec3],
    vel: wp.array[wp.vec3],
    ns: int,
    old_ids: wp.array2d[int],
    old_count: wp.array[int],
    old_hist: wp.array2d[wp.vec4],
    ids: wp.array2d[int],
    count: wp.array[int],
    hist: wp.array2d[wp.vec4],
    water_ids: wp.array2d[int],
    wc: wp.array[int],
    overflow: wp.array[int],
):
    i = wp.hash_grid_point_id(grid, wp.tid())
    u = p[i]
    ng = int(0)  # noqa: UP018, RUF046
    nw = int(0)  # noqa: UP018, RUF046
    for j in wp.hash_grid_query(grid, u, H + SKIN):
        delta = u - p[j]
        r2 = wp.dot(delta, delta)
        if i < ns and j < ns:
            if j != i and r2 < (DG + SKIN) * (DG + SKIN):
                if ng < MAX_G:
                    xi = wp.vec4(0.0)
                    if r2 < DG * DG:
                        for k in range(old_count[i]):
                            if old_ids[k, i] == j:
                                xi = old_hist[k, i]
                                break
                        xi, _unused = grain_contact(
                            delta, vel[i] - vel[j], xi, 1.0 / float(RATE)
                        )
                    ids[ng, i] = j
                    hist[ng, i] = xi
                ng += 1
        elif r2 < (H + SKIN) * (H + SKIN):
            if nw < MAX_W:
                water_ids[nw, i] = j
            nw += 1
    if i < ns:
        count[i] = wp.min(ng, MAX_G)
    wc[i] = wp.min(nw, MAX_W)
    if ng > MAX_G or nw > MAX_W:
        wp.atomic_add(overflow, 0, 1)


@wp.kernel
def density(
    p: wp.array[wp.vec3],
    ns: int,
    rho: wp.array[float],
    water_ids: wp.array2d[int],
    wc: wp.array[int],
):
    i = wp.tid() + ns
    u = p[i]
    total = float(0.0)  # noqa: UP018
    for k in range(wc[i]):
        j = water_ids[k, i]
        if j >= ns:
            d = u - p[j]
            w = wp.max(0.0, 1.0 - wp.dot(d, d) / (H * H))
            total += w * w * w
    rho[i] = K * total


@wp.func
def wall_load(overlap: float, n: wp.vec3, v: wp.vec3, mu: float):
    # Linear compliant contact, integrated over a step against a stationary plane.
    h = 1.0 / float(RATE)
    vn = wp.dot(v, n)
    vt = v - vn * n
    pen = overlap - vn * h
    result = wp.vec3(0.0)
    if pen > 0.0:
        k = 1600000.0
        c = 1600.0
        normal = wp.max(0.0, (k * pen - c * vn) / (1.0 + h * (c + h * k)))
        result = (
            normal * n - wp.min(mu * normal / (wp.length(vt) + 0.0001), 1.0 / h) * vt
        )
    return result


@wp.kernel
def boundaries(
    p: wp.array[wp.vec3],
    vel: wp.array[wp.vec3],
    bed_hist: wp.array[wp.vec3],
    ns: int,
    f: wp.array[wp.vec3],
    blocks: wp.array[wp.vec3],
):
    i = wp.tid()
    u = p[i]
    v = vel[i]
    sand = i < ns
    m = wp.where(sand, MS, MW)
    r0 = wp.where(sand, DG * 0.5, DX * 0.5)
    mu = wp.where(sand, 0.83, 0.002)
    a = wp.vec3(0.0)
    x = u[0]
    y = u[1]
    z = u[2]
    # Intersect the divider, cap and taper planes. The upper face catches
    # material that lands on the coping as the raised tool crosses the wall.
    wid = SILL + (WIDTH - SILL) * wp.clamp(
        wp.max((-0.48 - x) / 0.4, (x - 0.44) / 0.6), 0.0, 1.0
    )
    grad = float(0.0)  # noqa: UP018
    if x > -0.88 and x < -0.48:
        grad = -(WIDTH - SILL) / 0.4
    if x > 0.44 and x < 1.04:
        grad = (WIDTH - SILL) / 0.6
    a += wall_load(r0 - wid - y, wp.normalize(wp.vec3(grad, 1.0, 0.0)), v, mu)
    normal = wp.normalize(wp.vec3(grad, -1.0, 0.0))
    gap = wid - y
    if z - WALL > gap:
        gap = z - WALL
        normal = wp.vec3(0.0, 0.0, 1.0)
    if y - BIN > gap:
        gap = y - BIN
        normal = wp.vec3(0.0, 1.0, 0.0)
    a += wall_load(r0 - gap, normal, v, mu)
    # Corner distances are continuous when a grain flies past the hopper.
    for j in range(2):
        sign = wp.where(j == 0, -1.0, 1.0)
        lateral = 0.785 - sign * (x - 0.005)
        if lateral > BIN - y:
            a += wall_load(r0 - lateral, wp.vec3(-sign, 0.0, 0.0), v, mu)
        else:
            a += wall_load(r0 - BIN + y, wp.vec3(0.0, -1.0, 0.0), v, mu)
    a += wall_load(y - 1.6 + r0, wp.vec3(0.0, -1.0, 0.0), v, mu)
    a += wall_load(L + r0 - x, wp.vec3(1.0, 0.0, 0.0), v, mu)
    a += wall_load(x - R + r0, wp.vec3(-1.0, 0.0, 0.0), v, mu)
    height = float(DECK)
    slope = float(0.0)  # noqa: UP018
    if y <= BIN:
        slope = wp.where(x > START and x < TOE, DROP, 0.0)
        height = -DROP * wp.clamp(x - START, 0.0, TOE - START)
        if x > 1.1 and z < -0.12:
            for j in range(8):
                d = u - blocks[j * 2]
                size = blocks[j * 2 + 1]
                vec = d - wp.vec3(
                    wp.clamp(d[0], -size[0], size[0]),
                    wp.clamp(d[1], -size[1], size[1]),
                    wp.clamp(d[2], -size[2], size[2]),
                )
                a += wall_load(r0 - wp.length(vec), wp.normalize(vec), v, mu)
    ground = wp.normalize(wp.vec3(slope, 0.0, 1.0))
    base = wall_load(height + r0 - z, ground, v, wp.where(sand, 0.0, mu))
    if sand:
        vt = v - wp.dot(v, ground) * ground
        xi, t = shear(
            bed_hist[i], ground, vt, wp.dot(base, ground), mu, 1.0 / float(RATE)
        )
        bed_hist[i] = xi
        if wp.static(SLIDING_ONLY):
            t = (
                wp.min(
                    mu * wp.dot(base, ground) / (wp.length(vt) + 0.0001), float(RATE)
                )
                * vt
            )
        base -= t
    f[i] = m * (a + base)


@wp.kernel
def forces(
    ids: wp.array2d[int],
    count: wp.array[int],
    hist: wp.array2d[wp.vec4],
    water_ids: wp.array2d[int],
    wc: wp.array[int],
    p: wp.array[wp.vec3],
    old: wp.array[wp.vec3],
    rho: wp.array[float],
    ns: int,
    dt: float,
    tool: wp.array[wp.vec3],
    edge: wp.array[wp.vec2],
    f: wp.array[wp.vec3],
    work: wp.array[wp.vec3],
    touched: wp.array[int],
    drag: float,
):
    i = wp.tid()
    u = p[i]
    v = (u - old[i]) / dt
    sand = i < ns
    m = wp.where(sand, MS, MW)
    r0 = wp.where(sand, DG * 0.5, DX * 0.5)
    mu = wp.where(sand, 0.67, 0.002)
    a = wp.vec3(0.0, 0.0, -9.81)
    exchange = wp.vec3(0.0)
    if sand:
        for k in range(count[i]):
            j = ids[k, i]
            dv = v - (p[j] - old[j]) / dt
            _trial, force = grain_contact(u - p[j], dv, hist[k, i], dt)
            a += force
    for k in range(wc[i]):
        j = water_ids[k, i]
        d = u - p[j]
        r = wp.length(d)
        if r > 1.0e-7 and r < H:
            n = d / r
            w = 1.0 - r / H
            dv = v - (p[j] - old[j]) / dt
            if not sand and j >= ns:
                pi = wp.max(0.0, rho[i] - 995.0) / (rho[i] * rho[i])
                pj = wp.max(0.0, rho[j] - 995.0) / (rho[j] * rho[j])
                a += G * 115.0 * (pi + pj) * w * w * n - 0.85 * w * dv
                # Short-range pressure correction for nearly coincident samples.
                if r < 0.73 * DX:
                    a += (
                        wp.max(0.0, 75000.0 * (0.73 * DX - r) - 18.0 * wp.dot(n, dv))
                        * n
                    )
            else:
                # The same interaction with opposite sign on the other phase.
                depth = 0.5 * (DG + DX) - r
                load = float(0.0)  # noqa: UP018
                if depth > 0.0:
                    load = wp.max(0.0, 136000.0 * depth - 41.0 * wp.dot(n, dv))
                exchange += (2.0 * MW * MS / (MW + MS)) * (load * n - drag * w * w * dv)
    a += exchange / m
    # Closest point on the bucket's bent skin and capped side plates.
    b = tool[0]
    speed = tool[1]
    co = wp.cos(b[2])
    si = wp.sin(b[2])
    angle = tool[2][0]
    cs = C * wp.cos(angle) - S * wp.sin(angle)
    sn = S * wp.cos(angle) + C * wp.sin(angle)
    omega = tool[2][1]
    rel = u - BASE * wp.vec3(C, S, 0.0)
    x = cs * rel[0] + sn * rel[1] + BASE - b[0]
    z = u[2] - b[1]
    y = -sn * rel[0] + cs * rel[1]
    hit = wp.vec3(0.0)
    if x * x + y * y + z * z < 0.19:
        q = wp.vec2(co * x + si * z, -si * x + co * z)
        inside = bool(True)  # noqa: UP018
        best = float(1.0)  # noqa: UP018
        delta = wp.vec2(0.0)
        dy = y - wp.clamp(y, -HALF, HALF)
        for k in range(6):
            e = edge[k]
            seg = edge[(k + 1) % 6] - e
            if seg[0] * (q - e)[1] < seg[1] * (q - e)[0]:
                inside = False
            if k < 5:
                diff = (
                    q
                    - e
                    - seg * wp.clamp(wp.dot(q - e, seg) / wp.dot(seg, seg), 0.0, 1.0)
                )
                if wp.dot(diff, diff) < best:
                    best = wp.dot(diff, diff)
                    delta = diff
        if inside and wp.abs(wp.abs(y) - HALF) < wp.sqrt(best + dy * dy):
            delta = wp.vec2(0.0)
            dy = y - wp.sign(y) * HALF
        dx = co * delta[0] - si * delta[1]
        dz = si * delta[0] + co * delta[1]
        norm = wp.vec3(cs * dx - sn * dy, sn * dx + cs * dy, dz)
        vb = wp.vec3(
            cs * (speed[0] - speed[2] * z) - omega * rel[1],
            sn * (speed[0] - speed[2] * z) + omega * rel[0],
            speed[1] + speed[2] * x,
        )
        hit = repel(r0 + 0.006 - wp.length(norm), wp.normalize(norm), v - vb, mu * 0.66)
    if wp.length(hit) > 0.0:
        touched[i] = 1
    work[i] = wp.vec3(wp.length(hit) * m, exchange[0], wp.length(exchange))
    wp.atomic_add(f, i, m * (a + hit))


@wp.kernel
def update_tool(next_pose: wp.array[wp.vec3], tool: wp.array[wp.vec3]):
    tool[0] = next_pose[0]
    tool[1] = next_pose[1]
    tool[2] = next_pose[2]


class Flume(SolverNeDO):
    def __init__(self, m, ns):
        super().__init__(
            m, iterations=8, precision="fp32", initialization="inertia-full"
        )
        self.n = m.particle_count
        self.ns = ns
        self.blocks = wp.array(
            np.array(BAFFLES).reshape(-1, 3) * np.tile([[1.0], [0.5]], (8, 1)),
            dtype=wp.vec3,
        )
        self.grid = wp.HashGrid(80, 40, 40, device=m.device)
        self.grid.reserve(self.n)
        self.pairs = [
            (
                wp.empty((MAX_G, ns), dtype=int),
                wp.zeros(ns, dtype=int),
                wp.empty((MAX_G, ns), dtype=wp.vec4),
            )
            for _ in range(2)
        ]
        self.phase = 0
        self.bed_hist = wp.zeros(ns, dtype=wp.vec3)
        self.wids = wp.empty((MAX_W, self.n), dtype=int)
        self.wc = wp.zeros(self.n, dtype=int)
        self.overflow = wp.zeros(1, dtype=int)
        self.rho = wp.zeros(self.n, dtype=float)
        self.work = wp.zeros(self.n, dtype=wp.vec3)
        self.touched = wp.zeros(self.n, dtype=int)
        self.tool = wp.zeros(3, dtype=wp.vec3)
        self.edge = wp.array(EDGE, dtype=wp.vec2)
        self.drag = float(os.getenv("DRAG", "13"))

    def advance(self, a, b, ctrl):
        wp.launch(
            boundaries,
            self.n,
            [
                a.particle_q,
                a.particle_qd,
                self.bed_hist,
                self.ns,
                a.particle_f,
                self.blocks,
            ],
        )
        self.grid.build(a.particle_q, H + SKIN)
        previous = self.pairs[self.phase]
        self.phase = 1 - self.phase
        wp.launch(
            neighbours,
            self.n,
            [
                self.grid.id,
                a.particle_q,
                a.particle_qd,
                self.ns,
                *previous,
                *self.pairs[self.phase],
                self.wids,
                self.wc,
                self.overflow,
            ],
        )
        self.step(a, b, ctrl, None, 1 / RATE)

    def _evaluate_forces(self, state_in, state_out, control, contacts, dt):
        super()._evaluate_forces(state_in, state_out, control, contacts, dt)
        p = state_in.particle_q
        if self.n > self.ns:
            wp.launch(
                density, self.n - self.ns, [p, self.ns, self.rho, self.wids, self.wc]
            )
        wp.launch(
            forces,
            self.n,
            [
                *self.pairs[self.phase],
                self.wids,
                self.wc,
                p,
                self.particle_q_prev,
                self.rho,
                self.ns,
                dt,
                self.tool,
                self.edge,
                self.particle_forces,
                self.work,
                self.touched,
                self.drag,
            ],
        )


def bed(dry):
    b = newton.ModelBuilder(gravity=(0.0, 0.0, 0.0))
    rng = np.random.default_rng(591)

    def add(pts, m, r):
        noise = 0.00028 if CONTROL else 0.00018
        for v in pts + rng.uniform(-noise, noise, pts.shape):
            b.add_particle(pos=wp.vec3(*v), vel=wp.vec3(), mass=m, radius=r)

    x, y, z = (
        np.mgrid[-50:51, -35:36, 0:39] if CONTROL else np.mgrid[-69:70, -67:68, 0:58]
    )
    mask = (x + y + z) % 2 == 0
    x, y, z = np.stack([x[mask], y[mask], z[mask]]) * (DG * 0.709)
    z += DG * 0.51
    x -= 0.075
    valid = (z < 0.482 - 1.0 * np.maximum(abs(x + 0.075) - 0.042, 0)) & (
        abs(y) < width(x) - DG * 0.50
    )
    add(np.stack([x[valid], y[valid], z[valid]], 1), MS, DG / 2)
    ns = len(b.particle_q)
    if not dry:
        x, y, z = np.mgrid[:71, -24:25, :18] * DX
        x += L + DX / 2
        z += DX / 2
        valid = (x < (-0.141 - (0.482 - z))) & (abs(y) < width(x) - DX * 0.47)
        add(np.stack([x[valid], y[valid], z[valid]], 1), MW, DX / 2)
    print("sand", ns, "water", len(b.particle_q) - ns, flush=True)
    return finish(b), ns


def run(path, mode):
    if CONTROL and (CONTROL not in ("sliding", "history") or mode != "idle"):
        raise ValueError("SAND_CONTROL requires idle mode and a sliding or history law")
    wp.set_device("cuda:0")
    m, ns = bed(mode == "dry")
    s = Flume(m, ns)
    a, b = m.state(), m.state()
    ctrl = m.control()
    second = wp.zeros(3, dtype=wp.vec3)

    def pair():
        s.advance(a, b, ctrl)
        wp.launch(update_tool, 1, [second, s.tool])
        s.advance(b, a, ctrl)

    n = round(float(os.getenv("SEC", str(DURATION))) * FPS) + 1
    # Drive a moving boundary with continuous poses, interpolated at each substep.
    q = stroke(np.arange(n * RATE // FPS + 1) / RATE, float(os.getenv("OFFSET", "0")))
    if mode == "two":
        q[round(6.5 * RATE) :] = q[round(6.5 * RATE)]
    if mode == "idle":
        q[:] = q[0]
    dq = np.diff(q, axis=0) * RATE
    motions = np.stack(
        [q[1:, :3], dq[:, :3], np.column_stack([q[1:, 3], dq[:, 3], dq[:, 3] * 0])], 1
    ).astype("f")
    # Hold the bucket clear and advance the same state through gravity settling.
    # Capture an A -> B -> A pair. This also preserves both history buffers.
    warmsteps = round(PREROLL * RATE)
    assert warmsteps % 2 == 0
    rest = np.array([q[0, :3], np.zeros(3), [q[0, 3], 0.0, 0.0]], dtype="f")
    settlement = []
    if warmsteps:
        s.tool.assign(rest)
        second.assign(rest)
        pair()
        with wp.ScopedCapture() as cap:
            pair()
        for step in range(2, warmsteps, 2):
            wp.capture_launch(cap.graph)
            if (step + 2) % (RATE // 4) == 0:
                current = a.particle_q.numpy()
                settlement.append(
                    [
                        float(step + 2) / RATE,
                        float(current[:ns, 2].max()),
                        float(
                            np.quantile(
                                np.linalg.norm(a.particle_qd.numpy()[:ns], axis=1), 0.95
                            )
                        ),
                    ]
                )
                print("settling", settlement[-1], flush=True)
        assert not s.touched.numpy().any()
    pos = []
    loads = []
    for i in range(n):
        assert not s.overflow.numpy()[0], "particle neighbour list exceeded capacity"
        p = a.particle_q.numpy()
        assert np.isfinite(p).all() and abs(p).max() < 2.5
        pos.append(p)
        if i % 20 == 0:
            print("bin", (p[:, 1] > BIN).sum(), "water .25", (p[ns:, 0] > 0.25).sum())
            if mode == "wet":
                (path.parent / "samples").mkdir(exist_ok=True)
                np.savez(
                    path.parent / "samples" / f"{i:04d}.npz",
                    pos=p[None],
                    tool=q[i * (RATE // FPS)][None],
                    count=ns,
                    size=[DG, DX],
                    yaw=math.atan2(S, C),
                    half=HALF,
                    edge=EDGE,
                )
        if i % 20 == 0:
            print(
                "gap",
                min(
                    (p[:, 2] + DROP * np.clip(p[:, 0] - START, 0, TOE - START)).min(),
                    (WIDTH - abs(p[p[:, 1] <= WIDTH, 1])).min(),
                ),
                flush=True,
            )
        w = s.work.numpy()
        loads.append([w[:, 0].sum(), w[:ns, 1].sum(), w[ns:, 1].sum(), w[:ns, 2].sum()])
        if i % 20 == 0:
            print(
                i,
                round(i / FPS, 2),
                "dx mm",
                round(
                    float(
                        1000
                        * np.median(
                            np.linalg.norm(p[:ns] - pos[max(0, i - FPS)][:ns], axis=1)
                        )
                    ),
                    2,
                ),
                "top",
                round(float(p[:ns, 2].max()), 3),
                "sand .72",
                sum(p[:ns, 0] > 0.72),
                "water .72",
                sum(p[ns:, 0] > 0.72),
                "head",
                np.quantile(p[ns:, 2], 0.994) if len(p) > ns else "-",
                "load",
                loads[-1],
                flush=True,
            )
        # Optional frame blocks for rendering while the GPU advances.
        if os.getenv("BLOCKS") and (i % 40 == 39 or i == n - 1):
            target = path.parent / (mode + "_blocks")
            target.mkdir(exist_ok=True)
            j = i // 40 * 40
            partial = target / f"{j:04d}.part.npz"
            np.savez(
                partial,
                pos=pos[j:],
                half=HALF,
                yaw=math.atan2(S, C),
                count=ns,
                edge=EDGE,
                tool=q[:: RATE // FPS][j : i + 1],
                fps=FPS,
                size=[DG, DX],
                mass=[MS, MW],
                touched=s.touched.numpy(),
                loads=loads[j:],
            )
            partial.rename(target / f"{j:04d}.npz")
        if i == n - 1:
            break
        for j in range(RATE // (2 * FPS)):
            k = i * (RATE // FPS) + 2 * j
            s.tool.assign(motions[k])
            second.assign(motions[k + 1])
            if k == 0 and not warmsteps:
                pair()
                with wp.ScopedCapture() as cap:
                    pair()
            else:
                wp.capture_launch(cap.graph)
    np.savez(
        path,
        half=HALF,
        yaw=math.atan2(S, C),
        touched=s.touched.numpy(),
        pos=pos,
        settlement=np.asarray(settlement),
        count=ns,
        fps=FPS,
        tool=q[:: RATE // FPS][:n],
        loads=loads,
        edge=EDGE,
        mass=[MS, MW],
        size=[DG, DX],
    )


if __name__ == "__main__":
    run(Path(sys.argv[1]), sys.argv[2])
