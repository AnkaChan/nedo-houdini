"""A compliant glove drives a free brush through a water-filled ceramic basin."""

import math
import os
import sys
from pathlib import Path

import newton
import numpy as np
import warp as wp
from newton_neural.examples.nedo_scene import finish, xform
from newton_neural.nedo import SolverNeDO

from demo_clock import FPS, FrameStepper, rate
from wash_glove import (
    WRIST,
    Z,
    glove,
    mount,
    net,
    normals,
    rotate_cuff,
    save_skin,
    triangles,
)

SKIN, FACES, REGION, BLEND = glove()

HZ = rate(600)
DT = 1.0 / HZ
S = 0.007
H = 2.0 * S
M = 1000.0 * S**3
K = 315.0 / (64.0 * math.pi * H**3) * M
G = 45.0 * M / (math.pi * H**4)
BUNDLES = 120
SEG = 7
N = BUNDLES * SEG
NG = len(SKIN)
FIRST = N + NG
MB = 0.000108
MG = 0.000135
MASS = 0.173
GRIP = 0.14
COM = 0.18
R = 0.012
BOTTOM = 0.235
SLOPE = 0.58
ASPECT = 0.84
WARM = float(os.getenv("SCRUB_WARM", ".5"))
END = 7.0


def schedule(t):
    def ease(a, b):
        u = np.clip((t - a) / (b - a), 0, 1)
        return u * u * (3 - 2 * u)

    import scipy.interpolate as si

    T = [
        0,
        0.35,
        1.35,
        1.75,
        2.1,
        2.52,
        2.96,
        3.4,
        3.84,
        4.27,
        4.66,
        5.08,
        5.52,
        5.87,
        6.65,
        7.0,
    ]
    xyz = (
        np.array(
            [
                [-26, 4, 498],
                [-24, 4, 498],
                [68, 3, 380],
                [111, 6, 379],
                [76, 77, 369],
                [15, 98, 378],
                [-46, 60, 332],
                [0, -49, 314],
                [63, -9, 326],
                [23, 67, 342],
                [-39, 78, 368],
                [-36, 90, 376],
                [68, 78, 377],
                [105, 0, 382],
                [-12, -5, 471],
                [-24, -5, 462],
            ]
        )
        * 0.001
    )
    head = si.PchipInterpolator(T, xyz)(t.clip(0, END))
    stroke = ease(1.3, 1.9) * (1 - ease(5.65, 6.1))
    head[:, 2] += 0.011 * np.sin(t * 16) * stroke
    angle = -0.41 + 0.12 * np.sin(4 * t) * stroke
    axis = np.stack(
        [np.sin(angle), 0.13 * np.cos(t * 4.4) * stroke, np.cos(angle)], axis=1
    )
    axis /= np.linalg.norm(axis, axis=1)[:, None]
    return head + (COM + GRIP) * axis, axis


def initial():
    t = np.arange(round((WARM + END) * HZ) + 2) / HZ - WARM
    hand, axis = schedule(t)
    z = axis[0]
    origin = hand[0] - z * GRIP
    a = np.arange(BUNDLES)
    zz = -1.0 + (a + 0.5) * 1.95 / BUNDLES
    rho = np.sqrt(1.0 - zz**2)
    dirs = np.stack([rho * np.cos(2.4 * a), rho * np.sin(2.4 * a), zz], 1)
    local = (dirs[:, None, :] * np.linspace(0.016, 0.070, SEG)[None, :, None]).reshape(
        -1, 3
    )
    local[:, 2] -= COM
    frame, e, wr = mount(hand, axis)
    cuff = rotate_cuff(np.einsum("tji,tj->ti", frame, (e - wr) / 0.288))
    g = SKIN + BLEND[:, None] * ((SKIN - WRIST) @ cuff[0].T - (SKIN - WRIST))
    rest = np.vstack([local, SKIN])
    initial_pts = np.vstack([local, g + GRIP * Z])
    # Simple cubic water lattice, relaxed under gravity before recording.
    w = np.mgrid[-0.135:0.135:S, -0.11:0.11:S, 0.239:0.334:S].reshape(3, -1).T
    w = w[np.hypot(w[:, 0], w[:, 1] / ASPECT) < 0.05 + SLOPE * (w[:, 2] - BOTTOM)]
    return (
        hand,
        axis,
        rest,
        origin,
        np.vstack([origin + initial_pts @ frame[0].T, w]),
        cuff,
    )


@wp.func
def shell(p: wp.vec3, v: wp.vec3, r: float, k: float, c: float, mu: float):
    xy = wp.vec3(p[0], p[1] / ASPECT, 0.0)
    l = wp.length(xy)
    u = wp.vec3(p[0], p[1] / (ASPECT * ASPECT), 0.0) / wp.max(0.0001, l)
    up = wp.vec3(0.0, 0.0, 1.0)
    n = wp.normalize(SLOPE * up - u)
    side = (l - 0.055 - SLOPE * (p[2] - BOTTOM)) / wp.length(SLOPE * up - u)
    foot = BOTTOM - p[2]
    if foot > side:
        n = up
    # The side ends at the top face, so bristles can also land on the rim.
    if 0.418 - p[2] < side:
        side = 0.418 - p[2]
        n = up
    depth = wp.max(foot, side) + r
    out = wp.vec3()
    if depth > 0.0:
        vn = wp.dot(v, n)
        vt = v - vn * n
        out = wp.max(0.0, k * depth - c * vn) * (n - mu * vt / (wp.length(vt) + 0.015))
    return out


@wp.kernel
def density(grid: wp.uint64, p: wp.array[wp.vec3], rho: wp.array[float]):
    i = wp.tid() + FIRST
    d = float(0.0)  # noqa: UP018
    for j in wp.hash_grid_query(grid, p[i], H):
        if j >= FIRST:
            u = p[j] - p[i]
            w = wp.max(0.0, 1.0 - wp.dot(u, u) / (H * H))
            d += w * w * w
    rho[i] = K * d


@wp.func
def load(
    i: int,
    f: wp.vec3,
    point: wp.vec3,
    q: wp.transform,
    force: wp.array[wp.vec3],
    torque: wp.array[wp.vec3],
):
    wp.atomic_add(force, 0, f)
    wp.atomic_add(torque, 0, wp.cross(point - wp.transform_get_translation(q), f))


@wp.kernel
def water(
    grid: wp.uint64,
    p: wp.array[wp.vec3],
    prev: wp.array[wp.vec3],
    rho: wp.array[float],
    q: wp.array[wp.transform],
    old: wp.array[wp.transform],
    force: wp.array[wp.vec3],
    torque: wp.array[wp.vec3],
    f: wp.array[wp.vec3],
    diagnostics: wp.array[float],
):
    i = wp.tid() + FIRST
    u = p[i]
    v = (u - prev[i]) / DT
    acc = wp.vec3(0.0, 0.0, -9.81) + shell(u, v, 0.0035, 970000.0, 550.0, 0.018)
    ai = wp.max(0.0, rho[i] - 970.0) / (rho[i] * rho[i])
    for j in wp.hash_grid_query(grid, u, H):
        d = u - p[j]
        r = wp.length(d)
        if r > 1.0e-7 and r < H:
            n = d / r
            w = 1.0 - r / H
            dv = v - (p[j] - prev[j]) / DT
            if j >= FIRST:
                aj = wp.max(0.0, rho[j] - 970.0) / (rho[j] * rho[j])
                acc += G * 12.0 * (ai + aj) * w * w * n - 8.0 * w * dv - 0.65 * w * n
            elif j < N:
                # A bundle has a permeable envelope. Pairwise drag and compression.
                a = wp.max(0.006 - r, 0.0) * 26000.0 * n - 36.0 * w * w * dv
                acc += a
                wp.atomic_add(f, j, -M * a)
                wp.atomic_add(diagnostics, 3, M * wp.length(a))
    core = wp.vec3(0.0, 0.0, -COM)
    center = wp.transform_point(q[0], core)
    delta = u - center
    if wp.length(delta) < 0.021:
        vc = (center - wp.transform_point(old[0], core)) / DT
        normal = wp.normalize(delta)
        reaction = (
            M
            * wp.max(
                0.0,
                520000.0 * (0.021 - wp.length(delta)) - 240.0 * wp.dot(v - vc, normal),
            )
            * normal
        )
        load(i, -reaction, u, q[0], force, torque)
        acc += reaction / M
    wp.atomic_add(f, i, M * acc)


@wp.kernel
def solid(
    p: wp.array[wp.vec3],
    prev: wp.array[wp.vec3],
    rest: wp.array[wp.vec3],
    q: wp.array[wp.transform],
    old: wp.array[wp.transform],
    force: wp.array[wp.vec3],
    torque: wp.array[wp.vec3],
    f: wp.array[wp.vec3],
    hand: wp.array[wp.vec3],
    axis: wp.array[wp.vec3],
    clock: wp.array[int],
    mu: float,
    diag: wp.array[float],
    cuff: wp.array[wp.mat33],
    blend: wp.array[float],
    ns: wp.array[wp.vec3],
    pressure_trace: wp.array[float],
    shear: wp.array[wp.vec3],
    memory: wp.array[wp.vec3],
):
    i = wp.tid()
    u = p[i]
    v = (u - prev[i]) / DT
    down = wp.vec3(0.0, 0.0, -9.81)
    if i == 0:
        wp.atomic_add(force, 0, MASS * down)
    if i < N:
        anchor = wp.transform_point(q[0], rest[i])
        speed = (anchor - wp.transform_point(old[0], rest[i])) / DT
        b = i % SEG
        pull = wp.vec3()
        # The two root stations transmit bending moments. The rest of each
        # bundle has no target pose or spring to the hub.
        if b < 2:
            pull = 170.0 * (anchor - u) + 0.16 * (speed - v)
        load(i, -pull, anchor, q[0], force, torque)
        if b > 0:
            d = p[i - 1] - u
            n = wp.normalize(d)
            dv = (p[i - 1] - prev[i - 1]) / DT - v
            tension = 190.0 * (wp.length(d) - 0.009) * n + 0.059 * dv
            wp.atomic_add(f, i - 1, -tension)
            wp.atomic_add(f, i, tension)
        if b > 0 and b < SEG - 1:
            curv = p[i + 1] + p[i - 1] - 2.0 * u
            wp.atomic_add(f, i - 1, -24.0 * curv)
            wp.atomic_add(f, i + 1, -24.0 * curv)
            wp.atomic_add(f, i, 48.0 * curv)
        wall = shell(u, v, 0.0036, 370.0, 0.16, 0.49)
        wp.atomic_add(diag, 0, wp.length(wall))
        wp.atomic_add(f, i, pull + wall + MB * down)
    else:
        t = clock[0]
        j = i - N
        a = rest[i]
        dst = wp.vec3()
        src = wp.vec3()
        inner = wp.vec3()
        wrist = wp.vec3(-0.087, -0.018, 0.0)
        # A local, moving tangent plane approximates the inner hand at each
        # material sample. The hand can push the skin but cannot pull it.
        for h in range(2):
            z = axis[t + h]
            x = wp.normalize(wp.cross(wp.vec3(0.0, 1.0, 0.0), z))
            y = wp.cross(z, x)
            bq = blend[j]
            n0 = wp.normalize((1.0 - bq) * ns[j] + bq * (cuff[t + h] * ns[j]))
            inner = x * n0[0] + y * n0[1] + z * n0[2]
            off = (1.0 - bq) * a + bq * (wrist + cuff[t + h] * (a - wrist))
            radial = wp.vec3(off[0], off[1], 0.0)
            pinch = wp.clamp((0.029 - wp.length(radial)) / 0.014, 0.0, 1.0)
            off -= 0.0026 * pinch * wp.normalize(radial)
            target = hand[t + h] + x * off[0] + y * off[1] + z * off[2]
            if h == 0:
                src = target
            else:
                dst = target
        deflect = u - dst
        relative = v - (dst - src) / DT
        gap = wp.dot(deflect, inner)
        vn = wp.dot(relative, inner)
        pressing = wp.max(0.0, wp.where(j < 1080, 0.000025, 0.00024) - gap)
        normal = wp.max(0.0, 248.0 * pressing - 0.15 * vn)
        sticking = -196.0 * (deflect - gap * inner) - 0.17 * (relative - vn * inner)
        spring = (
            normal * inner
            + wp.min(1.0, 1.24 * normal / (wp.length(sticking) + 0.000001)) * sticking
        )
        pressure_trace[j] = 0.0
        memory[j] = wp.vec3()
        local = wp.transform_point(wp.transform_inverse(q[0]), u)
        rel = wp.vec3(local[0], local[1], 0.0)
        depth = R + 0.00188 - wp.length(rel)
        if depth > 0.0 and local[2] > -COM and local[2] < 0.224:
            n = wp.transform_vector(q[0], wp.normalize(rel))
            dv = v - (u - wp.transform_point(old[0], local)) / DT
            vn = wp.dot(dv, n)
            vt = dv - vn * n
            pressure = wp.max(0.0, 790.0 * depth - 0.21 * vn)
            slip = shear[j] - n * wp.dot(n, shear[j]) + DT * vt
            trial = -470.0 * slip - 0.16 * vt
            ratio = wp.min(1.0, mu * pressure / (wp.length(trial) + 0.000001))
            friction = ratio * trial
            memory[j] = ratio * slip
            pressure_trace[j] = pressure
            contact = pressure * n + friction
            spring += contact
            load(i, -contact, u, q[0], force, torque)
            wp.atomic_add(diag, 1, pressure)
            wp.atomic_add(diag, 2, -friction[2])
        wp.atomic_add(f, i, spring + MG * down)


@wp.kernel
def membrane(
    p: wp.array[wp.vec3],
    old: wp.array[wp.vec3],
    rest: wp.array[wp.vec3],
    links: wp.array2d[int],
    stiff: wp.array[float],
    f: wp.array[wp.vec3],
):
    k = wp.tid()
    i = links[k, 0] + N
    j = links[k, 1] + N
    d = p[j] - p[i]
    n = wp.normalize(d)
    pressure = (
        stiff[k] * (wp.length(d) - wp.length(rest[j] - rest[i]))
        + 0.008 * wp.dot(n, d - old[j] + old[i]) / DT
    )
    wp.atomic_add(f, i, n * pressure)
    wp.atomic_add(f, j, -n * pressure)


@wp.kernel
def tick(clock: wp.array[int]):
    clock[0] += 1


class Scrub(SolverNeDO):
    def __init__(self, m, rest, hand, axis, mu, cuff):
        super().__init__(m, iterations=36, initialization="inertia-full")
        self.n = m.particle_count
        self.grid = wp.HashGrid(48, 48, 48, device=m.device)
        self.grid.reserve(self.n)
        self.rho = wp.zeros(self.n, dtype=float)
        self.clock = wp.zeros(1, dtype=int)
        self.diag = wp.zeros(4, dtype=float)
        self.hand, self.axis, self.rest = [
            wp.array(a.astype("f"), dtype=wp.vec3) for a in (hand, axis, rest)
        ]
        self.mu = mu
        self.cuff = wp.array(cuff.astype("f"), dtype=wp.mat33)
        self.blend = wp.array(BLEND.astype("f"))
        self.ns = wp.array(normals(SKIN, FACES).astype("f"), dtype=wp.vec3)
        self.load = wp.zeros(NG, dtype=float)
        self.shear = wp.zeros(NG, dtype=wp.vec3)
        self.memory = wp.zeros_like(self.shear)
        links, k = net(SKIN, FACES)
        self.links = wp.array(links)
        self.stiff = wp.array(k * np.where(links[:, 0] < 1080, 1.05, 0.37).astype("f"))

    def advance(self, a, b, ctrl):
        self.grid.build(a.particle_q, H)
        self.step(a, b, ctrl, None, DT)
        wp.copy(self.shear, self.memory)
        wp.launch(tick, 1, [self.clock])

    def _evaluate_forces(self, state_in, state_out, control, contacts, dt):
        super()._evaluate_forces(state_in, state_out, control, contacts, dt)
        self.diag.zero_()
        p = state_in.particle_q
        b = [
            state_in.body_q,
            self.body_q_prev,
            self.body_forces,
            self.body_torques,
            self.particle_forces,
        ]
        wp.launch(
            solid,
            FIRST,
            [
                p,
                self.particle_q_prev,
                self.rest,
                *b,
                self.hand,
                self.axis,
                self.clock,
                self.mu,
                self.diag,
                self.cuff,
                self.blend,
                self.ns,
                self.load,
                self.shear,
                self.memory,
            ],
        )
        wp.launch(
            membrane,
            len(self.stiff),
            [
                p,
                self.particle_q_prev,
                self.rest,
                self.links,
                self.stiff,
                self.particle_forces,
            ],
        )
        wp.launch(density, self.n - FIRST, [self.grid.id, p, self.rho])
        wp.launch(
            water,
            self.n - FIRST,
            [self.grid.id, p, self.particle_q_prev, self.rho, *b, self.diag],
        )


def run(root, mu, seconds):
    save_skin(root.with_name("glove.npz"))
    wp.set_device("cuda:0")
    hand, axis, rest, origin, pos, cuff = initial()
    print("water", len(pos) - FIRST, flush=True)
    b = newton.ModelBuilder(gravity=(0.0, 0.0, 0.0))
    b.add_body(
        xform=xform(
            *origin, rotation=wp.quat_from_axis_angle(wp.vec3(0.0, 1.0, 0.0), -0.41)
        ),
        mass=MASS,
        inertia=wp.mat33(0.0032, 0.0, 0.0, 0.0, 0.0032, 0.0, 0.0, 0.0, 0.00005),
        lock_inertia=True,
    )
    for i, u in enumerate(pos):
        b.add_particle(
            pos=wp.vec3(*u),
            vel=wp.vec3(),
            mass=MB if i < N else MG if i < FIRST else M,
            radius=0.002,
        )
    model = finish(b)
    sim = Scrub(model, rest, hand, axis, mu, cuff)
    a, z = model.state(), model.state()
    ctrl = model.control()

    def step(src, dst):
        sim.advance(src, dst, ctrl)

    clock = FrameStepper(step, a, z, HZ)
    clock.advance_steps(round(0.15 * HZ))
    early = a.body_q.numpy()[0].copy()
    if WARM > 0.15:
        clock.advance_steps(round((WARM - 0.15) * HZ))
    poses = []
    points = []
    loads = []
    skin_load = []
    from scipy.spatial.transform import Rotation

    for i in range(round(seconds * FPS) + 1):
        q = a.body_q.numpy()[0]
        p = a.particle_q.numpy()
        d = sim.diag.numpy()
        j = round(WARM * HZ) + i * (HZ // FPS)
        angle = Rotation.from_quat(q[3:]).as_matrix()[:, 2]
        slip = hand[j] - q[:3] - GRIP * angle
        if not i % 15:
            print(
                round(i / FPS, 3),
                "head",
                np.round(q[:3] - COM * angle, 3),
                "grip_mm",
                np.round(1000 * slip, 1),
                "load",
                np.round(d, 2),
                "water",
                np.round([p[FIRST:, 2].min(), p[FIRST:, 2].max()], 4),
                flush=True,
            )
        assert np.isfinite(p).all() and np.abs(p).max() < 2.0
        poses.append(q)
        points.append(p)
        loads.append(d)
        skin_load.append(sim.load.numpy())
        if i < round(seconds * FPS):
            clock.advance()
    assert sim.clock.numpy()[0] == j
    idx = slice(round(WARM * HZ), j + 1, HZ // FPS)
    np.savez(
        root,
        body=poses,
        early=early,
        pos=points,
        loads=loads,
        hand=hand[idx],
        axis=axis[idx],
        rest=rest,
        fps=FPS,
        hz=HZ,
        mu=mu,
        n=N,
        seg=SEG,
        skin_load=skin_load,
        skin_tri=triangles(FACES),
        region=REGION,
        first=FIRST,
        com=COM,
        grip=GRIP,
    )


if __name__ == "__main__":
    run(
        Path(sys.argv[1]),
        float(os.getenv("MU", ".86")),
        float(os.getenv("SECONDS_SIM", str(END))),
    )
