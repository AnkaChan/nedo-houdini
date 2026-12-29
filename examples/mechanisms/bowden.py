"""NeDO bicycle with a Bowden rod, centre pull caliper and two FEM shoes."""

import sys
from pathlib import Path

import newton
import numpy as np
import warp as wp
from newton_neural.examples.nedo_scene import finish, xform
from newton_neural.nedo import SolverNeDO

from conduit import BORE, CABLE_RADIUS, COUNT, SLEEVES, SUBDIV, smoothpath
from drive import CRANK, HUB
from road_brake import (
    CAM_HEIGHT,
    CLAMP_DEPTH,
    CLAMP_SIDE,
    HALF_SPAN,
    PIVOT_RADIUS,
    PRELOAD,
    STIFFNESS,
)

U = np.array([0.305058636, 0.0, 0.95233357])
D = np.array([U[2], 0.0, -U[0]])
Y = np.array([0.0, 1.0, 0.0])
H = HUB * ([1.0, 0.0, 1.0])
PIVOT = np.array([1.034, -0.201, 0.936])
YOKE = H + 0.407 * U
CENTERS = np.array(
    [CRANK, H, PIVOT, YOKE, H + 0.256 * U - 0.04 * Y, H + 0.256 * U + 0.04 * Y]
)
BRIDGE = H + PIVOT_RADIUS * U
ROAD_CENTERS = np.array(
    [CRANK, H, PIVOT, BRIDGE, BRIDGE - HALF_SPAN * Y, BRIDGE + HALF_SPAN * Y]
)
CLAMP = BRIDGE + CLAMP_SIDE * Y + CLAMP_DEPTH * D
N = 26
RATE = 3000


def route(count=N):
    start = PIVOT + [0, 0, 0.032]
    t = np.linspace(0, 1, 160)[:, None]

    def arc(a, b, c, d):
        return (
            (1 - t) ** 3 * a
            + 3 * t * (1 - t) ** 2 * b
            + 3 * t * t * (1 - t) * c
            + t**3 * d
        )

    f = np.array([0.746, -0.034, 0.902])
    g = np.array([0.319, -0.034, 0.881])
    curve = np.vstack(
        [
            arc(start, [0.854, -0.201, 0.968], [0.892, -0.034, 0.909], f),
            arc(f, [0.60, -0.034, 0.895], [0.42, -0.034, 0.886], g)[1:],
            arc(g, [0.204, -0.034, 0.875], YOKE + 0.115 * U, YOKE)[1:],
        ]
    )
    s = np.r_[0, np.cumsum(np.linalg.norm(np.diff(curve, axis=0), axis=1))]
    path = np.stack(
        [np.interp(np.linspace(0, s[-1], count + 1), s, v) for v in curve.T], axis=1
    )

    if count == COUNT:
        # Keep the first tube and external span. Turn the rear housing
        # towards the slotted barrel on the left of the bridge.
        tail = arc(
            path[40], path[40] - [0.108, 0, 0.005], CLAMP + 0.174 * U - 0.035 * Y, CLAMP
        )
        length = np.r_[0, np.cumsum(np.linalg.norm(np.diff(tail, axis=0), axis=1))]
        path[40:] = np.stack(
            [np.interp(np.linspace(0, length[-1], 13), length, col) for col in tail.T],
            axis=1,
        )
    return path


@wp.func
def angle(q: wp.transform, axis: wp.vec3):
    return wp.quat_twist_angle_signed(axis, wp.transform_get_rotation(q))


@wp.func
def wrap(a: float):
    return wp.atan2(wp.sin(a), wp.cos(a))


@wp.func
def apply(
    i: int,
    p: wp.vec3,
    load: wp.vec3,
    q: wp.array[wp.transform],
    f: wp.array[wp.vec3],
    t: wp.array[wp.vec3],
):
    wp.atomic_add(f, i, load)
    wp.atomic_add(t, i, wp.cross(p - wp.transform_get_translation(q[i]), load))


@wp.kernel
def drive(
    q: wp.array[wp.transform],
    old: wp.array[wp.transform],
    controls: wp.array[float],
    road: int,
    spring_scale: float,
    dt: float,
    f: wp.array[wp.vec3],
    t: wp.array[wp.vec3],
    log: wp.array[float],
):
    y = wp.vec3(0.0, 1.0, 0.0)
    axis = wp.vec3(0.95233357, 0.0, -0.305058636)
    a = angle(q[1], y)
    b = angle(q[2], y)
    va = wrap(a - angle(old[1], y)) / dt
    vb = wrap(b - angle(old[2], y)) / dt
    pitch = 0.0127 / 6.283185307
    slip = wrap(48.0 * a - 18.0 * b) * pitch
    tension = 180000.0 * (slip + 0.001 * pitch * (48.0 * va - 18.0 * vb))
    wp.atomic_add(
        t,
        1,
        y
        * (
            controls[0] * (1.0 + 0.26 * wp.cos(2.0 * a))
            - 0.075 * va
            - 48.0 * pitch * tension
        ),
    )
    wp.atomic_add(t, 2, y * (18.0 * pitch * tension - 0.075 * vb))
    lever = angle(q[3], y)
    speed = wrap(lever - angle(old[3], y)) / dt
    wp.atomic_add(
        t,
        3,
        y
        * (
            controls[1]
            - 0.12 * lever
            - 0.012 * speed
            - 9.0 * wp.min(lever, 0.0)
            - 12.0 * wp.max(lever - 0.354, 0.0)
        ),
    )
    if road != 0:
        u = wp.vec3(0.305058636, 0.0, 0.95233357)
        # One arm carries the cable pinch bolt. The other receives the
        # compressive roller reaction. Neither arm has a motion target.
        for j in range(5, 7):
            side = 2.0 * float(j) - 11.0
            ang = angle(q[j], axis)
            vel = wrap(ang - angle(old[j], axis)) / dt
            spring = STIFFNESS * (side * PRELOAD - ang) * spring_scale
            stop = side * wp.max(0.0, side * ang) * 22.0
            wp.atomic_add(t, j, axis * (spring - stop - 0.007 * vel))
        pad = u * CAM_HEIGHT
        a1 = pad + y * HALF_SPAN
        a2 = pad - y * HALF_SPAN
        p1 = wp.transform_point(q[5], a1)
        p2 = wp.transform_point(q[6], a2)
        depth = wp.dot(p1 - p2, u)
        speed_n = (
            depth
            - wp.dot(wp.transform_point(old[5], a1) - wp.transform_point(old[6], a2), u)
        ) / dt
        reaction = 0.0
        if depth > 0.0:
            reaction = wp.max(0.0, 220000.0 * depth + 14.0 * speed_n)
        p_cam = (p1 + p2) * 0.5
        apply(5, p_cam, -reaction * u, q, f, t)
        apply(6, p_cam, reaction * u, q, f, t)
        log[0] = reaction
        log[1] = depth
        return
    for i in range(5, 7):
        theta = angle(q[i], axis)
        rate = wrap(theta - angle(old[i], axis)) / dt
        wp.atomic_add(t, i, axis * (-0.34 * theta - 0.007 * rate))
        # Two short straddle wires carry tension between yoke and caliper arms.
        offset = wp.vec3(0.305058636, 0.0, 0.95233357) * 0.119
        lug = wp.transform_point(q[i], offset)
        eye = wp.transform_get_translation(q[4])
        diff = eye - lug
        length = wp.length(diff)
        v = (
            length
            - wp.length(
                wp.transform_get_translation(old[4])
                - wp.transform_point(old[i], offset)
            )
        ) / dt
        load = wp.max(0.0, 45000.0 * (length - 0.051224994) + 4.0 * v)
        force = load * diff / length
        apply(i, lug, force, q, f, t)
        apply(4, eye, -force, q, f, t)
        log[i - 5] = load


@wp.kernel
def bore_contact(
    q: wp.array[wp.transform],
    old: wp.array[wp.transform],
    ends: wp.array[float],
    bore: wp.array[wp.vec3],
    limits: wp.array[wp.vec2i],
    clearance: float,
    dt: float,
    f: wp.array[wp.vec3],
    t: wp.array[wp.vec3],
    wall: wp.array[float],
):
    # Nine stations per capsule, plus exact intersections with the two mouth planes.
    sample = wp.tid()
    k = sample // 11
    i = k + 7
    lo = limits[k][0]
    hi = limits[k][1]
    wall[sample] = 0.0
    if hi <= lo:
        return
    slot = sample % 11
    hlen = ends[7 * k + 6]
    u = hlen * (float(slot) * 0.25 - 1.0)
    if slot >= 9:
        edge = wp.where(slot == 9, lo, hi)
        nxt = wp.where(slot == 9, lo + 1, hi - 1)
        plane = bore[nxt] - bore[edge]
        direction = wp.transform_vector(q[i], wp.vec3(0.0, 0.0, 1.0))
        denom = wp.dot(direction, plane)
        if wp.abs(denom) < 0.000001:
            return
        u = wp.dot(bore[edge] - wp.transform_get_translation(q[i]), plane) / denom
        if wp.abs(u) > hlen:
            return
    local = wp.vec3(0.0, 0.0, u)
    point = wp.transform_point(q[i], local)
    if slot < 9 and (
        wp.dot(point - bore[lo], bore[lo + 1] - bore[lo]) < 0.0
        or wp.dot(point - bore[hi], bore[hi] - bore[hi - 1]) > 0.0
    ):
        return
    minimum = float(1.0)  # noqa: UP018
    delta = wp.vec3(0.0)
    for j in range(lo, hi):
        a = bore[j]
        segment = bore[j + 1] - a
        h = wp.clamp(wp.dot(point - a, segment) / wp.dot(segment, segment), 0.0, 1.0)
        r = point - (a + h * segment)
        rr = wp.dot(r, r)
        if rr < minimum:
            minimum = rr
            delta = r
    dist = wp.sqrt(minimum)
    if dist > clearance:
        normal = delta / dist
        v = (point - wp.transform_point(old[i], local)) / dt
        vn = wp.dot(v, normal)
        vt = v - vn * normal
        load = wp.max(0.0, 41000.0 * (dist - clearance) + 1.4 * vn)
        drag = -0.045 * load * vt / wp.sqrt(wp.dot(vt, vt) + 0.012 * 0.012)
        apply(i, point, drag - load * normal, q, f, t)
        wall[sample] = load


@wp.kernel
def guides(
    q: wp.array[wp.transform],
    old: wp.array[wp.transform],
    ends: wp.array[float],
    dt: float,
    connected: float,
    count: int,
    legacy: int,
    f: wp.array[wp.vec3],
    t: wp.array[wp.vec3],
    log: wp.array[float],
):
    k = wp.tid()
    i = k + 7
    p = wp.transform_get_translation(q[i])
    ref = wp.transform_get_translation(old[i])
    # Only the historical brake checkpoint uses centreline springs.
    # The rider path uses just the two attachments below and bore_contact.
    c = wp.vec3(ends[k * 7], ends[k * 7 + 1], ends[k * 7 + 2])
    d = wp.vec3(ends[k * 7 + 3], ends[k * 7 + 4], ends[k * 7 + 5])
    u = p - c
    v = (p - ref) / dt

    if legacy == 1:
        strength = wp.where(k == 0 or k == count - 1, 0.12, 1.0)
        wp.atomic_add(
            f,
            i,
            -strength
            * (25000.0 * (u - d * wp.dot(u, d)) + 4.0 * (v - d * wp.dot(v, d)))
            - 0.08 * v,
        )
    if k == 0 or k == count - 1:
        j = 3
        r = wp.vec3(0.0, 0.0, 0.032)
        h = -ends[k * 7 + 6]
        scale = connected
        if k == count - 1:
            j = 4
            r = wp.vec3(0.0)
            if legacy == 0:
                j = 5
                r = wp.vec3(0.95233357, 0.0, -0.305058636) * CLAMP_DEPTH + wp.vec3(
                    0.0, CLAMP_SIDE + HALF_SPAN, 0.0
                )
            h = -h
            scale = 1.0
        tip = wp.vec3(0.0, 0.0, h)
        pa = wp.transform_point(q[i], tip)
        pb = wp.transform_point(q[j], r)
        err = pa - pb
        last = wp.transform_point(old[i], tip) - wp.transform_point(old[j], r)
        load = scale * (75000.0 * err + 4.0 * (err - last) / dt)
        apply(i, pa, -load, q, f, t)
        apply(j, pb, load, q, f, t)
        log[wp.where(k == 0, 2, 3)] = wp.length(load)


@wp.kernel
def rim(
    q: wp.array[wp.transform],
    old: wp.array[wp.transform],
    p: wp.array[wp.vec3],
    prev: wp.array[wp.vec3],
    dt: float,
    mu: float,
    f: wp.array[wp.vec3],
    t: wp.array[wp.vec3],
    pf: wp.array[wp.vec3],
    normal: wp.array[float],
    drag: wp.array[float],
):
    j = wp.tid()
    side = wp.where(j < 36, -1.0, 1.0)
    y = wp.vec3(0.0, 1.0, 0.0)
    r = p[j] - wp.transform_get_translation(q[2])
    tangent = wp.cross(y, r)
    radius = wp.length(tangent)
    gap = side * r[1] - 0.0125
    normal[j] = 0.0
    drag[j] = 0.0
    if gap < 0.0 and radius > 0.293 and radius < 0.316:
        vel = (
            p[j]
            - prev[j]
            - wp.transform_get_translation(q[2])
            + wp.transform_get_translation(old[2])
        ) / dt
        n = wp.max(0.0, -8500.0 * gap - 0.42 * side * vel[1])
        omega = wrap(angle(q[2], y) - angle(old[2], y)) / dt
        slip = radius * omega - wp.dot(vel, tangent) / radius
        friction = mu * n * wp.tanh(slip / 0.055)
        force = n * side * y + friction * tangent / radius
        wp.atomic_add(pf, j, force)
        apply(2, p[j], -force, q, f, t)
        normal[j] = n
        drag[j] = radius * friction


class Brake(SolverNeDO):
    def __init__(self, m, wire, connection, mu, sleeve=False):
        super().__init__(m, iterations=16, initialization="inertia-full")
        a = np.diff(wire, axis=0)
        l = np.linalg.norm(a, axis=1)
        self.refs = wp.array(
            np.column_stack(
                [(wire[:-1] + wire[1:]) / 2, a / l[:, None], l / 2]
            ).ravel(),
            dtype=float,
            device=m.device,
        )
        self.inputs = wp.zeros(2, dtype=float, device=m.device)
        self.loads = wp.zeros(4, dtype=float, device=m.device)
        self.normals = wp.zeros(72, dtype=float, device=m.device)
        self.drag = wp.zeros(72, dtype=float, device=m.device)
        self.connection = connection
        self.mu = mu
        self.count = len(wire) - 1
        self.sleeve = sleeve
        self.spring_scale = 1.0
        if sleeve:
            limits = np.zeros((self.count, 2), dtype=np.int32)
            for a, b in SLEEVES:
                limits[a - 1 : b + 1] = [a * SUBDIV, b * SUBDIV]
            self.bore = wp.array(smoothpath(wire), dtype=wp.vec3, device=m.device)
            self.limits = wp.array(limits, dtype=wp.vec2i, device=m.device)
            self.wall = wp.zeros(self.count * 11, dtype=float, device=m.device)

    def _evaluate_forces(self, state_in, state_out, control, contacts, dt):
        super()._evaluate_forces(state_in, state_out, control, contacts, dt)
        q, old = state_in.body_q, self.body_q_prev
        f, t = self.body_forces, self.body_torques
        wp.launch(
            drive,
            1,
            [
                q,
                old,
                self.inputs,
                int(self.sleeve),
                self.spring_scale,
                dt,
                f,
                t,
                self.loads,
            ],
            device=self.device,
        )
        wp.launch(
            guides,
            self.count,
            [
                q,
                old,
                self.refs,
                dt,
                self.connection,
                self.count,
                int(not self.sleeve),
                f,
                t,
                self.loads,
            ],
            device=self.device,
        )
        if self.sleeve:
            wp.launch(
                bore_contact,
                self.count * 11,
                [
                    q,
                    old,
                    self.refs,
                    self.bore,
                    self.limits,
                    BORE - CABLE_RADIUS,
                    dt,
                    f,
                    t,
                    self.wall,
                ],
                device=self.device,
            )
        wp.launch(
            rim,
            72,
            [
                q,
                old,
                state_in.particle_q,
                self.particle_q_prev,
                dt,
                self.mu,
                f,
                t,
                self.particle_forces,
                self.normals,
                self.drag,
            ],
            device=self.device,
        )


def build(extra_links=None, sleeve=False):
    b = newton.ModelBuilder(gravity=(0.0, 0.0, 0.0))
    root = b.add_link(is_kinematic=True)
    js = [b.add_joint_fixed(-1, root)]
    centers = ROAD_CENTERS if sleeve else CENTERS
    for i, c in enumerate(centers):
        inertia = [0.036, 0.105, 0.00032, 0.00015, 0.00048, 0.00048][i]
        link = b.add_link(
            xform=xform(*c),
            mass=[0.6, 1.3, 0.085, 0.035, 0.075, 0.075][i],
            inertia=wp.mat33(inertia, 0.0, 0.0, 0.0, inertia, 0.0, 0.0, 0.0, inertia),
            lock_inertia=True,
        )
        if sleeve and i == 3:
            js.append(b.add_joint_fixed(root, link, parent_xform=xform(*c)))
            continue
        fn = b.add_joint_prismatic if i == 3 else b.add_joint_revolute
        axis = Y if i < 3 else U if i == 3 else D
        js.append(fn(root, link, axis=wp.vec3(*axis), parent_xform=xform(*c)))
    b.add_articulation(js)
    wire = route(COUNT if sleeve else N)
    links, _ = b.add_rod(
        rod=newton.Rod(wire, radius=CABLE_RADIUS),
        cfg=b.ShapeConfig(density=14000.0),
        stretch_stiffness=95000.0,
        stretch_damping=3.0,
        shear_stiffness=50000.0,
        shear_damping=2.0,
        bend_stiffness=0.09,
        bend_damping=0.00004,
        twist_stiffness=0.04,
        twist_damping=0.00001,
    )
    assert links[0] == 7 and len(links) == len(wire) - 1
    # Regularize the very small axial inertia of a thin strand.
    for link in links:
        inertia = b.body_inertia[link]
        inertia[2, 2] = max(float(inertia[2, 2]), 1.2e-7)
        b.body_inertia[link] = inertia
    if extra_links is not None:
        extra_links(b)
    for side in (-1, 1):
        a = H + 0.300 * U - 0.0225 * D + (-0.0253 if side < 0 else 0.0153) * Y
        b.add_soft_grid(
            pos=wp.vec3(*a),
            rot=wp.quat_from_axis_angle(wp.vec3(0.0, 1.0, 0.0), 0.31),
            vel=wp.vec3(),
            dim_x=5,
            dim_y=1,
            dim_z=2,
            cell_x=0.009,
            cell_y=0.010,
            cell_z=0.005,
            density=1500.0,
            k_mu=210000.0,
            k_lambda=370000.0,
            k_damp=0.00045,
            add_surface_mesh_edges=False,
        )
        arm = 5 if side < 0 else 6
        for j in range(len(b.particle_q) - 36, len(b.particle_q)):
            p = np.array(b.particle_q[j])
            if abs(p[1]) > 0.024:
                b.add_attachment_particle_body(
                    j,
                    arm,
                    body_point=wp.vec3(*(p - centers[arm - 1])),
                    stiffness=28000.0,
                    damping=0.0002,
                )
    return (
        finish(b),
        wire,
        np.asarray(b.tri_indices).reshape(-1, 3),
        np.asarray(b.tet_indices).reshape(-1, 4),
    )


def simulate(path, mode="brake", frames=241, effort=0.26):
    wp.set_device("cuda:0")
    m, wire, tri, tet = build()
    solver = Brake(
        m, wire, 0.0 if mode == "cut" else 1.0, 0.0 if mode == "slick" else 0.62
    )
    a, z = m.state(), m.state()
    ctrl = m.control()

    def pair():
        solver.step(a, z, ctrl, None, 1 / RATE)
        solver.step(z, a, ctrl, None, 1 / RATE)

    poses, nodes, forces, vel, inputs = [], [], [], [], []
    # All control experiments start from exactly the same pre-pull state.
    start = 0
    initial = {}
    if mode not in ("brake", "coast", "cut", "slick", "cold"):
        raise ValueError(mode)
    if mode != "cold":
        path0 = Path(path).with_name("brake.npz")
        if mode == "brake":
            path0 = Path(__file__).parent / "cache" / "spinup.npz"
            if not path0.exists():
                path0 = Path(path).with_name("spinup.npz")
        with np.load(path0) as reference:
            start = 96
            for seq, key in zip(
                [poses, nodes, forces, vel, inputs],
                ["poses", "nodes", "loads", "vel", "inputs"],
            ):
                seq.extend(reference[key][:start])
            for key in ["body_q", "body_qd", "particle_q", "particle_qd"]:
                getattr(a, key).assign(reference["start_" + key])
            solver.loads.assign(reference["loads"][start, :4])
    for i in range(start, frames):
        if i == 96:
            initial = {
                "start_" + key: getattr(a, key).numpy().copy()
                for key in ["body_q", "body_qd", "particle_q", "particle_qd"]
            }
        t = i / 60
        hand = (
            effort * np.clip(min((t - 1.6) / 0.28, (3.34 - t) / 0.26), 0, 1)
            if mode != "coast"
            else 0.0
        )
        pedal = 4.5 if t < 1.45 else 0.0
        solver.inputs.assign(np.array([pedal, hand], dtype="f"))
        q = a.body_q.numpy()[1:]
        n = solver.normals.numpy().reshape(2, -1).sum(axis=1)
        poses.append(q)
        nodes.append(a.particle_q.numpy())
        forces.append([*solver.loads.numpy(), *n, solver.drag.numpy().sum()])
        vel.append(a.body_qd.numpy()[1:7])
        inputs.append([pedal, hand])
        if i % 12 == 0:
            print(
                i,
                vel[-1][1],
                q[2, 4] * 2,
                1000 * (q[3, :3] - YOKE) @ U,
                np.round(forces[-1], 4),
                np.max(abs(q)),
                flush=True,
            )
        if not np.isfinite(q).all() or np.max(abs(q)) > 3:
            raise ValueError("unstable")
        if i + 1 == frames:
            break
        if i == start:
            pair()
            with wp.ScopedCapture() as capture:
                pair()
        for _ in range(RATE // 120 - (i == start)):
            wp.capture_launch(capture.graph)
    pose = np.array(poses)
    # Reject numerical drift during spin-up instead of exporting a spurious squeeze.
    if mode == "cold" and (
        np.max(np.abs((pose[:96, 3, :3] - YOKE) @ U)) > 0.00015
        or np.max(np.array(forces)[:96, 2:]) > 0.1
    ):
        raise RuntimeError(
            "Cold start failed the idle-brake check. Use the supplied spin-up state."
        )
    angles = np.unwrap(2 * np.arctan2(pose[:, :2, 4], pose[:, :2, 6]), axis=0)
    np.savez(
        path,
        poses=pose,
        nodes=nodes,
        loads=forces,
        vel=vel,
        inputs=inputs,
        wire=wire,
        tri=tri,
        tet=tet,
        history=angles,
        centers=CENTERS,
        radial=U,
        tangent=D,
        **initial,
    )


if __name__ == "__main__":
    simulate(
        sys.argv[1],
        sys.argv[2] if len(sys.argv) > 2 else "brake",
        int(sys.argv[3]) if len(sys.argv) > 3 else 241,
        float(sys.argv[4]) if len(sys.argv) > 4 else 0.26,
    )
