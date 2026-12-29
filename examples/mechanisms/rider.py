"""NeDO trainer. Forces enter through the two pedals and the right fingertips."""

import sys
from pathlib import Path

import numpy as np
import warp as wp
from newton_neural.examples.nedo_scene import xform

from bowden import BRIDGE, RATE, ROAD_CENTERS, Brake, D, U, apply, build
from conduit import COUNT
from ride_timing import FRAMES, PULL

START = np.array(
    [[1.087, -0.201, 0.901], [1.090, -0.201, 0.879], [1.086, -0.201, 0.857]]
)
# The same cubic and taper as caliper.lever, expressed in the lever frame.
u = np.linspace(0, 1, 32)[:, None]
BLADE = (
    3 * (1 - u) ** 2 * u * [0.047, 0, -0.018]
    + 3 * (1 - u) * u**2 * [0.04, 0, -0.071]
    + u**3 * [0.019, 0, -0.109]
)


def fingers(b):
    for i, c in enumerate(START):
        ob = b.add_link(
            xform=xform(*c),
            mass=0.036,
            inertia=wp.mat33(1.0e-5, 0.0, 0.0, 0.0, 1.0e-5, 0.0, 0.0, 0.0, 1.0e-5),
            lock_inertia=True,
        )
        assert ob == 7 + COUNT + i
        b.add_articulation(
            [
                b.add_joint_prismatic(
                    -1, ob, parent_xform=xform(*c), axis=wp.vec3(1.0, 0.0, 0.0)
                )
            ]
        )


@wp.kernel
def push(
    q: wp.array[wp.transform],
    old: wp.array[wp.transform],
    cmd: wp.array[float],
    rest: wp.array[wp.vec3],
    curve: wp.array[wp.vec3],
    f: wp.array[wp.vec3],
    t: wp.array[wp.vec3],
    log: wp.array[float],
    dt: float,
):
    i = wp.tid()
    if i < 2:
        # Effect of a clipped-in shoe. Most of the work is done on the downstroke.
        side = 2.0 * float(i) - 1.0
        local = wp.vec3(
            -side * 0.17 * wp.cos(1.29), 0.052 + side * 0.14, side * 0.17 * wp.sin(1.29)
        )
        foot = wp.transform_point(q[1], local)
        direction = (
            wp.cross(wp.vec3(0.0, 1.0, 0.0), foot - wp.transform_get_translation(q[1]))
            / 0.17
        )
        force = (
            cmd[0]
            * (0.5 - 0.46 * direction[2])
            * (1.0 + 0.24 * (2.0 * direction[2] * direction[2] - 1.0))
            * direction
        )
        apply(1, foot, force, q, f, t)
    j = 7 + COUNT + i
    x = wp.transform_get_translation(q[j])
    vel = (x - wp.transform_get_translation(old[j])) / dt
    wp.atomic_add(
        f, j, wp.vec3(45.0 * (rest[i][0] - cmd[1] - x[0]) - 1.9 * vel[0], 0.0, 0.0)
    )
    # Closest point on the moving, tapered lever. No tensile force across a gap.
    p = wp.transform_point(wp.transform_inverse(q[3]), x)
    gap = float(1.0)  # noqa: UP018 - Warp loop accumulator
    hit = wp.vec3(0.0)
    for k in range(31):
        a = curve[k]
        v = curve[k + 1] - a
        h = wp.clamp(wp.dot(p - a, v) / wp.dot(v, v), 0.0, 1.0)
        link = a + h * v
        g = wp.length(p - link) - 0.009 - 0.011 + 0.0054 * (float(k) + h) / 31.0
        if g < gap:
            gap = g
            hit = link
    reaction = 0.0
    if gap < 0.0:
        c = wp.transform_point(q[3], hit)
        normal = wp.normalize(x - c)
        relative = vel - (c - wp.transform_point(old[3], hit)) / dt
        reaction = wp.max(0.0, -6800.0 * gap - 2.8 * wp.dot(relative, normal))
        load = reaction * normal
        apply(3, c, -load, q, f, t)
        wp.atomic_add(f, j, load)
    log[i] = reaction
    log[i + 3] = gap


class Ride(Brake):
    def __init__(self, m, wire, connection, mu):
        super().__init__(m, wire, connection, mu, sleeve=True)
        self.action = wp.zeros(2, dtype=float, device=m.device)
        self.hand = wp.zeros(6, dtype=float, device=m.device)
        self.rest = wp.array(START, dtype=wp.vec3, device=m.device)
        self.curve = wp.array(BLADE, dtype=wp.vec3, device=m.device)
        # Brake.inputs stays zero for both direct torques.

    def _evaluate_forces(self, state_in, state_out, control, contacts, dt):
        super()._evaluate_forces(state_in, state_out, control, contacts, dt)
        wp.launch(
            push,
            3,
            [
                state_in.body_q,
                self.body_q_prev,
                self.action,
                self.rest,
                self.curve,
                self.body_forces,
                self.body_torques,
                self.hand,
                dt,
            ],
            device=self.device,
        )


def simulate(path, mode="ride", stroke=0.058):
    wp.set_device("cuda:0")
    m, wire, tri, tet = build(fingers, sleeve=True)
    solver = Ride(m, wire, float(mode != "cut"), 0.0 if mode == "slick" else 0.62)
    if mode == "unsprung":
        solver.spring_scale = 0.0
    a, z = m.state(), m.state()
    ctrl = m.control()

    def pair():
        solver.step(a, z, ctrl, None, 1 / RATE)
        solver.step(z, a, ctrl, None, 1 / RATE)

    fields = ["poses", "nodes", "loads", "vel", "commands", "touch", "tips", "wall"]
    records = {k: [] for k in fields}
    state = ["body_q", "body_qd", "particle_q", "particle_qd"]
    checkpoint = {}
    start = 0
    if mode != "ride":
        ref = np.load(Path(path).with_name("ride.npz"))
        start = PULL
        for k in fields:
            records[k].extend(ref[k][:start])
        for k in state:
            getattr(a, k).assign(ref["start_" + k])
        solver.loads.assign(ref["loads"][start, :4])
    for i in range(start, FRAMES):
        if i == PULL:
            checkpoint = {"start_" + k: getattr(a, k).numpy().copy() for k in state}
        s = i / 60
        # Smooth tendon excursion during squeeze, hold, and release.
        r = np.clip(min((s - PULL / 60) / 0.5, (PULL / 60 + 2.27 - s) / 0.52), 0.0, 1.0)
        pull = 0.0 if mode == "coast" else stroke * r * r * (3.0 - 2.0 * r)
        pedal = (27.0 if s < 1.6 else 19.0) * np.clip(
            (PULL / 60 - 0.08 - s) / 0.25, 0.0, 1.0
        )
        solver.action.assign(np.array([pedal, pull], dtype="f"))
        q = a.body_q.numpy()
        n = solver.normals.numpy().reshape(2, -1).sum(axis=1)
        vals = [
            q[1 : 7 + COUNT],
            a.particle_q.numpy(),
            [*solver.loads.numpy(), *n, solver.drag.numpy().sum()],
            a.body_qd.numpy()[1:7],
            [pedal, pull],
            solver.hand.numpy(),
            q[7 + COUNT :],
            solver.wall.numpy(),
        ]
        for k, v in zip(fields, vals):
            records[k].append(v)
        if i % 15 == 0:
            print(
                i,
                round(float(vals[3][1, 4] * 30 / np.pi), 2),
                round(float(2 * q[3, 4]), 3),
                round(float(1000 * (q[5, :3] - BRIDGE) @ U), 3),
                np.round(vals[2][2:], 3),
                np.round(vals[5][:3], 2),
                float(vals[7].max()),
                flush=True,
            )
        assert np.isfinite(q).all() and np.abs(q).max() < 2
        if i + 1 == FRAMES:
            break
        if i == start:
            pair()
            with wp.ScopedCapture() as capture:
                pair()
        for _ in range(RATE // 120 - (i == start)):
            wp.capture_launch(capture.graph)
    q = np.array(records["poses"])
    angles = np.unwrap(2 * np.arctan2(q[:, :2, 4], q[:, :2, 6]), axis=0)
    np.savez(
        path,
        **records,
        wire=wire,
        tri=tri,
        tet=tet,
        history=angles,
        centers=ROAD_CENTERS,
        radial=U,
        tangent=D,
        **checkpoint,
    )


if __name__ == "__main__":
    simulate(
        sys.argv[1], sys.argv[2], float(sys.argv[3]) if len(sys.argv) > 3 else 0.058
    )
