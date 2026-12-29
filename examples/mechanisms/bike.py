"""NeDO Reduced fixed-gear bicycle. The only input is crank torque."""

import sys

import newton
import numpy as np
import warp as wp
from joint_optimizer import SharedJointOptimizer
from newton_neural.nedo import SolverNeDOReduced

from drive import CRANK, HUB, REAR, RING


def simulate(checkpoint, output):
    wp.set_device("cuda:0")
    b = newton.ModelBuilder()
    root = b.add_link()
    joints = [b.add_joint_fixed(-1, root)]
    for center, inertia in [(CRANK, 0.036), (HUB, 0.105)]:
        link = b.add_link()
        b.add_shape_sphere(link, radius=0.04)
        joint = b.add_joint_revolute(
            root,
            link,
            axis=newton.Axis.Y,
            parent_xform=wp.transform(wp.vec3(*center), wp.quat_identity()),
            armature=inertia,
            damping=0.075,
        )
        joints.append(joint)
    b.add_articulation(joints)
    b.set_joint_mimic(2, 1, coeffs=(0.0, RING / REAR))
    model = b.finalize()
    opt = SharedJointOptimizer(
        [("hinge", "hinge")],
        checkpoint=checkpoint,
        width=128,
        mlp_width=192,
        absolute_scale=True,
        previous_scale=True,
        scale_by="embodiment",
    )
    solver = SolverNeDOReduced(
        model, optimizer=opt, neural_iterations=16, line_search=True, njmax=64, nconmax=16
    )
    a, z = model.state(), model.state()
    ctrl = model.control()
    pipe = newton.CollisionPipeline(model)
    contacts = pipe.contacts()
    newton.eval_fk(model, a.joint_q, a.joint_qd, a)
    assert solver.mj_model.neq == 1
    hist = []
    for i in range(1201):
        t = i / 300
        torque = (4.4 if t < 1.2 else 2.8 if t < 2.6 else 0.0) * (1 + 0.28 * np.cos(2 * a.joint_q.numpy()[0]))
        ctrl.joint_f.assign(np.array([torque, 0], dtype=np.float32))
        if i % 5 == 0:
            hist.append([*a.joint_q.numpy(), *a.joint_qd.numpy(), torque])
        pipe.collide(a, contacts)
        solver.step(a, z, ctrl, contacts, 1 / 300)
        a, z = z, a
        if i % 100 == 0:
            print(i, hist[-1], solver.mjw_data.nefc.numpy())
    h = np.array(hist)
    assert np.isfinite(h).all() and np.max(np.abs(h[:, 1] - h[:, 0] * RING / REAR)) < 0.012
    assert h[-1, 0] > 2 * np.pi and 0 < h[-1, 2] < h[155, 2] and solver.mjw_data.nefc.numpy()[0] >= 1
    np.savez(output, history=h)


if __name__ == "__main__":
    simulate(*sys.argv[1:])
