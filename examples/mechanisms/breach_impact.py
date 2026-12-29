"""Measure the rebound of pairs in flight with the same NeDO step as the flume."""

import json
import sys
from pathlib import Path

import newton
import numpy as np
import warp as wp

from breach import DG, MS, RATE, Flume, finish


def exercise():
    wp.set_device("cuda:0")
    builder = newton.ModelBuilder(gravity=(0.0, 0.0, 0.0))
    # Eight different substep phases at each specified relative speed.
    speeds = (0.25, 0.5, 1.0, 1.5, 2.0)
    phases = 8
    for row, speed in enumerate(speeds):
        for index in range(phases):
            distance = DG + speed * (4.0 + (index + 0.5) / phases) / RATE
            for sign in (-1, 1):
                builder.add_particle(
                    pos=wp.vec3(
                        -1.3 + row * 0.16 + sign * distance / 2,
                        (index - 3.5) * 0.103,
                        0.3,
                    ),
                    vel=wp.vec3(-sign * speed / 2, 0.0, 0.0),
                    mass=MS,
                    radius=DG / 2,
                )
    model = finish(builder)
    solver = Flume(model, model.particle_count)
    a, b = model.state(), model.state()
    solver.tool.assign(np.array([[0, 1.05, 0], [0, 0, 0], [0, 0, 0]], "f"))
    ctrl = model.control()
    velocities = []
    distances = []
    for _ in range(50):
        vel = a.particle_qd.numpy()[:, 0].reshape(len(speeds), phases, 2)
        x = a.particle_q.numpy()[:, 0].reshape(len(speeds), phases, 2)
        velocities.append(vel[:, :, 1] - vel[:, :, 0])
        distances.append(x[:, :, 1] - x[:, :, 0])
        solver.advance(a, b, ctrl)
        a, b = b, a
    assert not solver.touched.numpy().any()
    assert not solver.overflow.numpy().any()
    distance = np.array(distances)
    assert (distance.min(axis=0) < DG).all()
    assert (distance[-1] > DG).all()
    v = np.array(velocities)
    assert (v[4] < 0).all() and (v[-1] > 0).all()
    e = v[-1] / (-v[4])
    return [
        {
            "incident_m_s": speed,
            "restitution_median": float(np.median(e[i])),
            "min": float(e[i].min()),
            "max": float(e[i].max()),
        }
        for i, speed in enumerate(speeds)
    ]


if __name__ == "__main__":
    result = exercise()
    Path(sys.argv[1]).write_text(json.dumps(result, indent=2))
    print(result)
