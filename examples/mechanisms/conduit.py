"""Rest centreline shared by the fixed sleeve contact and the hollow render mesh."""

import numpy as np

STEPS = 2
COUNT = 26 * STEPS
SLEEVES = ((1 * STEPS, 9 * STEPS), (20 * STEPS, 25 * STEPS))
CABLE_RADIUS = 0.0017
BORE = 0.0025
SUBDIV = 8


def smoothpath(points, sub=SUBDIV):
    # Uniform samples on a cubic Hermite centreline through the rod nodes.
    p = np.asarray(points)
    d = np.gradient(p, axis=-2)
    u = np.arange(sub)[None, :, None] / sub
    x = p[..., :-1, None, :] * (1 - u) ** 2 * (1 + 2 * u) + p[
        ..., 1:, None, :
    ] * u**2 * (3 - 2 * u)
    x += d[..., :-1, None, :] * u * (1 - u) ** 2 - d[..., 1:, None, :] * u**2 * (1 - u)
    return np.concatenate([x.reshape(*p.shape[:-2], -1, 3), p[..., -1:, :]], axis=-2)
