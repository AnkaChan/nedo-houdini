"""Pitch-line geometry shared by the reduced drivetrain and the chain mesh."""

from math import asin, cos, pi, sin, sqrt

import numpy as np

PITCH = 0.0127
COUNT = 100
REAR = 18
RING = 48
SMALL = REAR * PITCH / (2 * pi)
LARGE = RING * PITCH / (2 * pi)
DROP = 0.059
AXLE = 0.391
LINE = -0.052


# Pick the stay length that closes the loop with an even number of links.
def geometry(d):
    beta = asin((LARGE - SMALL) / d)
    run = d * cos(beta)
    wrap = LARGE * (pi + 2 * beta)
    return beta, run, wrap, 2 * run + wrap + SMALL * (pi - 2 * beta)


lo, hi = 0.32, 0.52
for _ in range(60):
    D = (lo + hi) / 2
    if geometry(D)[3] < COUNT * PITCH:
        lo = D
    else:
        hi = D
B, L, A, TOTAL = geometry(D)
SLOPE = asin(DROP / D)
BB = sqrt(D * D - DROP * DROP)
HUB = np.array([0.0, LINE, AXLE])
CRANK = np.array([BB, LINE, AXLE - DROP])
PHASE_SMALL = SLOPE - B
PHASE_LARGE = SLOPE - B - (L % PITCH) / LARGE


def pins(angle):
    """Arc-length reduction. One crank revolution transports exactly 48 pitches."""
    s = (PITCH * np.arange(COUNT) + angle * LARGE) % TOTAL
    u = -B + (s - L) / LARGE
    v = pi + B + (s - 2 * L - A) / SMALL
    cond = [s < L, s < L + A, s < 2 * L + A]
    x = np.select(
        cond,
        [s * cos(B) - SMALL * sin(B), D + LARGE * np.sin(u), (2 * L + A - s) * cos(B) - SMALL * sin(B)],
        SMALL * np.sin(v),
    )
    z = np.select(
        cond,
        [SMALL * cos(B) + s * sin(B), LARGE * np.cos(u), -SMALL * cos(B) - (2 * L + A - s) * sin(B)],
        SMALL * np.cos(v),
    )
    return HUB + np.column_stack((x * cos(SLOPE) + z * sin(SLOPE), s * 0, z * cos(SLOPE) - x * sin(SLOPE)))
