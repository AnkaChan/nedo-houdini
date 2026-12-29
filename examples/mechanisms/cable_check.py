"""Check the simulated cable against the fixed housing at recorded frames."""

from itertools import pairwise

import numpy as np

from conduit import BORE, CABLE_RADIUS, COUNT, SLEEVES, SUBDIV, smoothpath


def check_sleeves(d):
    # Reconstruct the capsule axes directly from the saved poses. The
    # centreline is sampled more finely than in the contact kernel.
    q = d["poses"][:, 6:]
    w = d["wire"]
    assert q.shape[1] == COUNT and len(w) == COUNT + 1
    x, y, z, t = q[:, :, 3:].transpose(2, 0, 1)
    direction = np.stack(
        [2 * (x * z + t * y), 2 * (y * z - t * x), 1 - 2 * (x * x + y * y)], axis=-1
    )
    half = direction * np.linalg.norm(np.diff(w, axis=0), axis=-1)[None, :, None] * 0.5
    starts = q[:, :, :3] - half
    ends = q[:, :, :3] + half
    separation = np.linalg.norm(ends[:, :-1] - starts[:, 1:], axis=-1)
    rest_error = np.linalg.norm(q[0, :, :3] - 0.5 * (w[1:] + w[:-1]), axis=-1)
    assert rest_error.max() < 1.0e-6 and separation.max() < 0.0001
    samples = np.linspace(-1, 1, 33)[None, None, :, None]
    loads = d["wall"].reshape(len(q), COUNT, 11)
    assert np.max(abs(loads[:, SLEEVES[0][1] + 1 : SLEEVES[1][0] - 1])) == 0
    assert np.min(loads) >= 0
    centerline = smoothpath(w)
    overlap = []
    for a, b in SLEEVES:
        curve = centerline[a * SUBDIV : b * SUBDIV + 1]
        assert loads[:, a:b].max() > 0.1
        worst = 0.0
        for k in range(a - 1, b + 1):
            points = (
                q[:, k : k + 1, None, :3] + samples * half[:, k : k + 1, None, :]
            ).reshape(-1, 3)
            inside = ((points - curve[0]) @ (curve[1] - curve[0]) >= 0) & (
                (points - curve[-1]) @ (curve[-1] - curve[-2]) <= 0
            )
            p = points[inside]
            if not len(p):
                continue
            nearest = np.full(len(p), np.inf)
            # Project on every polyline edge. Include sleeve ends when applicable.
            for u, v in pairwise(curve):
                axis = v - u
                dist = p - u
                proj = np.clip((dist @ axis) / (axis @ axis), 0.0, 1.0)
                nearest = np.minimum(
                    nearest, np.linalg.norm(dist - proj[:, None] * axis, axis=1)
                )
            worst = max(worst, nearest.max() - (BORE - CABLE_RADIUS))
        overlap.append(1000 * worst)
    assert max(overlap) < 0.06, overlap
    return {
        "sleeve_peak_overlap_mm": overlap,
        "max_rod_joint_gap_mm": 1000 * separation.max(),
        "wall_peak_sample_N": loads.max(),
        "free_span_wall_force_N": loads[:, 19:39].max(),
    }
