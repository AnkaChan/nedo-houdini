"""Finite-frame mesh checks for the drawtape and folded liner."""

import numpy as np
from scipy.spatial import cKDTree

from cinch_design import SLOT, N


def triple(u, v):
    return (u * v).sum(axis=-1)


def hits(a, b, tri):
    # Signed segment crossings of triangles, with barycentrics.
    x, y, z = tri[..., 0, :], tri[..., 1, :], tri[..., 2, :]
    u = y - x
    v = z - x
    n = np.cross(u, v)
    w = b - a
    denom = triple(w, n)
    scale = np.where(abs(denom) > 1.0e-16, denom, 1.0)
    t = triple(x - a, n) / scale
    h = np.cross(w, a - x)
    i = triple(v, h) / scale
    j = -triple(u, h) / scale
    return np.where(
        (abs(denom) > 1.0e-16) & (i >= 0) & (j >= 0) & (i + j < 1) & (t >= 0) & (t < 1),
        np.sign(denom),
        0.0,
    )


def crossings(a, b, same=False):
    """Check all six edge/face directions of each candidate triangle pair."""
    ac = a.mean(axis=1)
    bc = b.mean(axis=1)
    ra = np.linalg.norm(a - ac[:, None], axis=-1).max()
    rb = np.linalg.norm(b - bc[:, None], axis=-1).max(axis=1)
    near = cKDTree(ac).query_ball_point(bc, ra + rb)
    i = np.concatenate(near).astype(int)
    j = np.repeat(np.arange(len(near)), list(map(len, near)))
    if same:
        take = i < j
        i, j = i[take], j[take]
    # Reject non-overlapping axis-aligned boxes, then shared vertices on self pairs.
    both = (
        (a.min(axis=1)[i] <= b.max(axis=1)[j]) & (a.max(axis=1)[i] >= b.min(axis=1)[j])
    ).all(axis=-1)
    i, j = i[both], j[both]
    if same:
        separate = ~(a[i, :, None] == b[j, None, :]).all(axis=-1).any(axis=(1, 2))
        i, j = i[separate], j[separate]
    u, v = a[i], b[j]
    cross = np.zeros(len(i), bool)
    for r, s in [(u, v), (v, u)]:
        for k in range(3):
            cross |= hits(r[:, k], r[:, (k + 1) % 3], s) != 0
    return i[cross], j[cross]


def sections(tape, cloth):
    # Each complete section of the sleeve must remain threaded exactly once.
    i = np.arange(N)
    i = i[(i % (N // 2) >= SLOT) & (i % (N // 2) <= N // 2 - SLOT)]
    k = len(cloth) - 3 * N
    rings = cloth[i[:, None] + np.array([0, N, 2 * N, k + 2 * N, k + N, k])]
    tri = np.stack(
        [
            rings,
            np.roll(rings, -1, axis=1),
            np.broadcast_to(rings.mean(axis=1, keepdims=True), rings.shape),
        ],
        axis=-2,
    )
    seg = np.roll(tape, -1, axis=0)
    return hits(tape[None, None], seg[None, None], tri[:, :, None]).sum(axis=1)


def winding(tape, cloth):
    return sections(tape, cloth).sum(axis=1)


def exits(tape, cloth):
    # Report the material segments which pierce the two ends of each channel.
    cross = sections(tape, cloth)
    return [
        np.flatnonzero(row).tolist()
        for row in cross[[0, len(cross) // 2 - 1, len(cross) // 2, -1]]
    ]


def finger_clearance(tri, tips):
    """Lower bound on the separation from each of the eight rounded fingertips.

    Test face normals, edge cross products and directions from the core to
    triangle vertices. The box support function includes the rounded fillet.
    """
    from cinch_design import HALF_LENGTH, TIP_RADIUS, TIPS

    lo, hi = tri.min(axis=1), tri.max(axis=1)
    centers = (tips.reshape(4, 4, 3)[:, :2] + tips.reshape(4, 4, 3)[:, 2:]) * 0.5
    half = np.array([HALF_LENGTH, TIPS, TIPS])
    core = half - TIP_RADIUS
    corners = core * (2 * np.indices((2, 2, 2)).reshape(3, -1).T - 1)
    gap = 0.005
    for center in centers.reshape(-1, 3):
        q = (
            tri[((lo < center + half + gap) & (hi > center - half - gap)).all(axis=1)]
            - center
        )
        if not len(q):
            continue
        e = np.roll(q, -1, axis=1) - q
        unit = np.broadcast_to(np.eye(3), e.shape)
        # A closest pair may also be a box corner and an interior edge point.
        delta = corners[None, None, :, :] - q[:, :, None, :]
        along = (delta * e[:, :, None, :]).sum(-1) / np.maximum(
            (e * e).sum(-1)[:, :, None], 1.0e-16
        )
        corner_axes = delta - np.clip(along, 0, 1)[:, :, :, None] * e[:, :, None, :]
        normals = np.concatenate(
            [
                unit,
                np.cross(e[:, 0:1], e[:, 1:2]),
                np.cross(unit[:, None], e[:, :, None]).reshape(-1, 9, 3),
                q - np.clip(q, -core, core),
                corner_axes.reshape(-1, 24, 3),
            ],
            axis=1,
        )
        normals /= np.maximum(np.linalg.norm(normals, axis=-1, keepdims=True), 1.0e-14)
        proj = q @ normals.swapaxes(1, 2)
        sep = np.maximum(proj.min(1), -proj.max(1)) - abs(normals) @ core - TIP_RADIUS
        gap = min(gap, float(sep.max(1).min()))
    return gap
