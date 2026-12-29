"""Reconstruct the water surface. The simulation has no surface mesh."""

import sys
from multiprocessing import Pool
from pathlib import Path

import numpy as np
from scipy.ndimage import gaussian_filter, map_coordinates
from skimage.measure import marching_cubes

from spillway import BASE


def frame(i):
    p = positions[i, n:]
    pitch = dx / 2
    origin = np.floor(p.min(0) / pitch) * pitch - dx * 2
    loc = (p - origin) / pitch
    grid = np.zeros((np.ceil(loc.max(0)).astype(int) + 6).tolist(), np.float32)
    cells = loc.astype(np.int32)
    delta = loc - cells
    for bit in np.ndindex(2, 2, 2):
        weights = np.prod(np.where(bit, delta, 1 - delta), axis=1)
        np.add.at(grid, tuple((cells + bit).T), 8 * weights)
    field = gaussian_filter(grid, 1.13)
    # Do not let the smoothing radius bridge the bucket side plates.
    u, z, theta, slew = poses[i]
    co, si = np.cos(yaw + slew), np.sin(yaw + slew)
    center = np.array([BASE * 0.8 + (u - BASE) * co, BASE * 0.6 + (u - BASE) * si, z])
    start = np.maximum(0, np.floor((center - origin - 0.437) / pitch).astype(int))
    end = np.minimum(
        field.shape, np.ceil((center - origin + 0.437) / pitch).astype(int)
    )
    if (end > start).all():
        region = tuple(slice(a, b) for a, b in zip(start, end))
        xyz = np.indices(end - start).reshape(3, -1).T
        x, y, h = ((xyz + start) * pitch + origin - center).T
        t = x * co + y * si
        side = y * co - x * si
        a = t * np.cos(theta) + h * np.sin(theta)
        b = h * np.cos(theta) - t * np.sin(theta)
        inside = np.ones_like(a, dtype=bool)
        for v1, v2 in zip(edge, np.roll(edge, -1, axis=0)):
            dx1, dz1 = v2 - v1
            inside &= dx1 * (b - v1[1]) - dz1 * (a - v1[0]) >= 0
        mask = inside & (np.abs(np.abs(side) - half) < 0.011)
        field[region][mask.reshape(tuple(end - start))] = 0
    # Isosurface of the deposited particle volumes. Reorient normals outward.
    v, f, _, _ = marching_cubes(field, 0.302, gradient_direction="ascent")
    f = np.ascontiguousarray(f)
    if (
        np.sum(np.cross(v[f[:, 1]] - v[f[:, 0]], v[f[:, 2]] - v[f[:, 0]]) * v[f[:, 0]])
        < 0
    ):
        f = f[:, ::-1].copy()
    a, b = f.ravel(), np.roll(f, 1, 1).ravel()
    deg = np.bincount(a)[:, None].clip(1)
    for k in range(2):
        avg = np.column_stack([np.bincount(a, weights=v[b, j]) for j in range(3)]) / deg
        v = 0.6 * v + 0.4 * avg
    grains = (positions[i, :n] - origin) / pitch
    wet = map_coordinates(field, grains.T, order=1, mode="constant")
    np.savez(out / f"{i:04}.npz", v=(origin + v * pitch).astype("f"), f=f, wet=wet)
    if i % 20 == 0:
        print(i, len(v), len(f), flush=True)


if __name__ == "__main__":
    data = Path(sys.argv[1])
    d = np.load(data)
    out = data.parent / "surface"
    out.mkdir(exist_ok=True)
    n = int(d["count"])
    dx = float(d["size"][1])
    positions = d["pos"]
    half = float(d["half"])
    yaw = float(d["yaw"])
    edge = d["edge"]
    poses = d["tool"]
    with Pool(10) as pool:
        pool.map(frame, range(len(positions)), chunksize=2)
    wet = np.load(sys.argv[2])[-1].astype(float) if len(sys.argv) > 2 else np.zeros(n)
    history = []
    for i in range(len(positions)):
        wet = np.maximum(
            wet * 0.997, (np.load(out / f"{i:04}.npz")["wet"] * 7).clip(0, 1)
        )
        history.append(wet)
    np.save(out / "wet.npy", np.array(history))
