"""Measure the grip and brush contacts, then assemble the native-rate preview."""

import argparse
import base64
import json
import subprocess
from pathlib import Path

import imageio_ffmpeg as ff
import numpy as np
from scipy.spatial.transform import Rotation

from demo_clock import FPS


def opposition(d, pattern, skin):
    # The thumb is a sweep of 22 cross sections in both poses. Check the
    # centreline against the relaxed glove before testing the dynamic motion.
    thumb = d["region"] == 5

    def line(p):
        return p[..., thumb, :].reshape(p.shape[:-2] + (22, -1, 3)).mean(axis=-2)

    def length(points):
        return 1000 * np.linalg.norm(np.diff(points, axis=-2), axis=-1).sum(axis=-1)

    relaxed = length(line(pattern["open"]))
    closed = length(line(pattern["closed"]))
    assert abs(closed - relaxed) < 0.05 * relaxed
    z = d["axis"]
    x = np.cross([0.0, 1.0, 0.0], z)
    x /= np.linalg.norm(x, axis=1, keepdims=True)
    y = np.cross(z, x)
    curve = (line(skin) - d["hand"][:, None]) @ np.stack((x, y, z), axis=-1)
    # Positive local Y is the palm side. The tip should stay next to the index.
    tip = curve[:, -1] * 1000
    assert (tip[:, 1] > 0).all() and (tip[:, 2] > 0).all()
    assert np.max(np.abs(length(curve) - relaxed)) < 0.05 * relaxed
    load = d["skin_load"][:, thumb].sum(axis=1)
    assert np.all(load > 0)
    return load, {
        "thumb_relaxed_mm": relaxed,
        "thumb_grasp_mm": closed,
        "thumb_min_palmar_tip_y_mm": tip[:, 1].min(),
        "thumb_normal_min_N": load.min(),
        "thumb_normal_max_N": load.max(),
        "thumb_contact_samples": int(np.count_nonzero(load)),
    }


def measure(root):
    d = np.load(root / "sim.npz")
    other = np.load(root / "free.npz")
    q = d["body"]
    rest = d["rest"]
    p = d["pos"]
    n = int(d["n"])
    first = int(d["first"])
    assert int(other["hz"]) == int(d["hz"]) and d["mu"] > 0 and other["mu"] == 0
    assert len(p) == len(q) == 7 * FPS + 1 and int(d["fps"]) == FPS
    assert all(np.isfinite(v).all() for v in (p, q, d["loads"]))
    np.testing.assert_allclose(d["hand"][0], other["hand"][0])
    np.testing.assert_allclose(d["axis"][0], other["axis"][0])

    def slide(v):
        return 1000.0 * np.linalg.norm(
            d["hand"][0]
            - v[:3]
            - d["grip"] * Rotation.from_quat(v[3:]).as_matrix()[:, 2]
        )

    held = slide(d["early"])
    free = slide(other["early"])
    rot = Rotation.from_quat(q[:, 3:]).as_matrix()
    grip = q[:, :3] + rot[:, :, 2] * d["grip"]
    drift = 1000.0 * np.linalg.norm(grip - d["hand"], axis=1)
    target = q[:, None, :3] + np.einsum("ijk,nk->inj", rot, rest[:n])
    bends = 1000.0 * np.linalg.norm(p[:, 6:n:7] - target[:, 6::7], axis=2).max(1)
    centerlines = p[:, :n].reshape(len(p), -1, 7, 3)
    chord = centerlines[:, :, 6] - centerlines[:, :, 0]
    unit = chord / np.linalg.norm(chord, axis=2, keepdims=True)
    # Distance to each bundle's own chord removes rigid translation and rotation.
    bow = 1000 * np.linalg.norm(
        np.cross(centerlines - centerlines[:, :, :1], unit[:, :, None]), axis=3
    ).max(axis=(1, 2))
    peak = bow.argmax()
    tuft = int(
        np.linalg.norm(
            np.cross(centerlines[peak] - centerlines[peak, :, :1], unit[peak, :, None]),
            axis=2,
        )
        .max(1)
        .argmax()
    )
    span = slice(7 * tuft, 7 * tuft + 7)
    line = (p[:, span] - p[:, span.start : span.start + 1]) @ rot
    undeformed = rest[span] - rest[span.start]
    # One fixed plane in the brush frame. Keep the same tuft and metric scale.
    along = undeformed[-1] / np.linalg.norm(undeformed[-1])
    across = line[peak] - np.outer(line[peak] @ along, along)
    side = across[np.linalg.norm(across, axis=1).argmax()]
    plane = np.stack([along, side / np.linalg.norm(side)], axis=1)
    projection = np.round(1000 * line @ plane, 3)
    (root / "tuft.json").write_text(
        json.dumps(projection[:-1].tolist(), separators=(",", ":"))
    )
    rubber = (p[:, n:first] - q[:, None, :3]) @ rot
    clearance = 1000 * np.linalg.norm(rubber[:, :, :2], axis=2).min() - 12
    assert clearance > 0 and bow.max() > 8 and bow[0] < 3
    with np.load(root / "glove.npz") as pattern:
        thumb_load, thumb_metrics = opposition(d, pattern, p[:, n:first])
    water = p[:, first:]

    def gap(a):
        # Above the rim, the side wall ends and the top surface takes over.
        return np.maximum(
            a[:, :, 2] - 0.418,
            np.minimum(
                a[:, :, 2] - 0.235,
                0.055
                + 0.58 * (a[:, :, 2] - 0.235)
                - np.hypot(a[:, :, 0], a[:, :, 1] / 0.84),
            ),
        )

    rim = gap(water).min()
    brush = gap(p[:, :n]).min()
    wall, normal, vertical, water_force = d["loads"].T
    assert held < 2 and free > 50 and drift.max() < 10
    assert normal.min() > 0 and wall.max() > 1 and (wall > 0.1).sum() > FPS
    assert water_force.max() > 1 and bends.max() > 5
    assert rim > 0 and brush > 0
    out = {
        **thumb_metrics,
        "skin_vertices": first - n,
        "tufts": n // 7,
        "min_glove_node_handle_clearance_mm": clearance,
        "peak_bow_mm": bow.max(),
        "bundle_index": tuft,
        "frame_peak_bow": int(np.argmax(bow)),
        "initial_bow_mm": bow[0],
        "physics_hz": int(d["hz"]),
        "fps": FPS,
        "steps_per_frame": int(d["hz"]) // FPS,
        "water_particles": water.shape[1],
        "nominal_litres": water.shape[1] * 0.007**3 * 1000,
        "sampled_min_water_center_basin_margin_mm": 1000 * rim,
        "sampled_min_bundle_center_basin_margin_mm": 1000 * brush,
        "grip_mu": float(d["mu"]),
        "grip_offset_at_150ms_mm": held,
        "grip_offset_zero_mu_at_150ms_mm": free,
        "max_grip_offset_mm": drift.max(),
        "peak_bundle_wall_sum_N": wall.max(),
        "contact_seconds_above_0_1N": np.sum(wall[:-1] > 0.1) / FPS,
        "peak_tip_offset_mm": bends.max(),
        "peak_grip_normal_sum_N": normal.max(),
        "last_water_particles_above_400mm": int((water[-1, :, 2] > 0.4).sum()),
    }
    report = json.dumps(out, default=float, indent=2)
    print(report)
    (root / "audit.json").write_text(report + "\n")
    np.savetxt(
        root / "trace.csv",
        np.column_stack(
            [
                np.arange(len(q)) / FPS,
                wall,
                normal,
                vertical,
                water_force,
                drift,
                bends,
                bow,
                thumb_load,
            ]
        ),
        header="time_s,wall_sum_N,grip_normal_sum_N,friction_vertical_N,water_bundle_sum_N,grip_offset_mm,max_tip_offset_mm,max_bow_mm,thumb_normal_N",
        fmt="%.6f",
        delimiter=",",
        comments="",
    )


def encode(root):
    movie = root / "NeDO-Scrub-1080p60.mp4"
    frames = root / "frames"
    assert sorted(frames.glob("*.png")) == [
        frames / f"{i:04d}.png" for i in range(7 * FPS)
    ]
    subprocess.run(
        [
            ff.get_ffmpeg_exe(),
            "-hide_banner",
            "-loglevel",
            "error",
            "-y",
            "-framerate",
            str(FPS),
            "-i",
            str(frames / "%04d.png"),
            "-vf",
            "scale=out_color_matrix=bt709:out_range=tv,format=yuv420p",
            "-color_primaries",
            "bt709",
            "-color_trc",
            "bt709",
            "-colorspace",
            "bt709",
            "-c:v",
            "libx264",
            "-preset",
            "fast",
            "-threads",
            "12",
            "-crf",
            "15",
            "-force_key_frames",
            "1.266667,2.966667,4.300000,6.083333",
            "-movflags",
            "+faststart",
            str(movie),
        ],
        check=True,
    )
    assert ff.count_frames_and_secs(str(movie)) == (7 * FPS, 7.0)
    stream = ff.read_frames(str(movie))
    metadata = next(stream)
    stream.close()
    assert metadata["fps"] == FPS and metadata["size"] == (1920, 1080)

    page = Path(__file__).with_name("scrub.html").read_text()
    for view in ("Palm", "Thumb", "Back"):
        jpg = subprocess.check_output(
            [
                ff.get_ffmpeg_exe(),
                "-v",
                "error",
                "-i",
                str(root / (view + ".png")),
                "-vf",
                "scale=720:540",
                "-frames:v",
                "1",
                "-q:v",
                "2",
                "-c:v",
                "mjpeg",
                "-f",
                "image2pipe",
                "-",
            ]
        )
        page = page.replace("/*" + view + "*/", base64.b64encode(jpg).decode())
    trace = np.loadtxt(root / "trace.csv", delimiter=",", skiprows=1)
    assert len(trace) == 7 * FPS + 1
    page = (
        page.replace("/*TUFT*/", (root / "tuft.json").read_text())
        .replace("/*AUDIT*/", (root / "audit.json").read_text())
        .replace("/*TRACE*/", json.dumps(trace[:-1].tolist(), separators=(",", ":")))
        .replace("/*VIDEO*/", base64.b64encode(movie.read_bytes()).decode())
    )
    (root / "NeDO-Scrub.html").write_text(page)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("run", type=Path)
    parser.add_argument("--film", action="store_true")
    args = parser.parse_args()
    measure(args.run)
    if args.film:
        encode(args.run)
