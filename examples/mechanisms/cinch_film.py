"""Audit the bin scene, then encode the recorded samples and the synced player."""

import base64
import hashlib
import io
import json
import subprocess
import sys
from multiprocessing import Pool
from pathlib import Path

import imageio_ffmpeg as ff
import numpy as np
from PIL import Image

from cinch_design import (
    COLS,
    DURATION,
    FPS,
    HEIGHT,
    LIP,
    PAPER,
    SAMPLES,
    STRIP,
    THICK,
    N,
    R,
    path,
)


def gap(p):
    dr = np.linalg.norm(p[..., :2], axis=-1) - R
    dz = p[..., 2] - HEIGHT
    return np.minimum(np.hypot(dr, np.maximum(0, dz)) - THICK, np.hypot(dr, dz) - LIP)


def inspect_frame(sample):
    from cinch_check import crossings, finger_clearance, winding

    a, b, tf, f, tips = sample
    a, b = a.astype(float), b.astype(float)
    tape, film = a[tf], b[f]
    return (
        all(np.all(abs(winding(a[k::COLS], b)) == 1) for k in range(COLS)),
        len(crossings(tape, film)[0]),
        len(crossings(tape, tape, True)[0]),
        len(crossings(film, film, True)[0]),
        finger_clearance(tape, tips),
        finger_clearance(film, tips),
    )


def audit(run, free):
    from scipy.spatial import ConvexHull

    from cinch_check import exits, winding

    d = np.load(run / "sim.npz")
    count = round(DURATION * FPS) + 1
    times = np.arange(count) / FPS
    test = np.load(free / "sim.npz")
    for cache in [d, test]:
        for name in ["pos", "stats", "pressure", "body", "tips", "hands"]:
            assert len(cache[name]) == count and np.isfinite(cache[name]).all()
        assert cache["fps"] == FPS
    np.testing.assert_array_equal(test["hands"], d["hands"])
    np.testing.assert_array_equal(test["tips"], d["tips"])
    np.testing.assert_allclose(
        np.stack([path(times, s) for s in (-1, 1)], axis=1), d["hands"], atol=1.0e-6
    )
    assert float(test["tape_mu"]) == 0 < float(d["tape_mu"])
    assert float(test["slide"]) == float(d["slide"]) > 0
    for field in (
        "tape_faces",
        "tape_edges",
        "tape_rest",
        "tape_weights",
        "tape_k",
        "tape_bend",
        "contact",
        "rest",
    ):
        np.testing.assert_array_equal(test[field], d[field])
    body = d["body"][:, :, :3]
    drops = []
    for i in range(2):
        j = np.flatnonzero(body[:, i, 2] < HEIGHT)[0]
        assert (
            body[j - 1, i, 2] > HEIGHT
            and np.linalg.norm(body[j, i, :2]) + PAPER < R - LIP
        )
        assert d["pressure"][j, i] == 0
        drops.append(float(times[j]))
    assert drops[1] > drops[0]
    pos = d["pos"]
    c = int(d["count"])
    cloth = pos[:, :c]
    tape = pos[:, c:]
    assert tape.shape[1] == SAMPLES
    tf = d["tape_faces"]
    assert tf.shape == (2 * STRIP * (COLS - 1), 3)
    # Check all independent material rows, not their interpolated midpoint.
    center = tape[:, COLS // 2 :: COLS]
    section = tape.reshape(count, STRIP, COLS, 3)
    widths = np.linalg.norm(np.diff(section, axis=2), axis=3).sum(2)
    assert np.isfinite(widths).all() and widths.min() > 0.002
    # Across-width motion that a rigid extrusion of a line cannot represent.
    mid_offset = np.linalg.norm(
        section[:, :, 1] - 0.5 * (section[:, :, 0] + section[:, :, 2]), axis=2
    )
    assert mid_offset.max() > 1.0e-5
    rim = cloth[:, :N]
    assert np.linalg.norm(rim[times <= 4, :, :2], axis=2).min() > R
    assert np.all(body[160:, :, 2] + PAPER < rim[160:, :, 2].min(axis=1, keepdims=True))
    grips = times >= 4.05
    pressure = d["pressure"][grips, 2:4]
    assert pressure.min() > 0 and np.all(test["pressure"][times >= 5, 2:4] == 0)
    assert test["pressure"][(times >= 4) & (times <= 4.05), 2:4].min() > 0
    trace = np.array([ConvexHull(row[:, :2]).volume * 10000 for row in rim])
    after = ConvexHull(test["pos"][-1, :N, :2]).volume * 10000
    assert trace[-1] < trace[0] * 0.2 and after > trace[0] * 0.9
    f = d["faces"]
    tips = d["tips"].astype(float)
    with Pool(10) as pool:
        results = np.array(
            pool.map(
                inspect_frame,
                [(a, b, tf, f, t) for a, b, t in zip(tape, cloth, tips, strict=True)],
            )
        )
    assert results[:, 0].all(), "Tape has left the sleeve"
    film_hits, self_hits, liner_hits = [
        np.flatnonzero(row).tolist() for row in results[:, 1:4].T
    ]
    hold = slice(-FPS // 2 - 1, None)
    span = np.ptp(rim[hold].mean(1), axis=0) * 1e3
    movement = np.linalg.norm(np.diff(pos[hold], axis=0), axis=-1) * 1e3
    seg = np.roll(tape, -COLS, 1)
    g = min(gap(tape * (1 - t) + seg * t).min() for t in np.linspace(0, 1, 7))
    assert min(g, gap(cloth).min()) > 0
    report = {
        "frames": count,
        "paper_entry_s": drops,
        "max_segment_strain": float(d["stats"][:, 1].max() - 1),
        "exit_segments_initial": exits(center[0], cloth[0]),
        "exit_segments_final": exits(center[-1], cloth[-1]),
        "max_across_width_midpoint_deviation_mm": float(mid_offset.max() * 1000),
        "tape_nodes": SAMPLES,
        "tape_faces": len(tf),
        "width_mm_min_median_max": (
            np.percentile(widths, [0, 50, 100]) * 1000
        ).tolist(),
        "film_nodes": c,
        "film_self_crossing_frames": liner_hits,
        "tape_finger_clearance_lower_bound_mm": float(results[:, 4].min() * 1e3),
        "film_finger_clearance_lower_bound_mm": float(results[:, 5].min() * 1e3),
        "last_half_second_rim_center_span_xyz_mm": span.tolist(),
        "last_half_second_particle_motion_mm_per_frame_p50_p95_max": np.percentile(
            movement, [50, 95, 100]
        ).tolist(),
        "last_half_second_hull_span_cm2": float(np.ptp(trace[hold])),
        "tape_film_crossing_frames": film_hits,
        "tape_self_crossing_frames": self_hits,
        "closed_cross_sections_per_frame": len(winding(center[0], cloth[0])),
        "min_summed_normal_load_per_grip_N": float(pressure.min()),
        "film_node_gap_mm": float(gap(cloth).min() * 1000),
        "tape_longitudinal_edge_gap_mm": float(g * 1000),
        "opening_hull_initial_cm2": float(trace[0]),
        "opening_hull_final_cm2": float(trace[-1]),
        "tape_finger_friction": float(d["tape_mu"]),
        "tape_sleeve_friction": float(d["slide"]),
        "zero_grip_friction_final_cm2": float(after),
    }
    return report, [round(float(v), 3) for v in trace]


def inspect_mesh(run):
    d = np.load(run / "sim.npz")
    c = int(d["count"])
    indices = np.r_[: 3 * N, c - 3 * N : c + SAMPLES]
    f = d["faces"]
    select = np.full(c, -1)
    select[indices[: 6 * N]] = np.arange(6 * N)
    f = select[f]
    triangles = f[(f >= 0).all(axis=1)]
    # Store only the folded hem and the cloth tape at 0.1 mm resolution.
    samples = np.rint(d["pos"][:, indices] * 10000).astype("<i2")
    return json.dumps(
        {
            "mesh": triangles.tolist(),
            "tape": (d["tape_faces"] + 6 * N).tolist(),
            "nodes": 6 * N,
            "n": len(indices),
            "positions": base64.b64encode(samples.tobytes()).decode(),
        }
    )


def encode(run, mp4, count):
    assert sorted(p.name for p in (run / "frames").glob("*.png")) == [
        f"{i:04d}.png" for i in range(count)
    ]
    subprocess.run(
        [
            ff.get_ffmpeg_exe(),
            "-loglevel",
            "error",
            "-y",
            "-framerate",
            str(FPS),
            "-i",
            str(run / "frames/%04d.png"),
            "-vf",
            "scale=out_color_matrix=bt709:out_range=tv,format=yuv420p",
            "-colorspace",
            "bt709",
            "-color_primaries",
            "bt709",
            "-color_trc",
            "bt709",
            "-c:v",
            "libx264",
            "-preset",
            "fast",
            "-threads",
            "14",
            "-g",
            str(FPS),
            "-crf",
            "15",
            "-movflags",
            "+faststart",
            str(mp4),
        ],
        check=True,
    )
    assert ff.count_frames_and_secs(str(mp4))[0] == count


def main(out):
    run = out / "main"
    web = out / "web"
    web.mkdir(exist_ok=True)
    report, trace = audit(run, out / "free")
    print(report, flush=True)
    (out / "audit.json").write_text(json.dumps(report, indent=2) + "\n")
    for kind in ("tape_film", "tape_self", "film_self"):
        assert not report[kind + "_crossing_frames"], kind
    assert report["tape_finger_clearance_lower_bound_mm"] > 0.16
    assert report["film_finger_clearance_lower_bound_mm"] > 0
    assert max(report["last_half_second_rim_center_span_xyz_mm"]) < 1
    close = io.BytesIO()
    with Image.open(out / "close/proof/0000.png") as img:
        img.convert("RGB").save(close, "JPEG", quality=96, subsampling=0)
    video = web / "cinch.mp4"
    encode(run, video, len(trace))
    tag = hashlib.sha256(video.read_bytes()).hexdigest()[:12]
    poster = io.BytesIO()
    with Image.open(run / "frames/0000.png") as img:
        img.convert("RGB").save(poster, "JPEG", quality=91)
    template = Path(__file__).with_name("cinch.html").read_text()
    html = (
        template.replace("CLOSEUP", base64.b64encode(close.getvalue()).decode())
        .replace("POSTER", base64.b64encode(poster.getvalue()).decode())
        .replace("/*RECORDS*/", json.dumps(trace))
        .replace("/*MESH*/", inspect_mesh(run))
        .replace("LINER_HITS", str(len(report["film_self_crossing_frames"])))
        .replace(
            "SPAN_MM",
            format(max(report["last_half_second_rim_center_span_xyz_mm"]), ".2f"),
        )
        .replace("FREE_AREA", format(report["zero_grip_friction_final_cm2"], ".1f"))
        .replace("FILM_HITS", str(len(report["tape_film_crossing_frames"])))
        .replace("SELF_HITS", str(len(report["tape_self_crossing_frames"])))
        .replace("cinch.mp4", f"cinch.mp4?v={tag}")
    )
    (web / "index.html").write_text(html)


if __name__ == "__main__":
    main(Path(sys.argv[1]))
