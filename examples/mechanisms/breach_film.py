"""Encode the flume sequence with synchronized downstream particle counts."""

import base64
import hashlib
import json
import subprocess
import sys
from pathlib import Path

import imageio_ffmpeg as ff
import numpy as np
from PIL import Image


def page(root):
    web = root / "web"
    runs = json.loads((root / "audit.json").read_text())
    data = np.loadtxt(root / "traces.csv", skiprows=1, delimiter=",", dtype=int)
    assert data.shape == (481, 9)
    drift = np.loadtxt(root / "displacement.csv", skiprows=1, delimiter=",")
    assert drift.shape == (len(data), 2)
    plot = [
        [*counts, *rows]
        for counts, rows in zip(
            data[:, [1, 2, 4, 5, 0, 7]].tolist(), drift.round(3).tolist(), strict=True
        )
    ]
    html = Path(__file__).with_name("breach.html").read_text()
    html = html.replace(
        "/*DATA*/",
        json.dumps(plot, separators=(",", ":")),
    )
    for name in ("wet", "two", "idle"):
        first = runs[name]["first_water_s"]
        when = f"在 {first:.3f} 秒到达" if first is not None else "12 秒内未到达"
        html = html.replace(name.upper() + "ARRIVAL", when)
    html = html.replace("WATERCOUNT", format(runs["wet"]["water"], ",")).replace(
        "SANDCOUNT", format(runs["wet"]["sand"], ",")
    )
    html = (
        html.replace("MATCHTOTAL", format(runs["matched"]["count"], ","))
        .replace("MATCHWET", str(runs["matched"]["wet"]))
        .replace("MATCHDRY", str(runs["matched"]["dry"]))
    )
    html = html.replace(
        "FREEFLOW", format(runs["wet"]["uncontacted_water_downstream"], ",")
    ).replace("ALLFLOW", format(runs["wet"]["fluid_reached"], ","))
    html = html.replace("IDLESLIDE", format(runs["idle"]["sand_reached"], ","))
    for label, mm in {
        "HISTORYMM": runs["control"]["history"]["median_mm"],
        "SLIDINGMM": runs["control"]["sliding"]["median_mm"],
        "IDLEMM": runs["idle"]["third_second_mm"],
        "REFMM": drift[120, 1],
    }.items():
        html = html.replace(label, f"{mm:.3f}")
    previous = json.loads(
        Path(__file__).with_name("breach_pool_reference.json").read_text()
    )
    for key, pool in [("OLD", previous), ("NEW", runs["wet"]["basin_9s"])]:
        html = html.replace(key + "POOL", format(pool["median_mm"], ".2f")).replace(
            key + "PC", format(100 * pool["over_cm"] / pool["selected"], ".1f")
        )
    unprepared = json.loads(
        Path(__file__).with_name("breach_unsettled.json").read_text()
    )
    for key, run, profile in [
        ("OLD", unprepared, unprepared),
        ("NEW", runs["wet"], runs["wet"]["compression"]),
    ]:
        crest = profile["crest_mm"]
        points = " ".join(
            f"{37 + i * 323 / (len(crest) - 1):.2f},{12 - mm * 80 / 30:.3f}"
            for i, mm in enumerate(crest)
        )
        lift = "、".join(f"{row['max_recovery_mm']:.2f}" for row in profile["flanks"])
        collision = next(r for r in run["impact"] if r["incident_m_s"] == 1)
        html = html.replace(key + "TRACE", points)
        html = html.replace(key + "CREST", f"{profile['opening_range_mm']:.3f}")
        html = html.replace(key + "LIFTS", lift)
        html = html.replace(key + "P95", f"{run['opening_p95_mm']:.3f}")
        html = html.replace(key + "REBOUND", f"{collision['restitution_median']:.3f}")
    files = ["breach.mp4", "cover.jpg"]
    comparison = root / "settling.mp4"
    if comparison.exists():
        encoded = base64.b64encode(comparison.read_bytes()).decode("ascii")
        html = html.replace(
            "<!--COMPARISON-->",
            f'<video id="comparison" src="data:video/mp4;base64,{encoded}" controls playsinline muted loop '
            'preload="metadata" aria-label="第一斗同步对照，左为上一版，右为本版"></video>'
            '<div class="muted">左为上一版，右为本版。两侧从开场同步播放，均为仿真速度的四分之一。</div>',
        )
    for file in files:
        tag = hashlib.sha256((web / file).read_bytes()).hexdigest()[:12]
        html = html.replace('"' + file + '"', '"' + file + "?v=" + tag + '"')
    (web / "index.html").write_text(html)


def film(root):
    web = root / "web"
    web.mkdir(exist_ok=True)
    clip = web / "breach.mp4"
    frames = root / "frames"
    assert len(list(frames.glob("*.png"))) == 481
    with Image.open(frames / "0198.png") as im:
        im.convert("RGB").save(web / "cover.jpg", quality=96)
    subprocess.run(
        [
            ff.get_ffmpeg_exe(),
            "-hide_banner",
            "-loglevel",
            "error",
            "-y",
            "-framerate",
            "30",
            "-i",
            str(frames / "%04d.png"),
            "-vf",
            "tpad=start=8:start_mode=clone:stop=21:stop_mode=clone,scale=out_color_matrix=bt709:out_range=tv,format=yuv420p",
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
            "-crf",
            "15",
            "-force_key_frames",
            "4.6,8.933333,12.0",
            "-movflags",
            "+faststart",
            str(clip),
        ],
        check=True,
    )
    assert ff.count_frames_and_secs(str(clip)) == (510, 17.0)
    page(root)


if __name__ == "__main__":
    film(Path(sys.argv[1]))
