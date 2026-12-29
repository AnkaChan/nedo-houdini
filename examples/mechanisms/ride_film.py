"""A held drivetrain shot and an independent two-camera brake replay."""

import hashlib
import json
import subprocess
import sys
from pathlib import Path

import imageio_ffmpeg as ff
import numpy as np
from PIL import Image, ImageDraw, ImageFilter

from ride_timing import (
    FPS,
    HAND_END,
    INSET,
    LAST,
    LENGTH,
    REPLAY,
    RING,
    RING_END,
    SPLIT,
    STILL,
    sample,
)

SIZE = (1920, 1080)


def ease(x):
    x = min(1.0, max(0.0, x))
    return x * x * (3 - 2 * x)


def corner(image, detail, amount, w):
    # A quiet fade in place. Both insets sit clear of the chain and the wheel.
    h = round(w * detail.height / detail.width)
    x, y = SIZE[0] - w - 42, 42
    outer = Image.new("L", (w, h))
    ImageDraw.Draw(outer).rounded_rectangle((0, 0, w - 1, h - 1), radius=19, fill=255)
    shadow = Image.new("L", (w + 80, h + 80))
    shadow.paste(outer, (40, 40))
    shadow = shadow.filter(ImageFilter.GaussianBlur(12))
    image.paste(
        (7, 13, 16),
        (x - 40, y - 31, x + w + 40, y + h + 49),
        shadow.point(lambda v: v * amount * 0.52),
    )
    inset = detail.resize((w, h), Image.Resampling.LANCZOS)
    ImageDraw.Draw(inset).rounded_rectangle(
        (0, 0, w - 1, h - 1), radius=19, outline="#deece9", width=2
    )
    image.paste(inset, (x, y), outer.point(lambda v: v * amount))


def composite(folder, i):
    def view(c):
        frame = min(LAST, max(STILL, i))
        with Image.open(folder / f"{c}-{frame:04}.png") as im:
            return im.convert("RGB")

    if i < REPLAY:
        wide = view(0)
        if RING <= i < RING_END:
            a = ease((i - RING) / 30) * ease((RING_END - i) / 24)
            corner(wide, view(4), a, 584)
        elif INSET <= i < HAND_END:
            a = ease((i - INSET) / 24) * ease((HAND_END - i) / 24)
            corner(wide, view(1), a, 560)
        return wide

    # Cut after the wheel has stopped. Both halves start before the squeeze.
    # A small matched zoom finishes while the brake is still open.
    amount = ease((i - REPLAY) / (SPLIT - REPLAY))
    split = Image.new("RGB", SIZE)
    for side in range(2):
        im = view(2 + side)
        dx, dy = 48 * amount, 54 * amount
        box = (dx, dy, im.width - dx, im.height - dy)
        half = im.resize((960, 1080), Image.Resampling.LANCZOS, box=box)
        split.paste(half, (960 * side, 0))
    split.paste((19, 31, 34), (958, 0, 962, 1080))
    return split


def encode(root):
    folder = root / "passes"
    site = root / "web"
    site.mkdir(exist_ok=True)
    clip = site / "ride.mp4"
    args = [
        ff.get_ffmpeg_exe(),
        "-hide_banner",
        "-loglevel",
        "error",
        "-y",
        "-f",
        "rawvideo",
        "-pix_fmt",
        "rgb24",
        "-s",
        "1920x1080",
        "-framerate",
        str(FPS),
        "-i",
        "-",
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
        "12",
        "-crf",
        "15",
        "-force_key_frames",
        f"{RING / FPS},{INSET / FPS},{REPLAY / FPS}",
        "-movflags",
        "+faststart",
        str(clip),
    ]
    with subprocess.Popen(args, stdin=subprocess.PIPE) as proc:
        for i in range(LENGTH):
            image = composite(folder, i)
            if i == RING + 75:
                image.save(site / "cover.jpg", quality=94)
            proc.stdin.write(image.tobytes())
        proc.stdin.close()
        if proc.wait():
            raise subprocess.CalledProcessError(proc.returncode, args)
    assert ff.count_frames_and_secs(str(clip)) == (LENGTH, LENGTH / FPS)
    publish_page(root)


def publish_page(root):
    site = root / "web"
    data = np.loadtxt(root / "ride.csv", delimiter=",", skiprows=1)
    times = np.array([sample(i) for i in range(LENGTH)])
    assert times.min() >= 0 and times.max() < len(data)
    assert np.array_equal(np.flatnonzero(np.diff(times) < 0), [REPLAY - 1])
    traces = np.stack(
        [np.interp(times, np.arange(len(data)), data[:, k]) for k in (1, 3, 5, 6)],
        axis=1,
    )
    template = Path(__file__).with_name("ride.html").read_text()
    for file in ("ride.mp4", "cover.jpg"):
        version = hashlib.sha256((site / file).read_bytes()).hexdigest()[:12]
        template = template.replace(
            '"' + file + '"', '"' + file + "?v=" + version + '"'
        )
    (site / "index.html").write_text(
        template.replace(
            "/*MEASUREMENTS*/",
            json.dumps(traces.round(4).tolist(), separators=(",", ":")),
        )
    )


if __name__ == "__main__":
    encode(Path(sys.argv[1]))
