"""Edit the wide and cutaway views and plot the simulation readings."""

import subprocess
import sys
from pathlib import Path

import imageio_ffmpeg as ff
import numpy as np
from PIL import Image, ImageDraw, ImageFont, ImageOps


def still(root, cam, i):
    with Image.open(root / "final" / f"brake-{cam}-{i:03}.png") as f:
        return f.convert("RGB")


def font(size, bold=False):
    return ImageFont.truetype(
        "/usr/share/fonts/truetype/dejavu/DejaVuSans"
        + ("-Bold" if bold else "")
        + ".ttf",
        size,
    )


def panel(root, data, i):
    bg = "#10292c"
    a = Image.new("RGB", (1600, 900), bg)
    a.paste(ImageOps.fit(still(root, 1, i), (886, 768), centering=(0.61, 0.5)), (0, 0))
    a.paste(ImageOps.fit(still(root, 2, i), (708, 381)), (892, 0))
    section = ImageOps.fit(still(root, 4, i), (708, 381))
    # Hatch the unlit face of the foreground cut. Leave pad outlines intact.
    pixels = np.array(section)
    y, x = np.indices(pixels.shape[:2])
    mask = (pixels.max(axis=2) < 5) & (abs(x - 354) < 91)
    pixels[mask] = [46, 60, 65]
    pixels[mask & ((x + y) % 11 < 2)] = [83, 104, 108]
    a.paste(Image.fromarray(pixels), (892, 387))
    draw = ImageDraw.Draw(a)
    for x, y, label in [
        (24, 24, "HANDLEBAR LEVER"),
        (916, 24, "REAR CALIPER"),
        (916, 411, "RIM SECTION"),
    ]:
        size = draw.textlength(label, font=font(17, True))
        draw.rounded_rectangle((x, y, x + size + 26, y + 36), radius=5, fill=bg)
        draw.text(
            (x + 13, y + 18), label, font=font(17, True), anchor="lm", fill="white"
        )
    draw.rounded_rectangle((20, 713, 367, 751), radius=5, fill="#f8f6ef")
    draw.text(
        (30, 732),
        "0.5×   /   SYNCHRONIZED REPLAY",
        fill=bg,
        font=font(18, True),
        anchor="lm",
    )
    j = i - 1
    readouts = [
        ("LEVER ANGLE", abs(data[j, 1]), "°", 20),
        ("CABLE TRAVEL", abs(data[j, 2]), " mm", 9),
        ("PAD FORCE  /  PAIR", data[j, 4] + data[j, 5], " N", 12),
        ("WHEEL SPEED", abs(data[j, 7]), " rpm", 140),
    ]
    for k, (label, value, unit, scale) in enumerate(readouts):
        x = 400 * k + 32
        draw.text((x, 786), label, font=font(17, True), fill="#aad2cc")
        draw.text((x, 810), f"{value:.1f}" + unit, font=font(36, True), fill="#fdf7ed")
        draw.rounded_rectangle((x, 872, x + 331, 879), 3, fill="#315053")
        w = round(331 * min(1, value / scale))
        if w:
            draw.rounded_rectangle((x, 872, x + w, 879), 3, fill="#faa552")
    return a


def encode(root):
    data = np.loadtxt(root / "brake.csv", delimiter=",", skiprows=1)
    args = [
        ff.get_ffmpeg_exe(),
        "-y",
        "-loglevel",
        "error",
        "-f",
        "rawvideo",
        "-pix_fmt",
        "rgb24",
        "-s",
        "1600x900",
        "-framerate",
        "30",
        "-i",
        "-",
        "-vf",
        "scale=out_color_matrix=bt709:out_range=tv,format=yuv420p",
        "-colorspace",
        "bt709",
        "-color_trc",
        "bt709",
        "-color_primaries",
        "bt709",
        "-c:v",
        "libx264",
        "-preset",
        "fast",
        "-threads",
        "8",
        "-crf",
        "15",
        "-movflags",
        "+faststart",
    ]
    for name in ["Bike-brake", "Bike-wide"]:
        path = root / (name + ".mp4")
        with subprocess.Popen(args + [str(path)], stdin=subprocess.PIPE) as pipe:
            count = 0
            for i in range(1, 241, 2):
                pipe.stdin.write(still(root, 0, i).tobytes())
                count += 1
            if name == "Bike-brake":
                for i in range(79, 151, 2):
                    pipe.stdin.write(still(root, 3, i).tobytes() * 2)
                    count += 2
                for i in range(79, 223, 2):
                    image = panel(root, data, i)
                    if i == 117:
                        image.save(root / "Brake-detail.png")
                    pipe.stdin.write(image.tobytes() * 2)
                    count += 2
            pipe.stdin.close()
            if pipe.wait():
                raise ValueError(name)
        assert ff.count_frames_and_secs(str(path))[0] == count
        print(name, count)


if __name__ == "__main__":
    encode(Path(sys.argv[1]))
