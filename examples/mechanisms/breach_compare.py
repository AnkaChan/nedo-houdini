"""Optional first-stroke comparison from the two 40 Hz Cycles frame sequences."""

import subprocess
import sys
from pathlib import Path

import imageio_ffmpeg as ff


def compare(previous, current, font):
    # One sampled simulation frame per 0.1 s on screen. Repeat each sample
    # three times for playback at 30 fps. Both sides use the same camera crop.
    clip = current / "settling.mp4"
    labels = [("03   /   PREVIOUS", "ffc079"), ("04   /   SETTLED", "80dcd5")]
    filters = []
    cmd = [ff.get_ffmpeg_exe(), "-hide_banner", "-loglevel", "error", "-y"]
    for i, folder in enumerate([previous, current]):
        cmd.extend(["-framerate", "10", "-i", str(folder / "frames" / "%04d.png")])
        title, color = labels[i]
        filters.append(
            f"[{i}:v]trim=end_frame=64,crop=512:400:500:310,"
            "pad=516:448:2:46:color=0x10232a,"
            f"drawtext=fontfile={font}:text='{title}':fontsize=19:fontcolor=0x{color}:x=17:y=15[v{i}]"
        )
    filters.append(
        "[v0][v1]hstack=inputs=2,fps=30,scale=out_color_matrix=bt709:out_range=tv,format=yuv420p"
    )
    cmd.extend(
        [
            "-filter_complex",
            ";".join(filters),
            "-colorspace",
            "bt709",
            "-color_primaries",
            "bt709",
            "-color_trc",
            "bt709",
            "-c:v",
            "libx264",
            "-crf",
            "14",
            "-movflags",
            "+faststart",
            str(clip),
        ]
    )
    subprocess.run(cmd, check=True)
    assert ff.count_frames_and_secs(str(clip)) == (192, 6.4)


if __name__ == "__main__":
    compare(Path(sys.argv[1]), Path(sys.argv[2]), Path(sys.argv[3]))
