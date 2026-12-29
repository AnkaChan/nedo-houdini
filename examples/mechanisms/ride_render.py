"""Render the trainer, right-hand inset and synchronized portrait cameras."""

import os
import sys
from pathlib import Path

import bpy

sc = bpy.context.scene
cams = sorted([obj for obj in sc.objects if obj.type == "CAMERA"], key=lambda x: x.name)
assert len(cams) == 5
# Give the ring its own cutaway. The foreground leg still casts shadows and
# remains fully visible in the main view. Only camera rays change.
foreground = [
    sc.objects[name + " assembly"] for name in ("Clip-in shoe", "Shank", "Thigh")
]
prefs = bpy.context.preferences.addons["cycles"].preferences
prefs.compute_device_type = "OPTIX"
devices = prefs.get_devices_for_type("OPTIX")
for d in devices:
    d.use = d.type == "OPTIX"
if any(d.use for d in devices):
    sc.cycles.device = "GPU"
    sc.cycles.denoiser = "OPTIX"


sys.path.insert(0, str(Path(__file__).parent))
from ride_timing import LAST, STILL, cameras, sample

folder = Path(os.environ["OUT"]) / "passes"
folder.mkdir(exist_ok=True)
sc.render.image_settings.compression = 10
sizes = [(1920, 1080), (800, 450), (1056, 1188), (1056, 1188), (768, 768)]
frames = list(range(STILL, LAST + 1))  # Reuse the first and last poses for holds.
if os.getenv("PROOF"):
    frames = [int(i) for i in os.environ["PROOF"].split(",")]
    folder = folder.parent / "proof"
    folder.mkdir(exist_ok=True)

# Set time only once per output frame. Every view is rendered from the same
# evaluated scene, one simulation step per frame.
for i in frames[int(os.getenv("WORKER", "0")) :: int(os.getenv("WORKERS", "1"))]:
    pending = []
    for cam in cameras(i):
        path = folder / f"{cam}-{i:04}.png"
        if not path.exists() or path.stat().st_size <= 10000:
            pending.append((cam, path))
    if not pending:
        continue
    t = sample(i) + 1
    assert 1 <= t <= sc.frame_end
    sc.frame_set(int(t), subframe=t - int(t))
    for cam, path in pending:
        for part in foreground:
            part.visible_camera = cam != 4
        sc.render.resolution_x, sc.render.resolution_y = sizes[cam]
        sc.cycles.samples = int(os.getenv("SPP", "32" if cam in (0, 1, 4) else "48"))
        sc.camera = cams[cam]
        sc.render.filepath = str(path)
        assert abs(sc.frame_current_final - t) < 0.0001
        print("EXPOSURE", i, cam, sc.frame_current_final, flush=True)
        bpy.ops.render.render(write_still=True)
