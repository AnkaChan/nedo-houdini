import os
from pathlib import Path

import bpy

sc = bpy.context.scene
prefs = bpy.context.preferences.addons["cycles"].preferences
prefs.compute_device_type = "OPTIX"
devices = prefs.get_devices_for_type("OPTIX")
for d in devices:
    d.use = d.type == "OPTIX"
sc.cycles.device = "GPU" if any(d.use for d in devices) else "CPU"
if sc.cycles.device == "GPU":
    sc.cycles.denoiser = "OPTIX"
sc.cycles.samples = int(os.getenv("SPP", "24"))
sc.render.resolution_x = int(os.getenv("WIDTH", "1280"))
sc.render.resolution_y = sc.render.resolution_x * 9 // 16
root = Path(os.environ["OUT"])
name = Path(bpy.data.filepath).stem
if os.getenv("EXPORT"):
    # Keep meshes and transforms. The floor is for Blender previews.
    for obj in sc.objects:
        obj.select_set(
            obj.type in ("MESH", "EMPTY", "FONT")
            and (obj.type != "MESH" or obj.data.materials[0].name != "Warm plaster")
        )
    bpy.ops.wm.alembic_export(
        filepath=str(root / (name + ".abc")),
        selected=True,
        face_sets=True,
        uvs=True,
        normals=True,
        flatten=False,
        as_background_job=False,
    )
else:
    cams = [sc.camera] + sorted(
        (c for c in sc.objects if c.type == "CAMERA" and c != sc.camera),
        key=lambda o: o.name,
    )
    frames = []
    for part in os.getenv("SHOTS", "0,1;1,81").split(";"):
        view, start, *stop = map(int, part.split(","))
        frames.extend(
            (view, i)
            for i in range(
                start, 1 + (stop[0] if stop else start), int(os.getenv("STRIDE", "1"))
            )
        )
    for view, i in frames[
        int(os.getenv("WORKER", "0")) :: int(os.getenv("WORKERS", "1"))
    ]:
        sc.frame_set(i)
        sc.camera = cams[view]
        sc.render.filepath = str(
            root / os.getenv("JOB", "proof") / f"{name}-{view}-{i:03}.png"
        )
        bpy.ops.render.render(write_still=True)
