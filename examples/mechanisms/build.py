"""Generate editable Blender scenes and portable animated Alembic files."""

import os
import sys
from pathlib import Path

import bpy
import numpy as np

sys.path.insert(0, str(Path(__file__).parent))
root = Path(os.environ["OUT"]).resolve()
name = os.environ["DEMO"]
if name == "bike":
    from track import build
elif name == "ride":
    from cyclist import build
elif name == "brake":
    from caliper import build
elif name == "espresso":
    from caffettiera import build
elif name == "music":
    from recital import build
else:
    from automaton import build
end, cams = build(np.load(root / (name + ".npz")))
sc = bpy.context.scene
if name == "espresso":
    sc.render.fps = 30
sc.frame_start = 1
sc.frame_end = end
sc.camera = cams[0]
sc.frame_set(1)
if name == "music" and (root / "Recital.wav").is_file():
    seq = sc.sequence_editor_create()
    seq.strips.new_sound("Cylinder", str(root / "Recital.wav"), channel=1, frame_start=1)
    bpy.ops.file.pack_all()
# Consolidate static pieces per moving assembly. Preserve the reusable link meshes.
bpy.ops.object.select_all(action="DESELECT")
groups = {}
for ob in list(sc.objects):
    if (
        ob.type in ("MESH", "FONT")
        and not ob.animation_data
        and not getattr(ob.data, "shape_keys", None)
        and ob.data.materials[0].name != "Warm plaster"
    ):
        groups.setdefault(ob.parent, []).append(ob)
for root_ob, parts in groups.items():
    bpy.ops.object.select_all(action="DESELECT")
    for part in parts:
        part.select_set(True)
    bpy.context.view_layer.objects.active = parts[0]
    bpy.ops.object.convert(target="MESH")
    if len(parts) > 1:
        bpy.ops.object.join()
    bpy.context.object.name = (root_ob.name if root_ob else "Frame") + " assembly"
sc.render.resolution_x = 1440
sc.render.resolution_y = 810
sc.render.filepath = "//frames/" + name + "-"
for act in bpy.data.actions:
    for curve in act.fcurves:
        for pt in curve.keyframe_points:
            pt.interpolation = "LINEAR"
for area in bpy.context.screen.areas:
    if area.type == "VIEW_3D":
        area.spaces.active.region_3d.view_perspective = "CAMERA"
        area.spaces.active.overlay.show_overlays = False
        area.spaces.active.shading.color_type = "MATERIAL"
bpy.context.preferences.filepaths.save_version = 0
bpy.ops.object.select_all(action="DESELECT")
bpy.ops.wm.save_as_mainfile(filepath=str(root / (name + ".blend")), compress=True)
