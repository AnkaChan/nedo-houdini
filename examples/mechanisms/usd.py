"""Export a material-bearing Y-up scene for Solaris and check the animated channels."""

import os
from pathlib import Path

import bpy
from pxr import Usd, UsdGeom, UsdShade

name = Path(bpy.data.filepath).stem
path = str(Path(os.environ["OUT"]) / (name + ".usdc"))
scene = bpy.context.scene
scene.frame_set(1)
bpy.ops.wm.usd_export(
    filepath=path,
    export_animation=True,
    export_shapekeys=False,
    export_subdivision="TESSELLATE",
    convert_orientation=True,
    export_global_up_selection="Y",
    export_global_forward_selection="NEGATIVE_Z",
    export_materials=True,
    generate_preview_surface=True,
    export_lights=True,
    export_cameras=True,
    convert_world_material=False,
    root_prim_path="/NeDO",
)
stage = Usd.Stage.Open(path)
stage.SetFramesPerSecond(scene.render.fps)
stage.GetRootLayer().Save()
assert stage.GetFramesPerSecond() == 60
assert stage.GetEndTimeCode() == scene.frame_end
assert stage.GetTimeCodesPerSecond() == 60
assert UsdGeom.GetStageUpAxis(stage) == "Y"
materials = sum(p.IsA(UsdShade.Material) for p in stage.Traverse())
animated = [
    p
    for p in stage.Traverse()
    if p.IsA(UsdGeom.Xform) and UsdGeom.Xformable(p).TransformMightBeTimeVarying()
]
deformed = [
    str(p.GetPath())
    for p in stage.Traverse()
    if p.IsA(UsdGeom.Mesh) and UsdGeom.Mesh(p).GetPointsAttr().GetNumTimeSamples() > 1
]
print(name, len(animated), "animated transforms", materials, "materials", deformed[:4])
assert materials >= 10
assert len(animated) >= (100 if name == "bike" else 6)
if name == "brake":
    assert len(animated) >= 109 and len(deformed) >= 4
if name == "music":
    assert len(deformed) >= 3 and len(animated) >= 8
if name == "rack":
    assert len(deformed) >= 2
