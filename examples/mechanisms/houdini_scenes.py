"""Run with hython to create portable .hip playback files next to the caches."""

import sys
from pathlib import Path

import hou


def make(root, name, frames):
    target = root / (name + "_playback.hip")
    if target.exists():
        raise FileExistsError(target)
    for ext in (".usdc", ".abc"):
        if not (root / (name + ext)).is_file():
            raise FileNotFoundError(name + ext)
    hou.hipFile.clear(suppress_save_prompt=True)
    hou.setFps(60)
    hou.playbar.setFrameRange(1, frames)
    hou.playbar.setPlaybackRange(1, frames)
    hou.setFrame(1)
    # $HIP is relative to the project when opened. Set its location before cooking.
    hou.hipFile.setName(target.as_posix())
    geometry = hou.node("/obj").createNode("geo", name)
    abc = geometry.createNode("alembic", "NeDO_geometry")
    abc.parm("fileName").set("$HIP/" + name + ".abc")
    abc.parm("fps").set(60)
    abc.parm("frame").setExpression("$FF", hou.exprLanguage.Hscript)
    out = geometry.createNode("null", "OUT")
    out.setInput(0, abc)
    out.setRenderFlag(True)
    out.setDisplayFlag(True)
    geometry.layoutChildren()
    layer = hou.node("/stage").createNode("sublayer", name + "_studio")
    layer.parm("filepath1").set("$HIP/" + name + ".usdc")
    layer.setDisplayFlag(True)
    for node in [abc, layer]:
        node.cook(force=True)
        if node.errors():
            raise RuntimeError(node.errors())
    hou.hipFile.save(file_name=target.as_posix())


if __name__ == "__main__":
    folder = Path(sys.argv[1]).resolve()
    if len(sys.argv) > 2 and sys.argv[2] == "brake":
        make(folder, "brake", 241)
        sys.exit(0)
    if len(sys.argv) > 2 and sys.argv[2] == "music":
        make(folder, "music", 400)
        sys.exit(0)
    for demo, end in [("bike", 241), ("rack", 121)]:
        make(folder, demo, end)
