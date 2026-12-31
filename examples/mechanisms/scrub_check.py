"""Run in Blender. Inspect the glove surface, topology, handle clearance."""

import json
import os
import sys
from pathlib import Path

import bpy
import numpy as np
from mathutils import Quaternion
from mathutils.bvhtree import BVHTree

sys.path.insert(0, str(Path(__file__).parent))
from scrub_latex import deform, materials, shell_mesh

root = Path(os.environ["RUN"])
d = np.load(root / "sim.npz")
data = dict(np.load(root / "glove.npz"))
faces = d["skin_tri"].tolist()
idx = [set(f) for f in faces]
skin = d["pos"][:, int(d["n"]) : int(d["first"])]
ob = shell_mesh(data, materials())
ob.modifiers["Latex and flock"].show_viewport = False


def crossings(p):
    tree = BVHTree.FromPolygons(p.tolist(), faces, all_triangles=True)
    return sum(i < j and idx[i].isdisjoint(idx[j]) for i, j in tree.overlap(tree))


for pose in ["closed", "open"]:
    assert crossings(data[pose]) == 0
edges = np.sort(
    np.vstack([np.array(faces)[:, [j, (j + 1) % 3]] for j in range(3)]), axis=1
)
unique, counts = np.unique(edges, axis=0, return_counts=True)
assert (
    len(idx) + len(skin[0]) - len(unique) == 1
    and (counts == 1).sum() == 40
    and max(counts) == 2
)
assert set(np.unique(unique[counts == 1])) == set(range(40))
gap = 1.0
for i, p in enumerate(skin):
    assert not crossings(p), i
    deform(ob, p)
    ev = ob.evaluated_get(bpy.context.evaluated_depsgraph_get())
    v = np.empty(3 * len(ev.data.vertices), "f")
    ev.data.vertices.foreach_get("co", v)
    q = d["body"][i]
    local = (v.reshape(-1, 3) - q[:3]) @ np.array(
        Quaternion(np.roll(q[3:], 1)).to_matrix()
    )
    gap = min(gap, np.linalg.norm(local[:, :2], axis=1).min() - 0.012)
assert gap > 0, gap
report = {
    "samples": len(skin),
    "skin_triangle_crossings": 0,
    "open_boundary_edges": 40,
    "subdivision_vertex_clearance_mm": 1000 * gap,
}
print(report)
(root / "skin_check.json").write_text(json.dumps(report, indent=2))
