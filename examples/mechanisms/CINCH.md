# NeDO cloth drawtape

A fixed camera records two paper drops followed by a two-handed pull. The bag rests on a rounded bin after one second of settling. Each hand squeezes a hanging loop between its fingers. The hands lift the hem clear of the bin, move inward and then pull slightly apart. They keep holding the tape. There is no latch or knot.

## Mechanics

NeDO advances two maximal-coordinate rigid bodies and 4,528 particle positions at 2,880 Hz with nine iterations per step. Custom Warp kernels supply the elastic, contact and friction forces during each solve.

- The liner has 3,652 particles. The cover adds three rows of 80 particles. Two gaps in the lower seam let the drawtape out. The prestrained cuff slides over the bin rim.
- One closed strip of cloth runs through both channels. The 8.5 mm wide rest mesh has 212 stations, three independent particles per station and 848 triangles. The construction path is used only for initialization. Lengthwise and crosswise springs carry tension. Both diagonals of each cell resist shear. Second differences penalize bending in both material directions. A second-neighbor spring resists complete collapse across the width. NeDO integrates all 636 particles with their own inertia. There is no supporting rod or prescribed tape orientation.
- A single spatial hash indexes all triangle centers and the midpoints of the film edges. The film uses vertex-triangle and interior edge-edge contacts, including the bottom and sleeve. Each step fixes the closest material coordinates and separating normal during the NeDO iterations. Contact stiffness increases when the gap drops below 1.8 mm. Short folds have additional bending resistance. Gravity and viscous drag remain active through the hold.
- Tape particles and the midpoints of their longitudinal edges interact with the closest points of nearby triangles using penalty contact and regularized Coulomb friction. Barycentric weights distribute each opposite force to the three vertices. For tape self-contact each vertex searches the nearest nonlocal triangle, excluding adjacent material rows. All three rows of tape particles participate in finger, bin, sleeve and self-contact. There are no attachments to the hands or fixed correspondences along the sleeve.
- The fingers cup two 19 g rigid paper balls with 45 mm collision radii. Hand paths are prescribed. The rendered arms use inverse kinematics.
- Each distal finger has a rounded box for tape contact. The tape vertices and seven barycentric samples per triangle carry independent tangential displacement histories. The Coulomb limit bounds the force at each contact. Contact loss clears the history. Sample forces return to the three vertices by the same barycentric weights. The simulation runs to the end of the hold with no postprocessing of the positions.
- Blender uses the simulated vertices and triangles directly. A 0.32 mm solidify modifier gives the cut edges visible thickness. The web inspector uses the same topology with coordinates rounded to 0.1 mm. Its gold dots identify material samples.

## Checks and limits

The control repeats the hand paths with only finger-to-tape friction set to zero. The film script checks paper entry, sustained grip, slip in the control and contraction of the opening. It checks all three longitudinal paths for winding through 74 closed sections at every recorded frame. The four segment indices at the sleeve exits refer to the middle row.

The audit checks both directions of edge versus triangle intersection between tape and film and within each mesh. Self checks skip triangles with shared vertices. Separating axes bound clearance between the rounded fingertips and the tape and film surfaces. The encoder requires more than half the rendered tape thickness in tip clearance. The audit measures rim center travel per axis and point motion over the last 20 frame intervals. Blender also checks the evaluated tape against the liner and both meshes against the 32 finger parts after bevel and thickness modifiers. The regression tests include a comparison of CUDA graph replay and direct execution after moving a mesh into and out of contact.

The graph shows the area of the horizontal convex hull of the 80 inner hem nodes. It includes gaps between folds. It does not measure a sealed area. Contact is sampled and compliant. The 40 Hz surface checks do not exclude thickness overlap, coplanar contact or between-frame crossings. The model omits full robot dynamics, direct finger-to-film and paper-to-tape contact. Effective masses, stiffnesses, friction and contact thicknesses have not been calibrated to a specific product.

## Reproduce

Use the maximal NeDO package from newton-neural 628adea3585b6a79cb996a17eeebf5b3572d4ab7. The local archive includes this package under maximal. The runs used Python 3.12, Newton 1.8.0, Warp 1.19.0, CUDA PyTorch, Triton, NumPy, SciPy, Pillow, imageio-ffmpeg and Blender 4.4.3 Cycles with OptiX. Start in this directory with a fresh output directory. Parallel GPU reductions can change trajectories.

```sh
export OUT="$PWD/cinch-output"
mkdir -p "$OUT/main" "$OUT/free"
PYTHONPATH="$PWD/maximal:$PYTHONPATH" python cinch_tests.py
PYTHONPATH="$PWD/maximal:$PYTHONPATH" python cinch.py "$OUT/main"
PYTHONPATH="$PWD/maximal:$PYTHONPATH" TAPE_MU=0 python cinch.py "$OUT/free"
RUN="$OUT/main" AUDIT=1 blender -b --factory-startup --python-exit-code 1 -P cinch_render.py
RUN="$OUT/main" WIDTH=1600 SPP=32 blender -b --factory-startup --python-exit-code 1 -P cinch_render.py
mkdir -p "$OUT/close"
cp "$OUT/main/sim.npz" "$OUT/close/"
RUN="$OUT/close" DETAIL=1 PROOF=0 WIDTH=1280 SPP=56 blender -b --factory-startup --python-exit-code 1 -P cinch_render.py
python cinch_film.py "$OUT"
```

The archive includes the exact main and frictionless simulation caches under results. To reproduce the recorded motion, copy both sim.npz files into their respective output subdirectories and start with the Blender commands.

Open web/index.html in the output directory. The film script checks both simulation caches, writes audit.json and encodes the 305 samples at 40 fps. The renderer skips existing frames. Use a new directory when changing simulation or render settings.

## Time step comparison

The published film uses 2,880 steps per second. The table shows one run at each rate with nine NeDO iterations per step, the same material parameters and the same hand paths. The span is the largest peak-to-peak displacement of the rim center along any coordinate axis over the last half second. The last column reports the Blender mesh check at the sampled frames.

| Steps/s | Samples/s | Rim span (mm) | Final hull (cm²) | Mesh check |
| ---: | ---: | ---: | ---: | --- |
| 300 | 30 | 0.870 | 147.1 | Pass |
| 600 | 30 | 0.483 | 138.5 | Pass |
| 1,200 | 40 | 0.240 | 138.8 | Tape intersected a finger mesh at frame 188 |
| 1,440 | 40 | 0.304 | 134.9 | Pass |
| 2,880 | 40 | 0.126 | 143.7 | Pass |

The captured graph advances two steps per launch. Use an even number of steps per sample. For the 300 Hz simulation, set the sampling rate to 30 Hz as in this test. Setting RATE alone would truncate the number of steps per sample. The film and web player expect the original 40 Hz cache.

```sh
mkdir -p "$OUT/rate300"
PYTHONPATH="$PWD/maximal:$PYTHONPATH" RATE=300 python -c 'import cinch, sys; cinch.FPS = 30; cinch.run(cinch.Path(sys.argv[1]))' "$OUT/rate300"
```
