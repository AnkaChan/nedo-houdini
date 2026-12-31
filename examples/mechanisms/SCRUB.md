# Onyx bathroom cleaning

The seven-second film uses 420 exposures at 60 fps. All views share one simulation. The cache includes one extra endpoint at 7 seconds. Frame numbers in the player and measurements start at zero. The first close view starts at 76, the grip view at 178, the second brush view at 258 and the final wide view at 365.

## Blender assets

In Blender 4.4, append the collection `Long cuff | utility gloves` from Marigold.blend or use either marked object in the Asset Browser. The left glove is relaxed. The right glove wraps around a 24 mm handle. Each glove uses one connected mesh, with a single boundary around the rolled cuff. Keep the Mould attribute for the material coordinates. The vertex groups identify the palm, five fingers, gauntlet and lip. The modifiers smooth the surface and add a 0.65 mm lining. The dimensions are in meters. The gloves are posed meshes without a skeleton.

Append `Onyx | Kneeling service humanoid` from Onyx.blend to get the kneeling robot. Transform keys drive the body. Shape keys store both glove surfaces for frames 1 through 420. The brush and bathroom are in the film scene only. Onyx is an original design inspired by the bathroom reference. It uses no Tesla CAD or controller.

## Coupling

The demo uses maximal NeDO with custom Warp forces, 36 iterations per 1/600 s step and a 0.5 s settling period. The arm follows a prescribed wrist path with inverse kinematics. The fingers start closed. Each right glove vertex has an associated moving tangent plane that approximates the inner hand. The planes include up to 2.6 mm of inward grip preload. Contact pressure is unilateral. Tangential springs and damping have a friction limit. This approximation gives the inner surface a preferred registration with the hand. It does not solve independent finger motion or simulate putting on the glove.

All 3,417 right glove nodes move in the solver. Springs resist stretch, shear and bending. The same vertices form the visible subdivision cage and make contact with the handle. Each node has 0.135 g of effective mass. These values are for numerical behavior and have no calibration against a specific latex product. The glove has no self-contact force or collision model for the rest of the robot. The left glove follows the resting pose and forearm.

The free handle receives normal and friction forces and their moments. A tangential displacement history and a Coulomb limit model sliding. The handle contact uses a 1.88 mm node envelope and a tangential stiffness of 470 N/m. This keeps the visible subdivision surface clear of the shaft under the new load distribution. The friction coefficient is 0.86. No position constraint connects the handle to the wrist. The zero-friction control disables only glove-to-handle friction. Both runs compare the same point on the handle to the commanded grip center 0.15 s after initialization.

Each of 120 brush bundles has seven nodes. Two root nodes transfer loads to the core through springs. Stretch springs and discrete curvature forces act along the bundle. Nine rendered fibers share each simulated centerline. The 4,864 SPH particles use a poly6 density estimate and a spiky pressure gradient. Water and brush nodes exchange drag and repulsion. Water can push the core. The basin uses a fixed elliptical cone with a flat bottom and rim. The model omits bundle self-contact, full shaft immersion forces, drainage, cleaning chemistry and dirt removal.

## Checks

The wall trace sums contact magnitudes. Bow is the largest perpendicular distance from a node to the line through its own root and tip. The maximum spans all bundles. The player follows the same bundle throughout the movie in a plane fixed to the brush. The dashed line shows its straight rest shape. The projection preserves scale and can hide motion outside that plane.

The thumb check compares the length of the curve through the centers of its 22 rings in both base poses and all simulated samples. It also checks that the tip stays on the palm side in the wrist frame. The thumb load sums the normal force magnitudes at thumb nodes that touch the handle. The three inspection views reuse the solved mesh and handle pose at frame 205 in a studio setting.

The glove check tests nonadjacent cage triangles at 421 samples and measures subdivision vertex distance to the shaft. It omits inner lining thickness. The lid check measures separating planes between the raised seat, lid and tank. Particle margins refer to center positions. These checks cover sampled states and do not guarantee continuous collision avoidance.

## Reproduce

Use the mechanisms CUDA environment with maximal NeDO, Newton, Warp, NumPy, SciPy, scikit-image and imageio-ffmpeg. Use Blender 4.4 with Cycles. The supplied run folder includes both trajectories and glove topology. Skip the first two Python calls to replay those caches. Use an empty run folder for a new simulation.

```bash
export RUN="$PWD/run"
mkdir -p "$RUN"
python scrub.py "$RUN/sim.npz"
MU=0 SCRUB_WARM=.15 SECONDS_SIM=0 python scrub.py "$RUN/free.npz"
python scrub_film.py "$RUN"
python scrub_surface.py "$RUN"
blender -t 6 -b --factory-startup --python-exit-code 1 -P scrub_check.py
CHECK_LID=1 blender -b --factory-startup --python-exit-code 1 -P scrub_render.py
WIDTH=1920 SPP=24 blender -t 8 -b --factory-startup --python-exit-code 1 -P scrub_render.py
INSPECT_FRAME=205 WIDTH=1280 SPP=32 blender -b --factory-startup --python-exit-code 1 -P scrub_asset.py
python scrub_film.py "$RUN" --film
blender -b --factory-startup --python-exit-code 1 -P scrub_asset.py
MODEL="$RUN/Onyx.blend" WIDTH=1920 blender -b --factory-startup --python-exit-code 1 -P scrub_render.py
```

Set PROOF=0,93,205,320 for stills. To distribute work across GPUs, set WORKERS to the process count. Set WORKER to a unique zero-based index and CUDA_VISIBLE_DEVICES to the assigned GPU. Encode once after all processes exit. Open NeDO-Scrub.html locally to inspect the recorded motion.
