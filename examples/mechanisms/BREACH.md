# Three cuts through an erodible dam

A bucket removes sand in three passes. It slews over the back wall and dumps into a receiving bay after each pass. The third cut reaches into the reservoir. Gravity drives the flow down a lined chute into a stilling basin with seven baffle blocks and an end sill.

The simulation starts with 2.5 seconds of settling and records the next 12 seconds. The cache records 40 frames per second. The film plays at 30 frames per second with eight extra opening frames and 21 extra closing frames. It changes camera once at 12.0 seconds in the movie. Chapters start at 0, 4.60, 8.93 and 12.00 seconds.

## Dynamics

The NeDO driver advances 168,272 coarse aggregate particles and 41,637 water particles at 960 Hz. Each step uses eight NeDODeformable iterations in FP32. Custom Warp kernels evaluate forces. The floor, wing walls, collection bay, baffles and sill apply compliant contact and friction through the external force input. The fixed surfaces use a one-step response of a linear spring and damper. The bucket contact, gravitational load and particle interactions enter each learned iteration. A spatial hash indexes the particles at the start of each substep. The density and forces use the current iterate. The search includes 5 mm of padding. The kernels evaluate only neighbours within the support radius.

The weakly compressible SPH water uses 21.6 mm spacing, a poly6 density estimate and a spiky pressure gradient. The pressure term is compressive. A repulsive correction below 73% of the initial spacing discourages particle pairing. The water has no explicit cohesive force. The velocity damping coefficient is 0.85. The interphase drag factor is 13. The exchange term uses twice the reduced mass. These values belong to the demo force law and have no direct interpretation as measured viscosity or surface tension.

The 12 mm aggregates have a material density of 2,520 kg per cubic metre. They use a compliant normal force. The stiffness and damping coefficients per unit mass are 410,000 per second squared and 295 per second. Water and aggregates exchange normal forces and relative drag with opposite signs. The grain friction coefficient remains constant at 0.78. Water can change contact loads. The model omits spin, fine sediment, pore pressure evolution and continuum soil plasticity. No soil parameters were calibrated against a physical test.

### Settling and compaction

The bucket stays clear for 2,400 steps. Gravity, grain contact, bed contact and water forces act throughout. The solver continues into frame zero with the same positions, velocities and contact histories. The cache stores the crest elevation and the 95th percentile of grain speed every quarter second during settling. The audit checks the first 0.2 recorded seconds for bucket load, crest variation and motion of individual grains.

Each contacting grain pair stores an indentation in addition to its tangential displacement. Above 0.8 mm overlap the pair retains 55% of the excess, capped at 1.2 mm. The largest retained value during contact reduces the overlap available for elastic recovery. A pair with no remaining elastic overlap exerts no force. The normal force cannot pull grains together. The retained indentation clears at geometric separation. This represents loss of recoverable energy within one contact. It does not change grain geometry. The moving bucket has a separate contact law with stiffness 320,000 per second squared and damping 510 per second per unit mass. The stroke slows the downward approach and starts scooping earlier.

### Friction

The grain pairs and the bed carry tangential spring displacement. Each step projects the previous displacement onto the new tangent plane, adds the tangential motion and limits both the elastic force and the total tangential force to the Coulomb bound. Separation clears the spring. The bed coefficient is 0.83. Tangential stiffness per unit mass is 88,000 per second squared and damping per unit mass is 97 per second. The side walls, blocks and bucket use velocity-dependent friction.

Each grain matches neighbours by particle ID. Two alternating buffers preserve contact state through the captured two-step CUDA graph. The history advances once per physical substep. Each learned iteration uses the same history to evaluate the trial force. Normal and tangential force contributions use equal and opposite pair orientations. The neighbour list is built at the start of each substep, so sufficiently fast new contacts may be missed within one step. The run aborts on neighbour list overflow. No position snapping, velocity clamping or sleep threshold holds deposited grains in place.

The excavator is a moving boundary. The pin, pitch and slew angle follow a prescribed stroke. The boom and dipper use inverse kinematics. The solver receives the bucket profile and two cheeks. It omits the decorative teeth. The reaction cannot change the commanded stroke. The actuators, crawler, cab, intake hoists, gauges, ladder and rails are visual. The front wall is cut away to show the section. The water surface is a per-frame isosurface. The bucket cheeks limit smoothing. The wet colour is for rendering only.

## Comparisons

The four main runs use the same initial grain IDs and packing. They settle independently before recording. Water loading and floating-point differences can change individual grain positions. The dry run uses the same strokes without water. In the idle run the bucket stays at its starting point. The two-cut control holds it above the dam after 6.5 seconds. The water comparison counts particles currently in the channel beyond x = 0.72 m. An isolated splash can cross this section ahead of the main flow.

The sand comparison counts particles beyond x = 1 m. The matched subset uses the same IDs in both excavation runs. Each selected grain has no direct bucket contact at any evaluated iteration in either run. At 6.5 seconds each is below z = 0.36 m and upstream of x = 0.72 m in both runs. Selection is independent of the final count. The comparison includes indirect motion via other grains.

The previous 12 mm release supplies the reference measurements in `breach_unsettled.json`. The opening trace is the change in maximum grain elevation relative to frame zero. The flank test selects grains at the start of each stroke with |x| < 0.40 m, 0.30 m < |y| < 0.39 m and z > 0.08 m. It tracks the median vertical displacement relative to first sampled bucket load until the bucket pin reaches its lowest sampled position. Recovery is the largest increase from any preceding minimum of that median in this interval. The test includes changes to both the stroke and contact response. It excludes the opening transient. It measures bulk motion, including grain rearrangement.

The separate impact test runs pairs at five relative speeds with eight arrival phases per speed. It reports the ratio of outgoing to incoming relative speed after separation. The test isolates changes in grain contact from the stroke and initial packing. The contact unit test also checks loading, unloading, separation and recontact.

In the two historical short controls, both dams use the same initial positions, 18 mm diameter, material density of 2,190 kg per cubic metre and the original stiffness and damping. Both start immediately without settling or retained indentation. Both disable the former density-dependent reduction in grain friction. The sliding control regularizes friction with speed. The history control stores displacement for grain pairs and the bed. The audit compares the median grain displacement between 2 and 3 seconds. This is a numerical test of creep under load. It cannot determine the physical friction coefficient of a real soil.

The page also compares two complete releases. The old 18 mm idle trace in `breach_reference.csv` comes from the previously published flume. The second column is the median of the Euclidean displacements of all grain centres in millimetres. Each frame compares with the frame one second earlier, or with the initial state for the first second. Grain size, density, contact parameters and settling time differ between these releases. The paired short runs isolate the change in friction law.

The audit checks positions at 40 Hz. It measures the smallest signed clearance of particle centres from the flume limits along the coordinate axes. Small contact overlaps remain possible between and at samples. The reported difference in X force sums measures sampled water and grain exchange, excluding bucket and wall loads.

## Reproduction

The bundled maximal solver snapshot uses newton-neural 628adea3585b6a79cb996a17eeebf5b3572d4ab7. Use Python 3.12 with Newton 1.8.0, Warp 1.19.0, CUDA PyTorch, Triton, NumPy, SciPy, scikit-image, Pillow and imageio-ffmpeg. Rendering used Blender 4.4.3 Cycles with OptiX on an L40. The timing and web comparison assume the default 12 s runs. GPU results may vary.

```sh
export PYTHONPATH="$PWD/maximal"
export OUT="$PWD/run"
mkdir -p "$OUT"
for mode in wet dry idle two
do
    python breach.py "$OUT/$mode.npz" "$mode"
done
for law in history sliding
do
    SEC=3 SAND_CONTROL="$law" python breach.py "$OUT/$law.npz" idle
done
python breach_contact_test.py
python breach_impact.py "$OUT/impact.json"
python breach_check.py "$OUT"
python breach_surface.py "$OUT/wet.npz"
blender -b --factory-startup --python-exit-code 1 -P breach_render.py
python breach_film.py "$OUT"
```

The source archive includes summary data. Run all six simulations to regenerate the particle caches. The frame renderer reuses PNGs in OUT/frames. Use an empty frame directory after changing the scene.

To include the optional slow comparison on the page, run `python breach_compare.py "$PRIOR_RUN" "$OUT" "$FONT"` before encoding the film. Supply the previous 12 mm run with its original frames and the path to a TrueType font. Both wide camera views use the same crop and the same 64 frame indices.
