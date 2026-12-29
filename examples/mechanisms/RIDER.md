# Humanoid rider

The trainer holds the rear axle, and the front wheel rests on the floor. The silent 21-second film shows one ride and a separate real-time replay of its brake event. The rider makes 8.42 crank revolutions before squeezing the lever. After one second at rest, the motion advances one 60 Hz simulation sample per output frame.

The camera moves from the whole trainer to the rear wheel and the full chain between 1.5 and 6 seconds. It holds that framing through the stop. The upper right inset shows the 48-tooth chainring from 6 to 10 seconds. Only the inset hides the near leg and shoe from the camera to reveal the teeth. They still cast shadows. A second inset shows the lever hand from 10 to 14.4 seconds. Both insets share the main camera's simulation clock. The pull starts at 11.8 seconds.

At 14.5 seconds the picture cuts back to 2.8 seconds before that same pull. The left half shows the rear brake. The right half shows the inner wire. A 10% push ends 0.8 seconds before the pull. The framing then holds through the stop and release. The player reads the same sample index as each frame, including the jump at the start of the replay.

## Transmission and rider

The solver uses NeDO Maximal and Deformable at 3,000 Hz with 16 neural iterations. Forces applied at both pedal spindles load the crank, with the larger share of work on the downstroke. The 48-tooth chainring and 18-tooth fixed rear sprocket exchange torque through a compliant pitch constraint. The visible chain uses a closed path with 100 links at 12.7 mm pitch. The model advances the chain by 48 pitches per crank turn. It omits freewheel motion, chain slack and individual roller collisions.

Three independently sliding fingertip bodies have compliant actuators. Each presses against the closest point of the tapered lever, using the same profile as the Blender lever. Normal contact generates opposite loads on the fingertip and blade in the NeDO force evaluation. The original prescribed torque inputs at the crank and lever both stay at zero.

The upper body and limbs use inverse kinematics and procedural posing. The feet follow the pedal platforms. Finger segments follow the simulated fingertips. The model omits rider balance, full-body dynamics, tangential fingertip friction and contact between other parts of the rider and the bicycle. It does not simulate riding along a road.

## Rear side-pull brake

The reference photograph guided the shape of the side-pull arch. The [Shimano overview](https://bike.shimano.com/technologies/details/slr-ev.html) describes the two pivots and roller. The [Ultegra caliper drawing](https://si.shimano.com/ko/pdfs/ev/BR-R8000-4251/EV-BR-R8000-4251A.pdf) shows the cable adjuster, release hardware and shoes. The demo uses its own dimensions and spring model.

The two pivots are 60 mm apart. A stationary bridge carries the housing adjuster. The wire pulls a clamp 93 mm from the first pivot in the lateral direction. A roller and follower transfer a compressive force to the other arm. The solver uses unilateral penalty contact along the wheel radius, with 220,000 N/m stiffness and 14 N s/m damping. It omits roller spin and detailed cam curvature. The two arms rotate independently. Tetrahedral rubber pads attach to the arms and load the rim in both directions. The solver applies the opposite loads and the moment to the rear wheel.

Each pivot has a preloaded torsion spring. Using 1.55 mm wire, 19 mm mean diameter and three active turns gives a nominal 0.316 N m/rad per spring. Preload is 0.055 rad. The equivalent torque, viscous damping and opening stop enter the NeDO force evaluation. Spring meshes illustrate the angular deflection between the bridge and each arm. The model omits deformation of each individual coil. The quick release stays locked.

## Cable and housing

The original 26-link brake example still supports its historical checkpoint. The rider passes `sleeve=True` to both the builder and the solver. This disables the centreline springs in `guides`. Only compliant connections at the lever and cable clamp remain in that kernel. The assembly uses Newton `add_rod` with 52 capsule bodies and 51 `JointType.ROD` joints. NeDORigidMaximal advances the bodies. NeDODeformable advances the rubber pads. Joint response includes shear, stretch, bending and twist. The original demonstration material parameters and the lower bound on axial inertia remain illustrative. Gravity is disabled.

The two housings are fixed. Their curves and bore radii come from conduit.py. The model omits housing compression and strand-on-strand contact. The `bore_contact` kernel computes contact forces in each NeDO iteration. Each rod element has nine sample stations. Extra samples cover the intersections with the mouth planes. A sample within a sleeve resists radial motion only after closing the 0.8 mm clearance. The unilateral normal force uses a penalty of 41,000 N/m and normal damping of 1.4 N s/m. Sliding friction uses a coefficient of 0.045 and a regularized speed of 0.012 m/s. The free span receives no guide load. The contact search assumes the cable stays threaded through its original sleeves.

The physical inner wire has a radius of 1.7 mm. The rendered outer wires follow the positions and cross-section roll of the rod elements. Their phase uses a 22 mm lay length along the undeformed wire. The texture moves with these meshes. The annular inner liner, shell and end fitting surround a 5 mm bore. The display samples the translation of the first exposed segment along its rest axis. Its peak was 9.20 mm and the bolt moved 7.09 mm along the wheel radius.

## Checks and limits

In simulation time, the pull starts at 10.8 seconds. Rear wheel speed falls from 115 rpm to below 0.1 rpm in 0.92 seconds. Four controls reuse the state immediately before the squeeze. With relaxed fingers, a disconnected cable or zero rim friction, the wheel still turns at about 56 rpm at the stop time. Turning off the two arm springs leaves the roller-driven pad against the rim at the last sample. The cable-side pad retains 2.39 mm clearance in that control. With both springs enabled the pads return to 2.83 mm clearance each.

The largest sampled fingertip overlap is 0.28 mm. Peak pad overlap is 0.134 mm. The independent housing check samples each segment at 33 positions in all 811 stored frames. Peak sampled wall overlap is 0.030 mm. These checks do not bound motion between samples. GPU results can vary. The archive includes the five trajectories, ride-checks.json and ride.csv.

## Reproduction

Use the Python and Blender environment in BRAKE.md. Set OUT to a writable output directory. Set PYTHONPATH to the supplied maximal solver directory. To use the recorded simulation, use the cache directory as OUT and skip the simulation loop. Use an empty passes directory for a fresh render.

```sh
export OUT="$PWD/run"
export PYTHONPATH="$PWD/maximal"
mkdir -p "$OUT"
for mode in ride coast cut slick unsprung
do
    python rider.py "$OUT/$mode.npz" "$mode"
done
python ride_check.py "$OUT"
DEMO=ride blender -b --factory-startup --python-exit-code 1 -P build.py
blender -b "$OUT/ride.blend" --python-exit-code 1 -P ride_render.py
python ride_film.py "$OUT"
```

Open ride.blend at 60 fps for the original simulation. ride_film.py assembles the insets and split view at 60 fps. It also samples ride.csv at each displayed time for the web player.
