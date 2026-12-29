# Cable brake

Open brake.blend at 60 fps. The first 4 seconds of Bike-brake.mp4 show the full bicycle in real time. Two half-speed replays show the cable route and the synchronized lever, caliper and section cameras. The section view clips the foreground tire. The movie hatches the exposed cross section. The four readings come from brake.csv. Cable travel means axial movement at the hanger.

The fixed trainer holds the rear wheel off the floor. The front wheel stays still. Its original decorative brake stays on the far handlebar. Only the near lever and rear brake are active. The original NeDO Reduced example in bike.py is unchanged. This variant solves the brake, wheel and crank together with NeDO Maximal and Deformable at 3,000 Hz with 16 neural iterations per step. Gravity is off. The inertia and material choices illustrate the mechanism. They have not been calibrated to a specific bicycle.

## Force path

A torque spins the crank for 1.45 seconds. A compliant pitch constraint transmits torque between the 48-tooth chainring and 18-tooth fixed hub. The visible chain follows the crank with 100 links. The simulation omits individual tooth contact. A second torque starts at 1.60 seconds and peaks at 0.26 N m on the handlebar lever. No wheel speed or caliper motion is prescribed.

Newton's add_rod creates 26 capsule bodies with stretch, shear, bend and twist. Point springs connect the ends to the lever and hanger. Distributed guides approximate a stationary housing. The guides resist transverse motion and allow axial travel with a small viscous loss. The housing and short straddle wires are simplified. The two straddle wires carry tension from the hanger to the hinged arms. The rod has a lower bound on axial inertia to reduce numerical sensitivity.

The two rubber pads use 100 tetrahedra in total. Their backs attach to the metal arms. A radial contact window models the two rim faces. The friction coefficient is 0.62, with a smooth transition around zero sliding speed. The contact law, guides, straddle loads, return springs and chain constraint add forces and moments during each NeDO iteration. The rubber surface and wheel receive opposite contact forces. The wheel also receives the moment about the hub. No separate brake integrator or wheel stop is used.

## Checks

The released lever, disconnected cable and frictionless rim controls use the same positions and velocities as the braked run at the start of the pull. The stop time includes elastic rebound. The check requires every remaining recorded speed to stay below 0.1 rpm. The released clearance is about 2.8 mm per pad. The peak compliant contact overlap is about 0.11 mm. See checks.json and brake.csv.

Some independent cold starts developed spurious motion in the unloaded cable during spin-up. A guard rejects those runs. The archive contains the accepted spin-up, including the 1.60 s checkpoint. The default replay starts the physical solve there. Repeating the brake solve from this checkpoint reproduced the 0.75 s stop. An independent cold start remains experimental. Use the cold mode to include the crank acceleration from rest.

## Replay

The archive includes the maximal solver source at 628adea3585b6a79cb996a17eeebf5b3572d4ab7. Use a CUDA environment with Python 3.12, Newton 1.8.0, Warp 1.19.0, PyTorch 2.15.0, Triton 3.9.0, NumPy, Pillow and imageio-ffmpeg. The movie script uses DejaVu Sans. Tests used Blender 4.4.3 and an L40.

```sh
uv pip install --no-deps ./maximal
export OUT="$PWD/run"
mkdir -p "$OUT"
for mode in brake coast cut slick
do
    PYTHONPATH="$PWD/maximal" python bowden.py "$OUT/$mode.npz" "$mode"
done
python brake_check.py "$OUT"
```

Set OUT to the supplied cache directory to skip simulation. The following commands build the scenes and movies.

```sh
DEMO=brake blender -b --factory-startup --python-exit-code 1 -P build.py
blender -b "$OUT/brake.blend" --python-exit-code 1 -P usd.py
EXPORT=1 blender -b "$OUT/brake.blend" --python-exit-code 1 -P render.py
JOB=final WIDTH=1600 SPP=36 STRIDE=2 SHOTS='0,1,239;3,79,149;1,79,221;2,79,221;4,79,221' blender -b "$OUT/brake.blend" --python-exit-code 1 -P render.py
python brake_film.py "$OUT"
```

Load brake.usdc in Solaris or brake.abc in an Alembic SOP. Both use frames 1–241 at 60 fps. To build a Houdini playback scene run `hython houdini_scenes.py "$OUT" brake`. The hython step is untested.
