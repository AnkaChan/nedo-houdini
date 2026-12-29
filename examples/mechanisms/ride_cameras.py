"""Rig the rider inset and rear view in the Blender scene."""

from ride_timing import HAND_BOX, LOCK, PUSH, sample


def configure(views, hub, radial, tangent):
    from mathutils import Vector

    main, hand, rim, _, ring = views
    # Off-axis crop of the wide camera. Both cameras share the same eye,
    # rotation and perspective. Render the crop at higher pixel density.
    hand.location = main.location.copy()
    hand.rotation_euler = main.rotation_euler.copy()
    x0, y0, x1, y1 = HAND_BOX
    width = x1 - x0
    assert width * 9 == (y1 - y0) * 16
    hand.data.lens = main.data.lens * 1920 / width
    hand.data.shift_x = ((x0 + x1) / 2 - 960) / width
    hand.data.shift_y = (540 - (y0 + y1) / 2) / width
    hand.data.dof.use_dof = False

    # Show the adjuster, side anchor, both pivots and both shoes.
    aim = Vector(hub) + 0.349 * Vector(radial)
    # A fixed slight offset shows the brake track and both pads.
    side = 0.036
    rim.location = (
        aim
        - (0.586**2 - side**2) ** 0.5 * Vector(tangent)
        - Vector((0, side, 0))
        + 0.060 * Vector(radial)
    )
    rim.rotation_euler = (aim - rim.location).to_track_quat("-Z", "Y").to_euler()
    ring.data.dof.use_dof = False
    rim.data.lens = 87
    dof = rim.data.dof
    dof.use_dof = True
    dof.focus_distance = (rim.location - aim).length
    dof.aperture_fstop = 8.0
    dof.aperture_blades = 8


def drivetrain(camera):
    """Move once, then keep the entire rear wheel in frame through release."""
    from mathutils import Vector

    start = Vector((0.502, 0, 0.842))
    end = Vector((0.302, -0.03, 0.389))
    v = Vector((1.443, -4.32, 1.314))
    w = Vector((0.05, -2.16, 0.145))
    camera.data.dof.use_dof = False
    for i in range(PUSH, LOCK + 1):
        u = (i - PUSH) / (LOCK - PUSH)
        s = u * u * (3 - 2 * u)
        aim = start.lerp(end, s)
        offset = v.normalized().lerp(w.normalized(), s).normalized() * (
            v.length ** (1 - s) * w.length**s
        )
        camera.location = aim + offset
        camera.rotation_euler = (-offset).to_track_quat("-Z", "Y").to_euler()
        camera.data.lens = 46 * (58 / 46) ** s
        frame = sample(i) + 1
        camera.keyframe_insert("location", frame=frame)
        camera.keyframe_insert("rotation_euler", frame=frame)
        camera.data.keyframe_insert("lens", frame=frame)
