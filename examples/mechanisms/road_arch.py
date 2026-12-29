"""Forged side-pull arch, bridge, roller and spring legs in the NeDO arm frames."""

import numpy as np

from atelier import (
    TAU,
    Matrix,
    Y,
    alloy,
    bez,
    block,
    disc,
    ink,
    mat,
    ring,
    rod,
    sections,
    steel,
    tube,
    unit,
)
from automaton import playback
from road_brake import (
    CAM_HEIGHT,
    CLAMP_DEPTH,
    CLAMP_SIDE,
    DIAMETER,
    HALF_SPAN,
    ROLLER_RADIUS,
    TURNS,
    WIRE,
)


def arch(d, arms, flex):
    u, v = d["radial"], d["tangent"]
    rot = Matrix((v, Y, u)).transposed()
    center = d["centers"][3]
    graphite = mat("Graphite anodized alloy", "54585c", 0.73, 0.34)
    satin = mat("Brushed titanium", "818585", 0.78, 0.31)
    spring = mat("Spring bronze", "b28a57", 0.74, 0.32)

    def xyz(y, z, x=0):
        return y * Y + z * u + x * v

    def forged(path, width, thickness, color, ob):
        angle = TAU * np.arange(28) / 28

        def rounded(x):
            return np.sign(x) * abs(x) ** 0.6

        depth = np.outer(rounded(np.sin(angle)), v)
        loops = []
        for t, p, w in zip(
            np.gradient(path, axis=0), path, np.broadcast_to(width, len(path))
        ):
            across = unit(np.cross(v, t))
            loops.append(
                p + w * np.outer(rounded(np.cos(angle)), across) + thickness * depth
            )
        return sections("Forged bow", loops, color, ob)

    def bolt(p, r, ob=None, axis=-v):
        disc(p, r, 0.0019, ink, ob, axis)
        disc(p + 0.0012 * axis, r * 0.83, 0.0018, steel, ob, axis)
        disc(p + 0.0022 * axis, r * 0.43, 0.0003, ink, ob, axis, n=6)

    # Fixed bridge between the seat stays. Both bearings sit above the rim.
    bridge = bez(
        center + xyz(-0.030, 0, 0.019),
        center + xyz(-0.025, 0.038, 0.019),
        center + xyz(0.025, 0.038, 0.019),
        center + xyz(0.030, 0, 0.019),
    )
    forged(bridge, 0.007, 0.0045, graphite, None)
    for s in (-1, 1):
        stay = np.array([0.182, 0.035 * s, 0.714])
        rod(center + xyz(0.017 * s, 0.021, 0.020), stay, 0.006, graphite)
        disc(stay, 0.008, 0.01, graphite, axis=v)
    left = arms[1]
    drive = arms[0]
    # The hollow barrel is a stationary housing abutment on this variant.
    barrel = d["wire"][50]
    axis = unit(d["wire"][49] - barrel)
    base = center + xyz(0.006, 0.026, 0.016)
    end = barrel - 0.007 * Y + 0.006 * axis
    forged(
        bez(base, base + xyz(0.010, 0.012), end + xyz(-0.012, 0), end),
        np.linspace(0.010, 0.0065, 18),
        0.006,
        graphite,
        None,
    )
    for h, r, w, m in (
        (0.006, 0.009, 0.010, graphite),
        (0.013, 0.007, 0.004, ink),
        (0.017, 0.009, 0.004, graphite),
        (0.022, 0.006, 0.007, ink),
    ):
        ring(barrel + h * axis, r, w, r - 0.00515, m, axis=axis)
    for k in range(16):
        a, b = unit(np.cross(axis, v)), unit(np.cross(axis, np.cross(axis, v)))
        p = (
            barrel
            + 0.017 * axis
            + 0.0089 * (a * np.cos(TAU * k / 16) + b * np.sin(TAU * k / 16))
        )
        disc(p, 0.00057, 0.0039, ink, axis=axis, n=10)
    for j, arm in enumerate(arms):
        s = 2 * j - 1
        axle = d["centers"][4 + j]
        disc(axle + 0.004 * v, 0.0059, 0.032, steel, axis=v)
        disc(axle + 0.013 * v, 0.012, 0.003, graphite, axis=v)
        disc(-0.004 * v, 0.010, 0.015, graphite, arm, v)
        bolt(axle - 0.012 * v, 0.0065)
        # One spring end is fixed in the bridge. The free leg winds with
        # the simulated arm, interpolating the twist over the active turns.
        poses = d["poses"][:, 4 + j]
        theta = np.unwrap(2 * np.arctan2(poses[:, 3:6] @ v, poses[:, 6]))
        span = np.linspace(0, 1, 73)
        angle = span[None, :] * (s * TAU * TURNS + theta[:, None])
        coil = (
            axle
            + (0.0108 - 0.0062 * span[:, None]) * v
            + DIAMETER
            * 0.5
            * (s * np.cos(angle)[:, :, None] * Y + s * np.sin(angle)[:, :, None] * u)
        )
        fixed = np.broadcast_to(
            axle + xyz(s * DIAMETER * 0.5, 0, 0.015), (len(theta), 1, 3)
        )
        leg = (
            poses[:, :3]
            + xyz(0, 0, 0.0046)
            + (s * 0.0105 * np.cos(theta) + 0.017 * np.sin(theta))[:, None] * Y
            + (s * 0.0105 * np.sin(theta) - 0.017 * np.cos(theta))[:, None] * u
        )
        flex(
            "Pivot spring",
            np.concatenate([fixed, coil, leg[:, None, :]], axis=1),
            WIRE / 2,
            spring,
            8,
        )
        # Drop to a slotted cartridge mount. Its backing plate follows the
        # attached surface nodes of the deformable pad.
        stem = bez(
            xyz(-s * 0.003, 0.007, -0.002),
            xyz(s * 0.012, -0.005, -0.004),
            xyz(0.010 * s, -0.022, 0),
            xyz(0.010 * s, -0.047, 0),
        )
        forged(
            stem,
            np.interp(
                np.linspace(0, 1, 18), [0, 0.25, 0.64, 1], [0.009, 0.008, 0.004, 0.0045]
            ),
            0.007,
            graphite,
            arm,
        )
        a = xyz(s * 0.010, -0.040)
        rod(a - s * 0.015 * Y, a + s * 0.008 * Y, 0.0036, steel, arm)
        disc(a + s * 0.005 * Y, 0.0065, 0.002, satin, arm, Y)
        bolt(a + s * 0.0065 * Y, 0.005, arm, s * Y)
        block(a - s * 0.0128 * Y, (0.047, 0.004, 0.012), graphite, 0.0015, arm, rot)
        block(a - s * 0.0104 * Y, (0.041, 0.001, 0.005), ink, 0.0004, arm, rot)
        tube(
            [
                a - s * 0.011 * Y - 0.004 * u,
                a - s * 0.011 * Y - 0.010 * u,
                a - s * 0.008 * Y - 0.014 * u,
            ],
            [0.0024, 0.0019, 0.001],
            ink,
            arm,
        )
    # Front arm arches over the tyre. Its outboard lug carries the cable.
    tip = xyz(CLAMP_SIDE + HALF_SPAN, 0, CLAMP_DEPTH)
    crown = bez(
        xyz(0, 0, -0.007),
        xyz(0.009, 0.035, -0.010),
        xyz(0.055, 0.014, CLAMP_DEPTH),
        tip,
        36,
    )
    forged(
        crown,
        np.interp(
            np.linspace(0, 1, 36),
            [0, 0.2, 0.55, 0.88, 1],
            [0.009, 0.008, 0.007, 0.005, 0.009],
        ),
        0.006,
        satin,
        drive,
    )
    disc(tip, 0.010, 0.012, graphite, drive, v)
    bolt(tip - 0.007 * v, 0.0076, drive)
    # Cable tail, crimp and quick release lever.
    tube(
        [tip, tip + xyz(0.004, -0.012), tip + xyz(0.009, -0.026)], 0.00135, steel, drive
    )
    rod(tip + xyz(0.008, -0.024), tip + xyz(0.010, -0.031), 0.002, alloy, drive)
    forged(
        bez(
            tip,
            tip + xyz(0.009, -0.005),
            tip + xyz(0.006, -0.013),
            tip + xyz(0.004, -0.018),
        ),
        np.linspace(0.005, 0.0015, 18),
        0.003,
        graphite,
        drive,
    )
    roller = xyz(HALF_SPAN, CAM_HEIGHT - ROLLER_RADIUS)
    rod(roller - 0.011 * v, roller, 0.003, steel, drive)
    disc(roller, ROLLER_RADIUS, 0.007, steel, drive, v)
    follower = xyz(-HALF_SPAN, CAM_HEIGHT + 0.003, 0.001)
    forged(
        bez(
            xyz(0, 0, 0.001),
            xyz(-0.004, 0.016, 0.001),
            follower + xyz(0.011, 0),
            follower,
        ),
        np.linspace(0.008, 0.003, 18),
        0.004,
        graphite,
        left,
    )
    block(follower, (0.008, 0.014, 0.006), graphite, 0.001, left, rot)


def shoes(d, material):
    obj = playback("Rubber shoes", d["nodes"], d["tri"], material, 0)
    for face in obj.data.polygons:
        face.use_smooth = False
    mod = obj.modifiers.new("Mold edge", "BEVEL")
    mod.width = 0.00065
    mod.segments = 3
