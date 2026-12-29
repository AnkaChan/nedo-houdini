"""Track frame, slotted dropouts, fixed hub and axle trainer."""

from atelier import (
    TAU,
    Matrix,
    O,
    X,
    Y,
    Z,
    alloy,
    animate_y,
    bez,
    block,
    bpy,
    camera,
    cos,
    disc,
    empty,
    gear,
    gold,
    ink,
    ivory,
    key,
    mat,
    navy,
    np,
    orange,
    petrol,
    pi,
    ring,
    rod,
    rubber,
    sections,
    sin,
    spin,
    steel,
    studio,
    torus,
    tube,
    unit,
)
from drive import (
    BB,
    COUNT,
    CRANK,
    HUB,
    LARGE,
    PHASE_LARGE,
    PHASE_SMALL,
    PITCH,
    REAR,
    RING,
    SMALL,
    pins,
)

leather = mat("Honey leather", "994c21", 0.02, 0.45)
tan = mat("Cotton casing", "bf8d57", 0.03, 0.54)
rim = mat("Carbon", "263139", 0.42, 0.3)
chainsteel = mat("Tempered steel", "46535d", 0.86, 0.24)
tire = mat("Tread", "14191a", 0.05, 0.65)
B = np.array((BB, 0.0, CRANK[2]))
H = HUB * X + HUB * Z
F = np.array((1.015, 0.0, 0.341))
S = B + np.array((-0.138, 0, 0.517))
T = np.array((0.801, 0, 0.88))
C = np.array((0.866, 0, 0.718))


def wheel(center, back):
    w = empty("Track wheel" if back else "Front wheel", center)
    torus(O, 0.326, 0.015, tire, w, n=160, k=24)
    ring(O, 0.318, 0.024, 0.038, rim, w, 144)
    for s in (-1, 1):
        torus(s * 0.011 * Y, 0.319, 0.0028, tan, w, n=144)
        torus(s * 0.012 * Y, 0.323, 0.0023, tan, w, n=144)
        ring(s * 0.012 * Y, 0.315, 0.001, 0.006, alloy, w, 144)
        ring(s * 0.012 * Y, 0.287, 0.0008, 0.0013, steel, w, 144)
        ring(s * 0.012 * Y, 0.302, 0.001, 0.0008, ink, w, 144)
        disc(Y * s * 0.03, 0.027, 0.004, steel, w)
        disc(Y * s * 0.034, 0.018, 0.006, ink, w)
        disc(Y * s * 0.044, 0.010, 0.025, alloy, w)
    disc(O, 0.014, 0.06, steel, w)
    for i in range(32):
        a = i * TAU / 32
        side = (-1) ** i
        d = spin(Z, a)
        p = 0.023 * spin(Z, a + (-1) ** (i // 2) * 0.79) + side * 0.031 * Y
        q = d * 0.281 + side * 0.0025 * Y
        rod(p, q, 0.00097, alloy, w, 8)
        rod(q - d * 0.008, q, 0.00195, steel, w, 10)
        disc(p, 0.0023, 0.005, gold, w, n=12)
    rod(0.254 * Z, 0.284 * Z, 0.0024, alloy, w)
    for angle in (0.48, 0.48 + pi):
        for j in range(3):
            a = angle + 0.031 * j
            for sign in (-1, 1):
                p = spin(0.298 * Z, a) + sign * 0.01255 * Y
                block(
                    p,
                    (0.004, 0.0003, 0.012),
                    gold if j == 0 else ivory,
                    0,
                    w,
                    Matrix.Rotation(a + 0.34, 3, "Y"),
                )
    return w


def frame(rear_brake=False):
    def lug(a, b, r):
        rod(a, b, r, petrol, n=36)
        for t in (a, b):
            u = unit((b if t is a else a) - t)
            rod(t - u * 0.003, t + u * 0.036, r + 0.0013, petrol)
            for x in (0.035, 0.041):
                rod(t + x * u, t + (x + 0.002) * u, r + 0.0016, gold)

    lug(B, S, 0.0157)
    lug(S, T, 0.0147)
    lug(B, C, 0.0196)
    lug(C, T, 0.0205)
    v = unit(C - B)
    for t, width, m in [
        (0.09, 0.036, ivory),
        (0.133, 0.008, gold),
        (0.148, 0.003, ivory),
        (0.486, 0.018, gold),
    ]:
        rod(B + v * t, B + v * (t + width), 0.01993, m, n=40)
    data = bpy.data.curves.new("Enamel lettering", "FONT")
    data.body = "N e D O"
    data.size = 0.037
    data.align_x = "CENTER"
    data.align_y = "CENTER"
    data.extrude = 0.00016
    data.materials.append(ivory)
    ob = bpy.data.objects.new("Down tube mark", data)
    bpy.context.collection.objects.link(ob)
    ob.location = B + v * 0.315 - Y * 0.020
    ob.rotation_euler = Matrix((v, np.cross(-Y, v), -Y)).transposed().to_euler()
    disc(B, 0.028, 0.072, petrol)
    disc(B, 0.012, 0.151, alloy)
    for side in (-1, 1):
        rear = H + side * 0.061 * Y
        block(rear + X * 0.012, (0.066, 0.007, 0.029), petrol, 0.003)
        rod(rear + X * 0.021, B + side * 0.026 * Y, [0.008, 0.012], petrol)
        tube(
            [rear + X * 0.008, rear + X * 0.03 + 0.089 * Z + side * 0.007 * Y, S + side * 0.011 * Y],
            [0.006, 0.006, 0.009],
            petrol,
        )
        disc(rear, 0.014, 0.012, steel)
        disc(rear + side * 0.008 * Y, 0.009, 0.011, ink, n=6)
        rod(C - 0.023 * Z + side * 0.021 * Y, C - 0.034 * Z + side * 0.04 * Y, 0.012, petrol)
        fork = bez(
            C - 0.023 * Z + side * 0.034 * Y,
            C - 0.08 * Z + 0.02 * X + side * 0.045 * Y,
            F - 0.088 * X + 0.04 * Z + side * 0.051 * Y,
            F + side * 0.051 * Y,
        )
        tube(fork, np.linspace(0.014, 0.007, len(fork)), petrol)
        disc(F + side * 0.05 * Y, 0.012, 0.01, petrol)
        disc(F + side * 0.058 * Y, 0.009, 0.007, steel, n=6)
    u = unit(T - C)
    rod(C - u * 0.037, T + u * 0.069, 0.0135, steel)
    for p in (C, T):
        rod(p - u * 0.014, p + u * 0.014, 0.022, ink)
    rod(C - u * 0.033, C - u * 0.016, 0.024, petrol)
    rod(T + u * 0.017, T + u * 0.023, 0.018, gold)
    rod(T + u * 0.025, T + u * 0.066, 0.017, ink)
    for side in (-1, 1):
        pad = C + side * 0.022 * Y - 0.068 * Z + 0.03 * X
        tube(bez(pad, pad + 0.053 * Z, C + side * 0.037 * Y + 0.018 * Z, C + 0.03 * X), 0.004, steel)
        block(pad, (0.032, 0.009, 0.009), rubber, 0.003)
    # Rails, leather shell and stitched binding.
    seat = S + unit(S - B) * 0.133
    rod(S, seat, 0.013, alloy)
    rod(S - 0.012 * Z, S + 0.009 * Z, 0.018, ink)
    disc(seat, 0.015, 0.05, ink)
    for side in (-1, 1):
        rail = bez(
            seat + [-0.084, 0.055 * side, 0.027],
            seat + [-0.047, 0.015 * side, -0.014],
            seat + [0.11, 0.015 * side, -0.008],
            seat + [0.133, 0.01 * side, 0.019],
        )
        tube(rail, 0.003, steel)
    a = np.arange(28) * TAU / 28
    rings = []
    for x, w, z, h in [
        (-0.107, 0.018, 0.039, 0.005),
        (-0.097, 0.06, 0.034, 0.014),
        (-0.069, 0.072, 0.032, 0.019),
        (-0.016, 0.061, 0.024, 0.018),
        (0.041, 0.032, 0.022, 0.014),
        (0.118, 0.019, 0.023, 0.012),
        (0.15, 0.017, 0.024, 0.011),
        (0.161, 0.006, 0.023, 0.007),
    ]:
        rings.append(seat + np.column_stack((a * 0 + x, w * np.cos(a), z + h * np.sin(a))))
    sections("Saddle", rings, leather)
    for s in (-1, 1):
        tube([rr[0 if s == 1 else 14] for rr in rings], 0.0013, tan)
    # Drop bar with overlapping cork wrap and a short front brake cable.
    bar = T + u * 0.049 + X * 0.105 + 0.009 * Z
    rod(T + 0.049 * u, bar, 0.014, ink)
    disc(bar, 0.021, 0.043, ink)
    disc(bar, 0.012, 0.34, steel)
    for side in (-1, 1):
        d = side * Y
        bend = bez(bar + 0.109 * d, bar + 0.181 * d, bar + 0.212 * d, bar + 0.201 * d + 0.084 * X)
        hook = bez(
            bend[-1], bend[-1] + 0.072 * X, bend[-1] + 0.051 * X - 0.118 * Z, bend[-1] - 0.016 * X - 0.123 * Z
        )
        grip = np.vstack([bend, hook[1:], np.linspace(hook[-1], hook[-1] - 0.1 * X, 15)[1:]])
        tube(grip, 0.0148, leather)
        for i in range(1, len(grip) - 1, 2):
            v = unit(grip[i + 1] - grip[i - 1])
            disc(grip[i], 0.0152, 0.0014, tan, axis=v, n=16)
        disc(grip[-1], 0.015, 0.009, steel, axis=X)
        if rear_brake and side == -1:
            continue
        block(hook[0] + 0.012 * Z, (0.05, 0.032, 0.044), rubber, 0.011)
        tube(
            bez(
                hook[0] + 0.02 * X,
                hook[0] + 0.063 * X,
                hook[0] + 0.043 * X - 0.04 * Z,
                hook[0] + 0.039 * X - 0.083 * Z,
            ),
            0.004,
            alloy,
        )
    tube(
        bez(bar - 0.18 * Y + 0.079 * X, bar - 0.25 * Y - 0.055 * X, C - 0.07 * Y + 0.13 * X, C + 0.03 * X),
        0.0025,
        rubber,
    )


def stand():
    # A folding trainer with a pivot on each side and two full-width floor rails.
    for s in (-1, 1):
        disc(H + s * 0.097 * Y, 0.016, 0.06, steel)
        disc(H + s * 0.119 * Y, 0.025, 0.051, navy)
        disc(H + s * 0.146 * Y, 0.021, 0.01, gold)
        disc(H + s * 0.161 * Y, 0.013, 0.024, ink, n=8)
        for x in (-0.235, 0.174):
            foot = np.array((x, 0.206 * s, 0.027))
            top = H + s * 0.115 * Y
            rod(foot, top, 0.015, navy)
            rod(foot, foot + 0.16 * (top - foot), 0.017, ink)
            disc(foot, 0.022, 0.044, ink)
            disc(foot + s * 0.034 * Y, 0.027, 0.064, rubber)
            disc(foot + s * 0.065 * Y, 0.016, 0.003, alloy, n=8)
            disc(foot + s * 0.009 * Y, 0.026, 0.004, gold)
        rod((-0.17, 0.181 * s, 0.136), (0.125, 0.181 * s, 0.136), 0.007, alloy)
        disc((0.01, 0.181 * s, 0.136), 0.013, 0.018, ink)
    for x in (-0.235, 0.174):
        disc((x, 0, 0.027), 0.018, 0.42, navy)


def transmission(w, h):
    crank = empty("Crankshaft", CRANK)
    cog = empty("Fixed sprocket", HUB - H, w)
    gear(SMALL, REAR, 0.019, 0.003, alloy, cog, PHASE_SMALL, True)
    disc(O, 0.022, 0.009, steel, cog)
    disc(-Y * 0.006, 0.015, 0.007, ink, cog, n=16)
    gear(LARGE, RING, 0.082, 0.0028, steel, crank, PHASE_LARGE, True)
    ring(-Y * 0.002, 0.091, 0.002, 0.006, ink, crank)
    disc(O, 0.022, 0.045, alloy, crank)
    for i in range(5):
        d = spin(Z, TAU * i / 5 + 0.14)
        p = d * 0.076
        block(
            d * 0.049 - Y * 0.004,
            (0.017, 0.006, 0.079),
            ink,
            0.002,
            crank,
            Matrix.Rotation(TAU * i / 5 + 0.14, 3, "Y"),
        )
        disc(p, 0.010, 0.009, alloy, crank)
        disc(p - Y * 0.006, 0.006, 0.005, gold, crank)
        disc(p - Y * 0.009, 0.003, 0.0015, ink, crank, n=6)
    for j in range(2):
        theta = 1.29 + pi * j
        s = -1 if j == 0 else 1
        a = spin(X, theta)
        c = -CRANK[1] * Y + s * 0.073 * Y
        block(c + 0.082 * a, (0.188, 0.017, 0.026), alloy, 0.007, crank, Matrix.Rotation(theta, 3, "Y"))
        block(
            c + 0.084 * a + s * 0.008 * Y,
            (0.119, 0.002, 0.009),
            ink,
            0.0007,
            crank,
            Matrix.Rotation(theta, 3, "Y"),
        )
        for p in [c, c + 0.17 * a]:
            disc(p, 0.016, 0.019, steel, crank)
            disc(p + s * Y * 0.01, 0.009, 0.004, ink, crank, n=6)
        disc(c + 0.17 * a + s * 0.04 * Y, 0.007, 0.066, alloy, crank)
        ped = empty("Platform", c + 0.17 * a + s * 0.067 * Y, crank)
        for sign in (-1, 1):
            block(sign * 0.038 * X, (0.012, 0.094, 0.018), rim, 0.003, ped)
            block(sign * 0.044 * X, (0.003, 0.064, 0.009), orange, 0.001, ped)
            block(sign * 0.042 * Y, (0.081, 0.01, 0.018), rim, 0.003, ped)
            for k in range(5):
                disc(sign * 0.038 * X + (k - 2) * 0.016 * Y, 0.002, 0.022, steel, ped, axis=Z, n=8)
        disc(O, 0.009, 0.09, alloy, ped)
        animate_y(ped, -h[:, 0] - 0.08)
    animate_y(crank, h[:, 0])
    animate_y(w, h[:, 1])


def chain(h):
    prototypes = []
    for outer in range(2):
        before = set(bpy.data.objects)
        m = steel if outer else chainsteel
        for sign in (-1, 1):
            # Two pressed side plates with a shallow waist between the eyes.
            outline = []
            for j in (0, 1):
                for a in np.linspace(-pi / 2, pi / 2, 12):
                    outline.append(
                        [j * PITCH + (2 * j - 1) * 0.0042 * cos(a), 0, (2 * j - 1) * 0.0042 * sin(a)]
                    )
                outline.append([PITCH / 2, 0, (2 * j - 1) * 0.00285])
            mid = sign * (0.00225 + 0.00109 * outer)
            sections("Side plate", [outline + Y * (mid - v) for v in [-0.00049, 0.00049]], m, bevel=0.00016)
        disc(O, 0.00373, 0.0034, chainsteel, n=20)
        disc(O, 0.00194, 0.0084, gold, n=16)
        disc(O, 0.001, 0.0086, ink, n=12)
        bpy.ops.object.select_all(action="DESELECT")
        pieces = list(set(bpy.data.objects) - before)
        for o in pieces:
            o.select_set(True)
        bpy.context.view_layer.objects.active = pieces[0]
        bpy.ops.object.convert(target="MESH")
        bpy.ops.object.join()
        prototypes.append(bpy.context.object)
    points = np.array([pins(a) for a in h[:, 0]])
    delta = np.roll(points, -1, axis=1) - points
    angles = np.unwrap(np.arctan2(-delta[:, :, 2], delta[:, :, 0]), axis=0)
    lengths = np.linalg.norm(delta, axis=2) / PITCH
    for j in range(COUNT):
        ob = prototypes[j % 2]
        if j > 1:
            ob = bpy.data.objects.new("Chain", ob.data)
            bpy.context.collection.objects.link(ob)
        ob.name = f"Link {j + 1:03}"
        for i, p in enumerate(points[:, j]):
            ob.location = p
            ob.rotation_euler[1] = angles[i, j]
            ob.scale.x = lengths[i, j]
            key(ob, i + 1, "location", "rotation_euler", "scale")


def build(d):
    hist = d["history"]
    wheel(F, False)
    rear = wheel(H, True)
    frame()
    stand()
    transmission(rear, hist)
    chain(hist)
    studio(1.7)
    return 241, [
        camera("Bicycle", (0.494, 0, 0.542), (1.39, -3.96, 1.41), 69),
        camera("Transmission", (0.232, -0.05, 0.354), (0.015, -1.37, 0.596), 61),
    ]
