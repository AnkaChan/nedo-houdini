"""The bellows bird. Mesh-space playback of a NeDO diaphragm and foam toy."""

from mathutils import Quaternion

from atelier import (
    TAU,
    Matrix,
    O,
    X,
    Y,
    Z,
    alloy,
    ball,
    bez,
    block,
    bpy,
    bronze,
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
    mesh,
    navy,
    np,
    orange,
    petrol,
    pi,
    ring,
    rod,
    sections,
    sin,
    spin,
    steel,
    studio,
    torus,
    tube,
)

enamel = mat("Midnight lacquer", "122e40", 0.42, 0.24)
wood = mat("Rosewood", "692f20", 0.1, 0.37)
blue = mat("Kingfisher", "137dc2", 0.05, 0.41)
aqua = mat("Azure", "39cbde", 0.11, 0.34)
cheek = mat("Coral", "ff7253", 0, 0.52)
black = mat("Onyx", "080e20", 0.15, 0.14)
silk = mat("Saffron diaphragm", "da3615", 0.04, 0.42)
brass = mat("Old gold", "c38836", 0.74, 0.29)
cherry = mat("Red spinel", "990f26", 0.36, 0.18)
lift = 0.079 * Z


def playback(name, trajectory, faces, material, levels=1):
    ob = mesh(name, trajectory[0], faces, material, smooth=True)
    ob.shape_key_add(name="Basis")
    keys = ob.data.shape_keys
    keys.use_relative = False
    for i, coords in enumerate(trajectory):
        k = ob.shape_key_add(name=f"Frame {i + 1}") if i else keys.key_blocks[0]
        k.data.foreach_set("co", np.ascontiguousarray(coords, dtype="f").ravel())
        k.interpolation = "KEY_LINEAR"
        keys.eval_time = k.frame
        keys.keyframe_insert(data_path="eval_time", frame=i + 1)
    if levels:
        sub = ob.modifiers.new("Smooth", "SUBSURF")
        sub.render_levels = sub.levels = levels
    return ob


def fastener(p, axis=Y, size=0.006, parent=None):
    disc(p, size, 0.004, steel, parent, axis=axis, n=16)
    disc(p, size * 0.55, 0.0055, ink, parent, axis=axis, n=6)


def rack_body(holder, side):
    # Local zero is the axis of the boss. The toothed rail sits behind its pitch line.
    block((side * 0.016, 0, -0.224), (0.019, 0.03, 0.426), steel, 0.002, holder)
    block((side * 0.016, -0.016, -0.224), (0.009, 0.002, 0.402), navy, 0.0007, holder)
    for t in np.linspace(-0.412, -0.044, 5):
        fastener((side * 0.016, -0.018, t), Y, 0.0035, holder)
    pitch = 0.006 * pi
    for k in range(-7, 8):
        z = 0.276 - 0.56 + (k + (0.5 if side > 0 else 0)) * pitch
        pp = np.array([[0.008, 0, -0.0056], [-0.0051, 0, -0.0026], [-0.0051, 0, 0.0026], [0.008, 0, 0.0056]])
        pp[:, 0] *= side
        if side < 0:
            pp = pp[::-1]
        sections(
            "Tooth", [pp + z * Z + t * Y for t in [-0.013, 0.013]], gold, holder, True, False, False, 0.0006
        )
    disc(-Z * 0.015, 0.028, 0.021, brass, holder, Z)
    disc(-Z * 0.024, 0.029, 0.005, ink, holder, Z)
    if side < 0:
        disc(O, 0.034, 0.012, brass, holder, Z)
        disc(Z * 0.006, 0.029, 0.006, navy, holder, Z)
        ball(Z * 0.009, (0.014, 0.014, 0.01), gold, holder)
    else:
        disc(-Z * 0.002, 0.103, 0.015, enamel, holder, Z, n=96)
        ring(Z * 0.003, 0.104, 0.007, 0.004, gold, holder, axis=Z)
        disc(Z * 0.006, 0.097, 0.003, petrol, holder, Z, n=96)
        for s in (-1, 1):
            ball((0.04 * s, -0.039, 0.014), (0.029, 0.033, 0.011), orange, holder)


def wheelwork(holder, n, i):
    r = n * 0.003
    gear(r, n, r - 0.016, 0.021, gold if i % 2 else brass, holder, i % 2 * pi / n)
    ring(O, r - 0.012, 0.023, 0.006, bronze if i % 2 else gold, holder)
    ring(O, r - 0.017, 0.022, 0.002, enamel, holder)
    count = [5, 8, 7, 6][i]
    for j in range(count):
        theta = TAU * j / count
        u = spin(Z, theta)
        block(
            u * (r * 0.5),
            (0.009, 0.015, r - 0.023),
            brass if i % 2 else gold,
            0.002,
            holder,
            Matrix.Rotation(theta, 3, "Y"),
        )
        disc((r - 0.022) * u, 0.007, 0.017, brass, holder, n=20)
        disc((r - 0.022) * u, 0.0038, 0.019, steel, holder, n=20)
        disc((r - 0.022) * u, 0.0023, 0.02, enamel, holder, n=12)
    disc(O, 0.018, 0.034, gold, holder)
    disc(-Y * 0.018, 0.015, 0.008, navy, holder)
    torus(-Y * 0.022, 0.012, 0.0012, steel, holder, n=36)
    disc(-Y * 0.024, 0.007, 0.008, alloy, holder, n=6)
    ball(-Y * 0.029, (0.004, 0.003, 0.004), cherry, holder)
    rod(O, Y * 0.08, 0.009, steel, holder)
    # A contrasting witness mark reveals the short reversals of the gear train.
    disc(-Y * 0.01 + Z * (r - 0.014), 0.0038, 0.005, navy, holder, n=20)


def chassis(d):
    for x in (-0.46, 0.425):
        for y in (-0.137, 0.137):
            disc((x, y, 0.013), 0.028, 0.026, ink, axis=Z)
            disc((x, y, 0.023), 0.03, 0.009, gold, axis=Z)
    for z, dx, dy, dz, b, m in [
        (0.031, 1.108, 0.419, 0.015, 0.006, brass),
        (0.049, 1.10, 0.412, 0.034, 0.012, wood),
        (0.065, 1.098, 0.411, 0.006, 0.003, gold),
        (0.076, 1.079, 0.395, 0.019, 0.008, enamel),
    ]:
        block((-0.032, 0, z), (dx, dy, dz), m, b)
    block((-0.032, -0.208, 0.05), (0.242, 0.004, 0.024), navy, 0.002)
    for x in (-0.141, 0.077):
        fastener((x, -0.21, 0.05), size=0.003)
    plaque = bpy.data.curves.new("Makers plate", "FONT")
    plaque.body = "N e D O    /    S O N G B I R D"
    plaque.size = 0.0135
    plaque.align_x = plaque.align_y = "CENTER"
    plaque.extrude = 0.00035
    plaque.materials.append(gold)
    name = bpy.data.objects.new("Inlay", plaque)
    bpy.context.collection.objects.link(name)
    name.location = (-0.032, -0.2104, 0.05)
    name.rotation_euler.x = pi / 2
    # Sapphire blue cast frame with inset brass axle bushings.
    for i, center in enumerate(d["centers"][1:-1]):
        p = center + lift
        x = p[0]
        f = np.array([x, 0.088, 0.09])
        block(f, (0.109, 0.091, 0.022), navy, 0.007)
        block(f + Z * 0.012, (0.09, 0.078, 0.008), gold, 0.003)
        rod(f, p + Y * 0.088, [0.037, 0.024], enamel)
        rod(f + 0.062 * Z, p + Y * 0.088 - 0.04 * Z, 0.019, brass)
        disc(p + 0.087 * Y, 0.036, 0.055, navy)
        disc(p + 0.06 * Y, 0.028, 0.011, gold)
        disc(p + 0.048 * Y, 0.014, 0.026, bronze)
        for a in range(6):
            fastener(p + Y * 0.053 + 0.021 * spin(Z, a * TAU / 6), size=0.0027)
    for side in (-1, 1):
        p = np.array((side * 0.312, 0, 0))
        for y in (-0.049, 0.049):
            v = p + X * (side * 0.048) + y * Y
            rod(v + Z * 0.085, v + Z * 0.46, 0.009, steel)
            for h in (0.101, 0.302, 0.438, 0.46):
                disc(v + Z * h, 0.016, 0.018, brass, axis=Z)
                disc(v + Z * (h + 0.009), 0.0165, 0.003, enamel, axis=Z)
        for h in (0.302, 0.438):
            v = p + X * (side * 0.048) + Z * h
            block(v, (0.026, 0.129, 0.034), navy, 0.005)
            for y in (-0.028, 0.028):
                block(v + Y * y - X * side * 0.029, (0.073, 0.015, 0.026), brass, 0.003)
                disc(v + Y * y - X * side * 0.029, 0.008, 0.015, ink, axis=Z)
            fastener(v - Y * 0.066, size=0.008)
    origin = d["centers"][0] + lift
    for a in np.deg2rad([50, 148, 220]):
        u = np.array([cos(a), sin(a), 0])
        foot = origin * X + 0.191 * u + 0.085 * Z
        rod(foot, foot + 0.55 * Z, 0.0095, brass)
        for z, r, h, m in [
            (0.022, 0.021, 0.044, enamel),
            (0.065, 0.014, 0.051, navy),
            (0.096, 0.015, 0.006, steel),
            (0.492, 0.013, 0.067, navy),
            (0.461, 0.016, 0.006, gold),
            (0.526, 0.019, 0.018, brass),
        ]:
            disc(foot + Z * z, r, h, m, axis=Z)
    ring(origin, 0.202, 0.03, 0.021, enamel, axis=Z)
    for z in [-0.016, 0.016]:
        ring(origin + Z * z, 0.204, 0.004, 0.022, gold, axis=Z)
    ring(origin, 0.203, 0.002, 0.002, brass, axis=Z)
    for a in np.arange(32) * TAU / 32:
        fastener(origin + 0.193 * (X * cos(a) + Y * sin(a)) + 0.019 * Z, Z, 0.0048)
    # Slender, open birdcage. The front is open to see the elastic figure.
    p = 0.312 * X
    for a in np.deg2rad([14, 50, 90, 130, 166]):
        base = p + 0.158 * (X * cos(a) + Y * sin(a))
        rod(base + 0.09 * Z, base + 0.854 * Z, 0.0046, brass)
        tube(bez(base + 0.852 * Z, base + 0.98 * Z, p + 0.99 * Z, p + 1.01 * Z), 0.0046, gold)
        for z in (0.099, 0.413, 0.852):
            disc(base + Z * z, 0.009, 0.019, navy, axis=Z)
            disc(base + Z * (z + 0.012), 0.009, 0.005, gold, axis=Z)
    arc = np.linspace(np.deg2rad(14), np.deg2rad(166), 72)
    path = p + np.column_stack([0.158 * np.cos(arc), 0.158 * np.sin(arc), arc * 0 + 0.852])
    tube(path, 0.009, brass)
    tube(path - 0.011 * Z, 0.003, navy)
    disc(p + 1.002 * Z, 0.023, 0.022, navy, axis=Z)
    disc(p + 1.012 * Z, 0.026, 0.008, gold, axis=Z)
    torus(p + 1.04 * Z, 0.025, 0.004, brass, n=48)


def bird(d, pos):
    # The foam surface uses the tet boundary. Details follow nearby simulated nodes.
    rest = d["toy"]
    playback("Bluebird", pos[:, :-1], d["tri"], blue, 2)

    def anchor(name, p):
        ob = empty(name)
        w = 1 / (0.00018 + np.sum((rest - p) ** 2, axis=1)) ** 2.5
        w[-1] = 0
        path = (w / w.sum()) @ (pos - rest) + p
        for i, v in enumerate(path):
            ob.location = v
            key(ob, i + 1, "location")
        return ob

    belly = anchor("Ivory bib", np.array([0, -0.052, 0.084]))
    ball(O, (0.071, 0.031, 0.065), ivory, belly)
    for s in (-1, 1):
        wing = anchor("Wing", np.array([s * 0.095, 0.003, 0.093]))
        ball(O, (0.025, 0.058, 0.056), aqua, wing)
        for j in range(3):
            ball([0.011 * s, 0.021 * (j - 1), -0.013], (0.013, 0.016, 0.041), blue, wing)
        eye = anchor("Eye", np.array([s * 0.042, -0.067, 0.132]))
        ball(O, (0.025, 0.014, 0.026), ivory, eye)
        ball([-0.002, -0.009, 0], (0.016, 0.01, 0.017), black, eye)
        ball([-0.007, -0.018, 0.006], 0.0048, ivory, eye)
        blush = anchor("Cheek", np.array([s * 0.059, -0.064, 0.104]))
        ball(O, (0.012, 0.004, 0.006), cheek, blush)
    beak = anchor("Bill", np.array([0, -0.08, 0.111]))
    ball(-0.005 * Y, (0.023, 0.024, 0.009), orange, beak)
    ball(-0.006 * Y + 0.008 * Z, (0.025, 0.027, 0.009), gold, beak)
    crown = anchor("Crest", np.array([0, 0, 0.185]))
    for j in range(3):
        v = np.array([0.019 * (j - 1), 0.01, 0.028 + (j % 2) * 0.012])
        rod(O, v, [0.012, 0.007], aqua, crown)
        ball(v, 0.008, aqua, crown)


def build(d):
    chassis(d)
    for i, path in enumerate(d["poses"].transpose(1, 0, 2)):
        ob = empty(["Input rack", "Wheel I", "Wheel II", "Wheel III", "Wheel IV", "Perch"][i])
        ob.rotation_mode = "QUATERNION"
        if i in (0, 5):
            rack_body(ob, (-1 if i == 0 else 1))
        else:
            wheelwork(ob, int(d["teeth"][i - 1]), i - 1)
        for k, q in enumerate(path):
            ob.location = q[:3] + lift
            ob.rotation_quaternion = Quaternion(q[[6, 3, 4, 5]].tolist())
            key(ob, k + 1, "location", "rotation_quaternion")
    p = d["nodes"] + lift
    n = len(d["toy"])
    skin = playback("Silk drum", p[:, :-n], d["faces"], silk)
    skin.data.materials.append(gold)
    for f in skin.data.polygons:
        if f.index // 96 in (1, 8):
            f.material_index = 1
    skin.modifiers.new("Hem", "SOLIDIFY").thickness = 0.001
    bird(d, p[:, -n:])
    studio(1.35)
    return 121, [
        camera("The songbird", (-0.029, 0, 0.516), (-0.97, -3.18, 1.66), 55),
        camera("The diaphragm", (-0.215, 0, 0.505), (-0.56, -1.37, 1.54), 76),
    ]
