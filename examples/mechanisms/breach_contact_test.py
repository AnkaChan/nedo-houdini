"""Small checks of the force law used by the flume."""

import numpy as np
import warp as wp

from breach import DG, KN, KT, MU, RATE, contact, grain_contact


@wp.kernel
def exercise(result: wp.array[wp.vec3]):
    dt = 1.0 / float(RATE)
    # Set a small tangential preload, then bring the grain to rest.
    distance = wp.vec3(0.0, 0.0, DG - 0.0002)
    xi, _force = contact(distance, wp.vec3(0.01, 0.0, 0.0), wp.vec3(0.0), dt)
    rest, force = contact(distance, wp.vec3(0.0), xi, dt)
    result[0] = rest
    result[1] = force
    # Shear beyond the Coulomb limit. Both orientations must agree.
    s, slide = contact(distance, wp.vec3(2.0, 0.0, 0.0), rest, dt)
    result[2] = s
    result[3] = slide
    _other, opposite = contact(-distance, wp.vec3(-2.0, 0.0, 0.0), -rest, dt)
    result[4] = opposite
    # An open contact carries no history into a new contact.
    released, free = contact(distance * 1.1, wp.vec3(0.0), s, dt)
    result[5] = released
    result[6] = free
    _again, new_load = contact(distance, wp.vec3(0.0), released, dt)
    result[7] = new_load


def test_grain_pair():
    result = wp.empty(8, dtype=wp.vec3, device="cpu")
    wp.launch(exercise, 1, [result], device="cpu")
    x, held, s, slide, other, released, free, new = result.numpy()
    np.testing.assert_allclose(x, [0.01 / RATE, 0.0, 0.0], rtol=1.0e-5)
    np.testing.assert_allclose(held[0], -KT * x[0], rtol=1.0e-5)
    assert 0.0 < -held[0] < MU * held[2]
    np.testing.assert_allclose(-slide[0], MU * slide[2], rtol=1.0e-5)
    np.testing.assert_allclose(s[0] * KT, MU * slide[2], rtol=1.0e-5)
    np.testing.assert_allclose(other, -slide, atol=1.0e-6)
    assert not released.any() and not free.any()
    np.testing.assert_allclose(new[:2], 0.0, atol=1.0e-6)


@wp.kernel
def compress(result: wp.array[wp.vec3]):
    # Compare loading and unloading forces at the same penetration.
    dt = 1.0 / float(RATE)
    zero = wp.vec3(0.0)
    point = wp.vec3(0.0, 0.0, DG - 0.0013)
    deep = wp.vec3(0.0, 0.0, DG - 0.0022)
    a, load = grain_contact(point, zero, wp.vec4(0.0), dt)
    b, peak = grain_contact(deep, zero, a, dt)
    c, unload = grain_contact(point, zero, b, dt)
    d, open_force = grain_contact(wp.vec3(0.0, 0.0, DG + 0.001), zero, c, dt)
    _e, reload_force = grain_contact(point, zero, d, dt)
    result[0] = load
    result[1] = peak
    result[2] = unload
    result[3] = open_force
    result[4] = reload_force


def test_compaction():
    states = wp.empty(5, dtype=wp.vec3, device="cpu")
    wp.launch(compress, 1, [states], device="cpu")
    loading, peak, unloading, opened, reload = states.numpy()
    assert 0 < unloading[2] < loading[2] < peak[2] < KN * 0.0022
    assert not opened.any()
    np.testing.assert_allclose(loading, reload)


if __name__ == "__main__":
    test_compaction()
    test_grain_pair()
    print("PASS preload, friction limit, force symmetry, release and recontact")
