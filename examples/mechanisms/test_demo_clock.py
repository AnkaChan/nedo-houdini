"""Regression tests for the integration cadence on a CUDA device."""

import os
import unittest
from unittest.mock import patch

import warp as wp

from demo_clock import FPS, FrameStepper, rate


@wp.kernel
def increment(src: wp.array[int], dst: wp.array[int]):
    dst[0] = src[0] + 1


class ClockTests(unittest.TestCase):
    def test_allowed_rates(self):
        for hz in [300, 600]:
            with patch.dict(os.environ, {"NEDO_HZ": str(hz)}):
                self.assertEqual(rate(), hz)
                self.assertEqual(FPS, 60)
                self.assertEqual(hz % FPS, 0)
        for hz in (0, 299, 360, 601, 1200):
            with (
                patch.dict(os.environ, {"NEDO_HZ": str(hz)}),
                self.assertRaises(ValueError),
            ):
                rate()

    @unittest.skipUnless(wp.is_cuda_available(), "CUDA graph test")
    def test_first_frame_and_replay(self):
        class State:
            def __init__(self):
                self.value = wp.zeros(1, dtype=int)

            def assign(self, other):
                wp.copy(self.value, other.value)

        def step(src, dst):
            wp.launch(increment, 1, [src.value, dst.value])

        with wp.ScopedDevice("cuda:0"):
            for hz in (300, 600):
                a, b = State(), State()
                clock = FrameStepper(step, a, b, hz)
                for frame in range(1, FPS + 1):
                    clock.advance()
                    self.assertEqual(a.value.numpy()[0], frame * (hz // FPS))
                a, b = State(), State()
                clock = FrameStepper(step, a, b, hz)
                warm = round(0.55 * hz)
                clock.advance_steps(warm)
                self.assertEqual(a.value.numpy()[0], warm)
                clock.advance()
                self.assertEqual(a.value.numpy()[0], warm + hz // FPS)
                clock.advance_steps(3)
                self.assertEqual(a.value.numpy()[0], warm + hz // FPS + 3)


if __name__ == "__main__":
    unittest.main()
