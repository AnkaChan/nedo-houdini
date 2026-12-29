"""Regression tests for the physical tape mesh and contact kernels."""

import unittest

import numpy as np
import warp as wp

from cinch import (
    SurfaceContacts,
    contact_response,
    edge_edge,
    midpoint,
    sleeve_contact,
    textile,
)
from cinch_check import crossings, finger_clearance, winding
from cinch_design import COLS, SAMPLES, STRIP, WIDTH, drawtape, liner


class DrawtapeTests(unittest.TestCase):
    def test_closed_surface_and_initial_route(self):
        x, t, links, rest, _ = drawtape()
        self.assertEqual(len(t), 2 * STRIP * (COLS - 1))
        self.assertEqual(len(links), len(rest))
        np.testing.assert_array_equal(np.unique(t), np.arange(len(x)))
        # Every boundary edge belongs to one of the two longitudinal hems.
        sides = np.sort(
            np.concatenate([t[:, [0, 1]], t[:, [1, 2]], t[:, [2, 0]]]), axis=1
        )
        edges, multiplicity = np.unique(sides, axis=0, return_counts=True)
        self.assertLessEqual(multiplicity.max(), 2)
        hem = edges[multiplicity == 1]
        self.assertEqual(len(hem), 2 * STRIP)
        np.testing.assert_array_equal(hem[:, 0] % COLS, hem[:, 1] % COLS)
        np.testing.assert_allclose(
            np.linalg.norm(x[::COLS] - x[COLS - 1 :: COLS], axis=1), WIDTH
        )
        bag, faces, *_ = liner()
        self.assertEqual(len(crossings(bag[faces], bag[faces], True)[0]), 0)
        for row in range(COLS):
            self.assertTrue(np.all(abs(winding(x[row::COLS], bag)) == 1))
        self.assertEqual(len(crossings(x[t], bag[faces])[0]), 0)
        self.assertEqual(len(crossings(x[t], x[t], True)[0]), 0)
        # Drive one edge across the wall without moving the middle row.
        x[60 * COLS, :2] *= 0.8
        self.assertGreater(len(crossings(x[t], bag[faces])[0]), 0)

    def test_finger_edge_cuts_corner(self):
        # All three tape nodes clear the finger. Their connecting edge crosses it.
        tri = np.array([[[-0.022, 0.0, 0.0], [0.022, 0.0, 0.0], [0.0, 0.025, 0.0]]])
        tips = np.zeros((16, 3))
        self.assertLess(finger_clearance(tri, tips), 0)
        tri[:, :, 2] += 0.012
        self.assertAlmostEqual(finger_clearance(tri, tips), 0.001)

    def test_edge_contact_and_reaction(self):
        # Interior edge contact with all four endpoints outside the contact skin.
        p = wp.array(
            [
                [-0.006, 0.0, 0.002],
                [0.006, 0.0, 0.002],
                [0.0, -0.006, 0.0],
                [0.0, 0.006, 0.0],
            ],
            dtype=wp.vec3,
        )
        e = wp.array([[0, 1], [2, 3]], dtype=wp.vec2i)
        mid = wp.empty(2, dtype=wp.vec3)
        wp.launch(midpoint, 2, [p, e, mid])
        grid = wp.HashGrid(8, 8, 8)
        grid.build(mid, 0.014)
        buf = [
            wp.zeros(2, dtype=int),
            wp.empty(2, dtype=wp.vec4i),
            wp.empty(2, dtype=wp.vec4),
            wp.empty(2, dtype=wp.vec3),
        ]
        wp.launch(edge_edge, 2, [grid.id, p, e, mid, 0, *buf])
        self.assertEqual(buf[0].numpy()[0], 1)
        forces = wp.zeros(4, dtype=wp.vec3)
        wp.launch(contact_response, 2, [p, p, 1 / 2880, forces, *buf])
        f = forces.numpy()
        np.testing.assert_allclose(f.sum(0), 0, atol=1.0e-6)
        np.testing.assert_allclose(np.cross(p.numpy(), f).sum(0), 0, atol=1.0e-6)
        self.assertTrue((f[:2, 2] > 0).all() and (f[2:, 2] < 0).all())

    @unittest.skipUnless(wp.is_cuda_available(), "CUDA graph test")
    def test_graph_replays_both_contact_queries(self):
        # Move the second triangle into contact after graph capture.
        # Both face and edge queries must observe the new geometry.
        x = np.array(
            [
                [-0.006, 0.0, 0.0],
                [0.006, 0.0, 0.0],
                [0.0, 0.008, 0.0],
                [0.0, -0.006, 0.002],
                [0.0, 0.006, 0.002],
                [0.006, 0.006, 0.002],
            ]
        )
        # Include a third face with a shared edge to exercise the hinge layout.
        x = np.vstack((x, [0.007, 0.008, 0.0]))
        faces = np.array([[0, 1, 2], [3, 4, 5], [2, 1, 6]], dtype="i")
        with wp.ScopedDevice("cuda:0"):
            data = SurfaceContacts(faces, len(x))
            pos = wp.array(x + [0.0, 0.0, 0.14], dtype=wp.vec3)
            data.detect(pos)
            with wp.ScopedCapture() as cap:
                data.detect(pos)
                data.detect(pos)

            def records():
                total, indices, weights, normals = data.contacts_buf
                n, overflow = total.numpy()
                self.assertFalse(overflow)
                return sorted(
                    tuple(row)
                    for row in np.column_stack(
                        [arr.numpy()[:n] for arr in (indices, weights, normals)]
                    )
                )

            for z in (0.002, 0.05, 0.0015):
                x[3:6, 2] = z
                pos.assign(x)
                wp.capture_launch(cap.graph)
                replay = records()
                data.detect(pos)
                self.assertEqual(replay, records())
                if z < 0.01:
                    self.assertTrue(any(row[:4] == (0, 1, 3, 4) for row in replay))
                    self.assertTrue(any(row[:4] == (4, 0, 1, 2) for row in replay))
                else:
                    self.assertFalse(replay)

    def test_transverse_restore(self):
        x, _, edges, rest, weights = drawtape()
        # Perturb just one edge particle. It must load its transverse neighbor.
        direction = (x[0] - x[1]) / np.linalg.norm(x[0] - x[1])
        x[0] += 0.001 * direction
        p = wp.array(x, dtype=wp.vec3)
        f = wp.zeros(len(x), dtype=wp.vec3)
        wp.launch(
            textile,
            len(edges),
            [
                p,
                p,
                0.001,
                wp.array(edges, dtype=wp.vec2i),
                wp.array(rest, dtype=float),
                wp.array(weights, dtype=float),
                900.0,
                f,
            ],
        )
        force = f.numpy()
        self.assertLess(np.dot(force[0], direction), -0.5)
        self.assertGreater(np.dot(force[1], direction), 0.5)
        np.testing.assert_allclose(force.sum(axis=0), 0, atol=2.0e-5)

    def test_midpoint_load(self):
        # The endpoints miss a small triangle. Only the edge midpoint contacts it.
        x = np.ones((3 + SAMPLES, 3))
        x[:3] = [[-0.0005, -0.001, 0.0], [0.0005, -0.001, 0.0], [0.0, 0.001, 0.0]]
        x[3] = [-0.004, 0, 0.002]
        x[3 + COLS] = [0.004, 0, 0.002]
        p = wp.array(x, dtype=wp.vec3)
        face = wp.array([[0, 1, 2]], dtype=wp.vec3i)
        grid = wp.HashGrid(8, 8, 8)
        cent = wp.array([x[:3].mean(axis=0)], dtype=wp.vec3)
        grid.build(cent, 0.019)
        f = wp.zeros(len(x), dtype=wp.vec3)
        pressure = wp.zeros(5, dtype=float)
        wp.launch(
            sleeve_contact,
            SAMPLES + 1,
            [grid.id, face, p, p, 0.001, 3, f, 0.016, 380.0, pressure],
        )
        force = f.numpy()
        self.assertGreater(force[3, 2], 0.0)
        np.testing.assert_allclose(force[3], force[3 + COLS])
        np.testing.assert_allclose(force.sum(axis=0), 0, atol=1.0e-6)

    def test_opposing_ply(self):
        # The approaching vertex is near the interior but beyond the contact
        # radius of each individual vertex of the opposite face.
        x = np.zeros((18, 3))
        x[0] = [0.0, 0.0, 0.002]
        x[15:] = [[-0.005, -0.004, 0.0], [0.005, -0.004, 0.0], [0.0, 0.006, 0.0]]
        p = wp.array(x, dtype=wp.vec3)
        faces = wp.array([[15, 16, 17]], dtype=wp.vec3i)
        grid = wp.HashGrid(8, 8, 8)
        cent = wp.array([x[15:].mean(axis=0)], dtype=wp.vec3)
        grid.build(cent, 0.019)
        f = wp.zeros(len(x), dtype=wp.vec3)
        pressure = wp.zeros(5, dtype=float)
        wp.launch(
            sleeve_contact,
            1,
            [grid.id, faces, p, p, 0.001, 0, f, 0.016, 480.0, pressure],
        )
        force = f.numpy()
        self.assertGreater(force[0, 2], 0)
        self.assertTrue(np.all(force[15:, 2] < 0))
        np.testing.assert_allclose(force.sum(axis=0), 0, atol=1.0e-6)


if __name__ == "__main__":
    unittest.main()
