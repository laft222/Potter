import unittest

import numpy as np

from plotter.phase31.graph import Skeleton
from plotter.phase31.metrics import Target
from plotter.phase33.evaluate import measure, topology
from plotter.phase33.reconstruct import connect, curve, native_geometry


class ReconstructionTests(unittest.TestCase):
    def test_crossing_connects_opposite_edges_without_duplicate_segments(self):
        mask = np.zeros((25, 25), dtype=bool)
        mask[12, 3:22] = True
        mask[3:22, 12] = True
        graph = Skeleton.from_mask(mask)
        routes, decisions = connect(
            graph, np.ones(len(graph.points)), range(len(graph.edges))
        )
        self.assertEqual(len(routes), 2)
        self.assertEqual(sorted(abs(i) for _, ids in routes for i in ids), [1, 2, 3, 4])
        self.assertEqual([d["status"] for d in decisions], ["linked", "linked"])
        for path, _ in routes:
            self.assertTrue(any(np.ptp(path, axis=0) == 0))

    def test_disconnected_dot_and_loop_are_preserved(self):
        mask = np.zeros((25, 25), dtype=bool)
        mask[2, 2] = True
        mask[6:19, [6, 18]] = True
        mask[[6, 18], 6:19] = True
        options = {"branch_radius_ratio": 4}
        _, _, removed, methods = native_geometry(mask, options, None, np.eye(3))
        self.assertFalse(removed)
        for key in "BCDE":
            paths = [p for p, _ in methods[key][0]]
            self.assertEqual(sorted(len(p) == 1 for p in paths), [False, True])
            loop = max(paths, key=len)
            np.testing.assert_array_equal(loop[0], loop[-1])

    def test_short_thin_branch_is_removed_only_at_a_thick_junction(self):
        mask = np.zeros((15, 15), dtype=bool)
        mask[7, 2:13] = True
        mask[6, 7] = True
        graph = Skeleton.from_mask(mask)
        radii = np.ones(len(graph.points))
        radii[graph.degree == 3] = 2
        from plotter.phase33.reconstruct import prune

        selected = prune(graph, radii, 0.85)
        self.assertEqual(len(selected), 1)
        self.assertEqual(len(graph.edges[selected.pop()]), 2)

    def test_fitted_path_keeps_endpoints_and_curve_fallback_is_finite(self):
        ink = np.ones((5, 5), dtype=bool)
        path = np.array([[0.5, 0.5], [1.5, 0.5], [1.5, 1.5], [2.5, 2.5]])
        cubics, rejected = curve(path, ink, 0.01)
        np.testing.assert_allclose(cubics[0, 0], path[0])
        np.testing.assert_allclose(cubics[-1, -1], path[-1])
        self.assertGreater(rejected, 0)
        self.assertTrue(np.isfinite(cubics).all())

    def test_raster_topology_handles_pillow_ink_and_empty_predictions(self):
        ink = np.zeros((7, 9), dtype=bool)
        ink[3, 1:8] = True
        target = Target(ink, ink, ink, np.where(ink, 0, 255))
        line = np.column_stack((np.arange(1, 8) + 0.5, [3.5] * 7))
        expected = topology(ink)
        full, _ = measure(target, [line], line[[0, -1]], target.ink_shape, 0, expected)
        empty, _ = measure(target, [], line[[0, -1]], target.ink_shape, 0, expected)
        self.assertEqual(full["ink_iou"], 1)
        self.assertEqual(full["raster_cycles"], 0)
        self.assertEqual(empty["ink_missing"], 1)
