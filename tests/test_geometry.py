import itertools
import unittest

import cv2 as cv
import numpy as np

from examples.generate import LANDMARKS, LOCATIONS, TARGET
from garment_measure.geometry import UNIT, Rejected, fit_plane, project

cv.setNumThreads(2)


def rotated_squares(angles):
    c, s = np.cos(angles), np.sin(angles)
    rot = np.array([[c, -s], [s, c]]).transpose(2, 0, 1)
    return 70 * (UNIT @ rot) + np.array(LOCATIONS)[:, None, :]


class GeometryTests(unittest.TestCase):
    def setUp(self):
        self.plane = fit_plane(rotated_squares([1, 2, 3, 4]))

    def test_exact_projective_recovery_from_independent_squares(self):
        rng = np.random.default_rng(42)
        src = np.float32([[0, 0], [1100, 0], [1100, 1100], [0, 1100]])
        for order in itertools.permutations(range(4)):
            with self.subTest(order=order):
                squares = rotated_squares(rng.uniform(0, 2 * np.pi, 4))
                corners = TARGET + rng.uniform(-60, 60, TARGET.shape).astype("float32")
                h = cv.getPerspectiveTransform(src, corners)
                view = project(h, squares[list(order)])
                fit = fit_plane(view)
                xy = project(fit.to_mm, project(h, LANDMARKS))
                result, sensitivity = fit.distances(xy)
                np.testing.assert_allclose(result, [480.0, 680.0], atol=1e-4)
                self.assertLess(float(sensitivity.max()), 1e-6)

    def test_small_corner_noise(self):
        rng = np.random.default_rng(108)
        h = np.array([[1.1, -0.06, 190], [0.01, 1.35, 101], [-0.00019, 0.00028, 1]])
        for _ in range(10):
            xy = project(h, rotated_squares(rng.uniform(0, 6, 4)))
            noisy = xy + rng.normal(0, 0.22, xy.shape)
            plane = fit_plane(noisy)
            distances, _ = plane.distances(project(plane.to_mm, project(h, LANDMARKS)))
            np.testing.assert_allclose(distances, [480, 680], atol=6)

    def test_bad_layouts(self):
        xs = rotated_squares([0] * 4)
        for side in [0, -3, np.nan, np.inf, 0.003]:
            with self.assertRaises(Rejected):
                fit_plane(xs, side)
        for invalid in [xs[:3], xs / 3, xs[:, ::-1], xs * [1, 3], xs * [12, 1]]:
            with self.assertRaises(Rejected):
                fit_plane(invalid)
        for center in [(500, 650), (120, 110)]:
            shuffled = xs.copy()
            shuffled[1] = center + UNIT * 70
            with self.assertRaises(Rejected):
                fit_plane(shuffled)

    def test_one_inconsistent_corner(self):
        bad = rotated_squares([1, 2, 3, 4])
        bad[1, 2, 0] += 9
        with self.assertRaises(Rejected):
            fit_plane(bad)

    def test_differing_physical_sizes(self):
        mismatched = rotated_squares([0.3, 0.7, 1.2, 2.2])
        mismatched[2] = LOCATIONS[2] + UNIT * 76
        with self.assertRaises(Rejected):
            fit_plane(mismatched)

    def test_distance_guard(self):
        for points in [[[0, 0], [1, 1]], [[0, 0], [900, 0]], [[0, 0], [np.nan, 0]]]:
            with self.assertRaises(Rejected):
                self.plane.distances(points)
        self.plane.alternatives[1] = np.diag([1.05, 1.0, 1.0])
        with self.assertRaisesRegex(Rejected, "2%"):
            self.plane.distances([[0, 0], [250, 0]])
