import json
import tempfile
import unittest
from pathlib import Path

import cv2 as cv
import numpy as np

from examples.generate import example
from garment_measure import Camera, Rejected, inspect
from garment_measure.camera import board_points, calibrate, from_folder

cv.setNumThreads(2)
K = np.array([[1370.0, 0, 800], [0, 1380.0, 600], [0, 0, 1.0]])
D = np.array([-0.12, 0.045, 0.0005, -0.001, 0.0])
WH = (1600, 1200)


def poses(n):
    rng = np.random.default_rng(42)
    obj = board_points(24)
    obj -= obj.mean(axis=0)
    count = 0
    for _ in range(1000):
        r = rng.uniform([-0.52, -0.65, -0.4], [0.52, 0.65, 0.4])
        t = rng.uniform([-196, -140, 350], [196, 140, 600])
        px = cv.projectPoints(obj, r, t, K, D)[0]
        if np.all(px > 70) and np.all(px < [1530, 1130]):
            yield px, r, t
            count += 1
        if count == n:
            return


def synthetic_boards(folder, n=16):
    cols, rows = np.meshgrid(np.arange(10), np.arange(7))
    pixels = cv.resize(
        ((cols + rows) % 2).astype("uint8") * 255, (1000, 700), interpolation=cv.INTER_NEAREST
    )
    border = np.float32([[-120, -84, 0], [120, -84, 0], [120, 84, 0], [-120, 84, 0]])
    maps = cv.initInverseRectificationMap(K, D, np.eye(3), K, WH, cv.CV_32FC1)
    for i, (_, r, t) in enumerate(poses(n)):
        dest = cv.projectPoints(border, r, t, K, None)[0].reshape(-1, 2)
        h = cv.getPerspectiveTransform(np.float32([[0, 0], [1000, 0], [1000, 700], [0, 700]]), dest)
        ideal = cv.warpPerspective(pixels, h, WH, borderValue=255)
        distorted = cv.remap(ideal, *maps, interpolation=cv.INTER_LINEAR, borderValue=255)
        cv.imencode(".png", distorted)[1].tofile(str(folder / f"board-{i:02}.png"))


class CameraTests(unittest.TestCase):
    def test_exact_camera_recovery(self):
        corners = [p for p, _, _ in poses(18)]
        profile, errors = calibrate(corners, WH)
        np.testing.assert_allclose(profile.matrix, K, atol=0.01)
        np.testing.assert_allclose(profile.distortion, D, atol=0.001)
        self.assertLess(max(errors), 0.001)

    def test_folder_to_profile(self):
        with tempfile.TemporaryDirectory() as work:
            folder = Path(work)
            synthetic_boards(folder)
            (folder / "duplicate.png").write_bytes((folder / "board-00.png").read_bytes())
            profile, errors, skipped = from_folder(folder)
            self.assertGreaterEqual(len(errors), 12)
            self.assertIn("duplicate.png", skipped)
            self.assertLess(profile.rms_px, 0.6)
            np.testing.assert_allclose(profile.matrix, K, atol=12)
            file = folder / "camera.json"
            file.write_text(json.dumps(profile.as_dict()))
            np.testing.assert_equal(Camera.load(file).matrix, profile.matrix)

    def test_distorted_photo_and_endpoints_share_one_frame(self):
        image, lines = example()
        k = np.array([[1300.0, 0, 840], [0, 1310.0, 840], [0, 0, 1.0]])
        d = np.array([-0.18, 0.04, 0.0006, -0.0009, 0.0])
        size = image.shape[1::-1]
        maps = cv.initInverseRectificationMap(k, d, np.eye(3), k, size, cv.CV_32FC1)
        distorted = cv.remap(image, *maps, interpolation=cv.INTER_LINEAR)
        xy = (lines.reshape(-1, 2) - k[:2, 2]) / k.diagonal()[:2]
        xyz = np.column_stack((xy, np.ones(len(xy))))
        observed = cv.projectPoints(xyz, np.zeros(3), np.zeros(3), k, d)[0]
        camera = Camera(size, k, d, 0.23)
        with self.assertRaises(Rejected):
            inspect(distorted)
        model = inspect(distorted, camera=camera)
        result = model.report(observed.reshape(-1, 4))
        np.testing.assert_allclose(result["estimates_cm"], [48, 68], atol=0.7)
        self.assertEqual(result["camera_rms_px"], 0.23)
        # Re-detect the corrected image to check the visual warp independently.
        overhead = inspect(model.overhead())
        again = overhead.report(result["lines_overhead_px"])
        np.testing.assert_allclose(again["estimates_cm"], [48, 68], atol=0.9)

    def test_strong_geometry_and_profile_pass_without_a_warning(self):
        image, lines = example()
        larger = cv.resize(image, None, fx=1.3, fy=1.3)
        k = np.array([[1700.0, 0, 1092], [0, 1700.0, 1092], [0, 0, 1.0]])
        camera = Camera(larger.shape[1::-1], k, np.zeros(5), 0.21)
        model = inspect(larger, camera=camera)
        result = model.report(lines * 1.3)
        self.assertEqual(result["confidence"], "good")
        self.assertEqual(result["warnings"], [])
        self.assertEqual(len(result["centers_px"]), 4)
        np.testing.assert_allclose(
            camera.original(camera.points(lines.reshape(-1, 2))), lines.reshape(-1, 2), atol=1e-5
        )

    def test_bad_calibration_and_resolution_are_rejected(self):
        for k, d, rms in [
            (K, D, 1.5),
            (K, D, np.nan),
            (K, D[:3], 0.1),
            (K, D * 100, 0.1),
            (np.eye(3), D, 0.1),
        ]:
            with self.assertRaises(Rejected):
                Camera(WH, k, d, rms)
        with self.assertRaises(Rejected):
            inspect(example()[0], camera=Camera(WH, K, D, 0.2))
        corners = [p for p, _, _ in poses(4)]
        with self.assertRaises(Rejected):
            calibrate(corners, WH)
        with self.assertRaises(Rejected):
            calibrate([corners[0]] * 12, WH)
