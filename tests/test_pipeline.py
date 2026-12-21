import itertools
import json
import tempfile
import unittest
from contextlib import redirect_stderr, redirect_stdout
from io import StringIO
from pathlib import Path

import cv2 as cv
import numpy as np

from examples.generate import example
from garment_measure import IDS, Rejected, inspect, measure, read_image
from garment_measure.cli import main

cv.setNumThreads(2)
ROOT = Path(__file__).resolve().parents[1]
DEMO = ROOT / "examples/angled.png"


class PhotoTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.image = read_image(DEMO)
        cls.lines = [[550, 574, 1138, 618], [659, 293, 629, 1119]]

    def test_real_detector_all_id_permutations_and_rotations(self):
        for i, ids in enumerate(itertools.permutations(IDS)):
            with self.subTest(ids=ids):
                image, lines = example(ids=ids, rotations=np.array([0, 49, 100, 171]) + 13 * i)
                report = measure(image, lines)
                np.testing.assert_allclose(report["estimates_cm"], [48, 68], atol=0.7)
                self.assertEqual(len(report["undistorted_corners_px"]), 4)
                self.assertEqual(report["confidence"], "review")

    def test_original_and_overhead_endpoints_match(self):
        model = inspect(self.image)
        original = model.report(self.lines)
        other = model.report(original["lines_overhead_px"], "overhead")
        self.assertEqual(original["estimates_cm"], other["estimates_cm"])
        np.testing.assert_allclose(original["estimates_cm"], [48, 68], atol=0.6)
        self.assertEqual(model.overhead().shape[1::-1], model.output_wh)
        self.assertEqual(model.report()["estimates_cm"], [])
        self.assertTrue(original["warnings"])
        self.assertEqual(original["ids"], list(IDS))

    def test_grayscale_and_overriding_marker_size(self):
        gray = cv.cvtColor(self.image, cv.COLOR_BGR2GRAY)
        result = measure(gray, self.lines, 35)
        np.testing.assert_allclose(result["estimates_cm"], [24, 34], atol=0.3)

    def test_missing_duplicate_and_bad_markers(self):
        for params in [
            {"ids": [None, 10, 13, 23]},
            {"ids": [7, 7, 13, 23]},
            {"offsets": [0, 0, 6, 0]},
        ]:
            with self.assertRaises(Rejected):
                inspect(example(**params)[0])
        for bad in (
            None,
            np.zeros((720, 1280), np.uint8),
            cv.resize(self.image, (600, 600)),
            self.image // 7 + 100,
            cv.GaussianBlur(self.image, (35, 35), 6),
        ):
            with self.assertRaises(Rejected):
                inspect(bad)

    def test_invalid_points(self):
        model = inspect(self.image)
        for line in (
            [0, 0, 250, 250],
            [400, 400, 400, 400],
            [800, 900, 1680, 1680],
            [np.inf, 570, 600, 500],
        ):
            with self.assertRaises(Rejected):
                model.report([line])

    def run_cli(self, *args):
        out, err = StringIO(), StringIO()
        with redirect_stdout(out), redirect_stderr(err):
            code = main(list(map(str, args)))
        return code, out.getvalue(), err.getvalue()

    def test_output_is_complete_private_and_non_overwriting(self):
        with tempfile.TemporaryDirectory() as work:
            folder = Path(work) / "Mäßprobe"
            args = [
                DEMO,
                "--out",
                folder,
                "--line",
                *self.lines[0],
                "--reference",
                *self.lines[1],
                68,
            ]
            code, out, err = self.run_cli(*args)
            self.assertEqual(code, 0, err)
            report = json.loads(out)
            self.assertEqual(json.loads((folder / "report.json").read_text()), report)
            self.assertEqual(len(report["references"]), 1)
            html = (folder / "measure.html").read_text(encoding="utf-8")
            self.assertNotIn("__REPORT__", html)
            self.assertNotIn("__ALTERNATIVES__", html)
            self.assertNotIn(str(DEMO), html)
            self.assertTrue((folder / "overhead.png").stat().st_size > 10000)
            self.assertEqual(self.run_cli(*args)[0], 2)
            self.assertEqual((folder / "measure.html").read_text(encoding="utf-8"), html)

    def test_rejection_has_no_estimates_or_output(self):
        with tempfile.TemporaryDirectory() as work:
            folder = Path(work) / "reject"
            for args in [
                [DEMO, "--reference", *self.lines[0], 42],
                [DEMO, "--reference", *self.lines[0], 4],
                [DEMO, "--line", 1, 2, 4, 6],
                [DEMO, "--side-mm", "nan"],
                [DEMO, "--camera", "does-not-exist.json"],
                [folder / "absent.jpg"],
            ]:
                code, out, err = self.run_cli(*args, "--out", folder)
                self.assertEqual(code, 2)
                self.assertEqual(out, "")
                self.assertEqual(json.loads(err)["status"], "rejected")
                self.assertFalse(folder.exists())
