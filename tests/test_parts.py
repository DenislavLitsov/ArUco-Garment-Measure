"""Check the supplied physical kit independently of the ideal marker generator."""

import hashlib
import math
import re
import struct
import unittest
import zipfile
from pathlib import Path

import cv2 as cv
import numpy as np

from garment_measure import IDS, inspect

PARTS = Path(__file__).resolve().parents[1] / "parts"
TRI = np.dtype([("normal", "3f4"), ("vertices", "(3,3)f4"), ("attributes", "u2")])


def read_stl(file):
    data = file.read_bytes()
    rows = struct.unpack_from("<I", data, 80)[0]
    if len(data) != 84 + 50 * rows:
        raise ValueError(f"Bad STL size in {file}")
    return np.frombuffer(data, dtype=TRI, offset=84)["vertices"]


def top_view(file):
    tris = read_stl(file)
    z = tris[..., 2].max()
    size = int(round(10 * tris[..., :2].max()))
    raster = np.full((size + 240, size + 240), 255, np.uint8)
    for tri in tris[np.all(tris[..., 2] == z, axis=1)]:
        xy = tri[:, :2] * [10, -10] + [120, size + 120]
        cv.fillConvexPoly(raster, np.rint(xy).astype("int32"), 0)
    return raster


class PartTests(unittest.TestCase):
    def test_sliced_models_and_machine(self):
        packages = list(PARTS.rglob("*.3mf"))
        self.assertEqual(len(packages), 6)
        for file in packages:
            with self.subTest(file=file.name):
                code = file.with_suffix(".gcode").read_bytes()
                with zipfile.ZipFile(file) as package:
                    self.assertIsNone(package.testzip())
                    self.assertEqual(package.read("Metadata/plate_1.gcode"), code)
                    for member in package.namelist():
                        self.assertIsNone(
                            re.search(
                                rb"(?i)\b[A-Z]:[\\/]|/users/|/home/|password|api[_-]?key|print_host",
                                package.read(member),
                            )
                        )
                text = code.decode("utf-8")
                for required in (
                    "; printer_settings_id = Elegoo Neptune 4 Plus 0.4 nozzle",
                    "; filament_type = PLA",
                    "; layer_height = 0.2",
                    "; curr_bed_type = Textured PEI Plate",
                    "M190 S60",
                    "M109 S220",
                ):
                    self.assertIn(required, text)
                vertices = read_stl(file.with_suffix(".stl"))
                layers = int(re.search(r"; total layer number: (\d+)", text).group(1))
                self.assertAlmostEqual(layers * 0.2, float(vertices[:, :, 2].max()), places=5)
                self.assertAlmostEqual(float(vertices[:, :, 2].min()), 0.0)
                # These specific exports are absolute XY, including the purge and park moves.
                # This is a bounds sanity check, not a simulator or universal G-code parser.
                self.assertNotRegex(text, r"(?m)^G91\b")
                x = y = 0
                for row in text.splitlines():
                    if not row.startswith(("G0 ", "G1 ", "G2 ", "G3 ")):
                        continue
                    values = {
                        k: float(v)
                        for k, v in re.findall(r"([XYIJ])(-?[0-9.]+)", row.partition(";")[0])
                    }
                    end_x, end_y = values.get("X", x), values.get("Y", y)
                    if row.startswith(("G2 ", "G3 ")):
                        # The center of a short, large-radius arc can be off the
                        # bed. Check the extrema along the actual directed sweep.
                        cx, cy = x + values["I"], y + values["J"]
                        radius = math.hypot(values["I"], values["J"])
                        self.assertAlmostEqual(
                            radius, math.hypot(end_x - cx, end_y - cy), delta=0.01, msg=row
                        )
                        start = math.atan2(y - cy, x - cx)
                        end = math.atan2(end_y - cy, end_x - cx)
                        direction = 1 if row.startswith("G3 ") else -1
                        sweep = (direction * (end - start)) % math.tau or math.tau
                        for a in (0, math.pi / 2, math.pi, 3 * math.pi / 2):
                            if (direction * (a - start)) % math.tau <= sweep:
                                self.assertTrue(0 <= cx + radius * math.cos(a) <= 325, row)
                                self.assertTrue(0 <= cy + radius * math.sin(a) <= 325, row)
                    x, y = end_x, end_y
                    self.assertTrue(0 <= x <= 325 and 0 <= y <= 325, row)

    def test_stencils_decode(self):
        detector = cv.aruco.ArucoDetector(cv.aruco.getPredefinedDictionary(cv.aruco.DICT_4X4_50))
        for tag in IDS:
            part = PARTS / "black" / f"aruco{tag}.stl"
            size = np.ptp(read_stl(part), axis=(0, 1))
            np.testing.assert_allclose(size, [70, 70, 1.6])
            ids = detector.detectMarkers(top_view(part))[1]
            self.assertEqual(ids.ravel().tolist(), [tag])
        inspection = inspect(top_view(PARTS / "black/markers-4.stl"))
        self.assertEqual(inspection.report()["ids"], list(IDS))

    def test_recess_and_clearance(self):
        v = read_stl(PARTS / "recessed/tray-1.stl").reshape(-1, 3)
        np.testing.assert_allclose(np.unique(v[:, 2]), [0, 0.8, 2.4])
        np.testing.assert_allclose(np.ptp(v, axis=0), [96, 96, 2.4])
        floor = v[np.isclose(v[:, 2], 0.8)]
        np.testing.assert_allclose(floor.min(axis=0), [12.6, 12.6, 0.8])
        np.testing.assert_allclose(floor.max(axis=0), [83.4, 83.4, 0.8])

    def test_manifest(self):
        expected = (
            set(PARTS.rglob("*.gcode")) | set(PARTS.rglob("*.3mf")) | set(PARTS.rglob("*.stl"))
        )
        found = set()
        for row in (PARTS / "SHA256SUMS").read_text().splitlines():
            digest, name = row.split("  ")
            file = PARTS / name
            self.assertIn(file, expected)
            self.assertEqual(hashlib.sha256(file.read_bytes()).hexdigest(), digest)
            found.add(file)
        self.assertEqual(expected, found)
