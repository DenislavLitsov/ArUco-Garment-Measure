"""Calibrate and apply a pinhole camera profile in the displayed photo orientation."""

import json
from dataclasses import dataclass
from pathlib import Path

import cv2 as cv
import numpy as np

from .geometry import Rejected

PATTERN = (9, 6)  # interior corners of a 10 by 7 board
MIN_VIEWS = 12
SCHEMA = "garment-camera-v1"


def read_image(path, gray=False):
    data = Path(path).read_bytes()
    if not data:
        raise Rejected(f"Empty photo: {Path(path).name}")
    flag = cv.IMREAD_GRAYSCALE if gray else cv.IMREAD_COLOR
    image = cv.imdecode(np.frombuffer(data, np.uint8), flag)
    if image is None:
        raise Rejected(f"Cannot decode {Path(path).name}. Try a full-resolution JPEG or PNG.")
    return image


@dataclass
class Camera:
    image_wh: tuple
    matrix: np.ndarray
    distortion: np.ndarray
    rms_px: float

    def __post_init__(self):
        if (
            len(self.image_wh) != 2
            or any(type(v) is not int or v < 1 for v in self.image_wh)
            or self.matrix.shape != (3, 3)
            or self.distortion.shape != (5,)
            or not np.isfinite(self.matrix).all()
            or not np.isfinite(self.distortion).all()
            or not 0 <= self.rms_px <= 1.0
        ):
            raise Rejected("Invalid camera data or calibration RMS over 1 px. Recalibrate.")
        w, h = self.image_wh
        k = self.matrix
        if not (
            np.allclose(k[2], [0, 0, 1])
            and k[1, 0] == k[0, 1] == 0
            and 0.2 * w < k[0, 2] < 0.8 * w
            and 0.2 * h < k[1, 2] < 0.8 * h
            and 0.25 * max(w, h) < k[0, 0] < 8 * max(w, h)
            and 0.9 < k[0, 0] / max(k[1, 1], 1e-8) < 1.1
        ):
            raise Rejected("Implausible camera intrinsics. Recalibrate with more varied views.")
        # Check invertibility over the field we will actually use. A low
        # calibration RMS at the center alone can hide a folded radial model.
        self.output_matrix, _ = cv.getOptimalNewCameraMatrix(
            k, self.distortion, (w, h), 1.0, (w, h)
        )
        grid = np.stack(np.meshgrid(np.linspace(0, w - 1, 15), np.linspace(0, h - 1, 15)), axis=-1)
        if (
            not np.isfinite(self.output_matrix).all()
            or not 0.4 < self.output_matrix[0, 0] / k[0, 0] < 2
        ):
            raise Rejected("Unstable lens profile. Include the frame edges in calibration.")
        corrected = self.points(grid)
        norm = (corrected - self.output_matrix[:2, 2]) / self.output_matrix.diagonal()[:2]
        world = np.column_stack((norm.reshape(-1, 2), np.ones(grid.size // 2)))
        projected = cv.projectPoints(world, np.zeros(3), np.zeros(3), k, self.distortion)[0]
        if (
            not np.isfinite(projected).all()
            or np.max(np.abs(projected.reshape(grid.shape) - grid)) > 0.2
            or np.min(np.diff(corrected[..., 0], axis=1)) <= 0
            or np.min(np.diff(corrected[..., 1], axis=0)) <= 0
        ):
            raise Rejected("Lens inversion failed near an edge. Recalibrate or use a normal lens.")

    def points(self, xy):
        xy = np.asarray(xy, dtype=float)
        if not xy.size:
            return xy.copy()
        fn = getattr(cv, "undistortPointsIter", cv.undistortPoints)
        return fn(
            xy.reshape(-1, 1, 2),
            self.matrix,
            self.distortion,
            R=None,
            P=self.output_matrix,
            criteria=(cv.TERM_CRITERIA_COUNT | cv.TERM_CRITERIA_EPS, 40, 1e-9),
        ).reshape(xy.shape)

    def image(self, src):
        if tuple(src.shape[1::-1]) != self.image_wh:
            raise Rejected(
                f"Camera profile requires {self.image_wh[0]} x {self.image_wh[1]} pixels. "
                "Use the same resolution, orientation, camera and crop."
            )
        return cv.undistort(src, self.matrix, self.distortion, None, self.output_matrix)

    def original(self, xy):
        """Return ideal pixels to the coordinate system of the original photo."""
        xy = np.asarray(xy, dtype=float)
        norm = (xy - self.output_matrix[:2, 2]) / self.output_matrix.diagonal()[:2]
        xyz = np.column_stack((norm.reshape(-1, 2), np.ones(xy.size // 2)))
        return cv.projectPoints(xyz, np.zeros(3), np.zeros(3), self.matrix, self.distortion)[
            0
        ].reshape(xy.shape)

    def as_dict(self):
        return {
            "schema": SCHEMA,
            "image_wh": list(self.image_wh),
            "camera_matrix": self.matrix.tolist(),
            "dist_coeffs": self.distortion.tolist(),
            "rms_px": self.rms_px,
        }

    @classmethod
    def load(cls, path):
        data = json.loads(Path(path).read_text(encoding="utf-8-sig"))
        if not isinstance(data, dict) or data.get("schema") != SCHEMA:
            raise Rejected("Use a profile created with calibrate.py.")
        try:
            return cls(
                tuple(data["image_wh"]),
                np.array(data["camera_matrix"], float),
                np.array(data["dist_coeffs"], float).ravel(),
                float(data["rms_px"]),
            )
        except (TypeError, KeyError, OverflowError) as exc:
            raise Rejected("Incomplete camera profile. Run calibrate.py again.") from exc


def board_points(square_mm):
    if not 1 <= square_mm <= 500:
        raise Rejected("Invalid checkerboard square size in millimeters.")
    obj = np.zeros((np.prod(PATTERN), 3), np.float32)
    obj[:, :2] = np.mgrid[0 : PATTERN[0], 0 : PATTERN[1]].T.reshape(-1, 2) * square_mm
    return obj


def calibrate(corners, image_wh, square_mm=24.0):
    """Fit a five-coefficient OpenCV camera from diverse checkerboard poses."""
    if len(corners) < MIN_VIEWS:
        raise Rejected(f"Need {MIN_VIEWS} distinct complete views. Found {len(corners)}.")
    obj = board_points(square_mm)
    flat = np.asarray(corners, dtype=np.float32).reshape(len(corners), -1, 2)
    if flat.shape[1] != len(obj) or not np.all(np.isfinite(flat)):
        raise Rejected("Invalid calibration corners.")
    span = np.ptp(flat.reshape(-1, 2), axis=0) / np.array(image_wh)
    movement = np.ptp(flat.mean(axis=1), axis=0) / np.array(image_wh)
    if min(span) < 0.60 or min(movement) < 0.20:
        raise Rejected("Move the board across the frame and include all four corners of the image.")
    rms, k, d, rv, tv = cv.calibrateCamera(
        [obj] * len(flat), [p.reshape(-1, 1, 2) for p in flat], image_wh, None, None
    )
    normals = np.array([cv.Rodrigues(r)[0][:, 2] for r in rv])
    if min(np.ptp(normals[:, :2], axis=0)) < 0.25:
        raise Rejected("Tilt the board in both directions for a stable calibration.")
    errors = []
    for view, r, t in zip(flat, rv, tv):
        px = cv.projectPoints(obj, r, t, k, d)[0].reshape(-1, 2)
        errors.append(float(np.sqrt(((px - view) ** 2).sum(axis=1).mean())))
    if max(errors) > 1.5:
        raise Rejected(
            f"View {int(np.argmax(errors)) + 1} has over 1.5 px RMS. "
            "Check for movement, cropping or a bent board."
        )
    return Camera(image_wh, k, d.ravel(), float(rms)), errors


def from_folder(folder, square_mm=24.0):
    folder = Path(folder)
    if not folder.is_dir():
        raise Rejected("Supply a folder containing calibration photographs.")
    files = sorted(
        p
        for p in folder.iterdir()
        if p.suffix.lower() in {".jpg", ".jpeg", ".png", ".bmp", ".tif", ".tiff"}
    )
    size, views, skipped = None, [], []
    for path in files:
        gray = read_image(path, gray=True)
        if size is None:
            size = gray.shape[1::-1]
        if size != gray.shape[1::-1]:
            raise Rejected(f"Resolution or orientation mismatch in {path.name}.")
        ok, corners = cv.findChessboardCornersSB(gray, PATTERN, flags=cv.CALIB_CB_NORMALIZE_IMAGE)
        if not ok or any(
            min(np.mean((corners - p) ** 2), np.mean((corners[::-1] - p) ** 2)) < 4 for p in views
        ):
            skipped.append(path.name)
        else:
            views.append(corners)
    profile, errors = calibrate(views, size, square_mm)
    return profile, errors, skipped
