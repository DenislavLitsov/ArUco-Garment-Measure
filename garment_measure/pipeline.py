"""Photo detection, rectified view, reliability checks and endpoint measurement."""

from dataclasses import dataclass

import cv2 as cv
import numpy as np

from .camera import Camera
from .geometry import Plane, Rejected, edges, fit_plane, lengths, project

IDS = (7, 10, 13, 23)


def _edge_quality(gray, squares):
    # Three samples per edge. A real black-to-white transition should be
    # visible across a small step, not just between two far apart patches.
    vectors = edges(squares)
    side = lengths(vectors)[:, :, None, None]
    normal = np.stack((-vectors[..., 1], vectors[..., 0]), axis=-1)
    normal = normal[:, :, None, :] / np.maximum(side, 1)
    locations = (
        squares[:, :, None, :] + vectors[:, :, None, :] * np.array([0.25, 0.5, 0.75])[:, None]
    )

    def contrast(distance):
        def sample(xy):
            coords = xy.reshape(-1, 1, 2).astype("float32")
            return (
                cv.remap(gray, coords, None, cv.INTER_LINEAR, borderMode=cv.BORDER_REPLICATE)
                .reshape(4, 4, 3)
                .astype(float)
            )

        return sample(locations - distance * normal) - sample(locations + distance * normal)

    far = contrast(0.065 * side)
    near = contrast(1.4)
    signal = np.median(far, axis=(1, 2))
    sharpness = np.median(near, axis=(1, 2)) / np.maximum(signal, 1)
    if signal.min() < 55 or np.median(far, axis=2).min() < 30:
        raise Rejected("Weak marker contrast. Check glare, shadows and the white surround.")
    if sharpness.min() < 0.38:
        raise Rejected("Blurred marker edges. Hold the camera still and refocus.")
    return {
        "min_contrast": round(float(signal.min()), 1),
        "min_edge_sharpness": round(float(sharpness.min()), 3),
    }


def detect(image):
    if image.ndim == 2:
        gray = image
    else:
        gray = cv.cvtColor(image, cv.COLOR_BGR2GRAY)
    params = cv.aruco.DetectorParameters()
    params.cornerRefinementMethod = cv.aruco.CORNER_REFINE_SUBPIX
    params.minMarkerPerimeterRate = 0.015
    params.adaptiveThreshWinSizeMax = 53
    detector = cv.aruco.ArucoDetector(
        cv.aruco.getPredefinedDictionary(cv.aruco.DICT_4X4_50), params
    )
    corners, found, _ = detector.detectMarkers(gray)
    ids = [] if found is None else found.ravel().tolist()
    missing = [i for i in IDS if i not in ids]
    repeats = [i for i in IDS if ids.count(i) > 1]
    if missing or repeats:
        raise Rejected(
            f"Need one each of {list(IDS)}. Missing {missing}, duplicates {repeats}. "
            "Use only one set, printed face up, with all white borders visible."
        )
    squares = np.array([corners[ids.index(i)].reshape(4, 2) for i in IDS], dtype=float)
    if np.any(squares < 4) or np.any(squares > np.array(gray.shape[1::-1]) - 5):
        raise Rejected("A marker is clipped or too close to the image edge.")
    return squares, _edge_quality(gray, squares)


def _output_frame(plane):
    # Preserve the orientation at the middle of the image. Include all four
    # squares plus space for the white surrounds, not distant image corners.
    xy = project(plane.to_mm, plane.squares_px)
    lo = xy.min(axis=(0, 1)) - plane.side_mm * 0.24
    hi = xy.max(axis=(0, 1)) + plane.side_mm * 0.24
    span = hi - lo
    scale = min(
        3.0,
        np.median(lengths(edges(plane.squares_px))) / plane.side_mm,
        5000 / span.max(),
        np.sqrt(14_000_000 / np.prod(span)),
    )
    size = tuple(int(x) for x in np.ceil(span * scale))
    if min(size) < 32 or max(size) > 5001:
        raise Rejected("Invalid overhead frame. Retake with all markers surrounding the garment.")
    offset = np.array([[scale, 0, -scale * lo[0]], [0, scale, -scale * lo[1]], [0, 0, 1.0]])
    return offset, size


@dataclass
class Inspection:
    plane: Plane
    camera: Camera | None
    image_wh: tuple
    image: np.ndarray
    frame: np.ndarray
    output_wh: tuple
    warnings: list

    def overhead(self):
        return cv.warpPerspective(
            self.image,
            self.frame @ self.plane.to_mm,
            self.output_wh,
            flags=cv.INTER_LINEAR,
            borderMode=cv.BORDER_CONSTANT,
            borderValue=(230, 230, 230),
        )

    def report(self, lines=(), space="photo"):
        if space not in ("photo", "overhead"):
            raise Rejected("Coordinate space must be photo or overhead.")
        points = np.asarray(lines, dtype=float).reshape(-1, 2, 2)
        size = self.image_wh if space == "photo" else self.output_wh
        if not np.isfinite(points).all() or np.any(points < 0) or np.any(points >= size):
            raise Rejected(f"Choose finite endpoints inside the {size[0]} x {size[1]} {space}.")
        plane = self.plane
        if space == "photo":
            raw = self.camera.points(points) if self.camera else points
            mm = project(plane.to_mm, raw)
        else:
            mm = project(np.linalg.inv(self.frame), points)
        distances, sensitivity = plane.distances(mm)
        overhead = project(self.frame, mm)
        squares = project(plane.to_mm, plane.squares_px)
        centers = project(self.frame, squares.mean(axis=1))
        raw_squares = self.camera.original(plane.squares_px) if self.camera else plane.squares_px
        raw_centers = raw_squares.mean(axis=1)
        raw_sizes = lengths(edges(raw_squares))
        warnings = self.warnings.copy()
        if np.any(sensitivity > 0.01):
            warnings.append("At least one distance changes by more than 1% in a leave-one-out fit.")
        return {
            "status": "accepted",
            "confidence": "review" if warnings else "good",
            "warnings": warnings,
            "image_wh": list(self.image_wh),
            "centers_px": {i: p.tolist() for i, p in zip(IDS, raw_centers)},
            "median_side_px": float(np.median(raw_sizes)),
            "spread_percent": round(float(100 * np.ptp(raw_sizes) / np.median(raw_sizes)), 2),
            "side_mm": plane.side_mm,
            "ids": list(IDS),
            "camera_rms_px": self.camera.rms_px if self.camera else None,
            "quality": plane.checks,
            "undistorted_corners_px": plane.squares_px.tolist(),
            "undistorted_to_mm": plane.to_mm.tolist(),
            "overhead_wh": list(self.output_wh),
            "px_per_mm": float(self.frame[0, 0]),
            "mm_to_overhead": self.frame.tolist(),
            "centers_overhead_px": {str(i): p.tolist() for i, p in zip(IDS, centers)},
            "hull_overhead_px": project(self.frame, plane.hull_mm).tolist(),
            "input_space": space,
            "lines": points.reshape(-1, 4).tolist(),
            "lines_overhead_px": overhead.reshape(-1, 4).tolist(),
            "estimates_cm": (distances / 10).round(1).tolist(),
            "omit_one_change_pct": (sensitivity * 100).round(3).tolist(),
        }


def inspect(image, side_mm=70.0, camera=None):
    if (
        image is None
        or image.dtype != np.uint8
        or image.ndim not in (2, 3)
        or (image.ndim == 3 and image.shape[2] not in (3, 4))
        or min(image.shape[:2]) < 32
    ):
        raise Rejected("Use a full-resolution 8-bit grayscale or color photo.")
    size = tuple(image.shape[1::-1])
    work = camera.image(image) if camera else image
    squares, contrast = detect(work)
    plane = fit_plane(squares, side_mm)
    plane.checks.update(contrast)
    warnings = []
    if not camera:
        if plane.checks["corner_rms_mm"] > 0.010 * side_mm:
            raise Rejected(
                "Residual distortion is high without a lens profile. "
                "Calibrate the camera or retake from farther away."
            )
        warnings.append("No lens profile. Check against a tape before relying on these estimates.")
    elif camera.rms_px > 0.6:
        warnings.append("Camera calibration RMS is above 0.6 px. Verify with a tape.")
    checks = plane.checks
    if checks["min_edge_px"] < 70 or checks["min_edge_sharpness"] < 0.55:
        warnings.append("Some edges are small or soft. A closer, sharper photo would help.")
    if (
        checks["corner_rms_mm"] > 0.007 * side_mm
        or checks["max_local_stretch"] > 1.6
        or max(checks["held_out_rms_mm"]) > 0.018 * side_mm
    ):
        warnings.append("Check scale and perspective against a tape at the garment.")
    frame, wh = _output_frame(plane)
    return Inspection(plane, camera, size, work, frame, wh, warnings)


def measure(gray, lines=(), side_mm=70.0, camera=None):
    """Short form for callers with an OpenCV image and original pixel endpoints."""
    return inspect(gray, side_mm, camera).report(lines)
