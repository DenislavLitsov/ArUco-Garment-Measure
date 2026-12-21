"""Rectify a plane from equal squares with unknown positions and rotations."""

from dataclasses import dataclass

import cv2 as cv
import numpy as np
from scipy.optimize import least_squares


class Rejected(ValueError):
    """The input is unsuitable for a reliable estimate."""


UNIT = np.array([[-1.0, -1.0], [1.0, -1.0], [1.0, 1.0], [-1.0, 1.0]]) / 2


def project(h, xy):
    """Apply a homography to points with a trailing (x, y) dimension."""
    xy = np.asarray(xy, dtype=float)
    w = xy @ h[2, :2] + h[2, 2]
    if np.any(w <= 1e-8) or not np.isfinite(w).all():
        raise Rejected("Projection crosses the horizon. Retake closer to overhead.")
    return (xy @ h[:2, :2].T + h[:2, 2]) / w[..., None]


def edges(squares):
    return np.roll(squares, -1, axis=1) - squares


def lengths(xy):
    return np.linalg.norm(xy, axis=-1)


def closest_squares(xy, side):
    # Solve for each square's translation and best in-plane rotation in closed
    # form. No ID is tied to a corner of the garment or an absolute direction.
    center = xy.mean(axis=1, keepdims=True)
    offsets = xy - center
    cross = UNIT[:, 0] * offsets[..., 1] - UNIT[:, 1] * offsets[..., 0]
    dot = (offsets * UNIT).sum(axis=(1, 2))
    angle = np.arctan2(cross.sum(axis=1), dot)
    c, s = np.cos(angle), np.sin(angle)
    rotations = np.array([[c, -s], [s, c]]).transpose(2, 0, 1)
    return center + side * (rotations @ UNIT.T).transpose(0, 2, 1)


def _fit(squares, side):
    # A homography up to planar translation and rotation has five free
    # parameters. Fix translation at the image centroid and model its local
    # linear part as a positive symmetric matrix (Cholesky L @ L.T).
    center = squares.mean(axis=(0, 1))
    radius = lengths(squares - center).max()
    norm = np.eye(3)
    norm[:2, 2] = -center
    norm[:2, :] /= radius
    gain = radius * side / np.median(lengths(edges(squares)))

    def matrix(x):
        a, b, c, u, v = x
        lower = np.array([[np.exp(a), 0.0], [b, np.exp(c)]])
        h = np.eye(3)
        h[:2, :2] = gain * (lower @ lower.T)
        h[2, :2] = [u, v]
        return h @ norm

    def residual(x):
        xy = project(matrix(x), squares)
        return ((xy - closest_squares(xy, side)) / side).ravel()

    # Unit-radius input and bounded perspective keep all denominators positive.
    bound = np.array([1.5, 2.0, 1.5, 0.65, 0.65])
    fit = least_squares(residual, np.zeros(5), bounds=(-bound, bound), max_nfev=100)
    if not fit.success or np.linalg.cond(fit.jac) > 200 or np.any(fit.active_mask):
        raise Rejected("Unstable perspective fit. Spread markers around all four corners.")
    return matrix(fit.x)


def _check_layout(squares):
    if squares.shape != (4, 4, 2) or not np.isfinite(squares).all():
        raise Rejected("Need four complete markers with four valid corners each.")
    for sq in squares:
        poly = sq.astype("float32")
        if not cv.isContourConvex(poly) or cv.contourArea(poly, oriented=True) <= 0:
            raise Rejected("Invalid corner order or folded marker.")
    sizes = lengths(edges(squares))
    if sizes.min() < 45:
        raise Rejected("A marker edge is under 45 px. Use a closer or higher resolution photo.")
    if sizes.max() / sizes.min() > 2.5:
        raise Rejected("Excessive foreshortening. Retake closer to overhead.")
    centers = squares.mean(axis=1).astype("float32")
    hull = cv.convexHull(centers).reshape(-1, 2)
    if len(hull) != 4:
        raise Rejected("Place one marker at each corner around the garment.")
    diameter = lengths(centers[:, None] - centers).max()
    if cv.contourArea(hull) < 0.12 * diameter**2:
        raise Rejected("Markers form a narrow strip. Spread them out.")
    for i, sq in enumerate(squares):
        for other in squares[:i]:
            if cv.intersectConvexConvex(sq.astype("float32"), other.astype("float32"))[0] > 0:
                raise Rejected("Markers overlap. Separate all four markers.")
    return sizes


def _max_stretch(h, points):
    # Singular-value ratio of the local image-to-plane Jacobian at each corner.
    xy = project(h, points)
    jac = h[:2, :2] - xy[..., :, None] * h[2, :2]
    return float(np.max(np.linalg.cond(jac)))


@dataclass
class Plane:
    to_mm: np.ndarray
    side_mm: float
    squares_px: np.ndarray
    hull_mm: np.ndarray
    checks: dict
    alternatives: list

    def distances(self, lines_mm):
        points = np.asarray(lines_mm, dtype=float).reshape(-1, 2, 2)
        if not np.isfinite(points).all():
            raise Rejected("Coordinates must be finite.")
        for p in points.reshape(-1, 2):
            if cv.pointPolygonTest(self.hull_mm, tuple(p), True) < -1e-4:
                raise Rejected("Both endpoints must lie inside the four marker centers.")
        distances = lengths(points[:, 0] - points[:, 1])
        if np.any(distances < 20):
            raise Rejected("Measure spans of at least 20 mm. Use a ruler for small details.")
        sensitivity = np.zeros_like(distances)
        for alternative in self.alternatives:
            sample = project(alternative, points)
            sensitivity = np.maximum(
                sensitivity, np.abs(lengths(sample[:, 0] - sample[:, 1]) / distances - 1)
            )
        if np.any(sensitivity > 0.02):
            raise Rejected("Measurement changes by over 2% when one marker is omitted.")
        return distances, sensitivity


def fit_plane(corners, side_mm=70.0):
    """Fit the four independently posed squares and reject poor geometry."""
    if not np.isfinite(side_mm) or not 1 <= side_mm <= 1000:
        raise Rejected("Marker side length must be between 1 and 1000 mm.")
    squares = np.asarray(corners, dtype=float)
    sizes = _check_layout(squares)
    h = _fit(squares, side_mm)
    mm = project(h, squares)
    ideal = closest_squares(mm, side_mm)
    errors = lengths(mm - ideal)
    rms = float(np.sqrt(np.mean(errors**2)))
    worst_side = float(np.max(np.abs(lengths(edges(mm)) / side_mm - 1)))
    stretch = _max_stretch(h, squares)
    if stretch > 2.1:
        raise Rejected("Camera angle is too oblique. Retake closer to overhead.")
    if rms > 0.014 * side_mm or errors.max() > 0.03 * side_mm or worst_side > 0.04:
        raise Rejected("The four squares disagree. Check scale, flatness, lens and focus.")

    # A marker that dominates the model can look good in-sample. Predict its
    # geometry from the other three, then check sensitivity of each user line.
    alternatives = []
    held_out = []
    inv = np.linalg.inv(h)
    for i in range(4):
        alt = _fit(np.delete(squares, i, axis=0), side_mm)
        predicted = project(alt, squares[i : i + 1])
        offset = predicted - closest_squares(predicted, side_mm)
        held_out.append(float(np.sqrt(np.mean(lengths(offset) ** 2))))
        alternatives.append(alt @ inv)
    if max(held_out) > 0.035 * side_mm:
        raise Rejected("Three markers cannot predict the fourth. Check lens and marker placement.")
    reprojection = lengths(project(inv, ideal) - squares)
    hull = cv.convexHull(mm.mean(axis=1).astype("float32")).reshape(-1, 2)
    checks = {
        "min_edge_px": round(float(sizes.min()), 2),
        "corner_rms_mm": round(rms, 4),
        "reprojection_rms_px": round(float(np.sqrt(np.mean(reprojection**2))), 3),
        "max_side_error_pct": round(100 * worst_side, 3),
        "max_local_stretch": round(stretch, 3),
        "held_out_rms_mm": [round(x, 4) for x in held_out],
    }
    return Plane(h, side_mm, squares, hull, checks, alternatives)
