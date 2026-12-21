"""Measure flat garments and save a private, interactive overhead view."""

import argparse
import json
import sys
from datetime import datetime
from pathlib import Path

import cv2 as cv
import numpy as np

from .camera import Camera, read_image
from .geometry import Rejected
from .pipeline import inspect


def viewer_html(inspection, report):
    template = Path(__file__).with_name("viewer.html").read_text(encoding="utf-8")
    inverse = np.linalg.inv(inspection.frame)
    alternatives = [(h @ inverse).tolist() for h in inspection.plane.alternatives]
    data = json.dumps(report, allow_nan=False).replace("<", "\\u003c")
    return template.replace("__REPORT__", data).replace(
        "__ALTERNATIVES__", json.dumps(alternatives, allow_nan=False)
    )


def save_result(folder, inspection, report):
    ok, encoded = cv.imencode(".png", inspection.overhead())
    if not ok:
        raise Rejected("Cannot encode the overhead image.")
    page = viewer_html(inspection, report)
    data = json.dumps(report, indent=2, allow_nan=False)
    folder.mkdir(parents=True, exist_ok=False)
    (folder / "overhead.png").write_bytes(encoded.tobytes())
    (folder / "report.json").write_text(data + "\n", encoding="utf-8")
    (folder / "measure.html").write_text(page, encoding="utf-8")


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("photo", type=Path)
    parser.add_argument("--side-mm", type=float, default=70.0, help="outer black edge in mm")
    parser.add_argument("--camera", type=Path, help="calibration JSON from calibrate.py")
    parser.add_argument(
        "--space",
        choices=("photo", "overhead"),
        default="photo",
        help="coordinate system for --line and --reference (default: photo)",
    )
    parser.add_argument(
        "--line",
        nargs=4,
        type=float,
        action="append",
        default=[],
        metavar=("X1", "Y1", "X2", "Y2"),
        help="repeat for multiple distances",
    )
    parser.add_argument(
        "--reference",
        type=float,
        nargs=5,
        action="append",
        default=[],
        metavar=("X1", "Y1", "X2", "Y2", "CM"),
        help="check a known tape span, at least 20 cm, within 2 percent",
    )
    output = parser.add_mutually_exclusive_group()
    output.add_argument(
        "--out", type=Path, help="new result directory (default: results/timestamp)"
    )
    output.add_argument("--json-only", action="store_true", help="print JSON without writing files")
    args = parser.parse_args(argv)
    cv.setNumThreads(2)
    try:
        if args.out is not None and args.out.exists():
            raise Rejected(
                "Output already exists. Choose a new directory to keep old results intact."
            )
        camera = Camera.load(args.camera) if args.camera else None
        inspection = inspect(read_image(args.photo), args.side_mm, camera)
        report = inspection.report(args.line, args.space)
        report["references"] = []
        for *line, cm in args.reference:
            if not np.isfinite(cm) or cm < 20:
                raise Rejected("Use a reference span of at least 20 cm.")
            test = inspection.report([line], args.space)
            xy = np.array(test["lines_overhead_px"][0]).reshape(2, 2)
            observed = float(np.linalg.norm(xy[0] - xy[1]) / report["px_per_mm"] / 10)
            error = abs(observed / cm - 1)
            if error > 0.02:
                raise Rejected(
                    "Tape check differs by over 2%. Check printed size, lens and flatness."
                )
            report["references"].append(
                {
                    "line": line,
                    "expected_cm": cm,
                    "observed_cm": round(observed, 2),
                    "error_pct": round(100 * error, 2),
                }
            )
        if not args.json_only:
            folder = args.out or Path("results") / datetime.now().strftime("%Y%m%d-%H%M%S-%f")
            save_result(folder, inspection, report)
            print(f"Open {folder / 'measure.html'}", file=sys.stderr)
        print(json.dumps(report, indent=2, allow_nan=False))
        return 0
    except (OSError, ValueError, OverflowError, cv.error, np.linalg.LinAlgError) as exc:
        print(json.dumps({"status": "rejected", "reason": str(exc)}), file=sys.stderr)
        return 2
