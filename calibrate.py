"""Create a camera profile for the printable 9 x 6 inner-corner board."""

import argparse
import json
from pathlib import Path

import cv2 as cv
import numpy as np

from garment_measure.camera import from_folder


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folder", type=Path, help="directory of checkerboard images only")
    parser.add_argument("--square-mm", type=float, default=24.0)
    parser.add_argument("--output", type=Path, default=Path("camera.json"))
    args = parser.parse_args()
    cv.setNumThreads(2)
    try:
        camera, errors, skipped = from_folder(args.folder, args.square_mm)
        profile = camera.as_dict()
        profile.update(views=len(errors), max_view_rms_px=max(errors), square_mm=args.square_mm)
        with args.output.open("x", encoding="utf-8") as output:
            json.dump(profile, output, indent=2, allow_nan=False)
            output.write("\n")
        print(f"Saved {args.output} from {len(errors)} views. RMS {camera.rms_px:.3f} px.")
        if skipped:
            print("Skipped duplicate or undetected boards:", ", ".join(skipped))
    except (OSError, ValueError, cv.error, np.linalg.LinAlgError) as exc:
        parser.error(str(exc))


if __name__ == "__main__":
    main()
