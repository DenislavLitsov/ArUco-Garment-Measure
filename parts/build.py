"""Write a CAD For AI design pipeline to an empty build folder."""

import argparse
import json
from pathlib import Path

import cv2 as cv


def design():
    steps = {}

    def add(name, operation, **params):
        steps[name] = {"op": operation, "with": params}
        return "$" + name

    def export(name, ref):
        add(
            name.replace("-", "_") + "_stl",
            "io.write",
            model=ref,
            path=name + ".stl",
            sidecar=False,
        )

    square = add("outline", "sketch.polygon", points_mm=[[0, 0], [70, 0], [70, 70], [0, 70]])
    cell = 70 / 6
    dictionary = cv.aruco.getPredefinedDictionary(cv.aruco.DICT_4X4_50)
    for tag in [7, 10, 13, 23]:
        grid = cv.aruco.generateImageMarker(dictionary, tag, 6)
        name = f"aruco{tag}"
        profile = square
        for y, row in enumerate(grid):
            for x, white in enumerate(row):
                if white:
                    # The raster starts at top left. The CAD plane starts at bottom left.
                    key = f"{name}_{x}_{y}"
                    tool = add(
                        key,
                        "sketch.rect",
                        w_mm=cell,
                        h_mm=cell,
                        center_mm=[(x + 0.5) * cell, (5.5 - y) * cell],
                    )
                    profile = add(key + "_cut", "sketch.boolean", a=profile, b=tool, op="cut")
        marker = add(name, "mesh.extrude", profile=profile, height_mm=1.6)
        check = name + "_check"
        add(check, "mesh.bodies", model=marker)
        steps[check]["assert"] = ["count == 1"]
        export(name, marker)

    base = add("outer", "sketch.rect", w_mm=96, h_mm=96, center_mm=[48, 48], corner_r_mm=3)
    flat = add("flat", "mesh.extrude", profile=base, height_mm=1)
    export("flat-1", flat)
    blank = add("blank", "mesh.extrude", profile=base, height_mm=2.4)
    profile = add(
        "pocket", "sketch.rect", w_mm=70.8, h_mm=70.8, center_mm=[48, 48], plane="plane:z=0.8"
    )
    cutter = add("cutter", "mesh.extrude", profile=profile, height_mm=2)
    tray = add("tray", "mesh.boolean", a=blank, b=cutter, op="cut", expect_bodies=1)
    export("tray-1", tray)
    return {"cadforai": 1, "name": "garment_markers", "steps": steps}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folder", type=Path, help="a new folder for the design and generated parts")
    args = parser.parse_args()
    args.folder.mkdir(parents=True, exist_ok=False)
    recipe = args.folder / "markers.cadforai.json"
    recipe.write_text(json.dumps(design(), indent=2) + "\n", encoding="utf-8")
    print(f"From {args.folder} run: cadforai run markers.cadforai.json --ws . --workers 1")
