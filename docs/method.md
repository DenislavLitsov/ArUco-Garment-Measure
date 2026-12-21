# From pixels to centimetres

The input is one photograph of a **flat** object, with one each of ArUco IDs 7, 10, 13 and 23 from OpenCV's `DICT_4X4_50`. Each black square has the same known outer edge length. The white frame provides contrast. The distances between frames are unknown.

## Reconstructing the measurement plane

1. **Lens model.** With a [camera profile](calibration.md), correct the image and transform the original endpoints using the same output camera matrix. Without one, the input pixels are used directly and the result is flagged for review.
2. **Detection.** OpenCV finds the IDs and refines the corners to subpixel coordinates. The tool samples the black-to-white transition along all four sides of each marker and checks the layout.
3. **Joint fit.** A perspective transform (homography) maps undistorted pixels to the flat scene in millimetres. Mapping just the four marker centers to the corners of a rectangle would invent their relative positions and aspect ratio. Instead, the solver uses all 16 corners and the known geometry of each square.
4. **Consistency.** Refit four times, leaving out a different marker each time. Check how well each reduced model predicts the omitted square's size and shape, and how much each measured span changes.
5. **Overhead view.** Apply a uniform rendering scale to the fitted metric plane. The result keeps approximately the same orientation as the photo at its center. The image includes the markers and a margin. It is an inspection aid, so keep the original photograph for any listing.

### What gets optimized

Translation and rotation of the output plane have no effect on length. Removing these three freedoms from a homography leaves five unknowns. Center and normalize the observed corners to unit radius. The mapping used by [geometry.py](../garment_measure/geometry.py) is

```text
metric(p) = gain * L Lᵀ p / (1 + u p.x + v p.y)

L = [ exp(a)    0    ]
    [   b     exp(c) ]
```

The positive symmetric matrix fixes arbitrary global rotation. The perspective terms are bounded to keep the denominator positive over the input. For every candidate transform, each group of four transformed corners is compared with a square of the specified physical size. Its best translation is given by the centroid, and its rotation follows from the summed dot and cross products. SciPy minimizes the remaining corner errors over the five variables a, b, c, u and v. No permanent frame, ID order or shared orientation is assumed.

## Quality and rejection

These are engineering checks on image geometry. **They do not give a statistical error bound.** For example, four equally shrunken markers can agree with each other while every measurement is biased.

| Check | Rejection rule |
| --- | --- |
| Marker set | Missing or duplicated required ID, invalid polygon, overlap, near-clipped corner or poorly spread centers |
| Pixel coverage | Shortest edge below 45 px or ratio of longest to shortest edge above 2.5 |
| Signal | Weak black/white contrast or a blurred edge transition |
| Perspective | Failed or unstable optimization, horizon crossing or local stretch above 2.1 |
| Square consistency | RMS above 1.4% of marker side, any corner error above 3% or any recovered edge length off by over 4% |
| Without lens profile | Additional rejection if RMS exceeds 1% of marker side |
| Held-out marker | RMS above 3.5% of marker side |
| Endpoint span | Outside the convex hull of marker centers, under 20 mm, or over 2% change on omitting any one marker |
| Optional tape reference | Known span below 20 cm or deviation over 2% from the supplied length |

`good` means the geometry and calibration passed without warnings. `review` means a span can be computed but needs attention, such as a missing lens profile or a small marker. A rejected CLI input yields exit code 2, an error on standard error and no measurement report for that input. The interactive page refuses invalid spans.

For a real setup compare measurements against a tape across several garments and camera positions. Watch for shoulders, cuffs or thick seams above the calibration plane. Any distance is a straight span between the chosen endpoints. The tool cannot infer body measurements, compensate for wrinkles or find garment landmarks automatically.

## CLI and files

```sh
python measure.py examples/angled.png --line 550 574 1138 618 --reference 659 293 629 1119 68
```

In this synthetic example the second known distance checks scale. A real reference should be independent, such as two marks on a tape. The check never adjusts the measurement.

| Option | Meaning |
| --- | --- |
| `--side-mm 70` | Actual common side of the black squares, in millimetres |
| `--camera camera.json` | Use a matching checkerboard calibration |
| `--line X1 Y1 X2 Y2` | One straight measurement, repeatable |
| `--reference X1 Y1 X2 Y2 CM` | Optional known length in centimetres, repeatable |
| `--space photo` | Input coordinates in the original image as decoded by OpenCV, with its normal EXIF orientation handling |
| `--space overhead` | Coordinates in this run's generated overhead image. Use the same photo, lens profile and marker scale |
| `--out PATH` | New output directory. Default is a timestamped directory inside `results/` |
| `--json-only` | Return JSON on standard output without creating files |

Coordinates start at the upper left and increase rightward and downward. Use original image resolution. `report.json` records the scale, corner diagnostics, transformation matrices, input lines, projected lines, estimates and warnings. Distance estimates are displayed to 0.1 cm for inspection. Use approximate whole centimetres in listings after validation.

`measure.html` reads the adjacent `overhead.png`. Edits stay in the local browser tab until you save them. Downloaded JSON uses endpoints in overhead pixels. Images and reports may show personal belongings. Share only files you have reviewed.

## Python API

```python
from garment_measure import Rejected, inspect, read_image

try:
    scene = inspect(read_image("examples/angled.png"), side_mm=70)
    result = scene.report([[550, 574, 1138, 618]])
    print(result["confidence"], result["estimates_cm"], result["warnings"])
    overhead = scene.overhead()
except Rejected as error:
    print("Retake needed", error)
```

For calibrated input, pass `camera=Camera.load("camera.json")` to `inspect` after importing `Camera` from `garment_measure`. The convenience function `measure(image, lines, side_mm=70)` returns a report directly.

[Back to the project](../README.md)
