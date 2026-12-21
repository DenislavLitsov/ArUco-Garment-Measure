# ArUco Garment Measure

**Made for AI agents.** A vision-capable assistant can inspect the overhead image, select garment landmarks and pass their pixel coordinates to the [command line or Python API](docs/method.md#cli-and-files). The tool returns measurements and quality checks as JSON, so the assistant can flag uncertain results before drafting a listing.

Measure a flat garment from one photo with four 3D-printed markers and a phone. Put a marker near each corner, take a photo, then click two seams in the reconstructed overhead view. The tool reports the straight-line distance in centimetres.

The markers can rotate independently and swap corners. You don't need a fixed measuring mat or the distances between markers. The tool runs locally with OpenCV, NumPy and SciPy. It never uploads photos.

![Offline measurement page showing a synthetic teal shirt with two marked distances](docs/images/overhead.jpg)

*The [synthetic test shirt](examples/angled.png) has a 48 cm width and a 68 cm length. This example run reads 48.2 and 68.2 cm with rounded input coordinates. It tests the software. Verify your own phone and prints with a tape.*

[Print files](parts/README.md) · [Camera calibration](docs/calibration.md) · [How measurement works](docs/method.md) · [CAD For AI](https://github.com/DenislavLitsov/CAD-For-AI)

## Try it without a printer

Use Python 3.10 or later in a fresh virtual environment. From the repository root on Windows PowerShell, run

```powershell
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\.venv\Scripts\python.exe measure.py examples/angled.png --out results/demo
Start-Process .\results\demo\measure.html
```

On macOS or Linux, run

```sh
python3 -m venv .venv
. .venv/bin/activate
python -m pip install -r requirements.txt
python measure.py examples/angled.png --out results/demo
```

Open `results/demo/measure.html` in a browser. Click the two orange dots across the chest, then the dots at the shoulder and hem. Rename each measurement and choose **Save measurements** to download JSON. The page works offline. Keep `overhead.png` next to it.

For a reproducible check without clicking, run this command with the environment's Python

```sh
python measure.py examples/angled.png --line 550 574 1138 618 --line 659 293 629 1119 --json-only
```

The `estimates_cm` array follows the order of the lines. A new run with no output options creates a timestamped folder under `results/`. A named `--out` folder must be new.

## Photograph a garment

1. **Print a set.** Make the [four black inserts](parts/black/markers-4.stl) and [four white trays](parts/recessed/tray-4.stl). A single-colour printer works. Check the black outer edges with a ruler. Use the actual common size with `--side-mm` if it differs from 70 mm.
2. **Lay it flat.** Fasten the garment, smooth folds and leave it relaxed. Place one each of IDs **7, 10, 13 and 23** around it, face up on the same flat surface. Leave the white borders clear. Keep the seams you need inside the quadrilateral formed by the four marker centers.
3. **Photograph the entire setup.** Use the normal lens, even light and full resolution. A modest angle is fine. A near-overhead view usually gives the clearest endpoints. Aim for at least 70 pixels along every black outer edge.
4. **Run the tool.** Use `python measure.py photos/shirt.jpg`. Add `--camera camera.json` for lens correction after [calibrating that phone](docs/calibration.md). You can start without calibration. The page will flag that the results need review.
5. **Pick the endpoints.** For flat chest width, select the two underarm seams. For overall length, select the high shoulder and the hem. Save the named spans. Compare them with tape measurements before relying on a new setup.

**A single photo measures points on a plane.** Folds, stretching, padded fabric and hanging clothes can change the visible width. The software cannot recover fabric hidden in a fold or identify the right seams for you.

## How we designed the parts with CAD For AI

We used [CAD For AI](https://github.com/DenislavLitsov/CAD-For-AI) to model the markers and trays, check the geometry and inspect the exported meshes. OrcaSlicer generated the printer files. You can [rebuild the individual parts](parts/README.md#rebuild-the-cad-design) from a short Python script that writes a CAD For AI pipeline.

**Four connected stencils.** Each OpenCV `DICT_4X4_50` marker uses a 4 × 4 payload and one black cell around it. We sketched a 70 mm square, subtracted each white cell at a pitch of 70/6 mm and extruded the remaining shape by 1.6 mm. Each chosen ID leaves one connected black part. The white backing shows through the cutouts.

![CAD For AI inspection of four printable stencils with one face selected and a 148 by 148 by 1.6 millimetre plate](docs/images/marker-set.jpg)

**Self-centering backing.** We extruded a 96 × 96 mm rounded rectangle to 2.4 mm, then cut a square 70.8 mm pocket with sharp internal corners. CAD For AI measures 1.6 mm between the top rim and the pocket floor. This leaves 0.8 mm of white material underneath and 0.4 mm of nominal clearance per side. Test one insert before printing a batch.

![CAD For AI source geometry measurement showing the 1.6 mm recess depth](docs/images/tray-depth.jpg)

See the [print table](parts/README.md) for all **STL, 3MF and G-code** files. **The included G-code targets an Elegoo Neptune 4 Plus with a 0.4 mm nozzle, PLA and textured PEI.** Check the profile and toolpath first. For another setup, slice the STLs with your own profile.

## What the software checks

- Detects and refines all 16 marker corners, then fits one metric plane with independently placed squares.
- Corrects perspective and, with a matching camera profile, radial and tangential lens distortion.
- Builds a top-down PNG, an interactive HTML page and a JSON report. Coordinates can come from the original or the top-down image.
- Checks contrast, sharpness, marker size, layout, residuals and sensitivity to omitting each marker. A bad fit or out-of-bounds endpoint stops the measurement.
- Accepts an optional tape reference to catch scale errors. A geometry score alone cannot detect four equally mis-sized prints.

Read [the method and rejection thresholds](docs/method.md) for details. Keep original photos and camera profiles private. The supplied `photos/`, `results/` and `camera*.json` ignore rules help keep local files out of commits.

## Run the checks

```sh
python -m unittest discover -s tests -v
```

The suite exercises the real OpenCV detector in all 24 marker arrangements, simulated camera calibration, perspective and lens distortion, unreliable inputs, the example garment, STL identification and the packaged print files. It requires no printer, network connection or CAD installation.
