# Calibrate a phone or camera

Perspective correction runs on every accepted photograph. Lens correction needs an additional camera profile. A profile describes one lens, zoom, focus range, resolution, crop, orientation and image processing mode. Changing any of these can change the mapping.

## Make the target

Download the [A4 checkerboard](checkerboard.svg). Print landscape at actual size, with headers and footers off. The checkerboard uses **10 × 7 squares**, each 24 mm, giving **9 × 6 interior corners**. The patterned rectangle should be 240 × 168 mm. Measure it in both directions. Reprint if the proportions differ. If the printer scaled both axes equally, use the measured square width with `--square-mm`.

Attach the sheet to a flat rigid board and preserve the white border. Avoid ripples, reflections and shadows.

## Photograph the board

1. Select the same normal lens and full-resolution photo mode used for garments. Keep the same orientation throughout. Avoid portrait effects, changing the zoom and switching lenses.
2. Take about 18–25 distinct photographs. Include front-on and tilted views in both directions. Move the board around the center, sides and corners of the frame. Include close and distant views. All corners must remain visible and sharp.
3. Save the original images in a dedicated local folder such as `photos/calibration/`. Supported calibration formats are JPEG, PNG, BMP and TIFF. Keep the same pixel dimensions and use the same export settings as the garment pictures.

## Create and use a profile

From the repository root, using the Python environment described in the [quick start](../README.md#try-it-without-a-printer), run

```sh
python calibrate.py photos/calibration --square-mm 24 --output camera.json
python measure.py photos/shirt.jpg --camera camera.json
```

The calibration script skips undetected boards and near-identical corner coordinates. It requires at least 12 useful views, broad coverage and varied board tilt. It reports the root mean square (RMS) reprojection error in pixels. If a profile already exists, choose another filename. Keep calibration images and profiles local.

The model uses focal lengths, principal point and five OpenCV coefficients in the order `k1, k2, p1, p2, k3`. Both the image and the endpoints you supply are corrected into the same ideal camera frame. The tool rejects mismatched image dimensions, implausible parameters, poor reprojection fits and profiles that fail an edge inversion check. Matching dimensions alone cannot identify your phone or lens. This model is for ordinary perspective lenses.

## Verify the physical scale

Put a metric tape on the garment plane inside the four marker centers. Check a known span of 30–60 cm in the middle and near the edge. Repeat across and down the photo. Use actual endpoints from your image. For example, if the 0 and 50 cm marks lie at (620, 410) and (1760, 463), use

```sh
python measure.py photos/test.jpg --camera camera.json --reference 620 410 1760 463 50
```

The final value is centimetres. Supply at least 20 cm per span. Repeat `--reference` for several checks. An error over 2% rejects the run. The tool never rescales the result to force the check to pass.

For a new setup, compare several garments against tape readings taken at the same seams. Keep a note of the differences. Large discrepancies can come from an incorrect print size, a camera mode change, different depths or a folded garment. Retake or measure directly when in doubt.
