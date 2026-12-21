# Printing the markers

Use **one black set and four white trays** for a single garment. The same tray accepts any of the four IDs. The black patterns are cut through, so one extruder and a filament change between jobs are enough.

## Files

Choose STL for your own slicer. Each 3MF includes the OrcaSlicer project and the matching G-code. For the ready-sliced files, check the machine, material and startup commands before printing.

| Plate | STL | 3MF | G-code | Footprint | Time | PLA |
| --- | --- | --- | --- | --- | --- | --- |
| 4 black markers | [STL](black/markers-4.stl) | [3MF](black/markers-4.3mf) | [G-code](black/markers-4.gcode) | 148 × 148 mm | 50m 51s | 29.12 g |
| 1 white tray for a fit test | [STL](recessed/tray-1.stl) | [3MF](recessed/tray-1.3mf) | [G-code](recessed/tray-1.gcode) | 96 × 96 mm | 24m 58s | 16.86 g |
| 4 white trays | [STL](recessed/tray-4.stl) | [3MF](recessed/tray-4.3mf) | [G-code](recessed/tray-4.gcode) | 198 × 198 mm | 1h 38m 51s | 67.18 g |
| 7 white trays | [STL](recessed/tray-7.stl) | [3MF](recessed/tray-7.3mf) | [G-code](recessed/tray-7.gcode) | 300 × 300 mm | 2h 52m 53s | 117.50 g |
| 8 white trays | [STL](recessed/tray-8.stl) | [3MF](recessed/tray-8.3mf) | [G-code](recessed/tray-8.gcode) | 300 × 300 mm | 3h 17m 32s | 134.27 g |
| 8 flat glue-on backings | [STL](flat/flat-8.stl) | [3MF](flat/flat-8.3mf) | [G-code](flat/flat-8.gcode) | 300 × 300 mm | 1h 50m 30s | 87.62 g |

Individual STLs are available for [ID 7](black/aruco7.stl), [ID 10](black/aruco10.stl), [ID 13](black/aruco13.stl), [ID 23](black/aruco23.stl) and the [1 mm flat backing](flat/flat-1.stl).

Time and material estimates come from OrcaSlicer 2.4.2. The [checksums](SHA256SUMS) cover all STL, 3MF and G-code files. The tests compare the standalone G-code to the copy inside each project, check XY bounds for this machine, verify the recess dimensions and decode the STL silhouettes with OpenCV.

## Printer configuration

**Only use the supplied G-code on a compatible Elegoo Neptune 4 Plus setup.** The files contain machine-specific startup, homing, purge, motion and shutdown commands. Review the slicer preview and your printer's firmware, bed and filament settings. Re-slice from STL if anything differs.

| Setting | Value |
| --- | --- |
| Profile | Elegoo Neptune 4 Plus, 325 × 325 mm bed, 0.4 mm nozzle |
| Material | PLA, 1.75 mm |
| Nozzle and bed | 220 °C and 60 °C, textured PEI |
| Layers | 0.20 mm, including the first layer |
| Infill | 100% |
| Supports and brim | Off |

The original black plate's preview uses the vendor profile's orange swatch. **Load matte black PLA for the inserts.** Use opaque white PLA for the backing plate. The displayed swatch is independent of the loaded filament.

## Assembly

1. Print at 100% scale in millimetres. Keep the top face up. Turning a stencil over mirrors its code.
2. Check both axes of each insert. They should all be square and have the same outer black edge length, nominally 70 mm. Unequal X and Y sizes warrant fixing print scale first.
3. Clear any stringing and try one insert in a white tray. It should sit flat in the 70.8 × 70.8 mm recess. Remove any flared first-layer rim that prevents seating. The clearance makes this a loose fit. Secure with a little adhesive if needed and keep the openings clean.
4. For the optional flat backing, center an insert on the white square with about 13 mm of white space around it. Matte white card also works.
5. Photograph one of each ID. Any order and in-plane rotation work. Use only one set in the frame and keep all four markers coplanar.

## Rebuild the CAD design

The [design script](build.py) creates an 85-step [CAD For AI](https://github.com/DenislavLitsov/CAD-For-AI) pipeline. It converts the four OpenCV codes to subtractive sketches, checks that each extrusion is connected, builds both backing styles and exports six individual STL files.

Install CAD For AI separately with its mesh tools and make `cadforai` available on your PATH. From the repository root with the Python requirements installed, run

```sh
python parts/build.py build
cd build
cadforai run markers.cadforai.json --ws . --workers 1
cadforai view tray-1.stl
```

Choose a new build folder each time. The recipe uses a separate CAD workspace and leaves the packaged files alone. We verified the six outputs with CAD For AI build `0.1.0.dev214+g20840c4b9`. Assembly on the print plate and slicing are separate steps. The black plate uses an 8 mm gap between squares. The trays use a 6 mm gap.

[Back to the project](../README.md)
