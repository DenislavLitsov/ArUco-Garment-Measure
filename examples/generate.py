"""Build the synthetic test chart. One source pixel is 0.5 mm."""

from pathlib import Path

import cv2 as cv
import numpy as np

HERE = Path(__file__).parent
LOCATIONS = [(114, 110), (979, 105), (985, 978), (115, 984)]
POSES = [12, -16, 97, 202]
LANDMARKS = np.array([[[310, 420], [790, 420]], [[390, 160], [390, 840]]], float)
TARGET = np.array([[222, 95], [1460, 194], [1620, 1570], [52, 1472]], np.float32)


def scene(ids=(7, 10, 13, 23), rotations=POSES, offsets=(0, 0, 0, 0)):
    canvas = np.full((2200, 2200, 3), (227, 233, 239), dtype=np.uint8)
    teal, trim, thread = (137, 134, 34), (96, 93, 18), (182, 180, 95)

    def path(coords, color, width=3):
        cv.polylines(canvas, [np.array(coords, np.int32) * 2], False, color, width, cv.LINE_AA)

    silhouette = [
        (450, 160),
        (350, 160),
        (140, 309),
        (220, 445),
        (310, 389),
        (310, 840),
        (790, 840),
        (790, 389),
        (880, 445),
        (960, 309),
        (750, 160),
        (650, 160),
    ]
    cv.fillPoly(canvas, [np.array(silhouette) * 2], teal, cv.LINE_AA)
    cv.ellipse(canvas, (1100, 320), (220, 164), 0, 0, 180, trim, -1, cv.LINE_AA)
    cv.ellipse(canvas, (1100, 320), (191, 131), 0, 0, 180, (227, 233, 239), -1, cv.LINE_AA)
    for mirror in (False, True):
        for line in ([(350, 160), (308, 292), (310, 389)], [(155, 299), (235, 435)]):
            path([(1100 - x if mirror else x, y) for x, y in line], trim, 4)
    path([(310, 818), (790, 818)], trim, 4)
    path([(310, 824), (790, 824)], thread, 2)
    path([(643, 322), (738, 322), (738, 410), (690, 434), (643, 410), (643, 322)], trim, 4)
    path([(643, 334), (738, 334)], thread, 2)
    for x, y in LANDMARKS.reshape(-1, 2).astype(int):
        cv.circle(canvas, (2 * x, 2 * y), 11, (35, 91, 220), -1, cv.LINE_AA)
        cv.circle(canvas, (2 * x, 2 * y), 6, (249, 246, 245), -1, cv.LINE_AA)
    dictionary = cv.aruco.getPredefinedDictionary(cv.aruco.DICT_4X4_50)
    for index, (tag, center, angle) in enumerate(zip(ids, LOCATIONS, rotations)):
        if tag is None:
            continue
        block = np.full((300, 300, 3), (227, 233, 239), dtype=np.uint8)
        block[54:246, 54:246] = 255
        size = 140 + 2 * offsets[index]
        start = (300 - size) // 2
        code = cv.aruco.generateImageMarker(dictionary, tag, 600)
        # Exact boundary at half-pixels, even for a non-integer cell pitch.
        block[start : start + size, start : start + size] = cv.resize(
            code, (size, size), interpolation=cv.INTER_AREA
        )[:, :, None]
        rotation = cv.getRotationMatrix2D((149.5, 149.5), angle, 1)
        rotated = cv.warpAffine(
            block,
            rotation,
            (300, 300),
            borderValue=(227, 233, 239),
        )
        x, y = center
        canvas[y * 2 - 150 : y * 2 + 150, x * 2 - 150 : x * 2 + 150] = rotated
    return canvas


def example(target=TARGET, **kwargs):
    source = np.float32([[0, 0], [2200, 0], [2200, 2200], [0, 2200]])
    transform = cv.getPerspectiveTransform(source, target)
    image = cv.warpPerspective(
        scene(**kwargs), transform, (1680, 1680), borderValue=(192, 201, 209)
    )
    points = cv.perspectiveTransform(2 * LANDMARKS, transform)
    return image, points.reshape(-1, 4)


if __name__ == "__main__":
    photo, lines = example()
    cv.imwrite(str(HERE / "angled.png"), photo)
    print(
        "python measure.py examples/angled.png",
        *("--line " + " ".join(str(round(x)) for x in line) for line in lines),
    )
