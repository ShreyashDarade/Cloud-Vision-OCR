"""Straightens and cleans page images. Runs inside the sandbox."""

import cv2
import numpy as np

from foliotext.sandbox.inspect_page import page_outline

LARGEST_TILT = 10.0
SMALLEST_TILT = 0.4


def flatten(picture: np.ndarray) -> np.ndarray | None:
    """Cut a photographed sheet out of its background and make it square."""
    scale = 1000 / max(picture.shape[:2])
    small = (
        cv2.resize(picture, None, fx=scale, fy=scale, interpolation=cv2.INTER_AREA)
        if scale < 1
        else picture
    )
    corners = page_outline(small)
    if corners is None:
        return None
    corners = corners / min(scale, 1.0)
    total, difference = corners.sum(axis=1), np.diff(corners, axis=1).ravel()
    ordered = np.array(
        [
            corners[total.argmin()],
            corners[difference.argmin()],
            corners[total.argmax()],
            corners[difference.argmax()],
        ],
        dtype=np.float32,
    )
    top_left, top_right, bottom_right, bottom_left = ordered
    width = int(
        max(np.linalg.norm(top_right - top_left), np.linalg.norm(bottom_right - bottom_left))
    )
    height = int(
        max(np.linalg.norm(bottom_left - top_left), np.linalg.norm(bottom_right - top_right))
    )
    if min(width, height) < 200:
        return None
    target = np.array(
        [[0, 0], [width - 1, 0], [width - 1, height - 1], [0, height - 1]], dtype=np.float32
    )
    matrix = cv2.getPerspectiveTransform(ordered, target)
    return cv2.warpPerspective(
        picture, matrix, (width, height), flags=cv2.INTER_CUBIC, borderMode=cv2.BORDER_REPLICATE
    )


def find_tilt(picture: np.ndarray) -> float:
    """The angle at which rows of text line up best, or 0 when nothing stands out."""
    gray = cv2.cvtColor(picture, cv2.COLOR_RGB2GRAY)
    scale = 900 / max(gray.shape)
    if scale < 1:
        gray = cv2.resize(gray, None, fx=scale, fy=scale, interpolation=cv2.INTER_AREA)
    marks = cv2.adaptiveThreshold(
        gray, 1, cv2.ADAPTIVE_THRESH_MEAN_C, cv2.THRESH_BINARY_INV, 31, 15
    )
    margin = [max(side // 20, 1) for side in marks.shape]
    marks = marks[margin[0] : -margin[0], margin[1] : -margin[1]].astype(np.float32)

    def sharpness(angle: float) -> float:
        rows, columns = marks.shape
        matrix = cv2.getRotationMatrix2D((columns / 2, rows / 2), angle, 1)
        profile = cv2.warpAffine(marks, matrix, (columns, rows), flags=cv2.INTER_LINEAR).sum(axis=1)
        return float(np.square(np.diff(profile)).sum())

    level = sharpness(0.0)
    best = max(np.arange(-LARGEST_TILT, LARGEST_TILT + 0.1, 1.0), key=sharpness)
    best = max(np.arange(best - 1, best + 1.01, 0.1), key=sharpness)
    clear = sharpness(float(best)) > 1.15 * level
    return float(best) if clear and abs(best) >= SMALLEST_TILT else 0.0


def turn(picture: np.ndarray, angle: float) -> np.ndarray:
    rows, columns = picture.shape[:2]
    matrix = cv2.getRotationMatrix2D((columns / 2, rows / 2), angle, 1)
    paper = [int(value) for value in np.median(picture.reshape(-1, 3), axis=0)]
    return cv2.warpAffine(
        picture,
        matrix,
        (columns, rows),
        flags=cv2.INTER_CUBIC,
        borderMode=cv2.BORDER_CONSTANT,
        borderValue=paper,
    )


def even_light(picture: np.ndarray) -> np.ndarray:
    """Divide out the shading, which removes shadows without touching the letters."""
    gray = cv2.cvtColor(picture, cv2.COLOR_RGB2GRAY)
    window = max(max(gray.shape) // 60, 15) | 1
    paper = cv2.medianBlur(
        cv2.dilate(gray, np.ones((window // 2, window // 2), np.uint8)), min(window, 101)
    )
    return cv2.cvtColor(cv2.divide(gray, paper, scale=255), cv2.COLOR_GRAY2RGB)
