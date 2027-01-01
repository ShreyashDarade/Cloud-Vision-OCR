"""Measures one page: its text, images, ink and signs of a camera. Runs inside the sandbox."""

import unicodedata
from typing import Any

import cv2
import numpy as np
import pypdfium2.raw as raw

from foliotext.sandbox.open_file import OpenFile, character, text_mode

INSPECT_DPI = 100
NOT_DRAWN = {raw.FPDF_TEXTRENDERMODE_INVISIBLE, raw.FPDF_TEXTRENDERMODE_CLIP}
Box = tuple[float, float, float, float]


def inspect_page(file: OpenFile, index: int) -> dict[str, Any]:
    picture = np.asarray(file.draw(index, INSPECT_DPI).convert("L"))
    ink = _ink(picture)
    signs: dict[str, Any] = {"number": index + 1, "from_pdf": file.is_pdf}
    signs["ink_share"] = float(ink.mean())
    if file.is_pdf:
        signs |= _pdf_signs(file, index, picture, ink)
    else:
        frame = file.frame(index)
        dpi = file.frame_dpi(frame)
        signs |= {
            "width_pt": frame.width / dpi * 72,
            "height_pt": frame.height / dpi * 72,
            "largest_image_share": 1.0,
            "source_dpi": dpi,
        }
    if signs["largest_image_share"] >= 0.8:
        score, found = _photo_signs(np.asarray(file.draw(index, INSPECT_DPI)), file.camera())
        signs |= {"photo_score": score, "photo_signs": found}
    return signs


def _ink(gray: np.ndarray) -> np.ndarray:
    """Marks are pixels clearly darker or lighter than the paper around them."""
    paper = (
        cv2.medianBlur(gray, 51) if min(gray.shape) > 51 else np.full_like(gray, np.median(gray))
    )
    return cv2.absdiff(gray, paper) > 40


def _pdf_signs(file: OpenFile, index: int, picture: np.ndarray, ink: np.ndarray) -> dict[str, Any]:
    page = file.pdf[index]
    width, height = page.get_size()
    left, bottom, right, top = page.get_bbox()
    turn = page.get_rotation()

    def place(box: tuple[float, ...]) -> Box:
        """PDF points, origin bottom left, to 0..1 from the top left of the turned page."""
        across = [(box[0] - left) / (right - left), (box[2] - left) / (right - left)]
        down = [1 - (box[3] - bottom) / (top - bottom), 1 - (box[1] - bottom) / (top - bottom)]
        x0, x1, y0, y1 = across[0], across[1], down[0], down[1]
        if turn == 90:
            x0, x1, y0, y1 = 1 - y1, 1 - y0, x0, x1
        elif turn == 180:
            x0, x1, y0, y1 = 1 - x1, 1 - x0, 1 - y1, 1 - y0
        elif turn == 270:
            x0, x1, y0, y1 = y0, y1, 1 - x1, 1 - x0
        return x0, y0, x1, y1

    images, shapes, largest, dpi = [], 0, 0.0, None
    for item in page.get_objects(max_depth=4):
        if item.type == raw.FPDF_PAGEOBJ_IMAGE:
            box = _clip(place(item.get_bounds()))
            share = (box[2] - box[0]) * (box[3] - box[1])
            images.append(box)
            if share > largest:
                largest = share
                pixels_wide, pixels_high = item.get_px_size()
                inches = (box[2] - box[0]) * width / 72, (box[3] - box[1]) * height / 72
                if min(inches) > 0:
                    sides = sorted((pixels_wide, pixels_high)), sorted(inches)
                    dpi = sides[0][1] / sides[1][1]
        elif item.type in (raw.FPDF_PAGEOBJ_PATH, raw.FPDF_PAGEOBJ_SHADING):
            shapes += 1

    text = _read_text(page, place, picture)
    covered = np.zeros_like(ink)
    for x0, y0, x1, y1 in [*(line["box"] for line in text["lines"]), *images]:
        rows, columns = ink.shape
        covered[
            max(int(y0 * rows) - 3, 0) : int(y1 * rows) + 4,
            max(int(x0 * columns) - 3, 0) : int(x1 * columns) + 4,
        ] = True
    total = int(ink.sum())
    has_text = text["visible_characters"] >= 10
    return {
        "width_pt": width,
        "height_pt": height,
        "largest_image_share": min(largest, 1.0),
        "source_dpi": dpi,
        "shapes": shapes,
        "ink_outside_text": float((ink & ~covered).sum() / total) if total else 0.0,
        "image_regions": [_box(box) for box in _merge(images)]
        if has_text and largest < 0.8
        else [],
        **{key: value for key, value in text.items() if key not in ("lines", "hidden_lines")},
        "lines": [_line(line) for line in text["lines"]],
        "hidden_lines": [_line(line) for line in text["hidden_lines"]],
    }


def _read_text(page: Any, place: Any, picture: np.ndarray) -> dict[str, Any]:
    text_page = page.get_textpage()
    lines: list[dict[str, Any]] = []
    current: dict[str, Any] = {"words": [], "drawn": [], "open": False}
    visible = invisible = bad = 0
    earlier = []

    def end_line() -> None:
        if current["words"]:
            lines.append({"words": current["words"], "drawn": current["drawn"]})
        current.update(words=[], drawn=[], open=False)

    for index in range(text_page.count_chars()):
        letter, edges, mapped = character(text_page, index)
        if letter in "\r\n":
            end_line()
            continue
        if letter.isspace():
            current["open"] = False
            continue
        drawn = text_mode(text_page, index) not in NOT_DRAWN
        if drawn:
            visible += 1
            # Private-use letters and failed mappings look like text but mean nothing.
            if (
                not mapped
                or letter == "\ufffd"
                or unicodedata.category(letter) in ("Co", "Cn", "Cc")
            ):
                bad += 1
        else:
            invisible += 1
        if edges is None:
            continue
        box = place(edges)
        if current["open"]:
            word = current["words"][-1]
            word["text"] += letter
            word["box"] = _around(word["box"], box)
        else:
            current["words"].append({"text": letter, "box": box})
            current["open"] = True
        current["drawn"].append(drawn)
    end_line()

    shown, hidden = [], []
    for line in lines:
        box = line["words"][0]["box"]
        for word in line["words"][1:]:
            box = _around(box, word["box"])
        entry = {
            "text": " ".join(word["text"] for word in line["words"]),
            "box": box,
            "words": line["words"],
        }
        if not all(line["drawn"]):
            earlier.append(entry["text"])
        elif _can_be_seen(box, picture):
            shown.append(entry)
        else:
            hidden.append(entry)
    return {
        "lines": shown,
        "hidden_lines": hidden,
        "earlier_ocr": "\n".join(earlier),
        "visible_characters": visible,
        "invisible_characters": invisible,
        "bad_characters": bad,
    }


def _can_be_seen(box: Box, picture: np.ndarray) -> bool:
    """White on white, off the page or too small to see all count as hidden."""
    rows, columns = picture.shape
    x0, y0, x1, y1 = _clip(box)
    if (x1 - x0) * (y1 - y0) <= 0 or (y1 - y0) * rows < 2:
        return False
    patch = picture[int(y0 * rows) : int(y1 * rows) + 1, int(x0 * columns) : int(x1 * columns) + 1]
    return patch.size > 0 and int(patch.max()) - int(patch.min()) >= 24


def _photo_signs(picture: np.ndarray, camera: bool) -> tuple[float, list[str]]:
    gray = cv2.cvtColor(picture, cv2.COLOR_RGB2GRAY)
    rows, columns = gray.shape
    score, found = 0.0, []
    if camera:
        score, found = 0.45, ["camera details in the file"]
    outline = page_outline(picture)
    if outline is not None:
        score += 0.4
        found.append("the edges of the paper are visible")
    paper = cv2.GaussianBlur(
        cv2.dilate(gray, np.ones((15, 15), np.uint8)), (0, 0), max(rows, columns) / 30
    )
    spread = float(np.percentile(paper, 95) - np.percentile(paper, 5))
    if spread > 45:
        score += 0.35
        found.append("uneven light")
    edge = max(min(rows, columns) // 50, 2)
    border = np.concatenate(
        [gray[:edge].ravel(), gray[-edge:].ravel(), gray[:, :edge].ravel(), gray[:, -edge:].ravel()]
    )
    if float(border.std()) > 30:
        score += 0.15
        found.append("something other than paper at the edges")
    return min(score, 1.0), found


def page_outline(picture: np.ndarray) -> np.ndarray | None:
    """The four corners of a sheet of paper lying on something else, or nothing."""
    gray = cv2.GaussianBlur(cv2.cvtColor(picture, cv2.COLOR_RGB2GRAY), (5, 5), 0)
    area = gray.shape[0] * gray.shape[1]
    _, light = cv2.threshold(gray, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    edges = cv2.dilate(cv2.Canny(gray, 50, 150), np.ones((3, 3), np.uint8))
    closed = cv2.morphologyEx(light, cv2.MORPH_CLOSE, np.ones((15, 15), np.uint8))
    for mask in (closed, edges):
        outlines, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        for outline in sorted(outlines, key=cv2.contourArea, reverse=True)[:3]:
            hull = cv2.convexHull(outline)
            corners = cv2.approxPolyDP(hull, 0.03 * cv2.arcLength(hull, True), True)
            share = cv2.contourArea(corners) / area
            # The whole picture is not a sheet lying on a table.
            if len(corners) == 4 and 0.25 < share < 0.93:
                return corners.reshape(4, 2).astype(np.float32)
    return None


def _clip(box: Box) -> Box:
    x0, y0, x1, y1 = (min(max(value, 0.0), 1.0) for value in box)
    return x0, y0, x1, y1


def _around(first: Box, second: Box) -> Box:
    return (
        min(first[0], second[0]),
        min(first[1], second[1]),
        max(first[2], second[2]),
        max(first[3], second[3]),
    )


def _merge(boxes: list[Box]) -> list[Box]:
    """Join touching images: scanners often store one picture as many strips."""
    merged: list[Box] = []
    for box in sorted(boxes, key=lambda item: (item[1], item[0]))[:500]:
        for place, other in enumerate(merged):
            if (
                box[0] <= other[2] + 0.01
                and box[2] >= other[0] - 0.01
                and box[1] <= other[3] + 0.01
                and box[3] >= other[1] - 0.01
            ):
                merged[place] = _around(box, other)
                break
        else:
            merged.append(box)
    return merged


def _box(box: Box) -> dict[str, float]:
    return dict(
        zip(("x0", "y0", "x1", "y1"), (round(value, 5) for value in _clip(box)), strict=True)
    )


def _line(line: dict[str, Any]) -> dict[str, Any]:
    words = [{"text": word["text"], "box": _box(word["box"])} for word in line["words"]]
    return {"text": line["text"], "box": _box(line["box"]), "words": words}
