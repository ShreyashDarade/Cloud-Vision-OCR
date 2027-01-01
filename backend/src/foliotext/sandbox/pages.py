"""The sandbox program that opens one document: counts, inspects and draws its pages."""

from pathlib import Path
from typing import Any

import numpy as np
from PIL import Image

from foliotext.sandbox import correct_page
from foliotext.sandbox.inspect_page import inspect_page
from foliotext.sandbox.open_file import OpenFile
from foliotext.sandbox.protocol import serve

opened: dict[str, OpenFile] = {}


def open_document(path: str, media_type: str, most_pixels: int) -> dict[str, int]:
    opened["file"] = OpenFile(Path(path), media_type, most_pixels)
    return {"pages": opened["file"].count}


def inspect(index: int, preview: str, preview_side: int) -> dict[str, Any]:
    file = opened["file"]
    signs = inspect_page(file, index)
    dpi = min(preview_side / (max(signs["width_pt"], signs["height_pt"]) / 72), 200)
    file.draw(index, dpi).save(preview, "JPEG", quality=82, optimize=True)
    return signs


def prepare(
    index: int,
    target: str,
    dpi: int,
    quarter_turns: int,
    straighten: bool,
    flatten: bool,
    clean: bool,
    most_bytes: int | None,
    region: list[float] | None = None,
) -> dict[str, Any]:
    """Draw a page the way one engine needs it, and say exactly what was done."""
    picture = np.asarray(opened["file"].draw(index, dpi))
    done: list[dict[str, Any]] = []
    if region:
        rows, columns = picture.shape[:2]
        x0, y0, x1, y1 = region
        picture = picture[
            int(y0 * rows) : int(y1 * rows) + 1, int(x0 * columns) : int(x1 * columns) + 1
        ]
    if quarter_turns % 4:
        picture = np.rot90(picture, k=-quarter_turns).copy()
        done.append({"name": "turned", "degrees": 90 * (quarter_turns % 4)})
    if flatten and (flat := correct_page.flatten(picture)) is not None:
        picture = flat
        done.append({"name": "flattened"})
    if straighten and (tilt := correct_page.find_tilt(picture)):
        picture = correct_page.turn(picture, tilt)
        done.append({"name": "straightened", "degrees": round(tilt, 1)})
    if clean:
        picture = correct_page.even_light(picture)
        done.append({"name": "evened_light"})
    image = Image.fromarray(np.ascontiguousarray(picture))
    image.save(target, "PNG", compress_level=3)
    if most_bytes and Path(target).stat().st_size > most_bytes:
        for quality in (92, 85, 75, 60):
            image.save(target, "JPEG", quality=quality)
            if Path(target).stat().st_size <= most_bytes:
                break
    kind = "image/png" if Path(target).read_bytes()[:4] == b"\x89PNG" else "image/jpeg"
    return {"width": image.width, "height": image.height, "corrections": done, "media_type": kind}


if __name__ == "__main__":
    serve({"open": open_document, "inspect": inspect, "prepare": prepare})
