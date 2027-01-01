"""RapidOCR: finds lines of print and reads each one with small neural networks."""

from importlib.metadata import version
from pathlib import Path
from typing import Any

import numpy as np
from PIL import Image
from rapidocr import RapidOCR

# The library shrinks anything above 2000 pixels unless told otherwise, and small print is lost.
LONGEST_SIDE = 6000


class Reader:
    version = version("rapidocr")

    def start(self) -> None:
        self.engine = RapidOCR(
            params={
                "Global.max_side_len": LONGEST_SIDE,
                "Global.log_level": "critical",
            }
        )

    def read(self, image: Path, languages: list[str], dpi: int) -> dict[str, Any]:
        # Passed as pixels: given a name, the library would also follow links.
        with Image.open(image) as opened:
            picture = np.asarray(opened.convert("RGB"))[:, :, ::-1]

        found = self.engine(picture, return_word_box=True)
        if found.txts is None:
            return {"lines": []}

        height, width = picture.shape[:2]
        rows = zip(found.boxes, found.txts, found.scores, found.word_results, strict=False)
        return {
            "lines": [
                {
                    "text": text,
                    "confidence": float(score),
                    "box": to_box(corners, width, height),
                    "words": [
                        {
                            "text": word[0],
                            "confidence": float(word[1]),
                            "box": to_box(word[2], width, height),
                        }
                        for word in words
                        if word and word[0] and word[2] is not None
                    ],
                }
                for corners, text, score, words in rows
            ]
        }


def to_box(corners: Any, width: int, height: int) -> dict[str, float]:
    """Four corner points in pixels, to a box from 0 to 1 measured from the top left."""
    points = np.asarray(corners, dtype=float)
    left, top = points.min(axis=0)
    right, bottom = points.max(axis=0)
    return {
        "x0": left / width,
        "y0": top / height,
        "x1": right / width,
        "y1": bottom / height,
    }
