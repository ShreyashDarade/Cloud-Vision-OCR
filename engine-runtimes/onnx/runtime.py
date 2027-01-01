"""RapidOCR, run as an isolated program. One JSON message per line, both ways."""

import json
import sys

import numpy as np
from PIL import Image

LONGEST_SIDE = 6000
engines = {}


def start(**_details):
    from importlib.metadata import version

    from rapidocr import RapidOCR

    # The library shrinks anything above 2000 pixels unless told otherwise.
    engines["rapidocr"] = RapidOCR(
        params={"Global.max_side_len": LONGEST_SIDE, "Global.log_level": "critical"}
    )
    return {"version": version("rapidocr")}


def read(image, **_details):
    # Opened here and passed as pixels: given a string, the library would also follow links.
    with Image.open(image) as opened:
        picture = np.asarray(opened.convert("RGB"))[:, :, ::-1]
    height, width = picture.shape[:2]
    result = engines["rapidocr"](picture, return_word_box=True)
    if result.txts is None:
        return {"lines": []}

    def box(corners):
        points = np.asarray(corners, dtype=float)
        x0, y0 = points.min(axis=0)
        x1, y1 = points.max(axis=0)
        return {"x0": x0 / width, "y0": y0 / height, "x1": x1 / width, "y1": y1 / height}

    lines = []
    for corners, text, score, words in zip(
        result.boxes, result.txts, result.scores, result.word_results, strict=False
    ):
        lines.append(
            {
                "text": text,
                "confidence": float(score),
                "box": box(corners),
                "words": [
                    {"text": word[0], "confidence": float(word[1]), "box": box(word[2])}
                    for word in words
                    if word and word[0] and word[2] is not None
                ],
            }
        )
    return {"lines": lines}


def main():
    answers, sys.stdout = sys.stdout, sys.stderr
    operations = {"start": start, "read": read}
    for message in sys.stdin:
        request = json.loads(message)
        try:
            answer = {"ok": operations[request["operation"]](**request["details"])}
        except Exception as error:
            answer = {"failed": type(error).__name__}
        answers.write(json.dumps(answer) + "\n")
        answers.flush()


if __name__ == "__main__":
    main()
