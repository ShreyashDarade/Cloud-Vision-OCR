"""Runs the Tesseract program on a page image. Runs inside the sandbox."""

import csv
import io
import os
import re
import subprocess
from pathlib import Path
from typing import Any

from PIL import Image

from foliotext.sandbox.protocol import Refused, serve

PROGRAM = os.environ.get("TESSERACT_PROGRAM", "tesseract")


def _run(*arguments: str) -> str:
    result = subprocess.run(
        [PROGRAM, *arguments],
        capture_output=True,
        check=False,
        env={**os.environ, "OMP_THREAD_LIMIT": "2"},
    )
    if result.returncode:
        raise Refused("engine_stopped", "Tesseract could not read this page.")
    return result.stdout.decode("utf-8", "replace")


def start(**_details: Any) -> dict[str, Any]:
    version = re.search(r"v?(\d+(?:\.\d+)+)", _run("--version").splitlines()[0])
    found = _run("--list-langs").splitlines()[1:]
    return {
        "version": version.group(1) if version else "unknown",
        "languages": [
            name for name in found if "/" not in name and "\\" not in name and name != "osd"
        ],
        "finds_direction": "osd" in found,
    }


def direction(image: str) -> dict[str, Any] | None:
    """Which way up the page is, and its script. Nothing when the page has too little text."""
    try:
        text = _run(image, "stdout", "--psm", "0", "-l", "osd")
    except Refused:
        return None
    values = dict(line.split(": ", 1) for line in text.splitlines() if ": " in line)
    return {
        "quarter_turns": int(values.get("Rotate", 0)) // 90 % 4,
        "sure": float(values.get("Orientation confidence", 0)),
        "script": values.get("Script", ""),
        "script_sure": float(values.get("Script confidence", 0)),
    }


def read(image: str, languages: list[str], dpi: int = 300, **_details: Any) -> dict[str, Any]:
    with Image.open(image) as opened:
        width, height = opened.size
    table = _run(image, "stdout", "-l", "+".join(languages), "--psm", "3", "--dpi", str(dpi), "tsv")
    lines: dict[tuple[str, ...], list[dict[str, Any]]] = {}
    for row in csv.DictReader(io.StringIO(table), delimiter="\t", quoting=csv.QUOTE_NONE):
        text = (row["text"] or "").strip()
        score = float(row["conf"])
        # Rows for blocks and lines carry -1: no confidence, and no word either.
        if not text or score < 0:
            continue
        left, top = int(row["left"]), int(row["top"])
        box = {
            "x0": left / width,
            "y0": top / height,
            "x1": (left + int(row["width"])) / width,
            "y1": (top + int(row["height"])) / height,
        }
        place = (row["block_num"], row["par_num"], row["line_num"])
        lines.setdefault(place, []).append({"text": text, "confidence": score / 100, "box": box})
    return {
        "lines": [
            {
                "text": " ".join(word["text"] for word in words),
                "confidence": sum(word["confidence"] for word in words) / len(words),
                "box": {
                    "x0": min(word["box"]["x0"] for word in words),
                    "y0": min(word["box"]["y0"] for word in words),
                    "x1": max(word["box"]["x1"] for word in words),
                    "y1": max(word["box"]["y1"] for word in words),
                },
                "words": words,
                "paragraph": f"{place[0]}.{place[1]}",
            }
            for place, words in lines.items()
        ]
    }


if __name__ == "__main__":
    Path.cwd()
    serve({"start": start, "direction": direction, "read": read})
