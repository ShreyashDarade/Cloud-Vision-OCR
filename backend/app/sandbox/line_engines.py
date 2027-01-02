"""Engines that read one line at a time: find the lines on a page, then read each of them.

Runs beside library_host.py with the engine's own Python. Which models to use comes from the
engine settings.
"""

import hashlib
import math
import os
import unicodedata
from pathlib import Path


def fetched(address, sha256):
    """A model file, downloaded once. It must be exactly the one the settings name."""
    place = Path(os.environ["FOLIOTEXT_MODELS"]) / f"{sha256[:16]}-{address.rsplit('/', 1)[-1]}"
    if not place.exists():
        import requests

        answer = requests.get(address, timeout=600)
        answer.raise_for_status()
        if hashlib.sha256(answer.content).hexdigest() != sha256:
            raise ValueError("the model file is not the expected one")
        place.write_bytes(answer.content)
    return place


class TrOCR:
    """Reads lines with TrOCR. It cannot find them, so RapidOCR's line finder does that."""

    def __init__(self, model, revision, at_once=8):
        from rapidocr import RapidOCR
        from transformers import TrOCRProcessor, VisionEncoderDecoderModel

        self.finder = RapidOCR(params={"Global.max_side_len": 6000, "Global.log_level": "critical"})
        self.prepare = TrOCRProcessor.from_pretrained(model, revision=revision)
        self.model = VisionEncoderDecoderModel.from_pretrained(
            model, revision=revision, use_safetensors=True
        ).eval()
        self.at_once = at_once

    def __call__(self, picture):
        import torch
        from PIL import Image

        found = self.finder(picture[:, :, ::-1], use_det=True, use_cls=False, use_rec=False).boxes
        found = [] if found is None else found
        rows = in_rows([[(float(x), float(y)) for x, y in box] for box in found])
        page = Image.fromarray(picture)
        lines = []
        for start in range(0, len(rows), self.at_once):
            some = rows[start : start + self.at_once]
            pixels = self.prepare(images=[cut(page, row) for row in some], return_tensors="pt")
            with torch.inference_mode():
                made = self.model.generate(
                    pixels.pixel_values,
                    max_new_tokens=128,
                    num_beams=1,
                    output_scores=True,
                    return_dict_in_generate=True,
                )
                scores = self.model.compute_transition_scores(
                    made.sequences, made.scores, normalize_logits=True
                )
            texts = self.prepare.batch_decode(made.sequences, skip_special_tokens=True)
            # Shorter lines are filled up to the longest one. Only real letters count.
            real = (
                made.sequences[:, -scores.shape[1] :] != self.model.generation_config.pad_token_id
            )
            sure = (scores.where(real, 0).sum(1) / real.sum(1)).exp().tolist()
            for box, text, confidence in zip(some, texts, sure, strict=True):
                lines.append({"text": text.strip(), "confidence": confidence, "box": box})
        return {"lines": lines}


class Kraken:
    """Finds baselines with Kraken's own page model, then reads along them."""

    def __init__(self, model):
        from kraken.configs import RecognitionInferenceConfig, SegmentationInferenceConfig
        from kraken.tasks import RecognitionTaskModel, SegmentationTaskModel

        common = {"accelerator": "cpu", "device": 1, "num_threads": os.cpu_count() or 1}
        self.finder = SegmentationTaskModel.load_model()
        self.reader = RecognitionTaskModel.load_model(fetched(**model))
        self.finding = SegmentationInferenceConfig(**common)
        # Without workers: the sandbox allows few processes.
        self.reading = RecognitionInferenceConfig(**common, batch_size=8, num_line_workers=0)

    def __call__(self, picture):
        from PIL import Image

        page = Image.fromarray(picture)
        found = self.finder.predict(page, self.finding)
        lines = []
        if found.lines:
            for record in self.reader.predict(page, found, self.reading):
                sure = [float(value) for value in record.confidences]
                lines.append(
                    {
                        # Its model writes an accent as a sign of its own.
                        "text": unicodedata.normalize("NFC", record.prediction).strip(),
                        "confidence": sum(sure) / len(sure) if sure else 0.0,
                        "box": [[float(x), float(y)] for x, y in record.boundary],
                    }
                )
        return {"lines": lines}


def in_rows(boxes):
    """Join pieces that stand side by side. A line finder often stops at a wide gap in writing.

    Pieces further apart than twice their height stay separate, so columns are not mixed.
    """
    rows = []
    for box in sorted(boxes, key=lambda box: min(x for x, _ in box)):
        height = (math.dist(box[0], box[3]) + math.dist(box[1], box[2])) / 2
        for row in rows:
            last = row[-1]
            tall = (math.dist(last[0], last[3]) + math.dist(last[1], last[2])) / 2
            gap = (box[0][0] + box[3][0] - last[1][0] - last[2][0]) / 2
            # The edges that face each other, which also works for writing that slopes.
            step = abs((box[0][1] + box[3][1] - last[1][1] - last[2][1]) / 2)
            similar = min(height, tall) > 0.5 * max(height, tall)
            if similar and step < 0.4 * min(height, tall) and -tall < gap < 2 * min(height, tall):
                row.append(box)
                break
        else:
            rows.append([box])
    joined = [[row[0][0], row[-1][1], row[-1][2], row[0][3]] for row in rows]
    return sorted(joined, key=lambda box: min(y for _, y in box))


def cut(page, box):
    """One line, turned level."""
    from PIL import Image

    top_left, top_right, bottom_right, bottom_left = box
    width = max(round(math.dist(top_left, top_right)), 8)
    height = max(
        round((math.dist(top_left, bottom_left) + math.dist(top_right, bottom_right)) / 2), 8
    )
    corners = (*top_left, *bottom_left, *bottom_right, *top_right)
    return page.transform((width, height), Image.Transform.QUAD, corners, Image.Resampling.BICUBIC)
