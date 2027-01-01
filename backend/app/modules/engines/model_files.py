"""An engine's model files: fetched once from their official source, then never changed.

They are fetched before any document is involved. After that the engine reads without a network,
and only with files that still have the fingerprints they arrived with.
"""

import hashlib
import json
import shutil
from functools import lru_cache
from pathlib import Path

from pydantic import BaseModel

RECORD = "models.json"
# What an engine loads. Libraries also keep notes and logs of their own there, which change.
MODEL_TYPES = {
    ".bin",
    ".data",
    ".gguf",
    ".h5",
    ".json",
    ".onnx",
    ".ort",
    ".pdiparams",
    ".pdmodel",
    ".pt",
    ".pth",
    ".safetensors",
    ".yaml",
    ".yml",
}


class ModelRecord(BaseModel):
    languages: list[str]
    files: dict[str, str]


def models_folder(library: Path) -> Path:
    return library / "models"


def _files(library: Path) -> list[Path]:
    found = models_folder(library).rglob("*")
    return sorted(path for path in found if path.is_file() and path.suffix in MODEL_TYPES)


@lru_cache(maxsize=2000)
def _fingerprint(path: Path, _size: int, _changed: int) -> str:
    """Worked out again only when the file's size or time is different."""
    with path.open("rb") as file:
        return hashlib.file_digest(file, "sha256").hexdigest()


def _fingerprints(library: Path) -> dict[str, str]:
    prints = {}
    for path in _files(library):
        facts = path.stat()
        name = path.relative_to(models_folder(library)).as_posix()
        prints[name] = _fingerprint(path, facts.st_size, facts.st_mtime_ns)
    return prints


def load_record(library: Path) -> ModelRecord | None:
    try:
        return ModelRecord.model_validate(json.loads((library / RECORD).read_text("utf-8")))
    except (FileNotFoundError, ValueError):
        return None


def save_record(library: Path, languages: list[str]) -> None:
    before = load_record(library)
    known = set(before.languages if before else []) | set(languages)
    record = ModelRecord(languages=sorted(known), files=_fingerprints(library))
    temporary = library / f"{RECORD}.new"
    temporary.write_text(record.model_dump_json(indent=1), encoding="utf-8")
    temporary.replace(library / RECORD)


def forget_models(library: Path) -> None:
    (library / RECORD).unlink(missing_ok=True)
    shutil.rmtree(models_folder(library), ignore_errors=True)


def are_unchanged(library: Path, record: ModelRecord) -> bool:
    now = _fingerprints(library)
    return all(now.get(name) == print_ for name, print_ in record.files.items())
