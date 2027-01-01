"""Runs one engine as a separate program.

Started by Foliotext as `python -I host.py <engine folder>`. Requests arrive on standard input and
answers leave on standard output, one JSON message per line.
"""

import importlib.util
import json
import sys
from pathlib import Path
from typing import Any, Protocol


class Reader(Protocol):
    """What the reader.py of every engine provides."""

    version: str

    def start(self) -> None: ...

    def read(self, image: Path, languages: list[str], dpi: int) -> dict[str, Any]: ...


def load_reader(folder: Path) -> Reader:
    spec = importlib.util.spec_from_file_location("reader", folder / "reader.py")
    if spec is None or spec.loader is None:
        raise SystemExit(f"{folder.name} has no reader.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    reader: Reader = module.Reader()
    return reader


def answer(reader: Reader, operation: str, details: dict[str, Any]) -> dict[str, Any]:
    if operation == "start":
        reader.start()
        return {"version": reader.version}
    if operation == "read":
        return reader.read(
            Path(details["image"]),
            languages=details["languages"],
            dpi=details["dpi"],
        )
    raise ValueError(operation)


def main() -> None:
    # Libraries sometimes print. Only answers may reach the real output.
    answers, sys.stdout = sys.stdout, sys.stderr
    reader = load_reader(Path(__file__).parent / Path(sys.argv[1]).name)
    for line in sys.stdin:
        request = json.loads(line)
        try:
            message = {"ok": answer(reader, request["operation"], request["details"])}
        except Exception as error:
            message = {"failed": type(error).__name__}
        answers.write(json.dumps(message) + "\n")
        answers.flush()


if __name__ == "__main__":
    main()
