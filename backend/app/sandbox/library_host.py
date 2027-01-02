"""Runs any Python OCR library, as its engine settings describe.

Started with the engine's own Python, which has the library but not Foliotext. So this file uses
only the standard library, NumPy and Pillow. One JSON message per line, both ways.
"""

import importlib
import importlib.util
import json
import sys
from importlib.metadata import version
from pathlib import Path


def find(name):
    """ "rapidocr.RapidOCR" -> the class RapidOCR in the module rapidocr."""
    module, _, member = name.rpartition(".")
    if module == "line_engines" and module not in sys.modules:
        # Foliotext's own helper, by its exact place: this process does not search our folder.
        place = importlib.util.spec_from_file_location(
            module, Path(__file__).with_name(f"{module}.py")
        )
        sys.modules[module] = importlib.util.module_from_spec(place)
        place.loader.exec_module(sys.modules[module])
    return getattr(importlib.import_module(module), member)


def plain(value, depth=0):
    """Library objects to lists, numbers and text."""
    if value is None or isinstance(value, str | bool | int | float):
        return value
    if depth > 14:
        return None
    if hasattr(value, "tolist"):
        return plain(value.tolist(), depth + 1)
    if isinstance(value, dict):
        return {str(key): plain(item, depth + 1) for key, item in value.items()}
    if isinstance(value, list | tuple | set) or hasattr(value, "__iter__"):
        return [plain(item, depth + 1) for item in value]
    return None


class Host:
    def start(self, create, read, version_of, languages):
        options = {
            # A part of the engine that has to be made first.
            name: find(value["call"])(**value.get("with", {}))
            if isinstance(value, dict) and "call" in value
            else value
            for name, value in create.get("with", {}).items()
        }
        if create.get("languages_as"):
            options[create["languages_as"]] = languages or ["en"]
        self.rules = read
        self.engine = find(create["call"])(**options)
        return {"version": version(version_of)}

    def read(self, image, **_others):
        import numpy
        from PIL import Image

        with Image.open(image) as opened:
            # Always pixels, never a name: some libraries would also follow links.
            picture = numpy.asarray(opened.convert("RGB"))
        if self.rules.get("image") == "bgr":
            picture = numpy.ascontiguousarray(picture[:, :, ::-1])
        call = getattr(self.engine, self.rules["method"]) if "method" in self.rules else self.engine
        given = [picture] if self.rules.get("as_list") else picture
        if self.rules.get("image") == "file":
            # Frameworks want a file. It is the page Foliotext prepared, never a name from outside.
            given = image
        result = call(given, **self.rules.get("with", {}))
        if self.rules.get("first"):
            result = next(iter(result))
        for step in self.rules.get("then", "").split(".") if "then" in self.rules else []:
            result = getattr(result, step)
            result = result() if callable(result) else result
        if "keep" in self.rules:
            get = result.get if hasattr(result, "get") else lambda name: getattr(result, name, None)
            result = {name: get(name) for name in self.rules["keep"]}
        return plain(result)


def main():
    # Libraries sometimes print. Only answers may reach the real output.
    answers, sys.stdout = sys.stdout, sys.stderr
    host = Host()
    for line in sys.stdin:
        request = json.loads(line)
        try:
            operation = {"start": host.start, "read": host.read}[request["operation"]]
            message = {"ok": operation(**request["details"])}
        except Exception as error:
            message = {"failed": type(error).__name__}
        answers.write(json.dumps(message) + "\n")
        answers.flush()


if __name__ == "__main__":
    main()
