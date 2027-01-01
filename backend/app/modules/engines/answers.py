"""Finds text, positions and confidence in any engine's answer, as its settings describe."""

import re
from typing import Any

from app.modules.engines.contract import Box, Line, PageReading, Table, Word


def pick(data: Any, path: str) -> Any:
    """Follow a path such as "pages.0.lines". A "*" means every item, and lists are joined."""
    if path in ("", "."):
        return data
    found, many = [data], False
    for step in path.split("."):
        following: list[Any] = []
        for item in found:
            if step == "*":
                many = True
                following += list(item.values()) if isinstance(item, dict) else list(item or [])
            elif isinstance(item, dict):
                if item.get(step) is not None:
                    following.append(item[step])
            elif isinstance(item, list | tuple) and step.lstrip("-").isdigit():
                place = int(step)
                if -len(item) <= place < len(item) and item[place] is not None:
                    following.append(item[place])
        found = following
    return found if many else (found[0] if found else None)


def _items(data: Any, rules: dict[str, Any]) -> list[Any]:
    """The things to go through, one for each line or word."""
    if "join" in rules:
        columns = [pick(data, path) or [] for path in rules["join"]]
        return [list(row) for row in zip(*columns, strict=False)]
    found = pick(data, rules.get("from", ""))
    items = found if isinstance(found, list) else []
    for name, wanted in rules.get("where", {}).items():
        items = [item for item in items if pick(item, name) == wanted]
    return items


def _number(value: Any) -> float | None:
    try:
        return float(value)
    except (TypeError, ValueError):
        return None


OTHER_NAMES = {
    "xmin": "x0",
    "ymin": "y0",
    "xmax": "x1",
    "ymax": "y1",
    "x": "left",
    "y": "top",
    "w": "width",
    "h": "height",
}


def _box(item: Any, rules: dict[str, Any], scale: tuple[float, float]) -> Box | None:
    """Every shape engines use for a position, turned into 0 to 1 from the top left."""
    where = rules.get("box")
    if where is None:
        return None
    if isinstance(where, dict):
        raw = {name: pick(item, path) for name, path in where.items()}
    else:
        raw = pick(item, where)
    if not raw:
        return None
    if isinstance(raw, str):
        # Azure writes a position as "D(page,x1,y1,...)".
        raw = re.findall(r"-?\d+(?:\.\d+)?", raw)[1:]
    if isinstance(raw, dict):
        lowered = {OTHER_NAMES.get(key.lower(), key.lower()): value for key, value in raw.items()}
        if {"x0", "y0", "x1", "y1"} <= lowered.keys():
            points = [(lowered["x0"], lowered["y0"]), (lowered["x1"], lowered["y1"])]
        elif "left" in lowered:
            left, top = lowered["left"] or 0, lowered["top"] or 0
            points = [(left, top), (left + lowered["width"], top + lowered["height"])]
        else:
            corners = lowered.get("vertices") or lowered.get("normalizedvertices") or []
            # Google leaves a coordinate out when it is zero.
            points = [(corner.get("x", 0), corner.get("y", 0)) for corner in corners]
    elif isinstance(raw[0], list | tuple):
        points = [(point[0], point[1]) for point in raw]
    elif len(raw) >= 4:
        points = list(zip(raw[::2], raw[1::2], strict=False))
    else:
        return None
    if not points:
        return None
    across = [float(x) / scale[0] for x, _ in points]
    down = [float(y) / scale[1] for _, y in points]
    edges = (min(across), min(down), max(across), max(down))
    x0, y0, x1, y1 = (min(max(edge, 0.0), 1.0) for edge in edges)
    return Box(x0=x0, y0=y0, x1=x1, y1=y1) if x1 > x0 and y1 > y0 else None


class AnswerReader:
    def __init__(self, rules: dict[str, Any], width: int, height: int) -> None:
        self.rules = rules
        self.scale = (1.0, 1.0) if rules.get("units") == "share" else (float(width), float(height))
        self.out_of = float(rules.get("confidence_out_of", 1))
        self.full_text = ""

    def read(self, answer: Any) -> PageReading:
        if "page_size" in self.rules:
            across, down = (_number(pick(answer, path)) for path in self.rules["page_size"])
            self.scale = (across or 1.0, down or 1.0)
        if "text_ranges" in self.rules:
            self.full_text = str(pick(answer, self.rules["text_ranges"]["of"]) or "")
        lines = self._lines(answer)
        text = self._whole_text(answer)
        if text is None:
            text = "\n".join(line.text for line in lines)
        confidence = (
            _number(pick(answer, self.rules["page_confidence"]))
            if ("page_confidence" in self.rules)
            else _average(lines)
        )
        usage = {
            name: amount
            for name, path in self.rules.get("usage", {}).items()
            if (amount := _number(pick(answer, path))) is not None
        }
        return PageReading(
            text=text,
            markdown=text if self.rules.get("is_markdown") else None,
            confidence=confidence,
            lines=lines,
            tables=self._tables(answer),
            usage=usage,
        )

    def _whole_text(self, answer: Any) -> str | None:
        if "whole_text" not in self.rules:
            return None
        found = pick(answer, self.rules["whole_text"])
        if isinstance(found, list):
            return str(self.rules.get("whole_text_join", "")).join(str(part) for part in found)
        # Document models such as Granite-Docling mix places on the page into their text.
        return re.sub(r"<loc_\d+>", "", str(found)) if found is not None else ""

    def _text(self, item: Any, rules: dict[str, Any]) -> str:
        if "letters" in rules:
            return "".join(pick(item, rules["letters"]) or [])
        if "text_ranges" in self.rules:
            # Google gives places in the whole text. It leaves a start out when it is zero.
            ranges = pick(item, self.rules["text_ranges"]["at"]) or []
            return "".join(
                self.full_text[int(part.get("startIndex", 0)) : int(part.get("endIndex", 0))]
                for part in ranges
            ).strip()
        return str(pick(item, rules["text"]) or "") if "text" in rules else ""

    def _confidence(self, item: Any, rules: dict[str, Any]) -> float | None:
        score = _number(pick(item, rules["confidence"])) if "confidence" in rules else None
        return min(max(score / self.out_of, 0.0), 1.0) if score is not None else None

    def _words(self, item: Any, rules: dict[str, Any] | None) -> list[Word]:
        words = []
        for entry in _items(item, rules) if rules else []:
            text = self._text(entry, rules)  # type: ignore[arg-type]
            if text.strip():
                words.append(
                    Word(
                        text=text,
                        confidence=self._confidence(entry, rules),  # type: ignore[arg-type]
                        box=_box(entry, rules, self.scale),  # type: ignore[arg-type]
                    )
                )
        return words

    def _lines(self, answer: Any) -> list[Line]:
        if "only_words" in self.rules:
            return _lines_from(self._words(answer, self.rules["only_words"]))
        if "from" not in self.rules and "join" not in self.rules:
            return []
        loose = self._words(answer, self.rules.get("loose_words"))
        lines = []
        for item in _items(answer, self.rules):
            words = self._words(item, self.rules.get("words"))
            box = _box(item, self.rules, self.scale)
            if loose and box:
                words = [word for word in loose if word.box and word.box.overlap(box) > 0.6]
            text = self._text(item, self.rules) or " ".join(word.text for word in words)
            if not text.strip():
                continue
            confidence = self._confidence(item, self.rules)
            if confidence is None:
                confidence = _average(words)
            lines.append(Line(text=text, confidence=confidence, box=box, words=words))
        return lines

    def _tables(self, answer: Any) -> list[Table]:
        rules = self.rules.get("tables")
        tables = []
        for item in pick(answer, rules["from"]) or [] if rules else []:
            rows = int(pick(item, rules["rows"]) or 0)
            columns = int(pick(item, rules["columns"]) or 0)
            if not 0 < rows * columns <= 20_000:
                continue
            grid = [[""] * columns for _ in range(rows)]
            for cell in pick(item, rules["cells"]) or []:
                row, column = (
                    int(pick(cell, rules["row"]) or 0),
                    int(pick(cell, rules["column"]) or 0),
                )
                if row < rows and column < columns:
                    grid[row][column] = str(pick(cell, rules["text"]) or "")
            tables.append(Table(rows=grid))
        return tables


def _lines_from(words: list[Word]) -> list[Line]:
    """Some engines give only words. Words beside each other, in reading order, make a line."""
    rows: list[list[Word]] = []
    for word in words:
        last = rows[-1][-1].box if rows else None
        if last and word.box and word.box.x0 >= last.x0:
            middle = (word.box.y0 + word.box.y1) / 2
            if last.y0 <= middle <= last.y1:
                rows[-1].append(word)
                continue
        rows.append([word])
    lines = []
    for row in rows:
        boxes = [word.box for word in row if word.box]
        around = (
            Box(
                x0=min(box.x0 for box in boxes),
                y0=min(box.y0 for box in boxes),
                x1=max(box.x1 for box in boxes),
                y1=max(box.y1 for box in boxes),
            )
            if boxes
            else None
        )
        text = " ".join(word.text for word in row)
        lines.append(Line(text=text, confidence=_average(row), box=around, words=row))
    return lines


def _average(parts: list[Line] | list[Word]) -> float | None:
    """Longer parts count for more. Nothing is reported when the engine reported nothing."""
    scored = [(part.confidence, len(part.text)) for part in parts if part.confidence is not None]
    letters = sum(length for _, length in scored)
    return sum(score * length for score, length in scored) / letters if letters else None
