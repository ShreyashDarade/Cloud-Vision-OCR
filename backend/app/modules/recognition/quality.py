"""Warnings about a reading, and cleaning of text nobody can see."""

import re
import unicodedata
from collections import Counter

LOW_CONFIDENCE = 0.6
REPEATS = 12


def remove_invisible(text: str) -> tuple[str, bool]:
    """Drop characters with no visible form that can carry hidden instructions.

    Joiners are kept: Hindi, Arabic and emoji need them.
    """
    kept = []
    for letter in text:
        code = ord(letter)
        hidden = (
            0xE0000 <= code <= 0xE01EF
            or 0xFE00 <= code <= 0xFE0E
            or code in (0x200B, 0x2060, 0x2061, 0x2062, 0x2063, 0x2064, 0xFEFF, 0x00AD)
            or 0x202A <= code <= 0x202E
            or 0x2066 <= code <= 0x2069
            or (unicodedata.category(letter) == "Cc" and letter not in "\n\t")
        )
        if not hidden:
            kept.append(letter)
    clean = "".join(kept)
    return clean, clean != text


def find_flags(text: str, confidence: float | None) -> list[str]:
    flags = []
    if not text.strip():
        flags.append("no_text_found")
    elif confidence is not None and confidence < LOW_CONFIDENCE:
        flags.append("low_confidence")
    if _repeats(text):
        flags.append("repeats")
    return flags


def _repeats(text: str) -> bool:
    """A model that is stuck writes the same long line again and again."""
    lines = [line.strip() for line in text.splitlines() if len(line.strip()) > 15]
    return bool(lines) and Counter(lines).most_common(1)[0][1] >= REPEATS


def compare(first: str, second: str) -> dict[str, object]:
    """How two readings of a page differ. Numbers are compared exactly."""

    def words(text: str) -> Counter[str]:
        return Counter(re.findall(r"\w+", text.casefold()))

    def numbers(text: str) -> Counter[str]:
        return Counter(re.findall(r"\d[\d.,:/-]*\d|\d", text))

    left, right = words(first), words(second)
    return {
        "only_first": sum((left - right).values()) / max(sum(left.values()), 1),
        "only_second": sum((right - left).values()) / max(sum(right.values()), 1),
        "numbers_only_first": sorted((numbers(first) - numbers(second)).keys())[:50],
        "numbers_only_second": sorted((numbers(second) - numbers(first)).keys())[:50],
    }
