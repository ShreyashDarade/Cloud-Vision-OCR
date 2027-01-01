"""Decides what kind of page this is. The order matters: the first match wins.

These levels are starting values. docs/engines/page-handling.md records where each one
came from and how it did on real documents.
"""

from foliotext.modules.inspection.contract import PageInspection, PageSigns

BLANK_INK = 0.0008
BAD_TEXT = 0.03
FULL_PAGE_IMAGE = 0.8
FEW_CHARACTERS = 50
SOME_CHARACTERS = 10
MOSTLY_INVISIBLE = 0.9
PHOTO_SCORE = 0.5
IMAGE_REGION = 0.05
MANY_SHAPES = 20
STRAY_INK = 0.25


def classify(signs: PageSigns) -> PageInspection:
    kind, reason = _decide(signs)
    return PageInspection(signs=signs, kind=kind, reason=reason)  # type: ignore[arg-type]


def _decide(signs: PageSigns) -> tuple[str, str]:
    shown = signs.visible_characters
    characters = shown + signs.invisible_characters
    image = signs.largest_image_share

    if signs.ink_share < BLANK_INK:
        return "blank", "Nothing is drawn on this page."
    if shown >= SOME_CHARACTERS and signs.bad_characters / characters > BAD_TEXT:
        share = round(100 * signs.bad_characters / characters)
        return (
            "damaged_text",
            f"{share}% of the text in the file is unreadable, so it is read again.",
        )
    if image >= FULL_PAGE_IMAGE:
        percent = round(image * 100)
        if (
            characters >= SOME_CHARACTERS
            and signs.invisible_characters / characters > MOSTLY_INVISIBLE
        ):
            return "scanned_ocr", "A scan with text added by earlier OCR, which is read again."
        if shown < FEW_CHARACTERS:
            if signs.photo_score >= PHOTO_SCORE:
                return (
                    "photographed",
                    f"An image that looks like a photo: {_join(signs.photo_signs)}.",
                )
            return "scanned", f"One flat image covers {percent}% of the page."
    if shown >= SOME_CHARACTERS:
        regions = [box for box in signs.image_regions if box.area >= IMAGE_REGION]
        if regions:
            count = "An image" if len(regions) == 1 else f"{len(regions)} images"
            return "mixed", f"{count} on a page that also has its own text."
        if signs.ink_outside_text <= STRAY_INK or signs.shapes:
            return "digital", "The file already contains this page's text."
        return "unsure", "Much of what is drawn is not in the file's text."
    if signs.shapes >= MANY_SHAPES:
        return "outlined", "The letters are drawn as shapes, not stored as text."
    return "unsure", "This page does not fit a known type, so all of it is read."


def _join(signs: list[str]) -> str:
    return " and ".join(", ".join(signs).rsplit(", ", 1)) if signs else "several small signs"
