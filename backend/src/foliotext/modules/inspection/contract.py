"""What the inspector learns about a page before anything reads it."""

from typing import Literal

from pydantic import BaseModel, Field

from foliotext.modules.engines.contract import Box, Line

PageKind = Literal[
    "blank",
    "damaged_text",
    "scanned_ocr",
    "scanned",
    "photographed",
    "mixed",
    "outlined",
    "digital",
    "unsure",
]


class PageSigns(BaseModel):
    """Plain measurements of one page. Classification uses nothing else."""

    number: int
    width_pt: float
    height_pt: float
    from_pdf: bool
    visible_characters: int = 0
    invisible_characters: int = 0
    bad_characters: int = 0
    largest_image_share: float = 0.0
    source_dpi: float | None = None
    shapes: int = 0
    ink_share: float = 0.0
    ink_outside_text: float = 0.0
    photo_score: float = 0.0
    photo_signs: list[str] = Field(default_factory=list)
    lines: list[Line] = Field(default_factory=list)
    hidden_lines: list[Line] = Field(default_factory=list)
    earlier_ocr: str = ""
    image_regions: list[Box] = Field(default_factory=list)


class PageInspection(BaseModel):
    signs: PageSigns
    kind: PageKind
    reason: str
