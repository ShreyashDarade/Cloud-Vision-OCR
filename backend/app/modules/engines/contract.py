"""What every engine accepts and returns. Positions are 0 to 1 from the top left of the page."""

from pydantic import BaseModel, Field


class Box(BaseModel):
    x0: float
    y0: float
    x1: float
    y1: float

    @property
    def area(self) -> float:
        return max(self.x1 - self.x0, 0) * max(self.y1 - self.y0, 0)

    def overlap(self, other: "Box") -> float:
        """The share of this box that the other one covers."""
        width = min(self.x1, other.x1) - max(self.x0, other.x0)
        height = min(self.y1, other.y1) - max(self.y0, other.y0)
        return max(width, 0) * max(height, 0) / self.area if self.area else 0.0


class Word(BaseModel):
    text: str
    confidence: float | None = None
    box: Box | None = None


class Line(BaseModel):
    text: str
    confidence: float | None = None
    box: Box | None = None
    words: list[Word] = Field(default_factory=list)


class Table(BaseModel):
    box: Box | None = None
    rows: list[list[str]]


class PageReading(BaseModel):
    """What an engine found on one page. Anything it does not report stays empty."""

    text: str
    markdown: str | None = None
    confidence: float | None = None
    language: str | None = None
    lines: list[Line] = Field(default_factory=list)
    tables: list[Table] = Field(default_factory=list)
    flags: list[str] = Field(default_factory=list)
    usage: dict[str, float] = Field(default_factory=dict)


class EngineFailure(Exception):
    """An engine could not read a page. The message is shown to the person."""

    def __init__(
        self, code: str, message: str, *, temporary: bool = False, retry_after: float | None = None
    ) -> None:
        super().__init__(message)
        self.code = code
        self.message = message
        self.temporary = temporary
        self.retry_after = retry_after
