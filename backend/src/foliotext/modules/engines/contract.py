"""What every engine accepts and returns. Positions are 0 to 1 from the top left of the page."""

from typing import Literal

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


class Link(BaseModel):
    title: str
    url: str
    checked_on: str


class Licence(BaseModel):
    kind: Literal["open", "attribution", "non_commercial", "restricted", "undeclared", "service"]
    code: str
    models: str | None = None
    version: str
    note: str | None = None
    url: str


class Needs(BaseModel):
    memory_mb: int | None = None
    graphics_card: bool = False
    systems: list[Literal["windows", "linux", "mac"]] = Field(default_factory=list)
    download_mb: int | None = None
    program: str | None = None
    runs_code_from_models: bool = False


class Abilities(BaseModel):
    positions: Literal["word", "line", "block", "none"]
    confidence: bool
    tables: bool = False
    handwriting: Literal["yes", "limited", "no", "unknown"] = "unknown"
    languages: str


class InputRules(BaseModel):
    """How a page should be prepared for this engine."""

    dpi: int = 300
    longest_side: int | None = None
    most_pixels: int | None = None
    most_bytes: int | None = None
    clean_up: bool = False


class CredentialField(BaseModel):
    name: str
    label: str
    secret: bool = True
    help: str | None = None
    placeholder: str | None = None


class DataHandling(BaseModel):
    leaves_instance: bool
    where: str
    kept: str
    training: str


class EngineDescriptor(BaseModel):
    id: str
    name: str
    maker: str
    family: Literal["classical", "neural", "vision_model", "cloud_ocr", "framework"]
    runs_on: Literal["instance", "provider", "connector"]
    paid: bool = False
    summary: str
    licence: Licence
    needs: Needs = Field(default_factory=Needs)
    abilities: Abilities
    input: InputRules = Field(default_factory=InputRules)
    provider: str | None = None
    data_handling: DataHandling
    links: list[Link]
    limits: list[str] = Field(default_factory=list)
