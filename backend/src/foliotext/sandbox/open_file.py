"""Opens PDFs and images and draws their pages. Runs inside the sandbox."""

import ctypes
import warnings
from pathlib import Path

import numpy as np
import pypdfium2 as pdfium
import pypdfium2.raw as raw
from PIL import ExifTags, Image, ImageOps, UnidentifiedImageError

from foliotext.sandbox.protocol import Refused

PDF = "application/pdf"
IMAGE_DPI_WHEN_UNKNOWN = 200
FOUR_INCHES, LONGEST_PAPER = 4.0, 17.0


class OpenFile:
    """A document whose pages can be counted, measured and drawn."""

    def __init__(self, path: Path, media_type: str, most_pixels: int) -> None:
        self.path = path
        self.is_pdf = media_type == PDF
        self.most_pixels = most_pixels
        # Checked by hand below, with a message people understand.
        Image.MAX_IMAGE_PIXELS = None
        warnings.simplefilter("ignore")
        if self.is_pdf:
            self.pdf = self._open_pdf()
            self.count = len(self.pdf)
        else:
            self.image = self._open_image()
            self.count = getattr(self.image, "n_frames", 1) if self.image.format == "TIFF" else 1
        if self.count == 0:
            raise Refused("no_pages", "This file has no pages.")

    def _open_pdf(self) -> pdfium.PdfDocument:
        try:
            return pdfium.PdfDocument(self.path)
        except pdfium.PdfiumError as error:
            if getattr(error, "err_code", None) == raw.FPDF_ERR_PASSWORD or "assword" in str(error):
                raise Refused(
                    "password_protected",
                    "This PDF needs a password. Save a copy without one and upload that.",
                ) from None
            raise Refused("damaged_file", "This PDF is damaged and cannot be opened.") from None

    def _open_image(self) -> Image.Image:
        try:
            return Image.open(self.path)
        except (UnidentifiedImageError, OSError, ValueError, SyntaxError):
            raise Refused("damaged_file", "This image is damaged and cannot be opened.") from None

    def frame(self, index: int) -> Image.Image:
        """An image page, turned the way the camera says it should be."""
        try:
            self.image.seek(index)
            if self.image.width * self.image.height > self.most_pixels:
                millions = self.most_pixels // 1_000_000
                raise Refused(
                    "image_too_large", f"This image has more than {millions} million pixels."
                )
            picture = ImageOps.exif_transpose(self.image)
            if picture.mode in ("RGBA", "LA", "PA") or "transparency" in picture.info:
                layer = picture.convert("RGBA")
                paper = Image.new("RGBA", layer.size, "white")
                picture = Image.alpha_composite(paper, layer)
            elif picture.mode.startswith(("I", "F")):
                values = np.asarray(picture, dtype=np.float32)
                spread = float(np.ptp(values)) or 1.0
                picture = Image.fromarray(((values - values.min()) / spread * 255).astype(np.uint8))
            return picture.convert("RGB")
        except (OSError, EOFError, SyntaxError, ValueError):
            raise Refused("damaged_file", "This image is damaged and cannot be read.") from None

    def frame_dpi(self, picture: Image.Image) -> float:
        """The stated resolution when it gives a believable paper size, or an estimate."""
        longest = max(picture.size)
        stated = self.image.info.get("dpi")
        if (
            stated
            and float(stated[0]) >= 100
            and FOUR_INCHES <= longest / float(stated[0]) <= LONGEST_PAPER
        ):
            return float(stated[0])
        # An A4 page is 11.7 inches long. A close guess is enough to choose a scale.
        return max(longest / 11.7, 50.0)

    def camera(self) -> bool:
        if self.is_pdf:
            return False
        exif = self.image.getexif()
        details = exif.get_ifd(ExifTags.IFD.Exif)
        return bool(details.get(ExifTags.Base.FNumber) or details.get(ExifTags.Base.ExposureTime))

    def draw(self, index: int, dpi: float) -> Image.Image:
        if not self.is_pdf:
            picture = self.frame(index)
            scale = dpi / self.frame_dpi(picture)
            if abs(scale - 1) < 0.02:
                return picture
            size = (max(round(picture.width * scale), 1), max(round(picture.height * scale), 1))
            return picture.resize(
                size, Image.Resampling.LANCZOS if scale < 1 else Image.Resampling.BICUBIC
            )
        try:
            page = self.pdf[index]
            width, height = page.get_size()
            pixels = (width / 72 * dpi) * (height / 72 * dpi)
            if pixels > self.most_pixels:
                dpi *= (self.most_pixels / pixels) ** 0.5
            return page.render(scale=dpi / 72, may_draw_forms=True).to_pil().convert("RGB")
        except pdfium.PdfiumError:
            raise Refused("damaged_page", "This page is damaged and cannot be drawn.") from None


def text_mode(text_page: pdfium.PdfTextPage, index: int) -> int:
    """How a character is drawn. 3 and 7 mean it is not drawn at all."""
    found = raw.FPDFText_GetTextObject(text_page.raw, index)
    return raw.FPDFTextObj_GetTextRenderMode(found) if found else 0


def character(
    text_page: pdfium.PdfTextPage, index: int
) -> tuple[str, tuple[float, ...] | None, bool]:
    """A character, its box in points, and whether the file maps it to a real letter."""
    code = raw.FPDFText_GetUnicode(text_page.raw, index)
    edges = [ctypes.c_double() for _ in range(4)]
    left, right, bottom, top = edges
    good = raw.FPDFText_GetCharBox(text_page.raw, index, *(ctypes.byref(edge) for edge in edges))
    box = (left.value, bottom.value, right.value, top.value) if good else None
    readable = not raw.FPDFText_HasUnicodeMapError(text_page.raw, index)
    return (chr(code) if 0 < code < 0x110000 else "\ufffd"), box, readable
