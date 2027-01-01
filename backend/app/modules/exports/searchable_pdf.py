"""Page pictures with the recognised text laid over them, invisible but selectable.

The font draws nothing. It only maps codes to Unicode, so any script can be searched and
copied without shipping a font for it.
"""

import io

from PIL import Image
from pypdf import PdfWriter
from pypdf.generic import (
    ArrayObject,
    DictionaryObject,
    FloatObject,
    NameObject,
    NumberObject,
    StreamObject,
    TextStringObject,
)

from app.modules.engines.contract import Box

LETTER_WIDTH = 500


def _name(value: str) -> NameObject:
    return NameObject(f"/{value}")


def _font(writer: PdfWriter) -> DictionaryObject:
    """A composite font where each code is a UTF-16 unit."""
    ranges = "\n".join(f"<{high:02X}00> <{high:02X}FF> <{high:02X}00>" for high in range(256))
    parts = ranges.splitlines()
    blocks = "\n".join(
        f"{len(parts[start : start + 100])} beginbfrange\n"
        + "\n".join(parts[start : start + 100])
        + "\nendbfrange"
        for start in range(0, 256, 100)
    )
    unicode_map = StreamObject()
    unicode_map.set_data(
        (
            "/CIDInit /ProcSet findresource begin 12 dict begin begincmap\n"
            "/CIDSystemInfo << /Registry (Adobe) /Ordering (UCS) /Supplement 0 >> def\n"
            "/CMapName /Adobe-Identity-UCS def /CMapType 2 def\n"
            "1 begincodespacerange <0000> <FFFF> endcodespacerange\n"
            f"{blocks}\nendcmap CMapName currentdict /CMap defineresource pop end end"
        ).encode()
    )
    facts = DictionaryObject(
        {
            _name("Type"): _name("FontDescriptor"),
            _name("FontName"): _name("FoliotextInvisible"),
            _name("Flags"): NumberObject(4),
            _name("ItalicAngle"): NumberObject(0),
            _name("FontBBox"): ArrayObject([NumberObject(n) for n in (0, -200, LETTER_WIDTH, 800)]),
            _name("Ascent"): NumberObject(800),
            _name("Descent"): NumberObject(-200),
            _name("CapHeight"): NumberObject(800),
            _name("StemV"): NumberObject(80),
        }
    )
    inner = DictionaryObject(
        {
            _name("Type"): _name("Font"),
            _name("Subtype"): _name("CIDFontType2"),
            _name("BaseFont"): _name("FoliotextInvisible"),
            _name("DW"): NumberObject(LETTER_WIDTH),
            _name("CIDToGIDMap"): _name("Identity"),
            _name("FontDescriptor"): writer._add_object(facts),
            _name("CIDSystemInfo"): DictionaryObject(
                {
                    _name("Registry"): TextStringObject("Adobe"),
                    _name("Ordering"): TextStringObject("Identity"),
                    _name("Supplement"): NumberObject(0),
                }
            ),
        }
    )
    return DictionaryObject(
        {
            _name("Type"): _name("Font"),
            _name("Subtype"): _name("Type0"),
            _name("BaseFont"): _name("FoliotextInvisible"),
            _name("Encoding"): _name("Identity-H"),
            _name("DescendantFonts"): ArrayObject([writer._add_object(inner)]),
            _name("ToUnicode"): writer._add_object(unicode_map),
        }
    )


class SearchablePdf:
    def __init__(self, title: str) -> None:
        self.writer = PdfWriter()
        self.writer.add_metadata({"/Title": title, "/Producer": "Foliotext"})
        self.font = self.writer._add_object(_font(self.writer))

    def add_page(
        self, picture: bytes, width: float, height: float, texts: list[tuple[str, Box]]
    ) -> None:
        page = self.writer.add_blank_page(width, height)
        with Image.open(io.BytesIO(picture)) as image:
            size, colours = image.size, "DeviceGray" if image.mode == "L" else "DeviceRGB"
        drawing = StreamObject()
        drawing.set_data(picture)
        drawing.update(
            {
                _name("Type"): _name("XObject"),
                _name("Subtype"): _name("Image"),
                _name("Width"): NumberObject(size[0]),
                _name("Height"): NumberObject(size[1]),
                _name("ColorSpace"): _name(colours),
                _name("BitsPerComponent"): NumberObject(8),
                _name("Filter"): _name("DCTDecode"),
            }
        )
        commands = [f"q {width:.2f} 0 0 {height:.2f} 0 0 cm /Page Do Q", "BT 3 Tr"]
        for text, box in texts:
            codes = (text + " ").encode("utf-16-be")
            size_pt = max((box.y1 - box.y0) * height * 0.85, 1)
            natural = len(codes) / 2 * LETTER_WIDTH / 1000 * size_pt
            stretch = max((box.x1 - box.x0) * width / natural * 100, 1)
            x, y = box.x0 * width, height - box.y1 * height + size_pt * 0.2
            commands.append(
                f"/F {size_pt:.2f} Tf {stretch:.2f} Tz "
                f"1 0 0 1 {x:.2f} {y:.2f} Tm <{codes.hex()}> Tj"
            )
        commands.append("ET")
        content = StreamObject()
        content.set_data("\n".join(commands).encode())
        page[_name("Resources")] = DictionaryObject(
            {
                _name("XObject"): DictionaryObject(
                    {_name("Page"): self.writer._add_object(drawing)}
                ),
                _name("Font"): DictionaryObject({_name("F"): self.font}),
            }
        )
        page[_name("Contents")] = self.writer._add_object(content.flate_encode())
        page[_name("MediaBox")] = ArrayObject([FloatObject(n) for n in (0, 0, width, height)])

    def finish(self) -> bytes:
        out = io.BytesIO()
        self.writer.write(out)
        return out.getvalue()
