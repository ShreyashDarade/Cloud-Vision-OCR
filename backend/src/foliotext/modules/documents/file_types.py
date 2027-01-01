"""Recognises a file by its first bytes. The name and the browser's claim are ignored."""

from foliotext.core.exceptions import Invalid

FIRST_BYTES = 1024
SUPPORTED = "PDF, PNG, JPEG, TIFF, BMP, GIF and WEBP"


def media_type_of(start: bytes) -> str:
    if not start:
        raise Invalid("empty_file", "This file is empty.")
    signatures = {
        b"\x89PNG\r\n\x1a\n": "image/png",
        b"\xff\xd8\xff": "image/jpeg",
        b"II*\x00": "image/tiff",
        b"MM\x00*": "image/tiff",
        b"GIF87a": "image/gif",
        b"GIF89a": "image/gif",
        b"BM": "image/bmp",
    }
    for signature, media_type in signatures.items():
        if start.startswith(signature):
            return media_type
    if start[:4] == b"RIFF" and start[8:12] == b"WEBP":
        return "image/webp"
    if b"%PDF-" in start:
        return "application/pdf"
    raise Invalid("unsupported_file", f"This type of file cannot be read. Use {SUPPORTED}.")
