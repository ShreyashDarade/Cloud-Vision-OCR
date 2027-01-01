# How pages are recognised and prepared

Every page is measured before anything reads it. The rules are in `backend/app/modules/inspection`.

## Page types

| Type | How it is recognised | What happens |
|---|---|---|
| Digital | The file holds its own text, and it matches what is drawn | The text is used as it is. No engine, no cost |
| Scanned | One image covers the page | Straightened, then read |
| Scanned with earlier OCR | An image with an invisible text layer | Read again. The old layer is not trusted |
| Photographed | The paper's edges show, or the light is uneven | Cut out, flattened and turned upright, then read |
| Mixed | Real text with images that hold more text | The text is kept, and only the images are read |
| Outlined | Letters drawn as shapes | Drawn finely, then read |
| Blank | Nothing on it | Marked as blank |

Any choice can be changed for one reading: resolution, turning, straightening, flattening, cleaning,
languages, and whether the file's own text may be used.

## Resolution

1. The resolution you asked for, if you did.
2. For scans and photos, their own, but at least 200 and at most 400 DPI.
3. For letters drawn as shapes, 400 DPI.
4. Otherwise the one the engine works best at.

The result is then reduced to the largest image the engine accepts. The page shows the number used and
the reason.

## Direction and language

When Tesseract is enabled, it names the direction and the alphabet of a page. It is believed only above
limits measured on real pages. On those, right directions scored 5.6 and up and wrong ones 1.5 and down,
so the limit is 3.0. Right alphabets scored 6.9 and up, and a German receipt taken for Cyrillic scored
2.2, so the limit is 5.0.

## Which engine reads

"Automatic" chooses only among free engines you enabled, by alphabet. It never sends a page to another
company.
