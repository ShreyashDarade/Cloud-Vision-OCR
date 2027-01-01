# Page intelligence before OCR: research findings (checked 2027-01-01)

Conventions: **[PUB]** = published value or code, URL beside it. **[SUG]** = my suggestion, not published anywhere I found. **NOT CONFIRMED** = I could not verify it. Web pages were read through a summarising fetcher or as raw source; check exact wording before quoting it in product docs. Source-code values are from the default branch on the date above and will drift: pin versions.

## 1. Classifying a PDF page

### 1.1 What existing tools do

**OCRmyPDF** (MPL-2.0)
- [PUB] Page "has text" if the content stream draws any text; visible text is tracked separately. Render modes 3 (invisible) and 7 (clip only) count as invisible. Fonts named `GlyphLessFont` or `Occulta` (subset prefix stripped, lowercased) count as glyphless OCR layers. Any path-painting operator sets "has vector". https://raw.githubusercontent.com/ocrmypdf/OCRmyPDF/main/src/ocrmypdf/pdfinfo/_contentstream.py
- [PUB] Corrupt text = U+FFFD present (needs detailed analysis). Image DPI = pixels / drawn size from the CTM (`hypot(a,b)`, `hypot(c,d)`, in points) x 72. https://raw.githubusercontent.com/ocrmypdf/OCRmyPDF/main/src/ocrmypdf/pdfinfo/info.py
- [PUB] Vector pages or pages with visible text are rasterised at `VECTOR_PAGE_DPI = 400`; invisible text does not raise DPI. A weighted (area) DPI replaces the max when average/max DPI < 0.8 and max-DPI page coverage < 0.9. "Vector only" = no images, no text, has vector. https://raw.githubusercontent.com/ocrmypdf/OCRmyPDF/main/src/ocrmypdf/_pipeline.py
- [PUB] Modes: default stops on pages with text (and on tagged PDFs), `skip`, `redo` (strips invisible text, masks visible text, re-OCRs; cannot detect text drawn then painted over), `force`. `--skip-big` is in megapixels. https://ocrmypdf.readthedocs.io/en/latest/advanced.html
- [PUB] A newer `_plausibility` package scores whether OCR output looks like text (n-gram, lexicon, confidence, geometry; magnitudes described in the code as hand-set starting points). https://github.com/ocrmypdf/OCRmyPDF/tree/main/src/ocrmypdf/_plausibility

**Apache Tika** (Apache-2.0)
- [PUB] AUTO OCRs a page if total chars <= 10, or unmapped-Unicode chars > 10 (default and `BETTER`); `FASTER` = unmapped > 10% or chars <= 10. https://github.com/apache/tika/blob/main/tika-parsers/tika-parsers-standard/tika-parsers-standard-modules/tika-parser-pdf-module/src/main/java/org/apache/tika/parser/pdf/OcrConfig.java and `AbstractPDF2XHTML.java` `ocrWanted()` in the same folder.

**MinerU** (custom licence: Apache-2.0 plus terms: separate licence above 100M MAU or USD 20M monthly revenue; attribution required for online services, https://raw.githubusercontent.com/opendatalab/MinerU/HEAD/LICENSE.md)
- [PUB, tag `mineru-2.7.6-released`] Per **document**, not per page, on up to 10 sampled pages: OCR if average non-whitespace chars/page < 50, or `(cid:N)` share > 5%, or (image coverage >= 0.8 counted per page; the function returns the share of such pages, and `classify` returns OCR when that share >= 0.8). https://github.com/opendatalab/MinerU/blob/mineru-2.7.6-released/mineru/utils/pdf_classify.py
- The file is gone from the current default branch. Current routing logic: NOT CONFIRMED.

**Marker** (code Apache-2.0; model weights modified OpenRAIL-M, free only below USD 5M funding/revenue, https://github.com/datalab-to/marker)
- [PUB] Text-layer garble score >= 0.5 is bad; any C0 control char = bad; private-use + U+FFFD >= 2.5% of chars = bad; bad-token fraction >= 0.10 with >= 6 alphabetic tokens contributes. Layout coverage threshold 0.25. Line overlap: fail if > 50% of lines overlap more than two others (overlap 0.1). Non-Latin: >= 8 CJK/Hangul chars, or >= 10 letters with >= 10% non-Latin, routes to OCR (balanced mode). https://raw.githubusercontent.com/datalab-to/marker/master/marker/builders/line.py

**Docling** (MIT)
- [PUB] Current version decides OCR per layout region: region overlaps a bitmap, or has no visible programmatic text, or has shapes its text does not account for (rule-like aspect >= 12, thin <= 2 line heights, text coverage >= 0.1). https://github.com/docling-project/docling/blob/main/docling/models/base_ocr_model.py
- [PUB] Broken text layer (pages with >= 20 chars): junk (control/U+FFFD/private-use) share >= 3%, or >= 10% of lines (min 3) with U+FFFD/control; Latin: >= 50 letters with >= 50% accented, or >= 200 word letters with vowel share < 0.25. https://github.com/docling-project/docling/blob/main/docling/utils/text_quality.py
- `bitmap_area_threshold`, quoted in many older articles, is not in the current `OcrOptions`. https://github.com/docling-project/docling/blob/main/docling/datamodel/pipeline_options.py

**Unstructured** (licence not checked)
- [PUB] `auto` for PDF: `hi_res` if tables/images requested, else `fast` if any text is extractable, else `ocr_only` (document level). https://github.com/Unstructured-IO/unstructured/blob/main/unstructured/partition/strategies.py
- [PUB] Text is treated as not really embedded when invisible (render mode 3) or otherwise low-fidelity chars are >= 10% (`PDF_MAX_EMBED_LOW_FIDELITY_TEXT_RATIO=0.1`); default render DPI 350. https://github.com/Unstructured-IO/unstructured/blob/main/unstructured/partition/pdf_image/pdfminer_processing.py , `.../partition/utils/config.py`

**PyMuPDF4LLM** (AGPL-3.0 or commercial; do not copy code into a closed product)
- [PUB] OCR layer only if ALL spans are render mode 3 / GlyphLessFont / alpha 0. Bad chars: U+FFFD > 10% of chars AND bad area > 10% of text area. No images and no non-rectangle vectors: no OCR. Otherwise an ONNX model decides, threshold 0.93. https://github.com/pymupdf/pymupdf4llm/blob/main/src/ocr/analyze_page.py
- The PyMuPDF documentation OCR recipe page returned 404: NOT CONFIRMED.

**pdfplumber / pdfminer.six**: libraries only; I found no published classification thresholds in them. NOT CONFIRMED that any exist.
**Papers**: I found no paper giving PDF-page thresholds. NOT CONFIRMED.

### 1.2 Reading the signals with commercially usable libraries

| Library | Licence (source) |
|---|---|
| pypdfium2 | Apache-2.0 or BSD-3-Clause; ship PDFium + dependency licences with binaries. PDFium is not thread-safe. https://github.com/pypdfium2-team/pypdfium2 |
| pdfium | BSD-style. https://pdfium.googlesource.com/pdfium/ |
| pypdf | BSD-3-Clause style. https://github.com/py-pdf/pypdf/blob/main/LICENSE |
| pikepdf | MPL-2.0. https://github.com/pikepdf/pikepdf |
| pdfminer.six, pdfplumber | MIT. https://github.com/pdfminer/pdfminer.six , https://github.com/jsvine/pdfplumber |
| PyMuPDF | AGPL/commercial: avoid |

| Signal | How (permissive) |
|---|---|
| Char count, text | `page.get_textpage()` https://pypdfium2.readthedocs.io/en/stable/python_api.html |
| Unmapped chars | raw `FPDFText_HasUnicodeMapError` per char; also U+FFFD, private-use, control chars https://pdfium.googlesource.com/pdfium/+/refs/heads/main/public/fpdf_text.h |
| Synthetic chars (exclude) | `FPDFText_IsGenerated` (same header) |
| Render mode | `FPDFTextObj_GetTextRenderMode` https://pdfium.googlesource.com/pdfium/+/refs/heads/main/public/fpdf_edit.h ; or pdfminer custom interpreter as Unstructured does |
| Font name / embedding | `FPDFFont_GetBaseFontName`, `FPDFFont_GetIsEmbedded` (same header) |
| Missing ToUnicode directly | walk font dictionaries with pikepdf/pypdf (`/ToUnicode` absent). [SUG] Absence alone is not proof of breakage; standard encodings extract fine without it. Use output quality. |
| Images, pixel size, placement | `get_objects()`, `PdfImage.get_px_size()`, `get_metadata()`, `get_matrix()`, `get_bounds()` |
| Vector paths | `FPDFPageObj_GetType` == path; count and area |
| Off-page text | object/char bounds outside CropBox [SUG] |
| Hidden text | render mode 3/7, alpha 0, tiny font, or covered by a later opaque object [SUG]. Detecting "painted over" reliably needs rendering; OCRmyPDF states it cannot. |
| Form XObjects | recurse (`max_depth`), otherwise images/text are missed [SUG] |
| Annotations, form fields | not in page content; flatten or extract separately [SUG] |
| Producer metadata | `/Producer`, `/Creator` via pypdf. No tool above that I read uses it as a threshold. [SUG] hint only, never decisive (user-controllable). |

### 1.3 Proposed per-page rules [SUG, numbers borrowed where noted]

Compute: `n` visible non-generated chars; `ni` invisible chars; `bad` = share of map-error/U+FFFD/PUA/control chars; `img` = union area of images / page area; `maximg` = largest single image share; `vec` = path count.

1. Blank: render at ~50-72 DPI; ink pixel share < 0.1-0.5% after ignoring a border margin, and n+ni = 0. NOT CONFIRMED: no published threshold found; calibrate. Never call a page blank from objects alone.
2. Broken text: bad > 3% (Docling junk share) or Docling Latin checks: ignore the text layer, render at 300, OCR.
3. Scan with OCR layer: maximg >= 0.8 (MinerU coverage) and ni / (n+ni) > 0.9. Default: re-OCR with the chosen engine and keep the old layer as a comparison; offer "trust existing layer" when it passes the quality check.
4. Scanned/photo: maximg >= 0.8 and n < 50 (MinerU chars). Then classify scan vs photo (section 2). Keep visible stamps/page numbers from the text layer.
5. Mixed: n >= 10 (Tika) and there are image regions > ~1-5% of page area that hold no text: extract text layer, OCR only the image crops, merge by position, dropping OCR boxes that overlap text chars.
6. Vector-outlined: n < 10, img small, vec large (suggest > 500 filled curved paths, or ink on render with no text): render 300-400 DPI (OCRmyPDF uses 400) and OCR.
7. Digital: n >= 10, bad low, maximg < 0.8, render shows no significant ink outside text boxes: no OCR.
8. Anything else / exception: OCR full page.

Also: a page with a full-page background image AND visible text is a watermark/letterhead case: do not send it to rule 4 (n >= 50 protects this).

## 2. Scan or photo

### 2.1 Signals (CPU) — all [SUG] unless cited
- EXIF (Pillow, HPND-style licence: NOT CONFIRMED here): `Make/Model`, `FocalLength`, `ExposureTime`, `FNumber`, `ISO` point to a camera; scanner software strings point to a scanner. Absent EXIF means nothing (messaging apps strip it). Always apply the EXIF Orientation tag first.
- Resolution tags: 200/300/600 DPI suggests a scanner; 72/96 is a default placeholder and must be ignored.
- Aspect ratio close to paper size (1.414, 1.294) and pixel size = size x standard DPI suggests scan.
- Border: scans have near-uniform edges; photos show background around a quadrilateral.
- Quadrilateral: downscale, Canny/threshold, `findContours`, `approxPolyDP` with 4 points, area 25-98% of frame, corner angles away from 90 degrees means perspective. OpenCV, Apache-2.0 https://github.com/opencv/opencv
- Uneven lighting/shadow: estimate background (large median/morphological close), measure its spread (p95 - p5).
- Blur: variance of Laplacian, measured on text regions, relative to a calibrated set. No universal threshold: NOT CONFIRMED.
- Page curl: text-line baselines are curved (fit a polynomial to line centres).
- In PDFs: same tests on the extracted image; JPEG with colour and a non-paper aspect ratio supports "photo"; 1-bit CCITT/JBIG2 images are almost certainly scans.

Published work: a paper titled "Automatically Deciding if a Document was Scanned or Photographed" (J.UCS 15(18), https://www.jucs.org/jucs_15_18/automatically_deciding_if_a.html) exists; I saw only the title. Its features: NOT CONFIRMED.

[SUG] Treat "photo" as a score (quad found +2, camera EXIF +2, illumination spread high +1, perspective +1; >= 3 photo) and log features to train a small model later.

### 2.2 Models

| Model | Facts [PUB] | Licence |
|---|---|---|
| PP-LCNet_x1_0_doc_ori | 0/90/180/270, 99.06% top-1 on a 1000-image own set, 7 MB, CPU ~3.24 ms | PaddleOCR repo Apache-2.0 https://github.com/PaddlePaddle/PaddleOCR/blob/main/docs/version3.x/module_usage/doc_img_orientation_classification.en.md |
| UVDoc (dewarping/perspective) | 30.3 MB, CER 0.179 on DocUNet, CPU ~870 ms (high-performance mode) | https://github.com/PaddlePaddle/PaddleOCR/blob/main/docs/version3.x/module_usage/text_image_unwarping.en.md ; upstream MIT https://github.com/tanguymagne/UVDoc |
| PP-LCNet textline_ori | per-line orientation, in PP-OCR pipeline | same repo |
| RapidOCR cls | 0/180 per line, threshold 0.9 https://github.com/RapidAI/RapidOCR/blob/main/python/rapidocr/config.yaml | Apache-2.0 |
| docTR page/crop orientation (mobilenet_v3_small) | https://github.com/mindee/doctr/blob/main/doctr/models/classification/zoo.py | Apache-2.0 |
| Tesseract OSD (`--psm 0`) | orientation + script https://github.com/tesseract-ocr/tesseract/blob/main/doc/tesseract.1.asc | Apache-2.0 |
| deskew / jdeskew | angle estimation | MIT https://github.com/sbrunner/deskew , https://github.com/phamquiluan/jdeskew |

Licence of each downloaded weight file (as opposed to repo code) and training-data restrictions: NOT CONFIRMED; review before shipping.

## 3. Corrections

| Correction | Use when | Skip / harmful when | Source |
|---|---|---|---|
| EXIF transpose | always for images | never | [SUG] |
| Rotate 0/90/180/270 | classifier confident | low confidence; landscape pages or PDF `/Rotate` pages for Mistral (rotating makes results worse) | OCRmyPDF threshold 14.0 (Tesseract OSD units) https://github.com/ocrmypdf/OCRmyPDF/blob/main/src/ocrmypdf/_defaults.py ; https://docs.mistral.ai/studio-api/document-processing/basic_ocr |
| Deskew | scan skew, mainly for Tesseract | tiny angles (resampling blur) [SUG < 0.5 deg]; Textract reads any in-plane rotation | https://tesseract-ocr.github.io/tessdoc/ImproveQuality.html ; https://docs.aws.amazon.com/textract/latest/dg/limits-document.html |
| Perspective crop | photo with confident quad | weak quad (can cut off content); flat scans | [SUG] |
| Dewarp (UVDoc) | curled pages/photos | flat scans and digital renders: a resampling model can distort text; PaddleX OCR pipeline enables it BY DEFAULT, so turn it off for scans | default: https://github.com/PaddlePaddle/PaddleX/blob/HEAD/paddlex/configs/pipelines/OCR.yaml ; harm claim [SUG] |
| Shadow/background removal | photos with uneven light, classical engines | cloud/VLM engines; faint text, stamps, coloured highlights | Tesseract notes uneven background weakens binarisation (ImproveQuality); rest [SUG] |
| Binarise | Tesseract only, uneven background (try its Sauvola/Adaptive Otsu first) | all DL/cloud/VLM engines [SUG] | ImproveQuality |
| Denoise | visible speckle, Tesseract | thin strokes, dots, diacritics | [SUG] |
| Contrast | very low contrast | already good; EasyOCR already retries low contrast (`contrast_ths=0.1`, `adjust_contrast=0.5`) | https://github.com/JaidedAI/EasyOCR/blob/master/easyocr/easyocr.py |
| Invert | dark background, Tesseract 4+ | otherwise | ImproveQuality |
| Border crop/add margin | big dark borders (Tesseract); add ~10 px if tight | | ImproveQuality |
| unpaper-style cleaning | noisy bitonal scans | can remove real content; review | https://ocrmypdf.readthedocs.io/en/latest/cookbook.html |

### Vendor advice on sending the original
- AWS: do not convert or downsample a supported file before upload; >= 150 DPI; pages upright. https://docs.aws.amazon.com/textract/latest/dg/textract-best-practices.html
- Mistral: deskew and upright is advised, but do not rotate landscape or rotation-flagged pages. (URL above)
- Anthropic: rotate PDF pages upright; legible text; heavy/repeated JPEG compression hurts; hallucination risk on low-quality, rotated or < 200 px images. https://platform.claude.com/docs/en/build-with-claude/vision , .../pdf-support
- OpenAI: rotated/upside-down text may be misread; enlarge small text; use `original` detail. https://developers.openai.com/api/docs/guides/images-vision
- Google Vision, Azure DI: no explicit "send untouched" statement found. NOT CONFIRMED.
- No vendor statement found saying to skip all preprocessing. A general "preprocessing hurts VLM OCR" claim: NOT CONFIRMED (no study found). Counter-evidence: restoration helped on degraded historical pages (PreP-OCR, https://arxiv.org/abs/2505.20429; search summary only).
[SUG] For cloud/VLM: send the original, apply only EXIF/orientation, and A/B other corrections per engine.

## 4. Resolution

### 4.1 Per engine

| Engine | Published limits/defaults | Source | [SUG] default |
|---|---|---|---|
| Tesseract | >= 300 DPI; capital-letter height test linked (community post); 32767 px max side (OCRmyPDF docs) | https://tesseract-ocr.github.io/tessdoc/ImproveQuality.html | 300 DPI; 400 for small text. Community range x-height 20-30 px: NOT CONFIRMED officially. Pass `--dpi` |
| Unstructured's Tesseract tuning | text height min 12, optimum 20, max 100 px | unstructured `partition/utils/config.py` | useful heuristic for rescaling |
| PaddleOCR (PaddleX OCR.yaml) | det `limit_side_len: 64`, `limit_type: min`, `max_side_limit: 4000`; det thresh .3, box .6; doc orientation and unwarping on | https://github.com/PaddlePaddle/PaddleX/blob/HEAD/paddlex/configs/pipelines/OCR.yaml | 200-300 DPI, stays under 4000 (300 DPI A4 = 3508). Library defaults of a given PaddleOCR release may differ: print them |
| RapidOCR | `max_side_len: 2000`, `min_side_len: 30`, det `limit_side_len: 736` min; `text_score .5` | https://github.com/RapidAI/RapidOCR/blob/main/python/rapidocr/config.yaml | 300 DPI A4 is shrunk to 2000 (~171 DPI). Raise `max_side_len` or tile for dense pages |
| EasyOCR | `canvas_size=2560`, `mag_ratio=1.0`, `min_size=20` | easyocr.py above | ~200 DPI; `mag_ratio` 1.5-2 for small text |
| docTR | detection input 1024x1024; PDF loader `scale=2` (144 DPI) | https://github.com/mindee/doctr/blob/main/doctr/models/detection/differentiable_binarization/pytorch.py , doctr/io/pdf.py | tile dense pages: anything above 1024 long side is shrunk for detection |
| Google Vision | recommended 1024x768 for (DOCUMENT_)TEXT_DETECTION; >75 MP resized; 20 MB file, 10 MB JSON | https://docs.cloud.google.com/vision/docs/supported-files | 200-300 DPI, original file; treat 1024x768 as a floor |
| Azure DI | 50x50 to 10000x10000 px; min text 12 px at 1024x768 (~8 pt at 150 DPI); 500 MB S0 / 4 MB F0; 2000 pages; `ocrHighResolution` add-on for A1-A3 | https://learn.microsoft.com/en-us/azure/ai-services/document-intelligence/prebuilt/read?view=doc-intel-4.0.0 , .../concept/add-on-capabilities | send PDF/original |
| Textract | min text 15 px (8 pt at 150 DPI); <= 10000 px per side; sync 10 MB, 1 page; PDF <= 40 in / 9000 pt; >= 150 DPI ideal | limits-document + best-practices above | original; else 200-300 DPI |
| OpenAI | 32 px patches. gpt-5.6 `high` 2048x2048 and 2500 patches, `original` unscaled up to 65535 px; gpt-5.5 `high` 2048 side/2500, `original` 6000 side/10000; >30000 patches rejected; no upscaling. PDF input = text + page images; `detail` auto = high on 5.6+, low earlier | images-vision above; https://developers.openai.com/api/docs/guides/pdf-files | A4 at `high` ~ 160 DPI; dense pages: `original` at 200-300 DPI |
| Claude | 28 px patches. High-res tier (4.7+): 2576 px, 4784 tokens; others: 1568 px, 1568 tokens. Reject > 8000 px; >20 images per request: stricter limit (stay <= 3000 px) | https://platform.claude.com/docs/en/build-with-claude/vision | A4 ~190 DPI (1571x2221) on high-res; ~110 DPI on standard (tile below). Computed by me from the limits |
| Gemini 3+ | image tokens low 280 / medium 560 / high 1120 / ultra_high 2240; PDF default 560; PDF OCR "typically saturates at medium" | https://aistudio.google.com/docs/media-resolution | PDF: medium; images: high. Pixel dimensions per level: NOT CONFIRMED |
| Mistral OCR | renders PDF pages at ~1024 px long side; images keep own size; very large images can hurt; handwriting 150-200 DPI; 50 MB, 1000 pages | basic_ocr above; https://docs.mistral.ai/resources/known-limitations | For small print send page images (~200 DPI) instead of the PDF (1024 px on A4 is only ~88 DPI) |
| Qwen-OCR (hosted) | `qwen3.5-ocr`, `-2025-11-20`: min 3072, max default 8388608 (cap 30720000), 32 px/token; older: 3136 / 6422528 (cap 23520000), 28 px; `enable_rotate` default false (DashScope) | https://help.aliyun.com/en/model-studio/qwen-vl-ocr-api-reference | 300 DPI A4 (8.7 MP) slightly exceeds the default; use ~280 or raise max_pixels. Pin a snapshot |
| Qwen open weights | processor min/max_pixels, model-specific | https://github.com/QwenLM/Qwen3-VL | read `preprocessor_config.json` per model |
| Ollama | official vision doc states no size limit or resize rule | https://docs.ollama.com/capabilities/vision | per model; long side ~1500-2048, set `num_ctx` high enough. NOT CONFIRMED per model |

### 4.2 Effective DPI and render DPI
- [PUB method, OCRmyPDF] `dpi_x = px_w / (hypot(a,b)/72)`, `dpi_y = px_h / (hypot(c,d)/72)` from the image CTM (times UserUnit).
- [SUG] Use `get_matrix()` composed with parent form matrices. Take the area-weighted or max DPI of images that matter, ignoring tiny logos.
- [SUG] `render_dpi = clamp(source_dpi, 200, 400)` for scans; if the page has vector/visible text, max(that, 300). Then clamp to the engine's pixel budget: `dpi <= max_side_px*72/long_side_pt` and `dpi <= 72*sqrt(max_px/(w_pt*h_pt))`. Render with pypdfium2 `scale = dpi/72`.
- [SUG] For a full-page single image, extract the image itself instead of rendering (no resampling), then apply page rotation.
- Upscaling beyond source adds no information. [PUB] Tesseract says resizing low-DPI images can help, because its models expect a certain glyph size; Qwen enlarges images below `min_pixels`; OpenAI does not enlarge; OpenAI advises enlarging small text. [SUG] Upscale (bicubic/Lanczos, max 2-3x) only to reach an engine's minimum text height, never for cloud document OCR by default.
- [SUG] Estimate text height from connected components on a probe render; if median x-height < ~16-20 px, go up one DPI step or tile with 10-15% overlap and de-duplicate.

## 5. Routing and quality control

### 5.1 Engine hints [SUG ranking; facts cited]
- Handwriting: Azure Read (marks handwritten lines) (Azure read URL); Google `DOCUMENT_TEXT_DETECTION`, hint `en-t-i0-handwrit` for English https://docs.cloud.google.com/vision/docs/handwriting ; Textract handwriting English only (limits URL); VLMs. Not Tesseract.
- Tables: Textract/Azure Layout/Mistral/VLM; Textract notes merged-cell inconsistency.
- Formulas: Azure `formulas` add-on (confidence hard-coded, so do not use it); VLMs/Mistral.
- Dense small text, large drawings: Azure `ocrHighResolution`; OpenAI `original`; tiling for local engines.
- Non-Latin: PaddleOCR/RapidOCR for CJK; Tesseract with the right traineddata; cloud OCR; OpenAI notes weaker non-Latin performance; Textract supports a limited language set (mostly Latin characters listed).
- Vertical text: Textract reads horizontally arrayed text only.
- Language hints: Google says leave empty usually; a wrong hint hurts https://docs.cloud.google.com/vision/docs/ocr

Claims about relative accuracy between these engines: NOT CONFIRMED; benchmark on your own corpus.

### 5.2 Script / language detection on CPU
- Tesseract OSD for script before OCR (Apache-2.0). Weak on little text [SUG].
- After a first pass: Unicode-script histogram of the text, or the PDF text layer.
- fastText language ID: code MIT, `lid.176` model **CC BY-SA 3.0** (attribution/share-alike: legal check) https://fasttext.cc/docs/en/language-identification . `facebook/fasttext-language-identification` on Hugging Face is CC BY-NC 4.0: not for commercial use.
- Lingua licence: NOT CONFIRMED.

### 5.3 Confidence and fallback
- [PUB] Mistral page/block/word scores; guide bands high >= 0.95, moderate 0.80-0.95, low 0.60-0.80; calibrate. Textract: ~50% archival to >= 90% financial. RapidOCR drops < 0.5.
- [SUG] Confidences are not comparable across engines; calibrate per engine. Trigger a retry if mean word confidence < calibrated floor, or > 15% words below it, or empty output on a non-blank page, or output fails text-quality checks (5.4). Order: same engine with better image (DPI, orientation) once; then a different family; never more than 2 retries, and never silently move a document to a third-party provider the user did not enable (cost and privacy).
- VLMs generally give no usable confidence: rely on cross-checks. Whether any given API exposes log-probabilities: not researched.

### 5.4 Invented or missing text from VLMs [all SUG]
No published, validated method or thresholds for "compare with classical OCR" found (NOT CONFIRMED). Nearby work (search summaries, not read): https://arxiv.org/pdf/2511.19806 (probes on VLM hidden states), https://arxiv.org/pdf/2608.22366 (Tesseract prior can mislead).
1. Run a cheap local engine (RapidOCR/Tesseract) on the same image; or use the trusted text layer.
2. Normalise (NFKC, case, whitespace, strip markdown/LaTeX), compare as bags of tokens plus character 3-grams, which is robust to reading order.
3. Missing = high-confidence classical tokens absent from VLM output; invented = VLM tokens with no fuzzy match. Start flags at > 10% missing or > 15% invented; tune.
4. Digits, amounts, dates, IDs: exact-match them separately; flag any disagreement.
5. Coverage: classical detector boxes with no corresponding VLM text, and length ratio outside 0.7-1.5.
6. Loops/repetition: repeated n-gram or compression ratio check; also check the API stop reason for truncation.
7. Blank or near-blank image: never call a VLM; any text returned is invented.
8. Treat OCR text as untrusted data (prompt injection via document content, including invisible PDF text: do not pass hidden layers into prompts).
Limits: agreement cannot catch errors both make, nor semantic substitutions the classical engine also garbled; skip for handwriting where classical OCR is useless.

## 6. Not confirmed (summary)
- Current MinerU routing; PyMuPDF OCR recipe; pdfplumber/pdfminer thresholds; any paper thresholds for page classification.
- Blank-page, blur, shadow, photo-vs-scan thresholds; features of the J.UCS paper.
- Weight-file licences; Pillow, Unstructured, Lingua licences.
- Official Google/Azure statements about preprocessing; general harm of preprocessing on VLMs.
- Tesseract x-height 20-30 px as official guidance.
- Gemini pixel dimensions per media level; Ollama per-model image limits.
- Any validated hallucination/omission thresholds; relative accuracy rankings of engines.
