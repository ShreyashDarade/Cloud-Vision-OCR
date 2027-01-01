# Free, self-hosted, non-VLM OCR engines: research findings (as of 2027-01-01)

Method: PyPI JSON API, GitHub API and raw files on default branches, Hugging Face API, GitHub Advisory database. Nothing was installed or executed, so no snippet below has been run. "NOT CONFIRMED" = not verified from an official source. Licence notes are engineering reading, not legal advice.

URL shorthand: `gh:owner/repo` = https://github.com/owner/repo ; `pypi:name` = https://pypi.org/project/name/ (metadata from https://pypi.org/pypi/name/json) ; `raw:` = https://raw.githubusercontent.com/ ; `hf:` = https://huggingface.co/

---

## 0. "Atelier OCR"

No OCR engine or product with that name was found (two web searches). The only near matches:
- https://github.com/ljpetkovic/Registre_R416 : a research repo whose description reads "Atelier OCR : Transkribus, eScriptorium, Kraken, Tesseract". "Atelier" is French for "workshop", so this is a workshop, not a tool.
- https://apps.apple.com/us/app/pdf-atelier/id6833245104 : "PDF Atelier", a paid Mac app using Apple Vision. Not usable server-side.

What the user meant is NOT CONFIRMED. "Doc OCR / DOCT OCR" is very likely docTR (inference).

---

## 1. Cross-cutting: download, offline, pinning, checksums

| Engine | Weight host | Download trigger | Folder control | Offline | Format | Pin version | Checksum |
|---|---|---|---|---|---|---|---|
| Tesseract | gh:tesseract-ocr/tessdata_fast / _best / tessdata | **Explicit** (you fetch `.traineddata`; Linux: distro packages) | `TESSDATA_PREFIX` or `path=` | Yes, fully | `.traineddata` | git tag (tessdata_fast: `4.1.0`) or commit | No published sha256; git blob SHA only |
| EasyOCR | GitHub release zips | Auto on `Reader()`; `download_enabled=False` to forbid | `model_storage_directory=` or `EASYOCR_MODULE_PATH` | Yes | `.pth` / `.pt` (**pickle**) | Release URL hard-coded per package version | **MD5** in config.py, checked |
| RapidOCR | modelscope.cn (`resolve/v3.10.0/...`); 3 default models inside the wheel | Bundled defaults; others auto | `Global.model_root_dir` (default: `<package>/models`) | Yes | ONNX (also MNN, Paddle, `.pth`) | Tag in URL | **SHA256** in default_models.yaml |
| PaddleOCR | hf: `PaddlePaddle/<name>` (default), ModelScope, Baidu BOS | Auto on first use, with fallback between hosts | `PADDLE_PDX_CACHE_HOME` (default `~/.paddlex`), or `*_model_dir=` | Yes with local dirs; also set `PADDLE_PDX_DISABLE_MODEL_SOURCE_CHECK` | Paddle `.pdiparams`; ONNX and safetensors repos also exist | PaddleX calls `snapshot_download` **without revision**: pin by pre-downloading | HF LFS sha256; library does not check one |
| docTR | doctr-static.mindee.com | Auto (`pretrained=True`) | `DOCTR_CACHE_DIR` (default `~/.cache/doctr`) | Yes once cached | `.pt` (loaded `weights_only=True`) | Version in URL | **SHA256 prefix** in filename, checked |
| OnnxTR | GitHub release assets | Auto | `ONNXTR_CACHE_DIR` (default `~/.cache/onnxtr`) | Yes | ONNX | Release tag in URL | SHA256 prefix in filename, checked |
| Surya 2.5 | hf:datalab-to/surya-ocr-2.5 (-gguf) | Auto via `hf_hub_download` | `HF_HOME` / `HF_HUB_CACHE`; local paths `SURYA_GGUF_LOCAL_MODEL_PATH`, `..._MMPROJ_PATH` | `HF_HUB_OFFLINE=1` | safetensors / GGUF | Library calls carry no revision (README says `main`): pre-download with `--revision` | HF LFS sha256 |
| Kraken | Zenodo (HTRMoPo) | **Explicit**: `kraken get <DOI>` | `~/.local/share/kraken` or `htrmopo`; `-m <path>` | Yes | CoreML `.mlmodel` or safetensors | DOI is version-specific | Zenodo **MD5** |
| Calamari | GitHub release tarballs (calamari_models 2.1) | Explicit | any path | Yes | TensorFlow checkpoints (exact file format NOT CONFIRMED) | Release tag | None published |
| TrOCR | hf:microsoft/trocr-* | Auto `from_pretrained`, or explicit `hf download` | `HF_HOME`, `HF_HUB_CACHE`, `cache_dir=` | `HF_HUB_OFFLINE=1` | safetensors + `.bin` (large-handwritten: **`.bin` only**) | `revision=<sha>` | HF LFS sha256 |
| MMOCR | download.openmmlab.com | Auto | `*_weights=` path; cache env var NOT CONFIRMED | Yes with local paths | `.pth` (pickle) | Dated filename | 8-hex suffix in filename (verification NOT CONFIRMED) |
| keras-ocr | GitHub release v0.8.4 | Auto | `KERAS_OCR_CACHE_DIR` (default `~/.keras-ocr`) | Yes | `.h5` | Release tag | SHA256, checked |
| OCRmyPDF | none of its own (uses Tesseract) | n/a | as Tesseract | Yes | as Tesseract | as Tesseract | as Tesseract |
| OpenOCRv2 | hf:Yesianrohn/OpenOCRv2 | Auto | HF vars | `HF_HUB_OFFLINE=1` | safetensors + **remote code** | `revision=` | HF LFS sha256 |
| ocrs | S3 bucket / hf:robertknight/ocrs | Auto on first CLI run | `~/.cache/ocrs` | Yes once cached (flags NOT CONFIRMED) | `.rten` / ONNX / `.pt` | HF revision | HF LFS sha256 |

HF variables (`HF_HOME`, `HF_HUB_CACHE`, `HF_HUB_OFFLINE`): https://huggingface.co/docs/huggingface_hub/package_reference/environment_variables . They are read at import time, so set them before importing.

Code sources for this table:
- raw:JaidedAI/EasyOCR/master/easyocr/easyocr.py and config.py
- raw:RapidAI/RapidOCR/main/python/rapidocr/default_models.yaml, utils/download_file.py, main.py
- raw:PaddlePaddle/PaddleX/develop/paddlex/inference/utils/official_models.py, utils/cache.py, utils/flags.py
- raw:mindee/doctr/main/doctr/utils/data.py, models/utils/pytorch.py
- raw:felixdittrich92/OnnxTR/main/onnxtr/utils/data.py
- raw:datalab-to/surya/master/surya/settings.py, inference/backends/llamacpp.py
- raw:faustomorales/keras-ocr/master/keras_ocr/tools.py, recognition.py
- https://zenodo.org/api/records/10592716

Note: PaddleX and RapidOCR have no checksum step on some paths (RapidOCR skips verification when no sha256 is given). For a hosted product, our own downloader with a pinned URL/revision and our own sha256 manifest is the robust way.

### Dependency conflicts (from PyPI metadata)
- **Kraken 7.3 cannot share an environment with transformers 5.27.1**: kraken pins `safetensors~=0.7.0`, transformers needs `safetensors>=0.8.0`. Kraken also pins `lightning==2.6.6`, `torch<=2.14`, `numpy<2.5`, `scikit-learn~=1.7.2`, `shapely~=2.1.2`.
- **PaddleOCR**: `paddlex[ocr-core]` pins `opencv-contrib-python==4.10.0.84`, paddlex pins `numpy<2.4`, `PyYAML==6.0.2`. docTR needs `opencv-python`, RapidOCR/EasyOCR need `opencv-python-headless`. Several `cv2` distributions in one environment overwrite each other. PaddleOCR docs also recommend a clean environment.
- **MMOCR**: needs `mmcv>=2.0.0rc4,<2.1.0` and old mmdet/mmengine; its install guide uses Python 3.8. Separate environment, likely old torch.
- **docTR 1.2.0** needs `torch>=2.11`, Python >=3.11.
- **Calamari**: TensorFlow. keras-ocr: TensorFlow, `efficientnet==1.0.0`, imgaug.
- **OCRmyPDF 17** needs `pillow>=13`; surya-ocr needs `pillow<14` (compatible only within 13.x).
- Suggested split (recommendation): (A) ONNX env: RapidOCR + OnnxTR; (B) torch env: EasyOCR, docTR, TrOCR, table-transformer; (C) paddle env; (D) kraken env; (E) Tesseract/OCRmyPDF can live anywhere.

---

## 2. Engines

### 2.1 Tesseract (tesserocr / pytesseract). INCLUDE
- URLs: gh:tesseract-ocr/tesseract, gh:sirfz/tesserocr, gh:madmaze/pytesseract, pypi:tesserocr, pypi:pytesseract, https://github.com/tesseract-ocr/tessdoc
- Versions: Tesseract 5.5.6 (2026-12-19); tesserocr 2.13.0 (2026-11-12); pytesseract 0.3.13 (2024-08-16, last commit 2025-02). Engine and tesserocr maintained; pytesseract is slow-moving.
- Licence: Tesseract Apache-2.0, pytesseract Apache-2.0, tesserocr MIT; tessdata repos Apache-2.0 (GitHub licence field). Leptonica BSD-2. Commercial OK.
- Install: `pip install tesserocr` (Linux, macOS and Win64 wheels **bundle Tesseract**; language data separate) or `pip install pytesseract` + system binary. Debian: `apt-get install tesseract-ocr libtesseract-dev libleptonica-dev`. Windows installer: https://github.com/UB-Mannheim/tesseract/wiki (tessdoc); 5.5.6 also ships `tesseract-ocr-w64-setup-5.5.6.20261219.exe` (20.5 MB, GitHub sha256 digest 094084a2c183be3b2d834ae5e15a942ebb85695ea164b1364e50d650c931d7e8).
- Py 3.11 / Win / Linux: yes. CPU-only; no GPU needed.
- Sizes: eng.traineddata: fast 4.1 MB, best 15.4 MB, tessdata 23.5 MB. tesserocr wheel 5.6 MB Linux, 23.2 MB Win.
- Code (raw:sirfz/tesserocr/master/README.rst):
```python
from tesserocr import PyTessBaseAPI
with PyTessBaseAPI() as api:
    api.SetImageFile('sample.jpg')
    print(api.GetUTF8Text())
    print(api.AllWordConfidences())
```
  pytesseract (raw:madmaze/pytesseract/master/README.rst): `pytesseract.image_to_data(Image.open('test.png'))`, also `timeout=` supported.
- Output: TSV header `level page_num block_num par_num line_num word_num left top width height conf text` (raw:tesseract-ocr/tesseract/main/src/api/baseapi.cpp). Axis-aligned pixel boxes. conf 0-100 for words, `-1` on page/block/paragraph/line rows (same file). Also hOCR, ALTO, PAGE, searchable PDF. Word confidences from tesserocr are ints; MeanTextConf per region.
- Languages: 100+ (README). Handwriting: not a supported feature (no official claim; treat as poor, NOT CONFIRMED). Tables: none. Layout: page segmentation into blocks/lines. Input: images only; **no PDF input** (raw:tesseract-ocr/tessdoc/main/InputFormats.md).
- Security: C++ image parsing via Leptonica on untrusted input; keep patched and sandboxed. No pip advisories found for either wrapper. Note: bundled wheels mean Tesseract/Leptonica patches arrive only with wheel updates. Use one API instance per worker.

### 2.2 EasyOCR. INCLUDE as optional (low priority)
- URLs: gh:JaidedAI/EasyOCR, pypi:easyocr
- 1.7.2 (2024-09-24). Last commit 2026-11-13; no release for 2+ years: weakly maintained.
- Code Apache-2.0. Weights: **no separate weights licence found: NOT CONFIRMED** (detector is CRAFT from clovaai).
- `pip install easyocr` (torch, torchvision, opencv-headless...). Windows: install torch first. CPU: `gpu=False`.
- Sizes: wheel 2.9 MB; craft_mlt_25k.zip 77.2 MB; english_g2.zip 14.0 MB; latin_g2.zip 14.2 MB.
- Code / output (raw:JaidedAI/EasyOCR/master/README.md):
```python
import easyocr
reader = easyocr.Reader(['ch_sim','en'], gpu=False)
result = reader.readtext('chinese.jpg')
# [([[189, 75], [469, 75], [469, 165], [189, 165]], '愚园路', 0.3754989504814148), ...]
```
  4-point pixel quad, text, confidence 0-1. `detail=0` returns strings only.
- 80+ languages (combinations restricted). Handwriting: **not supported** (listed as "coming next"). No tables/layout. Images only (path, URL, bytes, numpy); no PDF.
- Security: `torch.load(..., weights_only=False)` in recognition.py and detection.py, so a swapped model file executes code; MD5 check is the only guard. `readtext` fetches http(s) URLs (`urlretrieve` in utils.py): **SSRF if user strings reach it; pass bytes only**. Custom recognisers append `user_network_directory` to `sys.path`.

### 2.3 RapidOCR. INCLUDE (recommended default)
- URLs: gh:RapidAI/RapidOCR, pypi:rapidocr, https://rapidai.github.io/RapidOCRDocs/
- 3.10.1 (2026-12-08); active. `rapidocr-onnxruntime` 1.4.4 (2025-01) is the old package; do not use.
- Code Apache-2.0. Weights Apache-2.0, explicitly stated (raw:RapidAI/RapidOCR/main/python/MODEL_LICENSES.md; converted PaddleOCR models). Fonts and dictionaries excluded from that declaration. Commercial OK.
- `pip install rapidocr onnxruntime`. requires_python >=3.8,<4 (3.11 classifier). Win/Linux: OS-independent wheel. CPU-first; GPU optional.
- Size: wheel 27.3 MB, containing PP-OCRv6 det small 9.9 MB, rec small 21.2 MB, cls 0.6 MB. (Note: installing the package therefore brings models with it; that happens at enable time, not in our repo.)
- Code (raw:RapidAI/RapidOCR/main/README.md):
```python
from rapidocr import RapidOCR
engine = RapidOCR()
result = engine(img_url)   # path/bytes/array also; pass bytes in production
```
- Output (utils/output.py, utils/to_json.py): `RapidOCROutput(boxes: np.ndarray, txts: tuple[str], scores: tuple[float], word_results, elapse)`; `to_json()` -> `[{"box": [[x,y]x4], "txt": str, "score": float}]`, `None` if empty; `to_markdown()`. Score 0-1 (config `text_score: 0.5` filters). `return_word_box` option.
- Languages: Chinese+English default; PP-OCRv6 multi model; others in model list. Handwriting quality: NOT CONFIRMED. Tables/layout: not in this package (separate RapidAI projects, not reviewed). Images only; PDF support NOT CONFIRMED (assume rasterise with pypdfium2).
- Security: ONNX (no pickle) on default engine; the `torch` engine uses `.pth` (load flags NOT CONFIRMED). Accepts URLs: SSRF consideration. No advisories found.

### 2.4 PaddleOCR (PP-OCRv6). INCLUDE (separate environment)
- URLs: gh:PaddlePaddle/PaddleOCR, pypi:paddleocr, pypi:paddlepaddle, https://www.paddleocr.ai/latest/en/version3.x/pipeline_usage/OCR.html
- paddleocr 3.8.0 (2026-12-03), paddlex 3.8.0; paddlepaddle 3.3.1 (2026-03-24) on PyPI. Very active. Latest classical pipeline: **PP-OCRv6** (tiny/small/medium). PaddleOCR-VL-1.8 is a VLM (other researcher).
- Code Apache-2.0; PP-OCRv6 HF model cards `license: apache-2.0`. Commercial OK.
- Install: `python -m pip install paddleocr` + an inference engine: paddlepaddle (`python -m pip install paddlepaddle==3.2.0 -i https://www.paddlepaddle.org.cn/packages/stable/cpu/`, https://www.paddleocr.ai/latest/en/version3.x/paddlepaddle_installation.html), or `engine="onnxruntime"` / `engine="transformers"` (OCR.en.md), which avoids paddlepaddle.
- Python 3.11, Win amd64 and Linux wheels exist. CPU OK.
- Sizes: paddlepaddle wheel 105 MB Win / 195 MB Linux; PP-OCRv6 medium det 62 MB, medium rec 76.5 MB (ONNX 76.6, safetensors 76.7); small rec 21.1 MB.
- Code (raw:PaddlePaddle/PaddleOCR/main/docs/version3.x/pipeline_usage/OCR.en.md):
```python
from paddleocr import PaddleOCR
ocr = PaddleOCR(use_doc_orientation_classify=False, ...)
result = ocr.predict("./general_ocr_002.png")
for res in result:
    res.save_to_json("output")
```
- Output (same file): `{'res': {'input_path', 'page_index', 'model_settings', 'doc_preprocessor_res', 'dt_polys' (N,4,2 int16), 'text_det_params', 'textline_orientation_angles', 'text_rec_score_thresh', 'rec_texts': [...], 'rec_scores': [...] (0-1), 'rec_polys', ...}}`. numpy arrays become lists in JSON. Optional single-character boxes.
- Languages: PP-OCRv6 one model for 50 languages; 100+ overall. Handwriting: PP-OCR handles some; quality NOT CONFIRMED. Tables/layout: via PP-StructureV3 pipeline (`paddleocr[all]` / extra group). Input: images **and PDF** (multi-page; `page_index`).
- Security: PyPI advisories on paddlepaddle include critical code/command injection and path traversal (CVE-2024-0521, -0815, -0817, -0818, -0917, -1603); all 2024, fixed-version status NOT checked per item. Default model source is Hugging Face without revision pin. Accepts URL input.

### 2.5 docTR (Mindee). INCLUDE
- URLs: gh:mindee/doctr, pypi:python-doctr, https://mindee.github.io/doctr
- 1.2.0 (2026-11-24); active.
- Code Apache-2.0. Weights: **no separate weights licence found (NOT CONFIRMED)**; hosted by Mindee. LynxTSR table architecture comes from a third party (torvexlabs).
- `pip install python-doctr` (extras `viz,html,contrib`). Python >=3.11, OS independent; torch>=2.11. CPU works; GPU optional.
- Sizes: fast_base .pt 65.8 MB (v0.8.1 asset); other .pt sizes NOT CONFIRMED.
- Code (docstring in raw:mindee/doctr/main/doctr/models/zoo.py; input is a list of HxWx3 uint8 arrays):
```python
from doctr.models import ocr_predictor
model = ocr_predictor('db_resnet50', 'crnn_vgg16_bn', pretrained=True)
out = model([input_page])   # input_page: np.uint8 array
data = out.export()
```
  PDF/image loading: `doctr.io.DocumentFile.from_pdf / from_images` (same API as the OnnxTR README).
- Output (raw:mindee/doctr/main/doctr/io/elements.py): Document -> pages[{page_idx, dimensions (h,w), orientation, language}] -> blocks[{geometry, objectness_score}] -> lines -> words[{value, confidence, geometry, objectness_score, crop_orientation, font_style}]. Geometry is **relative (0-1)** `((xmin,ymin),(xmax,ymax))` or 4-point polygon when not assuming straight pages. Confidence 0-1. Also hOCR XML, render to text.
- Languages: Latin-vocabulary focus (exact supported list NOT CONFIRMED). Handwriting: NOT CONFIRMED. Layout, table and formula recognition exist. PDF and images.
- Security: loads `.pt` with `weights_only=True` (still keep torch current: CVE-2025-32434, CVE-2026-24747). `from_url` fetches webpages (SSRF; do not expose). Repo ships an example API template, not production auth.

### 2.6 OnnxTR. INCLUDE (preferred way to offer docTR models on CPU)
- URLs: gh:felixdittrich92/OnnxTR, pypi:onnxtr
- 0.10.0 (2026-11-23); maintained by essentially one person, ~200 stars.
- Apache-2.0 code; weights are ONNX exports of docTR models; **separate weights licence NOT CONFIRMED**.
- `pip install "onnxtr[cpu-headless]"` (also gpu, openvino). Python >=3.11. Win/Linux. CPU-first; GPU optional.
- Sizes: rep_fast_base 42.3 MB, crnn_vgg16_bn 63.2 MB, db_resnet50 100.9 MB, vitstr_small 85.8 MB. 8-bit variants for some.
- Code (README):
```python
from onnxtr.io import DocumentFile
from onnxtr.models import ocr_predictor
model = ocr_predictor(det_arch="fast_base", reco_arch="vitstr_base")
result = model(DocumentFile.from_pdf("path/to/your/doc.pdf"))
json_output = result.export()
```
- Output: same tree as docTR. `detect_layout=True`, `detect_tables=True` (cells: row_start, col_start, value), `detect_formulas=True`. Lazy paging and `on_error="skip"` for long documents. PDF + images.
- Security: ONNX only; hash-prefix checked; depends on defusedxml. `from_url` (weasyprint) is SSRF-prone. No advisories.

### 2.7 Surya. EXCLUDE (licence)
- URLs: gh:datalab-to/surya, pypi:surya-ocr, hf:datalab-to/surya-ocr-2.5
- 0.24.1 (2026-12-04); very active.
- Code Apache-2.0. **Weights: modified OpenRAIL-M** (raw:datalab-to/surya/master/MODEL_LICENSE). Barred if (a) gross revenue > USD 5M in prior year, (b) funding > USD 5M, or **(c) you provide any product or service competing with Licensor's** (this has no revenue threshold; a hosted OCR service competes with the Datalab API). "Distribution" includes hosted services. Also share-alike clause covering Output, and attribution duty on Output. Needs a paid licence from https://www.datalab.to/pricing .
- Now a **689M-parameter VLM**, not a classical engine (README). `pip install surya-ocr` is a client that needs Docker+vLLM (NVIDIA) or `llama-server` (CPU/Apple). ~1.4 GB weights. Python >=3.10.
- Code: `RecognitionPredictor(SuryaInferenceManager())([image])`; CLI `surya_ocr page.png`.
- Output (README): per page `blocks[{label, raw_label, reading_order, html, polygon, bbox [x0,y0,x1,y1] px, confidence 0-1, skipped, error}]`, `image_bbox`. Layout, tables (HTML), math, 91 languages, PDF+images.
- Security: Docker spawn from worker; transformers >=5.18 tokenizer bug.

### 2.8 Kraken. INCLUDE only if historical/handwritten scripts matter (Linux only)
- URLs: gh:mittagessen/kraken, pypi:kraken, https://kraken.re
- 7.3 (2026-12-04); active.
- Code Apache-2.0. **Model licences are per model on Zenodo**: the example CATMuS print French model (10.5281/zenodo.10592716) is CC-BY-4.0 (attribution required). Check each; some may be NC (not surveyed).
- `pip install kraken` (`kraken[pdf]` for PDF). Python 3.10-3.14 (README says 3.13). **Linux and macOS only; no Windows** (README). CPU usable; GPU helps.
- Sizes: wheel 5 MB; CATMuS model 22.9 MB.
- Code (raw:mittagessen/kraken/main/docs/user_guide/api.rst): `SegmentationTaskModel.load_model().predict(im, SegmentationInferenceConfig())`, then `RecognitionTaskModel.load_model('model.safetensors').predict(im, segmentation, RecognitionInferenceConfig())`, iterate `record.prediction`. CLI: `kraken -i image.tif image.txt segment -bl ocr -m <model>`.
- Output: records with `prediction`, `cuts` (per-character polygons), `confidences` (per character; scale NOT CONFIRMED); lines with baseline+boundary or bbox. ALTO/PageXML/hOCR serialisation.
- Handwriting: yes, with an HTR model. Layout: line segmentation, reading order. Tables: NOT CONFIRMED. Languages: per model; RTL, BiDi, vertical.
- Security: CoreML `.mlmodel` or safetensors (no pickle for these). No advisories.

### 2.9 Calamari. EXCLUDE
- gh:Calamari-OCR/calamari, pypi:calamari-ocr. 2.3.1 (2024-11-12), last commit 2026-05.
- **Code GPL-3.0** (PyPI, GitHub). Server-side use without distribution does not trigger GPL source release in the way AGPL does, but any distribution (on-prem image) would. calamari_models repo is MIT.
- `pip install calamari-ocr` (TensorFlow, `ocrd-fork-tfaip`). Line recogniser only (needs external line segmentation). Aimed at historical print. Python 3.11/Windows: NOT CONFIRMED. Python snippet and output structure: NOT CONFIRMED (docs at https://calamari-ocr.readthedocs.io). Models ~30 MB each.

### 2.10 TrOCR (Microsoft, via transformers). INCLUDE as a handwriting line recogniser, with a legal check
- URLs: hf:microsoft/trocr-base-handwritten, gh:microsoft/unilm, pypi:transformers
- transformers 5.27.1 (2026-12-11, maintained). Model files date from 2024-2025 and are static.
- unilm repo MIT. HF cards: only **trocr-base-handwritten declares `license: mit`** (among base-printed, large-printed, large-handwritten checked); the others have **no licence tag: NOT CONFIRMED**.
- `pip install transformers torch pillow`. Python 3.11, Win, Linux. CPU works but slow (speed NOT CONFIRMED).
- Sizes: base 1.33 GB, large 2.23-2.43 GB (safetensors; large-handwritten is `.bin` only).
- Code (hf:microsoft/trocr-base-handwritten README):
```python
processor = TrOCRProcessor.from_pretrained('microsoft/trocr-base-handwritten')
model = VisionEncoderDecoderModel.from_pretrained('microsoft/trocr-base-handwritten')
pixel_values = processor(images=image, return_tensors="pt").pixel_values
generated_ids = model.generate(pixel_values)
generated_text = processor.batch_decode(generated_ids, skip_special_tokens=True)[0]
```
- Output: a string. **No boxes, no detector, no confidence by default** (deriving one from generate scores is our own work). Single text line only: pair with a detector. English (IAM) for handwritten. Images only.
- Security: prefer safetensors and pin `revision=`. Transformers advisories in 2026 (CVE-2026-4372 RCE, -5241, -80047, -145808 serve bypass): stay current; never `trust_remote_code`.

### 2.11 MMOCR. EXCLUDE (abandoned)
- gh:open-mmlab/mmocr, pypi:mmocr. 1.0.1 (2023-07-04); last commit 2024-11.
- Code Apache-2.0; weight/training-data licences NOT CONFIRMED.
- Install `mim install mmengine mmcv mmdet mmocr`; guide uses Python 3.8. Python 3.11 feasibility NOT CONFIRMED.
- Code: `MMOCRInferencer(det='DBNet', rec='SAR')`. Output (docs/en/user_guides/inference.md): `{'predictions':[{'det_polygons':[[x1,y1,x2,y2,...]], 'det_scores':[], 'rec_texts':[], 'rec_scores':[]}]}`. PDF not supported (NOT CONFIRMED). Weights `.pth` pickle.

### 2.12 keras-ocr. EXCLUDE (dormant)
- gh:faustomorales/keras-ocr, pypi:keras-ocr. 0.9.3 (2023-11-06). GitHub's latest release is 0.8.4 (2020).
- MIT code; weight licence NOT CONFIRMED. TensorFlow; Py 3.11 classifier present, actual compatibility NOT CONFIRMED.
- Code: `keras_ocr.pipeline.Pipeline().recognize([image])` -> list per image of `(word, box)` tuples. **No confidence.** English only (NOT CONFIRMED), no PDF.
- Weights: craft_mlt_25k.h5 83.3 MB, crnn_kurapan.h5 35.2 MB.

### 2.13 OCRmyPDF. INCLUDE (as "searchable PDF" output, not a recogniser)
- gh:ocrmypdf/OCRmyPDF, pypi:ocrmypdf, https://ocrmypdf.readthedocs.io/
- 17.16.1 (2026-12-30); very active.
- **MPL-2.0** (file-level copyleft; fine for hosted use). Uses Tesseract (Apache-2.0). **Ghostscript (AGPL) is now optional**: pypdfium2 can rasterise and PDF/A can be produced without it (docs/introduction.md, installation.md). AGPL claim for Ghostscript is from general knowledge: NOT CONFIRMED in this pass. Do not install Ghostscript in our image.
- `pip install ocrmypdf` + Tesseract. Python >=3.11. Windows (winget/choco) and Linux (`apt install ocrmypdf`, which pulls Ghostscript).
- Code (docs/api.md):
```python
import ocrmypdf
from ocrmypdf import OcrOptions
if __name__ == '__main__':
    ocrmypdf.ocr(OcrOptions(input_file='input.pdf', output_file='output.pdf', deskew=True, languages=['eng']))
```
  Text only: `output_type='none'`, `output_file=os.devnull`, `sidecar=BytesIO()`.
- Output: PDF with text layer + optional plain-text sidecar. No JSON, boxes or confidence through this API. PDF (and images) input.
- Security: spawns subprocesses, manages signals (docs advise running as subprocess for isolation); processes hostile PDFs, so sandbox with limits. No advisories found.

### 2.14 OpenOCR / OpenOCRv2 (extra). WATCH, do not include yet
- gh:Topdu/OpenOCR, pypi:openocr-python 0.2.0 (2026-12-22), hf:Yesianrohn/OpenOCRv2 (apache-2.0).
- 229 languages, 10 scripts. det 37.6 MB, rec_ar 146.6 MB, rec_ctc 87.9 MB safetensors.
- Code (docs/openocrv2.md): `AutoModel.from_pretrained(repo, subfolder='det', trust_remote_code=True)`; `det.ocr(image, rec)` -> `{'text', 'regions':[{'text','rec_score','quad'}]}`. CLI `openocr --task ocrv2 --input_path image.jpg --mode mobile`.
- Risks: **trust_remote_code=True**, weeks old, hosted under a personal HF account, depends on PyMuPDF (AGPL/commercial dual licence; general knowledge, NOT CONFIRMED here) and modelscope. Windows: NOT CONFIRMED.

### 2.15 ocrs (extra). EXCLUDE
- gh:robertknight/ocrs. Rust CLI/library (`cargo install ocrs-cli --locked`), not a Python package. Apache-2.0 code; **models CC-BY-SA-4.0** (hf:robertknight/ocrs). Latin only, "early preview" (README). `--json` output schema NOT CONFIRMED. Models: det 2.5 MB, rec 9.7 MB.

---

## 3. Other Hugging Face neural (non-VLM) detection/recognition/layout models

| Model | Role | Licence tag | Size, format | Note |
|---|---|---|---|---|
| hf:PaddlePaddle/PP-OCRv6_{tiny,small,medium}_{det,rec}[_onnx/_safetensors] | det + rec | apache-2.0 | 21-77 MB | Usable via PaddleOCR engines; best HF option |
| hf:microsoft/trocr-* (also -small, -str, -stage1) | line rec | see 2.10 | up to 2.4 GB | |
| hf:microsoft/table-transformer-detection | table detection | mit | 115 MB safetensors | no text reading |
| hf:microsoft/table-transformer-structure-recognition-v1.1-all | table structure | mit | 115 MB safetensors | pair with an OCR engine |
| hf:docling-project/docling-layout-heron | layout | apache-2.0 | 172 MB safetensors | |
| hf:Yesianrohn/OpenOCRv2 | det + rec | apache-2.0 | see 2.14 | remote code |

Loader code and output shapes for table-transformer and layout-heron: NOT CONFIRMED (not researched). Docling (a framework that wraps several of these engines) was not researched.

---

## 4. Design consequences (recommendations)
1. Default engines: RapidOCR, Tesseract, PaddleOCR (PP-OCRv6), OnnxTR/docTR. Add-ons: OCRmyPDF (searchable PDF), TrOCR (handwriting lines), EasyOCR, Kraken (Linux, historical).
2. Rasterise PDFs ourselves (pypdfium2) so every engine accepts PDF.
3. Normalise to one schema: pixel quads + confidence 0-1 (Tesseract /100, drop -1 rows; docTR multiply by page size; keras/TrOCR null confidence). Confidences are not comparable across engines.
4. Only pass bytes/arrays to engines, never user-supplied strings or URLs.
5. Own download manifest (URL + revision + sha256) and offline mode at run time; one venv/container per dependency group.
