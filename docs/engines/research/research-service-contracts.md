# Service contracts for engine YAML

Researched 2027-01-02. Read-only: official docs, OpenAPI files and SDK source. No accounts, no authenticated or paid calls, no keys used. Nothing here was live-tested with a key. `NC` = NOT CONFIRMED. `DN` = design note (inference). Gap-filling companion to research-cloud-and-frameworks.md and research-hosted-vlms.md.

---

## Reducto parse

- Sources: https://platform.reducto.ai/openapi.json (v1.12.29-959-g347154d10f40), https://docs.reducto.ai/llms-full.txt, https://reducto.ai/pricing (seen 2027-01-02).
- Base `https://platform.reducto.ai`. Auth `Authorization: Bearer <key>`. Key: https://studio.reducto.ai/ -> API Keys.
- Cheapest key check: `GET /jobs` (authenticated list, no pages billed; DN). `GET /version` is not proven to require auth.
- Inline file is a two-step flow; `/parse` does not take base64 (`input` = URL, `reducto://` id, `jobid://`, or a list).
  1. `POST /upload` multipart, field `file` -> `{"file_id":"reducto://...","presigned_url":null}`.
  2. `POST /parse` JSON: `{"input":"reducto://...","settings":{"model":"r-1-mini","return_ocr_data":true}}` (`model`: `r-1` default, `r-1-mini`, `legacy`).
- Sync answer: `job_id, duration, usage, result`. Async: `POST /parse_async` -> `{job_id}` -> `GET /job/{job_id}`: `status` = `Pending|Idle|Completed|Failed`, result in `result` (a full ParseResponse), `error`, `reason`, `progress`.
- `result.type` = `"full"` or `"url"` (large results: fetch `result.url`, which holds the chunks).
- Paths: text `result.chunks[].content` (join). Blocks `result.chunks[].blocks[]{type, content, bbox, confidence "low"|"high", granular_confidence}`. Lines `result.ocr.lines[]{text, bbox, confidence 0-1|null, rotation, chunk_index}`; words `result.ocr.words[]` same shape (only with `return_ocr_data`).
- Boxes: `bbox{left,top,width,height,page (1-based),original_page}`, normalised 0-1, top-left origin.
- Tables: no cell array. Table block `content` in `formatting.table_output_format` = `html|json|md|csv|dynamic` (`jsonbbox` not on r-1). Cell boxes: `settings.return_citations` -> `extra.cell_citations` (inner shape NC).
- Errors: ErrorDetail `{code:int, name, message, job_id}` (also `job.error`); validation `{detail:[...]}`. Which envelope a sync HTTP error uses: NC. 413 = image too large.
- Usage: `usage.num_pages`, `usage.credits` (null on the new pricing model), `usage.usage_breakdown`.
- Limits: `/upload` 100 MB (presigned 5 GB); image < 50 megapixels and 15,000 px per axis.
- Price per 1,000 pages: r-1 $10, r-1 mini $1. Free: $150 usage credit (card requirement NC).
- Data: uploads expire after 24 h; jobs about 12 h unless `settings.persist_results`; ZDR agreement only Growth/Enterprise; `DELETE /job/{job_id}`. Training policy: NC.

---

## Datalab (hosted Marker/Surya)

- Sources: https://www.datalab.to/openapi.json (unversioned), https://documentation.datalab.to (= docs.datalab.to) pages `common/limits`, `platform/billing`, `platform/security`, `recipes/conversion/conversion-api-overview`, https://www.datalab.to/pricing (2027-01-02).
- Base `https://www.datalab.to`. Auth `X-API-Key: <key>`. Key: Datalab dashboard (https://www.datalab.to, sign up).
- Cheapest key check: `GET /api/v1/user_health` -> `{"status":"ok"}`; without a valid key 401 `{"detail":"Invalid API key provided. ..."}` (verified live, unauthenticated). Also `GET /api/v1/account/credits`.
- `/api/v1/ocr` and `/api/v1/marker` are **deprecated**. Use `POST /api/v1/convert`, **multipart**: `file` (png/jpg/webp/pdf) or `file_url`; `mode` = `lite|fast|balanced` (default) `|accurate`; `output_format` = `markdown|html|json|chunks` (comma list); `word_bboxes`, `extras`, `page_range`, `max_pages`.
```
curl -X POST https://www.datalab.to/api/v1/convert -H "X-API-Key: K" -F file=@page.png -F mode=fast -F output_format=markdown,html,json -F word_bboxes=true
```
- Async only. Create -> `{success, error, request_id, request_check_url}`. Poll `GET /api/v1/convert/{request_id}` (`?wait=8`): `status` = `"complete"` when done; failure = `success:false` + `error` (status string for failure NC). If `result_url` is set, download it and merge, keeping non-null poll fields.
- Paths: `markdown`, `html`, `json`, `page_count`, `total_cost`, `cost_breakdown`, `parse_quality_score` (0-5).
- JSON blocks (shape from the open-source Marker README; hosted parity NC): page tree `children[]{id, block_type, html, polygon[[x,y]x4] clockwise from top-left, children}`. No plain-text field; text is inside `html`.
- Words: only in `html`, as `<span data-bbox="x0 y0 x1 y1" data-confidence="...">` (needs `word_bboxes`, not available in `lite`). Docs example is space-separated integers; units/normalisation and confidence scale NC. No word array in JSON. Lines: no line array.
- Tables: HTML/markdown; per-cell boxes with `extras=table_cell_bboxes` (attributes on `<td>/<th>/<tr>`).
- Errors: `{"detail":"..."}`; 429 rate/page-concurrency (can appear while polling); 402 `credits_exhausted` without a card.
- Limits: 200 MB per file, 7,000 pages; free plan 25 req/min. Pixel limit NC.
- Price per 1,000 pages: lite $0.50, fast $1.33, balanced $4, accurate $10; word boxes +$2. EU +25%.
- Free: one-time credit, no card: $5 (personal email) or $10 (work email), same again on adding a card; does not expire.
- Data: results deleted about 1 day after completion; `DELETE /api/v1/results/{request_id}`. Training only if the team opts in (discount).

---

## Mindee v2 OCR

- Sources: https://api-v2.mindee.net/openapi.json (2.0.0), https://docs.mindee.com (`integrations/technical-limitations`, `models/data-processing-policies`, `account-management/plans`, `integrations/api-keys`).
- Base `https://api-v2.mindee.net`. Auth `Authorization: <api key>` (no scheme word). Key: https://app.mindee.com/settings?tab=api-keys.
- Cheapest key check: `GET /v2/search/models` (params `name, model_type, page, per_page`).
- **`model_id` is required**: the user must create an OCR (Raw Text) model in the app and supply its UUID.
- `POST /v2/products/ocr/enqueue`, JSON or multipart. JSON: `{"model_id":"<uuid>","file_base64":"<b64>","filename":"page.png"}` (others: `url`, `file`, `alias`, `webhook_ids`). -> 202 `{job:{id, status, polling_url, result_url, error,...}}`.
- Poll `GET /v2/jobs/{job.id}?redirect=false`: `job.status` = `Processing|Processed|Failed`; error in `job.error{status,code,title,detail,errors[]}`. Without `redirect=false` a finished job may answer 302 to the result (DN from the declared 302).
- Result `GET /v2/products/ocr/results/{inference_id}` (URL is in `job.result_url`): `inference.result.pages[]{content, words[]{content, polygon[[x,y],...]}}`, `inference.file.page_count`.
- Text `inference.result.pages[].content`. No line list, **no confidence**, no tables. Polygon clockwise; coordinates relative 0-1, top-left (from earlier docs reading; the spec itself only says "clockwise").
- Errors: `{status, code, title, detail, errors[]}`; 401 bad key, 422, 429.
- Limits: 100 MB; free trial max 10 pages; 400 POST/min, 2,400 GET/min per organisation. Pixel limit NC.
- Price: Starter EUR 44/month with 6k credits (about EUR 7.33 per 1,000 credits, annual billing); Pro EUR 116/month. Default 1 credit per page (OCR model's own cost NC). Failed jobs are free.
- Free: trial only (14 days per earlier research; card requirement NC).
- Data: original file never written to disk (unless "Allow Mindee to Keep Documents", off by default); results kept 12 h (1-24 configurable), optional delete-on-fetch. Training: NC.

---
## LlamaParse v2 (LlamaCloud)

- Sources: https://api.cloud.llamaindex.ai/api/openapi.json; https://developers.llamaindex.ai/llamaparse/general/{pricing,billing,limits,data_retention,rate_limits,regions} (2027-01-02). API `version` dates listed up to `2026-12-15`.
- Base `https://api.cloud.llamaindex.ai` (EU `https://api.cloud.eu.llamaindex.ai`). Auth `Authorization: Bearer <key>`. Key: https://cloud.llamaindex.ai (API Keys).
- Cheapest key check: `GET /api/v2/parse?page_size=1` (free; without key 401 `{"detail":"Not authenticated"}`, verified).
- `POST /api/v2/parse/upload`, **multipart**: `file` and `configuration` (a JSON *string*). Both `tier` and `version` are required: `{"tier":"cost_effective","version":"latest"}` (tiers `fast|cost_effective|agentic|agentic_plus`). Returns `{id, project_id, status, ...}` at top level. There is no inline base64 JSON form (`POST /api/v2/parse` takes `file_id` or `source_url`).
- Poll `GET /api/v2/parse/{id}?expand=text,markdown,items,metadata` (or long-poll `GET .../{id}/completion`). State `job.status` = `PENDING|RUNNING|COMPLETED|FAILED|CANCELLED`; errors `job.error_message`, `job.error_code`.
- Paths: text `text.pages[].text`; markdown `markdown.pages[].markdown` (`success:false` pages carry `error`); items `items.pages[].items[]{type, md, value, bbox[]{x,y,w,h,r?,confidence?,start_index?,end_index?}}` with `items.pages[].page_width/page_height` in **points**, top-left. Tables: item `type:"table"` with `rows[][]` (cell values), `html`, `csv`, `md`. Confidence `metadata.pages[].confidence` 0-1, nullable.
- Lines/words: only by `output_options.granular_bboxes:["line","word","cell"]`; result is a separate JSONL download (`result_content_metadata.grounded_items` presigned URL), row shape `lines[]{span,bbox,words[]{span,bbox}}` (span = offsets, no text copy).
- Usage: `usage.credits` (job, via `expand=usage`; null until billed).
- Limits: 512 MB, 10,000 pages; 500 create requests per window (window NC); pixel limit NC.
- Price per 1,000 pages (Pay as you go, $1.25/1k credits): fast $1.25, cost_effective $3.75, agentic $12.50, agentic_plus $31.25.
- Free: **10,000 credits every month** on the $0 plan (card requirement NC).
- Data: parse jobs, results, source files and cache kept 48 h. Training policy: NC.

---
## Unstructured (Transform API v2; Partition endpoint is legacy)

- Sources: https://docs.unstructured.io/transform/api/parseRun (OpenAPI 0.1.0), `/transform/{parse-response,jobs,limits,retention,recovery,authentication}`, https://unstructured.io/pricing (2027-01-02); legacy spec https://api.unstructuredapp.io/general/openapi.json.
- Base `https://transform.unstructured.io`. Auth header `unstructured-api-key: <key>` (or Bearer). Key: https://transform.unstructured.io/api-keys.
- Cheapest key check: `GET /api/v2/jobs?limit=1` (free; without key 401 `{"code":"unauthorized","message":...}`, verified).
- `POST /api/v2/parse?include=coordinates&include=table_html`, **multipart**: `input` (file), `output=elements` (default `markdown`), optional `profile=balanced|best`. No base64 JSON.
- Response 200 `{id, status, markdown|elements, metadata{page_count}, warnings, failed_pages, degraded_pages}`; the request waits up to 15 min, else 202 + `Location` (`Prefer: wait=0` forces it). Poll `GET /api/v2/jobs/{id}`: `status` = `queued|processing|completed|completed_with_warnings|failed|cancelled`; result under `result.markdown|result.elements`, error under `error`.
- Paths: `elements[]{element_id, type, text, metadata{page_number, parse_confidence 0-1|null, coordinates, text_as_html}}` (prefix `result.` when polled). `parse_confidence` = agreement with OCR, not a correctness probability. No words or lines. Tables: `metadata.text_as_html` on `Table`/`Form` elements. Coordinates: one box object, or an array (with `page_number`) for multi-page elements; inner field names/units NC.
- Errors `{code, message}`; 402 `insufficient_balance` (+`balance_usd`), 403 `quota_exceeded`, 401, 410 `result_expired`.
- Limits: 100 MB; bmp, docx, heic, jpeg, jpg, pdf, png, pptx, tiff. Pixel and rate limits not published.
- Price per 1,000 pages: Balanced $10, Best $15. (Legacy Partition: fast $2, hi_res $20, vlm $30.)
- Free: $150 one-time credit, no card (Personal plan).
- Data: uploads expire after 24 h; result retention not published (`result_expires_at` on the job); `DELETE` job exists but does not promise immediate data deletion. Training: NC.
- Legacy alternative (still documented): `POST https://api.unstructuredapp.io/general/v0/general`, multipart `files`, `strategy`, `coordinates=true`; answer is a bare JSON array of elements.

---
## LandingAI ADE Parse (Gen2, DPT-3)

- Sources: https://docs.landing.ai/dpt3/openapi-adev2.json (1.0.0), `/dpt3/{parse-input,parse-response,parse-async,rate-limits,credit-consumption,parse-troubleshoot}`, `/ade/{ade-pricing,zdr}` (2027-01-02; snapshot `dpt-3-pro-20261111` default in US since 2026-12-18). Use Gen2, not the old `/v1/ade/parse`.
- Base `https://api.ade.landing.ai` (EU host `ade.eu-west-1.landing.ai` is the console; EU API host NC). Auth `Authorization: Bearer <key>`. Key: https://ade.landing.ai/settings/api-key.
- Cheapest key check: `GET /v2/parse/jobs` (free; without key 401 `{"code":"invalid_api_key","message":"Missing Authorization header"}`, verified).
- `POST /v2/parse`, **multipart**: `document` (file) or `document_url`; optional `model` (`dpt-3-pro-latest` default, `dpt-3-verity` for confidence), `options` = JSON string (`pages` 1-indexed, `atomic_grounding` default true, `inline_markdown`, `blocks.table.format` `html|markdown`). No base64 JSON. 200, or 206 partial.
- Async: `POST /v2/parse/jobs` (+`service_tier=standard|priority`) -> 202 `{job_id,status}` -> `GET /v2/parse/jobs/{job_id}`: `pending ... completed|failed`, result in `result`.
- Paths: text `markdown` (with markup). Tree `structure.children[]` (pages) `.children[]` (blocks; `type` text, table, figure...; tables have `table_cell` children). Each node `grounding{page, range{start,end} (code points into markdown), box{xmin,ymin,xmax,ymax}}`, normalised 0-1.
- Lines/words: `atomic_grounding[]{page, range, box, confidence?}` on leaf blocks; one per **line** or per **word** depending on snapshot (Pro 20261111 and Verity: words; EU Pro default 20260710: lines). Text = slice of `markdown` by `range`. Confidence 0-1 only on Verity words.
- Tables: HTML in `markdown`; cells as `table_cell` child blocks (row/column index fields NC; derive from the HTML).
- Errors `{code, message}`; 401, 402 (no credits), 429, 502, 503. Failed pages: `metadata.failed_pages`.
- Usage `metadata.billing.total_credits`, `metadata.page_count`.
- Limits: image <= 178,956,970 pixels; 6,000 pages async (sync: per-minute page limit). Max bytes NC.
- Price: 1 credit = $0.01. Pro priority 1 credit/page + 0.5 per 1,000 output chars (standard half); Verity 0.3 + 0.2 (standard half). So Pro priority is at least $10 per 1,000 pages plus text.
- Free: 1,000 credits, expire 90 days after account creation (card requirement NC).
- Data: job results pollable up to 7 days; ZDR option deletes documents when the operation finishes (plan-dependent, NC). Default document retention and training: NC.

---
## Upstage Document Parse / Document OCR

- Sources: https://console.upstage.ai/api/parse/document-parsing, `/api/parse/document-ocr`, `/docs/capabilities/parse/{input-requirements,data-handling,understanding-output}`, `/docs/resources/error-codes` (append `.md`); https://www.upstage.ai/pricing. Alias `document-parse` = `document-parse-260930`; OCR `ocr-260930`.
- Base `https://api.upstage.ai/v1`. Auth `Authorization: Bearer <key>`. Key: https://console.upstage.ai/api-keys.
- Cheapest key check: `GET /v1/models` (a bad key gives `{"error":{"message","type","param","code":"invalid_api_key"}}`, verified; that a good key lists Document AI access is NC).
- Parse: `POST /document-digitization`, **multipart**: `model=document-parse`, `document=@page.png`, `ocr=force`, `output_formats=["text","html","markdown"]` (default only html), `coordinates=true`, `words=true`, `mode=standard|enhanced|auto`. No base64 JSON.
  - Paths: `content.{text,html,markdown}`; `elements[]{id, category, sub_category, page (1-based), content{text,html,markdown}, coordinates[4]{x,y}}`, x/y 0-1 relative (multiply by image size). Tables = `category:"table"`, HTML. Usage `usage.pages`. No confidence documented in Parse schema. Response field names for `words=true`: **NC**.
- OCR (use this for words): same URL, `model=ocr`, `document=@page.png` -> `text`-level fields `pages[]{id, text, width, height (pixels), confidence, words[]{id, text, confidence 0-1, boundingBox.vertices[]{x,y}}}`, `confidence`, `numBilledPages`, `metadata.pages[]`. Pixel coordinates, 4 vertices starting top-left clockwise (from the docs example). Document-level `text` field presence NC (use `pages[].text`). No lines or tables.
- Async parse: `POST /document-digitization/async` -> `request_id` -> `GET /document-digitization/requests/{request_id}`, `status` = `submitted|started|completed|failed`.
- Errors `{error{message,type,param,code}}`; 401 `invalid_api_key`, 403 `api_key_is_not_allowed` (no credit and no card).
- Limits: sync 100 MB, 100 pages, 200,000,000 pixels/page; sync timeout 5 min (OCR 3 min). (Error-code page also says 50 MB for Document AI: conflict, use 50 MB to be safe.)
- Price per 1,000 pages: Parse standard $10 ($5 from 2026-11-16 to 2027-02-16), enhanced $30. OCR price NC. Free API credit: NC (Playground is free but its inputs may be used for model improvement).
- Data: sync API stores neither input nor result; async results 30 days; API input not used for training.

---
## Mathpix v3/text

- Sources: https://docs.mathpix.com/reference/{post-v3-text,limits-and-quotas,error-handling,authentication}, `/concepts/data-retention`, https://mathpix.com/pricing/api (2027-01-02).
- Base `https://api.mathpix.com`. Headers `app_id`, `app_key`. Key: https://console.mathpix.com.
- Cheapest key check: `GET /v3/ocr-results?per_page=1` (needs only `app_key`; a bad key gives 401 `{"error":"Invalid credentials","error_info":{"id":"http_unauthorized",...}}`, verified).
- `POST /v3/text`, JSON (or multipart `file` + `options_json`):
```
{"src":"data:image/png;base64,...","formats":["text","data"],"data_options":{"include_tsv":true},
 "include_line_data":true,"include_word_data":true,"metadata":{"improve_mathpix":false}}
```
- Synchronous. Paths: `text` (Mathpix Markdown), `html`, `data[]`, `image_width`, `image_height`, `confidence`, `confidence_rate` (0-1); `line_data[]{id,type,subtype,text,cnt,confidence,confidence_rate,is_printed,is_handwritten,conversion_output}`; `word_data[]{type,text,latex,cnt,confidence,confidence_rate}`. `include_word_data` cannot be combined with `enable_document_layout`.
- `cnt` = `[[x,y],...]` pixels, [TL,TR,BR,BL] clockwise for axis-aligned boxes.
- Tables: markdown inside `text`; TSV / HTML via `data_options.include_tsv` / `include_table_html` (no cell array).
- Errors: **most return HTTP 200** with `error` and `error_info{id,message}`; check the body. 401 `http_unauthorized`; 429 `http_max_requests`.
- Usage: none in the response.
- Limits: 2 MB base64 image, 5 MB JSON body, 10 MB via URL. Pixel limit NC.
- Price: $2 per 1,000 images ($1.50 above 1M); images with more than 12 rows of text may be billed at the PDF page rate ($5 per 1,000). $19.99 one-time setup fee and a card required; $29 test credit.
- Data: `improve_mathpix` **defaults true** (image kept up to 90 days); send `false`, then the request body is not persisted.

---

## Nanonets OCR FullText

- Sources: the spec embedded in https://app.nanonets.com/documentation (`/OCR/FullText`, unversioned), https://nanonets.com/pricing (2027-01-02).
- Base `https://app.nanonets.com/api/v2`. Auth HTTP Basic: API key as username, empty password. Key: https://app.nanonets.com (API Keys page).
- Cheapest key check: NC. `GET /api/v2/Auth` with a bad key answered 403 `Forbidden` (verified), so it likely serves as a check; its success response is not documented here.
- `POST /OCR/FullText`, **multipart**: `file` (PNG, JPEG, PDF). The samples also show a `urls` field. No base64.
- Synchronous. Paths: `result[].filename`, `result[].page_data[]{page (0-based), raw_text, words[]{text,xmin,ymin,xmax,ymax}}`. Box units (pixels assumed) NC. No lines, confidence, tables.
- Errors: 400 "File missing" or "Incorrect image"; body shape NC. Usage: none documented. Limits: NC.
- Price: pricing page is block-based ($0.30 per "complex AI" run); how FullText is billed NC. Free: $50 credit, no card.
- Data retention and training: NC. **Weak contract: this endpoint is not on the current product pages; verify with a real key before shipping.**

---
## Veryfi

- Sources: https://docs.veryfi.com/api/receipts-invoices/process-a-document.md, SDK https://github.com/veryfi/veryfi-python (`client_base.py`, `errors.py`), https://www.veryfi.com/pricing/ (2027-01-02). A document-extraction product (receipts, invoices), not general OCR.
- Base `https://api.veryfi.com/api/v8/partner`. Auth: header `Client-Id: <client id>` plus `Authorization: apikey <username>:<api_key>`; newer client-scoped keys (`vrfk_...`, v8 only) use `Authorization: Bearer <key>`. Keys: Veryfi portal (app.veryfi.com, Settings -> Keys; exact menu NC).
- Cheapest key check: `GET /documents?page_size=1` (bad/missing key: 401 `{"status":"fail","message":"Not Authorized"}`, verified).
- `POST /documents`, JSON: `{"file_name":"page.png","file_data":"<base64 or data URI>","bounding_boxes":true,"confidence_details":true}` (multipart `file` also works). Send an `Idempotency-Key` header.
- Synchronous, 201. Requests over 120 s get 504 yet are still billed.
- Paths: `ocr_text` (whole text), `meta.ocr_score`, `line_items[]{description,quantity,total,...}`. With the flags, extracted **fields** carry `bounding_box` `[page,x1,y1,x2,y2]` (relative), `bounding_region` `[x1,y1..x4,y4]`, `score`, `ocr_score`. No per-line or per-word boxes, no generic tables.
- Errors `{"status":"fail","error"|"message": "..."}`.
- Limits: 20 MB (min 250 bytes), 15 pages, 60 req/s. Pixel limit NC.
- Price: per document, not per page (a document is up to 15 pages); receipts from $0.08; Starter $500/month minimum. Free: up to 100 documents/month ($0; pricing page also mentions a 14-day trial without card).
- Data retention and training: NC.

---
## Azure AI Content Understanding (prebuilt-read / prebuilt-layout)

- Sources: official spec https://github.com/Azure/azure-rest-api-specs/blob/main/specification/ai/data-plane/ContentUnderstanding/stable/2025-11-01/ContentUnderstanding.json; https://learn.microsoft.com/en-us/azure/ai-services/content-understanding/{document/elements,service-limits,concepts/prebuilt-analyzers,pricing-explainer}; https://learn.microsoft.com/en-us/azure/foundry/responsible-ai/content-understanding/data-privacy (2027-01-02).
- Base `{endpoint}/contentunderstanding` (endpoint = the Microsoft Foundry resource, e.g. `https://{resource}.services.ai.azure.com`; host form NC from the spec, take the endpoint from the portal). Auth `Ocp-Apim-Subscription-Key: <key>` or Entra bearer (scope `https://cognitiveservices.azure.com/.default`). Key: Azure portal -> resource -> Keys and Endpoint.
- Cheapest key check: `GET /analyzers?api-version=2025-11-01` (no page charge).
- `prebuilt-read` and `prebuilt-layout` need **no** LLM or embedding deployment.
- `POST /analyzers/prebuilt-layout:analyze?api-version=2025-11-01&stringEncoding=codePoint` JSON `{"inputs":[{"data":"<base64>"}]}` (or `{"url":...}`). `codePoint` value for stringEncoding: NC, check the enum before sending. Raw-bytes alternative: `:analyzeBinary` with the file as the body. Returns 202 + `Operation-Location`.
- Poll `GET /analyzerResults/{operationId}?api-version=2025-11-01`: `status` = `NotStarted|Running|Succeeded|Failed|Canceled`; `result`, `error{code,message,...}`, `usage`. `DELETE` the same URL to remove data.
- Paths (`result.contents[0]`): `markdown` (whole text; field is on the base content type), `unit`, `pages[]{pageNumber,width,height,angle,lines[]{content,source,span},words[]{content,source,span,confidence}}`, `paragraphs[]`, `tables[]{rowCount,columnCount,cells[]{rowIndex,columnIndex,rowSpan,columnSpan,content,source}}`.
- Boxes are a **string** `source`: `D(page,x1,y1,x2,y2,x3,y3,x4,y4)` clockwise from the top-left of the text, page 1-based (axis-aligned form `D(page,left,top,width,height)`). Units = `unit` (pixels for images, inches for PDF). Confidence 0-1 on words.
- Usage `usage.documentPagesMinimal|Basic|Standard`.
- Limits: async 200 MB / 2,000 pages; sync 10 MB / 5 pages; images 50x50 to 10,000x10,000 px. S0: 1,000 pages/min, 900 POST/min, 3,000 GET/min. Errors: Azure `{error{code,message,target,details,innererror}}`.
- Price per 1,000 pages, East US (retail price API): Read (Basic) $1.00, Layout (Standard) $5.00; sync $1.50 / $7.50; digital files $0.01. Free tier: NC (none found for this service).
- Data: inputs and results kept up to 24 h; training use NC on that page (Foundry Tools terms apply).

---
## Google Document AI (Enterprise Document OCR), process call

- Sources: https://docs.cloud.google.com/document-ai/docs/reference/rest/v1/projects.locations.processors/process, `/reference/rest/v1/Document`, `/document-ai/limits`, `/docs/access-control/iam-roles`, https://cloud.google.com/document-ai/pricing (2027-01-02).
- Base `https://{location}-documentai.googleapis.com/v1` (`us`, `eu`, ...; host must match the processor's location). Auth `Authorization: Bearer <OAuth token>`, scope `https://www.googleapis.com/auth/cloud-platform` (service-account JWT grant). Credentials: service-account JSON + project, location, processor ID. Key: https://console.cloud.google.com/iam-admin/serviceaccounts; processor: https://console.cloud.google.com/ai/document-ai.
- Cheapest key check: `GET /projects/{p}/locations/{l}/processors/{id}` (free; needs `documentai.processors.get`, which `roles/documentai.viewer` has and `roles/documentai.apiUser` does **not**). With apiUser only, send a 1-page process call.
- `POST /projects/{p}/locations/{l}/processors/{id}:process` JSON:
```
{"rawDocument":{"content":"<base64>","mimeType":"image/png"}}
```
- Synchronous. Paths (`document.`): `text`; `pages[]{pageNumber, dimension{width,height,unit}, blocks[], paragraphs[], lines[], tokens[], tables[]}`. Each has `layout{textAnchor{textSegments[]{startIndex,endIndex}}, confidence (0-1), boundingPoly{vertices[]{x,y} | normalizedVertices[]{x,y}}, orientation}`. Text of an element = slices of `document.text`; `startIndex`/`endIndex` are strings and `startIndex` is absent when 0; zero coordinates are omitted. Words = `tokens`. Tables `pages[].tables[]{headerRows[].cells[]{layout,rowSpan,colSpan}, bodyRows[].cells[]}`; column index is positional.
- Box units: `vertices` = page units (pixels for images); `normalizedVertices` = 0-1; origin top-left.
- Errors: `{"error":{"code","message","status","details"}}`. Usage: none in the response.
- Limits: 40 MB online, 40 megapixels per page (images), 15 pages online for OCR.
- Price per 1,000 pages: first 1,000 free, then $1.50 ($0.60 above 5M). New Google Cloud accounts: $300 trial credit. Billing (card) required.
- Data: online requests processed in memory; not used for training ([data usage](https://docs.cloud.google.com/document-ai/docs/data-usage)).

---
## Amazon Bedrock Converse (image input)

- Sources: https://docs.aws.amazon.com/bedrock/latest/APIReference/{API_runtime_Converse,API_runtime_ImageBlock,API_ListFoundationModels}.html, `/bedrock/latest/userguide/api-keys-use.html`, botocore `service-2.json` for `bedrock-runtime` and `bedrock` (develop, 2027-01-02).
- Runtime `https://bedrock-runtime.{region}.amazonaws.com`; control plane `https://bedrock.{region}.amazonaws.com`. Auth: SigV4 with **service name `bedrock`** for both (endpoint prefix differs), or `Authorization: Bearer <Bedrock API key>`. Key: AWS console -> Amazon Bedrock -> API keys.
- Cheapest key check (free): `GET https://bedrock.{region}.amazonaws.com/foundation-models?byOutputModality=TEXT` -> `modelSummaries[]{modelId,modelName,providerName,inputModalities,inferenceTypesSupported,modelLifecycle.status}` (needs `bedrock:ListFoundationModels`; filter `inputModalities` contains `IMAGE`). Whether every API key may list: NC. Many models need an inference-profile ID (`us.`/`global.` prefix) that this call does not return.
- `POST /model/{modelId}/converse` (URL-encode `:` in the ID), needs `bedrock:InvokeModel`:
```
{"messages":[{"role":"user","content":[
  {"image":{"format":"png","source":{"bytes":"<base64>"}}},{"text":"Transcribe all text."}]}],
 "inferenceConfig":{"maxTokens":8192}}
```
  `format`: `png|jpeg|gif|webp`.
- Paths: text `output.message.content[].text` (skip non-text blocks), `stopReason`, `usage{inputTokens,outputTokens,totalTokens}`. Errors `{"message":...}` with HTTP status + `x-amzn-ErrorType`. No positions, confidence or table structure.
- Limits (API reference): up to 20 images, 3.75 MB and 8,000 px per side each.
- Price: per token, per model; no per-page price (NC). Free: none (new-account AWS credits NC).
- Data: prompts not used for training or shared with model providers; retention depends on account/project settings and the model's policy.

---

## Vertex AI Gemini generateContent (service account)

- Sources: https://docs.cloud.google.com/vertex-ai/generative-ai/docs/model-reference/inference, `/multimodal/image-understanding`, https://cloud.google.com/vertex-ai/generative-ai/pricing (2027-01-02; the product is now labelled "Gemini platform / Agent Platform").
- Base `https://aiplatform.googleapis.com/v1/projects/{project}/locations/global` (regional: `https://{loc}-aiplatform.googleapis.com/v1/projects/{project}/locations/{loc}`). Auth `Authorization: Bearer <token>` from the service-account JWT grant, scope `https://www.googleapis.com/auth/cloud-platform`; the account needs `roles/aiplatform.user`. Key: https://console.cloud.google.com/iam-admin/serviceaccounts.
- Cheapest key check: the token exchange proves the key; to prove Vertex rights send a tiny `:countTokens` on the model (free; DN).
- `POST /publishers/google/models/gemini-3.8-flash:generateContent`:
```
{"contents":[{"role":"user","parts":[{"inlineData":{"mimeType":"image/png","data":"<base64>"}},{"text":"Transcribe all text."}]}],
 "generationConfig":{"maxOutputTokens":8192}}
```
- Paths: `candidates[0].content.parts[].text`, `candidates[0].finishReason`, `usageMetadata{promptTokenCount,candidatesTokenCount,totalTokenCount}`, `modelVersion`. Errors `{"error":{"code","message","status"}}`. Newer models may return `finishReason:"CONTINUATION"` with `continuationToken` (Gemini 4). No confidence; boxes only if prompted.
- Limits: inline part 256 MB per the model table for current Gemini models (some image models 7-20 MB); 3,000 images per prompt. Stay under 20 MB (DN).
- Price per 1M tokens, global: gemini-3.8-flash $1.50 in / $7.50 out from 2027-01-01 (introductory $0.75/$3.75 ended). No per-page price.
- Free: express mode, up to 90 days without billing for eligible new `@gmail.com` users (API-key based, not service accounts). Paid data is not used for training without permission.

---
## xAI (Grok)

- Sources: https://docs.grok.com/developers/{model-capabilities/images/understanding,rest-api-reference/inference/responses,rest-api-reference/inference/models,models,faq/security}.md (2027-01-02; the docs now call the company SpaceXSI).
- Base `https://api.grok.com/v1` (what the docs show; `https://api.x.ai/v1` also still answers 401 without a key). Auth `Authorization: Bearer <key>`. Key: xAI console (https://console.x.ai; URL NC under the new branding).
- Cheapest key check (free): `GET /v1/models`; `GET /v1/language-models` adds `input_modalities`.
- `POST /v1/responses` JSON:
```
{"model":"grok-4.7","store":false,"input":[{"role":"user","content":[
  {"type":"input_image","image_url":"data:image/png;base64,...","detail":"high"},
  {"type":"input_text","text":"Transcribe all text."}]}]}
```
- Paths: `output[]` items of type `message` -> `content[]` `type:"output_text"` -> `text`; `status` = `completed|in_progress|incomplete`; `usage{input_tokens,output_tokens}`. No positions/confidence. Errors: `{"code","error"}` (seen on 401); 400/401/429.
- Limits: 25 MiB per image; JPEG, PNG, WebP, ICO; at least 8 px per side and 512 pixels total.
- Price per 1M tokens: grok-4.7 $2 in / $6 out (<200k); grok-4.3 $1.25 / $2.50. Free allowance: NC.
- Data: stored 30 days for abuse auditing, no training without permission; ZDR per team (disables stored-response features).

---

## Cohere Parse (preferred over Command A Vision for OCR)

- Sources: https://docs.cohere.com/v2/docs/{parse-quickstart,parse,rate-limits,parse-best-practices}.md, `/v2/reference/parse.md` (2027-01-02). Model `parse-v5.1` (reference examples still show `parse-v5.0`).
- Base `https://api.cohere.com`. Auth `Authorization: Bearer <key>`. Key: https://dashboard.cohere.com/api-keys.
- Cheapest key check (free): `GET /v1/models?page_size=1`.
- `POST /v2/parse` JSON (images only, one page per call):
```
{"model":"parse-v5.1","document":{"type":"image_url","image_url":"data:image/png;base64,..."},"output_format":"markdown"}
```
  `output_format`: `markdown` or `blocks`.
- Synchronous. markdown mode: `pages[]{type,index,markdown{content, images[]{id,description,category,bounding_box{top_left_x,top_left_y,bottom_right_x,bottom_right_y}, bounding_box_normalized{...}}}}`. blocks mode: `pages[].blocks[]` with `type` `text` (`text.content`) or `table` (`table.html`, `table.description`, `table.bounding_box`). Usage `meta.billed_units.pages`.
- Positions only for tables and images; no lines, words or confidence. Errors `{"message":...}` (HTTP status).
- Limits: image byte/pixel maximum NC. Rate: 500 req/min (trial and production).
- Price: $1 per 1,000 pages. Free: trial key, no card stated (card NC); trial keys are documented as limited to 1,000 API calls a month and are for evaluation, not production.
- Data: see research-hosted-vlms.md section 9 (30-day logs, training opt-out).
- Command A Vision alternative: `POST /v2/chat`, text at `message.content[].text`, usage `usage.tokens`.

---
# Free plans that can read an image (checked 2027-01-02)

Summary:

| Service | Free? | Card | Pages used for training |
|---|---|---|---|
| NVIDIA API Catalog (NIM) | Yes, trial; not for production | No | **Yes** (trial terms 3.3) |
| Cloudflare Workers AI | Yes, 10,000 neurons/day | No card stated (NC) | No |
| Gemini API free tier | Yes | No (NC on page read) | **Yes** |
| Groq free plan | Yes, tight limits | NC | NC (not retained by default) |
| OpenRouter `:free` models | Yes, 50 req/day (1,000 after buying $10) | No for 50/day | Depends on the provider |
| GitHub Models | **Retired 2026-07-30** | - | - |
| SambaNova | **No**: payment method and purchased credits required | Yes | - |
| Cerebras | **No** real free plan: $5 trial credit, 30 days, needs a payment method | Yes | - |

Document services with free allowances (sections above): LlamaParse 10,000 credits/month, Google Document AI 1,000 pages/month (billing required), Unstructured $150 once (no card), Reducto $150, Datalab $5-20 once, LandingAI 1,000 credits (90 days), Veryfi 100 docs/month, Nanonets $50, Cohere trial key; OCR.space (25,000/month, see earlier research).

## NVIDIA API Catalog

- Sources: https://build.nvidia.com/llms.txt, https://build.nvidia.com/nvidia/nemotron-3.5-parse (API reference `/qc69jvmznzxy/nemotron-3.5-parse/apireference.md`, updated 2026-12-19), [API Trial Terms](https://assets.ngc.nvidia.com/products/api-catalog/legal/NVIDIA%20API%20Trial%20Terms%20of%20Service.pdf).
- Auth `Authorization: Bearer <nvapi key>`. Key: https://build.nvidia.com/settings. Chat base `https://integrate.api.nvidia.com/v1`.
- Key check: `GET /v1/models` answers **without** a key (verified 200), so it does not prove the key. Use a tiny chat completion.
- **Best OCR option: Nemotron 3.5 Parse.** `POST https://ai.api.nvidia.com/v1/retrieval/nvidia/nemotron-3.5-parse/parse`, **multipart**: `document` (one PNG/JPEG page), optional `options` (JSON part: `{"decoding":{"max_output_tokens":9000}}`). Request <= 100 MiB.
  - Response `{content, finish_reason: stop|length, usage{output_tokens}}`. `content` is one string: blocks like `<x_0.0684><y_0.0375>text<x_0.5312><y_0.0844><class_Section-header>`, i.e. x0,y0, text, x1,y1, class; coordinates 0-1; tables as LaTeX `tabular`. Needs a parser in code; no confidence.
  - Errors `{object,message,type,detail}`; 400, 404, 413.
- Alternative VLMs via OpenAI chat format with `image_url` data URI: `nvidia/nemotron-3-nano-omni-30b-a3b-reasoning`, `nvidia/nemotron-3.5-super-vl-120b-a12b`, `google/gemma-3-12b-it` (listed by `/v1/models`).
- `nvidia/nemoretriever-ocr` (word-level OCR) has its own API reference; contract NC.
- Free limits (rpm, credits): NC. Terms: internal testing/evaluation only, not production; do not send personal or confidential data; content is used to improve NVIDIA models.

## Cloudflare Workers AI

- Sources: https://developers.cloudflare.com/workers-ai/{platform/pricing,platform/data-usage,platform/limits,get-started/rest-api,configuration/open-ai-compatibility,models}.
- Base `https://api.cloudflare.com/client/v4/accounts/{account_id}/ai`. Auth `Authorization: Bearer <API token>` (dashboard -> Workers AI -> "Create a Workers AI API Token"; also copy the Account ID).
- Key check: `GET https://api.cloudflare.com/client/v4/user/tokens/verify` (free; proves the token, not Workers AI permission).
- Request: OpenAI-compatible `POST /v1/chat/completions`, or native `POST /run/{model}` (native answers are wrapped `{success,result,errors,messages}`).
- Vision models: `@cf/google/gemma-4-26b-a4b-it` (cheapest), `@cf/qwen/qwen3.8-27b`, `@cf/mistralai/mistral-small-3.1-24b-instruct`, `@cf/moondream/moondream3.1-9B-A2B` (inputs `task:"query"`, `image` data URI, `question`; answer in `answer`), `@cf/meta/llama-3.2-11b-vision-instruct` (requires sending `{"prompt":"agree"}` once to accept Meta's licence). The exact image-part shape for the Gemma/Qwen/Mistral pages is NC in their docs text: try the OpenAI `image_url` data-URI part first.
- Free: 10,000 neurons per day. Example: gemma-4 = 9,091 neurons per 1M input and 27,273 per 1M output tokens, so on the order of hundreds of pages a day (DN).
- Data: zero retention for inference, no training.

## Gemini API, Groq, OpenRouter (contracts in research-hosted-vlms.md)

- Gemini free tier: `gemini-3.8-flash` is free of charge for input and output; content **is used to improve Google products**; EEA/UK/Swiss users must use paid. Key https://aistudio.google.com/api-keys. Rate limits NC.
- Groq free plan: `qwen/qwen3.8-27b` (vision) 10 RPM, 100 requests/day, 8K tokens/min, 200K tokens/day. Request with image URL max 20 MB. Key https://console.groq.com/keys.
- OpenRouter free vision models today (public `/api/v1/models`): `google/gemma-4-31b-it:free`, `google/gemma-4-26b-a4b-it:free`, `nvidia/nemotron-3.5-super-vl:free`, `nvidia/nemotron-3-nano-omni-30b-a3b-reasoning:free`, `particle-ai/particle-1:free`. 20 RPM; 50/day (1,000/day once $10 bought). Key https://openrouter.ai/keys.

## Checked, no free plan

- GitHub Models: "fully retired" on 2026-07-30 ([docs](https://docs.github.com/en/github-models)). Do not add it.
- SambaNova: `https://docs.sambanova.ai/docs/en/models/rate-limits.md`; HTTP 402 `PAYMENT_METHOD_REQUIRED` without card and credits. (Vision: `gemma-4-31B-it`, OpenAI format, if the user already pays.)
- Cerebras: https://inference-docs.cerebras.ai/console/account-billing ; vision `qwen-3.8-27b`, `inkling-2-small`, max 2 images and 10 MiB per request.

---

# Biggest open items

- Response field names: Upstage Parse `words=true`; Unstructured coordinate object; Reducto cell citations and sync error envelope; LandingAI table-cell indexes; Datalab word-box units/confidence scale and failed status.
- Nanonets: FullText is only in the old embedded spec; billing, limits, retention unknown.
- Training/retention unknown: Mindee, Reducto, LlamaParse, LandingAI (without ZDR), Nanonets, Veryfi.
- Image byte/pixel limits unknown: Datalab, Mindee, LlamaParse, Mathpix pixels, Cohere Parse, Nanonets.
- Nothing here was tested with a real key.
