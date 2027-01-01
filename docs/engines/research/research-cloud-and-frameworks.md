# Cloud OCR services and document frameworks: research findings

Date of research: 2027-01-01. Read-only web research. Nothing installed, no accounts created, no AWS/Google/Azure account called (public docs, the anonymous Azure retail price API, PyPI, GitHub and Hugging Face public APIs only).

Reading rules:
- `NOT CONFIRMED` = not verified from an official source in this research.
- `DESIGN NOTE` = my inference about our product, not a vendor statement.
- Most pages were read through a summarising fetch tool. Field names below come from those official pages, but **copy request/response bodies from the linked page (or record a live response) before writing parsers**.
- Prices are US list prices, before tax; region can change them.

---

## 0. Cross-cutting security points (read first)

1. **Confused deputy (DESIGN NOTE).** AWS solves it with a per-customer external ID that *we* generate ([AWS](https://docs.aws.amazon.com/IAM/latest/UserGuide/id_roles_common-scenarios_third-party.html)). The Google (impersonation / federation) and Azure (multitenant app) equivalents have no built-in external ID: if all customers trust one platform identity, tenant B can type tenant A's service-account email / tenant ID and use it. Need a per-tenant platform identity, or proof of ownership, before storing the binding.
2. **Customer-supplied URLs and credential JSON are SSRF vectors.** Azure endpoint, self-hosted base URLs, Google credential JSON. Google requires validating externally sourced credentials: accept only `type: service_account`, or check `token_url`, `service_account_impersonation_url`, `credential_source.*` ([Google](https://docs.cloud.google.com/docs/authentication/external/externally-sourced-credentials)). DESIGN NOTE: allowlist Azure hosts, and check the returned `Operation-Location` host before sending the key to it.
3. Keep provider credentials out of LiteLLM request-body routing parameters: several LiteLLM advisories are exactly that (section 2.12).

---

# HALF 1: Cloud OCR services

## 1.1 Google Cloud Vision

- Docs: https://docs.cloud.google.com/vision/docs/ocr
- **Customer access**, best to worst: (a) Workload Identity Federation (customer trusts our AWS role or OIDC issuer; no secret stored) ([WIF](https://docs.cloud.google.com/iam/docs/workload-identity-federation-with-other-clouds)); (b) service-account impersonation (`roles/iam.serviceAccountTokenCreator` for our identity on their SA) ([auth](https://docs.cloud.google.com/vision/docs/authentication)); (c) uploaded SA key JSON (Google: avoid whenever possible) ([best practices](https://docs.cloud.google.com/iam/docs/best-practices-service-accounts)). API keys: the Vision auth page does not mention them; the PDF page says they are not supported for `asyncBatchAnnotate`. Whether `images:annotate` accepts an API key: NOT CONFIRMED.
- **Onboarding blocker:** organisations created on/after 2024-05-03 have `iam.managed.disableServiceAccountKeyCreation` and domain-restricted sharing (`iam.allowedPolicyMemberDomains`) enforced by default ([secure-by-default](https://docs.cloud.google.com/resource-manager/docs/secure-by-default-organizations)). Many customers cannot create a key, and cannot grant an outside SA without changing the policy.
- **Minimum permissions:** API enabled + billing on their project. Inline image calls: no specific Vision IAM role documented (NOT CONFIRMED). GCS input: `roles/storage.objectViewer`. Using `x-goog-user-project`: `roles/serviceusage.serviceUsageConsumer` ([auth](https://docs.cloud.google.com/vision/docs/authentication)).
- **Cheapest validation:** token exchange proves identity (free). An official free "can I call Vision" probe: NOT CONFIRMED. A one-image call falls in the first 1,000 free units/month.
- **Request** ([ocr](https://docs.cloud.google.com/vision/docs/ocr)):
```
POST https://vision.googleapis.com/v1/images:annotate
Authorization: Bearer <token>
x-goog-user-project: <project>
{"requests":[{"image":{"content":"<base64>"},"features":[{"type":"DOCUMENT_TEXT_DETECTION"}]}]}
```
Regional: `https://{us|eu}-vision.googleapis.com/v1/projects/{p}/locations/{us|eu}/images:annotate`. PDF/TIFF: `files:annotate` (sync, 5 pages) and `POST /v1/files:asyncBatchAnnotate` with `inputConfig.gcsSource.uri` + `mimeType`, `outputConfig.gcsDestination.uri` + `batchSize`; returns an operation name; results land in GCS ([pdf](https://docs.cloud.google.com/vision/docs/pdf)).
- **Response** ([reference](https://docs.cloud.google.com/vision/docs/reference/rest/v1/AnnotateImageResponse)): `responses[].textAnnotations[]{description, locale, boundingPoly.vertices[]}` (first item = whole text) and `responses[].fullTextAnnotation{text, pages[]{width,height,confidence,blocks[]{blockType,boundingBox,paragraphs[]{words[]{symbols[]{text,confidence}}}}}}`; `responses[].error` can be set alongside partial results.
  - Boxes: image = pixel `vertices`; PDF/TIFF = `normalizedVertices` 0-1. **Zero coordinates are omitted** from JSON (`{}` = origin). Order TL, TR, BR, BL relative to text orientation.
  - Confidence 0-1.
- **Limits** ([quotas](https://docs.cloud.google.com/vision/quotas), [files](https://docs.cloud.google.com/vision/docs/supported-files)): image 20 MB; JSON request 10 MB; PDF 1 GB; 16 images per sync request; 5 pages per sync file request; 2,000 images/pages per async request; 1,800 requests/min/project; images over 75 MP are downscaled for OCR. Formats JPEG, PNG8/24, GIF, BMP, WEBP, RAW, ICO, PDF, TIFF.
- **Languages/handwriting** ([languages](https://docs.cloud.google.com/vision/docs/languages)): 61 hint codes; handwriting Latin, Japanese, Korean supported; Bengali, Cyrillic, Devanagari, Greek, Chinese, Vietnamese experimental.
- **Tables/forms:** none (use Document AI).
- **Price** ([pricing](https://cloud.google.com/vision/pricing)): per feature per page: 0-1,000 free; 1,001-5M $1.50/1,000; above $0.60/1,000.
- **Retention/training** ([data usage](https://docs.cloud.google.com/vision/docs/data-usage)): sync processed in memory; async stored briefly (failsafe TTL a few hours); metadata logged; content not used for training.
- **Errors:** `{"error":{"code":429,"message":...,"status":"RESOURCE_EXHAUSTED","details":[...]}}` ([AIP-193](https://google.aip.dev/193)). Vision-specific code list and retry guidance: NOT CONFIRMED.
- **Retirement:** none found (NOT CONFIRMED that none exists).

## 1.2 Google Document AI (Enterprise Document OCR, Layout Parser, Form Parser, custom)

- Docs: https://docs.cloud.google.com/document-ai/docs/enterprise-document-ocr
- **Access:** same ranking as 1.1. Customer must create a processor and give us project, location, processor ID.
- **Minimum role** ([roles](https://docs.cloud.google.com/document-ai/docs/access-control/iam-roles)): `roles/documentai.apiUser` = exactly `documentai.processors.processOnline`, `processors.processBatch`, `operations.getLegacy`. It does **not** include reading the processor.
- **Cheapest validation:** DESIGN NOTE: `GET .../processors/{id}` is free but needs a viewer role in addition to apiUser (exact role NOT CONFIRMED). With apiUser only, the probe is a 1-page process call (OCR: free within 1,000/month).
- **Request** ([process](https://docs.cloud.google.com/document-ai/docs/reference/rest/v1/projects.locations.processors/process)):
```
POST https://{location}-documentai.googleapis.com/v1/projects/{p}/locations/{location}/processors/{id}:process
scope https://www.googleapis.com/auth/cloud-platform
{"rawDocument":{"content":"<base64>","mimeType":"application/pdf"}}
```
Also `inlineDocument` / `gcsDocument`, `fieldMask`, `processOptions`, `imagelessMode`. (`{location}-` host prefix is from the client-library samples; docs show the global host in the reference.)
Batch: `POST .../{name}:batchProcess` with `inputDocuments`, `documentOutputConfig`; returns an Operation; output JSON in GCS ([batchProcess](https://docs.cloud.google.com/document-ai/docs/reference/rest/v1/projects.locations.processors/batchProcess)).
- **Response** ([Document](https://docs.cloud.google.com/document-ai/docs/reference/rest/v1/Document)): `{document:{text, pages[]{pageNumber, dimension{width,height,unit}, blocks[], paragraphs[], lines[], tokens[]{layout, detectedBreak}, tables[]{headerRows[].cells[]{layout,rowSpan,colSpan}, bodyRows[]}, formFields[]{fieldName, fieldValue, valueType}}, documentLayout{blocks[]{blockId,pageSpan,textBlock{text,type,blocks},tableBlock}}}}`. `layout = {textAnchor{textSegments[]{startIndex,endIndex}}, confidence 0-1, boundingPoly{vertices (pixels) | normalizedVertices (0-1)}, orientation}`. `startIndex/endIndex` are int64 sent as strings. Layout Parser returns `documentLayout` (a different tree from `pages`), so it needs its own parser.
- **Limits** ([limits](https://docs.cloud.google.com/document-ai/limits), [quotas](https://docs.cloud.google.com/document-ai/quotas)): online file 40 MB; batch 1 GB, 5,000 files; 40 MP per image. Pages online/imageless/batch: OCR 15/30/500; Form 15/30/100; Layout 15/30/500; Custom extractor 15/30/200. 120 online requests/min per processor type (us/eu), 6 single-region; 5 concurrent batches.
- **Formats:** PDF, GIF, TIFF, JPEG, PNG, BMP, WebP (DOCX private preview).
- **Regions** ([regions](https://docs.cloud.google.com/document-ai/docs/regions)): `us`, `eu`, plus limited single regions; Layout Parser v1.0 in us/eu, newer versions global / europe-west4 / us-central1.
- **Languages/handwriting:** auto-detect with BCP-47 hints; handwriting detected by default. Full language list NOT CONFIRMED.
- **Price** ([pricing](https://cloud.google.com/document-ai/pricing)): OCR $1.50/1,000 (first 1,000 free; $0.60 above 5M); Form Parser $30 ($20 above 1M); Custom Extractor $30/$20; Layout Parser $10. Failed 4xx/5xx not billed.
- **Retention/training** ([data usage](https://docs.cloud.google.com/document-ai/docs/data-usage)): online in memory; batch deleted after processing, failsafe 1 day; not used for training.
- **Errors:** Google error model as 1.1; processor-specific codes NOT CONFIRMED.
- **Deprecations** ([deprecation](https://docs.cloud.google.com/document-ai/docs/deprecation)): HITL removed 2024-01-16; OCR v1.0/v1.1 2025-04-30; many pretrained parsers (W-9, 1099, passport, splitters) 2026-06-30; foundation-model v1.4 2026-03-31. Release notes also say legacy processors end 2026-06-30 (from search summary). No 2027 dates listed. Current OCR versions v2.0, v2.1 (v2.1.1 release candidate). Never hardcode a processor version.

## 1.3 Azure Document Intelligence (prebuilt-read, prebuilt-layout)

- Docs: https://learn.microsoft.com/en-us/azure/ai-services/document-intelligence/service-limits?view=doc-intel-4.0.0 , [read](https://learn.microsoft.com/en-us/azure/ai-services/document-intelligence/prebuilt/read?view=doc-intel-4.0.0), [layout](https://learn.microsoft.com/en-us/azure/ai-services/document-intelligence/prebuilt/layout?view=doc-intel-4.0.0)
- **Access:** Entra ID service principal with role **Cognitive Services User** scoped to that one resource (preferred: certificate over client secret ([Entra](https://learn.microsoft.com/en-us/entra/identity-platform/howto-create-service-principal-portal))), or resource key (`Ocp-Apim-Subscription-Key`, simplest, full access to the resource). Entra auth needs a single-service resource. Cross-tenant flow (our multitenant app + admin consent + customer assigns the Azure RBAC role): consent/service-principal creation is documented; the end-to-end role-assignment flow for this case NOT CONFIRMED. Role is broad (reported able to list keys: NOT CONFIRMED for this service).
- **Validation:** `GET {endpoint}/documentintelligence/info?api-version=2024-11-30` returns resource details, no page charge (path from the [official OpenAPI spec](https://github.com/Azure/azure-rest-api-specs/blob/main/specification/ai/data-plane/DocumentIntelligence/stable/2024-11-30/DocumentIntelligence.json); response example for v3.1 [here](https://learn.microsoft.com/en-us/rest/api/aiservices/miscellaneous/get-resource-info?view=rest-aiservices-v4.0%20(2024-11-30)&tabs=HTTP)). Does not prove the page quota is available.
- **Request** ([analyze](https://learn.microsoft.com/en-us/rest/api/aiservices/document-models/analyze-document?view=rest-aiservices-v4.0%20(2024-11-30)&tabs=HTTP)):
```
POST {endpoint}/documentintelligence/documentModels/prebuilt-read:analyze?api-version=2024-11-30
Ocp-Apim-Subscription-Key: <key>   (or Bearer, scope https://cognitiveservices.azure.com/.default)
{"base64Source":"..."}   (or {"urlSource":"..."})
-> 202, headers Operation-Location, Retry-After
```
Query options: `pages`, `locale`, `features` (ocrHighResolution, languages, barcodes, formulas, keyValuePairs, styleFont, queryFields), `outputContentFormat=text|markdown`, `output=pdf|figures`, `stringIndexType` (**use `unicodeCodePoint` from Python**; default offsets are grapheme-based).
- **Response** ([get result](https://learn.microsoft.com/en-us/rest/api/aiservices/document-models/get-analyze-result?view=rest-aiservices-v4.0%20(2024-11-30)&tabs=HTTP)): `GET .../documentModels/{model}/analyzeResults/{resultId}` -> `{status, createdDateTime, lastUpdatedDateTime, analyzeResult{apiVersion, modelId, stringIndexType, contentFormat, content, pages[]{pageNumber, angle, width, height, unit, words[]{content, polygon, confidence, span{offset,length}}, lines[]{content, polygon, spans}, selectionMarks[]{state}}, paragraphs[], tables[]{rowCount,columnCount,cells[]{kind,rowIndex,columnIndex,rowSpan,columnSpan,content,boundingRegions[]{pageNumber,polygon}}}, styles[]{isHandwritten,confidence,spans}}}`. Delete: `DELETE .../analyzeResults/{resultId}`. Searchable PDF: `GET .../analyzeResults/{resultId}/pdf` (prebuilt-read, no extra cost).
  - Polygons are flat point arrays in `unit` = `pixel` (images) or `inch` (PDF). 8-number ordering (x1,y1..x4,y4 clockwise from top-left): NOT CONFIRMED from a fetched page. Confidence 0-1. DOCX/XLSX/PPTX/HTML return no polygons or page size.
- **Limits:** S0: 500 MB, 2,000 pages, 15 TPS analyze, 50 TPS get (raisable). F0: 4 MB, **only first 2 pages**, 1 TPS. Images 50x50 to 10,000x10,000 px; min text 12 px at 1024x768; no password-protected PDFs. Formats PDF, JPEG, PNG, BMP, TIFF, HEIF; DOCX/XLSX/PPTX/HTML for read+layout. Poll no faster than every 2 s.
- **Regions:** data processed in the resource's region. Region list NOT CONFIRMED.
- **Languages:** see https://learn.microsoft.com/en-us/azure/ai-services/document-intelligence/language-support/ocr (count NOT CONFIRMED). Handwriting supported.
- **Price** ([retail price API](https://prices.azure.com/api/retail/prices?$filter=armRegionName%20eq%20'eastus'%20and%20contains(productName,'Document%20Intelligence')), eastus): Read $1.50/1,000 ($0.60 after 1M); Layout and prebuilt $10; custom extraction $30; add-ons $6; query fields $10. F0 monthly page allowance NOT CONFIRMED.
- **Retention/training** ([privacy](https://learn.microsoft.com/en-us/azure/ai-foundry/responsible-ai/document-intelligence/data-privacy-security)): input and results stored up to 24 h in the same region (shared logically isolated storage), then auto-deleted; not used for other purposes; delete API available.
- **Errors:** 429 when over TPS (use backoff / Retry-After). Body `{error{code,message,target,details[],innererror{code,message}}}`.
- **Retirements:** v4.0 `2024-11-30` and v3.1 GA; v3.0 (2022-08-31) end of support 2029-03-30; v2.1 REST 2027-09-15 (migration guide, via search summary); v2.0 API and v2.1 containers 2026-08-31 (secondary sources: NOT CONFIRMED).

## 1.4 Azure AI Vision Read (Image Analysis / Read 3.2) : EXCLUDE

- **Retires 2028-09-25; calls fail after that**, covering Image Analysis v3.2 and v4.0, cloud and containers ([migration](https://learn.microsoft.com/en-us/azure/ai-services/computer-vision/migration-options)). Microsoft asked customers to have a migration plan by 2026-09-25 and points OCR users to Document Intelligence. Read 3.2 gets no further updates ([call-read-api](https://learn.microsoft.com/en-us/azure/ai-services/computer-vision/how-to/call-read-api)).
- If ever needed: `POST https://{endpoint}/vision/v3.2/read/analyze` (binary or `{"url":..}`) -> `Operation-Location` -> `GET .../read/analyzeResults/{id}` -> `analyzeResult.readResults[]{page,angle,width,height,unit,lines[]{boundingBox[8],text,words[]{boundingBox[8],text,confidence}}}`. Price NOT CONFIRMED.

## 1.5 Azure Content Understanding

- Docs: https://learn.microsoft.com/en-us/azure/ai-services/content-understanding/pricing-explainer . GA API `2025-11-01` (`2026-06-01-preview` also exists).
- Analyzers `prebuilt-read` (Basic meter) and `prebuilt-layout` (Standard meter) need no LLM. Field extraction needs **the customer's own Foundry model deployment** and bills tokens there plus contextualization.
- **Price** ([retail API](https://prices.azure.com/api/retail/prices?$filter=armRegionName%20eq%20'eastus'%20and%20contains(productName,'Content%20Understanding'))), eastus per 1,000 pages: minimal (digital files) $0.01; Basic $1.00 ($1.50 sync); Standard $5.00 ($7.50 sync). Cheaper than Document Intelligence read/layout.
- Request/response shape, auth roles, validation call, limits, languages, retention: **NOT CONFIRMED** (not fetched). Response reports a `usage` object (`documentPagesBasic`, `documentPagesStandard`, `contextualizationTokens`).
- Recommendation: phase 2.

## 1.6 Amazon Textract

- Docs: https://docs.aws.amazon.com/textract/latest/dg/what-is.html . Now "Textract Core" plus "Textract Insights" (generative, async, us-east-1/us-west-2 only; API shapes and price NOT CONFIRMED).
- **Access:** cross-account IAM role + external ID. We generate a random external ID per customer AWS account; customer trust policy: `"Principal":{"AWS":"<our account>"},"Condition":{"StringEquals":{"sts:ExternalId":"<id>"}}`. AWS advises testing that the assume **fails without** the external ID before storing the ARN; it is not a secret ([third-party access](https://docs.aws.amazon.com/IAM/latest/UserGuide/id_roles_common-scenarios_third-party.html)). Do not accept IAM user access keys. Needs our own AWS identity to call `sts:AssumeRole`. Role chaining caps sessions at 1 h: NOT CONFIRMED here.
- **Minimum permissions:** `textract:DetectDocumentText`, `textract:AnalyzeDocument`; async adds `textract:StartDocumentTextDetection`, `GetDocumentTextDetection`, `StartDocumentAnalysis`, `GetDocumentAnalysis` ([action list](https://aws.amazon.com/blogs/industries/fsi-service-spotlight-featuring-amazon-textract/)), plus S3 read on one bucket/prefix for async.
- **Validation:** AssumeRole, then `sts:GetCallerIdentity` (no permissions required, [STS](https://docs.aws.amazon.com/STS/latest/APIReference/API_GetCallerIdentity.html)). Proves the role, not Textract rights; those need a real (billed) call or IAM policy simulation.
- **Request** ([DetectDocumentText](https://docs.aws.amazon.com/textract/latest/APIReference/API_DetectDocumentText.html), [AnalyzeDocument](https://docs.aws.amazon.com/textract/latest/APIReference/API_AnalyzeDocument.html)):
```
{"Document":{"Bytes": <blob> | "S3Object":{"Bucket","Name","Version"}},
 "FeatureTypes":["TABLES","FORMS","QUERIES","SIGNATURES","LAYOUT"],   // AnalyzeDocument, required
 "QueriesConfig":{"Queries":[{"Text","Alias","Pages"}]}}
```
`HumanLoopConfig` is dead for new customers (A2I maintenance mode July 2026).
- **Async** ([Start](https://docs.aws.amazon.com/textract/latest/APIReference/API_StartDocumentTextDetection.html), [Get](https://docs.aws.amazon.com/textract/latest/APIReference/API_GetDocumentTextDetection.html)): S3 input only. `{"DocumentLocation":{"S3Object":{...}},"ClientRequestToken","JobTag","KMSKeyId","NotificationChannel":{...}(optional),"OutputConfig":{...}(optional)}` -> `{"JobId"}` (valid 7 days). Get: `{"JobId","MaxResults"<=1000,"NextToken"}` -> `{JobStatus, Blocks[], DocumentMetadata{Pages}, NextToken, Warnings[]{ErrorCode,Pages}, StatusMessage}`. **Must paginate.** Polling works without SNS.
- **Response** ([Block](https://docs.aws.amazon.com/textract/latest/APIReference/API_Block.html)): `{Blocks[]{BlockType, Id, Text, TextType, Confidence, Page, Geometry{BoundingBox{Left,Top,Width,Height}, Polygon[]{X,Y}, RotationAngle}, Relationships[]{Type,Ids[]}, RowIndex, ColumnIndex, RowSpan, ColumnSpan, SelectionStatus, EntityTypes[]}, DocumentMetadata{Pages}, DetectDocumentTextModelVersion | AnalyzeDocumentModelVersion}`. Flat graph; rebuild tables/forms through `Relationships`. Boxes are **ratios 0-1** of page, origin top-left ([BoundingBox](https://docs.aws.amazon.com/textract/latest/APIReference/API_BoundingBox.html), [Point](https://docs.aws.amazon.com/textract/latest/APIReference/API_Point.html)). **Confidence 0-100.**
- **Limits** ([quotas](https://docs.aws.amazon.com/textract/latest/dg/limits-document.html), [endpoints](https://docs.aws.amazon.com/general/latest/gr/textract.html)): JPEG, PNG, PDF, TIFF; sync 10 MB and **1 page**; async 500 MB, 3,000 pages (images 10 MB); max 10,000 px side; PDF max 40 in / 9000 pt; no XFA, no passwords; 15 queries/page sync, 30 async. TPS varies hugely by region (DetectDocumentText 25 in us-east-1, 5 eu-west-1, 1 in many others; AnalyzeDocument 10 / 5 / 1). Concurrent async jobs 600 (us-east-1/us-west-2) else 100. Regions: us-east-1/2, us-west-1/2, ap-south-1, ap-northeast-1/2, ap-southeast-1/2, ca-central-1, eu-central-1/2, eu-west-1/2/3, eu-south-2, two GovCloud.
- **Languages/handwriting:** "more than 40 languages", varies by feature (the character list and older docs imply Latin-script only: NOT CONFIRMED). Handwriting **English only**. Min text 15 px.
- **Price** ([pricing](https://aws.amazon.com/textract/pricing/), us-west-2, per 1,000 pages, first 1M / after): Detect $1.50/$0.60; Tables $15/$10; Forms $50/$40; Queries $15; Tables+Forms+Queries $70/$55; Signatures $3.50/$1.40; Layout free with Tables (standalone Layout price NOT CONFIRMED); AnalyzeExpense $10/$8. Free tier (new customers, 3 months): 1,000 detect, 100 analyze pages/month.
- **Retention/training:** **AWS may store and use inputs to improve and train** unless the customer sets an AWS Organizations AI services opt-out policy ([FAQ](https://aws.amazon.com/textract/faqs/), [opt-out](https://docs.aws.amazon.com/organizations/latest/userguide/orgs_manage_policies_ai-opt-out.html)); content may be stored outside the region. Async results kept 7 days in a Textract bucket unless `OutputConfig` is set. Show this in our UI.
- **Errors:** HTTP 400 `AccessDeniedException`, `BadDocumentException`, `DocumentTooLargeException`, `InvalidParameterException`, `InvalidS3ObjectException`, `UnsupportedDocumentException`, `ProvisionedThroughputExceededException` (throttle, **400**), `LimitExceededException` (async concurrency), `IdempotentParameterMismatchException`, `InvalidKMSKeyException`; 500 `ThrottlingException`, `InternalServerError`.
- **Retirement:** none found (NOT CONFIRMED).

## 1.7 ABBYY Vantage

- https://docs.abbyy.com/vantage/developer/api-introduction
- OAuth 2.0 bearer (client credentials among flows); regional hosts `vantage-us|eu|au.abbyy.com`; tenant must be obtained from ABBYY. Start: `POST https://vantage-us.abbyy.com/api/publicapi/v1/transactions/launch?skillId=<id>` multipart `Files`, `Model`; 2 GB max body ([ref](https://docs.abbyy.com/api-reference/transactions/starts-processing-of-the-files-in-new-transaction)); poll every 5-10 s; JSON/XML results.
- Token URL, status/download paths, response JSON, coordinates, confidence, languages, price, free tier, retention, errors, Cloud OCR SDK end-of-life: **NOT CONFIRMED**. No public price.
- Recommendation: later, on customer demand.

## 1.8 OCR.space

- https://ocr.space/ocrapi
- API key in `apikey` header. `POST https://api.ocr.space/parse/image` with one of `url` | `file` | `base64Image` (with `data:<mime>;base64,` prefix), `language`, `OCREngine` (2 default, 3; engine 1 redirected to 2), `isOverlayRequired`, `isTable`, `detectOrientation`, `scale`, `filetype`, `isCreateSearchablePdf`.
- Response: `ParsedResults[]{ParsedText, FileParseExitCode (1 ok; 0, -10, -20, -30, -99), TextOverlay, ErrorMessage, ErrorDetails}`, `OCRExitCode` (1 all, 2 partial, 3 fail, 4 fatal), `IsErroredOnProcessing`, `ErrorMessage`, `ProcessingTimeInMilliseconds`, `SearchablePDFURL`. Word box fields inside `TextOverlay` (names, pixel units): NOT CONFIRMED. Confidence: none documented (NOT CONFIRMED).
- Limits: Free 1 MB, 3 PDF pages, 25,000 req/month, 500/day/IP (**shared server IP: all our free-tier customers share it**); PRO $30/mo 5 MB, 3 pages, 300k; PRO PDF $60/mo 100 MB+, 999+ pages. Engine 3 separate smaller quota. Engine 2: 33 languages; engine 3: 200+, handwriting, tables as Markdown, checkboxes.
- Retention: says documents not stored; searchable-PDF link lives 1 h. Training, throttle HTTP code: NOT CONFIRMED. Validation: no documented free call (NOT CONFIRMED).

## 1.9 Mathpix

- https://docs.mathpix.com/reference/post-v3-text
- Headers `app_id`, `app_key`. `POST https://api.mathpix.com/v3/text` with `src` (URL or base64) or multipart + `options_json`; `formats` [text,data,html,latex_styled]; `metadata.improve_mathpix`. PDFs: async `POST /v3/pdf` (response shape NOT CONFIRMED).
- Response: `request_id, text, confidence (0-1 probability estimate), confidence_rate, line_data[]{cnt:[[x,y]..] pixels, clockwise TL..BL}, word_data, is_printed, is_handwritten, image_width, image_height, version, error, error_info`.
- Limits ([limits](https://docs.mathpix.com/reference/limits-and-quotas)): 2 MB base64 image, 10 MB via URL, 5 MB JSON body, PDF 1 GB; 429 `http_max_requests` on quota; per-minute limits per key and IP, by plan.
- Price ([pricing](https://mathpix.com/pricing/api)): image $0.002 ($2/1,000); PDF $5/1,000 pages ($3.50 after 1M); $19.99 non-refundable setup fee; $29 test credit. Images with >12 text rows may bill at page rate.
- Retention ([retention](https://docs.mathpix.com/concepts/data-retention)): **`improve_mathpix` defaults to true** (images up to 90 days, used for quality). Set `false` always. PDFs: source up to 30 days, text up to 90 days; call DELETE. Languages list, validation call: NOT CONFIRMED.

## 1.10 Adobe PDF Extract

- https://developer.adobe.com/document-services/docs/overview/pdf-extract-api/gettingstarted/
- `client_id` + `client_secret` from customer's Developer Console: `POST https://pdf-services.adobe.io/token` (form) -> `POST /assets {mediaType}` -> PUT to `uploadUri` -> `POST /operation/extractpdf {assetID, elementsToExtract:["text","tables"], renditionsToExtract, getCharBounds, tableOutputFormat}` -> 201 `location` -> poll `.../status` (`in progress|done|failed`) -> GET `downloadUri` (ZIP with `structuredData.json`). Token call is the free validation (DESIGN NOTE).
- Output ([how-to](https://developer.adobe.com/document-services/docs/overview/pdf-extract-api/howtos/extract-api/)): `elements[]{Path, Text, Bounds[left,bottom,right,top], Font, TextSize, Attributes, FilePaths}`, `pages[]` (number, width, height, rotation). **PDF points at 72 DPI, origin bottom-left.** No confidence documented.
- Limits ([limits](https://developer.adobe.com/document-services/docs/overview/limits/)): 100 MB; 400 pages (150 scanned); 25 RPM free, 100 enterprise. PDF input only.
- Price: 1 transaction per 5 pages; 500 free transactions/month; paid price NOT CONFIRMED (sales quote).
- Retention ([security](https://developer.adobe.com/document-services/docs/overview/security)): 24 h default, DELETE available; AWS US-East and EMEA. Training, languages, error codes: NOT CONFIRMED.

## 1.11 Mindee (API v2)

- https://docs.mindee.com/integrations/api-reference , spec https://api-v2.mindee.net/openapi.json (fetched)
- Header `Authorization: <API key>`. `POST https://api-v2.mindee.net/v2/products/ocr/enqueue` multipart (`file` | `url` HTTPS | `file_base64`, `filename`, `alias`, plus model id: exact parameter name NOT CONFIRMED) -> 202 `{job{id,model_id,status,...}}` -> `GET /v2/jobs/{job_id}` -> `GET /v2/products/ocr/results/{inference_id}` -> `{inference{id, job, model, file{name,page_count,mime_type}, result{pages[]{content, words[]{content, polygon[[x,y]...]}}}}}`. Polygon coordinates relative 0-1, clockwise. **No word confidence in the OCR schema.** Errors `{status, code ("422-001"), title, detail, errors[]}`; 422, 429.
- Validation: `GET /v2/search/models` (DESIGN NOTE).
- Price ([pricing](https://www.mindee.com/pricing)): Starter 44/month, Pro 116/month (currency NOT CONFIRMED); 1 page = 1 credit (1.5 with confidence); about 0.044 per credit; 14-day trial. Limits, languages, retention: NOT CONFIRMED.

## 1.12 Veryfi

- https://docs.veryfi.com/api/receipts-invoices/process-a-document/
- `POST https://api.veryfi.com/api/v8/partner/documents` (host and auth header names NOT CONFIRMED); `file`|`file_data`|`file_url`, `bounding_boxes`, `confidence_details`, `async`, `Idempotency-Key`. Returns 201 document with `id, line_items, tax_lines, meta, warnings, img_url` (15-min). 20 MB, 15 pages, 60 req/s. **A 504 after 120 s can still be processed and billed**: always send Idempotency-Key. Response box/confidence format NOT CONFIRMED.
- Price ([pricing](https://www.veryfi.com/pricing/)): free 100 docs/month; Starter $500/month credit; receipts $0.08, invoices $0.16, checks/statements $0.25 per document. Retention NOT CONFIRMED.
- Receipts/invoices product, not general OCR.

## 1.13 Nanonets

- https://app.nanonets.com/documentation (embedded spec, fetched)
- `POST https://app.nanonets.com/api/v2/OCR/FullText` multipart `file`; auth Basic with API key as username. Response `{result[]{filename, page_data[]{page (0-based), raw_text, words[]{text,xmin,ymin,xmax,ymax}}}}` (pixels presumably: NOT CONFIRMED). No confidence in the sample.
- Price ([pricing](https://nanonets.com/pricing)): $50 starter credit; $0.30 per "complex AI" block run; how FullText is billed NOT CONFIRMED. Limits, languages, retention, errors: NOT CONFIRMED.

## 1.14 Mistral OCR

- https://docs.mistral.ai/api/endpoint/ocr
- Bearer API key. `POST https://api.mistral.ai/v1/ocr` `{model, document:{file_id | document_url | image_url}, pages (0-based), include_blocks (default true), confidence_scores_granularity: word|page|block (off by default), table_format: markdown|html, extract_header, extract_footer, include_image_base64, image_limit, image_min_size, bbox_annotation_format, document_annotation_format}` -> `{pages[]{index, markdown, blocks[]{type, coordinates, confidence_scores?}, images[], tables[], dimensions{dpi,width,height}, header, footer, hyperlinks, confidence_scores}, model, document_annotation, usage_info{pages_processed, doc_size_bytes}}`. Exact block coordinate field names/units: NOT CONFIRMED.
- Price: $4/1,000 pages, $2 batch for OCR 4.1: **third-party only, NOT CONFIRMED**. Limits, retention, training, errors: NOT CONFIRMED.

## 1.15 Upstage Document Parse

- https://console.upstage.ai/api/parse/document-parsing
- Bearer. `POST https://api.upstage.ai/v1/document-digitization` multipart `document`, `model=document-parse`, `ocr=force`. Response `{api, model, content{html,markdown,text}, elements[]{id,category,page,content{},coordinates[4]{x,y}}, usage{pages}}`; coordinates 0-1 (normalisation inferred: NOT CONFIRMED); no confidence in sample; only `html` filled by default.
- 100 pages sync, 2,000 async ([overview](https://console.upstage.ai/docs/capabilities/document-parse)). Price ([pricing](https://www.upstage.ai/pricing)): $10/1,000 standard, $30 enhanced (temporary $5 standard 2026-11-16 to 2027-02-16). Retention, languages, errors: NOT CONFIRMED.

---

# HALF 2: Document frameworks

PyPI versions/dates from pypi.org/pypi/<name>/json; repo status from api.github.com; model sizes/formats/licences from huggingface.co/api/models/<repo>?blobs=true (size = all files in the repo, some ship several formats). All checked 2027-01-01.

"Remote code" below: none of the Hugging Face repos listed is tagged `custom_code` except where stated.

Dependency conflicts seen in published metadata (use **one venv/container per engine**):

| Package | Pins |
|---|---|
| marker-pdf 2.2.1 | openai<3, pillow<14, surya-ocr 0.24.x |
| haystack-ai 3.6.0 | openai>=3.26 -> **cannot coexist with marker** |
| mineru 4.5.8 | Python 3.11-3.14, pillow>=13, pydantic>=2.12.5, transformers>=5.25.1 (torch extra), vllm 0.35 |
| surya | transformers<5.18 (tokenizer bug on 5.18+) |
| olmocr[gpu] 0.4.27 | transformers==4.57.3, vllm==0.11.2, torch>=2.7 |
| paddlex 3.8.0 | numpy<2.4, opencv-contrib==4.10.0.84; vllm extra: vllm==0.19.0, torch==2.10.0, transformers<5 |
| unstructured | torch>=2.10, transformers>=5.2 (huggingface extra) |
| docling-ibm-models 4.0.6 | transformers<6, torch>=2.2.2 |

## 2.1 Docling : INCLUDE (first choice)
- https://github.com/docling-project/docling . Code MIT. 2.159.2 (2026-12-23), active.
- Weights: layout-heron apache-2.0 (172 MB safetensors); docling-models/TableFormer cdla-permissive-2.0 + apache-2.0 (358 MB); TableFormerV2 apache-2.0 (210 MB); CodeFormulaV2 cdla-permissive-2.0 (640 MB); DocumentFigureClassifier v2.5 MIT (34 MB, onnx+safetensors); granite-docling-258M apache-2.0 (530 MB). Paid hosted use allowed. Optional OCR engine weights carry their own terms.
- OCR engines ([install](https://github.com/docling-project/docling/blob/main/docs/getting_started/installation.md)): EasyOCR, Tesseract (CLI/tesserocr), RapidOCR, OcrMac, Nemotron OCR (Linux, Py 3.12, CUDA), OnnxTR plugin.
- Code:
```python
from docling.document_converter import DocumentConverter
result = DocumentConverter().convert(source)
result.document.export_to_markdown()
```
- Output: `DoclingDocument` (Markdown/JSON export). CPU: yes (speed NOT CONFIRMED).
- **Download/offline** ([advanced](https://docling-project.github.io/docling/usage/advanced_options/)): `docling-tools models download` (default `~/.cache/docling/models`; programmatic `download_models(output_dir=...)`), then `DOCLING_ARTIFACTS_PATH` or `PdfPipelineOptions(artifacts_path=...)`. Remote services are off unless `enable_remote_services=True`.
- Defaults downloaded ([model_downloader.py](https://github.com/docling-project/docling/blob/main/docling/utils/model_downloader.py)): layout, tableformer, form-field classifier, picture classifier, code/formula, RapidOCR. Total size is not published; the HF repos above sum to roughly 1.2 GB plus variants (NOT CONFIRMED).
- Sources: Hugging Face; RapidOCR files from ModelScope at tag v3.10.0, ONNX ([list](https://github.com/RapidAI/RapidOCR/blob/main/python/rapidocr/default_models.yaml)); EasyOCR from GitHub releases as zipped `.pth` = **pickle** ([config](https://github.com/JaidedAI/EasyOCR/blob/master/easyocr/config.py)).
- Pinning: model specs have a `revision` field; **layout defaults to `main`** ([specs](https://github.com/docling-project/docling/blob/main/docling/datamodel/layout_model_specs.py)), form-field classifier is pinned. Override to a commit SHA.

## 2.2 Marker / Surya : EXCLUDE from hosted offering (licence)
- https://github.com/datalab-to/marker , https://github.com/datalab-to/surya . Code Apache-2.0 (no longer GPL). marker-pdf 2.2.1, surya-ocr 0.24.1, active.
- **Weights: modified OpenRAIL-M** ([MODEL_LICENSE](https://github.com/datalab-to/surya/blob/master/MODEL_LICENSE)): no use for any purpose if your organisation made >$5M revenue or raised >$5M, **or provides a product that competes with Datalab's** (a hosted OCR API does). Hosting as SaaS counts as distribution. Includes the CPU ONNX model `indra-ocr` (same licence). Commercial licence needed: https://www.datalab.to/pricing . Whether "user enables and downloads it" changes this: NOT CONFIRMED; get legal advice.
- Modes: `fast` (CPU, Indra ONNX ~29 MB used; repo 129 MB), `balanced`, `vllm` (Surya 2.5 VLM, safetensors 1.4 GB or GGUF), `no_ocr`. Optional `--use_llm` (Gemini, Claude, OpenAI-compatible, Azure, Vertex, OpenRouter, Ollama). Output Markdown/JSON/HTML/chunks.
- Download/offline: HF cache ([settings](https://github.com/datalab-to/surya/blob/master/surya/settings.py)); repos `datalab-to/surya-ocr-2.5[-gguf]`; set `SURYA_MODEL_CHECKPOINT` / `SURYA_GGUF_LOCAL_MODEL_PATH`; HF_HOME for folder (standard HF behaviour). No revision passed in the llama.cpp download = **unpinned**. Remote code: not tagged. **The vLLM backend starts a Docker/Podman container itself** (needs the container socket: do not allow in our worker; use `SURYA_INFERENCE_URL`).
- Hosted Datalab API is a paid-service alternative (price NOT CONFIRMED; $5-10 signup credit, https://docs.datalab.to/).

## 2.3 MinerU : CONDITIONAL
- https://github.com/opendatalab/MinerU . 4.5.8 (2026-12-30), very active.
- Code: **MinerU Open Source License** (Apache-2.0 + conditions): commercial licence needed above 100M MAU or US$20M monthly revenue; **an online service must show visibly that MinerU is used** ([LICENSE](https://github.com/opendatalab/MinerU/blob/master/LICENSE.md)).
- Models ([registry](https://github.com/opendatalab/MinerU/blob/master/mineru/model/registry.py)): `opendatalab/MinerU-4.5_models_onnx` 433 MB ONNX or `_torch` 412 MB safetensors+ONNX (apache-2.0); standard tier adds `opendatalab/MinerU2.5-Pro-2605-1.2B` 2.3 GB safetensors (apache-2.0) or **`jinzhenj/MinerU2.5-Pro-2605-1.2B-GGUF`** 1.24 GB (a third-party personal HF account with **no licence tag**). Older `MinerU2.5-2509-1.2B` is **AGPL-3.0**; `PDF-Extract-Kit-1.0` (older bundle, 15 GB) includes `.pth/.pt` pickles and custom `.py`, no licence tag. Use only the 4.5 repos.
- Code:
```python
from mineru import parse
r = parse("document.pdf", tier="standard"); r.markdown(); r.to_json()
```
- CPU: yes (ONNX + llama.cpp). OCR is built in (PaddleOCR-derived ONNX/torch); no pluggable engines (NOT CONFIRMED). Can use a remote OpenAI-compatible VLM.
- **Offline** ([model_source](https://github.com/opendatalab/MinerU/blob/master/docs/en/usage/model_source.md)): `mineru-kit models download --tier standard --source huggingface` then `models verify` (SHA-256); folder `model.base_dir` (default `~/.mineru/models`); `MINERU_MODEL_SOURCE=local` never downloads. Sources huggingface or modelscope; `auto` may switch.
- Pinning: the downloader resolves the repo's current revision at download time ([download.py](https://github.com/opendatalab/MinerU/blob/master/mineru/model/download.py)); a user setting to pin: NOT CONFIRMED. Remote code: not tagged for 4.5 repos.
- Also has LLM-aided post-processing (default base_url is Alibaba DashScope; off by default) and an official cloud service (price NOT CONFIRMED).

## 2.4 Unstructured : OSS INCLUDE (optional), API INCLUDE as paid
- https://github.com/Unstructured-IO/unstructured . Apache-2.0. 0.27.40 (2026-12-20), active. Python 3.11-3.14.
- OCR: Tesseract (needs system tesseract, poppler, libmagic, LibreOffice), PaddleOCR extra (`unstructured-paddleocr==2.10.0`).
- `from unstructured.partition.auto import partition; elements = partition(filename=...)` (from memory of the library: NOT CONFIRMED here). Output elements `{type, element_id, text, metadata{page_number, languages, filetype, parent_id, coordinates{points (pixels, top-left, counter-clockwise), system{name, orientation, layout width/height}}}}` ([elements](https://docs.unstructured.io/api-reference/partition/document-elements)). No confidence shown. CPU: yes for fast/hi_res.
- Models for hi_res: `unstructuredio/yolo_x_layout` (ONNX used; repo 509 MB also has `.pt`; **no licence tag**: NOT CONFIRMED commercial use), `microsoft/table-transformer-structure-recognition` MIT (231 MB safetensors+bin) ([yolox.py](https://github.com/Unstructured-IO/unstructured-inference/blob/main/unstructured_inference/models/yolox.py), [tables.py](https://github.com/Unstructured-IO/unstructured-inference/blob/main/unstructured_inference/models/tables.py)). Downloaded via `hf_hub_download` with no revision = **unpinned**. Folder/offline: standard HF cache; official Unstructured offline procedure NOT CONFIRMED. Remote code: not tagged.
- **Telemetry on by default**; set `DO_NOT_TRACK=true` or `SCARF_NO_ANALYTICS=true` ([README](https://github.com/Unstructured-IO/unstructured#readme)).
- API: `POST https://api.unstructuredapp.io/general/v0/general` (or account URL), header `unstructured-api-key`, multipart `files`, `strategy`. **Docs label this Partition Endpoint "legacy"** and steer to Pipelines/jobs ([overview](https://docs.unstructured.io/api-reference/partition/overview)); jobs API shape NOT CONFIRMED.
- Price ([pricing](https://unstructured.io/pricing)): $0.01/page balanced, $0.015 best; $150 one-time credit; zero retention only Business deployments.

## 2.5 LlamaParse / LlamaCloud (paid) : INCLUDE
- https://developers.llamaindex.ai/llamaparse/parse/guides/api-reference/ . SDK `llama-cloud` 2.21.0 MIT (2026-12-07). `llama-cloud-services` last release 2026-02 (do not use).
- Bearer key. `POST /api/v2/parse` (`file_id`|`source_url`) or `POST /api/v2/parse/upload` (multipart + `configuration` with tier, version) ; `GET /api/v2/parse/{job_id}?expand=markdown,text,items,metadata,usage`. Create returns `id,status` at top level; GET nests under `job`. Base URL `https://api.cloud.llamaindex.ai` and EU host: NOT CONFIRMED.
- Output ([format](https://developers.llamaindex.ai/llamaparse/parse/guides/response-format/)): `items.pages[].items[]{type, md, value, bbox[]{x,y,w,h,r?,confidence?}}`, boxes in **page points, top-left origin**, with `page_width/height`; `metadata.pages[].confidence` 0-1 nullable.
- Price ([pricing](https://developers.llamaindex.ai/llamaparse/general/pricing/)): credits/page Fast 1, Cost-effective 3, Agentic 10, Agentic Plus 25; $1.25 per 1,000 credits PAYG => **$1.25 / $3.75 / $12.50 / $31.25 per 1,000 pages**. Files cached 48 h (can be disabled per org). Limits, training: NOT CONFIRMED. Validation: `GET /api/v2/parse` list (DESIGN NOTE).
- No local models.

## 2.6 Reducto (paid) : INCLUDE
- https://docs.reducto.ai/api-reference/parse . SDK `reductoai` 0.28.0 Apache-2.0.
- Bearer. `POST https://platform.reducto.ai/parse {"input": url | reducto://id (from /upload) | jobid://, settings{model r-1|r-1-mini, page_range, return_citations, timeout}, retrieval{chunk_mode..}, formatting, enhance, async}` -> `{job_id, duration, usage{page count, credits, breakdown; exact key names NOT CONFIRMED}, result{chunks[]{content, embed, blocks[]{type, content, bbox{left,top,width,height,page,original_page}, confidence "high"|"low", granular_confidence{parse_confidence 0-1}}}} | result{url,result_id}}`. **bbox normalised 0-1** ([format](https://docs.reducto.ai/parsing/response-format)). Handle the URL form for large results.
- Price ([pricing](https://reducto.ai/pricing)): r-1 mini $1/1,000, r-1 $10; Extract $20; $150 free usage. Zero retention only Growth/Enterprise; default retention, training, limits, errors: NOT CONFIRMED.

## 2.7 Chunkr : EXCLUDE self-host; cloud NOT CONFIRMED
- https://github.com/lumina-ai-inc/chunkr . **AGPL-3.0 or commercial**. Last push 2026-09-09; `chunkr-ai` SDK 0.3.7 from 2025-08 (MIT). Open-source build uses weaker "community" models than the cloud; needs Docker Compose (GPU optional); LLMs via OpenAI-compatible endpoint. OCR engine names, model sizes/formats, pinning, offline: NOT CONFIRMED. Cloud API price and shapes: NOT CONFIRMED.

## 2.8 Extend (paid) : OPTIONAL
- https://docs.extend.ai/parsing/response-format . SDK `extend-ai` 1.22.0 MIT.
- Bearer + `x-extend-api-version: 2026-02-09`. `POST https://api.extend.ai/parse` is for testing; production `POST /parse_runs` + poll/webhook ([overview](https://docs.extend.ai/parsing/overview)). Output `output.chunks[]{content, blocks[]{type, content, details, polygon[]{x,y}, boundingBox{left,top,right,bottom}, metadata{page{width,height}, minOcrConfidence, avgOcrConfidence}}}`; top-left origin; `output.metadata.pages` has rotation and dpi (example 72); confidence 0-1, nullable.
- Price ([pricing](https://www.extend.ai/pricing)): 10,000 free credits, then $0.01/credit; parse $2 (Light) / $10 (Performance) per 1,000 pages. Limits, retention terms, errors: NOT CONFIRMED.

## 2.9 olmOCR : OPTIONAL (GPU or remote only)
- https://github.com/allenai/olmocr . Code Apache-2.0; weights apache-2.0. olmocr 0.4.27 (2026-03-12), **no push since 2026-03**.
- `allenai/olmOCR-2-7B-1025-FP8` 10 GB safetensors (full precision 16.6 GB). Needs NVIDIA >=12 GB VRAM, 30 GB disk; **no CPU**. Or `--server <OpenAI-compatible URL> --api_key ... --model ...` with light install (DeepInfra, Cirrascale, Parasail about $0.07-0.10 in / $0.15-0.20 out per 1M tokens).
- Code: `olmocr ./workspace --markdown --pdfs *.pdf`. Output Markdown + workspace results; no boxes/confidence (NOT CONFIRMED).
- Download ([pipeline.py](https://github.com/allenai/olmocr/blob/main/olmocr/pipeline.py)): `snapshot_download` (no revision = unpinned); or `--model /absolute/dir` for offline. Docker image with model about 30 GB. Repo contains one `.py`; not tagged custom_code. Separate env required.

## 2.10 PaddleOCR PP-StructureV3 / PaddleOCR-VL : INCLUDE
- https://github.com/PaddlePaddle/PaddleOCR . Apache-2.0 code and model tags. paddleocr 3.8.0 (2026-12-03), paddlepaddle 3.3.1, active. PP-OCRv6 and PaddleOCR-VL up to 1.8 announced in README.
- CPU yes (PP-StructureV3, PP-OCR). Engines `paddle`, `paddle_static`, `paddle_dynamic`, `transformers`, `onnxruntime`; **docs: one engine per environment** ([engines](https://www.paddleocr.ai/latest/en/version3.x/inference_deployment/local_inference/inference_engine.html)).
- Code ([docs](https://www.paddleocr.ai/latest/en/version3.x/pipeline_usage/PP-StructureV3.html)):
```python
from paddleocr import PPStructureV3
for res in PPStructureV3().predict("page.png"):
    res.save_to_json(save_path="out"); res.save_to_markdown(save_path="out")
```
- Output: `layout_det_res.boxes[]{label, score, coordinate[x1,y1,x2,y2]}`, `overall_ocr_res{rec_texts, rec_scores (0-1), rec_polys, rec_boxes}` (pixels), tables.
- Models: repos `PaddlePaddle/<name>` on Hugging Face (default), or BOS (`paddle-model-ecology.bj.bcebos.com` tar files), ModelScope ([official_models.py](https://github.com/PaddlePaddle/PaddleX/blob/develop/paddlex/inference/utils/official_models.py)). Format Paddle `.pdiparams` + json (safetensors for VL). Examples: PP-OCRv6 medium det 62 MB / rec 77 MB, DocLayout_plus-L 130 MB, FormulaNet_plus-L 735 MB, Chart2Table 1.4 GB (`.pdparams`, **custom_code**), PaddleOCR-VL-1.6 1.9 GB (**custom_code, ships `.py`** -> needs trust_remote_code on transformers). Total for a default PP-StructureV3 run: NOT CONFIRMED.
- Folder/offline: `PADDLE_PDX_CACHE_HOME` (default `~/.paddlex`), `PADDLE_PDX_MODEL_SOURCE`, `PADDLE_PDX_DISABLE_MODEL_SOURCE_CHECK`, `*_model_dir` arguments ([cache.py](https://github.com/PaddlePaddle/PaddleX/blob/develop/paddlex/utils/cache.py), [flags.py](https://github.com/PaddlePaddle/PaddleX/blob/develop/paddlex/utils/flags.py)). HF download passes **no revision** = unpinned; pin by pre-downloading and using `*_model_dir`.

## 2.11 LangChain / LlamaIndex / Haystack : adapters only, no engine value
- LangChain: langchain-core 1.9.8 MIT. **`langchain-community` is sunset and archived** ([repo](https://github.com/langchain-ai/langchain-community)): do not use its PDF loaders. Use partner packages, e.g. `from langchain_docling.loader import DoclingLoader; DoclingLoader(file_path=...).load()` -> `Document` objects ([loaders](https://docs.langchain.com/oss/python/integrations/document_loaders)).
- LlamaIndex: llama-index-core 0.14.26 MIT. `SimpleDirectoryReader(input_dir=...).load_data()` -> `Document` with metadata file_path, file_name, file_type, file_size, dates ([docs](https://developers.llamaindex.ai/python/framework/module_guides/loading/simpledirectoryreader/)).
- Haystack: haystack-ai 3.6.0 Apache-2.0; converters for Azure DI, Mistral OCR, Docling, Unstructured, Textract, PaddleOCR-VL, MiniCPM-OCR, Kreuzberg, MarkItDown, Tika ([converters](https://docs.haystack.deepset.ai/docs/converters)). Conflicts with marker (openai).
- Model downloads/offline/pinning: depend entirely on the plugged converter; none of the three was checked to download models itself (NOT CONFIRMED).
- DESIGN NOTE: offer as export formats for customers; do not build engines on them.

## 2.12 LiteLLM : INCLUDE as SDK library only, pinned; DO NOT run its proxy
- https://github.com/BerriAI/litellm . MIT (enterprise directory has separate terms: NOT CONFIRMED). 1.116.0 (2026-12-29). Python 3.10-3.15.
- OCR API ([docs](https://docs.litellm.ai/docs/ocr)): `litellm.ocr(model="mistral/mistral-ocr-latest", document={"type":"document_url","document_url":...})`; providers Mistral, Azure AI, Vertex AI, Cohere Parse, Nace; Mistral-style response `{pages[]{index,markdown,dimensions,images}, model, usage_info, object:"ocr"}`. Plain string paths are rejected. VLMs go through `completion()`.
- No model downloads (`huggingface-hub` is a dependency; runtime fetching behaviour NOT CONFIRMED). CPU fine.
- **Security incidents:**
  - **Supply-chain compromise 2026-03-24:** PyPI 1.82.7 and 1.82.8 carried a credential stealer (env vars, SSH and cloud keys), exfiltrating to `models.litellm.cloud`; both now removed from PyPI (verified absent) ([incident](https://docs.litellm.ai/blog/security-update-march-2026)).
  - **CVE-2026-42208** pre-auth SQL injection in proxy key check, 1.81.16 to <1.83.7 ([GHSA-r75f-5x8p-qvmc](https://github.com/BerriAI/litellm/security/advisories/GHSA-r75f-5x8p-qvmc)); reported exploited within 36 h and added to CISA KEV (press).
  - GitHub lists **67 published advisories** ([advisories](https://github.com/BerriAI/litellm/security/advisories)). Critical: GHSA-pr9m-xfj5-j534 (unauth admin takeover, 2026-12-18), GHSA-6g5v-v6mm-qqfv (any key reads proxy credentials), CVE-2026-145672 (unauth file read leaks master key, Enterprise), CVE-2026-114612, CVE-2026-49468, CVE-2026-35030. Many high-severity SSRF / provider-credential exfiltration via request-body parameters (`api_base`, `user_config`, Azure Entra params, Vertex credentials -> file read + command execution CVE-2026-145673).
  - Highest fixed version in the advisories read: 1.114.1. Pin >= that with hashes, watch advisories, never forward user-supplied kwargs into calls.

## 2.13 Instructor : INCLUDE (structured extraction over VLMs)
- https://python.useinstructor.com/concepts/multimodal/ . MIT. 1.18.0 (2026-11-26); openai<4.
```python
client = instructor.from_provider("openai/<model>")
client.create(response_model=Invoice, messages=[{"role":"user","content":["...", PDF.from_url(url)]}])
```
- Output: your Pydantic model. No OCR, no models, no boxes/confidence. PDF support varies by provider.

## 2.14 Others
| Tool | Licence / version | Note |
|---|---|---|
| MarkItDown (microsoft) | MIT, 0.1.10 (2026-12-03) | Light converter for digital docs; OCR options NOT CONFIRMED |
| OCRmyPDF | MPL-2.0, active | Searchable PDF via Tesseract; Ghostscript dependency licence (AGPL) NOT CONFIRMED here, check |
| deepdoctection | Apache-2.0, 1.6.0 (2026-12-19) | Pipeline framework; model licences NOT CONFIRMED |
| Kreuzberg | MIT, 4.10.4 (2026-09-21) | Repo moved; details NOT CONFIRMED |
| PyMuPDF4LLM | **AGPL-3.0** / commercial | Exclude |
| Nougat | code MIT, last release 2023 | Unmaintained; exclude |
| Chandra (datalab) | OpenRAIL | Same restriction family as Surya; exclude |

Downloading/format/pinning details for 2.14 were not researched: NOT CONFIRMED.

---

# 3. Main things NOT CONFIRMED
- Live behaviour of any API (no calls made); all shapes are from docs.
- Cheapest validation for Vision, OCR.space, Mathpix, ABBYY, Veryfi, Nanonets.
- ABBYY (almost everything), Azure Content Understanding request/response, Textract Insights, Mistral price/retention, Chunkr cloud.
- Retention/training for Mistral, Upstage, Mindee, Veryfi, Nanonets, ABBYY.
- Total default download size per framework; measured CPU speed.
- Legal effect of user-initiated downloads on OpenRAIL-M / custom licences (needs a lawyer).
