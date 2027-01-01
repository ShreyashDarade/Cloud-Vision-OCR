# Hosted vision-language model APIs for BYOK OCR

Researched 2027-01-01 from public docs. No accounts created and no authenticated calls made.

**How to read this.** "NC" means NOT CONFIRMED. Most pages were read through a fetch tool that summarizes them, so re-check any exact field name or quoted term against the linked page before coding or relying on it legally. Request/response bodies below are trimmed to the minimal shape from the linked source; values are placeholders. Nothing was live-tested with a real key.

---

## 0. Shared format: OpenAI Chat Completions

Most third-party hosts accept this. One adapter with `base_url`, auth header and per-provider capability flags covers them.

```http
POST {base}/chat/completions
Authorization: Bearer <key>

{"model":"<id>","messages":[{"role":"user","content":[
  {"type":"text","text":"Transcribe this page."},
  {"type":"image_url","image_url":{"url":"data:image/png;base64,..."}}]}]}
```
Response (https://developers.openai.com/api/reference/resources/chat/subresources/completions/methods/create):
```json
{"id":"chatcmpl-...","object":"chat.completion","created":0,"model":"...",
 "choices":[{"index":0,"message":{"role":"assistant","content":"...","refusal":null},"finish_reason":"stop"}],
 "usage":{"prompt_tokens":0,"completion_tokens":0,"total_tokens":0}}
```

| Provider | Base URL | Image-part quirk | Source |
|---|---|---|---|
| OpenAI | `https://api.openai.com/v1` | `image_url:{url}` | above |
| Azure | `https://{res}.openai.azure.com/openai/v1` | `api-key` header or Entra bearer | https://learn.microsoft.com/en-us/azure/foundry/openai/how-to/responses |
| Mistral | `https://api.mistral.ai/v1` | docs show `image_url` as a plain **string** | https://docs.mistral.ai/studio-api/conversations/vision |
| Cohere (v2 chat, **not** OpenAI-shaped response) | `https://api.cohere.com/v2/chat` | same part shape as OpenAI, different response | https://docs.cohere.com/docs/image-inputs |
| Groq | `https://api.groq.com/openai/v1` | same | https://console.groq.com/docs/vision |
| Together | `https://api.together.xyz/v1` | same | https://docs.together.ai/docs/vision-overview |
| Fireworks | `https://api.fireworks.ai/inference/v1` | same | https://docs.fireworks.ai/guides/querying-vision-language-models |
| OpenRouter | `https://openrouter.ai/api/v1` | same; adds `file` part for PDF | https://openrouter.ai/docs/guides/overview/multimodal/pdfs |
| Qwen/DashScope | `https://{WorkspaceId}.{region}.maas.aliyuncs.com/compatible-mode/v1` | extra `min_pixels`/`max_pixels` | https://www.alibabacloud.com/help/en/model-studio/qwen-vl-ocr-api-reference |
| Hugging Face router | `https://router.huggingface.co/v1` | same (OpenAI chat spec) | https://huggingface.co/docs/inference-providers/tasks/chat-completion |
| Ollama Cloud | `https://ollama.com/v1` with API key | compat page documents base64 images only, **no image URLs** | https://docs.ollama.com/api/openai-compatibility |
| xAI | Responses-style (`input_image`) shown; chat-completions compatibility NC from pages read | | https://docs.grok.com/docs/guides/image-understanding |

Not in this family: Anthropic Messages, Gemini, Vertex, Bedrock Converse, Mistral `/v1/ocr`.

---

## 1. OpenAI
- **URL:** `POST https://api.openai.com/v1/responses` (or chat/completions). **Auth:** Bearer API key. No end-user OAuth that gives API access.
- **BYOK terms (important):** Services Agreement 3.3(g) says Customer and End Users will not "buy, sell, or transfer API keys from, to, or with a third party" (https://openai.com/policies/services-agreement/). The key-safety help article says sharing keys is against the Terms (https://help.openai.com/en/articles/5112595-best-practices-for-api-key-safety). No OpenAI page found that permits a hosted third-party app to collect customer keys. **Needs legal review; permission NC.**
- **ChatGPT Plus/Pro:** "Sign in with ChatGPT" plan usage exists, but docs cover open-source and locally hosted apps; paid or remotely hosted apps must submit an interest form (https://developers.openai.com/siwc/token-sharing-open-source). Terms ban pooling/sharing plan usage or tokens (https://openai.com/policies/sign-in-with-chatgpt-terms/, seen via search only). Treat as unavailable to us.
- **Models:** `gpt-6.3-astra` $8/$40, `gpt-6.2-sol` $2/$10, `gpt-6.1-terra` $1/$5, `gpt-6-luna` $0.10/$0.50 per MTok (https://developers.openai.com/api/docs/models).
- **List/validate:** `GET /v1/models` with Bearer. Returns `{object:"list",data:[{id,created,owned_by,shutdown_date}],has_more,first_id,last_id}`. No vision capability flag listed (https://developers.openai.com/api/reference/resources/models/methods/list), so keep our own allowlist.
- **PDF (native):** (https://developers.openai.com/api/docs/guides/file-inputs)
```json
{"model":"gpt-6.2-sol","store":false,"input":[{"role":"user","content":[
 {"type":"input_file","filename":"d.pdf","file_data":"data:application/pdf;base64,...","detail":"high"},
 {"type":"input_text","text":"Transcribe."}]}]}
```
Image: `{"type":"input_image","image_url":"data:image/png;base64,...","detail":"original"}`. The API sends both extracted text **and** page images for PDFs.
- **Response:** `{id,object:"response",status,output:[{type:"message",role:"assistant",content:[{type:"output_text",text}]}]}`; check `status` and refusal parts (https://developers.openai.com/api/docs/guides/structured-outputs).
- **Structured output:** `text.format={type:"json_schema",name,strict:true,schema}`.
- **Limits:** file <50 MB, 50 MB combined; page limit not stated (NC). Images: PNG/JPEG/WEBP/non-animated GIF, 512 MB payload, 1,500 images, 30,000 patches/image (https://developers.openai.com/api/docs/guides/images-vision).
- **Errors:** 400, 401, 403 (region), 404 model_not_found, 429 (rate **or** billing; check `error.code`), 500, 503. Headers `retry-after-ms`, `retry-after`, `x-should-retry`, `x-ratelimit-*` (https://developers.openai.com/api/docs/guides/error-codes, /rate-limits).
- **Positions/confidence:** none documented for OCR.
- **Data:** no training unless opt-in; abuse logs up to 30 days; Responses stores application state by default (set `store:false`) (https://developers.openai.com/api/docs/guides/your-data).

## 2. Anthropic Claude
- **URL:** `POST https://api.anthropic.com/v1/messages`. **Auth:** `x-api-key` (or Bearer), `anthropic-version` header. Current docs show `anthropic-version: 2026-10-21`.
- **Subscriptions: explicitly prohibited.** Developers must not offer Claude.ai login, route requests through Free/Pro/Max/Ultra credentials, or collect Claude.ai credentials/session tokens (https://code.claude.com/docs/en/legal-and-compliance).
- **BYOK keys:** Commercial Terms allow powering your product for end users and ban reselling (https://www.anthropic.com/legal/commercial-terms). Help article says not to share keys but acknowledges entering them in third-party tools ("only if you trust them") (https://support.claude.com/en/articles/9767949-api-key-best-practices-keeping-your-keys-safe-and-secure). No explicit clause for hosted BYOK: **NC**, lower risk than OpenAI wording.
- **Models:** `claude-opus-5-6` $4/$20, `claude-sonnet-5-6` $2/$10, `claude-haiku-5-5` from $0.10/$0.50, `claude-fable-5-2` $8/$40 (https://platform.claude.com/docs/en/about-claude/models/overview).
- **List/validate:** `GET /v1/models`; returns `capabilities.image_input/pdf_input/structured_outputs.supported`, `lifecycle`, `display_name` (https://platform.claude.com/docs/en/api/models/list). Best picker API of all providers.
- **Request** (https://platform.claude.com/docs/en/build-with-claude/pdf-support):
```json
{"model":"claude-sonnet-5-6","max_tokens":8192,"messages":[{"role":"user","content":[
 {"type":"document","source":{"type":"base64","media_type":"application/pdf","data":"..."}},
 {"type":"text","text":"Transcribe."}]}]}
```
Image block: `{"type":"image","source":{"type":"base64","media_type":"image/jpeg","data":"..."}}`.
- **Response:** `{content:[{type:"text",text}],stop_reason:"end_turn",usage:{input_tokens,output_tokens}}` plus `id,type,role,model`. With thinking models, pick blocks by `type`, not index.
- **Structured output:** `output_config:{format:{type:"json_schema",schema}}`; incompatible with citations; check `stop_reason` (https://platform.claude.com/docs/en/build-with-claude/structured-outputs).
- **Limits:** request 128 MB; PDF 600 pages (100 if context <1M); no encrypted PDFs; image 10 MB base64, 8000 px (3000 px if >20 images); 600 images. Tokens per image `ceil(w/28)*ceil(h/28)` after downscale (https://platform.claude.com/docs/en/build-with-claude/vision).
- **Errors:** 400, 401, 402 billing, 403, 404, 409, 413, 429, 500, 504, 529. Body `{"type":"error","error":{"type","message"},"request_id"}`. `retry-after`, `x-should-retry`, `anthropic-ratelimit-*`. Tier spend-cap 429 has **no** retry-after; user-set spend limit returns **400** (https://platform.claude.com/docs/en/api/errors, /rate-limits).
- **Positions/confidence:** no word confidence. Coordinates can be prompted, described as approximate.
- **Data:** API inputs/outputs deleted within 30 days; flagged content up to 2 years (https://privacy.claude.com/en/articles/7996866-how-long-do-you-store-my-organization-s-data). No training without permission. "Covered Models" require 30-day retention and return 400 under ZDR (https://platform.claude.com/docs/en/manage-claude/api-and-data-retention).

## 3. Google Gemini API
- **URL:** newer `POST https://generativelanguage.googleapis.com/v1beta/interactions`; `generateContent` remains fully supported (https://aistudio.google.com/docs/interactions-overview). **Auth:** `x-goog-api-key`. New AI Studio keys are service-account-bound "auth keys"; unrestricted standard keys are rejected (https://aistudio.google.com/docs/api-key).
- **BYOK:** Google APIs ToS 4(b)(1): credentials "are intended to be used by you"; keep confidential (https://developers.google.com/terms). Gemini terms are silent on customer-supplied keys (https://aistudio.google.com/docs/terms). NC.
- **Subscriptions:** using third-party software with Gemini CLI OAuth violates terms (https://www.geminicli.com/docs/resources/tos-privacy, via search). Don't offer AI Pro/Ultra sign-in.
- **Extra terms:** EEA/Switzerland/UK users: **Paid Services only**. 18+ only; no API clients likely accessed by under-18s.
- **Models/prices per MTok (paid):** `gemini-3.8-flash` $1.50/$7.50 from today (was $0.75/$3.75 through 2026-12-31), `gemini-3.5-flash-lite` $0.30/$2.50, `gemini-3.1-flash-lite` $0.25/$1.50, `gemini-helium` $1.50/$7.50 (https://aistudio.google.com/docs/pricing; stable/preview status of Gemini 4 names NC).
- **List/validate:** `GET /v1beta/models` (https://aistudio.google.com/api-reference/models). Per-model modality flags NC.
- **PDF request** (https://aistudio.google.com/docs/document-processing):
```json
{"model":"gemini-3.8-flash","store":false,"input":[
 {"type":"document","data":"<base64>","mime_type":"application/pdf"},
 {"type":"text","text":"Transcribe."}]}
```
Header in examples: `Api-Revision: 2026-05-20`. Image part `{"type":"image","data":...,"mime_type":"image/png"}`.
- **Response:** docs read text from `steps[-1].content[0].text`; full body NC. generateContent returns `candidates[].content`, `finishReason` (STOP, MAX_TOKENS, SAFETY, **RECITATION**, ...), `usageMetadata` (https://aistudio.google.com/api-reference/generate-content). RECITATION matters for OCR of published text.
- **Structured output:** `response_format:{type:"text",mime_type:"application/json",schema}` (https://aistudio.google.com/docs/structured-output).
- **Limits:** PDF 50 MB, 1,000 pages; 258-1,120 tokens/page. Inline image request 20 MB; 3,600 images.
- **Errors:** `{"error":{"code":"<snake_case>","message"}}`; 400, 401, 402, 403, 404, 429 (`rate_limit_exceeded`/`quota_exceeded`), 500, 503, 504 (https://aistudio.google.com/docs/api-errors). Retry headers NC.
- **Positions:** `box_2d` `[ymin,xmin,ymax,xmax]` normalized 0-1000, model-generated (https://aistudio.google.com/docs/image-understanding). No confidence.
- **Data:** free tier content is used to improve products and may be human-reviewed; paid is not. **Interactions API stores by default (`store=true`), 55 days on paid tier** (https://aistudio.google.com/docs/interactions-overview).

## 4. Google Vertex AI (now "Gemini Enterprise Agent Platform")
- **URL:** `POST https://aiplatform.googleapis.com/v1/projects/{PROJECT}/locations/global/publishers/google/models/{MODEL}:generateContent` (https://docs.cloud.google.com/vertex-ai/generative-ai/docs/multimodal/document-understanding).
- **Auth:** OAuth2 bearer (ADC/service account). API keys exist ("use for testing; ADC for production"), including express mode (https://docs.cloud.google.com/vertex-ai/generative-ai/docs/start/api-keys). For BYOK: customer service-account JSON (long-lived secret) or Workload Identity Federation (design NC). On-behalf-of user OAuth consent requirements NC.
- **Request:** `{"contents":{"role":"USER","parts":[{"inlineData":{"mimeType":"application/pdf","data":"..."}},{"text":"Transcribe."}]}}` (the page's example uses `fileData.fileUri`; the `inlineData` field shape is not shown there, NC). **Response:** as generateContent above.
- **Limits:** PDF 3,000 pages/file, 256 MB inline, 2 GiB via GCS (lower for 2.5).
- **List models endpoint:** NC. **Errors/retry:** NC.
- **Data:** no training without permission; implicit cache up to 24 h; Interactions defaults to storing (https://docs.cloud.google.com/vertex-ai/generative-ai/docs/vertex-ai-zero-data-retention).

## 5. Mistral
### OCR endpoint (best fit for true OCR)
- **URL:** `POST https://api.mistral.ai/v1/ocr`, Bearer key (https://docs.mistral.ai/api/endpoint/ocr).
```json
{"model":"mistral-ocr-4-1","document":{"type":"document_url","document_url":"data:application/pdf;base64,..."},
 "include_blocks":true,"confidence_scores_granularity":"word"}
```
(`image_url` type for images; `file_id` also accepted. Base64 data-URI form: NC from page text read, check docs.)
- **Response:**
```json
{"pages":[{"index":0,"markdown":"...","images":[],"tables":[],"hyperlinks":[],"header":null,"footer":null,
  "dimensions":{"dpi":200,"height":2200,"width":1700},"blocks":[],
  "confidence_scores":{"average_page_confidence_score":0.97,"minimum_page_confidence_score":0.81,
    "word_confidence_scores":[{"text":"Title","confidence":0.99,"start_index":2}]}}],
 "model":"...","usage_info":{"pages_processed":1,"doc_size_bytes":0}}
```
- **Positions:** block-level boxes (`top_left_x/y`, `bottom_right_x/y`). Word **confidence** but **no word boxes**.
- **Structured:** `document_annotation_format`, `bbox_annotation_format` (`json_schema`).
- **Price:** OCR 4.1 $4/1,000 pages; annotated pages $5; OCR 3 $2 (https://docs.mistral.ai/inference/pricing). Batch half price (https://mistral.ai/news/ocr-4/).
- **Limits:** file size/page cap NC (third parties say 50 MB/1,000 pages).
### Vision chat
Models `mistral-large-4-0` ($0.70/$2.10), `mistral-medium-2508`, `mistral-small-2506`, `ministral-*-2512`. Max 10000x10000 px; downscaled to 1540x1540. No native PDF in chat as documented on the vision page.
- **List/validate:** `GET /v1/models` with `capabilities.vision`, `capabilities.ocr`, `max_images` (https://docs.mistral.ai/api/endpoint/models).
- **Errors:** 429/503, `x-ratelimit-*` headers (https://docs.mistral.ai/inference/rate-limits). Retry-After NC.
- **Data:** 30-day rolling abuse retention unless ZDR (https://legal.mistral.ai/terms/privacy-policy/). Training: help center says free mode trains by default, pay-as-you-go can opt out (https://help.mistral.ai/en/articles/347617-do-you-use-my-user-data-to-train-your-artificial-intelligence-models); another Mistral page says API data is not used. **Conflict; NC.** ZDR excludes Labs/Preview and stateful APIs.
- **BYOK/subscription terms:** NC.

## 6. Azure OpenAI / Foundry
- **URL:** `https://{resource}.openai.azure.com/openai/v1/responses`. **Auth:** `api-key` header, or Entra ID bearer (scope `https://ai.azure.com/.default`) (https://learn.microsoft.com/en-us/azure/foundry/openai/how-to/responses). BYOK = endpoint + key + **deployment name**; `model` is the deployment.
- Request/response identical to OpenAI Responses (input_image, input_file with data URI).
- **Models:** gpt-6.x, 5.x, 4.x families; region-dependent (same page). **Prices:** NC.
- **List/validate:** `GET .../openai/v1/models` NC; listing deployments via data-plane key NC. Validate with a tiny request to the user's deployment.
- **Structured:** same parameter as OpenAI (NC on Azure page read).
- **Limits:** 50 images/request, <512 MB each; PDF <50 MB combined.
- **Errors/retry:** NC (expected OpenAI-like).
- **Data:** not used to train, not shared with OpenAI; abuse monitoring may sample and store for human review; current retention period not stated. Modified Abuse Monitoring unavailable for models first released on/after 2027-01-15 (https://learn.microsoft.com/en-us/azure/foundry/responsible-ai/openai/data-privacy).
- **Terms on customer-supplied resource keys:** NC.

## 7. Amazon Bedrock (Converse)
- **URL:** `POST https://bedrock-runtime.{region}.amazonaws.com/model/{modelId}/converse`.
- **Auth:** SigV4, or `Authorization: Bearer <Bedrock API key>`. Keys: short-term (max 12 h, region-bound) or long-term (AWS says exploration only) (https://docs.aws.amazon.com/bedrock/latest/userguide/api-keys.html). Recommended for a hosted third party: **cross-account IAM role with external ID**; AWS advises against giving third parties long-term credentials (https://docs.aws.amazon.com/wellarchitected/latest/security-pillar/sec_permissions_share_securely_third_party.html).
- **Request** (https://docs.aws.amazon.com/bedrock/latest/APIReference/API_runtime_Converse.html, DocumentBlock page):
```json
{"messages":[{"role":"user","content":[
 {"document":{"format":"pdf","name":"document","source":{"bytes":"<base64>"}}},
 {"text":"Transcribe."}]}],"inferenceConfig":{"maxTokens":8192}}
```
Image block `{"image":{"format":"png","source":{"bytes":"..."}}}`. AWS warns `document.name` is prompt-injectable: never pass the customer's filename.
- **Response:** `{"output":{"message":{"role":"assistant","content":[{"text":"..."}]}},"stopReason":"end_turn","usage":{"inputTokens","outputTokens","totalTokens"},"metrics":{"latencyMs"}}`.
- **Structured:** `outputConfig.textFormat={type:"json_schema",structure:{jsonSchema:{schema:"<string>",name}}}` (https://aws.amazon.com/blogs/machine-learning/structured-outputs-on-amazon-bedrock-schema-compliant-ai-responses/). Model support varies.
- **Limits:** 5 documents, 4.5 MB each, **except** PDFs for Claude 4+ and Nova; Claude 100 PDF pages (600 with 1M context) (https://docs.aws.amazon.com/bedrock/latest/userguide/inference-api-restrictions.html). The API reference also lists 20 images, 3.75 MB, 8000 px.
- **List models:** `ListFoundationModels` (control plane; API keys cover Bedrock and Runtime actions, per api-keys-use page). Long-term key permission to list: NC.
- **Errors:** 400 Validation, 403 AccessDenied, 404, 408 ModelTimeout, 424, 429 Throttling/ModelNotReady, 500, 503. Retry header NC.
- **Models/prices:** Claude IDs such as `global.anthropic.claude-sonnet-5-6`; Bedrock prices NC. Confidence/positions: none.
- **Data:** prompts not used for training or shared with providers (https://repost.aws/knowledge-center/amazon-bedrock-model-data-use). Some models require up to 30-day retention under `default` mode; `none` mode = ZDR (https://aws.amazon.com/blogs/security/enforce-zero-data-retention-on-amazon-bedrock-with-bedrock-projects-and-service-control-policies/).

## 8. xAI
- **URL:** Responses-style at `https://api.x.ai/v1` (path NC from pages read); Bearer key. `GET /v1/models` exists (unauthenticated probe returned 401); response fields NC.
- Image: `{"type":"input_image","image_url":"data:...","detail":"high"}` + `{"type":"input_text",...}` (https://docs.grok.com/docs/guides/image-understanding). 25 MiB/image; JPEG, PNG, WebP, ICO.
- **PDF:** file attach via `file_id`/`file_url`, which triggers agentic document search, not page-faithful OCR (https://docs.x.ai/docs/guides/files/chat-with-files). Rasterize instead.
- **Models:** `grok-4.7` (vision in examples), $2/$6 (<200k) (https://docs.grok.com/docs/models).
- **Response shape, structured output, errors:** NC.
- **Data:** 30 days, no training without permission; ZDR per team (https://docs.grok.com/docs/resources/faq-api/security).
- **Subscriptions:** API billed separately; OAuth apps are partner-only (search result, docs.grok.com). Third-party key use terms NC.

## 9. Cohere
- `POST https://api.cohere.com/v2/chat`, Bearer. Model `command-a-vision-07-2025`. No PDF. 20 images / 20 MB; PNG, JPEG, WEBP, GIF (https://docs.cohere.com/docs/image-inputs).
- **Response** (https://docs.cohere.com/reference/chat): `{"id","finish_reason":"COMPLETE","message":{"role":"assistant","content":[{"type":"text","text"}]},"usage":{"billed_units":{...},"tokens":{...}}}`
- **Structured:** `response_format:{type:"json_object", schema/json_schema}`; support on vision model NC.
- **List/validate:** `GET https://api.cohere.com/v1/models?endpoint=chat` -> `models[].{name,endpoints,features,context_length}` (https://docs.cohere.com/reference/list-models).
- **Errors:** 400, 401, 402, 404, 429, 499, 500 (https://docs.cohere.com/reference/errors). Retry header NC. **Price:** NC.
- **Data:** logs deleted after 30 days; training opt-out toggle; commitments apply to paying customers; trial keys are evaluation only (https://cohere.com/enterprise-data-commitments).
- No confidence/positions.

## 10. Groq
- OpenAI format. Vision: `qwen/qwen3.8-27b` (3 images, 20 MB URL, ~2,048 tokens/image, JSON mode), $0.80/$4.00; `meta-models/muse-spark-open` limited preview (https://console.groq.com/docs/vision, /models). No PDF.
- `GET /openai/v1/models` (401 without key).
- Errors 400/401/403/404/413/422/429/498/500/502/503, `{"error":{"message","type"}}`; `retry-after` on 429; `x-ratelimit-*` (https://console.groq.com/docs/errors, /rate-limits).
- Data: not retained by default; up to 30 days for reliability/abuse; ZDR toggle (https://console.groq.com/docs/your-data). Training statement NC.

## 11. Together AI
- OpenAI format. Vision: `moonshotai/Kimi-K3` $3/$15, `Kimi-K3.1-Pro` $2/$10, `Qwen/Qwen3.5-9B` $0.17/$0.25 (https://docs.together.ai/docs/serverless/models). No PDF. Structured output listed per model.
- `GET /v1/models` (401 without key). Errors 400/401/402/403/404/413/429/500/503/504/524/529 (https://docs.together.ai/docs/error-codes). Retry headers NC.
- Data: ZDR default for new orgs; training opt-in off (https://docs.together.ai/docs/zero-data-retention). Passthrough third-party models need ZDR off.

## 12. Fireworks
- OpenAI format. `accounts/fireworks/models/kimi-k3`, `kimi-k2p5`. 120 images, 10 MB base64 total, URL 5 MB. **PDF not accepted**; render pages (https://docs.fireworks.ai/guides/querying-vision-language-models).
- `GET /inference/v1/models` (401 without key). Errors 400/401/402/403/404/405/408/412/413/429/500/502/503/504/520 (https://docs.fireworks.ai/guides/inference-error-codes). Price NC.
- Data: no logging of open-model prompts without opt-in; Responses API stores unless `store=false` (https://docs.fireworks.ai/guides/security_compliance/data_handling).

## 13. OpenRouter
- OpenAI format. **Has real BYOK-by-OAuth (PKCE):** redirect to `https://openrouter.ai/auth?callback_url=..&code_challenge=..&code_challenge_method=S256`, then `POST https://openrouter.ai/api/v1/auth/keys` with `code`, `code_verifier` to get a user-controlled key; optional `limit`, `expiration`, `state` (https://openrouter.ai/docs/guides/overview/auth/oauth).
- **Models:** `GET /api/v1/models` is public; filter `architecture.input_modalities` contains `image`; `pricing.prompt/completion` per token (live probe: 359 of 490 accept images). **Validate:** `GET /api/v1/key` (https://openrouter.ai/docs/api_reference/limits).
- **PDF:** `{"type":"file","file":{"filename":"d.pdf","file_data":"data:application/pdf;base64,..."}}` plus `plugins:[{"id":"file-parser","pdf":{"engine":"native"|"mistral-ocr"|"cloudflare-ai"}}]`. Default falls back to `mistral-ocr` ($2/1,000 pages) for non-native models.
- Structured output: per-model `supported_parameters`.
- Errors 400/401/402/403/408/429/502/503, `{"error":{"code","message","metadata"}}`; errors can arrive with HTTP 200; `Retry-After`, `X-Should-Retry`, `X-RateLimit-Reset` (https://openrouter.ai/docs/api_reference/errors-and-debugging).
- **Data:** provider routing `data_collection` defaults to `"allow"`; set `"deny"` and/or `zdr:true` (https://openrouter.ai/docs/guides/routing/provider-selection).

## 14. Alibaba Qwen (DashScope / Model Studio)
- Bearer key; **per-workspace, per-region** base URL (Singapore, US Virginia, Beijing), so BYOK form needs key + workspace ID + region (https://www.alibabacloud.com/help/en/model-studio/qwen-vl-ocr-api-reference).
- **Dedicated OCR models:** `qwen3.5-ocr`, `qwen-vl-ocr`, `qwen-vl-ocr-2025-11-20` (https://www.alibabacloud.com/help/en/model-studio/qwen-vl-ocr). PDF only via Responses API on `qwen3.5-ocr`+.
- **Positions:** native DashScope endpoint `/api/v1/services/aigc/multimodal-generation/generation` with `ocr_options.task="advanced_recognition"` returns `ocr_result.words_info[]{text, location:[8 numbers], rotate_rect:[cx,cy,w,h,angle]}`. Entries are **text lines**, not words. No confidence.
- Response (native): `{"output":{"choices":[{"finish_reason":"stop","message":{"role":"assistant","content":[{"text":"..."}]}}]},"usage":{"input_tokens","output_tokens","image_tokens","total_tokens"},"request_id"}` (https://docs.qwencloud.com/developer-guides/multimodal/ocr).
- Limits: up to 30,000,000+ pixels by model; output 4,096-16,384 tokens.
- `GET .../compatible-mode/v1/models` exists (401 probe); workspace-host behaviour NC. Price, error codes, retry headers, BYOK terms: NC.
- Data: no training without consent; inference data kept up to 30 days; ZDR option (https://www.alibabacloud.com/help/tc/model-studio/data-retention-policy).

## 15. Others
- **Hugging Face Inference Providers:** router above; `GET https://router.huggingface.co/v1/models` is public and lists `architecture.input_modalities`, per-provider price, `supports_structured_output` (https://huggingface.co/docs/inference-providers/hub-api). Validate token with `GET https://huggingface.co/api/whoami-v2` (401 without token; not checked in docs). HF stores no request/response bodies, logs 30 days; the downstream provider's policy applies (https://huggingface.co/docs/inference-providers/security).
- **Ollama Cloud:** `https://ollama.com/api`, API key; no training; retention NC; docs say **cloud models do not support structured outputs** (https://docs.ollama.com/cloud). `/api/tags` is public.
- **NVIDIA hosted / DeepInfra:** OpenAI-style, public model lists (live probe 200). Terms/retention NC. Candidates for the generic "OpenAI-compatible" adapter.
- **Generic OpenAI-compatible (custom base URL):** covers self-hosted vLLM/NIM etc. Requires SSRF protection (below).
- **DeepSeek:** not researched (NC).

---

## 16. AI security for VLM OCR

OWASP published a **2026** LLM Top 10 (https://genai.owasp.org/top-10-for-llm-applications-2026/; release date NC): 01 Prompt Injection, 02 Sensitive Info Disclosure, 03 Excessive Agency, 04 Supply Chain, 05 Data/Model Poisoning, 06 Unbounded Consumption, 07 Misinformation, 08 Hidden Context Exposure, 09 Vector/Embedding, 10 Improper Output Handling. The old `/llm-top-10/` page still headlines 2025.

1. **Injection via document text/images** (https://genai.owasp.org/llm2026/llm012026-prompt-injection/): no reliable prevention. Mitigate architecturally: no tools or browsing in the OCR call; no secrets or other tenants' data in context; one document per call; label document as data; validate output structure in code; strip zero-width/tag/variation-selector Unicode; separate human approval for any consequential action downstream. Hidden PDF text reaches models (OpenAI sends extracted text as well as page images), so optionally rasterize before sending, or compare rendered vs extracted text and flag (https://cheatsheetseries.owasp.org/cheatsheets/LLM_Prompt_Injection_Prevention_Cheat_Sheet.html). Caveat: stripping characters alters a faithful transcription; record that it happened.
2. **Invented or omitted text** (https://genai.owasp.org/llmrisk/llm092025-misinformation/): label output as AI-generated, automatic validation (totals, formats), human review, tell users reliability limits. Our additions (not from OWASP): check stop reason for truncation/refusal/recitation; per-page calls; optional cross-check against a classical OCR engine.
3. **Unsafe rendering** (https://genai.owasp.org/llmrisk/llm052025-improper-output-handling/): treat output as untrusted; context-encode; strict CSP (`img-src 'self'`); no remote images, no auto link previews, sanitize rendered Markdown/HTML (Qwen table parsing returns HTML; Mistral can return HTML tables); parameterized queries. Addition: neutralize spreadsheet formula prefixes on CSV/XLSX export (general OWASP CSV-injection practice, not re-fetched).
4. **Cost abuse** (https://genai.owasp.org/llmrisk/llm102025-unbounded-consumption/): input size/page limits, per-tenant rate limits and quotas, timeouts, capped queues, monitoring. For BYOK: set `max_tokens`, page cap, retry cap (avoid SDK retries multiplied by worker retries), show estimate, encourage provider-side spend limits.
5. **Key leakage** (https://cheatsheetseries.owasp.org/cheatsheets/Secrets_Management_Cheat_Sheet.html): AES-256-GCM/ChaCha20-Poly1305 with envelope encryption, KEK separate from data; never log plaintext; audit access; rotation and immediate revocation; prefer short-lived credentials (Bedrock roles, OpenRouter PKCE with limit/expiry); don't deliver keys via env vars where avoidable. Providers also say keys stay server-side only. Additions: never return a stored key to the browser; redact auth headers in error traces and job payloads; decrypt only in the worker.
6. **SSRF (our addition, not from the sources above):** Azure endpoint, Qwen workspace host and any custom base URL are user-controlled: allowlist hosts/patterns, block private and metadata IPs, no redirects. Send documents as base64, not URLs.

## 17. Not confirmed (main items)
- Whether OpenAI, Google, Anthropic, Azure, Mistral, xAI, etc. permit a hosted service to store customer keys (OpenAI wording is adverse).
- Vertex list-models, errors, inlineData example; Gemini Interactions full response body.
- Mistral OCR file/page caps; API training default.
- Azure retention period, prices, list-models, errors.
- xAI response shape, structured output, errors.
- Prices for Cohere, Fireworks, Qwen, Bedrock, Azure; Qwen and Bedrock retry headers.
