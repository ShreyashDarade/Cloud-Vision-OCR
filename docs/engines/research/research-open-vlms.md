# Open-weight VLMs for OCR and how to serve them

Researched 2027-01-01, read-only, from official sources (HF API/model cards, vendor docs, vendor GitHub). "NC" = NOT CONFIRMED.
Release dates are the Hugging Face repo `createdAt` (proxy for release; vendor announcement dates NC).
Licence notes are a reading of licence text, not legal advice. Nothing was run; no request below was executed against a live server.

## 1. Serving routes

### 1.1 Ollama (local)
Docs: https://docs.ollama.com/api/introduction , https://github.com/ollama/ollama/tree/main/docs
- Base `http://localhost:11434/api`; OpenAI-compatible `http://localhost:11434/v1`.
- **Auth: none on the local API** (confirmed: "The local API at http://localhost:11434 does not require authentication." https://docs.ollama.com/api/authentication). Binds 127.0.0.1:11434 by default; `OLLAMA_HOST` changes it; CORS allows 127.0.0.1/0.0.0.0, more via `OLLAMA_ORIGINS` (https://docs.ollama.com/faq).
- Request with image (https://docs.ollama.com/capabilities/vision); REST wants raw base64 (no data: prefix) in `images`:
```json
POST /api/chat
{"model":"glm-ocr","stream":false,
 "messages":[{"role":"user","content":"Text Recognition:","images":["<base64>"]}]}
```
- Response (https://github.com/ollama/ollama/blob/main/docs/api.md):
```json
{"model":"...","created_at":"...","message":{"role":"assistant","content":"..."},"done":true, "...":"timing and eval counts"}
```
Streaming is NDJSON; errors mid-stream arrive as `{"error":"..."}` with HTTP 200; a stream without `done:true` is incomplete (https://docs.ollama.com/api/errors).
- OpenAI form: `POST /v1/chat/completions` with `content:[{type:"text"},{type:"image_url",image_url:{url:"data:image/png;base64,..."}}]`; response `{id, object:"chat.completion", choices:[{message:{role,content}}], ...}` (https://github.com/ollama/ollama/blob/main/docs/openapi.yaml). Base64 only; image URLs not supported; `logprobs` unchecked in the compatibility list for chat (https://docs.ollama.com/api/openai-compatibility). Native API has `logprobs`/`top_logprobs` (openapi.yaml).
- Structured output: `format:"json"` or a JSON Schema object in `format` (https://docs.ollama.com/capabilities/structured-outputs); `response_format` on /v1. **Cloud models do not support structured outputs.**
- Limits: `OLLAMA_MAX_QUEUE` (default 512, then 503), `OLLAMA_NUM_PARALLEL` (default 1 on most backends). Max image size: NC.
- Security: no auth, so never expose the port; put an authenticating proxy/private network in front. It also has unauthenticated pull/delete/create endpoints, so anyone reaching it can fill disks or delete models.

### 1.2 Ollama Cloud
- `https://ollama.com/api/chat` (or `/v1/chat/completions`), `Authorization: Bearer $OLLAMA_API_KEY`; keys do not expire, revocable (https://docs.ollama.com/api/authentication). Same request/response shape as local.
- Errors include 402, 413, 429 (with Retry-After on usage APIs), 503 (https://docs.ollama.com/api/errors). Numeric rate and size limits: NC.
- Privacy: vendor states zero data retention (https://docs.ollama.com/cloud/faq). Models get retired (https://docs.ollama.com/cloud/model-lifecycle).
- Vision models in cloud search (https://ollama.com/search?c=cloud&c=vision): deepseek-v4.1-flash, glm-5.3-flash, glm-5.4, kimi-k2.6/2.7/3.x, minimax-m3, mistral-large-4, gemma4 (`gemma4:31b-cloud`), hy4, mimo-v2.6, and others. **No dedicated OCR model (deepseek-ocr, glm-ocr) is in the cloud list.**
- A local server signed in (`ollama signin`) forwards `:cloud` models, so an unauthenticated local server can spend the owner's cloud credits.

### 1.3 Hugging Face Inference Providers
Docs: https://huggingface.co/docs/inference-providers/index
- `POST https://router.huggingface.co/v1/chat/completions`, `Authorization: Bearer <user HF token>`; fine-grained token with "Inference Providers" permission.
- Request (OpenAI chat; https://huggingface.co/docs/inference-providers/tasks/chat-completion):
```json
{"model":"Qwen/Qwen3-VL-8B-Instruct:cheapest","stream":false,
 "messages":[{"role":"user","content":[
   {"type":"text","text":"Transcribe this page as Markdown."},
   {"type":"image_url","image_url":{"url":"data:image/png;base64,..."}}]}]}
```
(`image_url.url` is documented as a string; data-URI acceptance per provider is NC from HF docs.)
- Response: `{id, created, model, system_fingerprint, choices:[{index, finish_reason, message:{role,content}, logprobs}], usage:{prompt_tokens,completion_tokens,total_tokens}}`; streaming is SSE (same URL).
- Suffixes `:fastest`, `:cheapest`, or a provider name. `response_format` json_schema works only where the provider supports it (https://huggingface.co/docs/inference-providers/guides/structured-output). `GET /v1/models` lists providers, price, `supports_structured_output`.
- Billing: provider price, no markup; free users have no included credits and must buy credits; PRO $2/month credits. `X-HF-Bill-To: <org>` bills an org (https://huggingface.co/docs/inference-providers/pricing). The index page states routing is "powered by OpenRouter".
- Privacy: HF does not store request/response bodies; logs up to 30 days; each provider has its own policy (https://huggingface.co/docs/inference-providers/security).
- Rate/size limits for inference: NC.
- **Vision models actually routed (live /v1/models, 2027-01-01): 51 of 107, mostly general Qwen/Gemma/Muse/Llama-4. None of the dedicated OCR models is available.**

### 1.4 Hugging Face Inference Endpoints
Docs: https://huggingface.co/docs/inference-endpoints
- Customer-dedicated deployment, engines incl. vLLM, SGLang, llama.cpp (vLLM: https://huggingface.co/docs/inference-endpoints/engines/vllm). Request/response = that engine's OpenAI API at the endpoint URL with `Authorization: Bearer <HF token>`. The exact per-endpoint URL pattern and a verbatim image example: NC (copy from the endpoint page).
- Access levels: Private (default), Public (no auth), Authenticated (ANY HF account — do not use) (https://huggingface.co/docs/inference-endpoints/guides/configuration). AWS PrivateLink optional.
- Billed per minute; GPU from $0.5/h (T4), $0.8/h (L4), $1/h (A10G), $1.8/h (L40S), $2.5/h (A100) (https://huggingface.co/docs/inference-endpoints/support/pricing).
- Scale to zero (default after 1 h): proxy answers 503 while cold; header `X-Scale-Up-Timeout: 600` holds the request (https://huggingface.co/docs/inference-endpoints/guides/autoscaling).
- Security: HF says payloads/tokens are not stored, logs 30 days (https://huggingface.co/docs/inference-endpoints/guides/security).

### 1.5 vLLM
https://docs.vllm.ai (source: docs/serving/online_serving/, docs/usage/security.md in https://github.com/vllm-project/vllm)
- `vllm serve <repo> [--trust-remote-code] [--limit-mm-per-prompt '{"image":1}'] --api-key K`; `POST /v1/chat/completions`, `Authorization: Bearer K`; image as `image_url` with URL or `data:image/jpeg;base64,...` (docs/features/multimodal_inputs.md). Response is OpenAI chat.completion.
- Structured output: `response_format` or extra `structured_outputs:{json|regex|choice|grammar}`; old `guided_*` fields were removed in 0.12 (docs/features/structured_outputs.md).
- **`--api-key` protects only /v1, /v2, /inference, /cohere. `/invocations` (same inference), /tokenize, /pooling, /score, LoRA load routes etc. stay unauthenticated.** Put a proxy/firewall in front. Inter-node traffic and gRPC are unauthenticated and unencrypted.
- SSRF: set `--allowed-media-domains`, `VLLM_MEDIA_URL_ALLOW_REDIRECTS=0`; media download cap default 256 MB (`VLLM_MAX_MEDIA_DOWNLOAD_SIZE_MB`). Best: send base64 only and reject URLs in our worker.

### 1.6 SGLang
https://github.com/sgl-project/sglang (docs/docs/basic_usage/openai_api_vision.mdx, advanced_features/server_arguments.mdx, structured_outputs.mdx)
- `POST http://host:30000/v1/chat/completions`, OpenAI `image_url` content; OpenAI chat.completion response.
- `--host` defaults 127.0.0.1; **no auth unless `--api-key`**; `--admin-api-key` for control endpoints.
- `--allowed-media-domains` (checked on redirects too); by default media URLs must resolve to public addresses.
- Structured: `response_format` json_schema, regex, EBNF (XGrammar default).
- Request size limits: NC.

### 1.7 llama.cpp server
https://github.com/ggml-org/llama.cpp/blob/master/tools/server/README.md , https://github.com/ggml-org/llama.cpp/blob/master/docs/multimodal.md
- `llama-server -hf <gguf repo>` or `-m model.gguf --mmproj mmproj.gguf --api-key K`. Default host 127.0.0.1, port 8080; **no auth by default** (`--api-key`, `--api-key-file`, `LLAMA_API_KEY`).
- `POST /v1/chat/completions`, `image_url.url` = remote URL, raw/data-URI base64, or local file; jpeg, png, gif, bmp, tga, pnm (webp needs ffmpeg). Response OpenAI-compatible (also `timings`: NC). `json_schema` / `response_format` supported.
- Security: `--media-path` enables file:// reads (off by default); private-address media URLs refused by default; **never enable `--tools` / `--agent` / MCP options** (file read/write and shell exec over the API). The README says special-token parsing control is not a prompt-injection defence.
- Docs list OCR PRs for PaddleOCR-VL, GLM-OCR, DeepSeek-OCR, Dots.OCR, HunyuanOCR (prompt structure matters).

### 1.8 LM Studio
https://lmstudio.ai/docs/developer
- Native `POST http://localhost:1234/api/v1/chat`: `{model, input:[{type:"text",content:"..."},{type:"image",data_url:"data:image/png;base64,..."}], system_prompt?}` -> `{model_instance_id, output:[{type:"message",content}], stats:{input_tokens,...}}` (https://lmstudio.ai/docs/developer/rest/chat). OpenAI-compatible /v1/chat/completions also exists (https://lmstudio.ai/docs/developer/openai-compat).
- **Auth off by default**; enable "Require Authentication", then `Authorization: Bearer <API token>` (https://lmstudio.ai/docs/developer/core/authentication). LAN exposure is an opt-in "Serve on Local Network".
- Management: `POST /api/v1/models/download` `{model, quantization?}` -> `{job_id,status,total_size_bytes,started_at}`; `GET /api/v1/models`.
- **Licence: app terms forbid sublicensing/service-bureau/SaaS use (https://lmstudio.ai/app-terms). Do NOT host LM Studio in our product.** Only offer it as a client-side connector to the customer's own instance.

## 2. Models

### 2.1 Licence and availability
Size = safetensors parameter count from HF API (`https://huggingface.co/api/models/<id>`). Card URL = `https://huggingface.co/<id>`.
"HFIP" = listed in HF Inference Providers mapping. "Code" = card/repo needs `trust_remote_code` per HF metadata.

| Model (HF id) | Created | Params | Licence | Paid hosted use | Ollama tag | HFIP | Code |
|---|---|---|---|---|---|---|---|
| zai-org/GLM-OCR | 2026-01-30 | 1.33B | MIT | Yes | `glm-ocr:latest`, `:q8_0`, `:bf16` | no | no |
| deepseek-ai/DeepSeek-OCR | 2025-10-17 | 3.34B | MIT | Yes | `deepseek-ocr:3b` | no | yes |
| deepseek-ai/DeepSeek-OCR-2 | 2026-01-27 | 3.39B | Apache-2.0 | Yes | none found | no | yes |
| PaddlePaddle/PaddleOCR-VL-1.8 | 2026-08-31 | 0.96B | Apache-2.0 | Yes | none (`library/paddleocr-vl` 404) | no | HF metadata yes; card's Transformers sample omits it, vLLM cmd uses it |
| lightonai/LightOnOCR-3-0.8B / 1B / 4B | 2026-10 | 0.85/1.01/4.54B | Apache-2.0 | Yes | none found | no | no |
| opendatalab/MinerU2.5-Pro-2605-1.2B | 2026-05-20 | 1.16B | Card: Apache-2.0. MinerU software: own licence | Yes; **toolkit requires visible attribution for online services; separate licence above 100M MAU or US$20M monthly revenue** (https://github.com/opendatalab/MinerU/blob/master/LICENSE.md) | none found | no | no |
| dots-studio/dots.mocr (and dots.ocr) | 2026-03-19 (2025-07-30) | 3.04B | MIT (repo also ships NOTICE with third-party/dataset licences incl. a CC BY-NC-ND dataset entry; effect on weights NC) | Likely yes; legal check of NOTICE | none | no | yes |
| allenai/olmOCR-2-7B-1025 | 2025-10-06 | 8.29B | Apache-2.0 | Yes | none official | no | no |
| stepfun-ai/GOT-OCR-2.0-hf | 2024-11-22 | 0.56B | Apache-2.0 | Yes | none | no | no |
| openbmb/MiniCPM-OCR-1.0 | 2026-10-21 | 1.3B | Apache-2.0 | Yes | card says Ollama supported; exact tag NC (`openbmb/minicpm-ocr` 404) | no | no |
| openbmb/MiniCPM-V-4.7-1B / 35B-A3B | 2026-10 | 1.55/35.2B | Apache-2.0 | Yes | `openbmb/minicpm-v4.7:1b`, `:35b-a3b` | no | no |
| ibm-granite/granite-docling-258M | 2025-05-19 | 0.26B | Apache-2.0 | Yes | `ibm/granite-docling:258m` | no | no |
| ibm-granite/granite-docling-v2-2b | 2026-11-23 | 2.68B | Apache-2.0 | Yes | v2 tag NC | no | no |
| docling-project/SmolDocling-256M-preview | 2025-02-12 | 0.26B | CDLA-Permissive-2.0 | Yes | none official | no | no |
| ibm-granite/granite-vision-5.0-4b | 2026-10-14 | 4.0B | Apache-2.0 | Yes | NC | no | no |
| Qwen/Qwen3-VL-8B-Instruct | 2025-10-11 | 8.77B | Apache-2.0 | Yes | `qwen3-vl:*` (2b…235b) | parasail | no |
| Qwen/Qwen3.5-4B / 9B | 2026-02-27 | 4.66/9.65B | Apache-2.0 | Yes | `qwen3.5:*` | 9B: deepinfra, parasail, primeintellect | no |
| Qwen/Qwen3.8-27B | 2026-08-05 | 27.8B | Apache-2.0 | Yes | `qwen3.8:27b` | 7 providers | no |
| Qwen/Qwen4-35B-A3B (latest Qwen) | 2026-12-03 | 56.8B in safetensors index (name says 35B) | Apache-2.0 | Yes | `qwen4:35b-a3b` | coreweave, deepinfra, dekallm, featherless | no |
| google/gemma-4-12B-it / 31B-it | 2026 | 11.96/31.3B | Apache-2.0 | Yes | `gemma4:12b`, `:26b`, `:31b` | 31B: yes incl. bedrock | no |
| meta-models/Muse-Glimmer-1.5-30B (publisher identity as Meta NC) | 2026-12-10 | 29.8B | Apache-2.0 | Yes | `muse-glimmer:30b` (card family; whether this tag is 1.0 or 1.5: NC — `muse-glimmer-1.5` also exists) | deepinfra, primeintellect, others | no |
| meta-llama/Llama-3.2-11B-Vision-Instruct | 2024-09-18 | 10.7B | Llama 3.2 Community | **Restricted**: multimodal rights not granted to EU-domiciled individuals/companies; "Built with Llama"; AUP; 700M MAU clause | `llama3.2-vision:11b`, `:90b` | no | no (gated) |
| meta-llama/Llama-4-Scout-17B-16E-Instruct | 2025-04-02 | 108.6B | Llama 4 Community | Same restrictions as above | `llama4:scout`, `:maverick` | deepinfra | no (gated) |
| microsoft/Phi-4-reasoning-vision-15B | 2026-01-23 | 15.1B | MIT | Yes | NC | no | yes |
| microsoft/Phi-4-multimodal-instruct | 2025-02-24 | 5.6B | MIT | Yes | NC | no | yes |
| OpenGVLab/InternVL3_5-8B (`-HF` variants exist) | 2025-08-25 | 8.53B | Apache-2.0 | Yes | none official | no | yes (non-HF repo) |
| baidu/Unlimited-OCR-2 | 2026-10-26 | 3.34B | MIT | Yes | NC | no | yes |
| baidu/Qianfan-OCR | 2026-03-18 | 4.74B | Apache-2.0 | Yes | NC | no | no |
| xiaomi-research/Xiaomi-OCR-0 | 2026-09-29 | 0.87B | Apache-2.0 | Yes | community `longwayxu/xiaomi-ocr-0:bf16` | no | no |
| inclusionAI/DT-OCR-1.0 | 2026-12-28 | 0.85B | Apache-2.0 | Yes (4 days old) | NC | no | HF metadata no; card's serve command passes `--trust-remote-code` |
| tencent/HunyuanOCR | 2025-11-18 (card describes 1.5) | 1.12B | Tencent Hunyuan Community | **Restricted: licence does not apply in EU, UK, South Korea**; must disclose provider identity; 100M MAU clause | NC | no | no |
| datalab-to/chandra-ocr-2 | 2026-03-16 | 5.3B | Modified OpenRAIL-M | **No**: commercial barred above $2M revenue/funding **and for any product competing with Datalab** (an OCR service does) | none official | no | no |
| datalab-to/surya-ocr-2.5, indra-ocr | 2026-10 | 0.69B / small | Modified OpenRAIL-M | **No**: same non-compete; $5M threshold in LICENSE | none official | no | no |
| llamaindex/OCRia-1, OCRia-nano | 2026-11 | 5.17B / small | Own RAIL | **No**: any competing document parsing/OCR service barred regardless of size | `llamaindex/ocria-1:q8_0`, `:bf16` | no | no |
| jinaai/jina-ocr-v1 | 2026-09-01 | 3.37B | CC BY-NC 4.0 | **No** (non-commercial) | NC | no | yes |
| nanonets/Nanonets-OCR2-3B, OCR-s | 2025 | 3.75B | **No licence declared** on card | **Treat as No** until Nanonets confirms | `library/nanonets-ocr` 404 | no | no |

### 2.2 Prompts, output, positions, languages, memory
No model below returns per-word confidence. Surya (block confidence) and OCRia-nano (OCR confidence) do, both licence-excluded. Token logprobs from vLLM/llama.cpp/Ollama-native are the only proxy. Word-level boxes: NC for all; boxes where noted are block/line level.

| Model | Recommended prompt (from card) | Output | Boxes | Languages (card) | VRAM stated |
|---|---|---|---|---|---|
| GLM-OCR | `Text Recognition:` / `Table Recognition:` / `Formula Recognition:`; JSON-schema style prompt for extraction | text/Markdown; JSON for extraction. Layout needs their SDK (PP-DocLayoutV3) | not from model alone (NC) | zh,en,fr,es,ru,de,ja,ko | NC |
| DeepSeek-OCR(-2) | `<image>\nFree OCR.` or `<image>\n<\|grounding\|>Convert the document to markdown.` | Markdown/text | grounding mode yes; tag syntax NC | multilingual | NC |
| PaddleOCR-VL-1.8 | `OCR:`, `Table Recognition:`, `Formula Recognition:`, `Chart Recognition:`, `Spotting:`, `Seal Recognition:` | element-level; full pages via `paddleocr doc_parser` pipeline -> JSON + Markdown | Spotting and pipeline; exact schema NC | en,zh,multilingual | NC (benchmarks on A100 80GB) |
| LightOnOCR-3 | `""` = Markdown; `grounding` = labelled blocks | Markdown, tables HTML; `![label](x1,y1,x2,y2)` placeholders, 0–1000 normalised | yes, block | card metadata `en` only for 0.8B; 1B list NC | NC |
| MinerU2.5-Pro | via `mineru-vl-utils` `two_step_extract` (raw prompt NC) | content list -> `json2md` Markdown | yes (layout); schema NC | zh,en | NC |
| dots.mocr / dots.ocr | long layout prompt requesting bbox `[x1,y1,x2,y2]`, category, text, single JSON | JSON (Markdown/HTML/LaTeX inside) | yes, layout element | en,zh,multilingual | NC |
| olmOCR-2 | `build_no_anchoring_v4_yaml_prompt()` from `olmocr`; longest side 1288 px | Markdown with YAML front matter (NC from card text) | no | en | >= 12 GB (https://github.com/allenai/olmocr) |
| GOT-OCR 2.0 (hf) | no text prompt (processor only) | plain text (hf implementation); formatted mode exists | region input, not output (NC) | multilingual | NC |
| MiniCPM-OCR 1.0 | per-region prompts via `minicpm-ocr` SDK (layout = PP-DocLayoutV3) | JSON + Markdown | from layout stage | zh,en | NC |
| MiniCPM-V 4.7 | free prompt | text | no (NC) | NC | NC |
| Granite-Docling 258M | `Convert this page to docling.` | DocTags -> `docling_core` | yes (DocTags) | en | NC |
| Granite-Docling v2 | `<doclang>` | DocLang XML with type + bbox | yes | en,zh,ja,ko,ar,de,es,fr + more (12) | NC |
| Qwen3-VL / 3.5 / 3.8 / 4 | free prompt | text/Markdown/JSON as prompted | grounding capable in family; format NC | Qwen3-VL: 32 OCR languages; Qwen3.5: 201 | Qwen3-VL repo lists 2B/4B/30B-class BF16 5.75/13.17/133 GB rows (which rows map to which size: NC) (https://github.com/QwenLM/Qwen3-VL) |
| Gemma 4 / Muse Glimmer / Phi / InternVL / Llama | free prompt | text | no documented OCR boxes (NC) | Gemma 4 trained on 140+ | NC |
| Qianfan-OCR | `Parse this document to Markdown.`; `enable_thinking=True` adds layout | Markdown/JSON/HTML | yes via layout thinking | 192 claimed | NC |
| Xiaomi-OCR-0 | long "Extract all information from the main body..." prompt | Markdown, tables OTSL, LaTeX | NC | NC | NC |
| HunyuanOCR | task prompts (client `--task-type doc_parse, spotting_json, layout...`) | Markdown/HTML/LaTeX/JSON | spotting/layout modes | multilingual | NC |
| Nanonets-OCR2 | long "Extract the text ... Return the tables in html ..." | Markdown with `<img>`, `<signature>`, `<watermark>`, checkboxes | no | multilingual | NC |
| Chandra 2 | `prompt_type="ocr_layout"` via `chandra-ocr` | Markdown/HTML/JSON | yes | 90+ | 16 GB T4 (repo README) |
| OCRia-1 | system prompt = repo `prompt.txt`, no user text, thinking off | per card | yes (grounding) | en | NC |
| DT-OCR-1.0 | `Extract the text in the image.` | text | NC | en,zh | NC |

Also seen, not assessed: Surya layout models, Typhoon-OCR, Pulse Caspian-OCR-Mini, llamaindex others, PleIAs/Pleias-OCR, mistralai NemoChonk.

## 3. Download on demand (our repo ships no models)

### 3.1 Hugging Face mechanics
- Gating: of all models above only the two Llama repos are gated (`gated: manual`): user must accept the licence on the model page and use their own token (https://huggingface.co/docs/hub/models-gated). All others `gated: false` (token optional, but anonymous rate limits are lower: https://huggingface.co/docs/hub/rate-limits).
- Download (https://huggingface.co/docs/huggingface_hub/guides/download):
```python
snapshot_download(repo_id="zai-org/GLM-OCR",
    revision="2e85a62840ccac27daa451df36c736c4636b8628",   # full 40-char commit hash
    local_dir="/models/<tenant>/glm-ocr", token=user_token,
    allow_patterns=["*.safetensors","*.json","*.txt","*.jinja","*.model"])
```
`local_dir` creates `.cache/huggingface/` metadata used to skip unchanged files. `dry_run=True` lists files/sizes first. Pass the token per call; do not set a process-wide HF_TOKEN or `hf auth login` in a multi-tenant worker (our recommendation).
- Resume: the library writes `.incomplete` partial files and sends a Range request when resuming (source: https://github.com/huggingface/huggingface_hub/blob/main/src/huggingface_hub/file_download.py). A documented guarantee of resume across process restarts: NC.
- Pinning: pass the commit hash as `revision`. Get it from `GET /api/models/<id>` -> `sha`.
- Checksums: `GET /api/models/<id>/tree/<sha>?recursive=true` gives per file `oid` (git blob SHA-1) and, for LFS/Xet files, `lfs.oid` (SHA-256); the resolve response also has `X-Linked-ETag` = that value for large files. CLI: `hf cache verify <repo>` (https://huggingface.co/docs/huggingface_hub/guides/cli).
- Pickle: can execute code on load (https://huggingface.co/docs/hub/security-pickle). Allow safetensors/ONNX/GGUF only; exclude `*.bin *.pt *.pth *.pkl`.
- Remote code: `trust_remote_code=True` runs repo Python. Pin the revision, review the .py files, run the worker with no network egress and no tenant secrets. Pinning without review is not enough.

### 3.2 Per-model repo, gate, size, format, revision (HF API, 2027-01-01)
Total GB = whole repo at that commit (includes extra formats/draft folders; e.g. Llama 3.2 includes a duplicate `original/consolidated.pth`, SmolDocling includes ONNX). "py" = Python files in repo.

| Repo | gated | revision (commit) | total GB | safetensors GB | files | py |
|---|---|---|---|---|---|---|
| `OpenGVLab/InternVL3_5-8B` | False | `9bb6a56ad9cc69db95e2d4eeb15a52bbcac4ef79` | 17.07 | 17.06 | st=4 pickle=0 gguf=0 onnx=0 | 5 |
| `PaddlePaddle/PaddleOCR-VL-1.8` | False | `7ce6ff8e4aac449e61f6086641912161b09216ae` | 1.93 | 1.92 | st=1 pickle=0 gguf=0 onnx=0 | 4 |
| `Qwen/Qwen3-VL-8B-Instruct` | False | `0c351dd01ed87e9c1b53cbc748cba10e6187ff3b` | 17.55 | 17.53 | st=4 pickle=0 gguf=0 onnx=0 | 0 |
| `Qwen/Qwen3.5-4B` | False | `851bf6e806efd8d0a36b00ddf55e13ccb7b8cd0a` | 9.34 | 9.32 | st=2 pickle=0 gguf=0 onnx=0 | 0 |
| `Qwen/Qwen3.5-9B` | False | `c202236235762e1c871ad0ccb60c8ee5ba337b9a` | 19.33 | 19.31 | st=4 pickle=0 gguf=0 onnx=0 | 0 |
| `Qwen/Qwen3.8-27B` | False | `37561816e66b5b9153b1b64c10968c18c1e6f4a0` | 55.59 | 55.56 | st=18 pickle=0 gguf=0 onnx=0 | 0 |
| `Qwen/Qwen4-35B-A3B` | False | `c93e56b88723044caa5fb44d752795e41f7a0cc8` | 113.68 | 113.65 | st=33 pickle=0 gguf=0 onnx=0 | 4 |
| `allenai/olmOCR-2-7B-1025` | False | `7c6fa1611328bd17dbf5f3a07509d2b6fa2eba4e` | 16.60 | 16.58 | st=4 pickle=0 gguf=0 onnx=0 | 1 |
| `baidu/Qianfan-OCR` | False | `623bf5d20d446abdb36606aa4547cd0c18886fe5` | 9.50 | 9.48 | st=2 pickle=0 gguf=0 onnx=0 | 0 |
| `baidu/Unlimited-OCR-2` | False | `cb16b920ec2249c4b280f3aa67942e00b5099122` | 6.87 | 6.69 | st=2 pickle=0 gguf=0 onnx=0 | 10 |
| `baidu/Unlimited-OCR` | False | `17613a82366d5139300f00cf8984aef90dbfe57f` | 13.45 | 13.35 | st=2 pickle=0 gguf=0 onnx=0 | 5 |
| `datalab-to/chandra-ocr-2` | False | `f656dff3516a3ead1bb03bd8abc81ee76ad3170a` | 10.61 | 10.59 | st=1 pickle=0 gguf=0 onnx=0 | 0 |
| `datalab-to/indra-ocr` | False | `7b8dfd312a0da369f097a2a06972a7c3795c9236` | 0.13 | 0.01 | st=1 pickle=0 gguf=0 onnx=21 | 0 |
| `datalab-to/surya-ocr-2.5` | False | `4b3f4752bd4d40680afdf756f8fced3b3b55e714` | 1.40 | 1.38 | st=1 pickle=0 gguf=0 onnx=0 | 0 |
| `deepseek-ai/DeepSeek-OCR-2` | False | `aaa02f3811945a91062062994c5c4a3f4c0af2b0` | 6.79 | 6.78 | st=1 pickle=0 gguf=0 onnx=0 | 5 |
| `deepseek-ai/DeepSeek-OCR` | False | `9f30c71f441d010e5429c532364a86705536c53a` | 6.68 | 6.67 | st=1 pickle=0 gguf=0 onnx=0 | 5 |
| `docling-project/SmolDocling-256M-preview` | False | `015d2764e7052ac745834ae1e303a9aad99ee1f0` | 3.55 | 0.51 | st=1 pickle=0 gguf=0 onnx=24 | 1 |
| `dots-studio/dots.mocr` | False | `7c53434cd403d2e7f5f1d745eb2a2467a6473423` | 6.09 | 6.08 | st=2 pickle=0 gguf=0 onnx=0 | 3 |
| `dots-studio/dots.ocr` | False | `c0111ce6bc07803dbc267932ffef0ae3a51dc951` | 6.09 | 6.08 | st=2 pickle=0 gguf=0 onnx=0 | 4 |
| `google/gemma-4-12B-it` | False | `43c9d014b231474fa7212dbb48a762566c2b255d` | 23.95 | 23.92 | st=1 pickle=0 gguf=0 onnx=0 | 0 |
| `google/gemma-4-31B-it` | False | `842da3794eaa0b77d5f08bae87a17459d91ff475` | 62.58 | 62.55 | st=2 pickle=0 gguf=0 onnx=0 | 0 |
| `ibm-granite/granite-docling-258M` | False | `cfc93c2fafd4b19bc7ea2f4206d4579d0ab9de6a` | 0.53 | 0.52 | st=1 pickle=0 gguf=0 onnx=0 | 0 |
| `ibm-granite/granite-docling-v2-2b` | False | `1188de9c73d1944d15bbd03ea8691fffe9d1ac09` | 5.38 | 5.37 | st=1 pickle=0 gguf=0 onnx=0 | 0 |
| `ibm-granite/granite-vision-5.0-4b` | False | `3f336654d2c97e104c69039dbaa86aad50754069` | 8.00 | 7.99 | st=2 pickle=0 gguf=0 onnx=0 | 0 |
| `inclusionAI/DT-OCR-1.0` | False | `0ead0a95d2abedcd4de881472d21a8090984bef4` | 1.73 | 1.71 | st=1 pickle=0 gguf=0 onnx=0 | 0 |
| `jinaai/jina-ocr-v1` | False | `6d994f9cfab2f2b3fe32e3c1e3e100474005c2c9` | 6.76 | 6.74 | st=2 pickle=0 gguf=0 onnx=0 | 7 |
| `lightonai/LightOnOCR-3-0.8B` | False | `36d8636925327c671bd8e479c517a004f7566bd9` | 1.74 | 1.71 | st=1 pickle=0 gguf=0 onnx=0 | 0 |
| `lightonai/LightOnOCR-3-1B` | False | `23d544085c886bbdace647bcfab91203299417e2` | 2.02 | 2.01 | st=1 pickle=0 gguf=0 onnx=0 | 0 |
| `lightonai/LightOnOCR-3-4B` | False | `b71010f095dc3735de7ee6b9969bff8f8f50b39a` | 9.11 | 9.08 | st=1 pickle=0 gguf=0 onnx=0 | 0 |
| `llamaindex/OCRia-1` | False | `489f5fa8f63858545368b9aff44256bbea6e46bc` | 10.38 | 10.35 | st=1 pickle=0 gguf=0 onnx=0 | 48 |
| `llamaindex/OCRia-nano` | False | `10a92129ae8185c0b46404e72b6130b127465824` | 0.09 | 0.00 | st=0 pickle=1 tablenet_axial.bin gguf=0 onnx=11 | 0 |
| `meta-llama/Llama-3.2-11B-Vision-Instruct` | manual | `9eb2daaa8597bf192a8b0e73f848f3a102794df5` | 42.61 | 21.34 | st=5 pickle=1 original/consolidated.pth gguf=0 onnx=0 | 0 |
| `meta-llama/Llama-4-Scout-17B-16E-Instruct` | manual | `92f3b1597a195b523d8d9e5700e57e4fbb8f20d3` | 217.32 | 217.28 | st=50 pickle=0 gguf=0 onnx=0 | 0 |
| `meta-models/Muse-Glimmer-1.5-30B` | False | `4bc2b4050e6e7ea0d989131dbe55d7eb5b1a72aa` | 59.58 | 59.55 | st=12 pickle=0 gguf=0 onnx=0 | 0 |
| `microsoft/Phi-4-multimodal-instruct` | False | `93f923e1a7727d1c4f446756212d9d3e8fcc5d81` | 12.88 | 12.81 | st=5 pickle=0 gguf=0 onnx=0 | 8 |
| `microsoft/Phi-4-reasoning-vision-15B` | False | `c3e4fac79ddace21976ced56fbf1564b8bd8c89f` | 30.25 | 30.24 | st=7 pickle=0 gguf=0 onnx=0 | 3 |
| `nanonets/Nanonets-OCR-s` | False | `3baad182cc87c65a1861f0c30357d3467e978172` | 7.53 | 7.51 | st=2 pickle=0 gguf=0 onnx=0 | 0 |
| `nanonets/Nanonets-OCR2-3B` | False | `c3886ff00bb037ce7da24988c9eafaf1fe2bed72` | 7.53 | 7.51 | st=2 pickle=0 gguf=0 onnx=0 | 0 |
| `openbmb/MiniCPM-OCR-1.0` | False | `883ca368d17335b9ce5aa6fef4d000ef0684fcaa` | 2.62 | 2.60 | st=1 pickle=0 gguf=0 onnx=0 | 0 |
| `openbmb/MiniCPM-V-4.7-1B` | False | `ad9bf379feb71204c888b22923d63322452407f9` | 3.13 | 3.11 | st=1 pickle=0 gguf=0 onnx=0 | 0 |
| `openbmb/MiniCPM-V-4.7-35B-A3B` | False | `98e79ba972b586ac6146d3505771ce1467e199ba` | 70.45 | 70.43 | st=16 pickle=0 gguf=0 onnx=0 | 0 |
| `opendatalab/MinerU-4.5_models_torch` | False | `e5df960878a95c3798919616c0e3cf7d3e50fb59` | 0.41 | 0.35 | st=7 pickle=0 gguf=0 onnx=3 | 0 |
| `opendatalab/MinerU2.5-Pro-2605-1.2B` | False | `08aaea840498d49ce16247b6263196cf02814885` | 2.33 | 2.31 | st=1 pickle=0 gguf=0 onnx=0 | 0 |
| `stepfun-ai/GOT-OCR-2.0-hf` | False | `d3017ef2c2c1395888c8d635c5e0508bcb0ac78d` | 1.14 | 1.12 | st=1 pickle=0 gguf=0 onnx=0 | 0 |
| `tencent/HunyuanOCR` | False | `47644ecc4fc854efa4f505155158831f36773ee4` | 4.62 | 4.60 | st=6 pickle=0 gguf=0 onnx=0 | 1 |
| `xiaomi-research/Xiaomi-OCR-0` | False | `3ab3084483fcfa81f31d0ec033432e805b1286ac` | 1.77 | 1.75 | st=1 pickle=0 gguf=0 onnx=0 | 0 |
| `zai-org/GLM-OCR` | False | `2e85a62840ccac27daa451df36c736c4636b8628` | 2.66 | 2.65 | st=1 pickle=0 gguf=0 onnx=0 | 0 |

Notes: OCRia-nano ships `tablenet_axial.bin` (counted as pickle by extension; actual format NC). PaddleOCR-VL's card also offers a non-HF tar from paddle-model-ecology.bj.bcebos.com — use the HF repo so checksums/pinning apply. Pipeline models (GLM-OCR SDK, MiniCPM-OCR, PaddleOCR-VL, MinerU) need a second layout model download; its size/licence NOT assessed here.

### 3.3 Ollama model management (https://github.com/ollama/ollama/blob/main/docs/api.md)
- Pull: `POST /api/pull {"model":"glm-ocr:q8_0","stream":true}` -> NDJSON: `{"status":"pulling manifest"}`, then repeated `{"status":"pulling <digest>","digest":"...","total":N,"completed":M}` (`completed` may be absent), then `"verifying sha256 digest"`, `"writing manifest"`, `"removing any unused layers"`, `"success"`. Cancelled pulls resume; concurrent calls share progress.
- List: `GET /api/tags` -> `{"models":[{name,model,modified_at,size,digest,details:{format,family,parameter_size,quantization_level}}]}`.
- Delete: `DELETE /api/delete {"model":"..."}` -> 200, or 404.
- Digest: `digest` in /api/tags; equals SHA-256 of the registry manifest (checked: sha256 of https://registry.ollama.ai/v2/library/glm-ocr/manifests/latest = `89d735dd9c07…`, matching the short id on the tags page). The registry endpoint itself is not a documented API.
- **Pinning by digest: not supported as far as confirmed.** No API parameter; name parser accepts `@digest` syntax but its source says the digest check "has been removed as is planned to be added back"; registry fetch by `manifests/sha256:…` returned 404. Tags are mutable: pin by recording the digest after pull and refusing to run if /api/tags differs.
- Tag digests/sizes seen 2027-01-01 (https://ollama.com/<model>/tags): glm-ocr:latest 89d735dd9c07 2.7GB; deepseek-ocr 0e7b018b8a22 6.7GB; qwen3-vl (default) 9cf69da2b16d 6.2GB; qwen3.8 ef5241626449 18GB; qwen4 38658790d3d7 37GB; gemma4 (default listed) 009acb0d7fe1 6.6GB; llama3.2-vision 6f2f9757ae97 7.8GB; muse-glimmer de878ce33ad8 18GB; ibm/granite-docling c807e8d2c7e5 522MB; llamaindex/ocria-1 ca4b646e33e3 5.8GB.
- Ollama library is community-writable under user namespaces; allow-list exact names.
- One Ollama server has one model store with no tenants or auth: tenants cannot be isolated at the Ollama API.

### 3.4 Sharing one downloaded copy of a gated model between customers
**NOT CONFIRMED** that it is permitted. HF gating grants access per user account (request, accept, share name/email with the author) (https://huggingface.co/docs/hub/models-gated); the docs I read neither permit nor forbid a service serving user B from a copy fetched with user A's token. The Llama licences allow redistribution with conditions (copy of the agreement, "Built with Llama"), but acceptance and the EU restriction attach to the licensee. Recommendation: store gated weights per tenant, require each tenant's own token and accepted access, re-check access before use, or simply omit gated models (only Llama vision is gated, and it is not needed). Sharing one cache for non-gated MIT/Apache models is consistent with those licences (keep licence/NOTICE files).

## 4. OCR-specific security (recommendations, not vendor statements)
- Documents can carry prompt injection; treat model output as untrusted data (escape HTML tables before rendering; validate JSON; no tool calling).
- VLMs can hallucinate or silently skip text and give no confidence; say so in the UI.
- Send base64 bytes only; never pass customer URLs to an engine. Cap pixels, pages and `max_tokens` (repetition loops).
- Customer-supplied endpoint URLs (their Ollama/vLLM/LM Studio) are an SSRF vector for our backend: resolve and block private/metadata ranges, no redirects. A customer's `localhost` is unreachable from a hosted service; they need a public, authenticated endpoint or an on-prem agent.
- Never expose Ollama/vLLM/SGLang/llama.cpp directly; encrypt user tokens at rest and keep them out of logs.

## 5. Open items
Per-model VRAM (mostly unstated), exact release announcement dates, several Ollama tags (marked NC), HF Endpoints URL pattern/example, Ollama Cloud limits, grounding output syntax for DeepSeek/MinerU/Paddle, Llama licence files on HF (gated; read from meta-llama/llama-models on GitHub instead), Gemma 4 use-policy add-ons beyond the Apache-2.0 tag, dots NOTICE effect, layout-model dependencies.
