# Foliotext: product and system design

Status: draft 3, for owner approval. Reviewed for gaps and security, with the findings worked in.
Date: 2027-01-01

Items marked **[owner]** were decided by the project owner. Items marked **[call]** were filled in by the designer and can be changed. Facts about engines come from the research listed in section 15. Nothing in that research has been run yet.

## 1. Intent

Foliotext is an open project **[owner]**: one place to read any document with any OCR engine. A person signs in, connects their own accounts or enables free engines, uploads a document, and gets text they can search, copy and export.

It is built to product quality, with accounts, a real backend and optional payments, as a worked example that others can run and learn from. It is not being sold **[owner]**.

It is for anyone with any kind of document **[owner]**.

### Goals

- **Every engine, one way of working** **[owner]**: classical OCR, neural OCR, vision models, cloud services and document frameworks, free and paid, under any licence.
- **The person's own credentials** **[owner]**. The repository contains no keys, engines or models. Engines and models download from their official source after someone enables them.
- **Evidence for every engine** **[owner]**: how a request is sent, what comes back, and a real run.
- **Automatic page handling** **[owner]**: recognise digital, scanned and photographed pages, and choose the path, corrections and resolution.
- A complete path with no dead ends, from the landing page to sign-out.
- Clear folders and file names, no `run.py`, and a new README **[owner]**.

### Not in this version

- Working Google and Microsoft sign-in. The buttons are shown, disabled, and labelled "Coming soon" **[owner]**.
- Teams, two-factor sign-in, an admin website, annual plans **[call]**.
- Training or fine-tuning models **[call]**.

### What would make this a failure

- Dummy data, placeholder text, or a control that does nothing **[owner]**. The two "Coming soon" buttons are the only exception.
- An engine shown as working without one real successful run **[owner]**.
- One person seeing another's documents or credentials.
- Text invented by a model presented as if it were read from the page.
- A generic, AI-looking interface **[owner]**.

## 2. Constraints

- **Testing:** no pytest, test suites or test scripts **[owner]**. Every change is checked by running the real app through the browser and its HTTP API.
- **The daily commit workflow stays** **[owner]**. `.github/workflows/daily_commit.yml` and `.daily-logs/` are not touched. Work happens on a branch kept up to date with `main`.
- **The repository stays public** **[owner]**, under the MIT licence **[call: the README already promises it, and it suits an open project]**.
- **Development machine:** Windows 11, Python 3.11, Node 22, PostgreSQL 18, 32 GB memory, no NVIDIA graphics card, no Docker. The core runs there without Docker. Engines that need Linux or a graphics card are tested elsewhere, and stay hidden until they are.

## 3. Approaches considered

| | Approach | Trade-off |
|---|---|---|
| **A** | Next.js website, FastAPI backend, separate worker, Postgres | More processes. Best interface, and all data stays with whoever runs it. |
| B | One Python app that also renders pages | Simplest to run. Live progress and the document viewer are harder to do well. |
| C | A, with sign-in outsourced | Cheap social login. Identities and fees sit with a third party. |

**Picked: A [owner].**

For engines, three options were weighed **[call]**:

| | Approach | Trade-off |
|---|---|---|
| **1** | One contract, with each group of engines in its own isolated environment | More set-up per group. Conflicting libraries never meet, and unsafe model code is contained. |
| 2 | Install every engine in one environment | Impossible. Published requirements conflict, for example between `haystack-ai` and `marker-pdf`, and between Kraken and current transformers. |
| 3 | Route models through LiteLLM | Less code. Rejected: releases 1.82.7 and 1.82.8 contained credential-stealing malware, and the project has 67 published advisories, 7 critical. |

**Picked: 1.**

## 4. What exists today and what happens to it

| Today | Finding (from reading the code) | In Foliotext |
|---|---|---|
| OpenCV clean-up steps | Worth keeping | Kept, and chosen per page automatically |
| Google Vision client | Retries never run. The rate limiter and circuit breaker are rebuilt on every request. | Becomes one engine adapter, with shared retry and rate control |
| Response parser | Joins words with spaces. Reports 100% confidence when it has none. | Uses the breaks Google reports. Missing confidence is "not reported". |
| Cache | Ignores language and mode, and is shared by everyone | Keyed on account, content, engine, version and settings |
| Jobs | In memory, lost on restart. Reading a finished batch should fail. | Stored in Postgres, resumable page by page |
| Endpoints | No authentication, including clearing the cache | Session or API key required |
| Streamlit app, `run.py`, URL stub | | Replaced and removed |
| Command line tool | Works on local files | Kept as `foliotext extract` |

## 5. Ways to run it

The same code supports two modes, set by the operator.

| | Private instance | Public instance |
|---|---|---|
| Who | One person or organisation, on their own machine or server. **The default.** | Open sign-up on the internet |
| Accounts | The first account needs a one-time setup code printed at first start. Others join by invitation. | Anyone can sign up |
| Email server | Optional. Without one, invitations and resets are links the owner creates. | Required |
| Limits on pages, storage and parallel work | Optional | Required, with fair turns between accounts |
| Amazon access | Role, or an access key limited to Textract and Bedrock | Role with an external ID only |
| Restricted-licence engines | Can run on the instance | Only on the person's own computer, through the connector |
| OpenAI keys | Can be stored on the instance | Only in the connector |
| Operator name, contact, terms and privacy details | Optional | Required, or the app refuses to start |

**Why the difference [call]:** being non-commercial settles many licences but not all. The Surya licence, for example, bars anyone offering a service that competes with its maker, paid or free. OpenAI's agreement (3.3(g)) says customers will not "transfer API keys from, to, or with a third party". On a private instance there is no third party and no service to others. On a public one there is.

**Mode rules are checked every time something is used,** not only when it is saved. Switching a private instance to public turns off stored OpenAI keys, restricted engines and private server addresses at start, and lists them for the owner.

## 6. Requirements

### Functional

1. **Accounts:** sign up, confirm email, sign in, sign out, sign out everywhere, reset and change password, change email, delete account.
2. **Engines:** browse, read the evidence, connect credentials, enable and download, set a default, disable, remove.
3. **Documents:** PNG, JPEG, TIFF, BMP, GIF, WEBP and PDF, as one file, many files or a link.
4. **Automatic page handling**, with every choice visible and changeable.
5. **Results:** page beside text, word highlights where positions exist, tables, search, and running the same page again with another engine to compare.
6. **Exports:** text, Markdown, JSON, hOCR, searchable PDF.
7. **Connector:** use engines on the person's own computer.
8. **API** covering points 2 to 6, with personal keys.
9. **Optional payments** through Paddle.
10. **Automatic deletion** after a chosen number of days.

### Non-functional targets **[call]**

| Target | Value |
|---|---|
| Availability, redundant setup | 99.9% a month |
| Availability, one server | No promise. The documentation says it is a single point of failure. |
| API response, excluding uploads | 95% under 300 ms |
| Digital page, upload to text | 95% under 3 s when the queue is empty |
| Accepted document lost when a process crashes | None. Loss of the whole server is covered by the backup row. |
| Backup loss window / restore time | 24 h / 4 h on one server; 5 min / 1 h redundant |

### Capacity estimate

Planning assumption for a busy public instance: 10,000 accounts, 1,000 active a day, 20 pages each.

- **Pages:** 20,000 a day, 0.23 a second on average, 1.2 a second at 5x peak.
- **Local engines:** at an assumed 3 to 5 seconds a page on a CPU, peak needs 4 to 6 pages in parallel. The real figure is measured in phase 1 and replaces this one.
- **Provider calls:** mostly waiting. One worker can hold dozens open, limited by each person's own quota.
- **API traffic:** about 12 requests a second at peak. One Postgres server is enough.
- **Storage:** about 1 MB a page gives 20 GB a day, so files go to object storage and not the database.
- **Model files:** from about 30 MB (RapidOCR) to tens of GB for large vision models. Downloads have a disk quota and a size shown in advance.

## 7. High-level design

```
   Browser            API client             Person's own computer
      |                   |                  +---------------------------+
      +---------+---------+                  | Foliotext connector       |
                v                            |  keys in the OS keychain  |
        Caddy (HTTPS, routing)               |  Ollama, LM Studio, vLLM  |
          |              |                   |  restricted engines       |
     pages v             v /api  <---outbound HTTPS only---+              |
       Next.js        FastAPI                +---------------------------+
                         |  (can lock credentials, cannot open them)
              +----------+-----------+
              v                      v
          Postgres              File storage
     accounts, documents,     originals, page images,
     runs, jobs, sealed       layouts, exports
     credentials
              ^                      ^
              +----------+-----------+
                         |
                   Orchestrator worker
              inspects pages, plans, records
                 |                    |
                 v                    v
         Engine runtimes        Provider caller
       one per group, no        opens credentials,
       network, no secrets      approved hosts only
       (ONNX, Torch, Paddle,          |
        frameworks)                   v
                 ^             Google, Microsoft, Amazon,
                 |             OpenAI, Anthropic, Mistral,
           Model store         Hugging Face, OpenRouter ...
         verified files
                 ^
            Downloader
      official sources only
```

**Why it is split this way**

- **Uploaded files and model code are both treated as hostile.** Opening a PDF or image, and running an engine, happen in a sandbox with no network, credentials, database or other documents. Each document gets a fresh sandbox with a read-only file system, so nothing survives to see the next person's pages. Everything a sandbox returns is checked before use.
- **The provider caller is a separate process with its own secret.** Only it can open a credential. A break-in at the API cannot read stored credentials. It could still start work with them, so the caller enforces each connection's caps itself, and it could capture credentials typed in while the break-in lasts.
- **Only the downloader writes model files.** Sandboxes read them.
- **Sandboxes need containers or Linux isolation.** On Windows without containers, a sandbox is only a separate restricted process, so engines that run code from model files are refused there. Engines using safe formats, such as RapidOCR and Tesseract, work.
- **Postgres is the queue.** A document and its job are saved in one transaction. Move to a dedicated queue above roughly 100 jobs a second.
- **No Redis at first.** Add it when rate-limit writes become a measurable share of database load.

**Scaling path:** more workers, then more API and web instances (neither holds state), then a larger Postgres with a read replica, then partitioning pages by account.

## 8. Repository layout

```
backend/
  pyproject.toml
  migrations/
  foliotext/
    accounts/        sign-up, sessions, passwords, email confirmation
    documents/       upload, link import, search, deletion
    inspection/      page type, corrections, resolution, routing
    engines/
      contract.py    what every engine accepts and returns
      catalogue/     one descriptor per engine: licence, needs, limits, evidence
      providers/     adapters for hosted services
      runtime.py     talks to isolated engine runtimes
      downloads.py   model downloads and checks
    recognition/     runs, merging, cross-checks
    credentials/     sealed storage, connection checks
    connectors/      pairing and job delivery
    exports/
    billing/         optional: plans, usage, provider interface, Paddle
    api_keys/
    platform/        settings, database, jobs, storage, email, logging, limits
    http/            app assembly, errors, security headers, health
    worker/
    cli/
engine-runtimes/     one folder per group, each with its own locked requirements
connector/           the program people run on their own computer
web/
  app/(public)/      landing, engines, API reference, security, privacy, terms
  app/(account)/     sign-up, sign-in, confirm email, reset password
  app/(workspace)/   documents, engines, connections, usage, API keys, settings
deploy/              Dockerfiles, compose file, Caddyfile
docs/                architecture, operations, security, engine evidence, decisions
```

- Feature folders hold `routes.py`, `service.py`, `repository.py`, `models.py`, `schemas.py` as needed.
- A feature calls another feature's service, never its tables. `platform/` never imports a feature.
- Adding an engine means adding a descriptor and an adapter. Nothing else changes.

| Task | Command |
|---|---|
| Whole system in containers | `docker compose -f deploy/compose.yaml up` |
| Database changes | `uv run foliotext migrate` |
| Backend, all parts together on one machine | `uv run foliotext start` |
| Backend, separately | `uv run foliotext api`, `worker`, `caller` |
| Website | `npm run dev` in `web/` |
| OCR on local files | `uv run foliotext extract <paths>` |

## 9. Engines

### 9.1 The contract

Every engine is described the same way:

| Part | Content |
|---|---|
| Identity | id, name, family, version, official links |
| Where it runs | on the instance, at a provider, on the connector |
| Licence | code licence, model licence, class: open, attribution, non-commercial, restricted, undeclared |
| Needs | memory, graphics card, operating system, download size |
| Abilities | positions (word, line, block, none), confidence, tables, handwriting, languages |
| Input rules | preferred resolution, size limits, colour, whether corrections help or hurt |
| Credentials | the fields needed, how they are checked, smallest permission |
| Data handling | whether pages leave the instance, retention, training |

Every engine returns the same result: pages, blocks, lines, words and tables, with positions as 0 to 1 from the top left and confidence as 0 to 1. Pages are sent one at a time as images, even to engines that accept whole PDFs, so hidden PDF text never reaches a model. Anything an engine does not provide is **empty, never estimated**. The adapter handles each engine's own units, such as Textract's 0 to 100 confidence or Azure's inches.

### 9.2 Catalogue

All of these are included **[owner]**. Each stays hidden until one real run of that version succeeds **[owner]**. The maintainer makes that run and its evidence is stored in the repository, so a new installation shows the same engines. Connecting an account also checks that person's own credentials.

| Family | Engines |
|---|---|
| **Classical and neural OCR** | Tesseract, RapidOCR, PaddleOCR, docTR, OnnxTR, EasyOCR, TrOCR, Kraken, Surya, Calamari, MMOCR, keras-ocr, OpenOCR, ocrs |
| **Open vision models** | GLM-OCR, DeepSeek-OCR, PaddleOCR-VL, LightOnOCR, MiniCPM-OCR, MiniCPM-V, olmOCR, MinerU model, dots.ocr, Granite-Docling, SmolDocling, GOT-OCR, Qwen vision, Gemma, InternVL, Phi vision, Llama vision, HunyuanOCR, Chandra, OCRia, jina-ocr, Nanonets-OCR, Qianfan-OCR, Unlimited-OCR, Xiaomi-OCR, DT-OCR |
| **Ways to run open models** | Ollama, LM Studio, vLLM, SGLang, llama.cpp, Hugging Face Inference Endpoints, Hugging Face Inference Providers, Ollama Cloud |
| **Paid vision models** | OpenAI, Anthropic Claude, Google Gemini, Vertex AI, Mistral, Azure OpenAI, Amazon Bedrock, xAI, Cohere, Groq, Together, Fireworks, OpenRouter, Alibaba Qwen, NVIDIA, DeepInfra |
| **Cloud OCR services** | Google Cloud Vision, Google Document AI, Azure Document Intelligence, Azure Content Understanding, Azure AI Vision Read (closes 2028-09-25), Amazon Textract, Mistral OCR, Upstage, OCR.space, Mathpix, Adobe PDF Extract, Mindee, Nanonets, Veryfi, ABBYY Vantage |
| **Document frameworks** | Docling, PP-StructureV3, MinerU, Marker, Unstructured, olmOCR toolkit, Chunkr, PyMuPDF4LLM; paid: LlamaParse, Reducto, Extend, Unstructured API |

- **LangChain, LlamaIndex and Haystack** do not read documents themselves. They call engines like these. Foliotext offers loaders for them that use its API.
- **No product called "Atelier OCR" was found.**
- **Newer engines** are added the same way.

### 9.3 Licences

The person sees the licence and accepts it before a download starts. The acceptance is recorded with the licence version.

| Class | Examples | Rule |
|---|---|---|
| Open | RapidOCR, Tesseract, GLM-OCR, Qwen, Docling | No limits |
| Attribution | MinerU | The interface shows that MinerU is used |
| Non-commercial | jina-ocr | Labelled. Turned off if the operator switches payments on. |
| Restricted | Surya, Chandra, Marker, OCRia, Llama vision, HunyuanOCR | Private instance or connector only. Conditions shown, such as the EU exclusion. |
| Undeclared | Nanonets-OCR; docTR, OnnxTR, EasyOCR and some TrOCR models until a model licence is found | Private instance or connector only, with a warning that no model licence was published |

Copyleft engines (Calamari, PyMuPDF4LLM, Chunkr) run as separate programs and are never imported into Foliotext's own code.

### 9.4 Downloads

- **Enable** installs both the engine's packages, from a list locked by hash, and its models. Nothing is bundled in the repository. RapidOCR's own package already contains its three small default models.
- **Who can enable:** the owner on a private instance. On a public one, the operator approves the list, and anyone can then enable an approved engine for themselves. Only the operator can remove shared files.
- The repository has a manifest entry for each model: official source, exact revision, file sizes and SHA-256. Files that do not match are deleted and the engine stays off. Libraries never fetch models themselves. Ollama cannot fix a tag to an exact version, so its fingerprint is recorded after download and compared before every run.
- safetensors and ONNX are preferred. Formats that can run code (EasyOCR's files) and models with their own code (DeepSeek-OCR, dots.ocr) are marked, and only ever run in an isolated runtime.
- People choose from the catalogue. They cannot enter an arbitrary model name on a public instance.
- Open models are stored once and shared, since they hold no personal data. Models that need an individual licence acceptance are stored per account.
- Progress, size, disk quota and cancellation are shown. After the download, the engine runs offline.

### 9.5 Evidence

Each engine has a public page generated from its descriptor and its recorded runs:

- a real request and response, with credentials removed
- the official documentation links and the date they were checked
- the sample document, output, time taken and engine version of the last successful run
- licence, needs, data handling and known limits

The sample documents are public-domain scans with their source credited. An engine whose check fails after an update is hidden again until it passes.

## 10. Automatic page handling

Decided for **each page**, since one file can mix types.

```
page -> inspect -> classify -> choose path -> correct -> set resolution -> engine -> quality check
```

Checked in this order. The numbers are starting values, some borrowed from published tools. No tested industry standard was found, so they are adjusted on real documents in phase 1 and kept in `docs/engines/page-handling.md`.

| Page type | Signs | Path |
|---|---|---|
| Blank | No text, and ink on under about 0.1% of a small render | Skip, say so, never send to a model |
| Damaged text | Over 3% of characters unmapped or nonsense, or the text does not match what is drawn | Ignore the text layer, OCR at 300 DPI |
| Scanned with earlier OCR | An image covers 80% or more, and over 90% of the text is invisible | OCR again, keep the old text for comparison |
| Scanned | An image covers 80% or more, and under 50 visible characters | Straighten if needed, OCR |
| Photographed | As scanned, plus a score from camera data, page outline, perspective and uneven light | Turn, flatten, OCR |
| Mixed | 10 or more good characters, plus images over about 5% of the page with no text of their own | Keep the text, OCR only the images, merge by position |
| Outlined text | Almost no characters, little image, many drawn shapes, ink present | Render at 400 DPI, OCR |
| Digital | 10 or more good characters and no ink outside the text | Use the file's own text. No engine, no cost. |
| Unsure | Anything else, or an error | OCR the whole page and mark it |

"Does not match what is drawn" means comparing where the text layer claims characters with where there is ink on a small render. It needs no engine.

**Corrections**

| Correction | Used for | Skipped when |
|---|---|---|
| Camera orientation tag | Every image | Never |
| Turn by 90, 180 or 270 degrees | Every engine | The direction is uncertain |
| Straighten | Classical engines | The angle is tiny |
| Flatten perspective | Photos | No clear page outline, or a flat scan |
| Uncurl | Photos of curved pages | Flat scans and digital pages, where it does harm |
| Remove noise or shadow, black and white | Classical engines only | Cloud services and vision models, faint text, stamps, accents |

Cloud services and vision models get the original with only its direction fixed, unless a real run shows that a correction helps. The untouched original is always kept.

**Resolution**

- Real resolution = image pixels ÷ (size on the page in points ÷ 72).
- Pages are rendered at their real resolution, kept between 200 and 400 DPI, then reduced to the engine's own limit. Enlarging adds no detail, so it is used only to reach an engine's smallest readable text height.
- Each descriptor holds the engine's limits. Examples:

| Engine | Setting |
|---|---|
| Tesseract | 300 DPI, 400 for small text |
| RapidOCR | Its default shrinks an A4 page at 300 DPI to about 170, so the limit is raised or the page is split into tiles |
| PaddleOCR | 200 to 300 DPI, with its automatic uncurling off for flat pages |
| Google Vision, Azure, Textract | Original size within their limits |
| Claude, OpenAI, Gemini | Worked out from the chosen model's pixel limit |
| Mistral OCR | Pages sent as images when print is small, because it reads PDFs at about 1,024 pixels |

- **Dense pages too large for an engine** are split into overlapping tiles and joined by position, for engines that return positions.
- **Everything is shown:** page type, reason, corrections, resolution. Each can be overridden and the page run again.

**Quality check**

- A page is flagged when confidence is low, output is cut off or repeating, or a comparison with a local engine finds more than about 10% missing or 15% extra text. Numbers are compared exactly.
- At most two retries, using only engines the person has enabled.
- These levels are starting values too. No validated ones were found.

### Choosing an engine

- The person picks an engine per upload or sets a default. With "Automatic", Foliotext picks from **engines that person has enabled**, by script, handwriting, tables and page type.
- It never sends a page to a paid provider the person did not choose, and never falls back from a local engine to an outside one without permission.

## 11. Security

### 11.1 Credentials

- **Sealed on arrival.** The API encrypts a credential with a public key. Only the provider caller holds the private key. The account, credential id, provider, exact address and sign-in method are sealed inside with it and checked on opening. A stored value cannot be moved to another account or pointed at another server.
- **Never shown again.** The interface shows the provider, a label and the last four characters.
- **Checked before use** with the cheapest official call. Some providers answer their model list without a key (OpenRouter, Hugging Face, Ollama), so those use a call that really needs one.
- **Short-lived access is preferred:**

| Provider | Access |
|---|---|
| Amazon (Textract, Bedrock) | A role in the person's account with an external ID that the caller derives from the account id, so it cannot be swapped. Access keys only on a private instance. |
| OpenRouter | Its official connect flow, with optional spending limit and expiry |
| Google | Service account key limited to one role. Only the `service_account` type is accepted, and its addresses are checked. New Google organisations block these keys by default, and the page explains that. |
| Azure | Resource key and endpoint, limited to the exact address endings of Azure's AI services, not Microsoft domains in general |
| Others | API key, with advice to create one only for Foliotext and set a spending limit |

- **Credentials are never forwarded** across a redirect or to a follow-up address that fails the same check.
- **Provider defaults are overridden:** no fallback to another paid service, no stored requests (`store: false`), OpenRouter data collection denied, and Ollama's `:cloud` models hidden unless chosen as Ollama Cloud.
- **Creating a connection, API key or connector needs the current password** and sends an email. A password reset ends sessions and revokes API keys and connectors.
- **Removal is immediate**, and the person is told to revoke the key at the provider too.
- **ChatGPT, Claude and Gemini consumer subscriptions are not accepted.** Their API keys are.

### 11.2 AI security

Based on the OWASP Top 10 for LLM applications.

| Risk | What Foliotext does |
|---|---|
| **Instructions hidden in a document** | No reliable way to prevent this exists, so the model is given nothing to misuse: no tools, browsing, credentials or other documents. One page per call. |
| **Hidden text** | Text that is invisible on the page is compared with what is drawn and flagged. It is left out of the text and every export unless the person asks for it, so it cannot reach their own AI tools. Invisible characters are removed and the removal is recorded. |
| **Invented or missing text** | Vision-model output is labelled as AI-read. When a free local engine is enabled, it reads the same page and differences are highlighted, with numbers compared exactly. Only non-generative engines are used for this. If none ran, or the script is unsupported, the page says "Not cross-checked". Cut-off, refused and repeating answers are detected and never shown as complete. |
| **Unsafe output** | Shown as text. Markdown and HTML tables are sanitised, with no remote images, scripts or automatic links. Spreadsheet formulas are neutralised. |
| **Runaway cost** | An estimate before large jobs where the price is known, a page cap per job, a monthly cap per connection, limited output length and limited retries. |
| **Poisoned models or packages** | Exact versions, file fingerprints, isolated runtimes, no network. |
| **Data leaving unnoticed** | Each engine states where pages go and whether they may be used for training. Textract's opt-out and Gemini's free-tier training are shown before connecting. |

### 11.3 Accounts

- **Passwords:** Argon2id, 12 to 128 characters, typed twice, checked against known breaches by sending only five characters of a hash.
- **Sessions:** random token in a `__Host-` cookie (HttpOnly, Secure, SameSite=Lax), stored only as a hash. Ends after 7 idle days or 30 in total. A password change ends the others.
- **Email links:** single use. Confirmation lasts 24 hours, reset 30 minutes. A button press is needed, so mail scanners cannot use them up.
- **No account discovery:** the same answer whether or not an address exists.
- **Guessing:** limits per address and per IP with growing delays, and no permanent lockout.
- **Sensitive changes** need the current password.
- **Every query on personal data takes the account id.** Someone else's id returns 404.

### 11.4 Platform

- **Outgoing calls:** providers by approved host. Addresses typed by people (link import, own model server) must be HTTPS on a public instance, resolve to public networks, connect to the address that was checked, and have every redirect checked again. Private addresses are allowed only for model servers the owner approves on a private instance, never for link import. Addresses that hand out cloud machine credentials are always blocked.
- **Hostile files:** PDFs and images are opened in the same sandbox as engines, with time and memory limits. File type comes from content.
- **Cross-site requests:** SameSite cookies plus an Origin check.
- **Headers:** strict content security policy, HSTS, no framing.
- **Logs** never contain document text, file names, email addresses, credentials or tokens.
- **Files** have no public links.
- **Updates:** locked dependencies, automated vulnerability and secret scanning on each push.

### 11.5 Connector

- Connects outwards only. Nothing on the person's computer is opened to the internet.
- Pairs by typing a code from the signed-in website into the connector, never the other way round, so nobody can be tricked into approving a stranger's connector. Its token is stored in the system keychain and can be revoked from the website.
- Receives only its owner's pages, and only for engines its owner enabled.
- Cannot be told to run a command. It accepts one kind of job: read this page with this engine.
- Does not trust the website blindly. The allowed engines, server addresses and model list live in the connector and can only be changed on that computer.
- Engines run in their own sandbox and cannot read the connector's keys. The same rule applies as on a server: without containers, engines that run code from model files are refused.
- Reaches Ollama on the same computer only, because Ollama has no password by default.

## 12. Low-level design

### 12.1 Data model

Ids are UUIDv7. Times are UTC. Every personal row carries `user_id`.

| Table | Main columns |
|---|---|
| `users`, `invitations`, `sessions`, `email_tokens`, `api_keys`, `security_events` | As described in 11.3. Only hashes of secrets are stored. API keys list the connections they may use. |
| `connections` | provider, label, sealed credential, key version, last four, status, checked_at, monthly cap |
| `connectors` | name, token_hash, version, last_seen_at, engines offered, revoked_at |
| `engine_installs` | engine, version, scope, status, progress, licence accepted at and version |
| `engine_checks` | engine, version, sample, succeeded, duration, evidence key, checked_at |
| `documents` | batch_id, filename, content_hash, media_type, size, page_count, status, delete_after |
| `pages` | document_id, number, kind, kind_reason, source_dpi, width, height, image key |
| `runs` | document_id, engine, engine version, connection or connector, settings, status |
| `page_results` | run_id, page_id, text, confidence, language, layout key, corrections, resolution, flags, provider usage, error. Unique (run_id, page_id). Full-text index. |
| `jobs` | kind, payload, status, attempts, run_after, locked_until. Never holds a credential. |
| `usage_entries` | document page, run, period. Unique, so a page cannot be counted twice. |
| `subscriptions`, `billing_events`, `billing_catalog` | Used only when payments are on |
| `rate_limits` | key, window, count |

### 12.2 Reading a document

```
upload  -> check type and size -> save -> [document + job in one transaction] -> 202
inspect -> sandbox -> page types, corrections, resolution
plan    -> digital pages done from the file's text
           other pages -> one task per page for the chosen engine
read    -> runtime | provider caller | connector -> normalised result
check   -> cut-off, repetition, hidden text, comparison -> flags
save    -> result + usage in one transaction -> document ready, partly ready or failed
```

- **Limits:** 50 MB and 500 pages a file, 100 files an upload, 75 million pixels a page. Operators can change them.
- **Retries:** temporary errors only, 4 attempts, growing randomised delays, respecting `Retry-After`. Wrong credentials stop the run at once and mark the connection.
- **Each connection has its own rate and failure state,** so one person's exhausted quota does not slow others.
- **Crash recovery:** locks last 2 minutes and are renewed. Another worker continues from the first unfinished page. A provider call interrupted by a crash may be repeated, and charged twice by the provider. The documentation says so.
- **Repeat uploads** with the same engine, version and settings reuse the earlier result within the same account.
- **Connector offline:** its jobs wait, shown as "Waiting for your computer", and expire after 24 hours.
- **Searchable PDF** needs word positions. For engines without them, a local engine supplies positions and the chosen engine supplies the text. Words that cannot be matched are placed by line, and the export says so.

### 12.3 Hosted model adapters

| Adapter | Covers |
|---|---|
| OpenAI-style chat | OpenAI, Azure OpenAI, Mistral chat, Groq, Together, Fireworks, OpenRouter, Qwen, Hugging Face, Ollama, LM Studio, vLLM, SGLang, llama.cpp, NVIDIA, DeepInfra |
| Own adapter each | Anthropic, Gemini and Vertex, Bedrock, Cohere, xAI, Mistral OCR, and each cloud OCR service |

Model names are read from the provider's live list where there is one, and never fixed in code.

### 12.4 API

Base path `/api/v1`. Errors share one shape: `{"error": {"code", "message", "request_id"}}`.

| Area | Endpoints |
|---|---|
| Account | `/auth/sign-up`, `/confirm-email`, `/sign-in`, `/sign-out`, `/forgot-password`, `/reset-password`; `/account`, `/account/sessions` |
| Engines | `GET /engines`, `GET /engines/{id}`, `POST` and `DELETE /engines/{id}/install` |
| Connections | `GET`, `POST /connections`, `POST /connections/{id}/check`, `PATCH`, `DELETE /connections/{id}`, `/connections/openrouter/start` and `/callback` |
| Connectors | `POST /connectors/pair`, `GET`, `DELETE /connectors/{id}`; job delivery on a separate token |
| Documents | `POST /documents`, `POST /documents/from-link`, `GET /documents`, `GET`, `DELETE /documents/{id}` |
| Runs | `POST /documents/{id}/runs`, `GET /runs/{id}`, `POST /runs/{id}/cancel` |
| Results | `GET /runs/{id}/pages/{n}`, page image, original, `GET /runs/{id}/export?format=` |
| Usage and billing | `GET /usage`; billing endpoints exist only when payments are on |
| Operations | `/health/live`, `/health/ready`; `/metrics` on an internal port |

Personal API keys reach documents, runs, results and the engine list. They use free engines only, unless a connection is granted to that key. They never reach connection, billing or account settings.

### 12.5 Optional payments

- **Off unless the operator adds Paddle credentials** **[owner]**. With payments off, no prices or checkout appear, and the operator can set a monthly page limit per account or none on a private instance.
- **Self-configuring** **[owner]**: the app checks the key, detects sandbox or live from it, creates missing products and prices from a plans file, and registers the webhook. Steps Paddle only allows in its dashboard are listed by the health check until done.
- Paddle is the one adapter built. `billing/provider.py` is the interface for others.
- **The webhook handler is the only code that changes a plan.** A daily comparison with Paddle feeds missed events through that same code.
- **Failed renewal:** the plan stays active while Paddle retries, and ends when Paddle reports it cancelled or paused. **Upgrade:** immediate, charged pro rata, with the new limit less pages already used. **Downgrade or cancel:** at period end. **Refund or chargeback:** returns to Free.
- The example plans file holds no prices. The operator writes them.

## 13. Interface

The look is set with the design-taste-frontend skill (software page type) and recorded in `web/DESIGN.md`, shared by public, account and workspace pages.

```
Landing --> Sign up --> Confirm email --> Engines: pick a first one --> Upload --> Result
   |                                          |
   +--> Sign in --> Forgot / reset            +--> free: Enable, download, ready
   +--> Engine pages with evidence            +--> paid: connect, checked, ready
   +--> API reference, security, privacy      +--> own computer: pair connector, ready
```

Engines page:

```
+---------------------------------------------------------------------+
| Engines      [All] [Free] [Paid] [My computer]      Search engines  |
+---------------------------------------------------------------------+
| RapidOCR            Ready          Free, runs here       [Default]  |
| Tesseract           Not enabled    Free, language files  [Enable]   |
| Google Cloud Vision Connected      Your key ...4f2a      [Manage]   |
| Claude              Not connected  Your API key          [Connect]  |
| DeepSeek-OCR        Needs a GPU    On your computer      [Set up]   |
+---------------------------------------------------------------------+
```

Result page:

```
+---------------------------------------------------------------------+
| < Documents   lease.pdf   Ready   12 pages    [Run again] [Export v] |
+------+-----------------------------+--------------------------------+
| 1 D  |                             |  RapidOCR v | Claude           |
| 2 S  |        page image           |                                |
| 3 P  |  (highlights where the      |  recognised text               |
| 4 S  |   engine gives positions)   |  [2 passages differ]           |
|      |                             |  Scanned, 300 DPI, straightened |
+------+-----------------------------+--------------------------------+
  D digital   S scanned   P photographed
```

- The landing page shows a public-domain document read by Foliotext itself, with its true output.
- Loading, empty, error and no-access states are designed for every page.
- WCAG 2.2 AA, full keyboard use, reduced motion respected, from 320 px wide.
- No invented claims, customers or numbers.

## 14. Operations and delivery

- **Settings** are validated at start. A missing required value stops the process with its name.
- **Logs** are JSON, with a request id carried into jobs.
- **Metrics:** requests, errors and duration; queue depth and age; pages by type, engine and outcome; provider errors; downloads; connector status.
- **Alerts:** oldest job over 5 minutes; over 5% of pages failing in 10 minutes; over 1% server errors in 5 minutes; not ready for 2 minutes.
- **Deployment:** migrations first and compatible with the previous release, instances replaced one at a time once ready, rollback by redeploying the previous image.
- **Two documented setups:** one server with nightly backups, and a redundant one with two or more of each process, managed Postgres with a standby, and a managed bucket.
- **Checks on each push:** formatting, linting, types, dependency and secret scanning, image builds, and starting the stack until ready. No test suite.

### Order of work

This is several projects sharing one design. Each phase ends with something usable, checked live, and gets its own plan.

| Phase | Result |
|---|---|
| **1. Core product** | Landing page, accounts, both modes, sandbox, documents, automatic page handling, RapidOCR and Tesseract, results, exports, API keys, new README, old app removed |
| **2. Connect your own accounts** | Provider caller, sealed credentials, the OpenAI-style adapter, Claude, Gemini, Mistral OCR, OpenRouter, Google Vision and Document AI, Azure Document Intelligence, Textract, Bedrock |
| **3. More free engines** | Downloader, a runtime for each group, PaddleOCR, docTR, OnnxTR, EasyOCR, TrOCR, Docling, PP-StructureV3, Unstructured |
| **4. Your own computer** | Connector, Ollama, LM Studio, vLLM, own model servers, Hugging Face endpoints, open vision models, restricted-licence engines |
| **5. Everything else** | Remaining services, frameworks and unmaintained engines, loaders for LangChain, LlamaIndex and Haystack |
| **6. Optional payments** | Paddle |

### Acceptance: checked by using the running product

1. Sign up with a real address, confirm, sign in, reset the password, sign out everywhere.
2. Read a digital PDF, a scan, a phone photo, a mixed PDF, handwriting, a non-English page and a link. Check each page's type and resolution.
3. Export every format. Search and select text in the PDF.
4. Connect a real credential, run it, remove it, and confirm that it no longer works.
5. Enable a free engine, watch it download, run it with the network off. Alter a model file and confirm it is refused.
6. Stop a worker mid-document and see it finish with each page counted once.
7. Upload documents with hidden instructions and hidden text, and confirm they are flagged and change nothing else.
8. Try each attack from the security review: a changed provider address, a stolen API key, a stranger's connector code, a private-to-public switch, a sandbox trying to reach the network.
9. With two accounts, try to reach each other's documents, connections and connectors. Every attempt returns 404.
10. Try internal addresses in link import and model server settings. Every attempt is refused on a public instance.
11. Search the logs, database and job records for a known credential and known document text. Neither appears where it should not.
12. Delete a document and an account, and confirm that rows and files are gone.
13. Walk every page at desktop and phone widths and by keyboard.

Each engine also needs its own successful run before it appears. Paid ones need a key, which the owner supplies in a local file, never in chat. Engines that need a graphics card or Linux need a suitable machine. Without those, the adapter is built from official documentation and stays hidden.

## 15. Sources and open points

Research notes cover free engines, open vision models, hosted models, cloud services with frameworks, and page detection. They move to `docs/engines/research/` with their links once the design is approved.

Checked directly against the original source: the licences of the 47 Hugging Face models (as declared there), the Surya, MinerU, RapidOCR, PaddleOCR and Docling licence files, EasyOCR's file loading, LiteLLM's advisories, OpenAI's agreement, the AWS training opt-out, and the Azure Vision retirement date.

Still open, settled in the phase that needs it:

- Exact request and response for Azure Content Understanding, ABBYY, Chunkr cloud and xAI.
- Whether providers other than OpenAI restrict storing a person's key on a public instance. Google's API terms say credentials are "intended to be used by you".
- Model licences for docTR, OnnxTR and EasyOCR, treated as undeclared until found.
- Real speed and memory use, measured and not estimated.

## 16. Left to the builder

Library choices within these constraints, exact wording, component structure, index tuning, and the visual system within section 13.
