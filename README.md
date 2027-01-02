# Foliotext: open-source OCR with a choice of engines

Foliotext is a free, self-hosted OCR app. It turns scans, photos and PDFs into text you can search, copy
and export, with the engine you choose: Tesseract, PaddleOCR, docTR, EasyOCR, Docling, Ollama, OpenAI,
Gemini and 11 more. It runs on your own computer or server.

![The landing page: filmed fire under the words "Document reader with a choice of OCR engines"](docs/screenshots/landing.jpg)

**On this page:** [A tour in pictures](#a-tour-in-pictures) ·
[Engines](#engines) ·
[Run it on one computer](#run-it-on-one-computer) ·
[Run it on a server](#run-it-on-a-server) ·
[Use your own computer's models](#use-the-models-on-your-own-computer) ·
[Use it from your programs](#use-it-from-your-own-programs) ·
[Where things are](#where-things-are) ·
[Commands](#commands) ·
[Limits](#limits-worth-knowing) ·
[Help out](#help-out)

- **Every page is checked first.** Digital pages keep their own text. Scans and photos are turned,
  straightened and drawn at the size the chosen engine reads best.
- **One engine, many readers.** Free OCR libraries, vision models, cloud services and your own
  Ollama all run through the same code. Each is an entry in a settings file.
- **Proof before offer.** An engine is listed only after it has read a real page. The request, the
  answer and the text, mistakes included, are shown.
- **Your keys stay sealed.** Keys to other services are encrypted as they arrive. Only one separate
  process can open them.

## A tour in pictures

The names in bold are the links you see in the app. The pictures show a real account with public-domain
documents.

### 1. Create your account

Open `/sign-up`. The first account on a new server needs the setup code that the backend prints. After that,
people join with an invitation link from **Settings**.
Google and Microsoft sign-in are shown, but not built yet.

![The sign-up page](docs/screenshots/sign-up.jpg)

### 2. Turn on an engine: **Engines**

Free engines have an **Enable** button: accept the licence and the server downloads the engine. Engines
that need an account have **Connect**, where you paste your own key. One computer with Ollama can be paired
with **Connect a computer**.

![The Engines page in the workspace](docs/screenshots/engines.jpg)

### 3. Add a document: **Documents**

Drop files anywhere on the page, or paste a link. Pick an engine, or leave it on Automatic. The search box
looks through the text of every document.

![The Documents page](docs/screenshots/documents.jpg)

![Choosing an engine and how the page is prepared](docs/screenshots/upload.jpg)

### 4. Check the result: open a document

The page is on the left and its text on the right. Point at a line to see where it stands on the page.
**Read again** tries another engine and then compares the two. **Export** saves the result as plain text,
Markdown, JSON, hOCR or a searchable PDF.

![A document with its page and its text side by side](docs/screenshots/document.jpg)

### 5. Compare the engines: **Compare engines**, on the public site

Every engine has a page with the record of a real run, its licence, its limits and where your pages go.

![The proof page of one engine](docs/screenshots/engine-proof.jpg)

### 6. Keep an eye on it: **Usage**, **API keys**, **Settings**

| Page | What you do there |
|---|---|
| **Usage** | See this month's pages for each engine, and the space your documents take |
| **API keys** | Create and revoke keys for your own programs |
| **Settings** | Change your email and password, choose when documents are deleted, see where you are signed in, invite people, delete your account |

![The Usage page](docs/screenshots/usage.jpg)

## Engines

19 engines are ready, each with the record of a real run on a real page:

- **Free, on your server:** RapidOCR, Tesseract, PaddleOCR, OnnxTR, docTR, EasyOCR, Kraken, TrOCR,
  and the frameworks Docling, PP-StructureV3, MinerU and Marker
- **On your own computer:** Ollama, with any vision model it runs
- **With your own account:** OpenAI, Gemini, Groq, OpenRouter, Azure Document Intelligence, OCR.space

Another 30 are described in the settings and hidden until someone with an account records a run. Their
addresses, sign-in and requests follow the official documentation:

- **OCR services:** Mistral OCR, Google Cloud Vision, Google Document AI, Amazon Textract, Azure Content
  Understanding, LlamaParse, Reducto, Mathpix, Upstage, Datalab, LandingAI, Unstructured, Mindee, Cohere
  Parse, Veryfi, Nanonets
- **AI models:** Claude, Mistral, Hugging Face, Together AI, Fireworks AI, Qwen, Azure OpenAI, Amazon
  Bedrock, Vertex AI, Grok, Cloudflare Workers AI, NVIDIA
- **Your own:** LM Studio, and any server with the common chat format

## Run it on one computer

You need [Python 3.11](https://www.python.org/), [uv](https://docs.astral.sh/uv/),
[Node.js 22](https://nodejs.org/), [PostgreSQL 16 or newer](https://www.postgresql.org/) and
[Liquibase 4.33](https://github.com/liquibase/liquibase/releases/tag/v4.33.0) with Java.
[Tesseract](https://tesseract-ocr.github.io/tessdoc/Installation.html) is optional.

1. Create an empty database called `foliotext`.
2. Copy `.env.example` to `.env` and set `FOLIOTEXT_DATABASE_URL`.
3. Start the backend:

   ```
   cd backend
   uv sync
   uv run foliotext migrate
   uv run foliotext start
   ```

   It prints a **setup code** for the first account.
4. In a second terminal, start the website:

   ```
   cd web
   npm ci
   npm run build
   npm start
   ```
5. Open <http://localhost:3000/sign-up>, enter the setup code, and enable an engine.

While changing the website, use `npm run dev` in place of the last two commands.

## Run it on a server

With Docker, set `POSTGRES_PASSWORD`, `FOLIOTEXT_SITE` (your domain) and `FOLIOTEXT_PUBLIC_URL`
(`https://` and your domain) in `.env`, then:

```
docker compose -f deploy/compose.yaml --env-file .env up -d --build
docker compose -f deploy/compose.yaml logs api | grep "Setup code"
```

Caddy gets the certificate. See [docs/operations.md](docs/operations.md) for backups, updates and
opening a server to the public.

## Use the models on your own computer

When Foliotext runs on a server, your own computer can read pages for it with Ollama, LM Studio or
another model server. On that computer, with uv installed:

```
uv tool install --python 3.11 --editable ./backend
foliotext connect pair https://your-server CODE
foliotext connect allow ollama
foliotext connect run
```

The code comes from the website: **Engines**, then **Connect a computer**. This needs no database.

## Use it from your own programs

Every action is in the [API](web/app/(public)/developers/page.tsx), described on the website under
**API**. For Python, LangChain, LlamaIndex and Haystack see [integrations](integrations/README.md).

## Charge for it

Payments are off. To turn them on, copy `plans.example.yaml` to `plans.yaml`, write your plans, and set
`FOLIOTEXT_PADDLE_API_KEY`. `uv run foliotext payments` creates everything at Paddle and lists what is
left for you to do.

## Where things are

```
backend/
  app/
    api/         addresses, errors, security headers
    core/        settings, database, queue, sandbox, storage, mail
    modules/     accounts, documents, inspection, engines, connections, connectors, recognition,
                 exports, billing
    connector/   the part that runs on a person's own computer
    sandbox/     the only code that opens uploaded files
    worker/      background work
    main.py      the API program
    cli.py       the foliotext command
  config/        every engine, described in settings
  database/      Liquibase changes, one file per table
web/             the website and workspace
integrations/    reading documents from Python, LangChain, LlamaIndex and Haystack
deploy/          Docker files
docs/            how it works, how to run it, where the engine facts come from
```

## Commands

| Command, in `backend/` | What it does |
|---|---|
| `uv run foliotext start` | Runs the API, the worker and the caller together |
| `uv run foliotext api`, `worker`, `caller` | Runs one of them |
| `uv run foliotext migrate` | Creates or updates the tables. `--undo 1` takes back the last change |
| `uv run foliotext connect ...` | Lets a website use the models on this computer |
| `uv run foliotext payments` | Sets up Paddle with your key and plans |
| `uv run foliotext vault new-key` | Replaces the vault key and seals every stored key again |
| `uv run foliotext lock-engine <id>` | Writes the exact versions of an engine's packages |
| `uv run foliotext prove-engine <id> <page>` | Runs an engine on a real page and keeps the record |

## Limits worth knowing

- OCR makes mistakes, and vision models can add words that were never there. Foliotext compares them
  with a plain engine and marks differences. It cannot catch everything.
- On Windows, the process that opens files has time and memory limits but can still reach the
  network. Run a public server on Linux, where it cannot.
- Google and Microsoft sign-in are not built yet. The buttons say "Coming soon".
- No outside firm has audited this software. What it protects, and what it does not, is in
  [docs/security.md](docs/security.md).

## Help out

The most useful thing you can add is a real run of one of the 30 engines nobody has recorded yet.
[CONTRIBUTING.md](CONTRIBUTING.md) shows how.

## Licence

[MIT](LICENSE), except the fire footage in `web/public/fire` ([Mixkit](web/public/fire/LICENCE.md))
and the page images, which are in the public domain. Each engine and model has its own licence,
shown before you enable it.
