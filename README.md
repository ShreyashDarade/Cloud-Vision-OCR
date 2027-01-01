# Foliotext

Foliotext turns scans, photos and PDFs into text you can search, copy and export, with the OCR
engine you choose. It runs on your own computer or server.

- **Every page is checked first.** Digital pages keep their own text. Scans and photos are turned,
  straightened and drawn at the size the chosen engine reads best.
- **One engine, many readers.** Free OCR libraries, vision models, cloud services and your own
  Ollama all run through the same code. Each is an entry in a settings file.
- **Proof before offer.** An engine is listed only after it has read a real page. The request, the
  answer and the text, mistakes included, are shown.
- **Your keys stay sealed.** Keys to other services are encrypted as they arrive. Only one separate
  process can open them.

## Engines

Ready, each with a recorded run: **RapidOCR, Tesseract, OnnxTR** and **Ollama**.

Described in the settings, and hidden until someone with an account records a run: OpenAI, Claude,
Gemini, Mistral, Mistral OCR, OpenRouter, Groq, Together AI, Fireworks AI, Hugging Face, Qwen, Azure
OpenAI, Google Cloud Vision, Azure Document Intelligence, Amazon Textract, OCR.space, LM Studio, and
any server that speaks the common chat format. PaddleOCR and EasyOCR wait for a run on Linux.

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

## Where things are

```
backend/
  app/
    api/         addresses, errors, security headers
    core/        settings, database, queue, sandbox, storage, mail
    modules/     accounts, documents, inspection, engines, connections, recognition, exports
    sandbox/     the only code that opens uploaded files
    worker/      background work
    main.py      the API program
    cli.py       the foliotext command
  config/        every engine, described in settings
  database/      Liquibase changes, one file per table
web/             the website and workspace
deploy/          Docker files
docs/            how it works, how to run it, where the engine facts come from
```

## Commands

| Command, in `backend/` | What it does |
|---|---|
| `uv run foliotext start` | Runs the API, the worker and the caller together |
| `uv run foliotext api`, `worker`, `caller` | Runs one of them |
| `uv run foliotext migrate` | Creates or updates the tables. `--undo 1` takes back the last change |
| `uv run foliotext vault new-key` | Replaces the vault key and seals every stored key again |
| `uv run foliotext lock-engine <id>` | Writes the exact versions of an engine's packages |
| `uv run foliotext prove-engine <id> <page>` | Runs an engine on a real page and keeps the record |

## Limits worth knowing

- OCR makes mistakes, and vision models can add words that were never there. Foliotext compares them
  with a plain engine and marks differences. It cannot catch everything.
- On Windows, the process that opens files has time and memory limits but can still reach the
  network. Run a public server on Linux, where it cannot.
- Google and Microsoft sign-in are not built yet. The buttons say "Coming soon".
- No outside firm has audited this software.

## Licence

[MIT](LICENSE), except the fire footage in `web/public/fire` ([Mixkit](web/public/fire/LICENCE.md))
and the page images, which are in the public domain. Each engine and model has its own licence,
shown before you enable it.
