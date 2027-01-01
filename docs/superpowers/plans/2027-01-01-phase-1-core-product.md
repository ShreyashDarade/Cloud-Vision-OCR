# Phase 1: Core Product Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** A person can sign up, upload a document, have every page inspected and read by RapidOCR, Tesseract or the file's own text, and view, search and export the result, on the website and through the API.

**Architecture:** One Python package run as API and worker, with Postgres as database and queue. Uploaded files are only ever opened in a throwaway sandbox process. A Next.js website talks to the API through one address.

**Tech Stack:** Python 3.11, uv, FastAPI, SQLAlchemy 2, psycopg 3, Alembic, pypdfium2, OpenCV, Pillow, argon2-cffi; Next.js, TypeScript, CSS; PostgreSQL 18.

**Spec:** `docs/superpowers/specs/2027-01-01-foliotext-product-design.md`

## Global Constraints

- No pytest, test suites or test scripts. Each task ends with a live check: run the app, call its real HTTP API or use the browser, read the response.
- No dummy or placeholder data. No invented claims.
- `.github/workflows/daily_commit.yml` and `.daily-logs/` are not touched.
- No keys, engines or models in the repository.
- No AGPL or GPL code imported. PDFs are read with pypdfium2.
- Logs never contain document text, file names, email addresses, credentials or tokens.
- Every query on personal data takes `user_id`. Someone else's id returns 404.
- Confidence and positions are `null` when an engine does not report them. Positions are 0 to 1 from the top left.
- Private mode is the default.
- Runs on Windows without Docker. Development data lives outside the OneDrive folder, in `%LOCALAPPDATA%\foliotext`.

## Review Focus

1. Password-protected, truncated or zero-page PDF: a clear message naming the problem, and no stuck job. (Task 4)
2. File whose name and content disagree, such as a PDF named `.png`: handled by content. (Task 3)
3. File names with non-Latin characters, quotes or line breaks: stored, shown and downloaded intact, with safe headers. (Task 3)
4. A page with no text at all: "No text found", never an error and never invented text. (Task 5)
5. Same email signed up twice, or in different letter case: one account, and the same public answer. (Task 2)

## Shared interfaces

```python
# foliotext/engines/contract.py
class Box(BaseModel): x0: float; y0: float; x1: float; y1: float          # 0..1, top left origin
class Word(BaseModel): text: str; confidence: float | None; box: Box | None
class Line(BaseModel): text: str; confidence: float | None; box: Box | None; words: list[Word]
class Table(BaseModel): box: Box | None; rows: list[list[str]]
class PageReading(BaseModel):
    text: str; markdown: str | None; confidence: float | None; language: str | None
    lines: list[Line]; tables: list[Table]; flags: list[str]; usage: dict[str, float]
class EngineDescriptor(BaseModel):     # section 9.1 of the spec
    id: str; name: str; family: str; runs_on: str; licence: Licence; needs: Needs
    abilities: Abilities; input: InputRules; credentials: list[CredentialField]
    data_handling: DataHandling; links: list[Link]; summary: str
class EngineFailure(Exception): code: str; message: str; temporary: bool; retry_after: float | None

# foliotext/inspection/contract.py
PageKind = Literal["blank","damaged_text","scanned_ocr","scanned","photographed","mixed","outlined","digital","unsure"]
class PageInspection(BaseModel):
    number: int; kind: PageKind; reason: str; source_dpi: float | None
    width_pt: float; height_pt: float; rotation: int; hidden_text: str | None
    digital_lines: list[Line]; image_regions: list[Box]

# foliotext/platform/sandbox.py
def run_in_sandbox(task: str, request: dict, files: dict[str, Path], *, seconds: int, memory_mb: int) -> SandboxOutput

# foliotext/platform/jobs.py
def enqueue(session, kind: str, payload: dict, run_after: datetime | None = None) -> UUID
def claim(session, kinds: list[str]) -> Job | None        # FOR UPDATE SKIP LOCKED, 2 minute lock

# foliotext/platform/storage.py
class Storage(Protocol): put(key, path) ; open(key) -> BinaryIO ; delete(key) ; delete_prefix(prefix)
```

## Tasks

### Task 1: Foundation

**Files:** Create `backend/pyproject.toml`, `backend/migrations/`, `backend/foliotext/platform/{settings,database,jobs,storage,logging,rate_limits,errors,mail}.py`, `backend/foliotext/http/{app,security,health}.py`, `backend/foliotext/cli/main.py`, `.env.example`. Remove `src/`, `run.py`, `requirements.txt`, old `Dockerfile` and `docker-compose.yml` once their parts have moved.

**Produces:** the platform interfaces above; commands `foliotext migrate | api | worker | start`; error shape `{"error": {"code","message","request_id"}}`.

- [ ] Settings validated at start. `FOLIOTEXT_MODE` is `private` or `public`. Public requires mail, operator name and contact.
- [ ] All tables from spec 12.1 that phase 1 uses, in one migration.
- [ ] Live check: fresh database, `migrate`, `start`, then `/health/live` and `/health/ready` return 200. Stop Postgres and `/health/ready` returns 503. A missing setting stops the process with its name.
- [ ] Commit.

### Task 2: Accounts

**Files:** Create `backend/foliotext/accounts/{models,repository,service,routes,schemas,passwords,setup_code}.py`, `backend/foliotext/api_keys/`.

**Produces:** `current_user(request) -> User` (session only), `current_principal(request) -> Principal` (session or key); all account endpoints in spec 12.4; invitations.

- [ ] First account on a private instance needs the printed setup code. Others need an invitation.
- [ ] Rules from spec 11.3: Argon2id, 12 to 128 characters typed twice, breach check, `__Host-` cookie, 7 day idle and 30 day total, single-use links of 24 hours and 30 minutes, same answer for known and unknown addresses, growing delays.
- [ ] Creating an API key needs the password. Reset ends sessions and revokes keys.
- [ ] Live check over HTTP: the whole path including wrong password, reused link, expired session, foreign Origin, email in different letter case, and throttling. Mail read from a local mailbox folder when SMTP is not set on a private instance.
- [ ] Commit.

### Task 3: Documents

**Files:** Create `backend/foliotext/documents/{models,repository,service,routes,schemas,file_types,link_import}.py`.

**Produces:** upload, link import, list, search, get, delete; document states `waiting, inspecting, reading, ready, partly_ready, failed`.

- [ ] Type from content. 50 MB a file, 100 files an upload. File and job saved together. `Idempotency-Key` honoured.
- [ ] Link import: HTTPS, resolved address checked and connected to, every redirect checked, size limit, no private or metadata addresses.
- [ ] Live check: each format, a PDF named `.png`, an oversized file, a text file, a name with quotes and Hindi characters, `https://` links to `127.0.0.1`, `169.254.169.254` and a redirect to them. Second account gets 404.
- [ ] Commit.

### Task 4: Sandbox and page inspection

**Files:** Create `backend/foliotext/platform/sandbox.py`, `backend/foliotext/sandbox_tasks/{entry,inspect,render}.py`, `backend/foliotext/inspection/{contract,classify,corrections,resolution}.py`.

- [ ] Windows: separate process in a Job Object with memory and time limits, empty environment, own temporary folder. Linux: the same plus no network and a read-only file system.
- [ ] Classification table, corrections and resolution rules from spec section 10.
- [ ] Live check: real digital PDF, scan, phone photo, mixed PDF, rotated page, blank page, password-protected PDF, truncated PDF. Each shows the right kind and reason, or a clear message.
- [ ] Commit.

### Task 5: Reading

**Files:** Create `backend/foliotext/engines/{contract,registry,runtime}.py`, `backend/foliotext/engines/catalogue/{rapidocr,tesseract}.py`, `engine-runtimes/onnx/`, `backend/foliotext/recognition/{models,repository,service,merge,quality}.py`, `backend/foliotext/worker/`.

**Produces:** `plan_run(document, engine_id, settings) -> Run`, `read_page(run, page) -> PageReading`; runs and results endpoints.

- [ ] Digital pages use the file's text. Mixed pages merge by position. Hidden text is flagged and left out.
- [ ] Jobs resume at the first unfinished page. A page is counted once.
- [ ] Engines are installed on demand into `%LOCALAPPDATA%\foliotext\engines` from a list locked by hash.
- [ ] Live check: read each sample with both engines, kill the worker mid-document and see it finish, run again and see the earlier result reused.
- [ ] Commit.

### Task 6: Exports

**Files:** Create `backend/foliotext/exports/{text,markdown,json_export,hocr,searchable_pdf,routes}.py`.

- [ ] All five formats, escaping every value placed in hOCR.
- [ ] Live check: open each file. Select and search text in the PDF, including Hindi.
- [ ] Commit.

### Task 7: Website foundation and account pages

**Files:** Create `web/` with `app/(public)`, `app/(account)`, `components`, `lib`, `DESIGN.md`.

- [ ] Look set with design-taste-frontend, software page type.
- [ ] Landing, security, privacy, terms, API reference, sign up, confirm, sign in, forgot, reset, invitation, 404 and error pages. Google and Microsoft buttons disabled and labelled "Coming soon".
- [ ] Live check in the browser at 1440, 768, 390 and 320 wide, and by keyboard.
- [ ] Commit.

### Task 8: Workspace

**Files:** Create `web/app/(workspace)/{documents,engines,usage,api-keys,settings}`.

- [ ] Documents, upload with options, result page with page image beside text and highlights, run again, compare runs, export, engines with evidence, API keys, settings, delete account.
- [ ] Live check in the browser: the full path in the spec's acceptance items 1, 2, 3, 6, 9, 10 and 12, as far as phase 1 covers them.
- [ ] Commit.

### Task 9: Delivery

**Files:** Create `deploy/{backend.Dockerfile,web.Dockerfile,compose.yaml,Caddyfile}`, `.github/workflows/checks.yml`, `LICENSE`, `README.md`, `docs/{architecture,operations,security}.md`.

- [ ] README written from commands that were actually run.
- [ ] Live check: follow the README from a fresh clone in a new folder until a document is read.
- [ ] Commit.

## After phase 1

Phases 2 to 6 each get a plan like this one when they start, so each one builds on code that exists.
