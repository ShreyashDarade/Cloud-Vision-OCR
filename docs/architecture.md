# How Foliotext works

```
Browser or program
      |
   Caddy  ------- /api ------>  API  ------> PostgreSQL: accounts, documents, text, queue
      |                          |                ^
   Website                       v                |
                          File storage <---- Worker: inspects and reads pages
                                 ^            |
                                 |            v
                                 +------ Sandbox: opens files, runs engines
                                 |
                                 +------ Caller: the only part that can open stored keys
                                              |
                                              v
                                   Google, OpenAI, Ollama ...
```

## Programs

| Program | Does | Never has |
|---|---|---|
| API | Answers the website and other programs | The vault's private key |
| Worker | Inspects documents, runs free engines, sends mail, installs engines | The vault's private key |
| Caller | Reads pages with connected accounts, checks connections | Work that needs no key |
| Sandbox | Opens uploaded files and runs engines, one process for each document | Database, keys, other documents. On Linux, also no network |

The worker and the caller take jobs from a PostgreSQL table with `FOR UPDATE SKIP LOCKED`. A document
and its job are saved together. A job lock lasts two minutes and is renewed while work goes on, so
another worker continues after a crash. Each page is saved and counted once.

## From file to text

1. **Upload.** The type comes from the content. The file, its record and its job are saved.
2. **Inspect.** Each page is measured and given a type: digital, scanned, photographed, mixed and so
   on. The rules are in `app/modules/inspection/classify.py`.
3. **Read.** Digital pages use their own text. The others are corrected, drawn and read.
4. **Check.** Hidden text is left out and flagged. Vision models are compared with a plain engine.
5. **Export.** Text, Markdown, JSON, hOCR or a searchable PDF.

## One engine

`app/modules/engines/engine.py` has one way in. `backend/config/engines` says what to run and how to
understand the answer. There are three ways to run something: a Python `library` in its own folder, a
`program` on the computer, or a `web` address. Adding an engine means adding an entry and recording a
real run.

## Stored keys

Each key is encrypted with its own AES-256-GCM key, which is sealed to the vault's X25519 public key.
Both steps are bound to the account, the connection, the provider, the address and the sign-in
method. Changing any of them in the database makes the key unreadable. Every opening is recorded.

Someone who takes over the API cannot read stored keys. They could start work with them, up to each
connection's monthly cap, and could catch new keys as they are typed in.

## When it grows

Add workers first, then API and website instances, which keep nothing themselves. Then a larger
PostgreSQL with a read replica. Move the queue out of PostgreSQL above roughly 100 jobs a second.
