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
                                 or a paired computer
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

TrOCR and Kraken read one line at a time. `app/sandbox/line_engines.py` finds the lines for them first;
their models and versions are still in the settings.

A library's models are fetched when it is installed, with a network but without any document. Their
fingerprints are kept, and from then on the engine reads offline.

## A person's own computer

`foliotext connect` runs on that computer and uses the same engines and settings files. It asks the
website for pages, reads them with a model server there, and sends back that server's own answer.
Its engines are ordinary connections, so limits, choices and removal work the same. While the computer
is off, documents wait for up to a day.

## Payments

`app/modules/billing` is used only when the operator gives a Paddle key. It creates what is missing at
Paddle, and one function, fed by signed events, changes what an account may use.

## Stored keys

Each key is encrypted with its own AES-256-GCM key, which is sealed to the vault's X25519 public key.
Both steps are bound to the account, the connection, the provider, the address and the sign-in
method. Changing any of them in the database makes the key unreadable. Every opening is recorded.

Someone who takes over the API cannot read stored keys. They could start work with them, up to each
connection's monthly cap, and could catch new keys as they are typed in.

More in [security.md](security.md) and [pages.md](pages.md).

## When it grows

Add workers first, then API and website instances, which keep nothing themselves. Then a larger
PostgreSQL with a read replica. Move the queue out of PostgreSQL above roughly 100 jobs a second.
