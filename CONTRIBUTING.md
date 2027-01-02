# Helping with Foliotext

Set the project up first: [Run it on one computer](README.md#run-it-on-one-computer).

## Record a run of an engine

About 30 engines are described in [backend/config/engines](backend/config/engines) but hidden, because
nobody with an account has run them yet. One real page is enough to change that.

1. Choose a page that anyone may publish, such as one in the public domain. The first 600 characters
   of its text go into the repository. Never use a private document.
2. Find the engine's entry and note the names under `credentials`. Put your own in a JSON file outside
   the repository, for example `{"api_key": "..."}`.
3. Run the engine from `backend/`:

   ```
   uv run foliotext prove-engine mistral_ocr page.jpg --source "Title, year, public domain, link" --secret-file ../../keys.json
   ```

   Your provider may charge you for the page.
4. Read the new file in `backend/app/modules/engines/evidence`. Check that it holds no key, then open a
   pull request with it. Leave the mistakes in the text as they are.

If the service answers with an error, its entry may be out of date. Correct it from the official
documentation and link to the page you used.

## Add an engine

Most engines need only an entry in the settings, not code. See [backend/config](backend/config/README.md).
It is offered once it has a recorded run.

## Change the code

- [docs/architecture.md](docs/architecture.md) explains how the parts fit together.
- Try the change in the running app, and say in the pull request what you did and what you saw.
- Before you open it, run `uv run ruff check app` and `uv run ruff format --check app` in `backend/`, and
  `npx tsc --noEmit` and `npx eslint .` in `web/`. GitHub runs them again, and starts the whole system.

## Report a problem

[Open an issue](https://github.com/ShreyashDarade/foliotext-ocr/issues) with the engine, the kind of page
and what you expected. Do not attach private documents or keys.
