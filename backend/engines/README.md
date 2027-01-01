# Engines

Engines that are downloaded and run on the Foliotext server. Each has its own folder and its own
Python environment, because their libraries need versions that cannot be installed together.

```
engines/
  host.py            the program every engine runs inside
  rapidocr/
    pyproject.toml   what it needs
    uv.lock          exact versions, each with a fingerprint
    reader.py        how to start it and read one page
```

Nothing here is installed until someone enables the engine. It then goes to the data folder, never
into this repository.

An engine gets a page picture and returns text. It has no access to the database, to keys or to
other documents.

## Adding an engine

1. Create a folder with a `pyproject.toml`, then run `uv lock` in it.
2. Write `reader.py` with a `Reader` class that has `version`, `start()` and `read()`.
3. Describe it in `backend/app/modules/engines/catalogue/`.
4. Record a real run with `uv run foliotext prove-engine`. Until then the engine stays hidden.
