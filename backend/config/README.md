# Engine settings

Foliotext has one engine. Everything it can run is described here, in settings, not code.

| File | Holds |
|---|---|
| `engines/free.yaml` | OCR libraries and programs that run on this server |
| `engines/models.yaml` | Vision models at a provider, used with a person's own account |
| `engines/local.yaml` | Model servers people run themselves: Ollama, LM Studio, vLLM and others |
| `engines/cloud.yaml` | OCR services from Google, Microsoft, Amazon and others |
| `locks/` | Written by a command: exact versions and fingerprints of each library |

An entry says how to start the engine or reach the service, what to send, and where the text,
positions and confidence are in the answer. There are three ways to run one:

- `library`: a Python package, installed into its own folder when someone enables it
- `program`: a program already on the computer, such as Tesseract
- `web`: an address that takes a page and returns an answer

To add an engine, add an entry, then record a real run with `uv run foliotext prove-engine <id>
<page>`. Until that run exists, the engine is not offered to anyone.
