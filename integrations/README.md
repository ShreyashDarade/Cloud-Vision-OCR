# Foliotext in your own programs

`pip install ./integrations`, or copy `foliotext_reader.py` into your project. Create an API key on
your Foliotext website under **API keys**.

```python
from foliotext_reader import Foliotext, haystack_converter, langchain_loader, llamaindex_reader

reader = Foliotext("https://your-server", key="ft_...", languages=["en"])

for page in reader.read("contract.pdf"):
    print(page.number, page.confidence, page.text)

documents = langchain_loader(reader, "contract.pdf").load()  # LangChain
documents = llamaindex_reader(reader).load_data("contract.pdf")  # LlamaIndex
documents = haystack_converter(reader).run(sources=["contract.pdf"])  # Haystack
```

Each page becomes one document, with its file, page number, engine and confidence. Give
`engine="openai", connection_id="..."` to use a paid connection that your key is allowed to use.
