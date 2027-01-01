from foliotext.modules.engines.contract import (
    Abilities,
    DataHandling,
    EngineDescriptor,
    InputRules,
    Licence,
    Link,
    Needs,
)

RAPIDOCR = EngineDescriptor(
    id="rapidocr",
    name="RapidOCR",
    maker="RapidAI",
    family="neural",
    runs_on="instance",
    summary="A fast neural reader for printed text. A good first choice for scans and photos.",
    licence=Licence(
        kind="open",
        code="Apache-2.0",
        models="Apache-2.0",
        version="Apache-2.0",
        url="https://github.com/RapidAI/RapidOCR/blob/main/python/MODEL_LICENSES.md",
    ),
    needs=Needs(memory_mb=2048, systems=["windows", "linux", "mac"], download_mb=180),
    abilities=Abilities(
        positions="word",
        confidence=True,
        handwriting="limited",
        languages="Chinese, English and other languages in Latin letters",
    ),
    input=InputRules(dpi=200, longest_side=4200),
    data_handling=DataHandling(
        leaves_instance=False,
        where="Runs on this Foliotext instance.",
        kept="Nothing outside your document.",
        training="Never.",
    ),
    links=[
        Link(
            title="Source code", url="https://github.com/RapidAI/RapidOCR", checked_on="2027-01-01"
        ),
        Link(
            title="Documentation",
            url="https://rapidai.github.io/RapidOCRDocs/",
            checked_on="2027-01-01",
        ),
    ],
    limits=[
        "Does not find tables.",
        "Needs another engine for Hindi, Arabic and other non-Latin scripts except Chinese.",
    ],
)
