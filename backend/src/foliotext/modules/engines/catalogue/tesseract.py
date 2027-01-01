from foliotext.modules.engines.contract import (
    Abilities,
    DataHandling,
    EngineDescriptor,
    InputRules,
    Licence,
    Link,
    Needs,
)

TESSERACT = EngineDescriptor(
    id="tesseract",
    name="Tesseract",
    maker="Tesseract contributors",
    family="classical",
    runs_on="instance",
    summary="The long-standing open reader for clean printed pages, in more than 100 languages.",
    licence=Licence(
        kind="open",
        code="Apache-2.0",
        models="Apache-2.0",
        version="Apache-2.0",
        url="https://github.com/tesseract-ocr/tesseract/blob/main/LICENSE",
    ),
    needs=Needs(
        memory_mb=1024,
        systems=["windows", "linux", "mac"],
        program="The Tesseract program, installed on the computer that runs Foliotext",
    ),
    abilities=Abilities(
        positions="word",
        confidence=True,
        handwriting="no",
        languages="More than 100. The ones installed here are listed when it is enabled.",
    ),
    input=InputRules(dpi=300, longest_side=7000, clean_up=True),
    data_handling=DataHandling(
        leaves_instance=False,
        where="Runs on this Foliotext instance.",
        kept="Nothing outside your document.",
        training="Never.",
    ),
    links=[
        Link(
            title="Source code",
            url="https://github.com/tesseract-ocr/tesseract",
            checked_on="2027-01-01",
        ),
        Link(
            title="Improving quality",
            url="https://tesseract-ocr.github.io/tessdoc/ImproveQuality.html",
            checked_on="2027-01-01",
        ),
    ],
    limits=[
        "Does not read handwriting.",
        "Does not find tables.",
        "Struggles with photos and uneven light.",
    ],
)
