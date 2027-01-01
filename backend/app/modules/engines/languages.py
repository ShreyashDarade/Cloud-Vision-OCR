"""Language codes, and the names and scripts behind them."""

from app.modules.engines.contract import EngineFailure

# ISO 639 codes people type, and the names Tesseract gives its language files.
TESSERACT_NAMES = {
    "ar": "ara",
    "bn": "ben",
    "cs": "ces",
    "da": "dan",
    "de": "deu",
    "el": "ell",
    "en": "eng",
    "es": "spa",
    "fa": "fas",
    "fi": "fin",
    "fr": "fra",
    "gu": "guj",
    "he": "heb",
    "hi": "hin",
    "hu": "hun",
    "id": "ind",
    "it": "ita",
    "ja": "jpn",
    "kn": "kan",
    "ko": "kor",
    "ml": "mal",
    "mr": "mar",
    "ne": "nep",
    "nl": "nld",
    "no": "nor",
    "or": "ori",
    "pa": "pan",
    "pl": "pol",
    "pt": "por",
    "ro": "ron",
    "ru": "rus",
    "sa": "san",
    "sv": "swe",
    "ta": "tam",
    "te": "tel",
    "th": "tha",
    "tr": "tur",
    "uk": "ukr",
    "ur": "urd",
    "vi": "vie",
    "zh": "chi_sim",
    "zh-hans": "chi_sim",
    "zh-hant": "chi_tra",
}
# The script Tesseract reports, and the languages to try when the person named none.
SCRIPT_LANGUAGES = {
    "Arabic": ["ar"],
    "Bengali": ["bn"],
    "Cyrillic": ["ru"],
    "Devanagari": ["hi"],
    "Greek": ["el"],
    "Gujarati": ["gu"],
    "Gurmukhi": ["pa"],
    "Han": ["zh"],
    "Hangul": ["ko"],
    "Hebrew": ["he"],
    "Japanese": ["ja"],
    "Kannada": ["kn"],
    "Latin": ["en"],
    "Malayalam": ["ml"],
    "Oriya": ["or"],
    "Tamil": ["ta"],
    "Telugu": ["te"],
    "Thai": ["th"],
}


def tesseract_names(wanted: list[str], installed: list[str]) -> list[str]:
    names = [TESSERACT_NAMES.get(code.lower(), code.lower().replace("-", "_")) for code in wanted]
    missing = [code for code, name in zip(wanted, names, strict=True) if name not in installed]
    if missing:
        listed = ", ".join(missing)
        raise EngineFailure(
            "language_missing", f"Tesseract has no language file here for {listed}."
        )
    return names or ["eng"]
