"""Pre-TTS speech normalization for acronyms, Indian currency/numbers, and mixed Hindi-English."""

from __future__ import annotations

import re

_ACRONYM_MAP: dict[str, str] = {
    "PO": "P O",
    "GRN": "G R N",
    "SAP": "S A P",
    "ERP": "E R P",
    "GST": "G S T",
    "TDS": "T D S",
    "KYC": "K Y C",
    "NEFT": "neft",
    "RTGS": "R T G S",
    "UTR": "U T R",
    "SOP": "S O P",
    "SLA": "S L A",
    "API": "A P I",
    "CFO": "C F O",
    "AP": "A P",
}

_ACRONYM_RE = re.compile(r"\b(" + "|".join(_ACRONYM_MAP.keys()) + r")\b")
_RUPEE_AMOUNT_RE = re.compile(r"(?:₹|Rs\.?|INR)\s*(\d[\d,]*)", re.IGNORECASE)
_DOLLAR_AMOUNT_RE = re.compile(r"\$\s*(\d[\d,]*)")
_PERCENT_RE = re.compile(r"(\d+(?:\.\d+)?)\s*%")
_WHITESPACE_RE = re.compile(r"\s+")


def _replace_rupees(match: re.Match[str], *, language: str) -> str:
    raw_num = match.group(1).replace(",", "")
    if language.startswith("hi") and language != "hinglish":
        return f"{raw_num} रुपये"
    if language == "hinglish":
        return f"{raw_num} rupaye"
    return f"{raw_num} rupees"


def _replace_dollars(match: re.Match[str], *, language: str) -> str:
    raw_num = match.group(1).replace(",", "")
    if language.startswith("hi") and language != "hinglish":
        return f"{raw_num} डॉलर"
    return f"{raw_num} dollars"


def normalize_text_for_tts(text: str, *, language: str = "en") -> str:
    """Normalize acronyms, currencies, symbols, and punctuation for clearer TTS pronunciation."""
    cleaned = text.strip()
    if not cleaned:
        return ""

    # Clean UI dashes/slashes that make TTS pause awkwardly.
    out = cleaned.replace("—", ", ").replace("/", " or ")
    out = _RUPEE_AMOUNT_RE.sub(lambda m: _replace_rupees(m, language=language), out)
    out = _DOLLAR_AMOUNT_RE.sub(lambda m: _replace_dollars(m, language=language), out)

    percent_word = "प्रतिशत" if (language.startswith("hi") and language != "hinglish") else "percent"
    out = _PERCENT_RE.sub(rf"\1 {percent_word}", out)

    out = _ACRONYM_RE.sub(lambda m: _ACRONYM_MAP.get(m.group(1), m.group(1)), out)
    return _WHITESPACE_RE.sub(" ", out).strip()
