"""Domain vocabulary biasing (Whisper initial_prompt + post-ASR fuzzy repair)."""

from __future__ import annotations

import re
from collections.abc import Sequence

from rapidfuzz import fuzz

DEFAULT_DOMAIN_VOCABULARY: tuple[str, ...] = (
    "PO",
    "purchase order",
    "GRN",
    "goods receipt",
    "SAP",
    "ERP",
    "GST",
    "TDS",
    "KYC",
    "NEFT",
    "Jira",
    "vendor",
    "invoice",
    "approver",
    "procurement",
    "finance controller",
    "rate card",
    "payment batch",
)

# Exact safe multi-word / spaced-acronym or high-confidence ASR confusions.
_DETERMINISTIC_REPAIRS: tuple[tuple[re.Pattern[str], str], ...] = (
    (re.compile(r"\b(?:p\.?\s+o\.?|pee oh)\b", re.IGNORECASE), "PO"),
    (re.compile(r"\b(?:g\.?\s+r\.?\s+n\.?|jee are en)\b", re.IGNORECASE), "GRN"),
    (re.compile(r"\b(?:g\.?\s+s\.?\s+t\.?)\b", re.IGNORECASE), "GST"),
    (re.compile(r"\b(?:t\.?\s+d\.?\s+s\.?|tea ds)\b", re.IGNORECASE), "TDS"),
    (re.compile(r"\b(?:s\.?\s+a\.?\s+p\.?)\b", re.IGNORECASE), "SAP"),
    (re.compile(r"\b(?:e\.?\s+r\.?\s+p\.?)\b", re.IGNORECASE), "ERP"),
    (re.compile(r"\b(?:k\.?\s+y\.?\s+c\.?)\b", re.IGNORECASE), "KYC"),
    (re.compile(r"\bin voice\b", re.IGNORECASE), "invoice"),
    (re.compile(r"\bjeera\b", re.IGNORECASE), "Jira"),
    (re.compile(r"\bwender\b", re.IGNORECASE), "vendor"),
    # Common Hinglish/English phonetic drift in AP context:
    (
        re.compile(r"\bgreen\s+(?:quantity|mismatch|note|receipt|number)\b", re.IGNORECASE),
        "GRN mismatch",
    ),
)

_COMMON_SAFE_WORDS: frozenset[str] = frozenset(
    {
        "the",
        "and",
        "for",
        "with",
        "from",
        "that",
        "this",
        "have",
        "what",
        "when",
        "where",
        "which",
        "while",
        "there",
        "their",
        "about",
        "after",
        "before",
        "other",
        "small",
        "large",
        "order",
        "check",
        "email",
        "month",
        "green",
        "note",
        "card",
        "rate",
        "batch",
        "hold",
        "call",
        "mail",
        "bill",
        "work",
        "team",
        "role",
        "step",
        "steps",
        "time",
        "days",
        "hours",
        "aur",
        "mein",
        "hain",
        "hota",
        "karna",
        "karte",
        "padta",
        "agar",
        "kya",
        "kabhi",
    }
)


def build_asr_initial_prompt(
    hotwords: Sequence[str] | None,
    *,
    language: str | None = None,
) -> str | None:
    """Build a concise, clean Whisper initial_prompt biasing key process vocabulary."""
    terms = [t.strip() for t in (hotwords or ()) if t.strip() and "<" not in t and ">" not in t]
    if not terms:
        return None
    # Deduplicate preserving order and keep well under Whisper's 224-token prompt cap.
    deduped = list(dict.fromkeys(terms))[:30]
    joined = ", ".join(deduped)
    if language in {"hi", "hinglish"}:
        return f"Business process interview in Hindi and English. Key terms: {joined}."
    return f"Business process discovery interview. Key terms: {joined}."


def apply_post_asr_vocab_correction(
    text: str,
    vocabulary: Sequence[str] = DEFAULT_DOMAIN_VOCABULARY,
    *,
    fuzzy_threshold: int = 86,
) -> tuple[str, list[str]]:
    """Repair obvious ASR misrecognitions of domain vocabulary without corrupting normal words.

    Returns ``(corrected_text, applied_corrections)``.
    """
    if not text.strip():
        return text, []

    corrected = text
    applied: list[str] = []

    for pattern, replacement in _DETERMINISTIC_REPAIRS:
        updated, count = pattern.subn(replacement, corrected)
        if count > 0:
            applied.append(f"->{replacement}")
            corrected = updated

    single_word_vocab = [
        v.strip() for v in vocabulary if v.strip() and " " not in v.strip() and len(v.strip()) >= 5
    ]
    if not single_word_vocab:
        return corrected, applied

    tokens = re.findall(r"\S+|\s+", corrected)
    out_tokens: list[str] = []
    for tok in tokens:
        if tok.isspace():
            out_tokens.append(tok)
            continue
        m = re.match(r"^([^\w\u0900-\u097F]*)([\w\u0900-\u097F]+)([^\w\u0900-\u097F]*)$", tok)
        if not m:
            out_tokens.append(tok)
            continue
        prefix, core, suffix = m.groups()
        low = core.lower()
        # Only fuzzy-repair ASCII tokens >= 6 chars that are not common words.
        if len(core) >= 6 and core.isascii() and core.isalpha() and low not in _COMMON_SAFE_WORDS:
            best_term: str | None = None
            best_score = 0.0
            for candidate in single_word_vocab:
                if low == candidate.lower():
                    best_term = None
                    break
                score = fuzz.ratio(low, candidate.lower())
                if score >= fuzzy_threshold and score > best_score:
                    best_score = score
                    best_term = candidate
            if best_term is not None:
                applied.append(f"{core}->{best_term}")
                out_tokens.append(f"{prefix}{best_term}{suffix}")
                continue
        out_tokens.append(tok)

    return "".join(out_tokens), applied
