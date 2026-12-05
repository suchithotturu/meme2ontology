"""Deterministic Unicode normalization, quote folding, canonicalization, and sentence indexing."""
import re
import unicodedata

_FOLD_MAP = str.maketrans({
    "\u2018": "'", "\u2019": "'", "\u201a": "'", "\u2032": "'",
    "\u201c": '"', "\u201d": '"', "\u201e": '"', "\u2033": '"',
    "\u2013": "-", "\u2014": "-", "\u2212": "-",
    "\u00a0": " ", "\u2026": "...",
})


def normalized_text(value: str) -> str:
    folded = unicodedata.normalize("NFKC", value or "").translate(_FOLD_MAP)
    return " ".join(folded.split()).casefold()


def canonical_name(value: str) -> str:
    cleaned = normalized_text(value).strip(" \"'.,;:!?()[]{}")
    cleaned = re.sub(r"^(?:the|a|an)\s+", "", cleaned)
    return cleaned.strip(" \"'.,;:!?()[]{}")


def enforce_six_word_label(label: str) -> str:
    words = " ".join((label or "").split()).split()
    return " ".join(words[:6]) if words else "Unknown"


def split_sentences(text: str) -> list[str]:
    if not (text or "").strip():
        return []
    pieces = re.split(r"(?<=[.!?])\s+|\n+", text.strip())
    result: list[str] = []
    pending = ""
    abbreviations = ("Mr.", "Mrs.", "Ms.", "Dr.", "Prof.", "U.S.", "U.K.", "St.", "e.g.", "i.e.")
    for piece in pieces:
        piece = piece.strip()
        if not piece:
            continue
        pending = (pending + " " + piece).strip()
        if pending.endswith(abbreviations):
            continue
        result.append(pending)
        pending = ""
    if pending:
        result.append(pending)
    return result


def truncate_at_sentence_boundary(text: str, max_chars: int) -> tuple[str, bool]:
    text = (text or "").strip()
    if len(text) <= max_chars:
        return text, False
    sentences = split_sentences(text)
    kept: list[str] = []
    total = 0
    for sentence in sentences:
        sep = 1 if kept else 0
        if total + sep + len(sentence) <= max_chars:
            kept.append(sentence)
            total += sep + len(sentence)
        else:
            break
    if kept:
        return "\n".join(kept), True
    cut = text[:max_chars].rsplit(" ", 1)[0].strip()
    return (cut or text[:max_chars]), True
