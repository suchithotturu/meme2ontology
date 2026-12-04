"""Shared, deterministic text normalization and stable source sentence indexing."""
import re
import unicodedata

_QUOTES = str.maketrans({'‘':"'",'’':"'",'“':'"','”':'"','\u00a0':' '})


def normalized_text(value):
    return ' '.join(unicodedata.normalize('NFKC',value).translate(_QUOTES).split()).casefold()


def canonical_label(value):
    value=normalized_text(value).strip(' \"\'.,;:!?()[]')
    return re.sub(r'^(?:the|a|an)\s+','',value).rstrip('.,;:!?')


def split_sentences(text):
    # Keep exact source text, including punctuation, so evidence remains auditable.
    pieces=re.split(r'(?<=[.!?])\s+|\n+',text.strip())
    result=[]
    pending=''
    abbreviations=('Mr.','Mrs.','Ms.','Dr.','Prof.','U.S.','U.K.','e.g.','i.e.')
    for piece in pieces:
        piece=piece.strip()
        if not piece:continue
        pending=(pending+' '+piece).strip()
        if pending.endswith(abbreviations):continue
        result.append(pending);pending=''
    if pending:result.append(pending)
    return result


def evidence_indices(evidence,sentences):
    segments=[normalized_text(p) for p in evidence.split(' ... ') if p.strip()]
    return [i for i,s in enumerate(sentences,1) if any(part in normalized_text(s) for part in segments)]
