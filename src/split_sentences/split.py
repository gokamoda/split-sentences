"""Split English text into sentences with spaCy's en_core_web_trf.

1. The text is split into paragraphs at line breaks (the parser does not split
   at a line break without a period).
2. Each paragraph is split by en_core_web_trf (its dependency parser).
3. Two kinds of errors of the parser are fixed:
   - A boundary just before punctuation ("Rises ‖ , based", "on PC ‖ . Rather").
     If the punctuation ends a sentence (. ? ! ] )) and a sentence start
     (an upper-case letter, a digit, an opening quote or bracket) follows after
     a space, the boundary moves there. Otherwise it is removed.
   - A boundary next to a hyphen without a space ("co ‖ -published",
     "co- ‖ published"). It is removed. Dashes are kept.

Sentences are given as character spans (start, end) in the original text,
without the surrounding whitespace.
"""

import functools
import re
from collections.abc import Iterable
from typing import Any

MODEL = "en_core_web_trf"

_LEADING_PUNCT = re.compile(r"[,.;:)\]?!]+[\"”’)\]]*")
_SENTENCE_END = set(".?!])")
_HYPHENS = set("-‐‑")  # hyphen, Unicode hyphen, non-breaking hyphen


@functools.cache
def load_nlp() -> Any:
    """en_core_web_trf without the components that sentence splitting does not use."""
    import spacy

    return spacy.load(MODEL, disable=["ner", "lemmatizer"])


def _skip_space(text: str, i: int) -> int:
    while i < len(text) and text[i].isspace():
        i += 1
    return i


def _is_sentence_start(ch: str) -> bool:
    return ch.isupper() or ch.isdigit() or ch in "\"“‘'(["


def fix_boundaries(text: str, boundaries: Iterable[int]) -> list[int]:
    """Fix the parser's boundaries (start positions of sentences) in text.

    A boundary is the position of the first non-space character of a sentence.
    """
    fixed = []
    consumed = -1  # boundaries up to here were inside a sentence of punctuation
    for c in sorted(boundaries):
        if c <= consumed:
            continue
        if not text[c - 1].isspace() and (
            text[c - 1] in _HYPHENS or text[c] in _HYPHENS
        ):
            continue
        if text.startswith("...", c):
            fixed.append(c)
            continue
        m = _LEADING_PUNCT.match(text, c)
        if m is None:
            fixed.append(c)
            continue
        nxt = _skip_space(text, m.end())
        consumed = nxt  # the parser may also start a sentence after the punctuation
        if (
            m.end() < nxt < len(text)
            and _SENTENCE_END & set(m.group())
            and _is_sentence_start(text[nxt])
        ):
            fixed.append(nxt)
    return sorted(set(fixed))


def _parser_boundaries(doc: Any) -> list[int]:
    text = doc.text
    out = []
    for sent in doc.sents:
        c = _skip_space(text, sent.start_char)
        if 0 < c < len(text) and text[:c].strip():
            out.append(c)
    return out


def _paragraphs(texts: list[str]) -> tuple[list[str], list[int], list[int]]:
    paragraphs, owners, offsets = [], [], []
    for i, text in enumerate(texts):
        pos = 0
        for paragraph in text.split("\n"):
            if paragraph.strip():
                paragraphs.append(paragraph)
                owners.append(i)
                offsets.append(pos)
            pos += len(paragraph) + 1
    return paragraphs, owners, offsets


def spans_from_boundaries(
    text: str, boundaries: Iterable[int]
) -> list[tuple[int, int]]:
    """Sentence spans of text cut at the boundaries, without surrounding whitespace."""
    cuts = [0, *sorted(boundaries), len(text)]
    spans = []
    for a, b in zip(cuts, cuts[1:], strict=False):
        segment = text[a:b]
        if segment.strip():
            start = a + len(segment) - len(segment.lstrip())
            end = b - (len(segment) - len(segment.rstrip()))
            spans.append((start, end))
    return spans


def split_sentence_spans(
    texts: Iterable[str], nlp: Any = None, batch_size: int = 32
) -> list[list[tuple[int, int]]]:
    """For each text, the sentences as character spans (start, end).

    text[start:end] is a sentence, without the surrounding whitespace.
    nlp is load_nlp() if not given.
    """
    nlp = nlp if nlp is not None else load_nlp()
    texts = list(texts)
    paragraphs, owners, offsets = _paragraphs(texts)
    result: list[list[tuple[int, int]]] = [[] for _ in texts]
    docs = nlp.pipe(paragraphs, batch_size=batch_size)
    for i, offset, doc in zip(owners, offsets, docs, strict=True):
        boundaries = fix_boundaries(doc.text, _parser_boundaries(doc))
        for start, end in spans_from_boundaries(doc.text, boundaries):
            result[i].append((offset + start, offset + end))
    return result


def split_sentences(
    texts: Iterable[str], nlp: Any = None, batch_size: int = 32
) -> list[list[str]]:
    """For each text, its sentences."""
    texts = list(texts)
    spans = split_sentence_spans(texts, nlp, batch_size)
    return [[t[a:b] for a, b in s] for t, s in zip(texts, spans, strict=True)]
