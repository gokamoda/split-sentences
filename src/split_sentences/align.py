"""Align the tokens of a tokenizer with sentences given as character spans."""

import bisect
from collections.abc import Sequence

Span = tuple[int, int]


def repair_offsets(text: str, offsets: Sequence[Span]) -> list[Span]:
    """offsets with each byte token given the character its byte belongs to.

    Some tokenizers (llm-jp-3) give consecutive byte tokens (<0x0A> etc.)
    the span of the whole run: both tokens of "\n\n" get (3, 5). When the
    tokens sharing a span are as many as the UTF-8 bytes in it, each gets the
    character holding its byte: (3, 4) and (4, 5). The bytes of one character
    keep its span. Other offsets are returned unchanged.
    """
    repaired = [(int(a), int(b)) for a, b in offsets]
    i = 0
    while i < len(repaired):
        a, b = repaired[i]
        j = i + 1
        while j < len(repaired) and repaired[j] == (a, b):
            j += 1
        if a < b and j - i > 1:
            chars = [a + k for k, char in enumerate(text[a:b]) for _ in char.encode()]
            if len(chars) == j - i:
                repaired[i:j] = [(c, c + 1) for c in chars]
        i = j
    return repaired


def token_sentence_ids(
    text: str,
    spans: Sequence[Span],
    offsets: Sequence[Span],
) -> list[int]:
    """The index of the sentence of each token, or -1.

    offsets is the offset_mapping of a tokenizer (return_offsets_mapping=True)
    for the whole text. A token belongs to the sentence of its first non-space
    character, so the space of " The" is ignored, and a token across a
    boundary (".“" in 'reported.“By') belongs to the earlier sentence.
    Special tokens and tokens of whitespace alone (line breaks between
    paragraphs) are -1. The offsets are repaired first (repair_offsets).
    """
    starts = [a for a, _ in spans]
    ids = []
    for a, b in repair_offsets(text, offsets):
        c = a
        while c < b and text[c].isspace():
            c += 1
        if c >= b:
            ids.append(-1)
            continue
        k = bisect.bisect_right(starts, c) - 1
        ids.append(k if k >= 0 and c < spans[k][1] else -1)
    return ids
