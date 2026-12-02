"""Align the tokens of a tokenizer with sentences given as character spans."""

import bisect
from collections.abc import Sequence


def token_sentence_ids(
    text: str,
    spans: Sequence[tuple[int, int]],
    offsets: Sequence[tuple[int, int]],
) -> list[int]:
    """The index of the sentence of each token, or -1.

    offsets is the offset_mapping of a tokenizer (return_offsets_mapping=True)
    for the whole text. A token belongs to the sentence of its first non-space
    character, so the space of " The" is ignored, and a token across a
    boundary (".“" in 'reported.“By') belongs to the earlier sentence.
    Special tokens and tokens of whitespace alone (line breaks between
    paragraphs) are -1.
    """
    starts = [a for a, _ in spans]
    ids = []
    for a, b in offsets:
        c = a
        while c < b and text[c].isspace():
            c += 1
        if c >= b:
            ids.append(-1)
            continue
        k = bisect.bisect_right(starts, c) - 1
        ids.append(k if k >= 0 and c < spans[k][1] else -1)
    return ids
