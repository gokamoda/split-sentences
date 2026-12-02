from typing import Any

import pytest

from split_sentences import repair_offsets, split_sentence_spans, token_sentence_ids


def test_leading_space_and_line_breaks():
    text = "Hi there. Bye.\n\nNew one."
    spans = [(0, 9), (10, 14), (16, 24)]
    # GPT-2 style: the space is at the start of a token
    offsets = [
        (0, 0),
        (0, 2),
        (2, 8),
        (8, 9),
        (9, 13),
        (13, 14),
        (14, 16),
        (16, 19),
        (19, 23),
        (23, 24),
    ]
    tokens = [text[a:b] for a, b in offsets]
    assert tokens == ["", "Hi", " there", ".", " Bye", ".", "\n\n", "New", " one", "."]
    assert token_sentence_ids(text, spans, offsets) == [-1, 0, 0, 0, 1, 1, -1, 2, 2, 2]


def test_token_across_a_boundary_belongs_to_the_earlier_sentence():
    text = "He reported.“By now.”"
    spans = [(0, 12), (12, 21)]
    offsets = [(0, 2), (2, 11), (11, 13), (13, 15), (15, 19), (19, 21)]
    assert [text[a:b] for a, b in offsets][2] == ".“"
    assert token_sentence_ids(text, spans, offsets) == [0, 0, 0, 1, 1, 1]


@pytest.mark.model
@pytest.mark.parametrize(
    "name",
    [
        "openai-community/gpt2",
        "meta-llama/Llama-3.2-1B",
        "mistralai/Mistral-7B-v0.3",
        "Qwen/Qwen2.5-0.5B",
    ],
)
def test_with_tokenizers(name):
    from transformers import AutoTokenizer

    tokenizer: Any = AutoTokenizer.from_pretrained(name)
    text = "Mr. Brown arrived. He sat down.\n\nLater, it rained! We stayed home."
    spans = split_sentence_spans([text])[0]
    assert len(spans) == 4
    encoding = tokenizer(text, return_offsets_mapping=True)
    ids = token_sentence_ids(text, spans, encoding["offset_mapping"])
    in_sentences = [i for i in ids if i >= 0]
    assert in_sentences == sorted(in_sentences)
    assert set(in_sentences) == {0, 1, 2, 3}
    for i, (a, b) in zip(ids, encoding["offset_mapping"], strict=True):
        if i == -1:
            assert not text[a:b].strip()


def test_repair_offsets_of_consecutive_byte_tokens():
    # llm-jp-3: "\n\n" and "\t\n" are byte tokens sharing the span of the run.
    assert repair_offsets("雨\n\n晴", [(0, 1), (1, 3), (1, 3), (3, 4)]) == [
        (0, 1),
        (1, 2),
        (2, 3),
        (3, 4),
    ]
    # A run of a newline and the four bytes of one character.
    assert repair_offsets("。\n𠮷", [(0, 1)] + [(1, 3)] * 5) == [
        (0, 1),
        (1, 2),
        (2, 3),
        (2, 3),
        (2, 3),
        (2, 3),
    ]


def test_repair_offsets_keeps_other_offsets():
    # Special tokens, the bytes of one character, and tokens as many as not
    # the bytes (3 tokens on "ab") are kept.
    offsets = [(0, 0), (0, 0), (0, 1), (1, 2), (1, 2), (1, 2), (1, 2)] + [(2, 4)] * 3
    assert repair_offsets("雨𠮷ab", offsets) == offsets


def test_sentence_ids_with_byte_tokens():
    text = "晴れ。\n\n雨。"
    spans = [(0, 3), (5, 7)]
    offsets = [(0, 0), (0, 2), (2, 3), (3, 5), (3, 5), (5, 6), (6, 7)]
    assert token_sentence_ids(text, spans, offsets) == [-1, 0, 0, -1, -1, 1, 1]
