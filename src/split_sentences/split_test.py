import pytest

from split_sentences import fix_boundaries, split_sentence_spans, split_sentences
from split_sentences.split import spans_from_boundaries


def at(text: str, *parts: str) -> list[int]:
    """Positions of the parts in text (each searched after the previous one)."""
    positions, pos = [], 0
    for part in parts:
        pos = text.index(part, pos)
        positions.append(pos)
        pos += 1
    return positions


def fixed_sentences(text: str, *parser_starts: str) -> list[str]:
    boundaries = fix_boundaries(text, at(text, *parser_starts))
    return [text[a:b] for a, b in spans_from_boundaries(text, boundaries)]


# Boundaries that en_core_web_trf gave in openwebtext and Wikipedia, or alike.
@pytest.mark.parametrize(
    ("text", "parser_starts", "expected"),
    [
        (  # punctuation alone as a sentence: "Rises" | "," | "based ..."
            "Nolan co-wrote The Dark Knight Rises, based the series on a film.",
            [", based", "based"],
            ["Nolan co-wrote The Dark Knight Rises, based the series on a film."],
        ),
        (
            "It is the best VR game on PC. Rather than typing, you move.",
            [". Rather"],
            ["It is the best VR game on PC.", "Rather than typing, you move."],
        ),
        (
            "Which they accepted.[6] The family received an apology.",
            ["] The"],
            ["Which they accepted.[6]", "The family received an apology."],
        ),
        (
            "Trucks (water hauler, dump truck, etc.). When they know, they learn.",
            [". When"],
            ["Trucks (water hauler, dump truck, etc.).", "When they know, they learn."],
        ),
        (
            "After the task, participants performed more tasks.",
            [", participants"],
            ["After the task, participants performed more tasks."],
        ),
        (
            "His date is the sixth century; for as he was ninth, he came late.",
            ["; for"],
            ["His date is the sixth century; for as he was ninth, he came late."],
        ),
        (
            "Especially at 10, or is it 1030 by now?",
            [", or"],
            ["Especially at 10, or is it 1030 by now?"],
        ),
        (  # punctuation at the end of the text
            "We use the number plus the singular: alf mitru “1000 meters”.",
            ["."],
            ["We use the number plus the singular: alf mitru “1000 meters”."],
        ),
        (  # no space after the punctuation
            "charts.PerformanceSummary(strat) was called.",
            [".Performance"],
            ["charts.PerformanceSummary(strat) was called."],
        ),
        (  # a hyphen alone as a sentence: "co" | "-" | "published ..."
            "This story was co-published with the Tribune.",
            ["-published", "published"],
            ["This story was co-published with the Tribune."],
        ),
        ("Pre-history", ["history"], ["Pre-history"]),
        (
            "It rained. We stayed.",
            ["We"],
            ["It rained.", "We stayed."],
        ),
        (  # no space between sentences, but not punctuation first
            "Geek Wire reported.“By the year 2600, it ends.”",
            ["“By"],
            ["Geek Wire reported.", "“By the year 2600, it ends.”"],
        ),
        (  # a dash is not a hyphen
            "He came—Then we cheered.",
            ["Then"],
            ["He came—", "Then we cheered."],
        ),
    ],
)
def test_fix_boundaries(text, parser_starts, expected):
    assert fixed_sentences(text, *parser_starts) == expected


def test_spans_without_surrounding_whitespace():
    text = "  It rained.   We stayed.  "
    assert spans_from_boundaries(text, [15]) == [(2, 12), (15, 25)]


model = pytest.mark.model


@model
@pytest.mark.parametrize(
    ("text", "expected"),
    [
        ("I met J. Smith yesterday. He was nice.", 2),
        ("Mr. Brown and Dr. Lee arrived. They sat down.", 2),
        ("Use fruits, e.g. apples and pears. Then eat them.", 2),
        ("The value is 3.14 today. It rose by 0.5 percent.", 2),
        ("Is it true? Yes, it is.", 2),
        ('He asked "Why?" and left. She stayed.', 2),
        ("See Fig. 3 and Eq. 2 for details. Done.", 2),
        ("It works (see Sec. 4.2). We agree.", 2),
        (
            "Jonathan Nolan, who co-wrote The Dark Knight and The Dark Knight Rises, "
            "based the series on a film. It aired in 2016.",
            2,
        ),
        ("This story was co-published with the Chicago Tribune. It ran on Monday.", 2),
    ],
)
def test_split_sentences(text, expected):
    assert len(split_sentences([text])[0]) == expected


@model
def test_spans_are_positions_in_the_original_text():
    texts = ["Title\n\nIt rained. We stayed.\nLater it cleared.", "One more. Two."]
    spans = split_sentence_spans(texts)
    assert [[t[a:b] for a, b in s] for t, s in zip(texts, spans, strict=True)] == [
        ["Title", "It rained.", "We stayed.", "Later it cleared."],
        ["One more.", "Two."],
    ]
