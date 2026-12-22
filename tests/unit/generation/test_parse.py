import pytest

from provrag.generation.parse import parse_answer, parse_final_value


def test_demo_style_answer():
    r = ("Net sales were $420.0 million in 2021 and $400.0 million in 2020 [P1]. "
         "The increase is 20.0 / 400.0 = 5.0% [P1][P3].\nFinal answer: 5.0%")
    p = parse_answer(r, {"P1", "P2", "P3"})
    assert len(p.sentences) == 2
    assert p.sentences[0].citations == ("P1",)
    assert p.sentences[1].citations == ("P1", "P3")
    assert p.sentences[1].text == "The increase is 20.0 / 400.0 = 5.0% ."
    assert p.final_answer == "5.0%" and p.final_value == 5.0
    assert p.unknown_citations == ()


def test_citation_after_period_attaches_to_previous_sentence():
    p = parse_answer("Revenue was 120 in 2020. [P2] Costs were 80. [P4]\nFinal answer: 40")
    assert [s.citations for s in p.sentences] == [("P2",), ("P4",)]
    assert p.sentences[0].text == "Revenue was 120 in 2020."


def test_comma_separated_and_duplicate_citations():
    p = parse_answer("It rose from 100 to 120 [P1, P2][P1].\nFinal answer: 20%")
    assert p.sentences[0].citations == ("P1", "P2")


def test_decimals_do_not_split_sentences():
    p = parse_answer("The ratio is 1.25 and the margin 3.5% [P1].\nFinal answer: 1.25")
    assert len(p.sentences) == 1


def test_uncited_sentence_and_unknown_id():
    p = parse_answer("I computed it. Revenue was 5 [P9].\nFinal answer: 5", {"P1", "P2"})
    assert p.sentences[0].citations == ()
    assert p.unknown_citations == ("P9",)
    assert len(p.cited_sentences) == 1


def test_missing_final_answer():
    p = parse_answer("Revenue was 5 [P1].")
    assert p.final_answer is None and p.final_value is None
    assert len(p.sentences) == 1


def test_offsets_point_into_response():
    r = "Revenue was 120 [P1]. Costs were 80 [P2].\nFinal answer: 40"
    for s in parse_answer(r).sentences:
        assert s.text.split()[0] in r[s.char_start:s.char_end]


@pytest.mark.parametrize("text, value", [
    ("5.0%", 5.0), ("$ 1,200", 1200.0), ("(3.5)", -3.5), ("-0.25", -0.25),
    ("about 34 %", 34.0), ("$-3", -3.0), ("n/a", None), (None, None),
])
def test_parse_final_value(text, value):
    assert parse_final_value(text) == value
