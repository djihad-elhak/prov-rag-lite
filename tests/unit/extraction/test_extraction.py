import pytest

from provrag.extraction.claims import segment_claims
from provrag.extraction.extract import entity_of, extract_claims
from provrag.extraction.quantities import (
    extract_quantities,
    find_calculations,
    metric_before,
    period_of,
    safe_eval,
)

# Responses in the style produced by the model (invented numbers where it matters).
R1 = ("The total of purchase obligations is $177.3 million [P2], while the total of all "
      "contractual obligations is $521.3 million [P6]. The percentage is calculated as "
      "177.3 / 521.3 * 100 = 34.1% [P2][P6].\nFinal answer: 34.1%")
R2 = ("The change in period of pension adjustments is 538 . [P4][P5]\n"
      "Total pension liability adjustment from 2004 to 2006 is 538 + 538 + (-351) + (-351) = 374 "
      "[P4][P5].\nFinal answer: 374")


def texts(response):
    return [(response[s:e], c) for s, e, c in segment_claims(response)]


def test_segment_splits_at_each_citation_group():
    assert texts(R1) == [
        ("The total of purchase obligations is $177.3 million", ("P2",)),
        ("while the total of all contractual obligations is $521.3 million", ("P6",)),
        ("The percentage is calculated as 177.3 / 521.3 * 100 = 34.1%", ("P2", "P6")),
    ]


def test_segment_citation_after_period():
    t = texts(R2)
    assert t[0] == ("The change in period of pension adjustments is 538 .", ("P4", "P5"))
    assert t[1][1] == ("P4", "P5") and t[1][0].endswith("= 374")


def test_segment_uncited_sentences_and_trailing_text():
    r = "First we look at revenue. Revenue was 5 [P1]. It grew by 2 points.\nFinal answer: 5"
    assert texts(r) == [
        ("First we look at revenue.", ()),
        ("Revenue was 5", ("P1",)),
        ("It grew by 2 points.", ()),
    ]


def test_segment_adjacent_groups_merge():
    assert texts("Revenue was 5 [P1]. [P3]\nFinal answer: 5") == [("Revenue was 5", ("P1", "P3"))]


def test_segment_comma_separated_groups():
    assert texts("Total is 7 [P4], [P5].\nFinal answer: 7") == [("Total is 7", ("P4", "P5"))]


def test_quantity_unit_scale_metric():
    qs, calcs = extract_quantities("The total of purchase obligations is $177.3 million", 0, "AOS")
    (q,) = qs
    assert (q.value, q.raw, q.unit, q.scale, q.role) == (177.3, "177.3", "USD", 1e6, "stated")
    assert q.metric == "total of purchase obligations" and q.entity == "AOS"
    assert calcs == ()


def test_years_are_periods_not_quantities():
    qs, _ = extract_quantities("Net revenue in 2019 was $ 1,200 thousand", 0)
    assert [q.value for q in qs] == [1200.0]
    assert qs[0].scale == 1e3 and qs[0].period == "2019"
    assert period_of("from 2004 to 2006") == "2004,2006"


def test_calculation_roles_and_value():
    text = "The percentage is calculated as 177.3 / 521.3 * 100 = 34.1%"
    qs, calcs = extract_quantities(text, 10)
    assert [(q.raw, q.role) for q in qs] == [
        ("177.3", "operand"), ("521.3", "operand"), ("100", "constant"), ("34.1", "result")
    ]
    (c,) = calcs
    assert c.expression == "177.3/521.3*100"
    assert c.computed == pytest.approx(34.0111, abs=1e-3)
    assert c.result == 34.1 and c.result_is_percent
    assert qs[0].char_start == 10 + text.index("177.3")
    assert qs[3].metric == "percentage"


def test_calculation_with_negative_parenthesised_terms():
    (c,) = find_calculations("adjustment is 538 + 538 + (-351) + (-351) = 374")
    assert c[4].computed == 374.0 and c[4].result == 374.0


def test_calculation_with_dollars_and_thousands():
    (c,) = find_calculations("($2,630 / $3,066) * 100 = 85.8%")
    assert c[4].computed == pytest.approx(85.78, abs=0.01)


def test_chained_calculations():
    calcs = find_calculations("420 - 400 = 20, and 20 / 400 = 0.05")
    assert [c[4].result for c in calcs] == [20.0, 0.05]


def test_no_calculation_without_operator():
    assert find_calculations("the total = 5") == []


def test_safe_eval_rejects_names():
    assert safe_eval("2+3*4") == 14.0
    assert safe_eval("__import__('os')") is None
    assert safe_eval("1/0") is None


def test_negative_values():
    qs, _ = extract_quantities("the change was -3.5% while loss was (12)", 0)
    assert [q.value for q in qs] == [-3.5, -12.0]


def test_subtraction_is_not_a_negative_number():
    qs, _ = extract_quantities("420.0 - 400.0 = 20.0", 0)
    assert [q.value for q in qs] == [420.0, 400.0, 20.0]


def test_citation_ids_are_not_numbers():
    qs, _ = extract_quantities("see P2 and Q3", 0)
    assert qs == ()


def test_dates_and_trailing_commas():
    qs, _ = extract_quantities("At December 31, 2005, we had letters of credit of $2630 million", 0)
    assert [q.raw for q in qs] == ["2630"]
    assert qs[0].period == "2005" and qs[0].metric == "letters of credit"
    qs, _ = extract_quantities("values 1,200, 35 and 4,000,000.5", 0)
    assert [q.value for q in qs] == [1200.0, 35.0, 4000000.5]


@pytest.mark.parametrize("text, metric", [
    ("The total of 2008 is $13777", "total"),
    ("The Henry Hub Natural Gas (dollars per mcf) of 2009 is $3.99",
     "henry hub natural gas dollars per mcf"),
    ("European industrial packaging net sales for 2007 were $1.1 billion",
     "european industrial packaging net sales"),
])
def test_metric_spans_years_and_parentheses(text, metric):
    (q,) = extract_quantities(text, 0)[0]
    assert q.metric == metric


def test_metric_strips_function_words():
    t = "while the total of all contractual obligations is $521.3 million"
    assert metric_before(t, t.index("$")) == "total of all contractual obligations"


def test_extract_claims_ids_and_spans():
    claims = extract_claims("X/2004/p.pdf-1#n6", "X/2004/p.pdf-1", R1)
    assert [c.claim_id for c in claims] == [f"X/2004/p.pdf-1#n6#c{k}" for k in range(3)]
    assert all(R1[c.char_start:c.char_end] == c.text for c in claims)
    assert all(R1[q.char_start:q.char_end] == q.raw for c in claims for q in c.quantities)
    assert claims[2].calculations[0].result == 34.1
    assert entity_of("X/2004/p.pdf-1") == "X"


def test_claim_roundtrip():
    from provrag.schemas import Claim
    for c in extract_claims("a#n6", "a", R1 + "\n" + R2):
        assert Claim.from_dict(c.to_dict()) == c
