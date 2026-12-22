from provrag.extraction.extract import extract_claims
from provrag.schemas import ClaimSupport, Passage
from provrag.support.match import check_support

PASSAGES = {
    "P1": Passage("P1", "text_3", "text", "costs were 7 .", False),
    "P2": Passage("P2", "table_4", "table",
                  "the purchase obligations of total is 177.3 ; the purchase obligations of "
                  "less than 1 year is 176.63 ;", True),
    "P6": Passage("P6", "table_5", "table", "the total of total is $ 521.3 ;", True),
    "P7": Passage("P7", "text_1", "text", "the margin was 0.341 of sales .", False),
}


def claim(text):
    (c,) = extract_claims("a#n6", "a", text + "\nFinal answer: 1")
    return c


def test_supported_value():
    s = check_support(claim("Obligations were $177.3 million [P2]."), PASSAGES)
    assert s.status == "supported" and not s.flagged
    assert s.links[0].supports and s.links[0].matched == ("177.3",)


def test_claim_may_round_passage_value():
    assert check_support(claim("Short-term part is 176.6 [P2]."), PASSAGES).status == "supported"


def test_wrong_passage_is_unsupported():
    s = check_support(claim("Obligations were $177.3 million [P1]."), PASSAGES)
    assert s.status == "unsupported" and s.flagged and s.missing == ("177.3",)


def test_partial_and_operands():
    s = check_support(claim("The share is 177.3 / 600.0 * 100 = 29.6% [P2]."), PASSAGES)
    # 177.3 found, 600.0 not; the constant 100 and the result are never required
    assert s.status == "partial" and s.missing == ("600.0",)


def test_calculation_with_all_operands_supported():
    s = check_support(claim("The share is 177.3 / 521.3 * 100 = 34.0% [P2][P6]."), PASSAGES)
    assert s.status == "supported"


def test_percent_vs_ratio():
    assert check_support(claim("The margin was 34.1% [P7]."), PASSAGES).status == "supported"


def test_uncited_and_no_values():
    assert check_support(claim("Obligations were 177.3 in total."), PASSAGES).status == "uncited"
    assert check_support(claim("This is the ratio [P2]."), PASSAGES).status == "no_values"


def test_support_roundtrip():
    s = check_support(claim("Obligations were $177.3 million [P2][P6]."), PASSAGES)
    assert ClaimSupport.from_dict(s.to_dict()) == s
