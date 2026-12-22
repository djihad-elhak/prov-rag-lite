"""Verifier tests (written before the verifier is used, CLAUDE.md rule 7)."""
import pytest

from provrag.extraction.extract import extract_claims
from provrag.schemas import Passage, Verdict, VerifyConfig
from provrag.verification.checker import check_arithmetic, verify_claim
from provrag.verification.evidence import find_evidence

P = {
    "P1": Passage("P1", "table_4", "table",
                  "( dollars in millions ) contractual obligation the purchase obligations of "
                  "total is 177.3 ; the purchase obligations of 2005 is 176.6 ;", True),
    "P2": Passage("P2", "table_5", "table",
                  "( dollars in millions ) contractual obligation the total of total is $ 521.3 ;",
                  True),
    "P3": Passage("P3", "text_1", "text", "net earnings were $ 35.4 million in 2004 .", False),
    "P4": Passage("P4", "text_2", "text", "the operating margin was 12.5 % in 2004 .", False),
    "P5": Passage("P5", "table_1", "table",
                  "years ended december 31 the net income of 2005 is $ 838 ; the net income of "
                  "2004 is $ 612 ;", True),
}
CFG = VerifyConfig()


def verdict(text):
    (c,) = extract_claims("a#n6", "a", text + "\nFinal answer: 1")
    return verify_claim(c, P, CFG)


def test_valid_claim():
    v = verdict("The purchase obligations total $177.3 million [P1].")
    assert v.verdict == "valid", v.details
    assert v.checks["coverage"] == "pass" and v.checks["unit_scale"] == "pass"
    assert v.checks["entity_metric"] == "pass"


def test_scale_error_is_invalid():
    v = verdict("The purchase obligations total $177.3 billion [P1].")
    assert v.verdict == "invalid" and v.violations == ["unit_scale"]


def test_dollar_vs_percent_is_invalid():
    v = verdict("The operating margin was $12.5 [P4].")
    assert v.verdict == "invalid" and "unit_scale" in v.violations


def test_metric_error_is_invalid():
    v = verdict("Capital leases were $177.3 million [P1].")
    assert v.verdict == "invalid" and v.violations == ["entity_metric"]


def test_period_error_is_invalid():
    v = verdict("Net income in 2006 was $838 [P5].")
    assert v.verdict == "invalid" and v.violations == ["period"]


def test_period_match_is_valid():
    v = verdict("Net income in 2005 was $838 [P5].")
    assert v.verdict == "valid", v.details
    assert v.checks["period"] == "pass"


def test_text_passage_period_and_scale():
    assert verdict("Net earnings were $35.4 million in 2004 [P3].").verdict == "valid"
    assert verdict("Net earnings were $35.4 million in 2003 [P3].").violations == ["period"]


def test_arithmetic_error_is_invalid():
    v = verdict("The share is 177.3 / 521.3 * 100 = 38.0% [P1][P2].")
    assert v.verdict == "invalid" and v.violations == ["arithmetic"]


def test_arithmetic_ok_with_percent_and_rounding():
    v = verdict("The share is 177.3 / 521.3 = 34.0% [P1][P2].")
    assert v.verdict == "valid", v.details


def test_missing_value_abstains():
    v = verdict("The purchase obligations total $999.9 million [P1].")
    assert v.verdict == "abstain" and v.checks["coverage"] == "fail" and v.violations == []


def test_swapped_citation_abstains_not_invalid():
    v = verdict("The purchase obligations total $177.3 million [P3].")
    assert v.verdict == "abstain"


def test_uncited_and_valueless_claims_abstain():
    assert verdict("The purchase obligations total $177.3 million.").verdict == "abstain"
    assert verdict("This is the ratio we need [P1].").verdict == "abstain"


def test_arithmetic_tolerance_config():
    (c,) = extract_claims("a#n6", "a", "x is 10 / 3 = 3.4 [P1].\nFinal answer: 3.4")
    calc = c.calculations[0]
    assert not check_arithmetic(calc, VerifyConfig())
    assert check_arithmetic(calc, VerifyConfig(arithmetic_abs_factor=2.0))
    assert check_arithmetic(calc, VerifyConfig(arithmetic_rel_tol=0.03))


def test_sign_dropped_decrease_is_accepted():
    (c,) = extract_claims("a#n6", "a", "It fell by (400 - 420) / 420 = 4.8% [P1].\nFinal answer: 4.8%")
    assert check_arithmetic(c.calculations[0], VerifyConfig())


def test_evidence_locates_table_chunk():
    (c,) = extract_claims("a#n6", "a", "Net income was $612 [P5].\nFinal answer: 612")
    ev = find_evidence(c.quantities[0], P["P5"])
    assert ev is not None and ev.years == (2004,) and "net income of 2004" in ev.local
    assert ev.scale is None


def test_evidence_ignores_dash_artefact_as_year():
    p = Passage("P9", "table_2", "table", "the capital leases of 2014 is 6.0 ; the capital leases "
                "of 2015 is 2014 ;", False)
    (c,) = extract_claims("a#n6", "a", "Leases were 6.0 [P9].\nFinal answer: 6")
    ev = find_evidence(c.quantities[0], p)
    assert ev is not None and ev.years == (2014,)  # from the label, not from a cell value


def test_verdict_roundtrip():
    v = verdict("The purchase obligations total $177.3 billion [P1].")
    assert Verdict.from_dict(v.to_dict()) == v


@pytest.mark.parametrize("family", ["unit_scale", "entity_metric", "period", "arithmetic", "coverage"])
def test_all_families_reported(family):
    assert family in verdict("The purchase obligations total $177.3 million [P1].").checks
