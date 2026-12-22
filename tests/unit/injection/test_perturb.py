"""Injection tests (written before use, CLAUDE.md rule 7)."""
import pytest

from provrag.extraction.extract import extract_claims
from provrag.injection.perturb import apply, inject_answers
from provrag.schemas import Context, Injection, Passage, VerifyConfig
from provrag.support.match import check_support
from provrag.verification.checker import verify_claim

CTX = Context(
    item_id="T/2005/p.pdf-1", split="dev", n=4, question="what share of obligations are purchases?",
    passages=(
        Passage("P1", "table_4", "table", "( dollars in millions ) obligation the purchase "
                "obligations of total is 177.3 ;", True),
        Passage("P2", "table_5", "table", "( dollars in millions ) obligation the total of total "
                "is $ 521.3 ;", True),
        Passage("P3", "table_2", "table", "( dollars in millions ) obligation the capital leases "
                "of total is 6.0 ;", False),
        Passage("P4", "text_3", "text", "net earnings were $ 35.4 million in 2004 .", False),
    ),
    gold_program="divide(177.3, 521.3)", gold_answer=0.34011, strategy="overlap",
)
RESP = ("In 2004 the purchase obligations were $177.3 million [P1]. The total obligations were "
        "$521.3 million [P2]. The share is 177.3 / 521.3 * 100 = 34.0% [P1][P2].\n"
        "Final answer: 34.0%")


@pytest.fixture
def parts():
    claims = extract_claims(CTX.context_id, CTX.item_id, RESP)
    pmap = {p.pid: p for p in CTX.passages}
    supports = {c.claim_id: check_support(c, pmap) for c in claims}
    return claims, supports, pmap


def corrupt(et, idx, parts):
    claims, supports, _ = parts
    c = claims[idx]
    return apply(et, RESP, c, supports[c.claim_id], CTX)


def reverify(new_response, idx, pmap):
    c = extract_claims(CTX.context_id, CTX.item_id, new_response)[idx]
    return c, check_support(c, pmap), verify_claim(c, pmap, VerifyConfig())


def test_e1_wrong_value(parts):
    new, desc = corrupt("E1", 0, parts)
    assert "$242.9 million" in new and desc == "177.3 -> 242.9"
    _, sup, _ = reverify(new, 0, parts[2])
    assert sup.flagged


def test_e2_wrong_period(parts):
    new, desc = corrupt("E2", 0, parts)
    assert new.startswith("In 2003") and desc == "2004 -> 2003"


def test_e2_not_applicable_without_year(parts):
    assert corrupt("E2", 1, parts) is None


def test_e3_wrong_scale(parts):
    new, _ = corrupt("E3", 1, parts)
    assert "$521.3 billion" in new
    _, sup, v = reverify(new, 1, parts[2])
    assert not sup.flagged and v.violations == ["unit_scale"]  # citation check is blind to it


def test_e4_wrong_metric(parts):
    new, _ = corrupt("E4", 0, parts)
    assert "the capital leases were $177.3 million" in new
    _, sup, v = reverify(new, 0, parts[2])
    assert not sup.flagged and "entity_metric" in v.violations


def test_e5_wrong_arithmetic(parts):
    new, _ = corrupt("E5", 2, parts)
    assert "= 46.6%" in new
    _, sup, v = reverify(new, 2, parts[2])
    assert not sup.flagged and v.violations == ["arithmetic"]


def test_e6_swapped_citation(parts):
    new, desc = corrupt("E6", 0, parts)
    assert "$177.3 million [P3]" in new and desc == "[P1] -> [P3]"
    c, sup, v = reverify(new, 0, parts[2])
    assert c.citations == ("P3",) and sup.flagged and v.verdict == "abstain"


def test_inject_answers_balanced_and_deterministic(parts):
    claims, supports, _ = parts
    answers = [(CTX, RESP, claims, supports)]
    a = inject_answers(answers, per_answer=3, seed=13)
    b = inject_answers(answers, per_answer=3, seed=13)
    assert a == b and len(a) == 3
    assert len({i.error_type for i in a}) == 3
    assert [i.response_id for i in a] == [f"{CTX.context_id}#inj{k}" for k in range(3)]
    assert all(i.response != RESP and i.original_response == RESP for i in a)
    assert Injection.from_dict(a[0].to_dict()) == a[0]
