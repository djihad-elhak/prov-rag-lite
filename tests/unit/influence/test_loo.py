import re

import pytest

from provrag.extraction.extract import extract_claims
from provrag.generation.model import TokenScores
from provrag.influence.loo import compute_influence, perturb, plan_substitutions, span_sum
from provrag.schemas import Context, InfluenceResult, Passage
from provrag.support.match import check_support

CTX = Context(
    item_id="T-1", split="dev", n=3, question="what share of total obligations are purchases?",
    passages=(
        Passage("P1", "table_2", "table", "the capital leases of total is 6.0 ;", False),
        Passage("P2", "table_4", "table", "the purchase obligations of total is 177.3 ;", True),
        Passage("P3", "table_5", "table", "the total of total is $ 521.3 ;", True),
    ),
    gold_program="divide(177.3, 521.3)", gold_answer=0.34011, strategy="overlap",
)
RESPONSE = ("Purchase obligations are 177.3 [P2]. Total obligations are 521.3 [P3]. "
            "The share is 177.3 / 521.3 * 100 = 34.0% [P2][P3].\nFinal answer: 34.0%")


class NumberAwareFake:
    """Per-character scores: digits of a number are likely only if the prompt contains it."""

    name = "fake"

    def _score(self, messages, response):
        prompt = messages[-1]["content"]
        lps = [-1.0] * len(response)
        for m in re.finditer(r"\d+(?:\.\d+)?", response):
            lp = -0.1 if m.group(0) in prompt else -3.0
            for i in range(m.start(), m.end()):
                lps[i] = lp
        return TokenScores(tuple(response), tuple(lps),
                           tuple((i, i + 1) for i in range(len(response))), 10)

    def score_variants(self, base_messages, variants, response):
        return self._score(base_messages, response), [self._score(v, response) for v in variants]


@pytest.fixture
def setup():
    claims = extract_claims(CTX.context_id, CTX.item_id, RESPONSE)
    passages = {p.pid: p for p in CTX.passages}
    supports = {c.claim_id: check_support(c, passages) for c in claims}
    return claims, supports


def test_perturb_keeps_format_and_changes_value():
    assert perturb("177.3") == "242.9"
    assert perturb("1,200") == "1644"
    assert perturb("0") == "7"
    assert perturb("0.01") != "0.01"


def test_span_sum():
    s = TokenScores(("a", "b", "c"), (-1.0, -2.0, -3.0), ((0, 1), (1, 2), (2, 3)), 0)
    assert span_sum(s, [(1, 3)]) == -5.0
    assert span_sum(s, [(0, 1), (2, 3)]) == -4.0


def test_plan_substitutions(setup):
    claims, supports = setup
    planned = plan_substitutions(CTX, claims, supports)
    pairs = {(p.claim.index, p.pid, p.passage_raw) for p in planned}
    assert (0, "P2", "177.3") in pairs and (1, "P3", "521.3") in pairs
    assert all(p.replacement in p.new_text and p.passage_raw not in p.new_text for p in planned)


def test_loo_identifies_the_driving_passage(setup):
    claims, supports = setup
    res = compute_influence(NumberAwareFake(), CTX, RESPONSE, claims, supports, git_commit="abc")
    inf = {(i.claim_id.split("#")[-1], i.pid): i for i in res.influences}
    assert inf[("c0", "P2")].delta_value == pytest.approx(5 * 2.9)  # '177.3' has 5 chars
    assert inf[("c0", "P1")].delta_value == 0.0
    assert inf[("c0", "P3")].delta_claim == 0.0
    assert inf[("c0", "P2")].cited and not inf[("c0", "P1")].cited
    assert res.delta_response["P1"] == 0.0 and res.delta_response["P2"] > 0
    # 1 base + 3 leave-one-out + substitutions
    assert res.forward_passes == 1 + 3 + len(res.substitutions)


def test_substitution_moves_the_claim(setup):
    claims, supports = setup
    res = compute_influence(NumberAwareFake(), CTX, RESPONSE, claims, supports)
    subs = {(s.claim_id.split("#")[-1], s.pid, s.quantity_raw): s for s in res.substitutions}
    assert subs[("c0", "P2", "177.3")].delta_value == pytest.approx(5 * 2.9)


def test_restricted_pids_and_no_substitution(setup):
    claims, supports = setup
    res = compute_influence(NumberAwareFake(), CTX, RESPONSE, claims, supports,
                            pids=["P2"], substitute=False, response_id="x#inj0")
    assert {i.pid for i in res.influences} == {"P2"} and res.substitutions == ()
    assert res.forward_passes == 2 and res.response_id == "x#inj0"


def test_influence_roundtrip(setup):
    claims, supports = setup
    res = compute_influence(NumberAwareFake(), CTX, RESPONSE, claims, supports)
    assert InfluenceResult.from_dict(res.to_dict()) == res
