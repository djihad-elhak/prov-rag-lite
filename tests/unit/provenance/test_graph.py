from pathlib import Path

import pytest
from rdflib import Graph

from provrag.extraction.extract import extract_claims
from provrag.provenance.graph import add_answer, new_graph, run_query
from provrag.schemas import (
    ClaimInfluence,
    Context,
    Generation,
    InfluenceResult,
    Passage,
    VerifyConfig,
)
from provrag.support.match import check_support
from provrag.verification.checker import verify_claim

REPO = Path(__file__).resolve().parents[3]
CTX = Context(
    item_id="T/2005/p.pdf-1", split="dev", n=3, question="q?",
    passages=(
        Passage("P1", "text_0", "text", "net income was 838 in 2005 .", True),
        Passage("P2", "text_1", "text", "net income was 612 in 2004 .", True),
        Passage("P3", "text_2", "text", "the company has 12 plants .", False),
    ),
    gold_program="subtract(838, 612)", gold_answer=226.0, strategy="overlap",
)
RESP = ("Net income in 2005 was 838 [P1]. Net income in 2004 was 612 [P3]. "
        "Net income in 2006 was 612 [P2].\nFinal answer: 226")


@pytest.fixture
def graph():
    gen = Generation(CTX.context_id, CTX.item_id, 3, "h", "fake", "v1", {}, RESP, (), (), -1.0,
                     -1.0, 10, 1.0, 13, "abc")
    claims = extract_claims(CTX.context_id, CTX.item_id, RESP)
    pmap = {p.pid: p for p in CTX.passages}
    supports = {c.claim_id: check_support(c, pmap) for c in claims}
    verdicts = {c.claim_id: verify_claim(c, pmap, VerifyConfig()) for c in claims}
    deltas = {  # (claim index, pid) -> delta_claim
        (0, "P1"): 0.05, (0, "P2"): 0.0, (0, "P3"): 0.0,   # supported, low influence
        (1, "P1"): 0.0, (1, "P2"): 6.0, (1, "P3"): 4.0,    # cites P3: unsupported, influential
        (2, "P1"): 0.0, (2, "P2"): 5.0, (2, "P3"): 0.0,
    }
    infl = InfluenceResult(
        CTX.context_id, CTX.context_id, "fake", -1.0, {"P1": 1.0, "P2": 1.0, "P3": 1.0},
        tuple(ClaimInfluence(c.claim_id, pid, pid in c.citations, deltas[(c.index, pid)],
                             deltas[(c.index, pid)]) for c in claims for pid in ("P1", "P2", "P3")),
        (), 4, 1.0, "abc",
    )
    g = new_graph()
    add_answer(g, CTX, gen, claims, supports, infl, verdicts)
    return g


def short(rows, key):
    return sorted(str(r[key]).rsplit("/", 2)[-2] + "/" + str(r[key]).rsplit("/", 1)[-1]
                  for r in rows)


def test_ontology_parses():
    g = Graph().parse(REPO / "ontology" / "provrag.ttl", format="turtle")
    assert len(g) > 30


def test_post_rationalisation(graph):
    rows = run_query(graph, "post_rationalisation", threshold=0.1)
    assert len(rows) == 1 and str(rows[0]["claim"]).endswith("/c0")
    assert rows[0]["delta"] == pytest.approx(0.05)


def test_influence_without_support(graph):
    rows = run_query(graph, "influence_without_support", threshold=1.0)
    assert len(rows) == 1 and str(rows[0]["claim"]).endswith("/c1")
    assert str(rows[0]["passage"]).endswith("/P3")


def test_uncited_influence(graph):
    rows = run_query(graph, "uncited_influence", threshold=1.0)
    assert [str(r["claim"]).rsplit("/", 1)[-1] for r in rows] == ["c1"]
    assert str(rows[0]["passage"]).endswith("/P2")


def test_period_mismatch(graph):
    rows = run_query(graph, "period_mismatch")
    assert len(rows) == 1 and "2006" in rows[0]["text"]


def test_verdict_counts_and_summary(graph):
    counts = {r["verdict"]: r["n"] for r in run_query(graph, "verdict_counts")}
    assert counts == {"valid": 1, "abstain": 1, "invalid": 1}
    summary = run_query(graph, "passage_influence_summary")
    assert sum(r["n"] for r in summary) == 9


def test_no_cited_source_empty(graph):
    assert run_query(graph, "no_cited_source") == []


def test_graph_serialises(graph, tmp_path):
    p = tmp_path / "g.ttl"
    graph.serialize(p, format="turtle")
    assert len(Graph().parse(p, format="turtle")) == len(graph)
