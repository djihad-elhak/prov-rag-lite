"""PROV-O graph of answers, claims, passages, support, influence and verdicts (M4).

Per answer: a pr:Generation activity used every passage and generated the pr:Answer; each
pr:Claim was derived from the answer and carries one prov:qualifiedUsage per passage (cited
or not) with pr:cited, pr:supports, pr:influence (Delta on claim tokens), pr:valueInfluence and,
when run, pr:substitutionDelta. A pr:Verification activity used the claims; verdicts and
violated families are attached to claims.
"""
from __future__ import annotations

from pathlib import Path
from urllib.parse import quote

from rdflib import RDF, Graph, Literal, Namespace, URIRef
from rdflib.namespace import XSD

from provrag.schemas import Claim, ClaimSupport, Context, Generation, InfluenceResult, Verdict

PROV = Namespace("http://www.w3.org/ns/prov#")
PR = Namespace("http://example.org/provrag#")
BASE = "http://example.org/provrag/id/"
QUERIES_DIR = Path(__file__).resolve().parents[3] / "queries"


def iri(*parts: str) -> URIRef:
    return URIRef(BASE + "/".join(quote(p, safe="") for p in parts))


def add_answer(
    g: Graph,
    ctx: Context,
    gen: Generation,
    claims: list[Claim],
    supports: dict[str, ClaimSupport],
    influence: InfluenceResult | None,
    verdicts: dict[str, Verdict],
    response_id: str | None = None,
) -> None:
    rid = response_id or gen.context_id
    gen_act, answer, ver_act = iri(rid, "generation"), iri(rid, "answer"), iri(rid, "verification")
    g.add((gen_act, RDF.type, PR.Generation))
    g.add((gen_act, RDF.type, PROV.Activity))
    g.add((gen_act, PR.text, Literal(gen.model)))
    g.add((answer, RDF.type, PR.Answer))
    g.add((answer, RDF.type, PROV.Entity))
    g.add((answer, PROV.wasGeneratedBy, gen_act))
    g.add((answer, PR.text, Literal(gen.response)))
    g.add((ver_act, RDF.type, PR.Verification))
    g.add((ver_act, RDF.type, PROV.Activity))

    pnode = {}
    for p in ctx.passages:
        node = iri(ctx.context_id, p.pid)
        pnode[p.pid] = node
        g.add((node, RDF.type, PR.Passage))
        g.add((node, RDF.type, PROV.Entity))
        g.add((node, PR.pid, Literal(p.pid)))
        g.add((node, PR.sourceKey, Literal(p.source_key)))
        g.add((node, PR.isGold, Literal(p.is_gold)))
        g.add((node, PR.text, Literal(p.text)))
        g.add((gen_act, PROV.used, node))

    infl = {}
    subs: dict[tuple[str, str], float] = {}
    if influence is not None:
        infl = {(i.claim_id, i.pid): i for i in influence.influences}
        for s in influence.substitutions:  # keep the largest drop per (claim, passage)
            key = (s.claim_id, s.pid)
            subs[key] = max(subs.get(key, float("-inf")), s.delta_value)

    for c in claims:
        cn = iri(rid, f"c{c.index}")
        g.add((cn, RDF.type, PR.Claim))
        g.add((cn, RDF.type, PROV.Entity))
        g.add((cn, PR.text, Literal(c.text)))
        g.add((cn, PROV.wasDerivedFrom, answer))
        g.add((answer, PR.hasClaim, cn))
        g.add((ver_act, PROV.used, cn))
        sup = supports.get(c.claim_id)
        supported = {lk.pid for lk in sup.links if lk.supports} if sup else set()
        if sup:
            g.add((cn, PR.supportStatus, Literal(sup.status)))
        for k, q in enumerate(c.quantities):
            qn = iri(rid, f"c{c.index}", f"q{k}")
            g.add((qn, RDF.type, PR.Quantity))
            g.add((cn, PR.hasQuantity, qn))
            g.add((qn, PR.value, Literal(q.value, datatype=XSD.double)))
            g.add((qn, PR.scale, Literal(q.scale, datatype=XSD.double)))
            g.add((qn, PR.role, Literal(q.role)))
            for prop, val in ((PR.unit, q.unit), (PR.metric, q.metric), (PR.entity, q.entity),
                              (PR.period, q.period)):
                if val is not None:
                    g.add((qn, prop, Literal(val)))
        for p in ctx.passages:
            i = infl.get((c.claim_id, p.pid))
            cited = p.pid in c.citations
            if not cited and i is None:
                continue
            u = iri(rid, f"c{c.index}", "usage", p.pid)
            g.add((cn, PROV.qualifiedUsage, u))
            g.add((u, RDF.type, PROV.Usage))
            g.add((u, PROV.entity, pnode[p.pid]))
            g.add((u, PR.cited, Literal(cited)))
            g.add((u, PR.supports, Literal(p.pid in supported)))
            if i is not None:
                g.add((u, PR.influence, Literal(i.delta_claim, datatype=XSD.double)))
                if i.delta_value is not None:
                    g.add((u, PR.valueInfluence, Literal(i.delta_value, datatype=XSD.double)))
            if (c.claim_id, p.pid) in subs:
                g.add((u, PR.substitutionDelta, Literal(subs[(c.claim_id, p.pid)],
                                                        datatype=XSD.double)))
        v = verdicts.get(c.claim_id)
        if v is not None:
            g.add((cn, PR.verdict, Literal(v.verdict)))
            g.add((cn, PROV.wasGeneratedBy, ver_act))
            for f in v.violations:
                g.add((cn, PR.violates, Literal(f)))


def new_graph() -> Graph:
    g = Graph()
    g.bind("prov", PROV)
    g.bind("pr", PR)
    return g


def run_query(g: Graph, name: str, **bindings: float) -> list[dict[str, object]]:
    """Run queries/<name>.rq; numeric placeholders like {threshold} are filled from bindings."""
    text = (QUERIES_DIR / f"{name}.rq").read_text(encoding="utf-8")
    for k, v in bindings.items():
        text = text.replace("{" + k + "}", repr(float(v)))
    return [
        {str(var): (row[var].toPython() if row[var] is not None else None) for var in row.labels}
        for row in g.query(text)
    ]
