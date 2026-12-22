"""Labelled claim records for the four configurations (M5).

Clean claims: numeric claims with citations from correct model answers (label None).
Corrupted claims: the target claim of each injected answer (label E1..E6).
Claims whose influence has not been scored (e.g. an interrupted run) are left out, so that
all configurations are compared on the same claims.
"""
from __future__ import annotations

from provrag.injection.pipeline import correct_answers, injected_claims
from provrag.schemas import (
    Claim,
    ClaimRecord,
    ClaimSupport,
    Context,
    Generation,
    InfluenceResult,
    Injection,
    VerifyConfig,
)
from provrag.verification.checker import verify_claim


def _min_deltas(claim: Claim, infl: InfluenceResult | None) -> tuple[float | None, float | None]:
    if infl is None or not claim.citations:
        return None, None
    rows = [i for i in infl.influences if i.claim_id == claim.claim_id and i.pid in claim.citations]
    if not rows:
        return None, None
    values = [i.delta_value for i in rows if i.delta_value is not None]
    return min(i.delta_claim for i in rows), (min(values) if values else None)


def judged(claim: Claim) -> bool:
    return bool(claim.citations) and bool(claim.checkable or claim.calculations)


def _record(
    rid: str, claim: Claim, split: str, label: str | None, sup: ClaimSupport,
    infl: InfluenceResult | None, ctx: Context, vcfg: VerifyConfig,
) -> ClaimRecord:
    v = verify_claim(claim, {p.pid: p for p in ctx.passages}, vcfg)
    dc, dv = _min_deltas(claim, infl)
    return ClaimRecord(rid, claim.item_id, split, label, claim.text, bool(claim.citations),
                       sup.status, dc, dv, v.verdict, tuple(v.violations))


def build_records(
    split: str,
    contexts: dict[str, Context],
    gens: list[Generation],
    claims: list[Claim],
    supports: list[ClaimSupport],
    influences: list[InfluenceResult],
    injections: list[Injection],
    inj_influences: list[InfluenceResult],
    vcfg: VerifyConfig,
) -> list[ClaimRecord]:
    sup = {s.claim_id: s for s in supports}
    infl = {r.response_id: r for r in influences}
    inj_infl = {r.response_id: r for r in inj_influences}
    split_gens = [g for g in gens if contexts[g.context_id].split == split]
    out: list[ClaimRecord] = []
    for g in correct_answers(contexts, split_gens):
        if g.context_id not in infl:
            continue
        for c in claims:
            if c.context_id == g.context_id and judged(c):
                out.append(_record(c.claim_id, c, split, None, sup[c.claim_id],
                                   infl[g.context_id], contexts[g.context_id], vcfg))
    for inj in injections:
        if inj.split != split:
            continue
        ctx = contexts[inj.context_id]
        iclaims, isup = injected_claims(inj, ctx)
        target = iclaims[inj.target_index]
        r = inj_infl.get(inj.response_id)
        if target.citations and r is None:
            continue  # not scored yet
        out.append(_record(target.claim_id, target, split, inj.error_type,
                           isup[target.claim_id], r, ctx, vcfg))
    return out
