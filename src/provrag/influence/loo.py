"""Leave-one-out influence and the substitution test (M3).

Delta_i(z) = log P(z | q, C) - log P(z | q, C minus c_i), with z the tokens of a claim
(citation markers excluded) or of the claim's checkable numbers. One call to
`score_variants` scores the response under the full context, each leave-one-out context and
each substitution context; variants reuse the full-context key-value cache.
"""
from __future__ import annotations

import time
from dataclasses import dataclass

from provrag.generation.model import TokenScores
from provrag.generation.prompts import build_messages
from provrag.schemas import (
    Claim,
    ClaimInfluence,
    ClaimSupport,
    Context,
    InfluenceResult,
    SubstitutionResult,
)
from provrag.support.match import find_in_passage


def span_sum(scores: TokenScores, spans: list[tuple[int, int]]) -> float:
    """Sum of log-probs of tokens overlapping any of the char spans."""
    total = 0.0
    for lp, (s, e) in zip(scores.logprobs, scores.offsets):
        if any(s < b and e > a for a, b in spans):
            total += lp
    return total


def perturb(raw: str) -> str:
    """A different number with the same format: x1.37 (or 7 for zero), same decimals."""
    clean = raw.replace(",", "")
    decimals = len(clean.split(".")[1]) if "." in clean else 0
    value = float(clean)
    new = round(value * 1.37, decimals) if value != 0 else 7.0
    if new == value:
        new = value + 10 ** (-decimals) * 7
    return f"{new:.{decimals}f}"


@dataclass(frozen=True)
class PlannedSubstitution:
    claim: Claim
    pid: str
    quantity_index: int
    passage_raw: str
    replacement: str
    new_text: str


def plan_substitutions(
    ctx: Context, claims: list[Claim], supports: dict[str, ClaimSupport]
) -> list[PlannedSubstitution]:
    """One substitution per (claim, cited passage, matched value); deduplicated per passage number."""
    passages = {p.pid: p for p in ctx.passages}
    planned: list[PlannedSubstitution] = []
    for c in claims:
        sup = supports.get(c.claim_id)
        if sup is None:
            continue
        for link in sup.links:
            if not link.supports:
                continue
            p = passages[link.pid]
            for qi, q in enumerate(c.quantities):
                if q.role not in ("stated", "operand") or q.raw not in link.matched:
                    continue
                m = find_in_passage(q, p)
                if m is None:
                    continue
                rep = perturb(m.group(0))
                new_text = p.text[: m.start()] + rep + p.text[m.end():]
                planned.append(PlannedSubstitution(c, p.pid, qi, m.group(0), rep, new_text))
    return planned


def value_spans(claim: Claim) -> list[tuple[int, int]]:
    return [(q.char_start, q.char_end) for q in claim.checkable]


def compute_influence(
    model,
    ctx: Context,
    response: str,
    claims: list[Claim],
    supports: dict[str, ClaimSupport],
    prompt_version: str = "v1",
    pids: list[str] | None = None,
    substitute: bool = True,
    response_id: str | None = None,
    git_commit: str = "unknown",
) -> InfluenceResult:
    """Leave-one-out over `pids` (default: every passage) and, optionally, substitutions."""
    t0 = time.perf_counter()
    loo_pids = pids if pids is not None else [p.pid for p in ctx.passages]
    base_msgs = build_messages(ctx, prompt_version)
    variants = [build_messages(ctx, prompt_version, exclude=frozenset({pid})) for pid in loo_pids]
    planned = plan_substitutions(ctx, claims, supports) if substitute else []
    variants += [
        build_messages(ctx, prompt_version, replace={s.pid: s.new_text}) for s in planned
    ]
    base, scored = model.score_variants(base_msgs, variants, response)
    loo, subs = scored[: len(loo_pids)], scored[len(loo_pids):]

    influences = []
    for c in claims:
        claim_span = [(c.char_start, c.char_end)]
        vspans = value_spans(c)
        base_claim = span_sum(base, claim_span)
        base_value = span_sum(base, vspans) if vspans else None
        for pid, sc in zip(loo_pids, loo):
            influences.append(
                ClaimInfluence(
                    claim_id=c.claim_id,
                    pid=pid,
                    cited=pid in c.citations,
                    delta_claim=base_claim - span_sum(sc, claim_span),
                    delta_value=None if base_value is None else base_value - span_sum(sc, vspans),
                )
            )
    substitutions = []
    for s, sc in zip(planned, subs):
        q = s.claim.quantities[s.quantity_index]
        span = [(q.char_start, q.char_end)]
        substitutions.append(
            SubstitutionResult(
                claim_id=s.claim.claim_id,
                pid=s.pid,
                quantity_raw=q.raw,
                passage_raw=s.passage_raw,
                replacement=s.replacement,
                delta_value=span_sum(base, span) - span_sum(sc, span),
            )
        )
    return InfluenceResult(
        response_id=response_id or ctx.context_id,
        context_id=ctx.context_id,
        model=getattr(model, "name", "unknown"),
        base_logprob=base.total,
        delta_response={pid: base.total - sc.total for pid, sc in zip(loo_pids, loo)},
        influences=tuple(influences),
        substitutions=tuple(substitutions),
        forward_passes=1 + len(variants),
        seconds=round(time.perf_counter() - t0, 3),
        git_commit=git_commit,
    )
