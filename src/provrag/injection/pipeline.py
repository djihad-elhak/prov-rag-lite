"""Build injected-error answers from correct model answers and process them like real ones (M5).

Correct answer = parses (final number, cited sentence, known ids) and its final number matches
the gold answer loosely (generation.review). Injected answers are re-extracted and
support-checked; influence for them is scored separately (cited passages of the target claim).
"""
from __future__ import annotations

from pathlib import Path

from provrag.extraction.extract import extract_claims
from provrag.generation.review import review
from provrag.injection.perturb import inject_answers
from provrag.schemas import Claim, ClaimSupport, Context, Generation, Injection
from provrag.support.match import check_support
from provrag.utils.io import read_jsonl, write_jsonl


def correct_answers(contexts: dict[str, Context], gens: list[Generation]) -> list[Generation]:
    out = []
    for g in gens:
        r = review(contexts[g.context_id], g)
        if r.parses and r.correct:
            out.append(g)
    return out


def build_injections(
    contexts: dict[str, Context],
    gens: list[Generation],
    claims: list[Claim],
    supports: list[ClaimSupport],
    per_answer: int,
    seed: int,
) -> list[Injection]:
    by_ctx: dict[str, list[Claim]] = {}
    for c in claims:
        by_ctx.setdefault(c.context_id, []).append(c)
    sup = {s.claim_id: s for s in supports}
    answers = [
        (contexts[g.context_id], g.response, by_ctx.get(g.context_id, []), sup)
        for g in correct_answers(contexts, gens)
    ]
    return inject_answers(answers, per_answer, seed)


def injected_claims(
    inj: Injection, ctx: Context
) -> tuple[list[Claim], dict[str, ClaimSupport]]:
    """Claims of the corrupted answer; claim ids are '<response_id>#c<k>'."""
    claims = extract_claims(inj.response_id, inj.item_id, inj.response)
    claims = [  # keep context_id pointing at the real context
        Claim(c.claim_id, inj.context_id, c.item_id, c.index, c.text, c.char_start, c.char_end,
              c.citations, c.quantities, c.calculations)
        for c in claims
    ]
    passages = {p.pid: p for p in ctx.passages}
    return claims, {c.claim_id: check_support(c, passages) for c in claims}


def save_injections(path: str | Path, injections: list[Injection]) -> Path:
    return write_jsonl(path, (i.to_dict() for i in injections))


def load_injections(path: str | Path) -> list[Injection]:
    return [Injection.from_dict(d) for d in read_jsonl(path)]
