"""Error injection E1-E6 (M5): corrupt one claim of a correct answer by editing its text.

Each perturbation returns (new_response, description) or None when it does not apply:
- E1 wrong value: a supported value is multiplied by 1.37 (same format).
- E2 wrong period: a year in the claim is replaced by the previous year.
- E3 wrong scale/unit: million <-> billion, thousand -> million; a $ value without scale
  word gets ' billion'.
- E4 wrong entity/metric: the metric phrase is replaced by the row label of another table
  passage in the context that has content words, none shared with the metric.
- E5 wrong arithmetic: the result of a written calculation is multiplied by 1.37.
- E6 swapped citation: one cited passage id is replaced by a non-gold passage that contains
  none of the claim's values.
"""
from __future__ import annotations

import random
import re
from collections import Counter

from provrag.extraction.claims import GROUP_RE
from provrag.extraction.extract import extract_claims
from provrag.extraction.quantities import NUM_RE, is_year
from provrag.influence.loo import perturb
from provrag.schemas import ERROR_TYPES, Claim, ClaimSupport, Context, Injection
from provrag.support.match import passage_contains
from provrag.verification.checker import content_words

SCALE_SWAP = {"million": "billion", "billion": "million", "thousand": "million",
              "mn": "bn", "bn": "mn"}
ROW_LABEL_RE = re.compile(r"\bthe (.+?) of ")


def _edit(response: str, start: int, end: int, new: str) -> str:
    return response[:start] + new + response[end:]


def e1_wrong_value(response: str, claim: Claim, support: ClaimSupport | None, ctx: Context):
    matched = {raw for lk in (support.links if support else ()) for raw in lk.matched}
    for q in claim.quantities:
        if q.role in ("stated", "operand") and q.raw in matched:
            new = perturb(q.raw)
            return _edit(response, q.char_start, q.char_end, new), f"{q.raw} -> {new}"
    return None


def e2_wrong_period(response: str, claim: Claim, support, ctx: Context):
    for m in NUM_RE.finditer(claim.text):
        if is_year(m):
            y = int(m.group("num"))
            s = claim.char_start + m.start("num")
            return _edit(response, s, s + 4, str(y - 1)), f"{y} -> {y - 1}"
    return None


def e3_wrong_scale(response: str, claim: Claim, support, ctx: Context):
    for q in claim.quantities:
        if q.role != "stated":
            continue
        after = response[q.char_end:]
        m = re.match(r"(\s*)(thousand|million|billion|mn|bn)\b", after, re.IGNORECASE)
        if m:
            word = m.group(2)
            new = SCALE_SWAP[word.lower()]
            s = q.char_end + m.start(2)
            return _edit(response, s, s + len(word), new), f"{word} -> {new}"
        if q.unit == "USD":
            return _edit(response, q.char_end, q.char_end, " billion"), f"{q.raw} -> {q.raw} billion"
    return None


def e4_wrong_metric(response: str, claim: Claim, support, ctx: Context):
    labels = []
    for p in ctx.passages:
        if p.kind == "table":
            m = ROW_LABEL_RE.search(p.text)
            if m:
                labels.append(m.group(1).strip())
    for q in claim.quantities:
        if q.role != "stated" or not q.metric:
            continue
        m = re.search(re.escape(q.metric), claim.text, re.IGNORECASE)
        if not m:
            continue
        for label in labels:
            words = content_words(label)
            if words and not (words & content_words(q.metric)):
                s, e = claim.char_start + m.start(), claim.char_start + m.end()
                return _edit(response, s, e, label), f"'{q.metric}' -> '{label}'"
    return None


def e5_wrong_arithmetic(response: str, claim: Claim, support, ctx: Context):
    for q in claim.quantities:
        if q.role == "result":
            new = perturb(q.raw)
            return _edit(response, q.char_start, q.char_end, new), f"result {q.raw} -> {new}"
    return None


def e6_swapped_citation(response: str, claim: Claim, support, ctx: Context):
    if not claim.citations:
        return None
    g = GROUP_RE.match(response, claim.char_end) or GROUP_RE.search(response, claim.char_end)
    if g is None:
        return None
    values = claim.checkable
    candidates = [
        p.pid for p in ctx.passages
        if p.pid not in claim.citations and not p.is_gold
        and not any(passage_contains(q, p) for q in values)
    ]
    if not candidates:
        return None
    old = claim.citations[0]
    m = re.search(rf"\b{old}\b", g.group(0))
    if m is None:
        return None
    s = g.start() + m.start()
    return _edit(response, s, s + len(old), candidates[0]), f"[{old}] -> [{candidates[0]}]"


PERTURBATIONS = {
    "E1": e1_wrong_value, "E2": e2_wrong_period, "E3": e3_wrong_scale,
    "E4": e4_wrong_metric, "E5": e5_wrong_arithmetic, "E6": e6_swapped_citation,
}


def apply(error_type: str, response: str, claim: Claim, support, ctx: Context):
    """Corrupt `claim`; None if not applicable or if the answer's claim structure changes."""
    out = PERTURBATIONS[error_type](response, claim, support, ctx)
    if out is None:
        return None
    new_response, desc = out
    before = extract_claims(ctx.context_id, ctx.item_id, response)
    after = extract_claims(ctx.context_id, ctx.item_id, new_response)
    if len(before) != len(after) or new_response == response:
        return None
    return new_response, desc


def inject_answers(
    answers: list[tuple[Context, str, list[Claim], dict[str, ClaimSupport]]],
    per_answer: int,
    seed: int,
) -> list[Injection]:
    """Up to `per_answer` corruptions per answer, distinct error types, balancing type counts.

    Target claims are numeric claims with citations (the ones the configurations judge).
    """
    counts: Counter[str] = Counter()
    out: list[Injection] = []
    for ctx, response, claims, supports in answers:
        rng = random.Random(f"{seed}|{ctx.context_id}")
        targets = [c for c in claims if c.citations and (c.checkable or c.calculations)]
        if not targets:
            continue
        order = sorted(ERROR_TYPES, key=lambda t: (counts[t], rng.random()))
        k = 0
        for et in order:
            if k >= per_answer:
                break
            for c in rng.sample(targets, len(targets)):
                res = apply(et, response, c, supports.get(c.claim_id), ctx)
                if res is None:
                    continue
                new_response, desc = res
                out.append(Injection(
                    response_id=f"{ctx.context_id}#inj{k}", context_id=ctx.context_id,
                    item_id=ctx.item_id, split=ctx.split, error_type=et, target_index=c.index,
                    original_response=response, response=new_response, description=desc,
                ))
                counts[et] += 1
                k += 1
                break
    return out
