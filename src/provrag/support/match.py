"""Support check: does a cited passage contain the claim's value?

A passage number p matches a claim value v written with d decimals if round(p, d) == v
(the claim may round the passage figure), or, for percentages, if round(100 p, d) == v or
round(p / 100, d) == v (ratio vs percent). Years are not checked (see extraction rules).
Known limitation: FinQA writes an em dash as '2014', so a claim value 2014 can match a dash.
"""
from __future__ import annotations

import re

from provrag.data.program import NUMBER_RE, numbers_in_text
from provrag.schemas import Claim, ClaimSupport, Passage, Quantity, SupportLink


def value_matches(q: Quantity, passage_numbers: list[float]) -> bool:
    d = q.decimals
    target = round(abs(q.value), d)
    for p in passage_numbers:
        candidates = [abs(p)]
        if q.unit == "%":
            candidates += [abs(p) * 100, abs(p) / 100]
        if any(round(c, d) == target for c in candidates):
            return True
    return False


def find_in_passage(q: Quantity, passage: Passage) -> re.Match[str] | None:
    """First number in the passage text that matches the claim value (for substitution)."""
    for m in NUMBER_RE.finditer(passage.text):
        try:
            value = float(m.group(0).replace(",", ""))
        except ValueError:
            continue
        if value_matches(q, [value]):
            return m
    return None


def passage_contains(q: Quantity, passage: Passage) -> bool:
    return value_matches(q, numbers_in_text(passage.text))


def check_support(claim: Claim, passages: dict[str, Passage]) -> ClaimSupport:
    values = claim.checkable
    cited = [passages[pid] for pid in claim.citations if pid in passages]
    links = []
    for p in cited:
        matched = tuple(q.raw for q in values if passage_contains(q, p))
        links.append(SupportLink(claim.claim_id, p.pid, bool(matched), matched))
    found = {raw for link in links for raw in link.matched}
    missing = tuple(q.raw for q in values if q.raw not in found)
    if not values:
        status = "no_values"
    elif not claim.citations:
        status = "uncited"
    elif not missing:
        status = "supported"
    elif len(missing) < len(values):
        status = "partial"
    else:
        status = "unsupported"
    return ClaimSupport(claim.claim_id, status, tuple(links), missing)
