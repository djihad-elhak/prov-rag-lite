"""Locate a claim value in a cited passage and describe its local context.

For a table passage (FinQA template '<h0> the <row> of <col> is <cell> ; ...') the local context
is the matching '<row> of <col>' chunk; for a sentence passage, the sentence. Scale comes from
'in thousands/millions/billions' anywhere in the passage or a scale word after the number.
"""
from __future__ import annotations

import re
from dataclasses import dataclass

from provrag.extraction.quantities import years_in
from provrag.schemas import Passage, Quantity
from provrag.support.match import value_matches

PASSAGE_SCALE_RE = re.compile(r"\bin\s+(thousands|millions|billions)\b", re.IGNORECASE)
AFTER_SCALE_RE = re.compile(r"^\s*(thousand|million|billion)s?\b", re.IGNORECASE)
NUMBER_SPAN_RE = re.compile(r"-?\d[\d,]*\.?\d*")
SCALE_WORDS = {"thousand": 1e3, "million": 1e6, "billion": 1e9}


@dataclass(frozen=True)
class Evidence:
    pid: str
    raw: str  # passage number string
    local: str  # chunk or sentence that contains it (labels only, for tables)
    scale: float | None  # None if unknown
    percent: bool  # passage number is followed by %
    years: tuple[int, ...]  # years in the local labels (not the cell value itself)


def _chunks(text: str) -> list[tuple[int, int]]:
    spans, start = [], 0
    for m in re.finditer(r" ; ?", text):
        spans.append((start, m.start()))
        start = m.end()
    spans.append((start, len(text)))
    return spans


def find_evidence(q: Quantity, passage: Passage) -> Evidence | None:
    text = passage.text
    for m in NUMBER_SPAN_RE.finditer(text):
        try:
            value = float(m.group(0).replace(",", "").rstrip("."))
        except ValueError:
            continue
        if not value_matches(q, [value]):
            continue
        after = text[m.end():]
        scale = None
        sm = AFTER_SCALE_RE.match(after)
        if sm:
            scale = SCALE_WORDS[sm.group(1).lower()]
        else:
            pm = PASSAGE_SCALE_RE.search(text)
            if pm:
                scale = SCALE_WORDS[pm.group(1).lower().rstrip("s")]
        percent = after.lstrip().startswith("%")
        if passage.kind == "table":
            cs, ce = next(((s, e) for s, e in _chunks(text) if s <= m.start() < e), (0, len(text)))
            chunk = text[cs:ce]
            labels = chunk[: m.start() - cs]  # '<row> of <col> is' part, without the cell value
            local, years = labels, tuple(years_in(labels))
        else:
            local = text
            years = tuple(y for y in years_in(text) if str(y) != m.group(0))
        return Evidence(passage.pid, m.group(0), local, scale, percent, years)
    return None
