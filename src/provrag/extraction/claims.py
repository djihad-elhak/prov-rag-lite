"""Split an answer into atomic claims: text up to each group of passage citations.

'X is $177.3 million [P2], while Y is $521.3 million [P6].' gives two claims, citing P2 and P6.
A segment that spans several sentences before a citation group gives one uncited claim per
earlier sentence and one cited claim for the last sentence. Text after the last citation
(other than punctuation) becomes uncited claims. The 'Final answer:' line is not a claim.
"""
from __future__ import annotations

import re

from provrag.generation.parse import FINAL_RE

GROUP_RE = re.compile(r"(?:\[\s*P\d+(?:\s*,\s*P\d+)*\s*\][\s,;]*)+")
PID_RE = re.compile(r"P\d+")
SENT_SPLIT_RE = re.compile(r"(?<=[.!?])\s+(?=\S)|\n+")
LEAD_TRIM = " \t\n,;:.)"


def _sentences(body: str, start: int, end: int) -> list[tuple[int, int]]:
    """Sentence spans within body[start:end], trimmed; pieces without letters or digits dropped."""
    pieces: list[tuple[int, int]] = []
    prev = start
    for m in SENT_SPLIT_RE.finditer(body, start, end):
        pieces.append((prev, m.start()))
        prev = m.end()
    pieces.append((prev, end))
    spans: list[tuple[int, int]] = []
    for s, e in pieces:
        while s < e and body[s] in LEAD_TRIM:
            s += 1
        while e > s and body[e - 1].isspace():
            e -= 1
        if s < e and any(ch.isalnum() for ch in body[s:e]):
            spans.append((s, e))
    return spans


def segment_claims(response: str) -> list[tuple[int, int, tuple[str, ...]]]:
    """(char_start, char_end, citations) for each claim, in order."""
    final = FINAL_RE.search(response)
    body = response[: final.start()] if final else response
    out: list[tuple[int, int, tuple[str, ...]]] = []
    pos = 0
    for g in GROUP_RE.finditer(body):
        cites = tuple(dict.fromkeys(PID_RE.findall(g.group(0))))
        sents = _sentences(body, pos, g.start())
        if sents:
            out += [(s, e, ()) for s, e in sents[:-1]]
            out.append((sents[-1][0], sents[-1][1], cites))
        elif out:  # citations right after a previous group or sentence: attach to it
            s, e, prev = out[-1]
            out[-1] = (s, e, tuple(dict.fromkeys(prev + cites)))
        pos = g.end()
    out += [(s, e, ()) for s, e in _sentences(body, pos, len(body))]
    return out
