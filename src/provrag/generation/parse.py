"""Split an answer into sentences with their passage citations, and read the final answer.

This is only the citation layer needed in M1; claim and quantity extraction is M2.
Accepted citation forms: [P2], [P1][P3], [P1, P3]. Citations placed right after a sentence's
final period ("... 2020. [P1]") are attached to that sentence.
"""
from __future__ import annotations

import re

from provrag.schemas import CitedSentence, ParsedAnswer

CITE_RE = re.compile(r"\[\s*(P\d+(?:\s*,\s*P\d+)*)\s*\]")
LEADING_CITES_RE = re.compile(r"^\s*(?:\[\s*P\d+(?:\s*,\s*P\d+)*\s*\]\s*)+")
FINAL_RE = re.compile(r"final answer\s*[:\-]\s*(.*)", re.IGNORECASE)
# Sentence end: . ! ? followed by whitespace or end (so 5.0 and 1,200.5 do not split), or a newline.
BOUNDARY_RE = re.compile(r"(?<=[.!?])\s+|\n+")
NUMBER_RE = re.compile(r"-?\$?\s*\(?-?\d[\d,]*(?:\.\d+)?\)?\s*%?")


def _cites(text: str) -> list[str]:
    out: list[str] = []
    for m in CITE_RE.finditer(text):
        out += [c.strip() for c in m.group(1).split(",")]
    return out


def _clean(text: str) -> str:
    return " ".join(CITE_RE.sub(" ", text).split())


def parse_final_value(answer: str | None) -> float | None:
    """'5.0%' -> 5.0, '$ 1,200' -> 1200.0, '(3.5)' -> -3.5; None if no number."""
    if not answer:
        return None
    m = NUMBER_RE.search(answer)
    if m is None:
        return None
    raw = m.group(0)
    negative = "-" in raw or ("(" in raw and ")" in raw)
    digits = re.sub(r"[^\d.]", "", raw)
    try:
        value = float(digits)
    except ValueError:
        return None
    return -value if negative else value


def parse_answer(response: str, known_pids: set[str] | None = None) -> ParsedAnswer:
    """Sentences (with char offsets into `response`) and the final answer."""
    final_match = FINAL_RE.search(response)
    body_end = final_match.start() if final_match else len(response)
    final_answer = final_match.group(1).strip().splitlines()[0].strip() if final_match else None
    if final_answer == "":
        final_answer = None

    # Raw segments with offsets.
    segments: list[tuple[int, int]] = []
    start = 0
    body = response[:body_end]
    for m in BOUNDARY_RE.finditer(body):
        segments.append((start, m.start()))
        start = m.end()
    segments.append((start, len(body)))

    # Move leading citations of a segment onto the previous segment.
    merged: list[list] = []  # [start, end, extra_citations]
    for s, e in segments:
        seg = body[s:e]
        lead = LEADING_CITES_RE.match(seg)
        if lead and merged:
            merged[-1][2] += _cites(lead.group(0))
            s += lead.end()
        merged.append([s, e, []])

    sentences: list[CitedSentence] = []
    for s, e, extra in merged:
        raw = body[s:e]
        text = _clean(raw)
        cites = _cites(raw) + extra
        if not text or text in {".", "!", "?"}:
            if cites and sentences:  # stray citations: attach to previous sentence
                prev = sentences[-1]
                sentences[-1] = CitedSentence(
                    prev.index, prev.text, tuple(dict.fromkeys(prev.citations + tuple(cites))),
                    prev.char_start, e,
                )
            continue
        sentences.append(
            CitedSentence(
                index=len(sentences),
                text=text,
                citations=tuple(dict.fromkeys(cites)),  # dedupe, keep order
                char_start=s,
                char_end=e,
            )
        )

    all_cites = {c for s in sentences for c in s.citations}
    unknown = tuple(sorted(all_cites - known_pids)) if known_pids is not None else ()
    return ParsedAnswer(
        sentences=tuple(sentences),
        final_answer=final_answer,
        final_value=parse_final_value(final_answer),
        unknown_citations=unknown,
    )
