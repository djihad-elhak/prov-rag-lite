"""Build controlled contexts: the gold facts of an item plus distractors from the same report.

Passages are report sentences (pre_text + post_text, indexed as FinQA's `text_N`) and table rows
(indexed as `table_N`). Row 0 can be a gold fact (17 dev/test items, where PDF extraction put a data row in the header
position) but is never used as a distractor: a real header verbalises to a sentence with no fact. All table rows, gold ones included, are rendered
with the same template as FinQA's `gold_inds`, so gold passages cannot be told apart by format.

Determinism: distractor ties are broken by a random draw seeded on (seed, item id), and the
presentation order by a draw seeded on (seed, item id, n). The distractor ranking does not
depend on n, so the n=8 context contains every passage of the n=6 context.
"""
from __future__ import annotations

import logging
import random
import re
from dataclasses import dataclass

from provrag.data.loader import parse_gold_key
from provrag.schemas import Context, FinQAExample, Passage
from provrag.utils.io import stable_int

logger = logging.getLogger(__name__)

STRATEGIES = ("overlap", "random")
TOKEN_RE = re.compile(r"[a-z0-9]+(?:\.[0-9]+)?")
# Small closed list: enough to stop "the", "of", "in" from driving the overlap ranking.
STOPWORDS = frozenset({
    "a", "an", "and", "are", "as", "at", "be", "by", "for", "from", "has", "have", "in", "is",
    "it", "its", "of", "on", "or", "that", "the", "this", "to", "was", "were", "what", "which",
    "with", "during", "how", "much", "many", "total",
})


@dataclass(frozen=True)
class SourcePassage:
    """A candidate passage before numbering."""

    source_key: str
    kind: str
    text: str


def verbalise_row(table: tuple[tuple[str, ...], ...], i: int) -> str:
    """Row i of the table in FinQA's gold_inds form (verified on all splits, up to whitespace).

    '<header[0]> the <row[0]> of <header[j]> is <row[j]> ; ...' for j >= 1.
    """
    header, row = table[0], table[i]
    parts = [f"the {row[0]} of {header[j]} is {row[j]} ;" for j in range(1, len(row))]
    prefix = f"{header[0]} " if header[0].strip() else ""
    return prefix + " ".join(parts)


def source_passages(ex: FinQAExample) -> list[SourcePassage]:
    """Every sentence and every table row (header row included) of the report, keyed like gold_inds."""
    out = [SourcePassage(f"text_{i}", "text", s) for i, s in enumerate(ex.text_sentences)]
    out += [
        SourcePassage(f"table_{i}", "table", verbalise_row(ex.table, i))
        for i in range(len(ex.table))
    ]
    return out


def _tokens(text: str) -> set[str]:
    return {t for t in TOKEN_RE.findall(text.lower()) if t not in STOPWORDS}


def overlap_score(question: str, text: str) -> int:
    """Number of distinct content tokens shared with the question."""
    return len(_tokens(question) & _tokens(text))


def rank_distractors(
    ex: FinQAExample, seed: int, strategy: str = "overlap", min_tokens: int = 4
) -> list[SourcePassage]:
    """Non-gold passages of the report, best distractor first. Independent of n."""
    if strategy not in STRATEGIES:
        raise ValueError(f"unknown distractor strategy {strategy!r}; use one of {STRATEGIES}")
    gold = set(ex.gold_inds)
    candidates = [
        p for p in source_passages(ex)
        if p.source_key not in gold
        and p.source_key != "table_0"
        and len(p.text.split()) >= min_tokens
    ]
    rng = random.Random(stable_int(seed, ex.id, "distractors"))
    tiebreak = {p.source_key: rng.random() for p in candidates}
    if strategy == "random":
        return sorted(candidates, key=lambda p: tiebreak[p.source_key])
    return sorted(
        candidates, key=lambda p: (-overlap_score(ex.question, p.text), tiebreak[p.source_key])
    )


def gold_passages(ex: FinQAExample) -> list[SourcePassage]:
    """Gold facts as passages, re-rendered from the report so their format matches distractors."""
    by_key = {p.source_key: p for p in source_passages(ex)}
    out = []
    for key in ex.gold_inds:
        parsed = parse_gold_key(key)
        if parsed is None or key not in by_key:
            raise ValueError(f"{ex.id}: gold key {key} does not match a sentence or table row")
        out.append(by_key[key])
    return out


def build_context(
    ex: FinQAExample,
    split: str,
    n: int,
    seed: int,
    strategy: str = "overlap",
    min_tokens: int = 4,
) -> Context:
    """Gold passages plus the top-ranked distractors up to n passages, in a shuffled order."""
    gold = gold_passages(ex)
    if len(gold) > n:
        raise ValueError(f"{ex.id}: {len(gold)} gold facts do not fit in n={n}")
    distractors = rank_distractors(ex, seed, strategy, min_tokens)[: n - len(gold)]
    if len(gold) + len(distractors) < n:
        logger.warning(
            "%s: only %d passages available for n=%d", ex.id, len(gold) + len(distractors), n
        )
    chosen = [(p, True) for p in gold] + [(p, False) for p in distractors]
    random.Random(stable_int(seed, ex.id, n, "order")).shuffle(chosen)
    passages = tuple(
        Passage(pid=f"P{i}", source_key=p.source_key, kind=p.kind, text=p.text, is_gold=is_gold)
        for i, (p, is_gold) in enumerate(chosen, start=1)
    )
    return Context(
        item_id=ex.id,
        split=split,
        n=n,
        question=ex.question,
        passages=passages,
        gold_program=ex.program,
        gold_answer=ex.exe_ans,
        strategy=strategy,
    )
