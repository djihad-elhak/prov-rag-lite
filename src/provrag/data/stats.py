"""Descriptive statistics of a FinQA split, used to fill docs/data-notes.md."""
from __future__ import annotations

from collections import Counter
from dataclasses import dataclass, field

from provrag.data.loader import parse_gold_key
from provrag.data.program import program_ops
from provrag.schemas import FinQAExample


@dataclass
class SplitStats:
    n_examples: int = 0
    op_counts: Counter[str] = field(default_factory=Counter)
    program_lengths: Counter[int] = field(default_factory=Counter)
    gold_key_kinds: Counter[str] = field(default_factory=Counter)  # text / table / malformed
    negative_text_keys: list[tuple[str, str]] = field(default_factory=list)


def split_stats(examples: list[FinQAExample]) -> SplitStats:
    stats = SplitStats(n_examples=len(examples))
    for ex in examples:
        ops = program_ops(ex.program)
        if ops:
            stats.op_counts.update(ops)
            stats.program_lengths[len(ops)] += 1
        for key in ex.gold_inds:
            parsed = parse_gold_key(key)
            if parsed is None:
                stats.gold_key_kinds["malformed"] += 1
                continue
            stats.gold_key_kinds[parsed[0]] += 1
            if parsed[0] == "text" and parsed[1] < 0:
                stats.negative_text_keys.append((ex.id, key))
    return stats
