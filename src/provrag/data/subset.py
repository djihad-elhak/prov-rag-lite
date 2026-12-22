"""Select eligible FinQA items, draw a stratified subset, save/load/compare subset files.

The drawing procedure reproduces the one used to freeze `finqa_lite_v1`: one
`random.Random(seed)` is used first for the development draw, then for the evaluation draw.
"""
from __future__ import annotations

import collections
import json
import random
from pathlib import Path
from typing import Any

from provrag.data.program import (
    numbers_in_text,
    parse_number,
    program_args,
    program_ops,
    program_signature,
)
from provrag.schemas import FinQAExample, Subset, SubsetConfig, SubsetItem, SubsetPart


def is_eligible(
    ex: FinQAExample, allowed_ops: frozenset[str], min_ops: int = 1, max_ops: int = 2
) -> bool:
    """Item has min..max operations, all allowed, and every numeric argument in its gold facts.

    An argument counts as present if it, or its x100 or x0.01 form, appears among the numbers
    of the gold fact texts (rounded to 4 decimals). Items with a negative text key are skipped.
    """
    ops = program_ops(ex.program)
    if not (min_ops <= len(ops) <= max_ops) or not set(ops) <= allowed_ops:
        return False
    if any(key.startswith("text_-") for key in ex.gold_inds):
        return False
    available = {round(v, 4) for v in numbers_in_text(" ".join(ex.gold_inds.values()))}
    for arg in program_args(ex.program):
        value = parse_number(arg)
        if value is None:
            return False
        v = round(value, 4)
        candidates = (v, round(v * 100, 4), round(v / 100, 4))
        if not any(c in available for c in candidates):
            return False
    return True


def draw_stratified(
    examples: list[FinQAExample],
    n: int,
    rng: random.Random,
    allowed_ops: frozenset[str],
    min_ops: int = 1,
    max_ops: int = 2,
) -> list[FinQAExample]:
    """Draw about n eligible items, proportionally to program signature (at least 1 each)."""
    pool = [ex for ex in examples if is_eligible(ex, allowed_ops, min_ops, max_ops)]
    if not pool:
        return []
    groups: dict[str, list[FinQAExample]] = collections.defaultdict(list)
    for ex in pool:
        groups[program_signature(ex.program)].append(ex)
    out: list[FinQAExample] = []
    for _, items in sorted(groups.items()):
        rng.shuffle(items)
        out += items[: max(1, round(n * len(items) / len(pool)))]
    rng.shuffle(out)
    return out[:n]


def _items(examples: list[FinQAExample], split: str) -> tuple[SubsetItem, ...]:
    return tuple(
        SubsetItem(
            id=ex.id,
            split=split,
            program_signature=program_signature(ex.program),
            n_gold_facts=len(ex.gold_inds),
        )
        for ex in examples
    )


def build_subset(
    dev_examples: list[FinQAExample], eval_examples: list[FinQAExample], cfg: SubsetConfig
) -> Subset:
    """Draw the development part from dev_examples, then the evaluation part from eval_examples."""
    rng = random.Random(cfg.seed)
    dev = draw_stratified(
        dev_examples, cfg.n_development, rng, cfg.allowed_ops, cfg.min_ops, cfg.max_ops
    )
    ev = draw_stratified(
        eval_examples, cfg.n_evaluation, rng, cfg.allowed_ops, cfg.min_ops, cfg.max_ops
    )
    overlap = {ex.id for ex in dev} & {ex.id for ex in ev}
    if overlap:
        raise ValueError(f"development and evaluation overlap: {sorted(overlap)[:5]}")
    return Subset(
        name=cfg.name,
        seed=cfg.seed,
        finqa_commit=cfg.finqa_commit,
        selection_rule=cfg.selection_rule,
        development=SubsetPart(source=f"FinQA {cfg.development_file}", items=_items(dev, "dev")),
        evaluation=SubsetPart(source=f"FinQA {cfg.evaluation_file}", items=_items(ev, "eval")),
    )


def _part_to_dict(part: SubsetPart) -> dict[str, Any]:
    return {
        "source": part.source,
        "n": part.n,
        "ids": [
            {
                "id": it.id,
                "split": it.split,
                "program_signature": it.program_signature,
                "n_gold_facts": it.n_gold_facts,
            }
            for it in part.items
        ],
    }


def subset_to_dict(subset: Subset) -> dict[str, Any]:
    """Serialise with the key order of the frozen files."""
    return {
        "name": subset.name,
        "seed": subset.seed,
        "finqa_commit": subset.finqa_commit,
        "selection_rule": subset.selection_rule,
        "development": _part_to_dict(subset.development),
        "evaluation": _part_to_dict(subset.evaluation),
    }


def _part_from_dict(d: dict[str, Any]) -> SubsetPart:
    items = tuple(
        SubsetItem(
            id=x["id"],
            split=x["split"],
            program_signature=x["program_signature"],
            n_gold_facts=int(x["n_gold_facts"]),
        )
        for x in d["ids"]
    )
    if "n" in d and int(d["n"]) != len(items):
        raise ValueError(f"part declares n={d['n']} but lists {len(items)} ids")
    return SubsetPart(source=d.get("source", ""), items=items)


def subset_from_dict(d: dict[str, Any]) -> Subset:
    return Subset(
        name=d["name"],
        seed=int(d["seed"]),
        finqa_commit=d.get("finqa_commit", ""),
        selection_rule=d.get("selection_rule", ""),
        development=_part_from_dict(d["development"]),
        evaluation=_part_from_dict(d["evaluation"]),
    )


def save_subset(subset: Subset, path: str | Path, overwrite: bool = False) -> Path:
    """Write a subset file; refuses to replace an existing file unless overwrite=True."""
    path = Path(path)
    if path.exists() and not overwrite:
        raise FileExistsError(f"{path} exists; frozen subsets are not overwritten")
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as f:
        json.dump(subset_to_dict(subset), f, indent=1)
    return path


def load_subset(path: str | Path) -> Subset:
    with Path(path).open(encoding="utf-8") as f:
        return subset_from_dict(json.load(f))


def compare_subsets(expected: Subset, actual: Subset, max_report: int = 5) -> list[str]:
    """Human-readable differences; an empty list means the subsets are identical."""
    diffs: list[str] = []
    for attr in ("name", "seed", "finqa_commit", "selection_rule"):
        if getattr(expected, attr) != getattr(actual, attr):
            diffs.append(f"{attr}: {getattr(expected, attr)!r} != {getattr(actual, attr)!r}")
    for label in ("development", "evaluation"):
        e: SubsetPart = getattr(expected, label)
        a: SubsetPart = getattr(actual, label)
        if e.source != a.source:
            diffs.append(f"{label}.source: {e.source!r} != {a.source!r}")
        if e.n != a.n:
            diffs.append(f"{label}.n: {e.n} != {a.n}")
        if set(e.ids) != set(a.ids):
            missing = sorted(set(e.ids) - set(a.ids))[:max_report]
            extra = sorted(set(a.ids) - set(e.ids))[:max_report]
            diffs.append(f"{label}: id sets differ; missing {missing}, extra {extra}")
        elif e.ids != a.ids:
            diffs.append(f"{label}: same ids, different order")
        mismatched = [x.id for x, y in zip(e.items, a.items) if x.id == y.id and x != y]
        if mismatched:
            diffs.append(f"{label}: metadata differs for {mismatched[:max_report]}")
    return diffs
