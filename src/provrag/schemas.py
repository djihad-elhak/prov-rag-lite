"""Shared typed records passed between pipeline stages.

M0 defines the FinQA example, the subset records and the subset configuration.
Passage, Claim, Quantity, Usage and Verdict are added in M1-M4 when first needed.
"""
from __future__ import annotations

from dataclasses import dataclass, field


@dataclass(frozen=True)
class FinQAExample:
    """One FinQA item, reduced to the fields this project uses."""

    id: str
    filename: str
    pre_text: tuple[str, ...]
    post_text: tuple[str, ...]
    table: tuple[tuple[str, ...], ...]
    question: str
    answer: str
    program: str
    gold_inds: dict[str, str] = field(default_factory=dict)
    exe_ans: float | str | None = None

    @property
    def text_sentences(self) -> tuple[str, ...]:
        """pre_text followed by post_text: the index space assumed for `text_N` gold keys."""
        return self.pre_text + self.post_text


@dataclass(frozen=True)
class SubsetItem:
    """One selected id with the metadata stored in the frozen subset file."""

    id: str
    split: str  # "dev" or "eval"
    program_signature: str
    n_gold_facts: int


@dataclass(frozen=True)
class SubsetPart:
    """The development or the evaluation part of a subset."""

    source: str
    items: tuple[SubsetItem, ...]

    @property
    def n(self) -> int:
        return len(self.items)

    @property
    def ids(self) -> list[str]:
        return [item.id for item in self.items]


@dataclass(frozen=True)
class Subset:
    """A frozen subset, as stored in `data/subsets/<name>.json`."""

    name: str
    seed: int
    finqa_commit: str
    selection_rule: str
    development: SubsetPart
    evaluation: SubsetPart


@dataclass(frozen=True)
class SubsetConfig:
    """Subset selection settings, read from `configs/data.yaml`."""

    name: str
    seed: int
    finqa_dir: str
    finqa_commit: str
    development_file: str
    evaluation_file: str
    subset_path: str
    n_development: int
    n_evaluation: int
    allowed_ops: frozenset[str]
    min_ops: int
    max_ops: int
    selection_rule: str
