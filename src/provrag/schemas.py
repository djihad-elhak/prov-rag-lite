"""Shared typed records passed between pipeline stages.

M0: FinQA example, subset records, subset configuration.
M1: Passage, Context, Generation, CitedSentence, ParsedAnswer.
Claim, Quantity, Usage and Verdict are added in M2-M4 when first needed.
"""
from __future__ import annotations

from dataclasses import asdict, dataclass, field
from typing import Any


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


# --- M1: controlled context ---------------------------------------------------------------


@dataclass(frozen=True)
class Passage:
    """One numbered passage of a controlled context: a report sentence or a verbalised table row."""

    pid: str  # "P1".."Pn", in presentation order
    source_key: str  # FinQA fact key, e.g. "text_3" or "table_2"
    kind: str  # "text" or "table"
    text: str
    is_gold: bool


@dataclass(frozen=True)
class Context:
    """Gold facts plus distractors from the same report, shown to the model as P1..Pn."""

    item_id: str
    split: str  # "dev" or "eval"
    n: int  # requested size; len(passages) can be smaller if the report is short
    question: str
    passages: tuple[Passage, ...]
    gold_program: str
    gold_answer: float | str | None
    strategy: str  # distractor strategy used

    @property
    def context_id(self) -> str:
        return f"{self.item_id}#n{self.n}"

    @property
    def gold_pids(self) -> list[str]:
        return [p.pid for p in self.passages if p.is_gold]

    def passage(self, pid: str) -> Passage:
        for p in self.passages:
            if p.pid == pid:
                return p
        raise KeyError(pid)

    def to_dict(self) -> dict[str, Any]:
        d = asdict(self)
        d["context_id"] = self.context_id
        return d

    @classmethod
    def from_dict(cls, d: dict[str, Any]) -> Context:
        return cls(
            item_id=d["item_id"],
            split=d["split"],
            n=int(d["n"]),
            question=d["question"],
            passages=tuple(Passage(**p) for p in d["passages"]),
            gold_program=d["gold_program"],
            gold_answer=d["gold_answer"],
            strategy=d["strategy"],
        )


# --- M1: generation -------------------------------------------------------------------------


@dataclass(frozen=True)
class Generation:
    """One model answer for one context, with log-probabilities of the response tokens."""

    context_id: str
    item_id: str
    n: int
    context_hash: str
    model: str
    prompt_version: str
    decoding: dict[str, Any]
    response: str
    response_tokens: tuple[str, ...]  # response re-tokenised for scoring
    token_logprobs: tuple[float, ...]  # log P(token | prompt, previous tokens)
    response_logprob: float  # sum of token_logprobs
    generation_logprob: float | None  # same quantity from the decoder, as a sanity check
    n_prompt_tokens: int
    seconds: float
    seed: int
    git_commit: str
    # "rescore": tokens/logprobs from score() on the re-tokenised text;
    # "decoder": from the decoder's own steps (CPU runs; matched score() to 1e-5 in tests).
    logprob_source: str = "rescore"

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    @classmethod
    def from_dict(cls, d: dict[str, Any]) -> Generation:
        d = dict(d)
        d["response_tokens"] = tuple(d["response_tokens"])
        d["token_logprobs"] = tuple(d["token_logprobs"])
        return cls(**d)


@dataclass(frozen=True)
class CitedSentence:
    """A sentence of the answer with the passage ids it cites; offsets index the raw response."""

    index: int
    text: str  # sentence without citation markers
    citations: tuple[str, ...]
    char_start: int
    char_end: int


@dataclass(frozen=True)
class ParsedAnswer:
    sentences: tuple[CitedSentence, ...]
    final_answer: str | None
    final_value: float | None
    unknown_citations: tuple[str, ...]  # cited ids that are not in the context

    @property
    def cited_sentences(self) -> list[CitedSentence]:
        return [s for s in self.sentences if s.citations]

    @property
    def all_citations(self) -> set[str]:
        return {c for s in self.sentences for c in s.citations}


# --- M1: configuration ----------------------------------------------------------------------


@dataclass(frozen=True)
class ContextConfig:
    """Read from configs/context.yaml."""

    data_config: str
    seed: int
    n_values: tuple[int, ...]
    strategy: str
    min_tokens: int
    output_dir: str


@dataclass(frozen=True)
class GenerationConfig:
    """Read from configs/model*.yaml."""

    model_name: str
    revision: str | None
    dtype: str  # float16 | bfloat16 | float32
    device: str  # auto | cuda | cpu
    chat_template_kwargs: dict[str, Any]
    max_new_tokens: int
    prompt_version: str
    seed: int
    contexts: tuple[str, ...]  # context JSONL files to answer
    split: str  # dev | eval | all
    limit: int | None  # first k contexts per file (in subset order), None for all
    output_dir: str
    rescore: bool = True  # False: keep the decoder's log-probs, skip the score() pass
    num_threads: int | None = None  # CPU threads for torch; None = torch default
    offset: int = 0  # skip the first `offset` contexts of the split (to run in chunks)
