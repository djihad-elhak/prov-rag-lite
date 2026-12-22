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


# --- M2: claims, quantities, support --------------------------------------------------------


@dataclass(frozen=True)
class Quantity:
    """A number in a claim: (value, unit, scale, metric, entity, period) plus its role and span."""

    value: float  # as written, without scale (177.3 for "$177.3 million")
    raw: str  # the number string as written, e.g. "177.3"
    unit: str | None  # "USD", "%" or None
    scale: float  # 1, 1e3, 1e6, 1e9 from million/billion/thousand
    metric: str | None
    entity: str | None
    period: str | None
    role: str  # "stated" (asserted value), "operand" (calculation input), "constant", "result"
    char_start: int  # span of `raw` in the response
    char_end: int

    @property
    def decimals(self) -> int:
        return len(self.raw.split(".")[1]) if "." in self.raw else 0


@dataclass(frozen=True)
class Calculation:
    """An arithmetic expression written in a claim, e.g. '177.3 / 521.3 * 100 = 34.1%'."""

    expression: str  # normalised, evaluable: '177.3/521.3*100'
    computed: float  # value of the expression
    result_raw: str  # result as written: '34.1'
    result: float
    result_is_percent: bool


@dataclass(frozen=True)
class Claim:
    """An atomic claim: the answer text up to one group of citations (or an uncited sentence)."""

    claim_id: str  # "<context_id>#c<index>"
    context_id: str
    item_id: str
    index: int
    text: str
    char_start: int  # span of the claim text in the response (citation markers excluded)
    char_end: int
    citations: tuple[str, ...]
    quantities: tuple[Quantity, ...]
    calculations: tuple[Calculation, ...]

    @property
    def checkable(self) -> list[Quantity]:
        """Values that a cited passage should contain: stated values and operands."""
        return [q for q in self.quantities if q.role in ("stated", "operand")]

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    @classmethod
    def from_dict(cls, d: dict[str, Any]) -> Claim:
        d = dict(d)
        d["citations"] = tuple(d["citations"])
        d["quantities"] = tuple(Quantity(**q) for q in d["quantities"])
        d["calculations"] = tuple(Calculation(**c) for c in d["calculations"])
        return cls(**d)


@dataclass(frozen=True)
class SupportLink:
    """Does one cited passage contain the claim's values? Stored on the prov:Usage in M4."""

    claim_id: str
    pid: str
    supports: bool  # contains at least one checkable value of the claim
    matched: tuple[str, ...]  # raw claim values found in the passage


@dataclass(frozen=True)
class ClaimSupport:
    claim_id: str
    status: str  # supported | partial | unsupported | uncited | no_values
    links: tuple[SupportLink, ...]
    missing: tuple[str, ...]  # checkable values found in no cited passage

    @property
    def flagged(self) -> bool:
        """C1 citation-only: some value is not in any cited passage (or nothing is cited)."""
        return self.status in ("partial", "unsupported", "uncited")

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    @classmethod
    def from_dict(cls, d: dict[str, Any]) -> ClaimSupport:
        return cls(
            claim_id=d["claim_id"],
            status=d["status"],
            links=tuple(SupportLink(**x) for x in d["links"]),
            missing=tuple(d["missing"]),
        )


# --- M3: influence --------------------------------------------------------------------------


@dataclass(frozen=True)
class ClaimInfluence:
    """Leave-one-out influence of one passage on one claim (Delta_i; positive = passage helps)."""

    claim_id: str
    pid: str
    cited: bool
    delta_claim: float  # over the claim's tokens (citation markers excluded)
    delta_value: float | None  # over the tokens of the claim's checkable numbers


@dataclass(frozen=True)
class SubstitutionResult:
    """Change one number in a cited passage; how much less likely is the claim's value?"""

    claim_id: str
    pid: str
    quantity_raw: str  # the claim's value
    passage_raw: str  # the number string changed in the passage
    replacement: str
    delta_value: float  # log P(value | original) - log P(value | substituted)


@dataclass(frozen=True)
class InfluenceResult:
    response_id: str  # context_id for model answers; "<context_id>#inj<k>" for injected ones
    context_id: str
    model: str
    base_logprob: float
    delta_response: dict[str, float]  # pid -> Delta over the whole response
    influences: tuple[ClaimInfluence, ...]
    substitutions: tuple[SubstitutionResult, ...]
    forward_passes: int  # 1 base pass + one (partial, cache-reusing) pass per variant
    seconds: float
    git_commit: str

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    @classmethod
    def from_dict(cls, d: dict[str, Any]) -> InfluenceResult:
        d = dict(d)
        d["influences"] = tuple(ClaimInfluence(**x) for x in d["influences"])
        d["substitutions"] = tuple(SubstitutionResult(**x) for x in d["substitutions"])
        return cls(**d)


# --- M4: verification -----------------------------------------------------------------------

CONSTRAINT_FAMILIES = ("unit_scale", "entity_metric", "period", "arithmetic", "coverage")


@dataclass(frozen=True)
class Verdict:
    """Constraint checker output for one claim."""

    claim_id: str
    verdict: str  # valid | invalid | abstain
    checks: dict[str, str]  # family -> pass | fail | skip
    details: tuple[str, ...]  # human-readable reasons for failures

    @property
    def violations(self) -> list[str]:
        return [f for f, r in self.checks.items() if r == "fail" and f != "coverage"]

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    @classmethod
    def from_dict(cls, d: dict[str, Any]) -> Verdict:
        return cls(d["claim_id"], d["verdict"], dict(d["checks"]), tuple(d["details"]))


@dataclass(frozen=True)
class VerifyConfig:
    """Read from configs/verify.yaml. Tolerances are calibrated on development data only."""

    arithmetic_abs_factor: float = 1.0  # |y - f(v)| <= factor * 0.5 * 10^-d
    arithmetic_rel_tol: float = 0.0  # or |y - f(v)| <= rel * |f(v)|
    metric_min_overlap: int = 1  # shared content words between claim metric and evidence


# --- M5: injected errors --------------------------------------------------------------------

ERROR_TYPES = ("E1", "E2", "E3", "E4", "E5", "E6")
ERROR_NAMES = {
    "E1": "wrong value", "E2": "wrong period", "E3": "wrong scale/unit",
    "E4": "wrong entity/metric", "E5": "wrong arithmetic", "E6": "swapped citation",
}


@dataclass(frozen=True)
class Injection:
    """A correct answer with one claim corrupted; the label is (error_type, target_index)."""

    response_id: str  # "<context_id>#inj<k>"
    context_id: str
    item_id: str
    split: str
    error_type: str
    target_index: int  # index of the corrupted claim in the re-extracted answer
    original_response: str
    response: str
    description: str

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    @classmethod
    def from_dict(cls, d: dict[str, Any]) -> Injection:
        return cls(**d)


# --- M5-M6: evaluation ----------------------------------------------------------------------


@dataclass(frozen=True)
class ClaimRecord:
    """One judged claim with every configuration's signal. label None = clean."""

    record_id: str
    item_id: str
    split: str
    label: str | None
    text: str
    cited: bool
    support_status: str
    min_delta_claim: float | None  # min over cited passages of Delta on claim tokens
    min_delta_value: float | None  # same on value tokens (None if no checkable value)
    verdict: str
    violations: tuple[str, ...]

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)
