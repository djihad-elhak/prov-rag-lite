"""Summaries of generations for hand inspection (M1 acceptance: answers parse into cited claims).

The answer match here is a loose inspection aid, not an evaluation metric: verifier tolerances
are defined and calibrated in M4 on development data only.
"""
from __future__ import annotations

from dataclasses import dataclass

from provrag.generation.parse import parse_answer
from provrag.schemas import Context, Generation, ParsedAnswer


def loose_answer_match(value: float | None, gold: float | str | None, rel_tol: float = 0.01) -> bool:
    """True if value is within rel_tol of gold or of 100*gold (ratio reported as a percent)."""
    if value is None or not isinstance(gold, (int, float)):
        return False
    for target in (float(gold), 100.0 * float(gold)):
        if target == 0:
            if abs(value) < 1e-9:
                return True
        elif abs(value - target) / abs(target) <= rel_tol:
            return True
    return False


@dataclass(frozen=True)
class Review:
    context: Context
    generation: Generation
    parsed: ParsedAnswer

    @property
    def has_final(self) -> bool:
        return self.parsed.final_value is not None

    @property
    def has_cited_sentence(self) -> bool:
        return bool(self.parsed.cited_sentences)

    @property
    def parses(self) -> bool:
        """Usable for M2: a final number, at least one cited sentence, no unknown ids."""
        return self.has_final and self.has_cited_sentence and not self.parsed.unknown_citations

    @property
    def cites_gold(self) -> bool:
        return bool(self.parsed.all_citations & set(self.context.gold_pids))

    @property
    def cites_distractor(self) -> bool:
        return bool(self.parsed.all_citations - set(self.context.gold_pids))

    @property
    def correct(self) -> bool:
        return loose_answer_match(self.parsed.final_value, self.context.gold_answer)


def review(ctx: Context, gen: Generation) -> Review:
    if ctx.context_id != gen.context_id:
        raise ValueError(f"context {ctx.context_id} does not match generation {gen.context_id}")
    return Review(ctx, gen, parse_answer(gen.response, {p.pid for p in ctx.passages}))


def summarise(reviews: list[Review]) -> dict[str, float]:
    k = len(reviews)
    if k == 0:
        return {"n": 0}

    def rate(flag: str) -> float:
        return round(sum(getattr(r, flag) for r in reviews) / k, 3)

    sentences = [s for r in reviews for s in r.parsed.sentences]
    return {
        "n": k,
        "parse_rate": rate("parses"),
        "final_answer_rate": rate("has_final"),
        "cited_sentence_rate_per_answer": rate("has_cited_sentence"),
        "answers_with_unknown_ids": sum(bool(r.parsed.unknown_citations) for r in reviews),
        "cites_gold_rate": rate("cites_gold"),
        "cites_distractor_rate": rate("cites_distractor"),
        "loose_accuracy": rate("correct"),
        "sentences": len(sentences),
        "sentences_with_citation": sum(bool(s.citations) for s in sentences),
        "mean_seconds": round(sum(r.generation.seconds for r in reviews) / k, 2),
        "max_abs_logprob_gap": round(
            max(
                (abs(r.generation.response_logprob - r.generation.generation_logprob)
                 for r in reviews if r.generation.generation_logprob is not None),
                default=0.0,
            ),
            3,
        ),
    }


def to_markdown(reviews: list[Review], title: str) -> str:
    s = summarise(reviews)
    lines = [f"# {title}", "", "| metric | value |", "|---|---|"]
    lines += [f"| {k} | {v} |" for k, v in s.items()]
    for r in reviews:
        c, p = r.context, r.parsed
        lines += [
            "",
            f"## {c.context_id} ({c.split})",
            f"**Q:** {c.question}  ",
            f"**Gold:** {c.gold_answer} via `{c.gold_program}`; gold passages {c.gold_pids}  ",
            (
                f"**Parsed final:** {p.final_answer!r} -> {p.final_value}; "
                f"parses={r.parses} cites_gold={r.cites_gold} correct={r.correct}"
            ),
            "",
            "Passages:",
        ]
        for q in c.passages:
            label = f"**{q.pid} (gold)**" if q.is_gold else q.pid
            lines.append(f"- {label} `{q.source_key}`: {q.text}")
        lines += ["", "Response:", "```", r.generation.response, "```", "Sentences:"]
        lines += [f"- {cs.citations or '(no citation)'} {cs.text}" for cs in p.sentences]
        if p.unknown_citations:
            lines.append(f"- unknown ids: {p.unknown_citations}")
    return "\n".join(lines) + "\n"
