"""Prompts that ask for passage-id citations. Versioned: a changed prompt gets a new version.

The one-shot demonstration is invented (not from FinQA), so nothing leaks from evaluation items.
"""
from __future__ import annotations

from provrag.schemas import Context

SYSTEM_V1 = (
    "You answer questions about a company's financial report. Use only the numbered passages "
    "you are given.\n"
    "Rules:\n"
    "1. Write at most three short sentences that state the numbers you use and the calculation.\n"
    "2. End every sentence that states a number with the ids of the passages that contain the "
    "numbers it uses, in square brackets, for example [P2] or [P1][P3]. Cite only passages you "
    "actually used.\n"
    "3. Finish with one line of the form 'Final answer: <number>'. Write percentages with a % "
    "sign, for example 'Final answer: 5.0%'."
)

DEMO_PASSAGES_V1 = (
    "net sales were $ 420.0 million in 2021 compared with $ 400.0 million in 2020 .",
    "the company operates 12 plants in north america .",
    "the cost of sales of 2021 is $ 252.0 ; the cost of sales of 2020 is $ 240.0 ;",
)
DEMO_QUESTION_V1 = "what was the percentage change in net sales from 2020 to 2021?"
DEMO_ANSWER_V1 = (
    "Net sales were $420.0 million in 2021 and $400.0 million in 2020 [P1]. "
    "The increase is 420.0 - 400.0 = 20.0 million, which is 20.0 / 400.0 = 5.0% of the 2020 "
    "value [P1].\n"
    "Final answer: 5.0%"
)

PROMPT_VERSIONS = ("v1",)


def format_user_turn(passages: list[tuple[str, str]], question: str) -> str:
    """passages: (pid, text) pairs in presentation order."""
    lines = ["Passages:"]
    lines += [f"[{pid}] {text}" for pid, text in passages]
    lines += ["", f"Question: {question}"]
    return "\n".join(lines)


def build_messages(
    ctx: Context,
    version: str = "v1",
    exclude: frozenset[str] = frozenset(),
    replace: dict[str, str] | None = None,
) -> list[dict[str, str]]:
    """Chat messages for a context. `exclude` drops passages by pid (leave-one-out, M3); the
    remaining passages keep their original ids so the response's citations stay valid.
    `replace` swaps a passage's text by pid (substitution test, M3).
    """
    replace = replace or {}
    if version != "v1":
        raise ValueError(f"unknown prompt version {version!r}; known: {PROMPT_VERSIONS}")
    demo = [(f"P{i}", t) for i, t in enumerate(DEMO_PASSAGES_V1, start=1)]
    passages = [(p.pid, replace.get(p.pid, p.text)) for p in ctx.passages if p.pid not in exclude]
    return [
        {"role": "system", "content": SYSTEM_V1},
        {"role": "user", "content": format_user_turn(demo, DEMO_QUESTION_V1)},
        {"role": "assistant", "content": DEMO_ANSWER_V1},
        {"role": "user", "content": format_user_turn(passages, ctx.question)},
    ]
