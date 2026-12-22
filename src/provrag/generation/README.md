# provrag/generation/

Prompt the model and obtain answers with passage-id citations, plus log-probability scoring helpers.

Milestone: M1

Modules: `prompts.py` (versioned prompts, leave-one-out exclusion), `model.py` (HF model: greedy generation, `score()`), `runner.py` (resumable runs), `parse.py` (sentences + citations + final answer), `review.py` (inspection summary/report).

Rules: typed inputs/outputs from `schemas.py`, config from `configs/`, tests in `tests/unit/generation/`.
