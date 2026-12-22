# provrag/context/

Build the controlled context: gold facts plus distractors.

Milestone: M1

Modules: `builder.py` (passages, table-row verbalisation, distractor ranking, one context), `pipeline.py` (whole subset -> JSONL). Design: `docs/design.md`.

Rules: typed inputs/outputs from `schemas.py`, config from `configs/`, tests in `tests/unit/context/`.
