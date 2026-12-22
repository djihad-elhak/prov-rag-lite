# provrag/data/

Load FinQA, select the subset, split dev/eval.

Milestone: M0

Modules: `program.py` (program and number parsing), `loader.py` (FinQA -> `FinQAExample`, gold-key checks), `subset.py` (eligibility, stratified draw, subset IO and comparison), `stats.py` (split statistics).

Rules: typed inputs/outputs from `schemas.py`, config from `configs/`, tests in `tests/unit/data/`.
