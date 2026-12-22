# CLAUDE.md - working rules for Claude Code

## Project in one paragraph
PROV-RAG-Lite studies whether citation support, generation influence and numeric validity coincide for RAG answers over FinQA, using a PROV-O provenance graph and a symbolic verifier. Read `README.md`, `ROADMAP.md`, then the current brief in `tasks/`.

## Rules
1. Work on **one milestone at a time**, following its brief in `tasks/`. Do not start the next one unasked.
2. **Never invent facts about FinQA.** The format of `gold_inds`, split sizes and the operator list are unconfirmed: inspect the real files first (M0) and record findings in `docs/data-notes.md`.
3. Respect scope: anything not in `docs/scope.md` goes to `docs/future-work.md`, not into code.
4. Keep stages decoupled: each `src/provrag/` subpackage reads and writes files in `data/` through typed dataclasses in `provrag/schemas.py`.
5. Determinism: fixed seeds from configs, ids of the subset in `data/subsets/`.
6. Do not tune thresholds on evaluation items; use the development split only.
7. Every module gets tests in `tests/` (at least `verification/` and `injection/` before use).
8. Record significant decisions as short ADRs in `docs/decisions/`.
9. Report extraction accuracy separately from verifier accuracy.
10. Do not commit data, model weights or API keys (see `.gitignore`).

## Conventions
- Python 3.11+, type hints, `ruff` and `pytest`.
- Config in YAML under `configs/`; no hard-coded paths.
- Logging through the standard `logging` module; no prints in the package.
- Commit messages: `<stage>: <imperative summary>`.

## Definitions (keep consistent)
- **Support**: cited passage contains the claimed value.
- **Influence**: $\Delta_i = \log P(z|q,C) - \log P(z|q,C\setminus\{c_i\})$, plus the substitution test.
- **Validity**: verifier verdict valid / invalid / abstain from the five constraint families.

## Open items
- Model choice (ADR 0001, open). Execution: CPU locally, GPU on Kaggle (ADR 0002).
- gold_inds format and operators: verified, see docs/data-notes.md.
- Thresholds (influence, tolerance) are placeholders until calibrated on dev data.
