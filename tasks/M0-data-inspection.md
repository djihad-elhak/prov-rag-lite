# M0 - Inspect the real FinQA files and freeze the subset.

## Goal
Inspect the real FinQA files and freeze the subset.

## Inputs
FinQA JSON files in `data/raw/`.

## Outputs
`docs/data-notes.md` completed; `data/subsets/finqa_lite_v1.json`; `scripts/inspect_finqa.py`.

## Steps
1. Download FinQA from the official repository into `data/raw/` and note commit hash.
2. Inspect fields; confirm `gold_inds` format, split sizes, operator list, table representation.
3. Define selection rule: 1-2 operations among difference, ratio, percentage change, sum; all program arguments present in gold facts.
4. Draw about 200 ids, stratified by operation, fixed seed; record dev/eval split.
5. Write loader and subset code with tests.

## Acceptance criteria
- [x] Unchecked items in `docs/data-notes.md` all resolved
- [x] Subset reproducible from config and seed
- [x] Tests pass (29 tests incl. rebuild of the frozen subset; `scripts/inspect_finqa.py --check` reports CHECK OK)
- [x] `text_N` flat-index convention confirmed (100% on dev and test; see `docs/data-notes.md`)

## Out of scope
Models, generation, any attribution code.
