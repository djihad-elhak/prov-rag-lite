# Data notes

Verified on 2026-12-21 against the real files, FinQA commit `0f16e2867befa6840783e58be38c9efb9229d742` (MIT license).

## Splits (number of examples)
| File | Examples | Notes |
|---|---|---|
| `train.json` | 6251 | |
| `dev.json` | 883 | used here for development (threshold calibration, prompt tuning) |
| `test.json` | 1147 | used here for evaluation |
| `private_test.json` | 919 | questions only, unusable for evaluation |

## Fields
Top level: `pre_text`, `post_text`, `filename`, `table_ori`, `table`, `qa`, `id`, `table_retrieved`, `text_retrieved`, `table_retrieved_all`, `text_retrieved_all`.
`qa`: `question`, `answer`, `explanation`, `ann_table_rows`, `ann_text_rows`, `steps`, `program`, `gold_inds`, `exe_ans`, `tfidftopn`, `program_re`, `model_input`.

## gold_inds
A dict mapping a fact key to the fact text, e.g. `{"text_15": "...", "table_2": "..."}`.
- `text_N`: the N-th sentence of the text (pre_text then post_text, one flat index space, as I read it from examples). Checked in code by `provrag.data.loader.check_text_index`; `python scripts/inspect_finqa.py --stats` prints the match rate per split. **Confirmed 2026-12-21:** dev 442/442, test 585/585, train 3179/3180 (the one miss is the `text_-1` key below); no mismatches.
- `table_N`: row N of `table`, **verbalised** as a sentence ("the granted of number of shares ( in thousands ) is 607 ; ...").
- One oddity: key `text_-N` occurs once in train (`RE/2010/page_120.pdf-2`); skip such items.
- Fact keys in train: 7512 `table_N`, 3179 `text_N` (plus the one `text_-1`). Dev: 1071 table, 442 text. Test: 1318 table, 585 text.

Consequence: gold evidence is already available as text passages, so passages for the controlled context can be built directly from `gold_inds` values; distractors come from the other sentences and table rows of the same report.

## Program format
`program` is a string such as `divide(100, 100), divide(3.8, #0)`; `#k` refers to the result of step k; `const_1000`, `const_1000000` etc. are constants. `program_re` is the nested form. `steps` lists each step with `op`, `arg1`, `arg2`, `res`.

## Operators (train split, by number of occurrences)
divide 4445, subtract 2739, add 1512, multiply 567, greater 124, table_average 95, table_max 48, table_sum 36, table_min 27, exp 5.
Program length (operations) in train: 1 op 3717, 2 ops 2013, 3 ops 331, 4 ops 94, 5 ops 90, 6 ops 6.

## Reproducing the subset
Settings live in `configs/data.yaml`; code in `provrag.data` (`program.py`, `loader.py`, `subset.py`, `stats.py`).
`python scripts/inspect_finqa.py --check` rebuilds the subset in memory and compares it with the frozen file (exit 1 on difference); `tests/integration/test_frozen_subset.py` does the same when FinQA is in `data/raw/`. The frozen file is never overwritten by the script.
Verified 2026-12-21: CHECK OK (rebuild identical: same ids, order and metadata). Eligibility counts recomputed by the package match the figures below.

## Subset `finqa_lite_v1` (see `data/subsets/finqa_lite_v1.json`)
Rule: 1-2 operations, all among add/subtract/multiply/divide; every numeric program argument (or its x100 / x0.01 form) appears in the text of `gold_inds`; stratified by program signature; seed 13.
- Eligible: 764 of 883 in dev, 1004 of 1147 in test.
- Drawn: 40 development items (from dev.json), 200 evaluation items (from test.json). No overlap.
- Evaluation items are dominated by `divide` (71), `subtract-divide` (55), `subtract` (28); rare signatures have only 1-3 items, so per-signature results will be noisy.

## Caveats
- The eligibility check is a text heuristic on numbers; a few items may still need manual review in M1.
- Percentage answers: some programs compute a ratio that the question reports as a percent; the tolerance and scale handling in the verifier must account for this.
- Items are drawn from dev/test of FinQA, which were never used to tune anything here.
