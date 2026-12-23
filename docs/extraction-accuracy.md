# Extraction accuracy (hand-checked sample)

Sample: `docs/extraction-sample.csv`, 30 claims, 84 quantities.
Drawn from evaluation answers (seed 13, `scripts/extraction_sample.py`) after the extractor was frozen;
the extractor was not changed after seeing it, so the estimate is not optimistic by construction.
Judged by the assistant (Claude) against the claim text and the extraction rules' intent; not an independent human annotation. Blank = not applicable.

| Field | Judged | Correct | Accuracy |
|---|---|---|---|
| claim segment + citations (per claim) | 30 | 29 | 96.7% |
| value | 84 | 84 | 100.0% |
| role | 84 | 77 | 91.7% |
| unit | 84 | 84 | 100.0% |
| scale | 84 | 84 | 100.0% |
| metric | 38 | 25 | 65.8% |
| period | 84 | 82 | 97.6% |
| full tuple (all judged fields right) | 84 | 66 | 78.6% |

## Error notes

- `AAPL/2003/page_48.pdf-2#n6#c0` 5.5: metric missing: clause cut at the date comma (asset retirement liability recorded)
- `AAPL/2003/page_48.pdf-2#n6#c4` 7.2: calculation with $/million not recognised: roles stated, result metric given to first operand
- `AMT/2003/page_27.pdf-3#n6#c0` 30000: metric 'boston' is a location; square feet of property interest
- `APD/2018/page_30.pdf-2#n6#c1` 0.15: metric 'increased again': no metric in the sentence; verb kept
- `CME/2010/page_123.pdf-2#n6#c0` 1261121: metric truncated to the qualifier (for equity compensation plans ...)
- `DISH/2011/page_122.pdf-4#n6#c2` 1.345: calculation with $ and scale words not recognised: roles stated
- `EOG/2018/page_75.pdf-2#n6#c1` 41.38: metric 'represents' is a verb
- `GS/2018/page_78.pdf-4#n6#c1` 20: metric 'includes' is a verb
- `ILMN/2003/page_58.pdf-2#n6#c1` 100.00: 100.00 is an index value from the table, taken as the constant 100
- `MRO/2006/page_93.pdf-4#n6#c0` 19: sentence split after the abbreviation 'No.'
- `MSI/2007/page_70.pdf-2#n6#c0` 45: '2019s' is FinQA's encoding of an apostrophe (see data-notes), read as year 2019
- `PKG/2002/page_52.pdf-2#n6#c0` 6474102: metric missing (balance of options): clause cut at the date comma
- `UNP/2011/page_33.pdf-1#n6#c0` 70.6: metric 'points' belongs to the previous number

## Reading
- Values, units and scales are reliable; roles fail when a calculation mixes `$` and scale words
  (`$7.2 million - $5.5 million = $1.7 million`): the values are then `stated`, so the arithmetic
  check is skipped for them (by construction this can only lower C3 recall on E5, not raise false alarms).
- Metrics are the weak field (about two thirds right): verbs or neighbouring labels are kept, or the
  phrase is cut at a date comma. Metric errors feed the entity/metric constraint and can
  cause both verifier false positives and missed E4 errors.
- Period errors come from FinQA's `2019` apostrophe artefact (docs/data-notes.md).
