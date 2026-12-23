# PROV-RAG-Lite: are citation support, generation influence and numeric validity the same thing? A CPU pilot on FinQA

Markdown companion of `report/main.tex` (same numbers; generated tables in `report/tables/`,
figures in `report/figures/`, raw metrics in `experiments/runs/cpu_pilot/metrics.json`).

## Summary
- **Setup (CPU pilot, ADR 0003):** Qwen2.5-1.5B-Instruct (float32, laptop CPU), FinQA subset
  `finqa_lite_v1`, controlled contexts of 6 passages (gold facts + same-report distractors),
  20 development + 60 evaluation questions. Thresholds calibrated on development data only.
- **RQ1:** support and influence disagree on **25.3%** of the model's own (claim, cited passage)
  pairs (95% CI 20.0-30.7), mostly *supported but not influential* (20.1%). The substitution test
  explains it: a value written for the first time moves with the passage (median 8.3 nats, 67%
  move), a value already written earlier in the answer does not (median 0.04 nats, 5%): it is
  copied from the answer.
- **RQ2:** the graph verifier (C3) is the most precise detector (84%) and the only one that catches
  most scale/unit (67%) and all arithmetic errors (100%); it misses every swapped citation (0%) and
  abstains on ~40% of claims. Period and metric errors stay hard (40%, 33%). The hybrid C4 reaches
  90.6% recall at 55.8% precision. C2 adds no detection beyond C1 + C3.
- **RQ3:** support and verifier checks cost < 1 ms per answer; leave-one-out costs 7 forward passes,
  ~41 s per answer on this CPU (about the cost of generating the answer).
- **Extraction (reported separately):** values/units/scales 100%, period 98%, role 92%,
  metric 66%, full tuple 79% on 30 manually checked evaluation claims (single check, not independent).

## Answers
*Generated answers (Qwen/Qwen2.5-1.5B-Instruct).*

| Split | Answers | Parse rate % | Loose accuracy % | Cites gold % | Cites distractor % |
|---|---|---|---|---|---|
| dev | 20 | 95.0 | 30.0 | 85.0 | 45.0 |
| eval | 60 | 95.0 | 26.7 | 80.0 | 51.7 |

## RQ1 - support vs influence
*Support vs influence on the model's own (claim, cited passage) pairs (n=154, threshold 1.0).*

| Category | Count | Rate % | 95% CI |
|---|---|---|---|
| both | 82 | 53.2 | [44.8, 62.3] |
| support without influence | 31 | 20.1 | [14.7, 25.6] |
| influence without support | 8 | 5.2 | [2.2, 8.5] |
| neither | 33 | 21.4 | [14.5, 28.9] |
| disagreement | 39 | 25.3 | [20.0, 30.7] |

*Substitution test on supporting (claim value, cited passage) pairs: a value 'moves' when changing it in the passage lowers its log-probability by at least the threshold.*

| Value mention | Pairs | Moves rate % | Median drop (nats) |
|---|---|---|---|
| first mention | 146 | 67.1 | 8.34 |
| repeated in answer | 75 | 5.3 | 0.04 |
| all | 221 | 46.2 | 0.38 |

![Leave-one-out influence by passage group](figures/influence_groups.png)

*Leave-one-out Delta (nats, claim tokens) by passage group.*

| Passage group | Pairs | Mean Delta | Median Delta |
|---|---|---|---|
| distractor/cited | 58 | 7.83 | 0.47 |
| distractor/uncited | 529 | 0.88 | 0.20 |
| gold/cited | 96 | 15.14 | 9.23 |
| gold/uncited | 133 | 4.30 | 0.39 |

## RQ2 - error detection
*Error detection on the evaluation split (95% cluster-bootstrap intervals).*

| Configuration | Precision % | Recall % | F1 % |
|---|---|---|---|
| C1 citation-only | 57.1 [50.0, 68.0] | 62.5 [43.8, 81.2] | 59.7 [48.3, 69.2] |
| C2 attribution-only | 52.6 [46.4, 58.8] | 62.5 [46.9, 78.1] | 57.1 [46.9, 65.8] |
| C3 graph-only | 84.2 [70.6, 100.0] | 50.0 [31.2, 68.8] | 62.7 [44.4, 77.2] |
| C4 hybrid | 55.8 [51.0, 61.2] | 90.6 [81.2, 100.0] | 69.0 [64.3, 73.8] |

*Recall (%) per injected error type.*

| Error type | n | C1 | C2 | C3 | C4 |
|---|---|---|---|---|---|
| E1 wrong value | 6 | 100.0 | 83.3 | 50.0 | 100.0 |
| E2 wrong period | 5 | 60.0 | 60.0 | 40.0 | 80.0 |
| E3 wrong scale/unit | 6 | 16.7 | 33.3 | 66.7 | 83.3 |
| E4 wrong entity/metric | 3 | 33.3 | 0.0 | 33.3 | 66.7 |
| E5 wrong arithmetic | 6 | 50.0 | 83.3 | 100.0 | 100.0 |
| E6 swapped citation | 6 | 100.0 | 83.3 | 0.0 | 100.0 |

![Recall per error type](figures/recall_by_type.png)

Abstention of the verifier: 36% of clean and 41% of corrupted claims (no evidence for a value in a
cited passage). SPARQL queries over the PROV-O graphs reproduce the Python RQ1 counts exactly.

## RQ3 - cost
*Cost on CPU (i7-1360P, 8 threads), excluding generation (median 41 s/answer).*

| Configuration | Forward passes / answer | Seconds / answer |
|---|---|---|
| C1 citation-only | 0.0 | 5.9e-05 |
| C2 attribution-only | 7.0 | 41 |
| C3 graph-only | 0.0 | 0.00013 |
| C4 hybrid | 7.0 | 41 |

## Error analysis
- C1 false alarms (15/36 clean): 10 claims whose values the cited passages do not contain although
  the final answer is right; 5 chained calculations whose intermediate result is in no passage.
  The clean label is noisy: a right final answer does not make every intermediate claim right.
- The 7 clean claims flagged by C2 alone all contain a calculation over operands already written
  earlier (copied, so no passage is influential).
- C3 false alarms (3): two "x% of the 2011 value" phrases (the year names the ratio's base, not
  the claim's period) and one metric mismatch.
- C4 misses 3 errors, all supported and judged valid: a scale word on a per-barrel price whose row
  has no scale label; a metric edit that still shares words with the labels; a period edit to a
  year the passage also reports. The verifier checks consistency with the cited passage, not that
  the claim answers the question.

## Limitations
Small pilot (one 1.5B model, n=6, 36 clean and 32 corrupted evaluation claims, 3-6 per error
type, wide intervals); only 27% of answers correct, so injection uses 22 answers; injected errors
are cleaner than real ones and the verifier was designed with them in mind; controlled context
without retrieval; rule-based extraction with a weak metric field, checked only once;
leave-one-out on injected answers limited to the corrupted claim's cited passages; substitution
scored by log-probability, not regeneration; calibration on 28 development claims.
