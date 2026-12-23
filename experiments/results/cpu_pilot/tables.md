# Results tables: cpu_pilot (commit b61efb41d79f)

## Generated answers (Qwen/Qwen2.5-1.5B-Instruct).

| Split | Answers | Parse rate % | Loose accuracy % | Cites gold % | Cites distractor % |
|---|---|---|---|---|---|
| dev | 20 | 95.0 | 30.0 | 85.0 | 45.0 |
| eval | 60 | 95.0 | 26.7 | 80.0 | 51.7 |

## Error detection on the evaluation split (95% cluster-bootstrap intervals).

| Configuration | Precision % | Recall % | F1 % |
|---|---|---|---|
| C1 citation-only | 57.1 [50.0, 68.0] | 62.5 [43.8, 81.2] | 59.7 [48.3, 69.2] |
| C2 attribution-only | 52.6 [46.4, 58.8] | 62.5 [46.9, 78.1] | 57.1 [46.9, 65.8] |
| C3 graph-only | 84.2 [70.6, 100.0] | 50.0 [31.2, 68.8] | 62.7 [44.4, 77.2] |
| C4 hybrid | 55.8 [51.0, 61.2] | 90.6 [81.2, 100.0] | 69.0 [64.3, 73.8] |

## Recall (%) per injected error type.

| Error type | n | C1 | C2 | C3 | C4 |
|---|---|---|---|---|---|
| E1 wrong value | 6 | 100.0 | 83.3 | 50.0 | 100.0 |
| E2 wrong period | 5 | 60.0 | 60.0 | 40.0 | 80.0 |
| E3 wrong scale/unit | 6 | 16.7 | 33.3 | 66.7 | 83.3 |
| E4 wrong entity/metric | 3 | 33.3 | 0.0 | 33.3 | 66.7 |
| E5 wrong arithmetic | 6 | 50.0 | 83.3 | 100.0 | 100.0 |
| E6 swapped citation | 6 | 100.0 | 83.3 | 0.0 | 100.0 |

## Support vs influence on the model's own (claim, cited passage) pairs (n=154, threshold 1.0).

| Category | Count | Rate % | 95% CI |
|---|---|---|---|
| both | 82 | 53.2 | [44.8, 62.3] |
| support without influence | 31 | 20.1 | [14.7, 25.6] |
| influence without support | 8 | 5.2 | [2.2, 8.5] |
| neither | 33 | 21.4 | [14.5, 28.9] |
| disagreement | 39 | 25.3 | [20.0, 30.7] |

## Substitution test on supporting (claim value, cited passage) pairs: a value 'moves' when changing it in the passage lowers its log-probability by at least the threshold.

| Value mention | Pairs | Moves rate % | Median drop (nats) |
|---|---|---|---|
| first mention | 146 | 67.1 | 8.34 |
| repeated in answer | 75 | 5.3 | 0.04 |
| all | 221 | 46.2 | 0.38 |

## Cost on CPU (i7-1360P, 8 threads), excluding generation (median 41 s/answer).

| Configuration | Forward passes / answer | Seconds / answer |
|---|---|---|
| C1 citation-only | 0.0 | 5.9e-05 |
| C2 attribution-only | 7.0 | 41 |
| C3 graph-only | 0.0 | 0.00013 |
| C4 hybrid | 7.0 | 41 |

## Leave-one-out Delta (nats, claim tokens) by passage group.

| Passage group | Pairs | Mean Delta | Median Delta |
|---|---|---|---|
| distractor/cited | 58 | 7.83 | 0.47 |
| distractor/uncited | 529 | 0.88 | 0.20 |
| gold/cited | 96 | 15.14 | 9.23 |
| gold/uncited | 133 | 4.30 | 0.39 |
