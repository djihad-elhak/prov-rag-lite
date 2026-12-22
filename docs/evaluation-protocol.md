# Evaluation protocol

## Injected errors
E1 wrong value, E2 wrong period, E3 wrong scale/unit, E4 wrong entity/metric, E5 wrong arithmetic, E6 swapped citation. About half the claims stay uncorrupted.

## Configurations
C1 citation-only (support), C2 attribution-only (influence), C3 graph-only (constraints), C4 hybrid.

## Metrics
Precision/recall/F1 per error type; disagreement rate with bootstrap CI (RQ1); abstention rate; cost in forward passes and seconds (RQ3); extraction accuracy on a manual sample, reported separately.

## Threats to validity
Injected errors cleaner than real ones; controlled context removes retrieval noise; single small model; extraction errors propagate.
