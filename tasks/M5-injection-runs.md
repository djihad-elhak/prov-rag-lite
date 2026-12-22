# M5 - Inject errors and run the four configurations.

## Goal
Inject errors and run the four configurations.

## Inputs
Verified pipeline.

## Outputs
Labelled test set; results for C1-C4.

## Steps
1. Implement perturbations E1-E6 with tests.
2. Corrupt about half of the claims, keep labels.
3. Run C1-C4 on the evaluation split.
4. Save predictions and metrics per run.

## Acceptance criteria
- [ ] Every run reproducible from config and seed
- [ ] Results saved in `experiments/`

## Out of scope
New methods.
