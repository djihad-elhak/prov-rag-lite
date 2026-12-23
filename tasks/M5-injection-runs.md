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
- [x] Every run reproducible from config and seed (`configs/experiments/cpu_pilot.yaml`, seed 13; `scripts/run_cpu_pilot.sh`)
- [x] Results saved in `experiments/` (`experiments/results/cpu_pilot/`; full run folder in `experiments/runs/cpu_pilot/`, not versioned)

## Out of scope
New methods.
