#!/usr/bin/env bash
# CPU pilot (ADR 0003): every stage after generation, in order. Each stage is resumable.
# Run from the repository root after scripts/generate.py has produced the dev and eval answers:
#   bash scripts/run_cpu_pilot.sh
set -euo pipefail
PY=${PY:-.venv/Scripts/python}
EXP=configs/experiments/cpu_pilot.yaml
CTX=data/interim/contexts/finqa_lite_v1_n6.jsonl
GEN=data/interim/generations/finqa_lite_v1_n6__Qwen2.5-1.5B-Instruct__v1.jsonl
LOG=experiments/runs/cpu_pilot
mkdir -p "$LOG"

echo "== M2 extraction + support"; $PY scripts/extract_support.py --contexts $CTX --generations $GEN
echo "== M1 review"; $PY scripts/review_generations.py --contexts $CTX --generations $GEN --out $LOG/generations.review.md
echo "== M3 toy check"; $PY -u scripts/influence_toy_check.py --out $LOG/toy_influence.json || echo "toy check: unexpected result (see json)"
echo "== M3 influence"; $PY -u scripts/score_influence.py --config configs/influence_cpu.yaml
echo "== M5 injection"; $PY scripts/inject_errors.py --config $EXP
echo "== M5 injected scoring"; $PY -u scripts/score_injections.py --config $EXP
echo "== M5/M6 experiment"; $PY scripts/run_experiment.py --config $EXP
echo "== done"
