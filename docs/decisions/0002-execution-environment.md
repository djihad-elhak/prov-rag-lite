# 0002 - Execution environment

- Status: accepted
- Date: 2026-12-21

## Context
The author has no local GPU. Leave-one-out scoring needs n+1 forward passes per claim with a small open-weight model, which is slow on CPU.

## Decision
- CPU-only stages (data, context, extraction, support, graph, verification, injection, metrics, tests) run locally in Claude Code.
- GPU stages (generation, influence scoring) run on Kaggle notebooks (GPU), reading code from the repository and writing results to `data/interim/` files that are copied back.
- Every GPU stage is a script taking `--config`, resumable, caching forward passes to disk, so that session limits do not lose work.

## Consequences
- Session time and weekly GPU quota are limits: keep n <= 8, about 200 evaluation items, a small model (model choice is ADR 0001, still open).
- Kaggle has no guaranteed internet unless enabled in the notebook settings; model weights should be attached as a Kaggle dataset or downloaded with internet on.
- Results must record the model name, seed and git commit.
