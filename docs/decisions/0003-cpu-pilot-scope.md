# 0003 - CPU pilot: model, sample size and context size

- Status: accepted (taken autonomously on 2026-12-22 while the author was away; review on return)
- Date: 2026-12-22
- Amends: 0001 (model), 0002 (execution environment)

## Context
The Kaggle GPU quota is exhausted. Everything must run locally on an Intel i7-1360P
(12 cores, AVX2, no fast bfloat16), 16 GB RAM of which only ~2.5 GB was free (browser running).
Measurements on this machine:
- float32 matmul ~246 GFLOP/s; bfloat16 unusable (near 0).
- Qwen3-4B in float32 needs ~16 GB: does not fit. Qwen2.5-1.5B-Instruct float32: ~6.2 GB RSS.
- Qwen2.5-1.5B, n=6 (~910 prompt tokens): one scoring pass 34.5 s at 8 threads (33.0 s at 12,
  49.3 s at 4); one generation ~70-110 s.
- Leave-one-out with key-value cache reuse (`HFModel.score_variants`): 95 s for the base pass plus
  6 variants, vs 185 s without reuse; identical log-probabilities (max diff 1.1e-5).
- On the first benchmark item, removing a gold passage cost 21.8 and 24.0 nats, removing a
  distractor -0.6 to 1.5: the influence signal is usable at this model size.

## Decision
- Model: Qwen/Qwen2.5-1.5B-Instruct, float32, revision 989aa79 (ADR 0001's fallback).
  Format compliance on the 3 benchmark items: 3/3 parse, 2/3 numerically right.
- Context size: n=6 only. n=8 contexts exist but are not run (the "more distractors" hypothesis is
  not tested in this pilot; it moves to future work).
- Sample: the first 20 development items and the first 60 evaluation items of `finqa_lite_v1`
  (subset order is a seeded shuffle of a stratified draw, so these prefixes are random samples).
  Larger runs only resume the same files (all stages are resumable).
- Generation stores the decoder's log-probabilities (`rescore: false`); influence recomputes the
  full-context score as its baseline.
- Substitution test scored by log-probability (drop in log P of the claim's value tokens when the
  number in the cited passage is changed), not by regenerating: one forward pass per pair.
- Injected-error scoring: leave-one-out restricted to the corrupted claim's cited passages.

## Consequences
- All results are a pilot: small n, one small model, wide confidence intervals; reported as such.
- Per clean answer ~3 min (generation + leave-one-out + substitution); total ~6 h of CPU.
- The GPU path (`configs/model.yaml`, Qwen3-4B, n in {6, 8}, full subset) is unchanged and can be
  run later for the full study.

## Execution notes (added 2026-12-23)
- The unattended background run was stopped by Claude Code's low-memory guard (the float32 model
  holds ~6.2 GB of 16 GB). The remaining model stages were run as resumable foreground chunks of
  ~9 minutes (`scripts/chunk.sh`), checking free RAM before each chunk. The laptop also slept
  once during generation; timings are therefore reported as medians.
- int8 dynamic quantisation (`torch.ao.quantization.quantize_dynamic`) was tried to reduce memory
  and rejected: log-probabilities were far from float32 (-265 vs -18.7 on the same answer) and
  resident memory did not drop.
- Influence was computed for all 60 evaluation answers and only the 6 correct development
  answers (`dev_correct_only: true`): wrong development answers are used by no metric.
- Outcome: 80 answers (95% parse, 27.5% numerically correct), 44 injected answers, calibration on
  28 development claims, evaluation on 68 claims. Results: `experiments/results/cpu_pilot/`,
  `report/main.tex`.
