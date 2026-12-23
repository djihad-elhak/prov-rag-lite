# 0001 - Model choice

- Status: proposed for the GPU study; for the CPU pilot the fallback Qwen2.5-1.5B-Instruct was used (ADR 0003)
- Date: 2026-12-22

## Context
One small open-weight model must (a) follow a citation format ([P#] after each sentence),
(b) expose token log-probabilities for leave-one-out scoring (n+1 forward passes per answer,
n <= 8), (c) fit a Kaggle T4 (16 GB, no fast bfloat16) and (d) download on Kaggle without
friction. Prompts are about 600-1000 tokens with n=6 (measured with the Qwen2.5 tokenizer).

## Candidates
| Model | Size | Licence / access | Notes |
|---|---|---|---|
| **Qwen/Qwen3-4B-Instruct-2507** | 4B | Apache-2.0, not gated | Non-thinking instruct variant: no `<think>` block to strip before parsing and scoring. About 8 GB in float16. |
| microsoft/Phi-4-mini-instruct | 3.8B | MIT, not gated | Credible alternative of the same size. |
| meta-llama/Llama-3.2-3B-Instruct | 3B | Llama licence, gated | Needs an HF token and licence acceptance on Kaggle. |
| Qwen/Qwen2.5-1.5B-Instruct | 1.5B | Apache-2.0, not gated | Fallback if 4B is too slow; weaker at following the format. |

The list reflects what I know and has not been re-checked against the current model hubs;
a newer small model may suit better.

## Decision (proposed)
Qwen/Qwen3-4B-Instruct-2507 in float16, greedy decoding, prompt v1 (`configs/model.yaml`).
Accept if, on the 10-item M1 dev sample, most answers parse (final number plus at least one
cited sentence) and the log-probability check holds (`max_abs_logprob_gap` near 0).
Otherwise try Phi-4-mini-instruct with the same prompt before changing the prompt.
On acceptance, pin `revision` to the commit hash shown on the model page.

## Consequences
- One model for generation and influence scoring (the same `score()` path).
- Results are specific to this model (stated as a threat to validity).
- float16 on T4: the runner stops on non-finite log-probabilities. If that happens, see
  `docs/kaggle-runbook.md`.
- Local smoke tests use Qwen/Qwen2.5-0.5B-Instruct on CPU (`configs/model_cpu_smoke.yaml`);
  they test the code path only, never results.
