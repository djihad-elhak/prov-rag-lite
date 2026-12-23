# M1 - Build controlled contexts and produce a first end-to-end answer.

## Goal
Build controlled contexts and produce a first end-to-end answer.

## Inputs
Frozen subset; gold facts.

## Outputs
Contexts in `data/interim/`; generation module; first answers with citations.

## Steps
1. Build context: gold facts plus distractors from the same report to n passages (6 and 8).
2. Decide model and environment; write ADRs 0001 and 0002.
3. Implement prompt requiring passage-id citations and log-prob scoring.
4. Run on a handful of examples and inspect by hand.

## Acceptance criteria
- [x] Context builder deterministic (byte-identical rebuild; n6 contained in n8; 240 x 2 contexts in `data/interim/contexts/`)
- [x] Answers parse into claims with citations on a sample (CPU pilot, ADR 0003: 80 answers of Qwen2.5-1.5B, 95% parse, mean per-answer citation rate of numeric sentences 98.8%, gold cited in 81%; review in `experiments/runs/cpu_pilot/generations.review.md`, not versioned: it quotes FinQA passages)
- [x] ADRs written (0001 superseded for the pilot by 0003; 0002 accepted)

## Out of scope
Extraction, influence.
