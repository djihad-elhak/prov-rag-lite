# M3 - Implement leave-one-out and substitution influence.

## Goal
Implement leave-one-out and substitution influence.

## Inputs
Contexts, generations, claims.

## Outputs
Influence scores per (claim, passage).

## Steps
1. Leave-one-out: n+1 forward passes on the fixed response.
2. Substitution test: alter a number in a passage and see whether the claim moves.
3. Sanity-check on toy contexts with a known driver.
4. Cache forward passes; record cost.
5. Optional: ContextCite baseline.

## Acceptance criteria
- [x] Toy contexts behave as expected (`scripts/influence_toy_check.py`: driver Delta 10-13 nats, distractors < 0.06, substitution 14-20 nats)
- [x] Cost recorded in forward passes and seconds (per answer in the influence files; summary in metrics.json `cost`)

## Out of scope
Graph, verifier.
