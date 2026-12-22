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
- [ ] Toy contexts behave as expected
- [ ] Cost recorded in forward passes and seconds

## Out of scope
Graph, verifier.
