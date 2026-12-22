# M2 - Extract claims and quantity tuples; implement the support check.

## Goal
Extract claims and quantity tuples; implement the support check.

## Inputs
Generated answers.

## Outputs
Claims and tuples in `data/processed/`; support module; manual accuracy estimate.

## Steps
1. Rule-based or few-shot extractor for atomic claims.
2. Quantity tuple extraction (value, unit, scale, metric, entity, period).
3. Support check by numeric/string match, optional NLI.
4. Manually label a sample and report extraction accuracy separately.

## Acceptance criteria
- [ ] Extraction accuracy measured on a manual sample
- [ ] Support check unit-tested

## Out of scope
Influence scoring, graph.
