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
- [ ] Context builder deterministic
- [ ] Answers parse into claims with citations on a sample
- [ ] ADRs written

## Out of scope
Extraction, influence.
