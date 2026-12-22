# provrag/

| Subpackage | Role | Milestone |
|---|---|---|
| `data/` | Load FinQA, select the subset, split dev/eval. | M0 |
| `context/` | Build the controlled context: gold facts plus distractors. | M1 |
| `generation/` | Prompt the model and obtain answers with passage-id citations, plus log-probability scoring helpers. | M1 |
| `extraction/` | Atomic claims and quantity tuples (value, unit, scale, metric, entity, period). | M2 |
| `support/` | Does the cited passage contain the claimed value? String/numeric match, optional NLI. | M2 |
| `influence/` | Leave-one-out and substitution test; optional ContextCite baseline. | M3 |
| `provenance/` | Build the PROV-O graph with rdflib and run SPARQL. | M4 |
| `verification/` | Constraint checker: unit/scale, entity/metric, period, arithmetic, coverage; verdict valid/invalid/abstain. | M4 |
| `injection/` | Corrupt correct answers with error types E1-E6 and keep labels. | M5 |
| `evaluation/` | Configurations C1-C4, metrics, bootstrap intervals. | M5-M6 |
| `utils/` | Shared helpers: config loading, seeding, logging, io. | all |

`schemas.py` holds the typed dataclasses shared between stages (Passage, Claim, Quantity, Usage, Verdict). Stages communicate through these and through files in `data/`; no stage imports another stage's internals.
