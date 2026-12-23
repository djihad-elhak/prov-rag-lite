# M4 - Build the PROV-O graph, SPARQL queries and the verifier.

## Goal
Build the PROV-O graph, SPARQL queries and the verifier.

## Inputs
Claims, support flags, influence scores.

## Outputs
`ontology/provrag.ttl`; graphs; `queries/*.rq`; verifier with tests.

## Steps
1. Write the minimal vocabulary in Turtle.
2. Export graphs with rdflib.
3. Implement five constraint families with verdicts valid/invalid/abstain.
4. Unit-test the verifier before using it.
5. Calibrate placeholder thresholds on dev data only.

## Acceptance criteria
- [x] Graphs load and queries return expected rows on fixtures (`tests/unit/provenance/`; on real data SPARQL counts equal the Python counts)
- [x] Verifier tests pass (`tests/unit/verification/`); arithmetic factor k=10 calibrated on dev

## Out of scope
Error injection, full runs.
