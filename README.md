# PROV-RAG-Lite

Scoped research project aligned with the **PROV-RAG** internship (Pandore Associates / LISN-LaHDAK): explainability and provenance of RAG answers through knowledge graphs, with numerical claim verification on financial documents.

## Core question
When a RAG answer cites a passage for a numeric claim, are **support** (the passage contains the number), **influence** (the passage drove the generation) and **validity** (the number is right for that entity, period and unit) the same thing? Can a PROV-O graph plus symbolic checks detect where they differ?

## Research questions
- **RQ1** How often do support and influence disagree?
- **RQ2** Does graph-based verification catch numeric/temporal errors that citation and attribution checks miss?
- **RQ3** What is the cost-reliability trade-off of each configuration?

## Pipeline
FinQA subset -> controlled context (gold evidence + distractors) -> generation with citations -> claim and quantity extraction -> support check + influence scoring -> PROV-O graph -> constraint verifier -> metrics against injected-error ground truth.

## Compared configurations
C1 citation-only, C2 attribution-only, C3 graph-only, C4 hybrid.

## Repository map
| Folder | Purpose |
|---|---|
| `docs/` | Background, plan, design notes, decision records |
| `ontology/` | PROV-O extension vocabulary (Turtle) |
| `queries/` | SPARQL queries |
| `data/` | Datasets at each processing stage (not versioned) |
| `configs/` | YAML experiment and model configs |
| `src/provrag/` | Python package, one subpackage per pipeline stage |
| `scripts/` | Command-line entry points |
| `experiments/` | Run definitions and results |
| `tests/` | Unit, integration, fixtures |
| `notebooks/` | Exploration only |
| `report/` | Final write-up, figures, tables |
| `tasks/` | Milestone briefs M0-M6 for Claude Code |

Start with `CLAUDE.md` (working rules) and `ROADMAP.md` (milestones).

## Status
Planning finished (steps 1-2). M0 done (data inspected, subset `finqa_lite_v1` frozen and reproducible from `configs/data.yaml` via `provrag.data`, tests passing, Kaggle chosen for GPU stages). Next: M1 in `tasks/M1-context-generation.md`.
