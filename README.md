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
M0-M6 done as a **CPU pilot** (ADR 0003; the GPU quota was exhausted): Qwen2.5-1.5B-Instruct,
n=6, 20 dev + 60 eval questions. Results in `report/main.md` (summary) and `report/main.tex`
(paper; compile with pdflatex/bibtex, e.g. on Overleaf), metrics in
`experiments/results/cpu_pilot/`.

Headline (eval, 95% cluster-bootstrap CIs): support and influence disagree on 25.3% (20.0-30.7)
of the model's own citations, mostly supported-but-not-influential citations of values the answer
copies from its own earlier text; the graph verifier is the most precise detector (84%) and the
only one catching most scale and arithmetic errors, the hybrid reaches 91% recall at 56% precision.

Reproduce: `scripts/generate.py` (dev and eval, `configs/model_cpu.yaml`), then
`bash scripts/run_cpu_pilot.sh`. Next step: the full study on GPU (`docs/future-work.md`).
