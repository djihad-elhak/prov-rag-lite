# Future work

Parked ideas (not in scope): real retriever, Pandore data, Shapley-style attribution, richer ontology, larger models, TAT-QA and other benchmarks.

From the CPU pilot (ADR 0003), to run when a GPU is available:
- The full study: Qwen3-4B-Instruct (`configs/model.yaml`), all 40 dev + 200 eval items, n in {6, 8}
  (the "more distractors" comparison on nested contexts is not run in the pilot).
- Substitution test by regeneration (does the generated number change?) instead of log-probability.
- Leave-one-out on all passages for injected answers (the pilot scores only the corrupted claim's
  cited passages).
- A model-based (few-shot) claim extractor compared with the rule-based one.
- ContextCite as an attribution baseline.
- Independent human annotation of the extraction sample (the pilot sample was checked by the
  assistant).
