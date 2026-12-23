# Design

Pipeline: context building -> generation with citations -> claim/quantity extraction -> support check and influence scoring (independent) -> PROV-O graph -> verifier -> metrics.

Quantity tuple: (value, unit, scale, metric, entity, period).
Cost: scoring a fixed response with leave-one-out takes n+1 forward passes.
Support and influence are computed independently and stored on the same `prov:Usage`.

## Controlled context (M1, `provrag.context`)
- Passage = one report sentence (`text_N`, over pre_text + post_text) or one table row (`table_N`).
- Table rows are rendered with FinQA's own gold_inds template (`<header0> the <row> of <col> is <cell> ;`), for gold and distractor rows alike, so format does not reveal gold passages.
- Context = all gold facts + top-ranked distractors from the same report, up to n in {6, 8}.
- Distractor ranking (`strategy: overlap`): distinct content words shared with the question (small stopword list), ties broken by a draw seeded on (seed, item id). This favours hard distractors such as the same metric in another year or other rows of the same table. `strategy: random` exists for ablation.
- Excluded as distractors: passages under 4 words and the header row (a header has no facts; it is kept only when it is a gold fact).
- The ranking does not depend on n, so the n=8 context contains the n=6 context: the effect of adding distractors is measured on nested contexts.
- Presentation order is shuffled with a draw seeded on (seed, item id, n); ids P1..Pn follow that order.
- Output: `data/interim/contexts/<subset>_n<N>.jsonl`, one `Context` per line, dev items first.

## Generation (M1, `provrag.generation`)
- Prompt v1 (`prompts.py`): system rules + one invented demonstration + passages + question. Each sentence with a number ends with [P#] citations; last line `Final answer: <number>`.
- Leave-one-out (M3) uses `build_messages(ctx, exclude={pid})`: remaining passages keep their ids.
- Decoding: greedy, a fresh `GenerationConfig` (the model's default repetition penalty and sampling settings are not applied).
- `HFModel.score(messages, response)` returns log P(token | prompt, prefix) for the response re-tokenised from its text, with char offsets; `TokenScores.span_logprob` sums a claim's span. Every scoring call sees the same response tokens.
- Sanity check stored per answer: `response_logprob` (score pass) vs `generation_logprob` (decoder); equal on the CPU smoke test.
- Output: `data/interim/generations/<contexts>__<model>__<prompt>.jsonl`, appended per answer (resumable), with model, seed, git commit, context hash, timing.
- `parse.py` splits the answer into sentences with citations (citations after a period attach to the previous sentence). Claim and quantity extraction proper is M2.

## Claims and quantities (M2, `provrag.extraction`)
- Rule-based, no model. A claim = one sentence of the answer (the `Final answer` line excluded) with the
  citation groups that follow it (`[P1][P2]`, `[P1, P2]`); citations after a period attach to the
  previous sentence.
- Quantity tuple per number: value, raw text, unit (`USD` from `$`/dollars, `%`), scale (thousand,
  million, billion, also `mn`/`bn`), metric (the noun phrase before the number, inside its clause,
  leading verbs and function words stripped), entity (the report's ticker: FinQA reports are
  single-company), period (years 1990-2035 in the clause; years are never quantities).
- Roles: `stated` (a value asserted in prose), `operand` / `result` (parts of a written calculation
  `a op b = c`, evaluated with a safe AST evaluator), `constant` (100, 1000, 1000000 inside a
  calculation: not required to appear in a passage). Day numbers after month names are skipped.
- Accuracy is measured on a manually checked sample (`scripts/extraction_sample.py`,
  `docs/extraction-accuracy.md`), separately from the verifier (CLAUDE.md rule 9).

## Support (M2, `provrag.support`)
- A cited passage supports a value if it contains the same number at the claim's precision
  (rounded to the claim's decimals), or x100 / /100 when the claim is a percentage.
- Status per claim: `supported` (every stated/operand value found in some cited passage),
  `partial`, `unsupported`, `uncited` (has values, no citation), `no_values`.
- C1 (citation-only) flags `partial`, `unsupported` and `uncited` claims.

## Influence (M3, `provrag.influence`)
- Leave-one-out on the fixed response: Delta_i = log P(z | q, C) - log P(z | q, C \ {c_i}),
  summed over the claim's tokens (citation markers excluded: the model cannot cite an absent id
  anyway) and, separately, over the tokens of its numbers (`delta_value`).
- One base pass + one pass per passage. The base pass's key-value cache is reused up to the first
  changed token (`HFModel.score_variants`), which halves the cost on CPU with identical scores.
- Substitution test: for each (claim value, cited passage containing it) pair, the number in the
  passage is multiplied by 1.37 (same format) and the drop in log P of the claim's value tokens is
  recorded; one forward pass per pair. A large drop means the value is read from that passage.
- C2 (attribution-only) flags a claim with no citation, or with some cited passage whose Delta is
  below tau. tau and the Delta variant (claim or value tokens) are chosen on dev data.

## Provenance graph (M4, `provrag.provenance`, `ontology/provrag.ttl`, `queries/`)
- PROV-O: the answer (`pr:Answer`, a `prov:Entity`) `prov:wasGeneratedBy` a `pr:Generation`
  activity that `prov:used` every passage; each `pr:Claim` `prov:wasDerivedFrom` the answer and has
  `pr:Quantity` nodes (value, unit, scale, metric, entity, period, role). Per (claim, passage) a
  `prov:Usage` (via `prov:qualifiedUsage`) carries `pr:cited`, `pr:supports`, `pr:influence`
  (Delta on claim tokens), `pr:valueInfluence` and `pr:substitutionDelta`. The claim's
  `pr:verdict` is generated by a `pr:Verification` activity.
- SPARQL queries (`queries/*.rq`): post-rationalisation (cited and supporting but not
  influential), influence without support, uncited influence, period mismatch, claims with no
  cited source, per-passage summary, verdict counts. The experiment checks that the SPARQL counts
  equal the Python counts.

## Verifier (M4, `provrag.verification`)
- Evidence = the occurrence of a claim value in a cited passage, with the local label text (for
  table rows the row and column labels), the passage's scale word and years.
- Five families: unit_scale, entity_metric, period, arithmetic, coverage (see the module
  docstring). Verdict `invalid` if any of the first four fails; `abstain` if coverage fails or
  nothing could be checked; else `valid`. C3 (graph-only) flags `invalid`.
- One tolerance is calibrated on dev data: the arithmetic factor k (|y - f(v)| <= k * half a unit of
  the last written digit).

## Injection and evaluation (M5-M6, `provrag.injection`, `provrag.evaluation`)
- Clean claims: claims with citations and at least one number, from answers that are numerically
  correct (loose match). Corrupted claims: 2 injected errors per correct answer, distinct types,
  balanced across E1-E6 by a seeded draw; each corrupts one claim, re-extracted from the edited text
  (edits that change the number of claims are rejected).
- The corrupted answer is scored again with leave-one-out on the corrupted claim's cited passages.
- C4 (hybrid) = C1 or C2 or C3.
- Calibration on dev only: k maximises C3 F1, then (tau, Delta variant) maximises C2 F1.
- Metrics on eval: P/R/F1 overall and per error type (clean claims + that type), abstention rate,
  95% intervals by a cluster bootstrap over items (1000 resamples, seed 13). RQ1: on the model's
  own (claim, cited passage) pairs, rates of support-without-influence, influence-without-support
  and their sum (disagreement), with the substitution test as a second influence signal. RQ3:
  forward passes and seconds per answer per configuration.
