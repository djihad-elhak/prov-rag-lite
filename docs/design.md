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
