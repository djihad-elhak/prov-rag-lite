# Kaggle runbook (GPU stages)

## One-time setup
1. Locally, from the repo root, with everything committed:
   `python scripts/build_contexts.py` then `python scripts/make_kaggle_bundle.py` -> `dist/provrag_bundle.zip`
   (code, configs, subset, contexts and a BUNDLE_COMMIT file; no raw FinQA needed on Kaggle).
2. kaggle.com -> Datasets -> New dataset -> upload `provrag_bundle.zip` (private). Kaggle unzips it.
   For a new bundle later: open the dataset -> New version -> upload the new zip.

## M1 generation
1. Create a notebook from `notebooks/01-kaggle-m1-generate.ipynb` (File -> Import notebook).
2. Settings: Accelerator **GPU T4 x2**, Internet **on** (model download from Hugging Face). Add the dataset as input.
3. Run all. Generation is resumable: after a disconnect, re-run from cell 1; finished answers are skipped.
4. Download `/kaggle/working/generations.zip` (Output panel) and unzip it into the repository root locally,
   so files land in `data/interim/generations/`.
5. Locally: `python scripts/review_generations.py --contexts data/interim/contexts/finqa_lite_v1_n6.jsonl --generations data/interim/generations/finqa_lite_v1_n6__Qwen3-4B-Instruct-2507__v1.jsonl`
   writes a `.review.md` report next to the file for hand inspection.

## Troubleshooting
- `FloatingPointError: non-finite log-probabilities`: float16 overflow. Set `dtype: float32` in `configs/model.yaml`
  (4B in float32 is about 16 GB: too much for one T4; switch to Phi-4-mini-instruct or Qwen2.5-1.5B per ADR 0001).
- Out of memory: lower `max_new_tokens` or use the smaller fallback model.
- Model download fails: check that Internet is on in the notebook settings.

Rules: scripts are resumable and append JSONL; each record carries model name, seed and git commit.
