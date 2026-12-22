# Kaggle runbook (GPU stages)

1. Push the repository to GitHub (or upload it as a Kaggle dataset).
2. New Kaggle notebook, accelerator GPU, internet on if you need to download weights.
3. Clone or attach the repo, then `pip install -e ".[model]"`.
4. Put FinQA `dev.json` and `test.json` in `data/raw/` (clone https://github.com/czyssrs/FinQA at commit 0f16e28... and copy `dataset/`).
5. Run the stage script with its config, e.g. `python scripts/generate.py --config configs/model.yaml`.
6. Download the outputs (`data/interim/...`) and put them in the same folder locally.

Rules: scripts must be resumable and cache forward passes; write outputs as JSONL; log model name, seed, commit.
Details depend on the stage scripts, which do not exist yet; update this file in M1.
