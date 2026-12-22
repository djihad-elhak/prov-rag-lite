# data/

Datasets at each stage. Contents are not versioned (see `.gitignore`); only READMEs and subset id lists are.

| Folder | Content |
|---|---|
| `raw/` | Original FinQA files, untouched |
| `interim/` | Intermediate outputs (contexts, raw generations) |
| `processed/` | Final inputs to evaluation (extracted claims, injected-error test set) |
| `subsets/` | Frozen id lists (versioned) |
