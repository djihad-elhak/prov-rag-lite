"""Generate cited answers for controlled contexts (GPU on Kaggle; tiny models also run on CPU).
Resumable: contexts already in the output file are skipped. Run from the repository root:
    python scripts/generate.py --config configs/model.yaml [--limit K] [--split dev|eval|all]
"""
from __future__ import annotations

import argparse
import logging
import sys

from provrag.context.pipeline import load_contexts
from provrag.generation.model import load_model
from provrag.generation.runner import output_path, run_generation, select_contexts
from provrag.utils.config import load_generation_config
from provrag.utils.io import git_commit


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--config", default="configs/model.yaml")
    ap.add_argument("--limit", type=int, default=None, help="override run.limit")
    ap.add_argument("--split", default=None, help="override run.split")
    args = ap.parse_args(argv)
    # Third-party libraries stay at WARNING; only this project logs at INFO.
    logging.basicConfig(level=logging.WARNING, format="%(levelname)s %(message)s", stream=sys.stdout)
    logging.getLogger("provrag").setLevel(logging.INFO)
    log = logging.getLogger("generate")
    log.setLevel(logging.INFO)

    cfg = load_generation_config(args.config)
    split = args.split or cfg.split
    limit = args.limit if args.limit is not None else cfg.limit
    commit = git_commit()
    log.info("model %s, prompt %s, split %s, limit %s, commit %s",
             cfg.model_name, cfg.prompt_version, split, limit, commit)

    model = load_model(cfg.model_name, cfg.revision, cfg.dtype, cfg.device,
                       cfg.chat_template_kwargs, cfg.seed, cfg.num_threads)
    for path in cfg.contexts:
        contexts = select_contexts(load_contexts(path), split, limit, cfg.offset)
        out = output_path(cfg.output_dir, path, cfg.model_name, cfg.prompt_version)
        run_generation(model, contexts, cfg, out, commit)
        log.info("output: %s", out)
    return 0


if __name__ == "__main__":
    sys.exit(main())
