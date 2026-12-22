"""Build controlled contexts for the frozen subset (CPU). Run from the repository root:
    python scripts/build_contexts.py [--config configs/context.yaml]
"""
from __future__ import annotations

import argparse
import logging
import sys

from provrag.context.pipeline import build_and_write
from provrag.data.subset import load_subset
from provrag.utils.config import load_context_config, load_subset_config


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--config", default="configs/context.yaml")
    args = ap.parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(message)s", stream=sys.stdout)
    cfg = load_context_config(args.config)
    data_cfg = load_subset_config(cfg.data_config)
    build_and_write(load_subset(data_cfg.subset_path), data_cfg, cfg)
    return 0


if __name__ == "__main__":
    sys.exit(main())
