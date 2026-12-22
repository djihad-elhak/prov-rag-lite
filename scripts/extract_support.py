"""Extract claims and quantity tuples and check support for a generations file (M2, CPU).
    python scripts/extract_support.py --contexts data/interim/contexts/finqa_lite_v1_n6.jsonl \
        --generations data/interim/generations/<file>.jsonl [--out-dir data/processed]
"""
from __future__ import annotations

import argparse
import logging
import sys

from provrag.context.pipeline import load_contexts
from provrag.support.pipeline import run


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--contexts", required=True)
    ap.add_argument("--generations", required=True)
    ap.add_argument("--out-dir", default="data/processed")
    args = ap.parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(message)s", stream=sys.stdout)
    contexts = {c.context_id: c for c in load_contexts(args.contexts)}
    run(contexts, args.generations, args.out_dir)
    return 0


if __name__ == "__main__":
    sys.exit(main())
