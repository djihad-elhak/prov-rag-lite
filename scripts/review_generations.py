"""Parse generations, print a summary and write a markdown report for hand inspection (CPU).
    python scripts/review_generations.py --contexts data/interim/contexts/finqa_lite_v1_n6.jsonl \
        --generations data/interim/generations/<file>.jsonl [--out report.md]
"""
from __future__ import annotations

import argparse
import json
import logging
import sys
from pathlib import Path

from provrag.context.pipeline import load_contexts
from provrag.generation.review import review, summarise, to_markdown
from provrag.schemas import Generation
from provrag.utils.io import read_jsonl


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--contexts", required=True)
    ap.add_argument("--generations", required=True)
    ap.add_argument("--out", default=None, help="markdown report (default: next to generations)")
    args = ap.parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(message)s", stream=sys.stdout)
    log = logging.getLogger("review")

    contexts = {c.context_id: c for c in load_contexts(args.contexts)}
    gens = [Generation.from_dict(d) for d in read_jsonl(args.generations)]
    reviews = [review(contexts[g.context_id], g) for g in gens]
    log.info(json.dumps(summarise(reviews), indent=1))
    out = Path(args.out) if args.out else Path(args.generations).with_suffix(".review.md")
    out.write_text(to_markdown(reviews, Path(args.generations).stem), encoding="utf-8")
    log.info("report: %s", out)
    return 0


if __name__ == "__main__":
    sys.exit(main())
