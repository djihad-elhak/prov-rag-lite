"""Create injected-error answers from correct answers (M5, CPU).
    python scripts/inject_errors.py --config configs/experiments/cpu_pilot.yaml
Writes <processed_dir>/<generations stem>.injections.jsonl (dev and eval items).
"""
from __future__ import annotations

import argparse
import collections
import logging
import sys
from pathlib import Path

from provrag.context.pipeline import load_contexts
from provrag.injection.pipeline import build_injections, save_injections
from provrag.schemas import Generation
from provrag.support.pipeline import claims_path, load_claims, load_supports, support_path
from provrag.utils.config import load_yaml
from provrag.utils.io import read_jsonl


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--config", default="configs/experiments/cpu_pilot.yaml")
    args = ap.parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(message)s", stream=sys.stdout)
    log = logging.getLogger("inject")
    cfg = load_yaml(args.config)
    contexts = {c.context_id: c for c in load_contexts(cfg["contexts"])}
    gens = [Generation.from_dict(d) for d in read_jsonl(cfg["generations"])]
    claims = load_claims(claims_path(cfg["processed_dir"], cfg["generations"]))
    supports = load_supports(support_path(cfg["processed_dir"], cfg["generations"]))
    inj = build_injections(contexts, gens, claims, supports,
                           int(cfg["injection"]["per_answer"]), int(cfg["seed"]))
    out = Path(cfg["processed_dir"]) / f"{Path(cfg['generations']).stem}.injections.jsonl"
    save_injections(out, inj)
    by = collections.Counter((i.split, i.error_type) for i in inj)
    log.info("%d injections -> %s", len(inj), out)
    log.info("by split/type: %s", dict(sorted(by.items())))
    return 0


if __name__ == "__main__":
    sys.exit(main())
