"""Calibrate on dev, evaluate C1-C4 on eval, write metrics to the run folder (M5-M6, CPU).
    python scripts/run_experiment.py --config configs/experiments/cpu_pilot.yaml
"""
from __future__ import annotations

import argparse
import logging
import sys

from provrag.evaluation.experiment import run_experiment


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--config", default="configs/experiments/cpu_pilot.yaml")
    args = ap.parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(message)s", stream=sys.stdout)
    run_experiment(args.config)
    return 0


if __name__ == "__main__":
    sys.exit(main())
