"""Write report tables (LaTeX + Markdown) and figures from a run folder (M6, CPU).
    python scripts/make_report_tables.py --run experiments/runs/cpu_pilot --report report
"""
from __future__ import annotations

import argparse
import logging
import sys

from provrag.evaluation.report import write_report_assets


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--run", default="experiments/runs/cpu_pilot")
    ap.add_argument("--report", default="report")
    args = ap.parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(message)s", stream=sys.stdout)
    for name, path in write_report_assets(args.run, args.report).items():
        logging.getLogger("report").info("%s: %s", name, path)
    return 0


if __name__ == "__main__":
    sys.exit(main())
