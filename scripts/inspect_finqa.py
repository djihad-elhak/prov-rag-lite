"""Inspect FinQA and check (or rebuild) the frozen subset.

Run from the repository root:
    python scripts/inspect_finqa.py                      # stats + check frozen subset
    python scripts/inspect_finqa.py --stats              # split statistics only
    python scripts/inspect_finqa.py --check              # rebuild in memory, compare to frozen file
    python scripts/inspect_finqa.py --write PATH [--force]  # write a rebuilt subset elsewhere

Exit code 1 if --check finds a difference.
"""
from __future__ import annotations

import argparse
import logging
import sys
from pathlib import Path

from provrag.data.loader import check_text_index, load_split
from provrag.data.stats import split_stats
from provrag.data.subset import build_subset, compare_subsets, is_eligible, load_subset, save_subset
from provrag.utils.config import load_subset_config

log = logging.getLogger("inspect_finqa")
SPLITS = ("train", "dev", "test", "private_test")


def report_stats(finqa_dir: Path, cfg) -> None:
    for split in SPLITS:
        path = finqa_dir / f"{split}.json"
        if not path.exists():
            log.info("%s: missing (%s)", split, path)
            continue
        examples = load_split(path)
        st = split_stats(examples)
        log.info("== %s: %d examples", split, st.n_examples)
        if not st.op_counts:
            continue
        log.info("  operators: %s", dict(st.op_counts.most_common()))
        log.info("  program lengths: %s", dict(sorted(st.program_lengths.items())))
        log.info("  gold key kinds: %s", dict(st.gold_key_kinds))
        if st.negative_text_keys:
            log.info("  negative text keys: %s", st.negative_text_keys)
        rep = check_text_index(examples)
        log.info(
            "  text_N == (pre_text + post_text)[N]: %d/%d (%.2f%%), mismatched %d, invalid %d",
            rep.matched, rep.checked, 100 * rep.match_rate, len(rep.mismatched), len(rep.invalid),
        )
        for ex_id, key in rep.mismatched[:5]:
            log.info("    mismatch example: %s %s", ex_id, key)
        n_ok = sum(is_eligible(e, cfg.allowed_ops, cfg.min_ops, cfg.max_ops) for e in examples)
        log.info("  eligible for subset rule: %d/%d", n_ok, len(examples))


def rebuild(finqa_dir: Path, cfg):
    dev = load_split(finqa_dir / cfg.development_file)
    ev = load_split(finqa_dir / cfg.evaluation_file)
    return build_subset(dev, ev, cfg)


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--config", default="configs/data.yaml")
    ap.add_argument("--finqa-dir", default=None, help="overrides finqa.dir from the config")
    ap.add_argument("--stats", action="store_true")
    ap.add_argument("--check", action="store_true")
    ap.add_argument("--write", default=None, metavar="PATH")
    ap.add_argument("--force", action="store_true", help="allow --write to overwrite PATH")
    args = ap.parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(message)s", stream=sys.stdout)

    cfg = load_subset_config(args.config)
    finqa_dir = Path(args.finqa_dir or cfg.finqa_dir)
    if not (args.stats or args.check or args.write):
        args.stats = args.check = True

    if args.stats:
        report_stats(finqa_dir, cfg)

    status = 0
    if args.check or args.write:
        subset = rebuild(finqa_dir, cfg)
        log.info("rebuilt %s: %d development, %d evaluation",
                 subset.name, subset.development.n, subset.evaluation.n)
        if args.check:
            diffs = compare_subsets(load_subset(cfg.subset_path), subset)
            if diffs:
                status = 1
                log.info("CHECK FAILED: rebuilt subset differs from %s", cfg.subset_path)
                for d in diffs:
                    log.info("  %s", d)
            else:
                log.info("CHECK OK: rebuilt subset identical to %s", cfg.subset_path)
        if args.write:
            log.info("wrote %s", save_subset(subset, args.write, overwrite=args.force))
    return status


if __name__ == "__main__":
    sys.exit(main())
