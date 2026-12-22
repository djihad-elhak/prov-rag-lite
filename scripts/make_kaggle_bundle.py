"""Zip the code, configs, subset and contexts for upload as a Kaggle dataset (CPU).
    python scripts/make_kaggle_bundle.py [--out dist/provrag_bundle.zip]
The bundle includes BUNDLE_COMMIT so that runs on Kaggle (no .git there) record the commit.
"""
from __future__ import annotations

import argparse
import logging
import sys
import zipfile
from pathlib import Path

from provrag.utils.io import git_commit

INCLUDE = ["pyproject.toml", "src", "scripts", "configs", "data/subsets", "data/interim/contexts"]
SKIP_PARTS = {"__pycache__", ".pytest_cache", ".ruff_cache"}


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--out", default="dist/provrag_bundle.zip")
    args = ap.parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(message)s", stream=sys.stdout)
    log = logging.getLogger("bundle")

    commit = git_commit()
    if commit.endswith("-dirty"):
        log.warning("WARNING: uncommitted changes; the bundle commit is %s", commit)
    if not Path("data/interim/contexts").exists():
        log.error("no contexts: run scripts/build_contexts.py first")
        return 1
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    n = 0
    with zipfile.ZipFile(out, "w", zipfile.ZIP_DEFLATED) as z:
        for entry in INCLUDE:
            p = Path(entry)
            files = [p] if p.is_file() else sorted(f for f in p.rglob("*") if f.is_file())
            for f in files:
                if f.suffix == ".pyc" or any(
                    part in SKIP_PARTS or part.endswith(".egg-info") for part in f.parts
                ):
                    continue
                z.write(f, f.as_posix())
                n += 1
        z.writestr("BUNDLE_COMMIT", commit + "\n")
    log.info("wrote %s (%d files, commit %s)", out, n, commit)
    return 0


if __name__ == "__main__":
    sys.exit(main())
