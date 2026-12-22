"""JSONL files, stable hashing, seeding and run metadata."""
from __future__ import annotations

import hashlib
import json
import subprocess
from collections.abc import Iterable, Iterator
from pathlib import Path
from typing import Any


def read_jsonl(path: str | Path) -> Iterator[dict[str, Any]]:
    with Path(path).open(encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                yield json.loads(line)


def write_jsonl(path: str | Path, records: Iterable[dict[str, Any]]) -> Path:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="\n") as f:
        for r in records:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
    return path


def append_jsonl(path: str | Path, record: dict[str, Any]) -> None:
    """Append one record and flush, so an interrupted run keeps everything written so far."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a", encoding="utf-8", newline="\n") as f:
        f.write(json.dumps(record, ensure_ascii=False) + "\n")
        f.flush()


def stable_hash(obj: Any) -> str:
    """sha256 of the canonical JSON form (sorted keys); identical across machines and runs."""
    blob = json.dumps(obj, sort_keys=True, ensure_ascii=False, separators=(",", ":"))
    return hashlib.sha256(blob.encode("utf-8")).hexdigest()


def stable_int(*parts: Any) -> int:
    """Deterministic 64-bit integer from the given parts (unlike hash(), not salted per process)."""
    return int(stable_hash([str(p) for p in parts])[:16], 16)


def git_commit(repo_root: str | Path = ".") -> str:
    """Current commit (with '-dirty' if there are uncommitted changes), else the BUNDLE_COMMIT file.

    BUNDLE_COMMIT is written by scripts/make_kaggle_bundle.py, for machines without .git.
    """
    root = Path(repo_root)
    try:
        sha = subprocess.run(
            ["git", "rev-parse", "HEAD"], cwd=root, capture_output=True, text=True, check=True
        ).stdout.strip()
        dirty = subprocess.run(
            ["git", "status", "--porcelain"], cwd=root, capture_output=True, text=True, check=True
        ).stdout.strip()
        return sha + ("-dirty" if dirty else "")
    except (OSError, subprocess.CalledProcessError):
        bundle = root / "BUNDLE_COMMIT"
        return bundle.read_text(encoding="utf-8").strip() if bundle.exists() else "unknown"
