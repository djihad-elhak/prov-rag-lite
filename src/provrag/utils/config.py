"""YAML configuration loading."""
from __future__ import annotations

from pathlib import Path
from typing import Any

import yaml

from provrag.schemas import SubsetConfig


def load_yaml(path: str | Path) -> dict[str, Any]:
    with Path(path).open(encoding="utf-8") as f:
        data = yaml.safe_load(f)
    if not isinstance(data, dict):
        raise TypeError(f"{path}: top level must be a mapping")
    return data


def load_subset_config(path: str | Path) -> SubsetConfig:
    """Read the `finqa` and `subset` sections of configs/data.yaml."""
    data = load_yaml(path)
    finqa, sub = data["finqa"], data["subset"]
    return SubsetConfig(
        name=sub["name"],
        seed=int(sub["seed"]),
        finqa_dir=finqa["dir"],
        finqa_commit=finqa["commit"],
        development_file=finqa["development_file"],
        evaluation_file=finqa["evaluation_file"],
        subset_path=sub["path"],
        n_development=int(sub["n_development"]),
        n_evaluation=int(sub["n_evaluation"]),
        allowed_ops=frozenset(sub["allowed_ops"]),
        min_ops=int(sub["min_ops"]),
        max_ops=int(sub["max_ops"]),
        selection_rule=sub["selection_rule"],
    )
