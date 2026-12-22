"""YAML configuration loading."""
from __future__ import annotations

from pathlib import Path
from typing import Any

import yaml

from provrag.schemas import ContextConfig, GenerationConfig, SubsetConfig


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


def load_context_config(path: str | Path) -> ContextConfig:
    d = load_yaml(path)
    return ContextConfig(
        data_config=d["data_config"],
        seed=int(d["seed"]),
        n_values=tuple(int(n) for n in d["n_values"]),
        strategy=d["strategy"],
        min_tokens=int(d["min_tokens"]),
        output_dir=d["output_dir"],
    )


def load_generation_config(path: str | Path) -> GenerationConfig:
    d = load_yaml(path)
    m, dec, run = d["model"], d["decoding"], d["run"]
    if dec.get("do_sample", False):
        raise ValueError("only greedy decoding (do_sample: false) is supported")
    limit = run.get("limit")
    return GenerationConfig(
        model_name=m["name"],
        revision=m.get("revision"),
        dtype=m.get("dtype", "float16"),
        device=m.get("device", "auto"),
        chat_template_kwargs=dict(m.get("chat_template_kwargs") or {}),
        max_new_tokens=int(dec["max_new_tokens"]),
        prompt_version=d["prompt"]["version"],
        seed=int(run["seed"]),
        contexts=tuple(run["contexts"]),
        split=run.get("split", "all"),
        limit=None if limit is None else int(limit),
        output_dir=run["output_dir"],
        rescore=bool(run.get("rescore", True)),
        num_threads=m.get("num_threads"),
        offset=int(run.get("offset", 0)),
    )
