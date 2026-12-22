"""Build the contexts of a whole subset and write them as JSONL."""
from __future__ import annotations

import logging
from pathlib import Path

from provrag.context.builder import build_context
from provrag.data.loader import index_by_id, load_split
from provrag.schemas import Context, ContextConfig, FinQAExample, Subset, SubsetConfig
from provrag.utils.io import read_jsonl, write_jsonl

logger = logging.getLogger(__name__)


def build_subset_contexts(
    subset: Subset,
    dev_examples: list[FinQAExample],
    eval_examples: list[FinQAExample],
    cfg: ContextConfig,
    n: int,
) -> list[Context]:
    """Contexts for every subset item at size n: development items first, then evaluation."""
    dev_by_id, eval_by_id = index_by_id(dev_examples), index_by_id(eval_examples)
    out = []
    for part, by_id in ((subset.development, dev_by_id), (subset.evaluation, eval_by_id)):
        for item in part.items:
            ex = by_id[item.id]
            out.append(build_context(ex, item.split, n, cfg.seed, cfg.strategy, cfg.min_tokens))
    return out


def context_path(output_dir: str | Path, subset_name: str, n: int) -> Path:
    return Path(output_dir) / f"{subset_name}_n{n}.jsonl"


def build_and_write(
    subset: Subset, data_cfg: SubsetConfig, cfg: ContextConfig, root: Path = Path(".")
) -> list[Path]:
    finqa = root / data_cfg.finqa_dir
    dev = load_split(finqa / data_cfg.development_file)
    ev = load_split(finqa / data_cfg.evaluation_file)
    paths = []
    for n in cfg.n_values:
        contexts = build_subset_contexts(subset, dev, ev, cfg, n)
        path = write_jsonl(
            context_path(root / cfg.output_dir, subset.name, n), (c.to_dict() for c in contexts)
        )
        logger.info("wrote %d contexts to %s", len(contexts), path)
        paths.append(path)
    return paths


def load_contexts(path: str | Path) -> list[Context]:
    return [Context.from_dict(d) for d in read_jsonl(path)]
