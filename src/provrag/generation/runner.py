"""Answer a list of contexts with a model, appending one Generation per line (resumable)."""
from __future__ import annotations

import logging
import math
import re
import time
from pathlib import Path

from provrag.generation.model import LanguageModel
from provrag.generation.prompts import build_messages
from provrag.schemas import Context, Generation, GenerationConfig
from provrag.utils.io import append_jsonl, read_jsonl, stable_hash

logger = logging.getLogger(__name__)


def select_contexts(
    contexts: list[Context], split: str, limit: int | None, offset: int = 0
) -> list[Context]:
    """Keep one split ('dev', 'eval' or 'all'), then `limit` contexts from `offset` in file order.

    Subset order is a seeded shuffle of a stratified draw, so a prefix is a random sample.
    """
    if split not in ("dev", "eval", "all"):
        raise ValueError(f"split must be dev, eval or all, not {split!r}")
    chosen = [c for c in contexts if split == "all" or c.split == split][offset:]
    return chosen if limit is None else chosen[:limit]


def model_slug(name: str) -> str:
    return re.sub(r"[^A-Za-z0-9.]+", "-", name.split("/")[-1]).strip("-")


def output_path(output_dir: str | Path, contexts_file: str | Path, model: str, version: str) -> Path:
    return Path(output_dir) / f"{Path(contexts_file).stem}__{model_slug(model)}__{version}.jsonl"


def done_ids(path: Path) -> set[str]:
    return {r["context_id"] for r in read_jsonl(path)} if path.exists() else set()


def generate_one(
    model: LanguageModel, ctx: Context, cfg: GenerationConfig, commit: str
) -> Generation:
    messages = build_messages(ctx, cfg.prompt_version)
    t0 = time.perf_counter()
    if cfg.rescore:
        response, gen_lp = model.generate(messages, cfg.max_new_tokens)
        scores = model.score(messages, response)
        source = "rescore"
    else:
        response, scores = model.generate_scored(messages, cfg.max_new_tokens)
        gen_lp = scores.total
        source = "decoder"
    seconds = time.perf_counter() - t0
    if not all(math.isfinite(x) for x in scores.logprobs):
        raise FloatingPointError(
            f"{ctx.context_id}: non-finite log-probabilities (float16 overflow?); "
            "see docs/kaggle-runbook.md"
        )
    return Generation(
        context_id=ctx.context_id,
        item_id=ctx.item_id,
        n=ctx.n,
        context_hash=stable_hash(ctx.to_dict()),
        model=model.name,
        prompt_version=cfg.prompt_version,
        decoding={"do_sample": False, "max_new_tokens": cfg.max_new_tokens},
        response=response,
        response_tokens=scores.tokens,
        token_logprobs=scores.logprobs,
        response_logprob=scores.total,
        generation_logprob=gen_lp,
        n_prompt_tokens=scores.n_prompt_tokens,
        seconds=round(seconds, 3),
        seed=cfg.seed,
        git_commit=commit,
        logprob_source=source,
    )


def run_generation(
    model: LanguageModel,
    contexts: list[Context],
    cfg: GenerationConfig,
    out_path: str | Path,
    commit: str,
) -> int:
    """Generate for every context not yet in out_path. Returns the number of new records."""
    out_path = Path(out_path)
    done = done_ids(out_path)
    todo = [c for c in contexts if c.context_id not in done]
    logger.info("%s: %d to do, %d already done", out_path.name, len(todo), len(done))
    for i, ctx in enumerate(todo, start=1):
        gen = generate_one(model, ctx, cfg, commit)
        append_jsonl(out_path, gen.to_dict())
        logger.info(
            "[%d/%d] %s  %.1fs  logprob %.2f (decoder %s)",
            i, len(todo), ctx.context_id, gen.seconds, gen.response_logprob,
            "n/a" if gen.generation_logprob is None else f"{gen.generation_logprob:.2f}",
        )
    return len(todo)
