"""Run influence scoring over a generations file, resumable (M3)."""
from __future__ import annotations

import logging
from collections import defaultdict
from pathlib import Path

from provrag.influence.loo import compute_influence
from provrag.schemas import Claim, ClaimSupport, Context, Generation, InfluenceResult
from provrag.utils.io import append_jsonl, read_jsonl

logger = logging.getLogger(__name__)


def influence_path(out_dir: str | Path, generations_file: str | Path) -> Path:
    return Path(out_dir) / f"{Path(generations_file).stem}.influence.jsonl"


def load_influence(path: str | Path) -> list[InfluenceResult]:
    return [InfluenceResult.from_dict(d) for d in read_jsonl(path)] if Path(path).exists() else []


def run_influence(
    model,
    contexts: dict[str, Context],
    generations: list[Generation],
    claims: list[Claim],
    supports: list[ClaimSupport],
    out_path: str | Path,
    prompt_version: str,
    commit: str,
    substitute: bool = True,
) -> int:
    """Score every generation not yet in out_path; returns the number newly scored."""
    out_path = Path(out_path)
    done = {r.response_id for r in load_influence(out_path)}
    by_ctx: dict[str, list[Claim]] = defaultdict(list)
    for c in claims:
        by_ctx[c.context_id].append(c)
    sup = {s.claim_id: s for s in supports}
    todo = [g for g in generations if g.context_id not in done]
    logger.info("%s: %d to score, %d already done", out_path.name, len(todo), len(done))
    for i, g in enumerate(todo, start=1):
        res = compute_influence(
            model, contexts[g.context_id], g.response, by_ctx[g.context_id], sup,
            prompt_version, substitute=substitute, git_commit=commit,
        )
        append_jsonl(out_path, res.to_dict())
        logger.info("[%d/%d] %s  %d passes  %.1fs", i, len(todo), g.context_id,
                    res.forward_passes, res.seconds)
    return len(todo)
