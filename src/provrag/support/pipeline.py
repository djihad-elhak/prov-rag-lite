"""Run extraction and the support check over a generations file (M2, CPU)."""
from __future__ import annotations

import logging
from pathlib import Path

from provrag.extraction.extract import extract_claims
from provrag.schemas import Claim, ClaimSupport, Context, Generation
from provrag.support.match import check_support
from provrag.utils.io import read_jsonl, write_jsonl

logger = logging.getLogger(__name__)


def claims_path(out_dir: str | Path, generations_file: str | Path) -> Path:
    return Path(out_dir) / f"{Path(generations_file).stem}.claims.jsonl"


def support_path(out_dir: str | Path, generations_file: str | Path) -> Path:
    return Path(out_dir) / f"{Path(generations_file).stem}.support.jsonl"


def process(
    contexts: dict[str, Context], generations: list[Generation]
) -> tuple[list[Claim], list[ClaimSupport]]:
    claims: list[Claim] = []
    supports: list[ClaimSupport] = []
    for g in generations:
        ctx = contexts[g.context_id]
        passages = {p.pid: p for p in ctx.passages}
        for c in extract_claims(g.context_id, g.item_id, g.response):
            claims.append(c)
            supports.append(check_support(c, passages))
    return claims, supports


def run(contexts: dict[str, Context], generations_file: str | Path, out_dir: str | Path) -> None:
    gens = [Generation.from_dict(d) for d in read_jsonl(generations_file)]
    claims, supports = process(contexts, gens)
    write_jsonl(claims_path(out_dir, generations_file), (c.to_dict() for c in claims))
    write_jsonl(support_path(out_dir, generations_file), (s.to_dict() for s in supports))
    logger.info("%d answers -> %d claims (%s)", len(gens), len(claims), out_dir)


def load_claims(path: str | Path) -> list[Claim]:
    return [Claim.from_dict(d) for d in read_jsonl(path)]


def load_supports(path: str | Path) -> list[ClaimSupport]:
    return [ClaimSupport.from_dict(d) for d in read_jsonl(path)]
