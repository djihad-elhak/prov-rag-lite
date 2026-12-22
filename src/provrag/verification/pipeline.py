"""Verify claims and export the PROV-O graph (M4)."""
from __future__ import annotations

from pathlib import Path

from provrag.schemas import Claim, Context, Verdict, VerifyConfig
from provrag.utils.config import load_yaml
from provrag.utils.io import read_jsonl, write_jsonl
from provrag.verification.checker import verify_claim


def load_verify_config(path: str | Path, **overrides: float) -> VerifyConfig:
    d = load_yaml(path)
    d.update(overrides)
    return VerifyConfig(
        arithmetic_abs_factor=float(d["arithmetic_abs_factor"]),
        arithmetic_rel_tol=float(d["arithmetic_rel_tol"]),
        metric_min_overlap=int(d["metric_min_overlap"]),
    )


def verify_all(claims: list[Claim], contexts: dict[str, Context], cfg: VerifyConfig) -> list[Verdict]:
    out = []
    for c in claims:
        passages = {p.pid: p for p in contexts[c.context_id].passages}
        out.append(verify_claim(c, passages, cfg))
    return out


def save_verdicts(path: str | Path, verdicts: list[Verdict]) -> Path:
    return write_jsonl(path, (v.to_dict() for v in verdicts))


def load_verdicts(path: str | Path) -> list[Verdict]:
    return [Verdict.from_dict(d) for d in read_jsonl(path)]
