"""Configurations C1-C4, detection metrics and cluster-bootstrap intervals (M5-M6)."""
from __future__ import annotations

import random
from collections import defaultdict
from collections.abc import Callable, Sequence

from provrag.schemas import ERROR_TYPES, ClaimRecord

CONFIGS = ("C1", "C2", "C3", "C4")


def c2_flag(r: ClaimRecord, threshold: float, kind: str = "claim") -> bool:
    """Attribution-only: nothing cited, or some cited passage has Delta below the threshold."""
    if not r.cited:
        return True
    delta = r.min_delta_claim if kind == "claim" else r.min_delta_value
    if delta is None:
        delta = r.min_delta_claim
    return delta is None or delta < threshold


def flags(r: ClaimRecord, threshold: float, kind: str = "claim") -> dict[str, bool]:
    c1 = r.support_status in ("partial", "unsupported", "uncited")
    c2 = c2_flag(r, threshold, kind)
    c3 = r.verdict == "invalid"
    return {"C1": c1, "C2": c2, "C3": c3, "C4": c1 or c2 or c3}


def prf(y_true: Sequence[bool], y_pred: Sequence[bool]) -> dict[str, float]:
    tp = sum(t and p for t, p in zip(y_true, y_pred))
    fp = sum((not t) and p for t, p in zip(y_true, y_pred))
    fn = sum(t and (not p) for t, p in zip(y_true, y_pred))
    tn = sum((not t) and (not p) for t, p in zip(y_true, y_pred))
    precision = tp / (tp + fp) if tp + fp else 0.0
    recall = tp / (tp + fn) if tp + fn else 0.0
    f1 = 2 * precision * recall / (precision + recall) if precision + recall else 0.0
    return {"precision": precision, "recall": recall, "f1": f1,
            "tp": tp, "fp": fp, "fn": fn, "tn": tn, "n": len(y_true)}


def evaluate(records: list[ClaimRecord], threshold: float, kind: str = "claim") -> dict:
    """Overall and per-error-type P/R/F1 per configuration. Per type: clean + that type only."""
    fl = [flags(r, threshold, kind) for r in records]
    out: dict = {}
    for cfg in CONFIGS:
        res = {"overall": prf([r.label is not None for r in records], [f[cfg] for f in fl])}
        for et in ERROR_TYPES:
            idx = [i for i, r in enumerate(records) if r.label in (None, et)]
            if any(records[i].label == et for i in idx):
                res[et] = prf([records[i].label == et for i in idx], [fl[i][cfg] for i in idx])
        out[cfg] = res
    return out


def cluster_bootstrap(
    records: list,
    statistic: Callable[[list], float],
    key: Callable[[object], str],
    resamples: int = 1000,
    seed: int = 13,
    alpha: float = 0.05,
) -> tuple[float, float, float]:
    """(estimate, low, high): percentile interval, resampling clusters (items) with replacement."""
    groups: dict[str, list] = defaultdict(list)
    for r in records:
        groups[key(r)].append(r)
    names = sorted(groups)
    rng = random.Random(seed)
    est = statistic(records)
    stats = []
    for _ in range(resamples):
        sample = [r for name in rng.choices(names, k=len(names)) for r in groups[name]]
        stats.append(statistic(sample))
    stats.sort()
    lo = stats[int(alpha / 2 * resamples)]
    hi = stats[min(resamples - 1, int((1 - alpha / 2) * resamples))]
    return est, lo, hi


def calibrate_threshold(
    records: list[ClaimRecord], thresholds: list[float], kinds: tuple[str, ...] = ("claim", "value")
) -> tuple[float, str, float]:
    """(threshold, kind, F1) maximising C2 F1; ties go to the claim-token Delta, then lower thresholds."""
    best = (thresholds[0], kinds[0], -1.0)
    y = [r.label is not None for r in records]
    for kind in kinds:
        for t in thresholds:
            f1 = prf(y, [c2_flag(r, t, kind) for r in records])["f1"]
            if f1 > best[2] + 1e-12:
                best = (t, kind, f1)
    return best
