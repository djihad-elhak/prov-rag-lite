"""Constraint checker (M4): five families, verdict valid / invalid / abstain.

- unit_scale: claim scale word vs passage scale ('in millions'); $ claim vs % evidence.
- entity_metric: the claim metric shares a content word with the evidence labels.
  (Entity: FinQA reports are single-company, so entity is the report's company and not checked
  separately.)
- period: claim years intersect the years of the evidence labels, when both exist.
- arithmetic: written calculations recompute within tolerance |y - f(v)| <= k * 0.5 * 10^-d
  (or a relative tolerance), allowing a ratio written as a percentage; signs are ignored
  because answers state decreases as positive numbers.
- coverage: every checkable value is found in a cited passage; otherwise abstain.
Verdict: invalid if any of the first four fails; else abstain if coverage fails or nothing
could be checked; else valid.
"""
from __future__ import annotations

import re

from provrag.extraction.quantities import years_in
from provrag.schemas import Calculation, Claim, Passage, Verdict, VerifyConfig
from provrag.verification.evidence import Evidence, find_evidence

GENERIC_WORDS = {
    "total", "totals", "amount", "amounts", "value", "values", "percentage", "percent", "change",
    "changes", "number", "numbers", "share", "ratio", "difference", "sum", "year", "years",
    "period", "net", "the", "of", "and", "in", "for", "to", "a", "an", "from", "on", "at", "by",
    "with", "all", "its", "our", "their", "this", "that", "which", "was", "were", "is", "are",
}


def content_words(text: str) -> set[str]:
    out = set()
    for w in re.findall(r"[a-z][a-z\-']+", text.lower()):
        w = w.strip("'-")
        if w.endswith("s") and len(w) > 3:
            w = w[:-1]
        if w and w not in GENERIC_WORDS:
            out.add(w)
    return out


def check_arithmetic(calc: Calculation, cfg: VerifyConfig) -> bool:
    d = len(calc.result_raw.split(".")[1]) if "." in calc.result_raw else 0
    candidates = [calc.computed]
    if calc.result_is_percent:
        candidates += [calc.computed * 100, calc.computed / 100]
    for f in candidates:
        err = abs(abs(calc.result) - abs(f))  # magnitudes: "a decline of 3.2%" for -3.2
        if err <= cfg.arithmetic_abs_factor * 0.5 * 10 ** (-d) + 1e-9:
            return True
        if cfg.arithmetic_rel_tol and err <= cfg.arithmetic_rel_tol * abs(f):
            return True
    return False


def verify_claim(claim: Claim, passages: dict[str, Passage], cfg: VerifyConfig) -> Verdict:
    checks = {f: "skip" for f in ("unit_scale", "entity_metric", "period", "arithmetic", "coverage")}
    details: list[str] = []
    cited = [passages[p] for p in claim.citations if p in passages]

    def fail(family: str, why: str) -> None:
        checks[family] = "fail"
        details.append(f"{family}: {why}")

    def ok(family: str) -> None:
        if checks[family] == "skip":
            checks[family] = "pass"

    # Evidence for each checkable value.
    evidence: list[tuple[object, Evidence | None]] = []
    for q in claim.checkable:
        ev = next((e for p in cited if (e := find_evidence(q, p)) is not None), None)
        evidence.append((q, ev))
    if claim.checkable:
        missing = [q.raw for q, ev in evidence if ev is None]
        if missing:
            fail("coverage", f"no cited passage contains {missing}")
        else:
            ok("coverage")

    claim_years = set(years_in(claim.text))
    for q, ev in evidence:
        if ev is None:
            continue
        # unit / scale
        if q.scale != 1.0 and ev.scale is not None:
            if q.scale != ev.scale:
                fail("unit_scale", f"{q.raw}: claim scale {q.scale:g} vs passage {ev.scale:g}")
            else:
                ok("unit_scale")
        if q.unit == "USD" and ev.percent:
            fail("unit_scale", f"{q.raw}: claim in $ but passage value is a percentage")
        elif q.unit == "USD" and ev.scale is not None and q.scale == 1.0:
            ok("unit_scale")
        # entity / metric (stated values only: operands have no local metric)
        if q.role == "stated" and q.metric:
            mw = content_words(q.metric)
            if mw:
                if len(mw & content_words(ev.local)) >= cfg.metric_min_overlap:
                    ok("entity_metric")
                else:
                    fail("entity_metric", f"{q.raw}: metric '{q.metric}' not in '{ev.local[:80]}'")
        # period
        if claim_years and ev.years:
            if claim_years & set(ev.years):
                ok("period")
            else:
                fail("period", f"{q.raw}: claim years {sorted(claim_years)} vs passage {list(ev.years)}")

    for calc in claim.calculations:
        if check_arithmetic(calc, cfg):
            ok("arithmetic")
        else:
            fail("arithmetic", f"{calc.expression} = {calc.computed:.6g}, claim says {calc.result_raw}")

    hard = [f for f in ("unit_scale", "entity_metric", "period", "arithmetic") if checks[f] == "fail"]
    if hard:
        verdict = "invalid"
    elif (
        checks["coverage"] == "fail"
        or all(r == "skip" for r in checks.values())
        or (not claim.checkable and not claim.calculations)
    ):
        verdict = "abstain"
    else:
        verdict = "valid"
    return Verdict(claim.claim_id, verdict, checks, tuple(details))
