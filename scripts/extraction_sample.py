"""Extraction accuracy on a hand-checked sample (M2; reported separately from the verifier).
    python scripts/extraction_sample.py make  --claims data/processed/<stem>.claims.jsonl --out docs/extraction-sample.csv --n 30
    (fill the *_ok columns with 1/0 by hand; blank = not applicable)
    python scripts/extraction_sample.py score --sample docs/extraction-sample.csv --out docs/extraction-accuracy.md
Rows are quantities of sampled claims; 'segment_ok' judges the claim boundary and its citations.
"""
from __future__ import annotations

import argparse
import csv
import random
import sys
from pathlib import Path

from provrag.support.pipeline import load_claims

FIELDS = ["role", "unit", "scale", "metric", "period"]
JUDGED = ["segment_ok", "value_ok"] + [f"{f}_ok" for f in FIELDS]


def make(claims_file: str, out: str, n: int, seed: int, split_prefix: str | None) -> None:
    claims = [c for c in load_claims(claims_file) if c.quantities]
    if split_prefix:
        claims = [c for c in claims if c.context_id.startswith(split_prefix)]
    rng = random.Random(seed)
    sample = sorted(rng.sample(claims, min(n, len(claims))), key=lambda c: c.claim_id)
    with open(out, "w", encoding="utf-8", newline="") as f:
        w = csv.writer(f)
        w.writerow(["claim_id", "claim_text", "citations", "raw", "value"] + FIELDS + JUDGED + ["note"])
        for c in sample:
            for q in c.quantities:
                w.writerow([c.claim_id, c.text, " ".join(c.citations), q.raw, q.value, q.role,
                            q.unit or "", f"{q.scale:g}", q.metric or "", q.period or ""]
                           + [""] * len(JUDGED) + [""])


def score(sample: str, out: str) -> None:
    with open(sample, encoding="utf-8") as f:
        rows = list(csv.DictReader(f))
    lines = ["# Extraction accuracy (hand-checked sample)", "",
             f"Sample: `{sample}`, {len({r['claim_id'] for r in rows})} claims, {len(rows)} quantities.",
             ("Judged by the assistant (Claude) against the claim text and the extraction rules' "
              "intent; not an independent human annotation. Blank = not applicable."), "",
             "| Field | Judged | Correct | Accuracy |", "|---|---|---|---|"]
    seg = {}
    for r in rows:
        if r["segment_ok"].strip():
            seg[r["claim_id"]] = r["segment_ok"].strip() == "1"
    lines.append(f"| claim segment + citations (per claim) | {len(seg)} | {sum(seg.values())} | "
                 f"{100 * sum(seg.values()) / max(1, len(seg)):.1f}% |")
    for col in JUDGED[1:]:
        vals = [r[col].strip() == "1" for r in rows if r[col].strip()]
        lines.append(f"| {col[:-3]} | {len(vals)} | {sum(vals)} | {100 * sum(vals) / max(1, len(vals)):.1f}% |")
    all_ok = [all(r[c].strip() in ("", "1") for c in JUDGED[1:]) for r in rows]
    lines += [(f"| full tuple (all judged fields right) | {len(all_ok)} | {sum(all_ok)} | "
              f"{100 * sum(all_ok) / max(1, len(all_ok)):.1f}% |"), ""]
    notes = [f"- `{r['claim_id']}` {r['raw']}: {r['note']}" for r in rows if r["note"].strip()]
    if notes:
        lines += ["## Error notes", ""] + notes + [""]
    Path(out).write_text("\n".join(lines), encoding="utf-8")


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    sub = ap.add_subparsers(dest="cmd", required=True)
    m = sub.add_parser("make")
    m.add_argument("--claims", required=True)
    m.add_argument("--out", required=True)
    m.add_argument("--n", type=int, default=30)
    m.add_argument("--seed", type=int, default=13)
    m.add_argument("--only", default=None, help="keep claims whose context id starts with this")
    s = sub.add_parser("score")
    s.add_argument("--sample", required=True)
    s.add_argument("--out", required=True)
    a = ap.parse_args(argv)
    if a.cmd == "make":
        make(a.claims, a.out, a.n, a.seed, a.only)
    else:
        score(a.sample, a.out)
    return 0


if __name__ == "__main__":
    sys.exit(main())
