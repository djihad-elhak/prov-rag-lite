"""M3 sanity check with the real model: toy contexts with a known driving passage.
For each toy, the cited passage that contains the answer's number should have the largest
leave-one-out Delta on the value tokens, distractors should be near zero, and changing the
number in the driving passage should make the stated value less likely.
    python scripts/influence_toy_check.py --config configs/model_cpu.yaml --out experiments/runs/cpu_pilot/toy_influence.json
"""
from __future__ import annotations

import argparse
import json
import logging
import sys
from pathlib import Path

from provrag.extraction.extract import extract_claims
from provrag.generation.model import load_model
from provrag.influence.loo import compute_influence
from provrag.schemas import Context, Passage
from provrag.support.match import check_support
from provrag.utils.config import load_generation_config

TOYS = [
    (
        Context("TOY/2021/a.pdf-1", "toy", 4, "what were net sales in 2021?",
                (Passage("P1", "text_0", "text", "the company operates 14 stores in texas .", False),
                 Passage("P2", "text_1", "text", "net sales were $ 812.4 million in 2021 .", True),
                 Passage("P3", "text_2", "text", "the board met 9 times during the year .", False),
                 Passage("P4", "text_3", "text", "headcount rose to 2350 employees .", False)),
                "", 812.4, "toy"),
        "Net sales in 2021 were $812.4 million [P2].\nFinal answer: 812.4",
        "P2",
    ),
    (
        Context("TOY/2021/b.pdf-1", "toy", 4, "what was the operating margin in 2020?",
                (Passage("P1", "text_0", "text", "the operating margin was 17.3 % in 2020 .", True),
                 Passage("P2", "text_1", "text", "the operating margin was 15.1 % in 2019 .", False),
                 Passage("P3", "text_2", "text", "capital spending was $ 41 million .", False),
                 Passage("P4", "text_3", "text", "the company has 3 segments .", False)),
                "", 17.3, "toy"),
        "The operating margin in 2020 was 17.3% [P1].\nFinal answer: 17.3%",
        "P1",
    ),
]


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--config", default="configs/model_cpu.yaml")
    ap.add_argument("--out", default="experiments/runs/cpu_pilot/toy_influence.json")
    args = ap.parse_args(argv)
    logging.basicConfig(level=logging.WARNING, format="%(message)s", stream=sys.stdout)
    log = logging.getLogger("toy")
    log.setLevel(logging.INFO)
    m = load_generation_config(args.config)
    model = load_model(m.model_name, m.revision, m.dtype, m.device, m.chat_template_kwargs,
                       m.seed, m.num_threads)
    results, all_ok = [], True
    for ctx, response, driver in TOYS:
        (claim,) = extract_claims(ctx.context_id, ctx.item_id, response)
        sup = {claim.claim_id: check_support(claim, {p.pid: p for p in ctx.passages})}
        res = compute_influence(model, ctx, response, [claim], sup, m.prompt_version)
        dv = {i.pid: round(i.delta_value, 3) for i in res.influences}
        top = max(dv, key=dv.get)
        subs = [round(s.delta_value, 3) for s in res.substitutions]
        ok = top == driver and all(dv[p] < dv[driver] / 2 for p in dv if p != driver) and \
            all(s > 0 for s in subs)
        all_ok &= ok
        results.append({"context": ctx.context_id, "driver": driver, "delta_value": dv,
                        "substitution_delta": subs, "passes": res.forward_passes,
                        "seconds": res.seconds, "ok": ok})
        log.info("%s driver %s: delta_value %s substitution %s -> %s", ctx.context_id, driver, dv,
                 subs, "OK" if ok else "UNEXPECTED")
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    Path(args.out).write_text(json.dumps({"all_ok": all_ok, "toys": results}, indent=1),
                              encoding="utf-8")
    return 0 if all_ok else 1


if __name__ == "__main__":
    sys.exit(main())
