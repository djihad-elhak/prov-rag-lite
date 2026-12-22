"""End-to-end run on toy data with a fake model: M2 -> M3 -> M4 -> M5 -> run_experiment."""
import json
import re
from pathlib import Path

import yaml

from provrag.evaluation.experiment import run_experiment
from provrag.evaluation.report import write_report_assets
from provrag.generation.model import TokenScores
from provrag.influence.loo import compute_influence
from provrag.influence.pipeline import influence_path, run_influence
from provrag.injection.pipeline import build_injections, injected_claims, save_injections
from provrag.schemas import Context, Generation, Passage
from provrag.support.pipeline import claims_path, load_claims, load_supports, run, support_path
from provrag.utils.io import append_jsonl, write_jsonl

REPO = Path(__file__).resolve().parents[2]


class Fake:
    name = "fake"

    def _score(self, messages, response):
        prompt = messages[-1]["content"]
        lps = [-1.0] * len(response)
        for m in re.finditer(r"\d+(?:\.\d+)?", response):
            for i in range(m.start(), m.end()):
                lps[i] = -0.1 if m.group(0) in prompt else -3.0
        return TokenScores(tuple(response), tuple(lps),
                           tuple((i, i + 1) for i in range(len(response))), 10)

    def score_variants(self, base, variants, response):
        return self._score(base, response), [self._score(v, response) for v in variants]


def make_item(k, split):
    a, b = 100 + 10 * k, 400 + 20 * k
    ctx = Context(
        item_id=f"T{k}/2005/p.pdf-1", split=split, n=3, question="what share of total is x?",
        passages=(
            Passage("P1", "table_2", "table", "( in millions ) the capital leases of 2005 is 6.0 ;", False),
            Passage("P2", "table_4", "table", f"( in millions ) the purchase obligations of 2005 is {a} ;", True),
            Passage("P3", "table_5", "table", f"( in millions ) the total obligations of 2005 is {b} ;", True),
        ),
        gold_program=f"divide({a}, {b})", gold_answer=a / b, strategy="overlap",
    )
    pct = round(100 * a / b, 1)
    resp = (f"Purchase obligations in 2005 were ${a} million [P2]. Total obligations in 2005 were "
            f"${b} million [P3]. The share is {a} / {b} * 100 = {pct}% [P2][P3].\n"
            f"Final answer: {pct}%")
    gen = Generation(ctx.context_id, ctx.item_id, 3, "h", "fake", "v1", {}, resp, (), (), -1.0,
                     -1.0, 10, 1.0, 13, "abc")
    return ctx, gen


def test_toy_pipeline(tmp_path):
    items = [make_item(k, "dev" if k < 4 else "eval") for k in range(8)]
    ctx_file = write_jsonl(tmp_path / "contexts.jsonl", (c.to_dict() for c, _ in items))
    gen_file = write_jsonl(tmp_path / "gens.jsonl", (g.to_dict() for _, g in items))
    processed, infl_dir = tmp_path / "processed", tmp_path / "influence"
    contexts = {c.context_id: c for c, _ in items}
    gens = [g for _, g in items]

    run(contexts, gen_file, processed)  # M2
    claims = load_claims(claims_path(processed, gen_file))
    supports = load_supports(support_path(processed, gen_file))
    assert len(claims) == 24 and all(s.status == "supported" for s in supports)

    run_influence(Fake(), contexts, gens, claims, supports,  # M3
                  influence_path(infl_dir, gen_file), "v1", "abc")

    inj = build_injections(contexts, gens, claims, supports, per_answer=2, seed=13)  # M5
    assert len(inj) == 16
    save_injections(processed / f"{gen_file.stem}.injections.jsonl", inj)
    out = infl_dir / f"{gen_file.stem}.injections.influence.jsonl"
    for i in inj:
        ctx = contexts[i.context_id]
        icl, isup = injected_claims(i, ctx)
        t = icl[i.target_index]
        if t.citations:
            r = compute_influence(Fake(), ctx, i.response, [t], isup, pids=list(t.citations),
                                  substitute=False, response_id=i.response_id)
            append_jsonl(out, r.to_dict())

    cfg = {
        "name": "toy", "seed": 13, "contexts": str(ctx_file), "generations": str(gen_file),
        "processed_dir": str(processed), "influence_dir": str(infl_dir),
        "model_config": "unused", "verify_config": str(REPO / "configs" / "verify.yaml"),
        "injection": {"per_answer": 2},
        "calibration": {"influence_thresholds": [0.0, 1.0, 5.0], "arithmetic_abs_factors": [1, 2]},
        "bootstrap": {"resamples": 50}, "output_dir": str(tmp_path / "run"),
    }
    cfg_path = tmp_path / "exp.yaml"
    cfg_path.write_text(yaml.safe_dump(cfg), encoding="utf-8")
    m = run_experiment(cfg_path)

    assert m["records"]["eval"] == 12 + 8  # 3 clean claims x 4 answers + 2 injections x 4
    assert m["answers"]["eval"]["loose_accuracy"] == 1.0
    det = m["detection"]
    assert det["C4"]["overall"]["recall"] >= det["C1"]["overall"]["recall"]
    assert det["C1"]["overall"]["fp"] == 0  # clean toy claims are all supported
    assert m["rq1"]["pairs"] == 16 and m["sparql"]["triples"] > 0
    assert m["sparql"].get("matches_python", True)
    run_dir = tmp_path / "run"
    for f in ("metrics.json", "calibration.json", "predictions.jsonl", "config.yaml"):
        assert (run_dir / f).exists()
    assert json.loads((run_dir / "calibration.json").read_text())["dev_records"] > 0

    written = write_report_assets(run_dir, tmp_path / "report")  # M6
    for key in ("detection", "recall_by_type", "rq1", "cost", "fig_recall", "fig_influence"):
        assert written[key].exists() and written[key].stat().st_size > 0
    assert "C4 hybrid" in (run_dir / "tables.md").read_text(encoding="utf-8")
