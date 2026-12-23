"""Calibrate on development data, evaluate on evaluation data, write the run folder (M5-M6).

Calibration (dev only, CLAUDE.md rule 6): the verifier's arithmetic tolerance factor
(maximising C3 F1) and the influence threshold and Delta kind (maximising C2 F1).
"""
from __future__ import annotations

import json
import logging
import shutil
import statistics
import time
from dataclasses import asdict, replace
from pathlib import Path
from typing import Any

from provrag.context.pipeline import load_contexts
from provrag.evaluation.metrics import (
    CONFIGS,
    calibrate_threshold,
    cluster_bootstrap,
    evaluate,
    flags,
    prf,
)
from provrag.evaluation.records import build_records
from provrag.generation.review import review, summarise
from provrag.influence.pipeline import influence_path, load_influence
from provrag.injection.pipeline import load_injections
from provrag.provenance.graph import add_answer, new_graph, run_query
from provrag.schemas import ERROR_TYPES, ClaimRecord, Generation
from provrag.support.match import check_support
from provrag.support.pipeline import claims_path, load_claims, load_supports, support_path
from provrag.utils.config import load_yaml
from provrag.utils.io import git_commit, read_jsonl, write_jsonl
from provrag.verification.checker import verify_claim
from provrag.verification.pipeline import load_verify_config

logger = logging.getLogger(__name__)


def _ci(records: list[ClaimRecord], cfg: str, metric: str, t: float, kind: str, n: int, seed: int):
    def stat(rs: list[ClaimRecord]) -> float:
        return prf([r.label is not None for r in rs], [flags(r, t, kind)[cfg] for r in rs])[metric]

    return cluster_bootstrap(records, stat, key=lambda r: r.item_id, resamples=n, seed=seed)


def run_experiment(config_path: str | Path) -> dict[str, Any]:
    cfg = load_yaml(config_path)
    out = Path(cfg["output_dir"])
    out.mkdir(parents=True, exist_ok=True)
    shutil.copy(config_path, out / "config.yaml")
    seed = int(cfg["seed"])
    nboot = int(cfg["bootstrap"]["resamples"])
    stem = Path(cfg["generations"]).stem

    contexts = {c.context_id: c for c in load_contexts(cfg["contexts"])}
    gens = [Generation.from_dict(d) for d in read_jsonl(cfg["generations"])]
    claims = load_claims(claims_path(cfg["processed_dir"], cfg["generations"]))
    supports = load_supports(support_path(cfg["processed_dir"], cfg["generations"]))
    influences = load_influence(influence_path(cfg["influence_dir"], cfg["generations"]))
    inj_path = Path(cfg["processed_dir"]) / f"{stem}.injections.jsonl"
    injections = load_injections(inj_path) if inj_path.exists() else []
    inj_infl = load_influence(Path(cfg["influence_dir"]) / f"{stem}.injections.influence.jsonl")
    vbase = load_verify_config(cfg["verify_config"])
    args = (contexts, gens, claims, supports, influences, injections, inj_infl)

    # --- answers -------------------------------------------------------------------------
    answers = {}
    for split in ("dev", "eval"):
        rv = [review(contexts[g.context_id], g) for g in gens if contexts[g.context_id].split == split]
        answers[split] = summarise(rv)

    # --- calibration on dev ----------------------------------------------------------------
    cal = cfg["calibration"]
    best_k, best_f1, dev_records = None, -1.0, []
    for k in cal["arithmetic_abs_factors"]:
        recs = build_records("dev", *args, replace(vbase, arithmetic_abs_factor=float(k)))
        f1 = evaluate(recs, 0.0)["C3"]["overall"]["f1"] if recs else 0.0
        if f1 > best_f1 + 1e-12:
            best_k, best_f1, dev_records = float(k), f1, recs
    vcfg = replace(vbase, arithmetic_abs_factor=best_k)
    tau, kind, c2_f1 = calibrate_threshold(dev_records, [float(x) for x in cal["influence_thresholds"]])
    calibration = {
        "arithmetic_abs_factor": best_k, "dev_C3_f1": best_f1,
        "influence_threshold": tau, "delta_kind": kind, "dev_C2_f1": c2_f1,
        "dev_records": len(dev_records),
        "dev_corrupted": sum(r.label is not None for r in dev_records),
    }
    (out / "calibration.json").write_text(json.dumps(calibration, indent=1), encoding="utf-8")
    logger.info("calibration: %s", calibration)

    # --- evaluation ------------------------------------------------------------------------
    records = build_records("eval", *args, vcfg)
    res = evaluate(records, tau, kind)
    for c in CONFIGS:
        for metric in ("precision", "recall", "f1"):
            est, lo, hi = _ci(records, c, metric, tau, kind, nboot, seed)
            res[c]["overall"][f"{metric}_ci"] = [lo, hi]
    write_jsonl(out / "predictions.jsonl",
                ({**r.to_dict(), **flags(r, tau, kind)} for r in records))
    abstain = {
        "clean": statistics.fmean([r.verdict == "abstain" for r in records if r.label is None] or [0]),
        "corrupted": statistics.fmean([r.verdict == "abstain" for r in records if r.label] or [0]),
    }

    # --- RQ1: support vs influence on the model's own citations (eval answers) -----------
    sup = {s.claim_id: s for s in supports}
    infl = {r.response_id: r for r in influences}
    pairs = []
    for c in claims:
        ctx = contexts[c.context_id]
        r = infl.get(c.context_id)
        if ctx.split != "eval" or r is None or not c.citations or not c.checkable:
            continue
        links = {lk.pid: lk.supports for lk in sup[c.claim_id].links}
        for i in r.influences:
            if i.claim_id == c.claim_id and i.pid in c.citations:
                delta = i.delta_claim if kind == "claim" or i.delta_value is None else i.delta_value
                pairs.append({"item_id": c.item_id, "claim_id": c.claim_id, "pid": i.pid,
                              "supports": links.get(i.pid, False), "influential": delta >= tau,
                              "delta": delta, "gold": ctx.passage(i.pid).is_gold})

    def rate(cond):
        def stat(ps: list[dict]) -> float:
            return sum(cond(p) for p in ps) / len(ps) if ps else 0.0
        return stat

    rq1: dict[str, Any] = {"pairs": len(pairs)}
    for name, cond in {
        "disagreement": lambda p: p["supports"] != p["influential"],
        "support_without_influence": lambda p: p["supports"] and not p["influential"],
        "influence_without_support": lambda p: p["influential"] and not p["supports"],
        "both": lambda p: p["supports"] and p["influential"],
        "neither": lambda p: not p["supports"] and not p["influential"],
    }.items():
        est, lo, hi = cluster_bootstrap(pairs, rate(cond), key=lambda p: p["item_id"],
                                        resamples=nboot, seed=seed) if pairs else (0.0, 0.0, 0.0)
        rq1[name] = {"rate": est, "ci": [lo, hi], "count": sum(cond(p) for p in pairs)}
    subs = [s for r in influences if contexts[r.context_id].split == "eval" for s in r.substitutions]
    rq1["substitution"] = {
        "pairs": len(subs),
        "moves_rate": (sum(s.delta_value >= tau for s in subs) / len(subs)) if subs else None,
        "median_delta": statistics.median([s.delta_value for s in subs]) if subs else None,
    }
    # Split by whether the value already appears earlier in the answer (copied from the answer's
    # own text rather than read from the passage).
    resp = {x.context_id: x.response for x in gens}
    claim_map = {c.claim_id: c for c in claims}
    for name, rep in (("first_mention", False), ("repeated", True)):
        part = [s.delta_value for s in subs
                if (s.quantity_raw in resp[claim_map[s.claim_id].context_id][:claim_map[s.claim_id].char_start]) == rep]
        rq1["substitution"][name] = {
            "pairs": len(part),
            "moves_rate": (sum(d >= tau for d in part) / len(part)) if part else None,
            "median_delta": statistics.median(part) if part else None,
        }
    write_jsonl(out / "rq1_pairs.jsonl", pairs)

    # --- influence diagnostics: gold vs distractor, cited vs not (eval answers) ----------
    groups: dict[str, list[float]] = {}
    claim_by_id = {c.claim_id: c for c in claims}
    for r in influences:
        ctx = contexts[r.context_id]
        if ctx.split != "eval":
            continue
        for i in r.influences:
            c = claim_by_id.get(i.claim_id)
            if c is None or not c.checkable:
                continue
            g = f"{'gold' if ctx.passage(i.pid).is_gold else 'distractor'}/{'cited' if i.cited else 'uncited'}"
            groups.setdefault(g, []).append(i.delta_claim)
    diagnostics = {g: {"n": len(v), "mean": statistics.fmean(v), "median": statistics.median(v)}
                   for g, v in sorted(groups.items())}
    write_jsonl(out / "influence_deltas.jsonl",
                ({"group": g, "delta_claim": d} for g, v in sorted(groups.items()) for d in v))

    # --- cost (RQ3) ------------------------------------------------------------------------
    eval_infl = [r for r in influences if contexts[r.context_id].split == "eval"]
    loo_passes = [1 + len({i.pid for i in r.influences}) for r in eval_infl]
    loo_seconds = [r.seconds * lp / r.forward_passes for r, lp in zip(eval_infl, loo_passes)]
    sub_passes = [len(r.substitutions) for r in eval_infl]
    t0 = time.perf_counter()
    eval_claims = [c for c in claims if contexts[c.context_id].split == "eval"]
    for c in eval_claims:
        pm = {p.pid: p for p in contexts[c.context_id].passages}
        check_support(c, pm)
    t_support = time.perf_counter() - t0
    t0 = time.perf_counter()
    for c in eval_claims:
        verify_claim(c, {p.pid: p for p in contexts[c.context_id].passages}, vcfg)
    t_verify = time.perf_counter() - t0
    n_ans = max(1, len({c.context_id for c in eval_claims}))
    gen_seconds = [g.seconds for g in gens if contexts[g.context_id].split == "eval"]
    cost = {
        "answers": len(eval_infl),
        # median: wall-clock means are distorted by machine sleep during the CPU run
        "generation_seconds_per_answer": statistics.median(gen_seconds) if gen_seconds else None,
        "C1": {"forward_passes": 0, "seconds_per_answer": t_support / n_ans},
        "C3": {"forward_passes": 0, "seconds_per_answer": t_verify / n_ans},
        "C2": {"forward_passes": statistics.fmean(loo_passes) if loo_passes else None,
               "seconds_per_answer": statistics.median(loo_seconds) if loo_seconds else None},
        "substitution": {"forward_passes": statistics.fmean(sub_passes) if sub_passes else None},
    }
    cost["C4"] = {
        "forward_passes": cost["C2"]["forward_passes"],
        "seconds_per_answer": (cost["C2"]["seconds_per_answer"] or 0)
        + cost["C1"]["seconds_per_answer"] + cost["C3"]["seconds_per_answer"],
    }

    # --- PROV-O graph of eval answers + SPARQL cross-check --------------------------------
    g = new_graph()
    gens_by_ctx = {x.context_id: x for x in gens}
    for r in eval_infl:
        cl = [c for c in claims if c.context_id == r.context_id]
        pm = {p.pid: p for p in contexts[r.context_id].passages}
        verdicts = {c.claim_id: verify_claim(c, pm, vcfg) for c in cl}
        add_answer(g, contexts[r.context_id], gens_by_ctx[r.context_id], cl, sup, r, verdicts)
    graph_dir = Path(cfg["processed_dir"]) / "graphs"
    graph_dir.mkdir(parents=True, exist_ok=True)
    g.serialize(graph_dir / f"{stem}.eval.ttl", format="turtle")
    sparql = {
        "post_rationalisation": len(run_query(g, "post_rationalisation", threshold=tau)),
        "influence_without_support": len(run_query(g, "influence_without_support", threshold=tau)),
        "uncited_influence": len(run_query(g, "uncited_influence", threshold=tau)),
        "period_mismatch": len(run_query(g, "period_mismatch")),
        "no_cited_source": len(run_query(g, "no_cited_source")),
        "verdict_counts": {r["verdict"]: r["n"] for r in run_query(g, "verdict_counts")},
        "triples": len(g),
    }
    if kind == "claim":  # SPARQL thresholds the claim-token Delta, as in the Python count
        sparql["matches_python"] = (
            sparql["post_rationalisation"] == rq1["support_without_influence"]["count"]
            and sparql["influence_without_support"] == rq1["influence_without_support"]["count"]
        )

    metrics = {
        "run": cfg["name"], "git_commit": git_commit(), "model": gens[0].model if gens else None,
        "calibration": calibration, "answers": answers,
        "records": {"eval": len(records), "eval_clean": sum(r.label is None for r in records),
                    "eval_corrupted_by_type": {e: sum(r.label == e for r in records)
                                               for e in ERROR_TYPES}},
        "detection": res, "abstention": abstain, "rq1": rq1, "influence_by_group": diagnostics,
        "cost": cost, "sparql": sparql,
        "verify_config": asdict(vcfg),
    }
    (out / "metrics.json").write_text(json.dumps(metrics, indent=1), encoding="utf-8")
    logger.info("wrote %s", out / "metrics.json")
    return metrics
