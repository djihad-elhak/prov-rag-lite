"""Leave-one-out influence for injected answers, restricted to the target claim's cited passages
(M5; GPU or CPU; resumable).
    python scripts/score_injections.py --config configs/experiments/cpu_pilot.yaml
"""
from __future__ import annotations

import argparse
import logging
import sys
from pathlib import Path

from provrag.context.pipeline import load_contexts
from provrag.generation.model import load_model
from provrag.influence.loo import compute_influence
from provrag.influence.pipeline import load_influence
from provrag.injection.pipeline import injected_claims, load_injections
from provrag.utils.config import load_generation_config, load_yaml
from provrag.utils.io import append_jsonl, git_commit


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--config", default="configs/experiments/cpu_pilot.yaml")
    args = ap.parse_args(argv)
    logging.basicConfig(level=logging.WARNING, format="%(levelname)s %(message)s", stream=sys.stdout)
    logging.getLogger("provrag").setLevel(logging.INFO)
    log = logging.getLogger("score_injections")
    log.setLevel(logging.INFO)

    cfg = load_yaml(args.config)
    stem = Path(cfg["generations"]).stem
    injections = load_injections(Path(cfg["processed_dir"]) / f"{stem}.injections.jsonl")
    out = Path(cfg["influence_dir"]) / f"{stem}.injections.influence.jsonl"
    done = {r.response_id for r in load_influence(out)}
    todo = [i for i in injections if i.response_id not in done]
    log.info("%d injections, %d to score", len(injections), len(todo))
    if not todo:
        return 0
    mcfg = load_generation_config(cfg["model_config"])
    contexts = {c.context_id: c for c in load_contexts(cfg["contexts"])}
    model = load_model(mcfg.model_name, mcfg.revision, mcfg.dtype, mcfg.device,
                       mcfg.chat_template_kwargs, mcfg.seed, mcfg.num_threads)
    commit = git_commit()
    for k, inj in enumerate(todo, start=1):
        ctx = contexts[inj.context_id]
        claims, supports = injected_claims(inj, ctx)
        target = claims[inj.target_index]
        pids = list(target.citations)
        if not pids:  # nothing cited: C2 flags it without scoring
            continue
        res = compute_influence(model, ctx, inj.response, [target], supports, mcfg.prompt_version,
                                pids=pids, substitute=False, response_id=inj.response_id,
                                git_commit=commit)
        append_jsonl(out, res.to_dict())
        log.info("[%d/%d] %s %s  %d passes  %.1fs", k, len(todo), inj.response_id, inj.error_type,
                 res.forward_passes, res.seconds)
    log.info("output: %s", out)
    return 0


if __name__ == "__main__":
    sys.exit(main())
