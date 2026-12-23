"""Leave-one-out and substitution influence for generated answers (M3; GPU or CPU).
Resumable. Needs the claims/support files from scripts/extract_support.py.
    python scripts/score_influence.py --config configs/influence_cpu.yaml
"""
from __future__ import annotations

import argparse
import logging
import sys

from provrag.context.pipeline import load_contexts
from provrag.generation.model import load_model
from provrag.influence.pipeline import influence_path, run_influence
from provrag.injection.pipeline import correct_answers
from provrag.schemas import Generation
from provrag.support.pipeline import claims_path, load_claims, load_supports, support_path
from provrag.utils.config import load_generation_config, load_yaml
from provrag.utils.io import git_commit, read_jsonl


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--config", default="configs/influence_cpu.yaml")
    args = ap.parse_args(argv)
    logging.basicConfig(level=logging.WARNING, format="%(levelname)s %(message)s", stream=sys.stdout)
    logging.getLogger("provrag").setLevel(logging.INFO)
    log = logging.getLogger("score_influence")
    log.setLevel(logging.INFO)

    cfg = load_yaml(args.config)
    mcfg = load_generation_config(cfg["model_config"])
    gens = [Generation.from_dict(d) for d in read_jsonl(cfg["generations"])]
    claims = load_claims(claims_path(cfg["processed_dir"], cfg["generations"]))
    supports = load_supports(support_path(cfg["processed_dir"], cfg["generations"]))
    contexts = {c.context_id: c for c in load_contexts(cfg["contexts"])}
    if cfg.get("dev_correct_only", False):
        # dev answers feed only calibration, which uses correct answers (ADR 0003)
        keep = {g.context_id for g in correct_answers(contexts, gens)}
        gens = [g for g in gens if contexts[g.context_id].split != "dev" or g.context_id in keep]
    commit = git_commit()
    log.info("model %s, %d answers, commit %s", mcfg.model_name, len(gens), commit)
    model = load_model(mcfg.model_name, mcfg.revision, mcfg.dtype, mcfg.device,
                       mcfg.chat_template_kwargs, mcfg.seed, mcfg.num_threads)
    out = influence_path(cfg["output_dir"], cfg["generations"])
    run_influence(model, contexts, gens, claims, supports, out, mcfg.prompt_version, commit,
                  substitute=bool(cfg.get("substitution", True)))
    log.info("output: %s", out)
    return 0


if __name__ == "__main__":
    sys.exit(main())
