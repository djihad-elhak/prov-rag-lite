"""The frozen subset file is consistent with the config and, if FinQA is present, rebuildable."""
import pytest

from provrag.data.loader import load_split
from provrag.data.subset import build_subset, compare_subsets, load_subset
from provrag.utils.config import load_subset_config


@pytest.fixture
def cfg(repo_root):
    return load_subset_config(repo_root / "configs" / "data.yaml")


def test_frozen_file_matches_config(repo_root, cfg):
    s = load_subset(repo_root / cfg.subset_path)
    assert s.name == cfg.name
    assert s.seed == cfg.seed
    assert s.finqa_commit == cfg.finqa_commit
    assert s.selection_rule == cfg.selection_rule
    assert s.development.n == cfg.n_development
    assert s.evaluation.n == cfg.n_evaluation
    assert not set(s.development.ids) & set(s.evaluation.ids)
    assert len(set(s.development.ids)) == s.development.n
    assert len(set(s.evaluation.ids)) == s.evaluation.n


def test_rebuild_matches_frozen_file(repo_root, cfg):
    finqa = repo_root / cfg.finqa_dir
    dev_path, ev_path = finqa / cfg.development_file, finqa / cfg.evaluation_file
    if not (dev_path.exists() and ev_path.exists()):
        pytest.skip(f"FinQA files not found in {finqa}")
    rebuilt = build_subset(load_split(dev_path), load_split(ev_path), cfg)
    assert compare_subsets(load_subset(repo_root / cfg.subset_path), rebuilt) == []
