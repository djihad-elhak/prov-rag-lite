import pytest

from provrag.utils.config import load_subset_config, load_yaml


def test_data_config_loads(repo_root):
    cfg = load_subset_config(repo_root / "configs" / "data.yaml")
    assert cfg.name == "finqa_lite_v1"
    assert cfg.seed == 13
    assert cfg.n_development == 40 and cfg.n_evaluation == 200
    assert cfg.allowed_ops == frozenset({"add", "subtract", "multiply", "divide"})
    assert (cfg.min_ops, cfg.max_ops) == (1, 2)


def test_load_yaml_rejects_non_mapping(tmp_path):
    p = tmp_path / "bad.yaml"
    p.write_text("- a\n- b\n", encoding="utf-8")
    with pytest.raises(TypeError):
        load_yaml(p)
