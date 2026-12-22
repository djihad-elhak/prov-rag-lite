import dataclasses
import random

import pytest

from provrag.data.program import program_signature
from provrag.data.subset import (
    build_subset,
    compare_subsets,
    draw_stratified,
    is_eligible,
    load_subset,
    save_subset,
)
from provrag.schemas import SubsetConfig

OPS = frozenset({"add", "subtract", "multiply", "divide"})


def make_cfg(**overrides) -> SubsetConfig:
    base = {
        "name": "toy_v1",
        "seed": 13,
        "finqa_dir": "unused",
        "finqa_commit": "abc",
        "development_file": "dev.json",
        "evaluation_file": "test.json",
        "subset_path": "unused",
        "n_development": 2,
        "n_evaluation": 3,
        "allowed_ops": OPS,
        "min_ops": 1,
        "max_ops": 2,
        "selection_rule": "toy rule",
    }
    base.update(overrides)
    return SubsetConfig(**base)


def renamed(examples, suffix):
    return [dataclasses.replace(e, id=e.id + suffix) for e in examples]


def test_eligibility_matches_expectations(toy_examples, eligible_ids):
    got = {e.id for e in toy_examples if is_eligible(e, OPS)}
    assert got == eligible_ids


@pytest.mark.parametrize(
    "ex_id, reason",
    [
        ("TOY/2019/page_4.pdf-1", "three operations"),
        ("TOY/2019/page_5.pdf-1", "table operator"),
        ("TOY/2019/page_6.pdf-1", "argument 80 not in gold facts"),
        ("TOY/2019/page_7.pdf-1", "negative text key"),
    ],
)
def test_ineligible_cases(toy_examples, ex_id, reason):
    ex = next(e for e in toy_examples if e.id == ex_id)
    assert not is_eligible(ex, OPS), reason


def test_max_ops_is_respected(toy_examples):
    ex = next(e for e in toy_examples if e.id == "TOY/2018/page_2.pdf-1")
    assert not is_eligible(ex, OPS, max_ops=1)


def test_draw_is_deterministic_and_eligible(toy_examples, eligible_ids):
    a = draw_stratified(list(toy_examples), 3, random.Random(13), OPS)
    b = draw_stratified(list(toy_examples), 3, random.Random(13), OPS)
    assert [e.id for e in a] == [e.id for e in b]
    assert len(a) == 3
    assert {e.id for e in a} <= eligible_ids
    assert len({e.id for e in a}) == 3


def test_draw_keeps_every_signature_when_n_allows(toy_examples):
    # 5 eligible items, 4 signatures: quotas add 1, divide 2, multiply 1, subtract-divide 1
    out = draw_stratified(list(toy_examples), 5, random.Random(0), OPS)
    assert len(out) == 5
    assert {program_signature(e.program) for e in out} == {
        "add", "divide", "multiply", "subtract-divide"
    }


def test_draw_empty_pool():
    assert draw_stratified([], 5, random.Random(0), OPS) == []


def test_build_subset_deterministic_and_disjoint(toy_examples):
    dev, ev = renamed(toy_examples, "-d"), renamed(toy_examples, "-e")
    cfg = make_cfg()
    s1 = build_subset(dev, ev, cfg)
    s2 = build_subset(renamed(toy_examples, "-d"), renamed(toy_examples, "-e"), cfg)
    assert compare_subsets(s1, s2) == []
    assert s1.development.n == 2 and s1.evaluation.n == 3
    assert not set(s1.development.ids) & set(s1.evaluation.ids)
    assert all(it.split == "dev" for it in s1.development.items)
    assert all(it.split == "eval" for it in s1.evaluation.items)
    assert s1.development.source == "FinQA dev.json"


def test_build_subset_rejects_overlap(toy_examples):
    with pytest.raises(ValueError):
        build_subset(list(toy_examples), list(toy_examples), make_cfg(n_development=5, n_evaluation=5))


def test_save_load_roundtrip_and_no_overwrite(toy_examples, tmp_path):
    s = build_subset(renamed(toy_examples, "-d"), renamed(toy_examples, "-e"), make_cfg())
    path = save_subset(s, tmp_path / "sub.json")
    assert compare_subsets(s, load_subset(path)) == []
    with pytest.raises(FileExistsError):
        save_subset(s, path)
    save_subset(s, path, overwrite=True)


def test_compare_reports_differences(toy_examples):
    dev, ev = renamed(toy_examples, "-d"), renamed(toy_examples, "-e")
    s1 = build_subset(dev, ev, make_cfg())
    s2 = build_subset(dev, ev, make_cfg(seed=99, n_evaluation=2))
    diffs = compare_subsets(s1, s2)
    assert any(d.startswith("seed") for d in diffs)
    assert any(d.startswith("evaluation.n") for d in diffs)
