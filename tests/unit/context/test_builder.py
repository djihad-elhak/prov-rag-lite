import pytest

from provrag.context.builder import (
    build_context,
    gold_passages,
    overlap_score,
    rank_distractors,
    source_passages,
    verbalise_row,
)
from provrag.data.loader import example_from_dict


@pytest.fixture
def report():
    """A made-up report with several sentences and a 4-row table (header + 3)."""
    return example_from_dict({
        "id": "TOY/2020/page_10.pdf-1",
        "pre_text": [
            "net revenue was $ 120 million in 2020 .",
            "net revenue was $ 100 million in 2019 .",
            "the company employs 900 people in 4 countries .",
            "( 1 )",
            "operating expenses grew to $ 80 million in 2020 .",
        ],
        "post_text": ["net revenue in 2018 was $ 90 million .", "see note 7 for details on leases ."],
        "table": [
            ["( in millions )", "2020", "2019"],
            ["net revenue", "$ 120", "$ 100"],
            ["operating expenses", "80", "70"],
            ["net income", "40", "30"],
        ],
        "qa": {
            "question": "what was the growth rate of net revenue from 2019 to 2020?",
            "program": "subtract(120, 100), divide(#0, 100)",
            "gold_inds": {"text_0": "net revenue was $ 120 million in 2020 .",
                          "text_1": "net revenue was $ 100 million in 2019 ."},
            "exe_ans": 0.2,
        },
    })


def test_verbalise_row_matches_finqa_template():
    table = (("( in millions )", "2020", "2019"), ("net revenue", "$ 120", "$ 100"))
    assert verbalise_row(table, 1) == (
        "( in millions ) the net revenue of 2020 is $ 120 ; the net revenue of 2019 is $ 100 ;"
    )


def test_verbalise_row_empty_header_cell_has_no_prefix():
    table = (("", "2020"), ("revenue", "5"))
    assert verbalise_row(table, 1) == "the revenue of 2020 is 5 ;"


def test_source_passages_keys(report):
    keys = [p.source_key for p in source_passages(report)]
    assert keys == [f"text_{i}" for i in range(7)] + [f"table_{i}" for i in range(4)]


def test_gold_passages_use_report_text(report):
    assert [p.source_key for p in gold_passages(report)] == ["text_0", "text_1"]


def test_bad_gold_key_raises(report):
    from dataclasses import replace
    bad = replace(report, gold_inds={"text_99": "x"})
    with pytest.raises(ValueError):
        gold_passages(bad)


def test_overlap_ignores_stopwords():
    assert overlap_score("what was the net revenue?", "the net revenue was 5") == 2


def test_distractors_exclude_gold_and_short(report):
    keys = [p.source_key for p in rank_distractors(report, seed=13)]
    assert "text_0" not in keys and "text_1" not in keys
    assert "text_3" not in keys  # "( 1 )" is shorter than min_tokens
    assert "table_0" not in keys  # header row is never a distractor
    # most shared question words: revenue row (net, revenue, 2020, 2019), net income row (3)
    assert keys[:2] == ["table_1", "table_3"]


def test_unknown_strategy_raises(report):
    with pytest.raises(ValueError):
        rank_distractors(report, seed=13, strategy="bm25")


def test_context_has_gold_and_n_passages(report):
    ctx = build_context(report, "dev", 6, seed=13)
    assert len(ctx.passages) == 6
    assert [p.pid for p in ctx.passages] == [f"P{i}" for i in range(1, 7)]
    assert sorted(p.source_key for p in ctx.passages if p.is_gold) == ["text_0", "text_1"]
    assert ctx.context_id == "TOY/2020/page_10.pdf-1#n6"
    assert ctx.gold_answer == 0.2


def test_context_is_deterministic(report):
    assert build_context(report, "dev", 6, 13) == build_context(report, "dev", 6, 13)


def test_seed_changes_order_or_choice(report):
    a = [p.source_key for p in build_context(report, "dev", 6, 13, strategy="random").passages]
    b = [p.source_key for p in build_context(report, "dev", 6, 14, strategy="random").passages]
    assert a != b


def test_n8_contains_n6(report):
    six = {p.source_key for p in build_context(report, "dev", 6, 13).passages}
    eight = {p.source_key for p in build_context(report, "dev", 8, 13).passages}
    assert six < eight


def test_short_report_gives_fewer_passages(report):
    ctx = build_context(report, "dev", 20, 13)
    assert len(ctx.passages) == 9  # 11 sources minus "( 1 )" and the header row


def test_header_row_allowed_when_gold(report):
    from dataclasses import replace
    ex = replace(report, gold_inds={"table_0": "x"})
    keys = {p.source_key for p in build_context(ex, "dev", 6, 13).passages}
    assert "table_0" in keys


def test_too_many_gold_facts_raises(report):
    with pytest.raises(ValueError):
        build_context(report, "dev", 1, 13)


def test_context_roundtrip(report):
    from provrag.schemas import Context
    ctx = build_context(report, "eval", 6, 13)
    assert Context.from_dict(ctx.to_dict()) == ctx
