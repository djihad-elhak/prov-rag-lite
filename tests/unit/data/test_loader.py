import pytest

from provrag.data.loader import (
    check_text_index,
    example_from_dict,
    index_by_id,
    parse_gold_key,
)
from provrag.data.stats import split_stats


def test_loads_fixture(toy_examples):
    assert len(toy_examples) == 9
    ex = toy_examples[0]
    assert ex.id == "TOY/2019/page_1.pdf-1"
    assert ex.program == "divide(100, 200)"
    assert ex.table[1] == ("revenue", "100")
    assert ex.text_sentences == (
        "revenue was 100 in 2019 .",
        "costs were 200 in 2019 .",
        "the company is based in ohio .",
    )


def test_missing_qa_fields_default_to_empty():
    ex = example_from_dict({"id": "x", "qa": {"question": "q?"}})
    assert ex.program == "" and ex.gold_inds == {} and ex.pre_text == ()


def test_index_by_id_rejects_duplicates(toy_examples):
    assert len(index_by_id(toy_examples)) == 9
    with pytest.raises(ValueError):
        index_by_id(toy_examples + toy_examples[:1])


def test_parse_gold_key():
    assert parse_gold_key("text_15") == ("text", 15)
    assert parse_gold_key("table_2") == ("table", 2)
    assert parse_gold_key("text_-1") == ("text", -1)
    assert parse_gold_key("row_2") is None


def test_text_index_flat_over_pre_and_post(toy_examples):
    rep = check_text_index(toy_examples)
    # 12 valid text keys (incl. text_1 pointing into post_text), one negative key
    assert rep.checked == 13
    assert rep.matched == 12
    assert rep.mismatched == []
    assert rep.invalid == [("TOY/2019/page_7.pdf-1", "text_-1")]


def test_text_index_detects_mismatch():
    ex = example_from_dict(
        {"id": "m", "pre_text": ["a ."], "post_text": ["b ."], "qa": {"gold_inds": {"text_1": "a ."}}}
    )
    rep = check_text_index([ex])
    assert rep.mismatched == [("m", "text_1")]


def test_split_stats(toy_examples):
    st = split_stats(toy_examples)
    assert st.n_examples == 9
    assert st.op_counts["divide"] == 6
    assert st.op_counts["table_max"] == 1
    assert st.program_lengths == {1: 7, 2: 1, 3: 1}
    assert st.gold_key_kinds == {"text": 13, "table": 2}
    assert st.negative_text_keys == [("TOY/2019/page_7.pdf-1", "text_-1")]
