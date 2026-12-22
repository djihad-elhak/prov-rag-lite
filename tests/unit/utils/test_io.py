from provrag.utils.io import append_jsonl, read_jsonl, stable_hash, stable_int, write_jsonl


def test_jsonl_roundtrip(tmp_path):
    p = write_jsonl(tmp_path / "a" / "x.jsonl", [{"a": 1}, {"b": "é"}])
    append_jsonl(p, {"c": 3})
    assert list(read_jsonl(p)) == [{"a": 1}, {"b": "é"}, {"c": 3}]


def test_stable_hash_ignores_key_order():
    assert stable_hash({"a": 1, "b": 2}) == stable_hash({"b": 2, "a": 1})
    assert stable_hash({"a": 1}) != stable_hash({"a": 2})


def test_stable_int_is_fixed():
    # must not change across processes or machines (contexts depend on it)
    assert stable_int(13, "x") == stable_int(13, "x")
    assert stable_int(13, "x") != stable_int(14, "x")
