import pytest

from provrag.data.program import (
    numbers_in_text,
    parse_number,
    program_args,
    program_ops,
    program_signature,
)


def test_ops_and_signature():
    prog = "subtract(500, 300), divide(#0, 300)"
    assert program_ops(prog) == ["subtract", "divide"]
    assert program_signature(prog) == "subtract-divide"


def test_table_ops_are_recognised():
    assert program_ops("table_max(revenue, none)") == ["table_max"]


def test_args_skip_step_refs_and_constants():
    assert program_args("divide(100, 100), divide(3.8, #0)") == ["100", "100", "3.8"]
    assert program_args("multiply(10, const_1000000)") == ["10"]


def test_parse_number():
    assert parse_number("5.5%") == pytest.approx(5.5)
    assert parse_number("-3") == -3.0
    assert parse_number("revenue") is None


def test_numbers_in_text():
    assert numbers_in_text("assets were 1,200 and -3.5 in 2019 .") == [1200.0, -3.5, 2019.0]
    assert numbers_in_text("no numbers here") == []
