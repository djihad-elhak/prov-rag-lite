"""Parsing helpers for FinQA programs and for numbers in text.

The regular expressions reproduce those used to freeze `finqa_lite_v1`; changing them
changes which items are eligible and therefore breaks reproducibility of that subset.
"""
from __future__ import annotations

import re

OP_RE = re.compile(r"([a-z_]+)\(")
CALL_RE = re.compile(r"([a-z_]+)\(([^)]*)\)")
NUMBER_RE = re.compile(r"-?\d[\d,]*\.?\d*")


def program_ops(program: str) -> list[str]:
    """Operator names in order, e.g. 'subtract(5, 3), divide(#0, 3)' -> ['subtract', 'divide']."""
    return OP_RE.findall(program)


def program_signature(program: str) -> str:
    """Operators joined by '-', e.g. 'subtract-divide'."""
    return "-".join(program_ops(program))


def program_args(program: str) -> list[str]:
    """Literal arguments, without step references (#k) and constants (const_*)."""
    out: list[str] = []
    for match in CALL_RE.finditer(program):
        for arg in match.group(2).split(","):
            arg = arg.strip()
            if arg and not arg.startswith("#") and not arg.startswith("const_"):
                out.append(arg)
    return out


def parse_number(arg: str) -> float | None:
    """Program argument as a float ('5.5%' -> 5.5); None if it is not numeric."""
    try:
        return float(arg.replace("%", ""))
    except ValueError:
        return None


def numbers_in_text(text: str) -> list[float]:
    """All numbers in a text, thousands separators removed ('1,200' -> 1200.0)."""
    return [float(x.replace(",", "")) for x in NUMBER_RE.findall(text)]
