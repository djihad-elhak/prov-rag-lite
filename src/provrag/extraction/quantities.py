"""Rule-based quantity tuples and calculations from claim text.

Rules (deliberately simple and inspectable; accuracy is measured on a hand-checked sample):
- A number is a quantity unless it looks like a year (integer 1990-2035 with no $, %, scale or
  thousands separator); years go to `period`.
- unit: "$" -> USD, "%"/"percent" -> %, else None. scale: thousand/million/billion after the number.
- A calculation is '<expression with + - * / x ÷> = <number>'; its numbers are operands (or
  constants: 100, 1000, 1000000, i.e. unit conversions), the number after '=' is the result;
  every other number is a stated value. Day numbers after a month name are skipped.
- metric: the noun phrase before the number in the same clause, without leading function words
  and trailing verbs/prepositions. entity: the report's company ticker (FinQA reports are
  single-company). period: the years mentioned in the claim.
"""
from __future__ import annotations

import ast
import operator
import re

from provrag.schemas import Calculation, Quantity

NUM_RE = re.compile(
    r"(?<![A-Za-z\d.,])"
    r"(?P<paren>\()?(?P<neg>-(?=\$?\d))?(?P<cur>\$)?\s?(?P<neg2>-(?=\d))?"
    r"(?P<num>\d{1,3}(?:,\d{3})+(?:\.\d+)?|\d+(?:\.\d+)?)(?![\d])"
    r"(?P<close>\))?\s?(?P<pct>%|percent\b)?"
    r"(?:\s?(?P<scale>thousand|million|billion|mn|bn)\b)?",
    re.IGNORECASE,
)
SCALES = {"thousand": 1e3, "million": 1e6, "mn": 1e6, "billion": 1e9, "bn": 1e9}
# Operands that are unit conversions rather than report figures (FinQA's const_100 etc.).
CONSTANTS = {100.0, 1000.0, 1000000.0}
MONTH_BEFORE_RE = re.compile(
    r"(?:january|february|march|april|may|june|july|august|september|october|november|december)"
    r"\s*$",
    re.IGNORECASE,
)
YEAR_MIN, YEAR_MAX = 1990, 2035

EXPR_CHARS = set("0123456789.,$()+-*/×÷% \t")
OPERATOR_RE = re.compile(r"\d[\s)%]*[+\-*/×÷][\s($]*-?\d")
RESULT_RE = re.compile(r"\s*\$?\s*(?P<neg>-)?\s*\$?\s*(?P<num>\d[\d,]*(?:\.\d+)?)\s*(?P<pct>%)?")

CLAUSE_BREAK_RE = re.compile(
    r"[,;:]|\b(?:and|while|whereas|but|compared with|compared to|versus|vs)\b", re.IGNORECASE
)
LEADING_WORDS = {
    "the", "a", "an", "while", "and", "whereas", "but", "which", "that", "we", "our", "its",
    "their", "so", "thus", "therefore", "then", "also", "this", "these", "in", "at", "as", "of",
    "had", "has", "have", "was", "were", "is", "are", "be", "been", "there", "out", "reported",
    "recorded", "it", "they", "company", "company's", "to",
}
TRAILING_WORDS = {
    "is", "was", "were", "are", "be", "been", "being", "totaling", "totalling", "totaled",
    "totalled", "of", "at", "to", "from", "by", "approximately", "about", "around",
    "roughly", "nearly", "almost", "amounted", "amounts", "amount", "reached", "equals", "equal",
    "equaled", "stood", "increased", "decreased", "rose", "fell", "grew", "declined", "in", "for",
    "had", "has", "have", "with", "outstanding", "recorded", "reported", "an", "a",
    "the", "on", "as", "than", "and", "or", "up", "down", "over", "under", "only", "just",
    "will", "would", "gives", "give", "giving", "yields", "is:", "are:", "calculated",
}


def _value(m: re.Match[str]) -> float:
    v = float(m.group("num").replace(",", ""))
    negative = bool(m.group("neg") or m.group("neg2")) or bool(m.group("paren") and m.group("close"))
    return -v if negative else v


def is_year(m: re.Match[str]) -> bool:
    raw = m.group("num")
    return (
        raw.isdigit()
        and YEAR_MIN <= int(raw) <= YEAR_MAX
        and not (m.group("cur") or m.group("pct") or m.group("scale"))
    )


def years_in(text: str) -> list[int]:
    return sorted({int(m.group("num")) for m in NUM_RE.finditer(text) if is_year(m)})


def period_of(text: str) -> str | None:
    ys = years_in(text)
    return ",".join(str(y) for y in ys) if ys else None


_OPS = {ast.Add: operator.add, ast.Sub: operator.sub, ast.Mult: operator.mul, ast.Div: operator.truediv}


def safe_eval(expr: str) -> float | None:
    """Evaluate + - * / and parentheses on numbers only; None if anything else is present."""
    try:
        tree = ast.parse(expr, mode="eval")
    except SyntaxError:
        return None

    def ev(node: ast.AST) -> float:
        if isinstance(node, ast.Expression):
            return ev(node.body)
        if isinstance(node, ast.Constant) and isinstance(node.value, (int, float)):
            return float(node.value)
        if isinstance(node, ast.BinOp) and type(node.op) in _OPS:
            return _OPS[type(node.op)](ev(node.left), ev(node.right))
        if isinstance(node, ast.UnaryOp) and isinstance(node.op, (ast.USub, ast.UAdd)):
            v = ev(node.operand)
            return -v if isinstance(node.op, ast.USub) else v
        raise ValueError("unsupported expression")

    try:
        return ev(tree)
    except (ValueError, ZeroDivisionError, OverflowError):
        return None


def normalise_expression(expr: str) -> str:
    s = expr.replace("$", "").replace("%", "").replace("×", "*").replace("÷", "/")
    s = re.sub(r"(?<=\d),(?=\d{3}(?!\d))", "", s)  # thousands separators
    s = s.replace(",", " ")
    return " ".join(s.split())


def find_calculations(text: str) -> list[tuple[int, int, int, int, Calculation]]:
    """(expr_start, expr_end, result_start, result_end, Calculation) spans relative to text."""
    out = []
    for eq in re.finditer(r"=", text):
        i = eq.start()
        j = i
        while j > 0 and text[j - 1] in EXPR_CHARS:
            j -= 1
        while j < i and not (text[j].isdigit() or text[j] in "($-"):
            j += 1
        left = text[j:i]
        if not OPERATOR_RE.search(left):
            continue
        # balance parentheses: drop unmatched leading '(' or trailing ')'
        norm = normalise_expression(left)
        while norm.count("(") > norm.count(")") and norm.startswith("("):
            norm = norm[1:].strip()
        while norm.count(")") > norm.count("(") and norm.endswith(")"):
            norm = norm[:-1].strip()
        computed = safe_eval(norm)
        r = RESULT_RE.match(text, eq.end())
        if computed is None or r is None:
            continue
        result = float(r.group("num").replace(",", "")) * (-1 if r.group("neg") else 1)
        calc = Calculation(
            expression=norm.replace(" ", ""),
            computed=computed,
            result_raw=r.group("num"),
            result=result,
            result_is_percent=bool(r.group("pct")),
        )
        out.append((j, i, r.start("num"), r.end("num"), calc))
    return out


def metric_before(text: str, pos: int) -> str | None:
    """Noun phrase before position `pos` in the same clause, lower-cased; None if empty."""
    left = text[:pos]
    breaks = [m.end() for m in CLAUSE_BREAK_RE.finditer(left)]
    nums = [m.end() for m in NUM_RE.finditer(left) if not is_year(m)]  # years stay in the phrase
    start = max(breaks + nums + [0])
    words = re.findall(r"[a-z][a-z\-&']*", left[start:].lower())
    while words and words[0] in LEADING_WORDS:
        words.pop(0)
    while words and words[-1] in TRAILING_WORDS:
        words.pop()
    if not words:
        return None
    return " ".join(words[-8:])


def extract_quantities(
    text: str, offset: int = 0, entity: str | None = None
) -> tuple[tuple[Quantity, ...], tuple[Calculation, ...]]:
    """Quantities (spans shifted by `offset` into the response) and calculations of a claim."""
    calcs = find_calculations(text)
    period = period_of(text)
    quantities = []
    for m in NUM_RE.finditer(text):
        if is_year(m) or MONTH_BEFORE_RE.search(text[: m.start()]):
            continue  # years are periods; '31' in 'December 31' is a date part
        s, e = m.start("num"), m.end("num")
        role = "stated"
        for xs, xe, rs, re_, _ in calcs:
            if rs <= s < re_:
                role = "result"
                break
            if xs <= s < xe:
                role = "constant" if abs(_value(m)) in CONSTANTS else "operand"
                break
        metric = None
        if role == "stated":
            metric = metric_before(text, m.start())
        elif role == "result":
            xs = next(c[0] for c in calcs if c[2] <= s < c[3])
            metric = metric_before(text, xs)
        scale_word = (m.group("scale") or "").lower()
        quantities.append(
            Quantity(
                value=_value(m),
                raw=m.group("num"),
                unit="USD" if m.group("cur") else ("%" if m.group("pct") else None),
                scale=SCALES.get(scale_word, 1.0),
                metric=metric,
                entity=entity,
                period=period,
                role=role,
                char_start=offset + s,
                char_end=offset + e,
            )
        )
    return tuple(quantities), tuple(c[4] for c in calcs)
