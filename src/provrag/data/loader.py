"""Load FinQA split files into typed examples and check the gold-fact index convention."""
from __future__ import annotations

import json
import logging
import re
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from provrag.schemas import FinQAExample

logger = logging.getLogger(__name__)

GOLD_KEY_RE = re.compile(r"^(text|table)_(-?\d+)$")


def example_from_dict(raw: dict[str, Any]) -> FinQAExample:
    """Build a FinQAExample from one raw JSON record (missing fields become empty)."""
    qa = raw.get("qa", {}) or {}
    return FinQAExample(
        id=raw.get("id", ""),
        filename=raw.get("filename", ""),
        pre_text=tuple(raw.get("pre_text", [])),
        post_text=tuple(raw.get("post_text", [])),
        table=tuple(tuple(str(cell) for cell in row) for row in raw.get("table", [])),
        question=qa.get("question", ""),
        answer=str(qa.get("answer", "")),
        program=qa.get("program", ""),
        gold_inds=dict(qa.get("gold_inds", {}) or {}),
        exe_ans=qa.get("exe_ans"),
    )


def load_split(path: str | Path) -> list[FinQAExample]:
    """Load a FinQA split file (e.g. dev.json), keeping the file order."""
    path = Path(path)
    with path.open(encoding="utf-8") as f:
        raw = json.load(f)
    examples = [example_from_dict(r) for r in raw]
    logger.info("loaded %d examples from %s", len(examples), path)
    return examples


def index_by_id(examples: list[FinQAExample]) -> dict[str, FinQAExample]:
    """Map id -> example; raises if an id occurs twice."""
    out: dict[str, FinQAExample] = {}
    for ex in examples:
        if ex.id in out:
            raise ValueError(f"duplicate id {ex.id}")
        out[ex.id] = ex
    return out


def parse_gold_key(key: str) -> tuple[str, int] | None:
    """'text_15' -> ('text', 15); 'table_2' -> ('table', 2); None if malformed."""
    match = GOLD_KEY_RE.match(key)
    if match is None:
        return None
    return match.group(1), int(match.group(2))


def _normalise(s: str) -> str:
    return " ".join(s.lower().split())


@dataclass
class TextIndexReport:
    """Result of checking that `text_N` equals the N-th sentence of pre_text + post_text."""

    checked: int = 0
    matched: int = 0
    mismatched: list[tuple[str, str]] = field(default_factory=list)  # (example id, key)
    invalid: list[tuple[str, str]] = field(default_factory=list)  # negative or out of range

    @property
    def match_rate(self) -> float:
        return self.matched / self.checked if self.checked else 0.0


def check_text_index(examples: list[FinQAExample]) -> TextIndexReport:
    """Test the hypothesis that `text_N` indexes pre_text and post_text as one flat list."""
    report = TextIndexReport()
    for ex in examples:
        sentences = ex.text_sentences
        for key, value in ex.gold_inds.items():
            parsed = parse_gold_key(key)
            if parsed is None or parsed[0] != "text":
                continue
            report.checked += 1
            idx = parsed[1]
            if idx < 0 or idx >= len(sentences):
                report.invalid.append((ex.id, key))
            elif _normalise(sentences[idx]) == _normalise(value):
                report.matched += 1
            else:
                report.mismatched.append((ex.id, key))
    return report
