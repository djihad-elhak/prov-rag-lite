from pathlib import Path

import pytest

from provrag.data.loader import load_split

REPO_ROOT = Path(__file__).resolve().parents[1]
FIXTURES = REPO_ROOT / "tests" / "fixtures"


@pytest.fixture
def repo_root() -> Path:
    return REPO_ROOT


@pytest.fixture
def toy_examples():
    return load_split(FIXTURES / "finqa_toy.json")


@pytest.fixture
def eligible_ids() -> set[str]:
    """Fixture ids eligible under the 1-2 op add/subtract/multiply/divide rule."""
    return {
        "TOY/2019/page_1.pdf-1",  # divide, both args in text
        "TOY/2018/page_2.pdf-1",  # subtract-divide, step reference
        "TOY/2019/page_3.pdf-1",  # 0.055 matches 5.5 % via x100
        "TOY/2019/page_8.pdf-1",  # 1200 matches "1,200"
        "TOY/2019/page_9.pdf-1",  # constant argument ignored
    }
