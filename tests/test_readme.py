"""The pages show the results that are in the repository, and not older ones."""

from pathlib import Path

import pytest

from memory_eval.cli import BLOCKS, fill, markers

ROOT = Path(__file__).parent.parent
PAGES = {name: (ROOT / name).read_text(encoding="utf-8") for name in ("README.md", "RESULTS.md")}


@pytest.mark.parametrize("name", PAGES)
def test_the_tables_are_those_of_the_results_files(name: str, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.chdir(ROOT)
    assert fill(PAGES[name]) == PAGES[name], "run: memory-eval table --into README.md RESULTS.md"


def test_every_table_is_on_one_page() -> None:
    text = "".join(PAGES.values())
    for title in BLOCKS:
        assert [text.count(mark) for mark in markers(title)] == [1, 1], title
