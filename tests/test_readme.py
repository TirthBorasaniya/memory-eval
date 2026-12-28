"""The README shows the results that are in the repository, and not older ones."""

from pathlib import Path

import pytest

from memory_eval.cli import fill

ROOT = Path(__file__).parent.parent


def test_the_tables_are_those_of_the_results_files(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.chdir(ROOT)
    page = (ROOT / "README.md").read_text(encoding="utf-8")
    assert fill(page) == page, "run: memory-eval table --into README.md"
