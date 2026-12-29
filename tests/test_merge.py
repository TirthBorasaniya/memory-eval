"""Puts parts of a run together, and refuses everything that does not fit exactly."""

import ast
import json
import tarfile
from collections.abc import Sequence
from inspect import getsource
from pathlib import Path
from typing import Any

import pytest

from memory_eval import merge as script
from memory_eval.merge import main, merge

MADE_WITH: dict[str, Any] = {
    "commit": "0" * 40,
    "started_at": "now",
    "machine": "one",
    "models": {"gpu": "H200", "driver": "570"},
}
UNITS = ["a", "b", "c", "d"]


def write(folder: Path, part: str, mine: str, done: Sequence[str], cut: str = "", **more: Any) -> Path:
    """Write what a job leaves: the header, finished units, one that failed, and maybe an unfinished line."""
    header = {"made_with": MADE_WITH, "plan": {}, "part": part, "units": UNITS, "mine": list(mine)} | more
    lines = [header, *({"unit": unit, "runs": {}} for unit in done), {"unit": mine[0], "failed": "why"}]
    path = folder / f"campaign-full-{part.replace('/', 'of')}.jsonl"
    path.write_text("".join(f"{json.dumps(line)}\n" for line in lines) + cut)
    return path


def test_parts_that_fit_become_one_run(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    other = MADE_WITH | {"machine": "two", "started_at": "later", "models": {"gpu": "H200", "driver": "580"}}
    first = write(tmp_path, "1/2", "ac", ["c", "a"], cut='{"unit": "a", "ru')
    second = write(tmp_path, "2/2", "bd", ["b", "d"], made_with=other)
    (tmp_path / "memory-eval-7.log").write_text("what a job said")
    assert main([str(first), str(second)]) == 0
    assert "All 4 units are there, once each. Download " in capsys.readouterr().out

    with tarfile.open(tmp_path / "results-full.tar.gz") as packed:
        assert packed.getnames() == ["results-full.jsonl", "memory-eval-7.log"]
    # What was merged can be read like a part, and stays the same.
    header, lines = merge([tmp_path / "results-full.jsonl"])
    assert (header, lines) == merge([second, first][::-1])
    assert [json.loads(line)["unit"] for line in lines] == UNITS
    assert header["made_with"] == {
        "commit": "0" * 40,
        "models": {"gpu": "H200"},
        "parts": [
            {"part": "1/2", "started_at": "now", "machine": "one", "driver": "570"},
            {"part": "2/2", "started_at": "later", "machine": "two", "driver": "580"},
        ],
    }


def test_says_what_does_not_fit(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    first = write(tmp_path, "1/3", "a", ["a"])
    second = write(tmp_path, "2/3", "bc", ["b"])
    for name in ("again", "other", "gpu", "plan", "strange"):
        (tmp_path / name).mkdir()
    third = write(tmp_path, "3/3", "d", [])
    a100 = MADE_WITH | {"models": {"gpu": "A100", "driver": "570"}}
    different = "belong to different runs"
    for outputs, problem in (
        (
            [first, second, third],
            "part 2/3 has 1 units left, such as c, part 3/3 has 1 units left, such as d",
        ),
        ([first, second], "part 3/3 is not there, part 2/3 has 1 units left, such as c"),
        ([first, first], "a is there more than once"),
        ([first, write(tmp_path / "again", "2/2", "bcd", ["b", "a"])], "a is there more than once"),
        ([first, write(tmp_path / "other", "2/2", "bcd", ["b", "c", "d"])], "part 1/2 is not there"),
        ([first, write(tmp_path / "gpu", "2/3", "bc", ["b", "c"], made_with=a100)], different),
        ([first, write(tmp_path / "plan", "2/3", "bc", ["b", "c"], plan={"seed": 1})], different),
        (
            [write(tmp_path / "strange", "1/1", "abcd", [*UNITS, "e"])],
            "5 units were found, but the plan has 4",
        ),
    ):
        assert main([str(output) for output in outputs]) == 1
        assert problem in capsys.readouterr().err
    assert not list(tmp_path.glob("results-*"))


def test_needs_no_new_python_and_nothing_else() -> None:
    tree = ast.parse(getsource(script), feature_version=(3, 8))
    imported = {
        name.split(".")[0]
        for node in ast.walk(tree)
        for name in (
            [alias.name for alias in node.names]
            if isinstance(node, ast.Import)
            else [node.module or ""]
            if isinstance(node, ast.ImportFrom)
            else []
        )
    }
    assert imported == {"__future__", "collections", "json", "pathlib", "re", "sys", "tarfile", "typing"}
