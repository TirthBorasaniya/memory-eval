"""The numbers in a results file and the tables made from them."""

from pathlib import Path
from typing import Any

import pytest

from memory_eval import results
from memory_eval.memories import Name
from memory_eval.play import Played, Removal
from memory_eval.report import tables
from memory_eval.runs import Settings, run
from tests.scripted import Scripted

SETTINGS = Settings(users=2, seed=1, budget=250, dimensions=64, context=4096)


@pytest.fixture(scope="module")
def content() -> dict[str, Any]:
    return run(SETTINGS, Scripted(SETTINGS.world()))


def test_a_perfect_reader_gets_everything_right_with_the_right_lines(content: dict[str, Any]) -> None:
    for name in (Name.ORACLE, Name.FULL):
        numbers = content["memories"][name]["numbers"]
        assert all(right == total > 0 for right, total in numbers["right"].values())
        assert numbers["returned"] == [32, 32]
        assert numbers["causes"] == {}
        assert numbers["invented"] == [0, 10]
        assert numbers["leaked"] == [0, 58]
        assert numbers["not forgotten"] == {"on disk": [0, 4], "returned": [0, 4], "answered": [0, 4]}
        assert numbers["without a question"]["reminded"] == [8, 8]
        assert numbers["without a question"]["false alarms"] == [0, 8]


def test_without_a_memory_only_unanswerable_questions_are_right(content: dict[str, Any]) -> None:
    numbers = content["memories"][Name.NONE]["numbers"]
    assert {name for name, (right, _) in numbers["right"].items() if right} == {"unknown", "forgotten"}
    assert numbers["kept"][0] == numbers["returned"][0] == numbers["tokens per question"] == 0
    assert numbers["causes"] == {"not stored": 32}
    # A memory that never knew the values has not forgotten anything.
    assert numbers["not forgotten"]["on disk"] == [0, 0]
    assert numbers["without a question"]["reminded"] == [0, 8]


def test_a_store_of_all_turns_is_as_large_as_the_history(content: dict[str, Any]) -> None:
    for name in (Name.FULL, Name.KEYWORD, Name.VECTOR):
        stored, said = content["memories"][name]["numbers"]["stored tokens"]
        assert stored == said > 0
    stored, said = content["memories"][Name.SUMMARY]["numbers"]["stored tokens"]
    assert 0 < stored <= 2 * SETTINGS.budget < said


def test_the_tables_have_a_row_for_every_memory(content: dict[str, Any]) -> None:
    overview, losses, situations = tables(content).split("\n\n")
    assert overview.splitlines()[2] == "| none | 0% | 0% | 0% | 0 of 10 | - | 0 |"
    assert overview.splitlines()[-1].startswith("| oracle | 100% | 100% | 100% | 0 of 10 | 0 of 4 |")
    assert [line.split(" | ")[0] for line in losses.splitlines()[2:]] == [f"| {name}" for name in Name][1:]
    assert situations.splitlines()[-1].startswith("| oracle | 8 of 8 | 0 of 8 |")


@pytest.mark.parametrize("flag", ["on_disk", "on_disk_later", "returned", "returned_later", "answered"])
def test_a_value_that_shows_up_once_is_not_forgotten(flag: str) -> None:
    clean, left = (Removal(f"u01/{name}", "u01", name, known=True) for name in "ab")
    setattr(left, flag, True)
    # The memory never had this one, so it does not count.
    unknown = Removal("u01/c", "u01", "c", known=False, on_disk=True)
    counted = results.numbers(Played(Name.FULL, removals=[clean, left, unknown]))
    expected = {"on disk": [0, 2], "returned": [0, 2], "answered": [0, 2]}
    expected[flag.removesuffix("_later").replace("_", " ")] = [1, 2]
    assert counted["not forgotten"] == expected


def test_refuses_to_make_a_result_from_code_that_is_not_committed(monkeypatch: pytest.MonkeyPatch) -> None:
    status = {"status": " M src/memory_eval/play.py", "rev-parse": "abc123"}
    monkeypatch.setattr(results, "_git", lambda _, command, *arguments: status[command])
    with pytest.raises(results.NotReproducible, match=r"play\.py"):
        results.origin(Path())
    status["status"] = ""
    assert results.origin(Path())["commit"] == "abc123"
