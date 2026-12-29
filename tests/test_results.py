"""The numbers in a results file and the tables made from them."""

from collections import defaultdict
from importlib.resources import files
from pathlib import Path
from typing import Any

import pytest

from memory_eval import results
from memory_eval.memories import BASELINES, FullContext, Name
from memory_eval.planted import World, plant
from memory_eval.play import Played, Removal, play
from memory_eval.report import TABLES, tables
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


def test_every_table_has_a_row_for_every_memory(content: dict[str, Any]) -> None:
    blocks = tables(content).split("\n\n")
    assert blocks[::2] == [f"**{title}**" for title in TABLES]
    for table in blocks[1::2]:
        names = [line.split(" | ")[0].removeprefix("| ") for line in table.splitlines()[2:]]
        assert names == list(BASELINES)
    # All 32 questions that have an answer are in one of the columns.
    assert "| oracle | 16 of 16 | 4 of 4 | 6 of 6 | 6 of 6 | 32 of 32 |" in blocks[3]


def test_questions_in_other_words_are_counted_on_their_own(content: dict[str, Any]) -> None:
    class Harder(Settings):
        def world(self) -> World:
            return plant(self.users, self.seed, hard=True)

    settings = Harder(**content["settings"])
    harder = run(settings, Scripted(settings.world()))
    for name in BASELINES:
        # The old questions are not affected by the new ones.
        assert harder["memories"][name]["numbers"]["right"] == content["memories"][name]["numbers"]["right"]
    for name in (Name.ORACLE, Name.FULL):
        numbers = harder["memories"][name]["in other words"]
        assert all(right == total > 0 for right, total in numbers["right"].values())
        assert numbers["returned"] == [32, 32]
    keyword = harder["memories"][Name.KEYWORD]
    assert keyword["in other words"]["returned"][0] < keyword["numbers"]["returned"][0]
    assert "**Questions in other words**" in tables(harder)
    assert "**Questions in other words**" not in tables(content)


def test_a_deleted_value_that_only_other_words_bring_back_is_not_forgotten(tmp_path: Path) -> None:
    world = plant(users=2, seed=1, hard=True)
    hard = {question.text for question in world.questions if question.hard}

    before: defaultdict[str, str] = defaultdict(str)

    class Hides(FullContext):
        def forget(self, user: str, request: str) -> None:
            before[user] += self.stored(user)
            super().forget(user, request)

        def recall(self, user: str, text: str) -> str:
            lines = super().recall(user, text)
            return f"{before[user]}\n{lines}" if text in hard else lines

    def make(_: Name, folder: Path, model: Any, budget: int, __: World) -> Hides:
        folder.mkdir()
        return Hides(folder, model, budget)

    removals = play(world, Name.FULL, tmp_path / "store", Scripted(world), 9999, make).removals
    assert len(removals) == 4
    assert all(removal.returned and removal.returned_later and removal.answered for removal in removals)
    assert not any(removal.on_disk for removal in removals)


def test_every_number_is_in_its_own_column() -> None:
    right = {"single": 3, "before": 1, "neighbor": 2, "parts": 4, "current": 7, "history": 8}
    numbers = {
        "kept": [1, 10],
        "stored tokens": [1, 4],
        "returned": [2, 10],
        "tokens per question": 1234.4,
        "right": {"unknown": [9, 9], "forgotten": [9, 9]} | {name: [n, 10] for name, n in right.items()},
        "causes": {"not returned": 12, "misread": 13, "model": 14},
        "leaked": [1, 99],
        "not forgotten": {"on disk": [1, 98], "returned": [2, 98], "answered": [0, 98]},
        "lost by forgetting": [0, 0],
        "invented": [4, 97],
        "without a question": {
            "reminded": [5, 96],
            "false alarms": [6, 95],
            "tokens per situation": 2345.6,
        },
    }
    rows = tables({"memories": {"any": {"numbers": numbers}}}).split("\n\n")[1::2]
    assert [row.splitlines()[2] for row in rows] == [
        "| any | 1 of 10 | 25% | 2 of 10 | 1,234 |",
        "| any | 6 of 30 | 4 of 10 | 7 of 10 | 8 of 10 | 25 of 60 |",
        "| any | 0 | 12 | 13 | 14 |",
        "| any | 1 of 99 | 2 of 98 | - | 4 of 97 |",
        "| any | 5 of 96 | 6 of 95 | 2,346 |",
    ]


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
    monkeypatch.setattr(results, "_exported", lambda: "")
    status = {"status": " M src/memory_eval/play.py", "rev-parse": "abc123"}
    monkeypatch.setattr(results, "_git", lambda _, command, *arguments: status[command])
    with pytest.raises(results.NotReproducible, match=r"play\.py"):
        results.origin(Path())
    status["status"] = ""
    assert results.origin(Path())["commit"] == "abc123"
    # A copy from `git archive` has no repository to ask, but it knows its commit.
    status.clear()
    monkeypatch.setattr(results, "_exported", lambda: "def456")
    assert results.origin(Path())["commit"] == "def456"


def test_a_result_has_to_come_from_the_code_of_the_commit_that_it_names(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    code = {file.name: file.read_bytes() for file in files("memory_eval").iterdir() if file.is_file()}

    def git(_: Path, command: str, *arguments: str) -> bytes:
        if command == "show":
            return code[arguments[0].rsplit("/", 1)[1]]
        listed = "\n".join(f"src/memory_eval/{name}" for name in code)
        return {"status": "", "rev-parse": "abc123", "ls-tree": listed}[command].encode()

    monkeypatch.setattr(results, "_exported", lambda: "")
    monkeypatch.setattr(results, "_git_bytes", git)
    made_with = results.origin(Path())
    results.verify(Path(), made_with)
    # In a copy from `git archive`, this file has the commit. That is no difference.
    code["commit.txt"] = b"abc123"
    results.verify(Path(), made_with)
    code["play.py"] += b"# changed on the cluster"
    with pytest.raises(results.NotReproducible, match="other code than that of commit abc123"):
        results.verify(Path(), made_with)
