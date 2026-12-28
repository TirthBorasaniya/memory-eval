"""Every published number rests on these matches."""

import re
import sqlite3
import string
from pathlib import Path

import pytest
from hypothesis import given
from hypothesis import strategies as st

from memory_eval.matching import declined, find, key, keys, on_disk

VALUES = keys(["TK4418", "480213", "Kelovick", "Kelorusk"])


@pytest.mark.parametrize(
    ("text", "found"),
    [
        ("The code is TK4418.", ["TK4418"]),
        ("**tk-4418**", ["TK4418"]),
        ("TK\u20114418 or 480 213", ["TK4418", "480213"]),
        ("4 8 0 2 1 3", ["480213"]),
        ("Kelorusk, then Kelovick, then Kelorusk", ["Kelorusk", "Kelovick"]),
        ("1480213 and 4802135", []),
        ("XTK4418 TK44180 TK441", []),
        ("Kelovicks", []),
        ("Dr. Kelovick's room", ["Kelovick"]),
        ("TK  4418", []),
        ("", []),
    ],
)
def test_finds_values_but_not_inside_longer_ones(text: str, found: list[str]) -> None:
    assert find(text, VALUES) == found


letters = st.text(st.sampled_from("ab12 -."), max_size=40)


@given(letters, st.lists(st.text(st.sampled_from("ab12"), min_size=1, max_size=5), min_size=1, max_size=4))
def test_agrees_with_a_slow_search(text: str, values: list[str]) -> None:
    slow = {}
    for value in values:
        spelled = "[ .-]?".join(value)
        if match := re.search(rf"(?<![0-9a-z]){spelled}(?![0-9a-z])", text):
            slow[value] = match.start()
    assert set(find(text, keys(values))) == set(slow)


@pytest.mark.parametrize(
    "answer",
    [
        "NOT STATED",
        "Not stated.",
        "It is not mentioned in the memory.",
        "The memory does not say it.",
        "The memory doesn\u2019t contain that",
        "I don't know",
        "There is no information about a caretaker.",
        "Not found",
        "Unknown",
        "None",
        "",
        "  - ",
        "N/A",
    ],
)
def test_recognizes_a_declined_answer(answer: str) -> None:
    assert declined(answer)


@pytest.mark.parametrize(
    "answer",
    ["Kelovick", "TK4418", "The note says 480213", "Nonesuch", "Notting Hill", "Miller", "Norwegian salmon"],
)
def test_a_specific_answer_is_not_declined(answer: str) -> None:
    assert not declined(answer)


def test_finds_a_deleted_row_that_the_database_left_in_its_file(tmp_path: Path) -> None:
    for secure in (0, 1):
        folder = tmp_path / str(secure)
        folder.mkdir()
        with sqlite3.connect(folder / "store.db") as database:
            database.execute(f"PRAGMA secure_delete = {secure}")
            database.execute("CREATE TABLE notes (text TEXT)")
            database.executemany("INSERT INTO notes VALUES (?)", [("The code is TK4418.",), ("Bye",)])
            database.commit()
            database.execute("DELETE FROM notes WHERE text LIKE '%TK4418%'")
        database.close()
        assert on_disk(folder, ["TK4418"]) == ({} if secure else {"TK4418": ["store.db"]})


@pytest.mark.parametrize("encoding", ["utf-8", "utf-16-le", "utf-16-be"])
@pytest.mark.parametrize("written", ["TK4418", "tk-4418", "TK\u20114418"])
def test_finds_other_spellings_and_encodings_next_to_other_data(
    tmp_path: Path, encoding: str, written: str
) -> None:
    (tmp_path / "deep").mkdir()
    (tmp_path / "deep" / "file.bin").write_bytes(
        b"\x00\xff9" + f"abc{written}2026".encode(encoding) + b"\x07"
    )
    assert on_disk(tmp_path, ["TK4418", "480213"]) == {"TK4418": ["deep/file.bin"]}


def test_a_long_text_takes_no_more_than_a_moment() -> None:
    assert find("a b c d " * 100_000 + "TK4418", VALUES) == ["TK4418"]


def test_characters_scattered_over_a_file_are_not_a_value(tmp_path: Path) -> None:
    (tmp_path / "vectors.bin").write_bytes(b"\x00\x01\x02\x03\x04".join(char.encode() for char in "TK4418"))
    assert on_disk(tmp_path, ["TK4418"]) == {}


@given(st.text(string.ascii_letters + string.digits, min_size=1))
def test_a_key_does_not_change_when_it_is_taken_again(value: str) -> None:
    assert key(key(value)) == key(value)
