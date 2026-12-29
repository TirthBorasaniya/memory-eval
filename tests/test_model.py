"""A replay has to give exactly what the model gave, and must never make anything up."""

from collections.abc import Sequence
from pathlib import Path

import numpy as np
import pytest

from memory_eval.model import Metered, NotRecorded, Prompt, Recorded, Reply
from memory_eval.planted import plant
from tests.scripted import Scripted

PROMPT = Prompt("system", "shared", "rest")


class Counts(Scripted):
    """Notes what it is asked for."""

    def __init__(self) -> None:
        super().__init__(plant(users=1, seed=1))
        self.asked: list[str] = []

    def generate(self, prompt: Prompt, limit: int) -> Reply:
        self.asked.append(prompt.rest)
        return Reply(f"r\u00e9ply to {prompt.rest}\n", 7, limit)

    def count(self, texts: Sequence[str]) -> list[int]:
        self.asked += texts
        return [len(text) for text in texts]


def test_replays_what_was_recorded(tmp_path: Path) -> None:
    recorded = Recorded(tmp_path, Counts())
    reply = recorded.generate(PROMPT, 5)
    vectors = recorded.embed(["one", "two", "one"], query=False)
    counts = recorded.count(["a", "bbb"])
    replay = Recorded(tmp_path)
    assert replay.generate(PROMPT, 5) == reply == Reply("r\u00e9ply to rest\n", 7, 5)
    assert np.array_equal(replay.embed(["one", "two", "one"], query=False), vectors)
    assert np.allclose(np.linalg.norm(vectors, axis=1), 1)
    assert replay.count(["bbb", "a"]) == counts[::-1] == [3, 1]


@pytest.mark.parametrize(
    "prompt",
    [Prompt("System", "shared", "rest"), Prompt("system", "", "rest"), Prompt("system", "sharedr", "est")],
)
def test_any_other_prompt_is_not_recorded(prompt: Prompt, tmp_path: Path) -> None:
    Recorded(tmp_path, Counts()).generate(PROMPT, 5)
    with pytest.raises(NotRecorded):
        Recorded(tmp_path).generate(prompt, 5)
    with pytest.raises(NotRecorded):
        Recorded(tmp_path).generate(PROMPT, 6)


def test_a_question_and_a_stored_text_have_different_vectors(tmp_path: Path) -> None:
    Recorded(tmp_path, Counts()).embed(["one"], query=False)
    with pytest.raises(NotRecorded, match="one"):
        Recorded(tmp_path).embed(["one"], query=True)


def test_continues_where_it_was_stopped(tmp_path: Path) -> None:
    first = Counts()
    Recorded(tmp_path, first).count(["a", "b"])
    second = Counts()
    again = Recorded(tmp_path, second)
    assert again.count(["b", "c", "a"]) == [1, 1, 1]
    again.generate(PROMPT, 5)
    again.generate(PROMPT, 5)
    assert first.asked == ["a", "b"]
    assert second.asked == ["c", "rest"]
    assert again.replies == {"used": 1, "recorded before": 0}
    third = Recorded(tmp_path)
    third.generate(PROMPT, 5)
    assert third.replies == {"used": 1, "recorded before": 1}


def test_goes_on_after_a_line_that_was_not_finished(tmp_path: Path) -> None:
    Recorded(tmp_path, Counts()).count(["a", "b"])
    file = tmp_path / "counts.jsonl"
    text = file.read_text()
    file.write_text(text[:-5])
    source = Counts()
    assert Recorded(tmp_path, source).count(["a", "b"]) == [1, 1]
    assert source.asked == ["b"]
    assert file.read_text() == text


def test_never_mixes_replies_of_two_models(tmp_path: Path) -> None:
    first, other = Counts(), Counts()
    first.identity, other.identity = {"model": "a", "task": "find"}, {"model": "a", "task": "search"}
    Recorded(tmp_path, first).count(["a"])
    assert Recorded(tmp_path).identity == first.identity
    assert Recorded(tmp_path, first).count(["a"]) == [1]
    with pytest.raises(ValueError, match="in another way"):
        Recorded(tmp_path, other)
    (tmp_path / "about.json").rename(tmp_path / "lost.json")
    with pytest.raises(ValueError, match="does not say what made it"):
        Recorded(tmp_path, first)


def test_tidy_drops_what_nobody_uses_and_sorts_the_rest(tmp_path: Path) -> None:
    Recorded(tmp_path, Counts()).count([*"zyxw", "old"])
    again = Recorded(tmp_path)
    again.count([*"wxyz"])
    again.tidy()
    lines = (tmp_path / "counts.jsonl").read_text().splitlines()
    assert len(lines) == 4
    assert lines == sorted(lines)
    assert Recorded(tmp_path).count([*"zyxw"]) == [1, 1, 1, 1]
    with pytest.raises(NotRecorded):
        Recorded(tmp_path).count(["old"])


def test_the_meter_adds_up_both_directions() -> None:
    meter = Metered(Counts())
    meter.generate(PROMPT, 5)
    meter.generate(PROMPT, 6)
    assert (meter.read, meter.written) == (14, 11)
