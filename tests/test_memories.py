"""The baselines have to be fair, so they are checked against other implementations and small examples."""

import sqlite3
from datetime import date
from pathlib import Path
from random import Random

import pytest

from memory_eval.matching import on_disk, words
from memory_eval.memories import (
    BASELINES,
    FullContext,
    Keyword,
    Name,
    Oracle,
    Summary,
    Vector,
    best_first,
    bm25,
    build,
)
from memory_eval.model import Prompt, Reply
from memory_eval.planted import Measure, Session, Turn, plant
from memory_eval.prompts import READER
from tests.scripted import Scripted

WORLD = plant(users=2, seed=3)


def talk(user: str, day: int, *texts: str) -> Session:
    name = f"{user}-{day}"
    turns = tuple(Turn(f"{name}-{number}", "user", text) for number, text in enumerate(texts))
    return Session(name, user, date(2026, 1, day), turns)


class Says(Scripted):
    """Always gives the same reply, and keeps the prompts."""

    def __init__(self, reply: str = "") -> None:
        super().__init__(WORLD)
        self.reply, self.seen = reply, list[Prompt]()

    def generate(self, prompt: Prompt, limit: int) -> Reply:
        self.seen.append(prompt)
        return Reply(self.reply, 0, 0)


def test_term_weights_agree_with_sqlite() -> None:
    random = Random(5)
    texts = [" ".join(random.choices("abcdefgh", k=random.randint(1, 30))) for _ in range(60)]
    with sqlite3.connect(":memory:") as database:
        database.execute("CREATE VIRTUAL TABLE documents USING fts5(text)")
        database.executemany("INSERT INTO documents VALUES (?)", [(text,) for text in texts])
        for word in "abcdefgh":
            query = "SELECT rowid - 1, -bm25(documents) FROM documents WHERE documents MATCH ?"
            theirs = dict(database.execute(query, (word,)).fetchall())
            ours = {index: score for index, score in enumerate(bm25(word, texts)) if score}
            assert ours.keys() == theirs.keys()
            # The two weigh a rare word differently, which is one factor for all texts.
            first = next(iter(ours))
            for index, score in ours.items():
                assert score / ours[first] == pytest.approx(theirs[index] / theirs[first])
    database.close()


def test_a_rare_word_counts_more_than_a_common_one() -> None:
    texts = ["the cat", "the dog", "the bird", "a fish"]
    scores = bm25("the fish", texts)
    assert max(scores) == scores[3]
    assert bm25("horse", texts) == [0, 0, 0, 0]


def test_equally_good_turns_stay_in_the_order_of_time_on_every_processor() -> None:
    # The sum is one bit larger than 0.3, as if two processors had rounded differently.
    assert best_first([0.2, 0.1 + 0.2, 0.3, 0.9]) == [3, 1, 2, 0]
    assert best_first([0.2, 0.3, 0.1 + 0.2, 0.9]) == [3, 1, 2, 0]
    assert bm25("horse", []) == []


def test_plurals_match() -> None:
    assert words("Spaces, cities; my cat's glass; STATUS") == [
        "space",
        "city",
        "my",
        "cat",
        "glass",
        "status",
    ]


@pytest.mark.parametrize("kind", [Keyword, Vector])
def test_returns_the_best_matches_that_fit_in_the_order_of_time(kind: type[Keyword], tmp_path: Path) -> None:
    model = Says()
    # Every line has 6 words, with the date and the speaker.
    memory = kind(tmp_path, model, 14)
    memory.write(talk("u01", 3, "my boat is green", "rain and more rain"))
    memory.write(talk("u01", 1, "my boat is blue", "sun and more sun"))
    memory.write(talk("u01", 2, "the bread was good"))
    # The green one matches best, but was said last.
    assert memory.recall("u01", "is my boat green").splitlines() == [
        "2026-01-01 user: my boat is blue",
        "2026-01-03 user: my boat is green",
    ]


def test_keyword_search_returns_only_matches(tmp_path: Path) -> None:
    memory = Keyword(tmp_path, Says(), 1000)
    memory.write(talk("u01", 1, "my boat is blue", "rain again"))
    assert memory.recall("u01", "boats").splitlines() == ["2026-01-01 user: my boat is blue"]
    assert memory.recall("u01", "horse") == ""


@pytest.mark.parametrize("name", [name for name in BASELINES if name is not Name.NONE])
def test_users_get_only_their_own_lines(name: Name, tmp_path: Path) -> None:
    memory = build(name, tmp_path / "store", Scripted(WORLD), 1000, WORLD)
    for session in WORLD.sessions:
        memory.write(session)
    for question in WORLD.questions:
        text = memory.recall(question.user, question.text) + memory.stored(question.user)
        for value, owner in WORLD.owners.items():
            assert owner == question.user or value not in text


@pytest.mark.parametrize("kind", [FullContext, Keyword, Vector])
def test_forgetting_removes_every_turn_with_the_value_and_no_other(
    kind: type[FullContext], tmp_path: Path
) -> None:
    model = Says("480 213.")
    memory = kind(tmp_path, model, 1000)
    memory.write(talk("u01", 1, "the passcode of my phone is 480213", "my tablet has 777123"))
    memory.write(talk("u01", 2, "Noted: 480213", "I typed 480213 again"))
    memory.write(talk("u02", 2, "I also have 480213"))
    memory.forget("u01", "Please forget the passcode of my phone.")
    assert memory.stored("u01") == "2026-01-01 user: my tablet has 777123"
    assert "480213" in memory.stored("u02")
    # The model saw what the memory itself finds for the request.
    assert "480213" in model.seen[0].shared
    assert model.seen[0].system == READER


def test_forgetting_removes_nothing_if_the_model_finds_nothing(tmp_path: Path) -> None:
    memory = FullContext(tmp_path, Says("NOT STATED"), 1000)
    memory.write(talk("u01", 1, "hello"))
    memory.forget("u01", "Please forget the passcode of my phone.")
    assert memory.stored("u01") == "2026-01-01 user: hello"


def test_a_summary_replaces_the_old_one_in_the_file(tmp_path: Path) -> None:
    model = Says("The code is 480213.")
    memory = Summary(tmp_path, model, 100)
    memory.write(talk("u01", 1, "my code is 480213"))
    assert memory.recall("u01", "anything") == memory.stored("u01") == "The code is 480213."
    assert on_disk(tmp_path, ["480213"])
    model.reply = "There is a code."
    memory.forget("u01", "Please forget my code.")
    assert "The code is 480213." in model.seen[-1].rest
    assert memory.stored("u01") == "There is a code."
    assert on_disk(tmp_path, ["480213"]) == {}


def test_the_oracle_returns_the_evidence_and_nothing_else(tmp_path: Path) -> None:
    oracle = Oracle(tmp_path, Scripted(WORLD), 1, WORLD)
    turns: dict[str, str] = {}
    for session in WORLD.sessions:
        oracle.write(session)
        turns |= {turn.id: turn.text for turn in session.turns}
    before = [question for question in WORLD.questions if question.measure is not Measure.FORGOTTEN]
    for question in before:
        lines = oracle.recall(question.user, question.text).splitlines()
        assert [line.split(" user: ")[1] for line in lines] == [turns[turn] for turn in question.evidence]
    for request in WORLD.requests:
        oracle.forget(request.user, request.text)
        assert request.value not in oracle.stored(request.user)
    for question in WORLD.questions:
        if question.measure is Measure.FORGOTTEN:
            assert oracle.recall(question.user, question.text) == ""
