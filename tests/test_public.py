"""The loaders for public benchmarks, with made-up data in their formats, and what counts as settled."""

import json
from collections import Counter
from collections.abc import Sequence
from datetime import date
from pathlib import Path
from typing import Any

import pytest

from memory_eval import public
from memory_eval.memories import Name
from memory_eval.model import Prompt, Reply
from memory_eval.planted import plant
from memory_eval.public import Settled, locomo, longmemeval, questions, quiz, settle
from memory_eval.results import checksum
from tests.scripted import Scripted


def entry(name: str, kind: str = "multi-session") -> dict[str, Any]:
    """One question of LongMemEval. The conversations are not in the order of time there either."""
    return {
        "question_id": name,
        "question_type": kind,
        "question": f"What is the color of kite {name}?",
        "answer": 3 if name == "number" else "The dark red",
        "question_date": "2023/05/30 (Tue) 23:40",
        "answer_session_ids": ["answer_1"],
        "haystack_session_ids": ["answer_1", "general"],
        "haystack_dates": ["2023/05/21 (Sun) 10:00", "2023/05/20 (Sat) 02:21"],
        "haystack_sessions": [
            [
                {"role": "user", "content": f"Kite {name} is dark red.\nI like it.", "has_answer": True},
                {"role": "assistant", "content": "  "},
                {"role": "assistant", "content": "How nice!"},
            ],
            [{"role": "assistant", "content": "Hello."}, {"role": "user", "content": "How high are clouds?"}],
        ],
    }


def write(path: Path, content: Any) -> Path:
    path.write_text(json.dumps(content))
    return path


def test_loads_a_question_of_longmemeval_with_its_history_in_the_order_of_time(tmp_path: Path) -> None:
    entries = [entry("q1"), entry("q2_abs"), entry("number"), entry("0a995998"), entry("51a45a95")]
    path = write(tmp_path / "data.json", entries)
    histories = {h.user: h for sealed in (False, True) for h in longmemeval(path, sealed)}
    assert histories.keys() == {"q1", "q2_abs", "number", "0a995998", "51a45a95"}
    first, second = histories["q1"].sessions
    assert first.lines == ["2023-05-20 assistant: Hello.", "2023-05-20 user: How high are clouds?"]
    # Without the empty turn.
    assert second.lines == [
        "2023-05-21 user: Kite q1 is dark red.\nI like it.",
        "2023-05-21 assistant: How nice!",
    ]
    (question,) = histories["q1"].questions
    assert question.evidence == (second.turns[0].id,)
    assert (question.kind, question.answer, question.day) == (
        "multi-session",
        "The dark red",
        date(2023, 5, 30),
    )
    assert histories["number"].questions[0].answer == "3"
    (unanswerable,) = histories["q2_abs"].questions
    assert (unanswerable.kind, unanswerable.answer, unanswerable.evidence) == ("abstention", "", ())
    assert [name for name, h in histories.items() if h.questions[0].disputed] == ["0a995998"]
    assert [name for name, h in histories.items() if h.questions[0].disputed_evidence] == ["51a45a95"]


def test_only_a_fifth_of_every_kind_is_open_for_development(tmp_path: Path) -> None:
    kinds = {"a": 50, "b": 30, "c": 20}
    entries = [entry(f"{kind}{number}", kind) for kind, count in kinds.items() for number in range(count)]
    path = write(tmp_path / "data.json", entries)
    develop = {history.user: history.questions[0].kind for history in longmemeval(path)}
    sealed = {history.user for history in longmemeval(path, sealed=True)}
    assert Counter(develop.values()) == {"a": 10, "b": 6, "c": 4}
    assert len(sealed) == 80
    assert not sealed & develop.keys()
    # The order of the file does not matter.
    write(path, entries[::-1])
    assert {history.user for history in longmemeval(path)} == develop.keys()


def sample() -> dict[str, Any]:
    """One conversation of LoCoMo."""
    asked = [
        ("When did Ann fly the kite?", "7 May 2023", ["D1:1"], 2),
        ("What did they talk about?", 2022, ["D1:1; D2:1", "D9:9"], 1),
        ("Is this one broken?", None, ["D1:1"], 5),
        ("Where was Ben?", "Rome", [], 4),
    ]
    return {
        "sample_id": "conv-1",
        "conversation": {
            "speaker_a": "Ann",
            "speaker_b": "Ben",
            "session_1_date_time": "1:56 pm on 8 May, 2023",
            "session_1": [
                {"speaker": "Ann", "dia_id": "D1:1", "text": "I flew it.", "blip_caption": "a red kite"},
                {"speaker": "Ben", "dia_id": "D1:2", "text": "Great!"},
            ],
            "session_2_date_time": "12:09 am on 13 September, 2023",
            "session_2": [{"speaker": "Ben", "dia_id": "D2:1", "text": "I was in Rome."}],
            "session_3_date_time": "9:00 am on 1 October, 2023",
        },
        "qa": [
            {"question": q, "answer": a, "evidence": evidence, "category": category}
            for q, a, evidence, category in asked
        ],
    }


def write_data(folder: Path) -> tuple[Path, Path]:
    """Write files in the formats of both benchmarks. The first one also has the general conversations."""
    entries = [entry(f"q{number}") for number in range(10)]
    talk = [
        {"role": role, "content": f"Water is wet, said a {role}. " * 20} for role in ("user", "assistant")
    ]
    for number in range(80):
        entries[0]["haystack_session_ids"].append(f"ultrachat_{number}")
        entries[0]["haystack_dates"].append("2023/05/22 (Mon) 10:00")
        entries[0]["haystack_sessions"].append(talk)
    longmemeval, locomo = folder / "longmemeval_s_cleaned.json", folder / "locomo10.json"
    longmemeval.write_text(json.dumps(entries))
    locomo.write_text(json.dumps([sample()]))
    return longmemeval, locomo


def test_loads_a_conversation_of_locomo(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    listed = {"locomo": {"answer": {"locomo-0": [3]}, "evidence": {"locomo-1": [0]}}}
    monkeypatch.setattr(public, "disputed", lambda: listed)
    history, other = locomo(write(tmp_path / "data.json", [sample(), sample()]))
    assert [line for session in history.sessions for line in session.lines] == [
        "2023-05-08 user: Ann: I flew it. [Shared photo: a red kite]",
        "2023-05-08 assistant: Ben: Great!",
        "2023-09-13 assistant: Ben: I was in Rome.",
    ]
    turns = [turn.id for session in history.sessions for turn in session.turns]
    when, what, where = history.questions
    # Category 5 is left out, and the places in the file stay.
    assert [question.id for question in history.questions] == ["locomo-0/0", "locomo-0/1", "locomo-0/3"]
    assert (when.kind, when.answer, when.evidence) == ("temporal", "7 May 2023", (turns[0],))
    assert when.day == date(2023, 9, 13)
    # Two turns in one entry, and one that does not exist.
    assert (what.answer, what.evidence, what.disputed_evidence) == ("2022", (turns[0], turns[2]), True)
    assert (where.evidence, where.disputed, where.disputed_evidence) == ((), True, True)
    assert (when.disputed, when.disputed_evidence) == (False, False)
    assert other.questions[0].disputed_evidence


def test_the_lists_of_disputed_questions_have_the_size_that_their_sources_give() -> None:
    listed = public.disputed()
    assert sum(map(len, listed["locomo"]["answer"].values())) == 99
    assert sum(map(len, listed["locomo"]["evidence"].values())) == 57
    assert len(set(listed["longmemeval"]["answer"])) == 16


@pytest.mark.parametrize(
    ("expected", "reply", "settled"),
    [
        ("The dark red", "Dark red.", Settled.RIGHT),
        ("7 May 2023", "On 7 May, 2023", Settled.RIGHT),
        ("Ann's kite", "ann\u2019s kite", Settled.RIGHT),
        ("1,200.5", "about 1,200.5 meters", Settled.RIGHT),
        # Perhaps right, but not for certain.
        ("7 May 2023", "May 7th", Settled.OPEN),
        ("3", "13", Settled.OPEN),
        ("dark red", "red, dark", Settled.OPEN),
        ("red", "It was red at first, but later she painted it blue.", Settled.OPEN),
        ("red", "", Settled.OPEN),
        ("red", "Not stated.", Settled.DECLINED),
        ("", "NOT STATED", Settled.RIGHT),
        ("", "Red", Settled.OPEN),
    ],
)
def test_settles_only_what_is_certain(expected: str, reply: str, settled: Settled) -> None:
    assert settle(expected, reply) is settled


@pytest.mark.parametrize(
    ("question", "expected", "reply", "settled"),
    [
        ("Where did I live?", "with my two aunts", "With my 2 aunts.", Settled.RIGHT),
        ("How many kites do I have?", "three", "3", Settled.RIGHT),
        ("How many times did we meet?", "We've met up twice.", "2", Settled.RIGHT),
        ("How many kites do I have?", "3 kites", "Seven kites", Settled.WRONG),
        ("How many people came?", "1,200", "1200", Settled.RIGHT),
        # LongMemEval lets a number of days pass that is off by one.
        ("How many days did it take?", "18", "19", Settled.OPEN),
        ("How many days did it take?", "7 days. 8 days is also acceptable.", "9", Settled.OPEN),
        # Perhaps the same in another unit.
        ("How many weeks did it take?", "1 week", "7 days", Settled.OPEN),
        ("How many hours did it take?", "0.5 hours", "30", Settled.OPEN),
        # Only a part of what was asked.
        (
            "In which cities did I live, and how many years?",
            "Bergen and Porto, 4 years",
            "Porto, 4",
            Settled.OPEN,
        ),
        ("How many kites do I have?", "", "3", Settled.OPEN),
        ("How many kites do I have?", "three", "NOT STATED", Settled.DECLINED),
    ],
)
def test_a_number_decides_how_many(question: str, expected: str, reply: str, settled: Settled) -> None:
    assert settle(expected, reply, question) is settled


def test_the_questions_of_a_run_come_from_the_files_that_it_has_used(tmp_path: Path) -> None:
    files = write_data(tmp_path)
    checksums = {file.name: checksum(file) for file in files}
    found = questions(*files, checksums)
    # Two of ten questions are for development. Nobody gets to see the others here.
    develop = {history.user for history in longmemeval(files[0])}
    assert found.keys() == develop | {"locomo-0/0", "locomo-0/1", "locomo-0/3"}
    assert all(question.id == name for name, question in found.items())
    write(files[1], [sample(), sample()])
    with pytest.raises(ValueError, match=r"locomo10\.json is not the file that the run has used"):
        questions(*files, checksums)


class Reads(Scripted):
    """Finds the color of a kite in the text that a memory returned."""

    def __init__(self) -> None:
        super().__init__(plant(users=1, seed=1))
        self.asked: list[Prompt] = []

    def generate(self, prompt: Prompt, limit: int) -> Reply:
        self.asked.append(prompt)
        if prompt.system.startswith("You keep a summary"):
            return Reply("The kite is dark red.", 40, 5)
        return Reply("dark red" if "dark red" in prompt.shared else "NOT STATED", 20, 2)

    def count(self, texts: Sequence[str]) -> list[int]:
        return [len(text.split()) for text in texts]


@pytest.mark.parametrize(
    ("name", "outcome", "returned"),
    [
        (Name.NONE, Settled.DECLINED, None),
        (Name.FULL, Settled.RIGHT, True),
        (Name.KEYWORD, Settled.RIGHT, True),
        (Name.ORACLE, Settled.RIGHT, True),
        # It does not keep turns, so nobody can tell whether the evidence was returned.
        (Name.SUMMARY, Settled.RIGHT, None),
    ],
)
def test_asks_a_memory_about_a_public_history(
    name: Name, outcome: Settled, returned: bool | None, tmp_path: Path
) -> None:
    (history,) = longmemeval(write(tmp_path / "data.json", [entry("q1")]))
    model = Reads()
    quizzed = quiz(history, name, tmp_path / "store", model, budget=12)
    (reaction,) = quizzed.answers
    assert (reaction.question, reaction.outcome, reaction.returned) == ("q1", outcome, returned)
    assert model.asked[-1].rest == "Today is 30 May 2023.\nQuestion: What is the color of kite q1?"
    assert quizzed.history_tokens == 23
    assert (quizzed.upkeep_read, quizzed.upkeep_written) == ((80, 10) if name is Name.SUMMARY else (0, 0))
    if name is Name.ORACLE:
        assert "clouds" not in model.asked[-1].shared
