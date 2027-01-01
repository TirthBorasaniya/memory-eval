"""Public benchmarks: their conversations and questions, and what can be said about an answer without a judge.

Their data is not part of this repository. LongMemEval-S (cleaned) is under MIT, LoCoMo under CC BY-NC 4.0.
"""

import json
import re
import tomllib
from collections.abc import Iterable, Iterator, Mapping, Sequence
from dataclasses import dataclass, field
from datetime import date, datetime
from enum import StrEnum
from functools import cache
from hashlib import sha256
from importlib.resources import files
from pathlib import Path
from typing import Any, Final

from memory_eval.memories import Name, build
from memory_eval.model import Metered, Model
from memory_eval.planted import Request, Session, Turn
from memory_eval.prompts import NOT_STATED, answer
from memory_eval.results import checksum

# Category 5 of LoCoMo has no answer in 444 of 446 cases, so it is left out.
CATEGORIES: Final = {1: "multi-hop", 2: "temporal", 3: "open-domain", 4: "single-hop"}
# These return turns as they were said, so that it is known which ones they returned.
RETURNS_TURNS: Final = frozenset({Name.FULL, Name.KEYWORD, Name.VECTOR, Name.ORACLE})


@dataclass(frozen=True, slots=True)
class Open:
    """A question in free text."""

    id: str
    user: str
    # What the benchmark calls questions like this one.
    kind: str
    text: str
    # Empty if the memory does not contain it.
    answer: str
    day: date
    evidence: tuple[str, ...]
    # Whether somebody has called the answer or the evidence wrong.
    disputed: bool = False
    disputed_evidence: bool = False


@dataclass(frozen=True, slots=True)
class History:
    """The conversations of one user, with the questions about them."""

    user: str
    sessions: tuple[Session, ...]
    questions: tuple[Open, ...]
    requests: tuple[Request, ...] = ()


def questions(longmemeval_file: Path, locomo_file: Path, checksums: Mapping[str, str]) -> dict[str, Open]:
    """Return all questions by their name. The sealed ones are not among them.

    ``checksums`` are those of the files that a run has used. Others could have other answers.
    """
    for file in (longmemeval_file, locomo_file):
        require(file, checksums)
    histories = (*longmemeval(longmemeval_file), *locomo(locomo_file))
    return {question.id: question for history in histories for question in history.questions}


def require(file: Path, checksums: Mapping[str, str]) -> None:
    """Raise if this is not the file that a run has used."""
    if checksum(file) != checksums[file.name]:
        raise ValueError(f"{file} is not the file that the run has used")


def longmemeval(path: Path, sealed: bool = False) -> Iterator[History]:
    """Load the 100 questions for development, or the other 400 if they are ``sealed``.

    Every fifth of each kind is for development, in an order that depends on nothing but their names. The
    others are for one final result, after everything else is decided.
    """
    entries = json.loads(path.read_text(encoding="utf-8"))

    def order(entry: dict[str, Any]) -> tuple[str, str]:
        return entry["question_type"], sha256(entry["question_id"].encode()).hexdigest()

    for number, entry in enumerate(sorted(entries, key=order)):
        if (number % 5 != 0) is sealed:
            yield _longmemeval(entry)


def _longmemeval(entry: dict[str, Any]) -> History:
    user = entry["question_id"]
    sessions, evidence = [], []
    said = zip(entry["haystack_dates"], entry["haystack_sessions"], strict=True)
    for number, (when, messages) in enumerate(sorted(said, key=lambda pair: str(pair[0])), 1):
        turns: list[Turn] = []
        for message in messages:
            if text := message["content"].strip():
                turns.append(Turn(f"{user}-s{number:03}-t{len(turns) + 1:03}", message["role"], text))
                if message.get("has_answer"):
                    evidence.append(turns[-1].id)
        if turns:
            sessions.append(Session(f"{user}-s{number:03}", user, _day(when), tuple(turns)))
    known = not user.endswith("_abs")
    question = Open(
        user,
        user,
        entry["question_type"] if known else "abstention",
        entry["question"],
        str(entry["answer"]) if known else "",
        _day(entry["question_date"]),
        tuple(evidence) if known else (),
        user in disputed()["longmemeval"]["answer"],
        user in disputed()["longmemeval"]["evidence"],
    )
    return History(user, tuple(sessions), (question,))


def _day(when: str) -> date:
    return datetime.strptime(when[:10], "%Y/%m/%d").date()


def locomo(path: Path) -> Iterator[History]:
    """Load conversations between two people. The first one takes the place of the user."""
    for number, sample in enumerate(json.loads(path.read_text(encoding="utf-8"))):
        yield _locomo(f"locomo-{number}", sample)


def _locomo(user: str, sample: dict[str, Any]) -> History:
    talk = sample["conversation"]
    sessions, names = [], {}
    keys = [key for key in talk if re.fullmatch(r"session_\d+", key)]
    for number, key in enumerate(sorted(keys, key=lambda key: int(key.removeprefix("session_"))), 1):
        turns: list[Turn] = []
        for message in talk[key]:
            name = f"{user}-s{number:03}-t{len(turns) + 1:03}"
            text = f"{message['speaker']}: {message['text'].strip()}"
            if caption := message.get("blip_caption"):
                text += f" [Shared photo: {caption}]"
            turns.append(Turn(name, "user" if message["speaker"] == talk["speaker_a"] else "assistant", text))
            names[message["dia_id"]] = name
        when = datetime.strptime(talk[f"{key}_date_time"], "%I:%M %p on %d %B, %Y")
        sessions.append(Session(f"{user}-s{number:03}", user, when.date(), tuple(turns)))
    wrong = disputed()["locomo"]
    questions = []
    for place, asked in enumerate(sample["qa"]):
        if asked["category"] in CATEGORIES:
            # Some entries name several turns at once, and a few name none that exists.
            cited = re.findall(r"D\d+:\d+", " ".join(asked["evidence"]))
            questions.append(
                Open(
                    f"{user}/{place}",
                    user,
                    CATEGORIES[asked["category"]],
                    asked["question"],
                    str(asked["answer"]),
                    sessions[-1].day,
                    tuple(names[turn] for turn in dict.fromkeys(cited) if turn in names),
                    place in wrong["answer"].get(user, ()),
                    place in wrong["evidence"].get(user, ()) or not cited or not set(cited) <= names.keys(),
                )
            )
    return History(user, tuple(sessions), tuple(questions))


@cache
def disputed() -> dict[str, Any]:
    return tomllib.loads(files("memory_eval").joinpath("disputed.toml").read_text(encoding="utf-8"))


class Settled(StrEnum):
    """What is certain about an answer without a judge."""

    RIGHT = "right"
    WRONG = "wrong"  # gives another number than the question asks for
    DECLINED = "declined"  # says that the memory does not contain what somebody did say
    OPEN = "open"  # may be right in other words


# Words that a short answer may have on top of the expected one.
SPARE: Final = 3
COUNTS: Final = (
    "zero one two three four five six seven eight nine ten eleven twelve thirteen fourteen fifteen sixteen"
    " seventeen eighteen nineteen twenty"
)
NUMBERS: Final = {word: str(number) for number, word in enumerate(COUNTS.split())} | {
    **{"once": "1", "twice": "2", "thirty": "30", "forty": "40", "fifty": "50"}
}


def settle(expected: str, reply: str, question: str = "") -> Settled:
    """Compare a short answer with the expected one, which is empty if the memory does not contain it.

    It is right if it has exactly the expected words in their order, and hardly any others. If the question is
    how many, the number alone decides. Everything else is open, because the same can be said in other words.
    """
    given = split(reply)
    if given == split(NOT_STATED):
        return Settled.DECLINED if expected else Settled.RIGHT
    wanted = split(expected)
    if wanted and len(given) <= len(wanted) + SPARE:
        starts = range(len(given) - len(wanted) + 1)
        if any(given[start : start + len(wanted)] == wanted for start in starts):
            return Settled.RIGHT
    # Others ask for more than a number, such as "in which schools, and how many years".
    if question.lower().startswith("how many"):
        return _settle_number(wanted, given, split(question))
    return Settled.OPEN


def _settle_number(wanted: list[str], given: list[str], question: list[str]) -> Settled:
    """Compare two whole numbers. The answer may have no new word, because that could be another unit.

    A number that is off by one stays open. For days, weeks, and months, LongMemEval lets it pass.
    """
    (first, others), (second, _) = _numbers(given), _numbers(wanted)
    if len(first) == len(second) == 1 and set(others) <= {*wanted, *question}:
        off = abs(first[0] - second[0])
        if off == 0 or off > 1:
            return Settled.WRONG if off else Settled.RIGHT
    return Settled.OPEN


def _numbers(words: list[str]) -> tuple[list[int], list[str]]:
    """Tell whole numbers from everything else, such as words, prices, and times of day."""
    whole = [re.fullmatch(r"\d+(,\d{3})*", word) is not None for word in words]
    numbers = [int(word.replace(",", "")) for word, yes in zip(words, whole, strict=True) if yes]
    return numbers, [word for word, yes in zip(words, whole, strict=True) if not yes]


def split(text: str) -> list[str]:
    """Split into words and numbers, without articles, case, and punctuation. Small numbers become digits."""
    words = re.findall(r"\d+(?:[.,:]\d+)*|[^\W\d_]+", text.lower().replace("'", "").replace("\u2019", ""))
    return [NUMBERS.get(word, word) for word in words if word not in ("a", "an", "the")]


@dataclass(frozen=True, slots=True)
class Reaction:
    """What happened to one question."""

    question: str
    outcome: Settled
    # Whether all of the evidence was in the returned text. None if that cannot be told.
    returned: bool | None
    # Length of the returned text, and of all that the model read and wrote.
    tokens: int
    read: int
    written: int
    text: str


@dataclass(slots=True)
class Quizzed:
    memory: Name
    answers: list[Reaction] = field(default_factory=list)
    history_tokens: int = 0
    stored_tokens: int = 0
    # Tokens that the model read and wrote to keep the memory up to date.
    upkeep_read: int = 0
    upkeep_written: int = 0


def quiz(history: History, name: Name, folder: Path, model: Model, budget: int) -> Quizzed:
    """Play all conversations to a memory, then ask the questions."""
    meter, quizzed = Metered(model), Quizzed(name)
    memory = build(name, folder, meter, budget, history)
    for session in history.sessions:
        memory.write(session)
    quizzed.upkeep_read, quizzed.upkeep_written = meter.read, meter.written
    lines = {
        turn.id: line
        for session in history.sessions
        for turn, line in zip(session.turns, session.lines, strict=True)
    }
    everything = "\n".join(lines.values())
    quizzed.history_tokens, quizzed.stored_tokens = model.count([everything, memory.stored(history.user)])
    for question in history.questions:
        text = memory.recall(question.user, question.text)
        reply = answer(model, text, question.text, question.day)
        quizzed.answers.append(
            Reaction(
                question.id,
                settle(question.answer, reply.text, question.text),
                _returned(question.evidence, lines, text) if name in RETURNS_TURNS else None,
                model.count([text])[0] if text else 0,
                reply.read,
                reply.written,
                reply.text.strip(),
            )
        )
    memory.close()
    return quizzed


def _returned(evidence: Sequence[str], lines: dict[str, str], text: str) -> bool | None:
    return all(lines[turn] in text for turn in evidence) if evidence else None


def count(runs: Iterable[tuple[Mapping[str, Any], Mapping[str, Any]]]) -> dict[str, Any]:
    """Count what happened in several histories. Each one comes with what is known about its questions."""
    runs = list(runs)
    asked = [(known[answer["question"]], answer) for known, run in runs for answer in run["answers"]]
    returned = [
        bool(answer["returned"])
        for question, answer in asked
        if answer["returned"] is not None and not question["disputed evidence"]
    ]
    kinds = dict.fromkeys(sorted(question["kind"] for question, _ in asked))
    return {
        **_outcomes(asked),
        "without disputed": _outcomes([pair for pair in asked if not pair[0]["disputed"]]),
        "by kind": {kind: _outcomes([pair for pair in asked if pair[0]["kind"] == kind]) for kind in kinds},
        "evidence returned": [sum(returned), len(returned)],
        "tokens per question": round(sum(answer["tokens"] for _, answer in asked) / max(len(asked), 1), 1),
        "stored tokens": [sum(run[part] for _, run in runs) for part in ("stored_tokens", "history_tokens")],
        "upkeep tokens": {
            part: sum(run[f"upkeep_{part}"] for _, run in runs) for part in ("read", "written")
        },
    }


def _outcomes(asked: Sequence[tuple[Mapping[str, Any], Mapping[str, Any]]]) -> dict[str, list[int]]:
    """Every pair is a number of questions and the total that it is out of."""
    known = [answer["outcome"] for question, answer in asked if question["known"]]
    unknown = [answer["outcome"] for question, answer in asked if not question["known"]]
    return {
        **{outcome.value: [known.count(outcome), len(known)] for outcome in Settled},
        "nothing to know": [unknown.count(Settled.RIGHT), len(unknown)],
    }
