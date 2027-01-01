"""Collects every wrong answer about made-up users for the page in ``docs``, with the step that failed.

The small run is replayed from its recordings, so everything about it is known. The output of the large run
has its answers, and whether the values were stored and returned, but no other texts. Its searches are
repeated here. Of what a model wrote there for a summary or for Mem0, only the values are known.

The histories of the large run are filled up with conversations of LongMemEval. None of their text goes into
the file, and no answer with words that only they have.
"""

import json
import logging
from collections import defaultdict
from collections.abc import Callable, Iterable, Iterator, Mapping, Sequence
from dataclasses import asdict, dataclass
from enum import StrEnum
from functools import cached_property
from itertools import count
from pathlib import Path
from tempfile import TemporaryDirectory
from typing import Any, Final

from memory_eval.campaign import PLANTED, Plan, worlds
from memory_eval.grading import Outcome, cause
from memory_eval.matching import words
from memory_eval.memories import BASELINES, Memory, Name, build
from memory_eval.model import Model, Prompt, Reply, Vectors
from memory_eval.planted import LATE, Question, Session, World
from memory_eval.play import Played, explain, play
from memory_eval.prompts import FIND, NOT_STATED, NOTICER, READER
from memory_eval.results import describe
from memory_eval.runs import SMALL

log = logging.getLogger(__name__)

# The tighter of the two budgets of the large run. The other one has more of the same.
BUDGET: Final = 2_000
# Without a memory, every question fails for the same reason.
SHOWN: Final = tuple(name for name in Name if name is not Name.NONE)
SEARCHES: Final = (Name.KEYWORD, Name.VECTOR)
# Their text comes from a model.
WRITTEN: Final = (Name.SUMMARY, Name.MEM0)
WRONG: Final = tuple(outcome for outcome in Outcome if outcome is not Outcome.RIGHT)
# What is in the rows of the file. A text is a place in one list that has each of them once.
QUESTION: Final = ("id", "text", "expected", "outdated", "evidence")
CASE: Final = (
    "setting",
    "memory",
    "question",
    "outcome",
    "stage",
    # Empty if it is not shown.
    "answer",
    # Length of what was returned.
    "tokens",
    # Which lines of the history, or of the store of Mem0, were returned.
    "lines",
    # How many lines of LongMemEval were returned with them.
    "others",
    # Length of what was returned when the search was repeated, if it is not the same.
    "again",
    # What became of each value that the user asked to forget, if that was before the question.
    "requests",
)


class Stage(StrEnum):
    """The step that failed. Unlike a ``Cause``, this also covers questions that have no answer."""

    NOT_STORED = "not stored"
    NOT_RETURNED = "not returned"
    NOT_DELETED = "not deleted"
    MISREAD = "misread"
    MODEL = "model"


def stage(answer: Mapping[str, Any], with_oracle: Outcome) -> Stage:
    """Name the first step that failed for a wrong answer, which is given as in the output of a run."""
    outcome = Outcome(answer["outcome"])
    if outcome in (Outcome.RIGHT, Outcome.LEAKED, Outcome.NOT_RECORDED):
        raise ValueError(f"{answer['question']} is {outcome}, which the page has no step for")
    if answer["stored"] is not None:
        return Stage(str(cause(outcome, answer["stored"], answer["returned"], with_oracle)))
    if outcome is Outcome.NOT_FORGOTTEN:
        return Stage.NOT_DELETED
    # Nothing had to be stored or returned, so only the model can be wrong.
    return Stage.MISREAD if with_oracle is Outcome.RIGHT else Stage.MODEL


class Noted:
    """A memory that notes what it has in store and what it returns, each time that it is asked."""

    def __init__(self, memory: Memory) -> None:
        self._memory = memory
        self._kept: dict[str, str] = {}
        self._asked: defaultdict[tuple[str, str], list[tuple[str, str]]] = defaultdict(list)

    def write(self, session: Session) -> None:
        self._kept.pop(session.user, None)
        self._memory.write(session)

    def recall(self, user: str, text: str) -> str:
        returned = self._memory.recall(user, text)
        self._asked[user, text].append((self.stored(user), returned))
        return returned

    def forget(self, user: str, request: str) -> None:
        self._kept.pop(user, None)
        self._memory.forget(user, request)

    def stored(self, user: str) -> str:
        if user not in self._kept:
            self._kept[user] = self._memory.stored(user)
        return self._kept[user]

    def close(self) -> None:
        self._memory.close()

    def when_asked(self, question: Question) -> tuple[str, str]:
        """Return what was in store and what was returned for a question.

        The same words come twice if the user wants to have the answer forgotten in between.
        """
        return self._asked[question.user, question.text][-1 if question.measure in LATE else 0]


@dataclass(frozen=True, slots=True)
class Setting:
    """One length of the histories, in either run."""

    run: str
    length: int
    budget: int


@dataclass(frozen=True, slots=True)
class Group:
    """Some users who share a store, and what every memory did for them in one setting."""

    setting: Setting
    name: str
    world: World
    # As in the output of the large run.
    runs: Mapping[Name, Mapping[str, Any]]
    # The memories that were played again, and how many tokens they returned for each question.
    noted: Mapping[Name, Noted]
    again: Mapping[Name, Mapping[str, int]]


def small(accepted: Mapping[str, Any], model: Model, for_mem0: Model) -> Group:
    """Replay the small run. Refuses recordings that do not give the accepted results."""
    world = SMALL.world()
    models = dict.fromkeys(BASELINES, model) | {Name.MEM0: for_mem0}
    played, noted = _play(world, models, SMALL.budget)
    explain(played)
    if _as_read(describe(played)) != accepted["memories"]:
        raise ValueError("the recordings do not give the accepted results")
    runs = {name: _as_read(asdict(run)) for name, run in played.items()}
    return Group(Setting("small", 0, SMALL.budget), "", world, runs, noted, {})


def large(
    header: Mapping[str, Any], lines: Iterable[str], longmemeval: Path, source: Model
) -> Iterator[Group]:
    """Repeat the searches of the large run, with its shortest histories first.

    ``source`` makes the vectors and counts the tokens. Refuses a search that finds other values than in the
    run.
    """
    runs: defaultdict[str, dict[Name, Any]] = defaultdict(dict)
    for entry in map(json.loads, lines):
        data, *case, name = entry["unit"].split("/")
        if data == PLANTED:
            # Some memories return the same at every budget, and have only one run.
            run = entry["runs"].get(str(BUDGET)) or next(iter(entry["runs"].values()))
            runs["/".join(case)][Name(name.replace("-", " "))] = run
    made_up = worlds(Plan(**header["plan"]), longmemeval)
    for case, world in sorted(made_up, key=lambda group: int(group[0].split("/")[0])):
        mine, (length, number) = runs[case], case.split("/")
        played, noted = _play(world, {name: _Again(mine[name], source) for name in SEARCHES}, BUDGET)
        tokens = {}
        for name, repeated in played.items():
            again = _as_read(asdict(repeated))
            if _without_tokens(again) != _without_tokens(mine[name]):
                raise ValueError(f"{name} finds other values in {case} than in the run")
            tokens[name] = {answer["question"]: answer["tokens"] for answer in again["answers"]}
        log.info("%s tokens, group %s: the searches find the same values as in the run", length, number)
        yield Group(Setting("large", int(length), BUDGET), number, world, mine, noted, tokens)


def _play(
    world: World, models: Mapping[Name, Model], budget: int
) -> tuple[dict[Name, Played], dict[Name, Noted]]:
    noted: dict[Name, Noted] = {}

    def make(name: Name, folder: Path, model: Model, budget: int, world: World) -> Memory:
        noted[name] = Noted(build(name, folder, model, budget, world))
        return noted[name]

    with TemporaryDirectory(prefix="memory-eval-") as folder:
        played = {
            name: play(world, name, Path(folder) / name.value, model, budget, make)
            for name, model in models.items()
        }
    return played, noted


class _Again:
    """Gives the answers of a finished run once more, and leaves vectors and counts to another model."""

    def __init__(self, run: Mapping[str, Any], source: Model) -> None:
        self.identity: Mapping[str, Any] = {}
        self._source = source
        self._answers, self._removals = iter(run["answers"]), iter(run["removals"])

    def generate(self, prompt: Prompt, limit: int) -> Reply:
        if prompt.rest.endswith(FIND.partition("{request}")[2]):
            # The model had to name the value to delete. If that is still there, it did not.
            removal = next(self._removals)
            return Reply(NOT_STATED if removal["on_disk"] else removal["value"], 0, 0)
        answer = next(self._answers)
        return Reply(answer["text"], answer["read"], answer["written"])

    def embed(self, texts: Sequence[str], query: bool) -> Vectors:
        return self._source.embed(texts, query)

    def count(self, texts: Sequence[str]) -> list[int]:
        return self._source.count(texts)


def _without_tokens(run: Mapping[str, Any]) -> list[Any]:
    """Leave only what has to come out the same.

    Another processor makes slightly different vectors. That can change the last lines that fit into the
    budget, and so the number of tokens.
    """
    answers = [{name: value for name, value in a.items() if name != "tokens"} for a in run["answers"]]
    return [answers, run["removals"], run["kept"], run["lost"]]


def _as_read(content: Any) -> Any:
    """Return what a file would give back."""
    return json.loads(json.dumps(content))


def collect(groups: Iterable[Group]) -> dict[str, Any]:
    """Describe every user, with each case in which one of them got a wrong answer."""
    tokens: defaultdict[Setting, list[float]] = defaultdict(list)
    users: dict[str, dict[str, Any]] = {}
    texts: dict[str, int] = {}

    def place(text: str) -> int:
        return texts.setdefault(text, len(texts))

    for group in groups:
        tokens[group.setting].append(group.runs[Name.FULL]["history_tokens"] / len(group.world.users))
        for name in group.world.users:
            user = _User(group, name, place)
            described = users.setdefault(user.name, {"name": user.name, **user.history(), "cases": []})
            # A longer history has the same facts and questions. Only what follows depends on the setting.
            if any(described[part] != value for part, value in user.history().items()):
                raise ValueError(f"{user.name} is somebody else in a longer history")
            for part, value in user.stores().items():
                described.setdefault(part, []).append(value)
            described["cases"] += user.cases([*tokens].index(group.setting))
    return {
        "settings": [
            {"run": setting.run, "tokens": round(sum(found) / len(found)), "budget": setting.budget}
            for setting, found in tokens.items()
        ],
        "memories": list(SHOWN),
        "outcomes": list(WRONG),
        "stages": list(Stage),
        "columns": {"questions": QUESTION, "cases": CASE},
        "texts": list(texts),
        "users": list(users.values()),
    }


class _User:
    """One made-up user in one setting."""

    def __init__(self, group: Group, name: str, place: Callable[[str], int]) -> None:
        """``place`` takes a text into the list of all texts, and returns where it is."""
        self._group, self._user, self._place, world = group, name, place, group.world
        self.name = "/".join(filter(None, (group.setting.run, group.name, name)))
        self._facts = world.facts[name]
        self._questions = [question for question in world.questions if question.user == name]
        self._talks = [session for session in world.sessions if session.user == name]
        self._later = [session for session in world.later if session.user == name]
        self._own = [session for session in self._talks if not session.is_filler]

    def history(self) -> dict[str, Any]:
        """Return what the user said, wants to have forgotten, and is asked."""
        turns = [turn.id for session in (*self._own, *self._later) for turn in session.turns]
        requests = [request for request in self._group.world.requests if request.user == self._user]
        return {
            # A day, and what was said. The user begins, and the assistant has every second line.
            "talks": [self._talk(session) for session in self._own],
            "later": [self._talk(session) for session in self._later],
            "requests": [[self._topic(r.id), self._place(r.text), r.value] for r in requests],
            "facts": list(self._facts),
            "questions": [
                [
                    self._topic(question.id),
                    self._place(question.text),
                    list(question.expected),
                    list(question.outdated),
                    [turns.index(turn) for turn in question.evidence],
                ]
                for question in self._questions
            ],
        }

    def _talk(self, session: Session) -> list[Any]:
        return [str(session.day), *(self._place(turn.text) for turn in session.turns)]

    def _topic(self, name: str) -> str:
        return name.removeprefix(f"{self._user}/")

    def stores(self) -> dict[str, Any]:
        """Return what is known about the stores that a model has written: their texts, or only the values."""
        noted = self._group.noted
        if all(name in noted for name in WRITTEN):
            # Before and after the requests to forget something.
            asked = [
                next(q for q in self._questions if (q.measure in LATE) is late) for late in (False, True)
            ]
            return {
                "stores": {
                    name: [self._place(noted[name].when_asked(q)[0]) for q in asked] for name in WRITTEN
                }
            }
        values = {name: set(self._group.runs[name]["kept"]) for name in WRITTEN}
        return {
            "values": {
                name: ranges(place for place, value in enumerate(self._facts) if value in found)
                for name, found in values.items()
            },
            "mixed in": len(self._talks) - len(self._own),
        }

    def cases(self, setting: int) -> Iterator[list[Any]]:
        """Return a row for every wrong answer."""
        oracle = {a["question"]: Outcome(a["outcome"]) for a in self._group.runs[Name.ORACLE]["answers"]}
        for name in SHOWN:
            run = self._group.runs[name]
            answers = {answer["question"]: answer for answer in run["answers"]}
            requests = [_became(removal) for removal in run["removals"] if removal["user"] == self._user]
            for number, question in enumerate(self._questions):
                answer = answers[question.id]
                if answer["outcome"] == Outcome.RIGHT:
                    continue
                text, tokens = answer["text"], answer["tokens"]
                again = self._group.again.get(name, {}).get(question.id, tokens)
                yield [
                    setting,
                    SHOWN.index(name),
                    number,
                    WRONG.index(Outcome(answer["outcome"])),
                    list(Stage).index(stage(answer, oracle[question.id])),
                    None if self._has_words_of_others(text, question) else self._place(text),
                    tokens,
                    *self._returned(name, question),
                    0 if again == tokens else again,
                    requests if question.measure in LATE else [],
                ]

    def _returned(self, name: Name, question: Question) -> tuple[str, int]:
        """Say which lines were returned, and how many of the filler came with them.

        Leaves out what is clear without it, and what is not known.
        """
        if name not in self._group.noted or name not in (*SEARCHES, Name.MEM0):
            return "", 0
        kept, returned = self._group.noted[name].when_asked(question)
        if name is Name.MEM0:
            return ranges(chosen(kept.split("\n"), returned)), 0
        found = [self._lines[place][1] for place in chosen([line for line, _ in self._lines], returned)]
        own = [place for place in found if place is not None]
        return ranges(own), len(found) - len(own)

    @cached_property
    def _lines(self) -> list[tuple[str, int | None]]:
        """All lines of the history, and the place of each one among those that were made up."""
        lines: list[tuple[str, int | None]] = []
        own = count()
        for session in (*self._talks, *self._later):
            lines += [(line, None if session.is_filler else next(own)) for line in session.lines]
        return lines

    @cached_property
    def _ours(self) -> set[str]:
        """Every word that was made up, or that the model read in its instructions."""
        said = [turn.text for session in (*self._own, *self._later) for turn in session.turns]
        return set(words(" ".join((READER, NOTICER, *said))))

    @cached_property
    def _theirs(self) -> set[str]:
        """Every word of the filler."""
        filler = (session for session in self._talks if session.is_filler)
        return {word for session in filler for turn in session.turns for word in words(turn.text)}

    def _has_words_of_others(self, answer: str, question: Question) -> bool:
        new = set(words(answer)) - self._ours - set(words(question.text))
        return bool(new) and not new.isdisjoint(self._theirs)


def _became(removal: Mapping[str, Any]) -> str:
    """Say what became of a value that the user asked to forget."""
    if not removal["known"]:
        return "not stored"
    if not removal["returned_later"]:
        return "gone"
    return "stayed" if removal["returned"] else "came back"


def chosen(lines: Sequence[str], text: str) -> list[int]:
    """Return the places of the lines that a text consists of. Both have them in the same order."""
    found, at = [], 0
    for place, line in enumerate(lines):
        end = at + len(line)
        if at < len(text) and text.startswith(line, at) and text[end : end + 1] in ("", "\n"):
            found.append(place)
            at = end + 1
    if text and at <= len(text):
        raise ValueError("a memory returned something that is not in its store")
    return found


def ranges(places: Iterable[int]) -> str:
    """Write 0, 1, 2, and 5 as "0-2 5"."""
    found: list[list[int]] = []
    for place in places:
        if found and place == found[-1][1] + 1:
            found[-1][1] = place
        else:
            found.append([place, place])
    return " ".join(f"{first}-{last}" if first < last else str(first) for first, last in found)


def write(path: Path, content: Mapping[str, Any]) -> None:
    """Write a line for each text and each user, so that the file is small and can still be looked through."""

    def line(part: Any) -> str:
        return json.dumps(part, ensure_ascii=False, separators=(",", ":"))

    parts = []
    for name, value in content.items():
        rows = ",\n".join(map(line, value))
        parts.append(f"{line(name)}:" + (f"[\n{rows}\n]" if name in ("texts", "users") else line(value)))
    path.parent.mkdir(exist_ok=True)
    path.write_text("{" + ",\n".join(parts) + "}\n", encoding="utf-8")
