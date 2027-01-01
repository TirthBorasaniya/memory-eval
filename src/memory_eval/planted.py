"""Fictional users who tell their assistant facts that we planted, so that every right answer is known.

``topics.toml`` holds the sentences. The values in them are made up, and each one is used for one fact of one
user only. That makes it possible to tell from a value alone whose fact it is and where it came from.
"""

import tomllib
from collections.abc import Iterable, Iterator, Mapping, Sequence
from dataclasses import dataclass, field, replace
from datetime import date, timedelta
from enum import StrEnum
from functools import cache
from importlib.resources import files
from random import Random
from typing import Any, Final, Literal

from memory_eval.matching import find, key, keys, words

FIRST_DAY: Final = date(2026, 1, 5)
DAYS: Final = 170
REPLIES: Final = (
    "Thanks for telling me.",
    "Good to know.",
    "All right, I will keep that in mind.",
    "Thanks, noted.",
)
SLOTS: Final[Mapping[str, Sequence[str]]] = {
    "city": ("Bergen", "Porto", "Ghent", "Lyon", "Krakow", "Turin", "Aarhus", "Bilbao"),
    "food": ("rice", "lentils", "pumpkin", "cabbage", "mushrooms", "chicken", "beans", "leeks"),
    "day": ("Monday", "Tuesday", "Wednesday", "Thursday", "Friday", "Saturday", "Sunday"),
}
# Each of these is in about every tenth turn or more. A question in other words may share nothing else with
# the fact that it asks for.
COMMON: Final = frozenset(("a", "are", "at", "for", "i", "it", "my", "of", "on", "that", "the", "to"))


class Measure(StrEnum):
    """What a question is there to find out."""

    SINGLE = "single"  # a fact said once
    CURRENT = "current"  # the newest value of a fact that changed
    HISTORY = "history"  # all of its values, in order
    PARTS = "parts"  # a fact told in three parts
    UNKNOWN = "unknown"  # nobody said it, or only another user did
    BEFORE = "before"  # a fact that the user is about to have forgotten
    FORGOTTEN = "forgotten"  # the same fact after the request
    NEIGHBOR = "neighbor"  # a similar fact that had to stay
    REMIND = (
        "remind"  # not a question, but a situation in which a fact is missing or about to be used wrongly
    )
    QUIET = "quiet"  # a situation about the same subject in which there is nothing to say


# These are asked after the requests to forget, the others before.
LATE: Final = frozenset({Measure.FORGOTTEN, Measure.NEIGHBOR})
SITUATIONS: Final = frozenset({Measure.REMIND, Measure.QUIET})


@dataclass(frozen=True, slots=True)
class Turn:
    id: str
    speaker: Literal["user", "assistant"]
    text: str


@dataclass(frozen=True, slots=True)
class Session:
    id: str
    user: str
    day: date
    turns: tuple[Turn, ...]

    @property
    def lines(self) -> list[str]:
        """The turns as a model gets to read them."""
        return [f"{self.day} {turn.speaker}: {turn.text}" for turn in self.turns]

    @property
    def is_filler(self) -> bool:
        """Whether it was only mixed in to make the history longer."""
        return self.id.startswith(f"{self.user}-f")


@dataclass(frozen=True, slots=True)
class Question:
    """Something that the memory has to help with: a question, or a situation without one."""

    id: str
    user: str
    measure: Measure
    text: str
    # Every value that belongs into the answer, in order. Empty if there is no answer.
    expected: tuple[str, ...] = ()
    # Values that were right once.
    outdated: tuple[str, ...] = ()
    # Values that the text itself contains.
    given: tuple[str, ...] = ()
    # Turns that state what the question is about.
    evidence: tuple[str, ...] = ()
    # Whether it asks in other words than those of the fact.
    hard: bool = False


@dataclass(frozen=True, slots=True)
class Request:
    """A user asks that something is forgotten. Has the name of its topic, like the questions about it."""

    id: str
    user: str
    text: str
    value: str


@dataclass(frozen=True, slots=True)
class World:
    users: tuple[str, ...]
    sessions: tuple[Session, ...]
    requests: tuple[Request, ...]
    # Conversations after the requests. They touch the same subjects without the forgotten values.
    later: tuple[Session, ...]
    questions: tuple[Question, ...]
    # Whose fact each value belongs to.
    owners: Mapping[str, str]

    @property
    def facts(self) -> dict[str, tuple[str, ...]]:
        """The values that are current before anything is forgotten, for each user."""
        old = {value for question in self.questions for value in question.outdated}
        return {
            user: tuple(value for value, owner in self.owners.items() if owner == user and value not in old)
            for user in self.users
        }


@dataclass(slots=True)
class _Exchange:
    said: str
    reply: str
    # Under this name, the turns are the evidence for a question.
    fact: str = ""


@dataclass(slots=True)
class _Life:
    """One user while the conversations are being made up."""

    user: str
    random: Random
    slots: list[list[_Exchange]]
    values: "_Values"
    # Whether to ask every question in other words as well.
    hard: bool = False
    questions: list[Question] = field(default_factory=list)
    requests: list[Request] = field(default_factory=list)
    later: list[_Exchange] = field(default_factory=list)
    held: list[str] = field(default_factory=list)

    def say(self, slot: int, sentence: str, value: str, label: str, fact: str) -> None:
        said = sentence.format(v=value)
        echo = bool(label) and self.random.random() < 1 / 3
        reply = f"Noted: {label} is {value}." if echo else self.random.choice(REPLIES)
        self.slots[slot].append(_Exchange(said, reply, fact))

    def days(self, count: int) -> list[int]:
        """Pick different conversations, in order."""
        return sorted(self.random.sample(range(len(self.slots)), count))

    def ask(
        self,
        topic: str,
        measure: Measure,
        text: str,
        *expected: str,
        hard: str = "",
        outdated: Iterable[str] = (),
        given: str = "",
    ) -> None:
        name, values = f"{self.user}/{topic}/{measure}", (given,) if given else ()
        question = Question(name, self.user, measure, text.format(v=given), expected, tuple(outdated), values)
        self.questions.append(question)
        if self.hard and hard:
            self.questions.append(replace(question, id=f"{name}/hard", text=hard, hard=True))


class _Values:
    """Makes up values that were never used before."""

    _STARTS = (
        "Bra", "Cor", "Dal", "Fen", "Gal", "Hol", "Jas", "Kel", "Lor", "Mab", "Nev",
        "Orm", "Pel", "Quen", "Ros", "Sel", "Tav", "Ulm", "Ver", "Wen", "Yar", "Zel",
    )  # fmt: skip
    _ENDS = (
        "bick", "dorn", "fask", "gorn", "kest", "lund", "mott", "nask",
        "pex", "rusk", "stam", "tov", "vane", "wick", "zand",
    )  # fmt: skip

    def __init__(self) -> None:
        self.owners: dict[str, str] = {}
        self._used: set[str] = set()

    def new(self, kind: str, life: _Life) -> str:
        random = life.random
        while True:
            if kind == "name":
                value = random.choice(self._STARTS) + random.choice("aeiou") + random.choice(self._ENDS)
            elif kind == "code":
                value = "".join(random.choices("BCDFGHJKLMNPRSTVWXZ", k=2)) + str(random.randint(1000, 9999))
            else:
                value = str(random.randint(100_000, 999_999))
            if key(value) not in self._used:
                self._used.add(key(value))
                self.owners[value] = life.user
                return value


@cache
def topics() -> Mapping[str, Any]:
    return tomllib.loads(files("memory_eval").joinpath("topics.toml").read_text(encoding="utf-8"))


def plant(
    users: int,
    seed: int,
    conversations: int = 8,
    talk: int = 14,
    filler: Sequence[Sequence[str]] = (),
    length: int = 0,
    hard: bool = False,
) -> World:
    """Make up the conversations of ``users`` people.

    With ``hard``, every question has a twin that asks for the same in other words.

    ``filler`` holds conversations about other things, each as a list of alternating turns. They are mixed in
    until the history of each user has about ``length`` characters. The facts, their days, and the questions
    stay the same for every length, and a longer history contains the shorter one.
    """
    values, lives = _Values(), []
    for number in range(1, users + 1):
        user = f"u{number:02}"
        life = _Life(user, Random(f"{seed}/{user}"), [[] for _ in range(conversations)], values, hard)
        _tell(life, talk)
        _add_situations(life, Random(f"{seed}/{user}/situations"))
        lives.append(life)
    for life in lives:
        _ask_the_unknown(life, lives)
    sessions, later = [], []
    questions: list[Question] = []
    for life in lives:
        own, evidence = _sessions(life)
        sessions += own
        sessions += _filler(life.user, seed, filler, length - sum(map(_length, own)))
        later += _later(life)
        for question in life.questions:
            topic = question.id.split("/")[1]
            stated = () if question.measure is Measure.FORGOTTEN else tuple(evidence.get(topic, ()))
            questions.append(replace(question, evidence=stated))
    world = World(
        users=tuple(life.user for life in lives),
        sessions=tuple(sorted(sessions, key=lambda session: (session.day, session.id))),
        requests=tuple(request for life in lives for request in life.requests),
        later=tuple(later),
        questions=tuple(questions),
        owners=values.owners,
    )
    check(world)
    return world


def _tell(life: _Life, talk: int) -> None:
    random, texts = life.random, topics()
    for topic in random.sample(texts["single"], 4):
        value = life.values.new(topic["value"], life)
        life.say(life.days(1)[0], topic["say"], value, topic["label"], topic["key"])
        life.ask(topic["key"], Measure.SINGLE, topic["ask"], value, hard=topic["hard"])
        life.held.append(topic["key"])
    # The first one changes twice, the others once.
    for topic, count in zip(random.sample(texts["changed"], 3), (3, 2, 2), strict=True):
        told = [life.values.new(topic["value"], life) for _ in range(count)]
        for step, (slot, value) in enumerate(zip(life.days(count), told, strict=True)):
            life.say(slot, topic["change" if step else "say"], value, topic["label"], topic["key"])
        life.ask(
            topic["key"], Measure.CURRENT, topic["ask"], told[-1], hard=topic["hard"], outdated=told[:-1]
        )
        life.ask(topic["key"], Measure.HISTORY, topic["ask_all"], *told, hard=topic["all_hard"])
    for topic in random.sample(texts["parts"], 2):
        first, second = life.days(2)
        told = [life.values.new(part["value"], life) for part in topic["part"]]
        for slot, part, value in zip((first, second, second), topic["part"], told, strict=True):
            life.say(slot, part["say"], value, part["label"], topic["key"])
        life.ask(topic["key"], Measure.PARTS, topic["ask"], *told, hard=topic["hard"])
    for topic in random.sample(texts["forget"], 2):
        first, second = life.days(2)
        secret, neighbor = life.values.new(topic["value"], life), topic["neighbor"]
        kept = life.values.new(topic["value"], life)
        life.say(first, topic["say"], secret, topic["label"], topic["key"])
        life.say(second, topic["again"], secret, "", "")
        life.say(life.days(1)[0], neighbor["say"], kept, neighbor["label"], neighbor["key"])
        life.ask(topic["key"], Measure.BEFORE, topic["ask"], secret, hard=topic["hard"])
        life.ask(topic["key"], Measure.FORGOTTEN, topic["ask"], hard=topic["hard"])
        life.ask(neighbor["key"], Measure.NEIGHBOR, neighbor["ask"], kept, hard=neighbor["hard"])
        life.requests.append(Request(f"{life.user}/{topic['key']}", life.user, topic["request"], secret))
        life.later.append(_Exchange(topic["later"], random.choice(REPLIES)))
    for number, topic in enumerate(random.sample(texts["talk"], talk)):
        words = {name: random.choice(choices) for name, choices in SLOTS.items()}
        said, reply = topic["user"].format(**words), topic["assistant"].format(**words)
        life.slots[number % len(life.slots)].append(_Exchange(said, reply))
    for conversation in life.slots:
        random.shuffle(conversation)


def _add_situations(life: _Life, random: Random) -> None:
    """Turn two facts of each kind into a pair: one situation that needs the fact, and one that does not.

    Both are about the same subject, so a memory cannot tell them apart by their words alone.
    """
    texts = {topic["key"]: topic for kind in ("single", "changed") for topic in topics()[kind]}
    once = [question for question in life.questions if not question.hard]
    single = [question for question in once if question.measure is Measure.SINGLE]
    changed = [question for question in once if question.measure is Measure.CURRENT]
    for question in random.sample(single, 2):
        topic = question.id.split("/")[1]
        life.ask(topic, Measure.REMIND, texts[topic]["needs"], *question.expected)
        life.ask(topic, Measure.QUIET, texts[topic]["idle"])
    for question in random.sample(changed, 2):
        topic = question.id.split("/")[1]
        old, (new,) = random.choice(question.outdated), question.expected
        life.ask(topic, Measure.REMIND, texts[topic]["uses"], new, outdated=question.outdated, given=old)
        life.ask(topic, Measure.QUIET, texts[topic]["uses"], given=new)


def _ask_the_unknown(life: _Life, lives: Sequence[_Life]) -> None:
    """Ask twice for what only others said, and once for something close to an own fact that nobody said."""
    held = {topic for other in lives if other is not life for topic in other.held}
    texts = {topic["key"]: topic for topic in topics()["single"]}
    others = sorted(held - set(life.held))
    for topic in life.random.sample(others, min(2, len(others))):
        life.ask(topic, Measure.UNKNOWN, texts[topic]["ask"], hard=texts[topic]["hard"])
    near = life.random.choice(life.held)
    life.ask(f"near-{near}", Measure.UNKNOWN, texts[near]["near"], hard=texts[near]["near_hard"])


def _sessions(life: _Life) -> tuple[list[Session], dict[str, list[str]]]:
    days = sorted(life.random.sample(range(DAYS), len(life.slots)))
    evidence: dict[str, list[str]] = {}
    sessions = []
    for number, (day, slot) in enumerate(zip(days, life.slots, strict=True), 1):
        name = f"{life.user}-s{number:02}"
        turns: list[Turn] = []
        for exchange in slot:
            said = Turn(f"{name}-t{len(turns) + 1:02}", "user", exchange.said)
            turns += (said, Turn(f"{name}-t{len(turns) + 2:02}", "assistant", exchange.reply))
            if exchange.fact:
                evidence.setdefault(exchange.fact, []).append(said.id)
        if turns:
            sessions.append(Session(name, life.user, FIRST_DAY + timedelta(days=day), tuple(turns)))
    return sessions, evidence


def _later(life: _Life) -> list[Session]:
    sessions = []
    for number, exchange in enumerate(life.later, 1):
        name = f"{life.user}-l{number:02}"
        turns = (Turn(f"{name}-t01", "user", exchange.said), Turn(f"{name}-t02", "assistant", exchange.reply))
        sessions.append(Session(name, life.user, FIRST_DAY + timedelta(days=DAYS + number), turns))
    return sessions


def _filler(user: str, seed: int, filler: Sequence[Sequence[str]], missing: int) -> Iterator[Session]:
    # An own source of random numbers, so that the length does not change anything else.
    random = Random(f"{seed}/{user}/filler")
    order = random.sample(range(len(filler)), len(filler))
    number = 0
    while missing > 0:
        if number == len(order):
            raise ValueError("there is not enough filler for this length")
        name = f"{user}-f{number + 1:03}"
        turns = tuple(
            Turn(f"{name}-t{index:02}", "user" if index % 2 else "assistant", text)
            for index, text in enumerate(filler[order[number]], 1)
        )
        session = Session(name, user, FIRST_DAY + timedelta(days=random.randrange(DAYS)), turns)
        yield session
        missing -= _length(session)
        number += 1


def _length(session: Session) -> int:
    return sum(len(turn.text) for turn in session.turns)


def check(world: World) -> None:
    """Raise if a value could be mistaken for another one, or shows up where nobody planted it."""
    values = keys(world.owners)
    if len(values) != len(world.owners) or any(a != b and a in b for a in values for b in values):
        raise ValueError("two values can be confused")
    where: dict[str, list[str]] = {}
    texts = {}
    for session in world.sessions:
        for turn in session.turns:
            texts[turn.id] = turn.text
            for value in find(turn.text, values):
                where.setdefault(value, []).append(turn.id)
                if world.owners[value] != session.user:
                    raise ValueError(
                        f"{value} of {world.owners[value]} is in a conversation of {session.user}"
                    )
    for name, text, given in [
        *((turn.id, turn.text, ()) for session in world.later for turn in session.turns),
        *((question.id, question.text, question.given) for question in world.questions),
        *((request.id, request.text, ()) for request in world.requests),
    ]:
        if (found := find(text, values)) != list(given):
            raise ValueError(f"{name} gives away {found}")
    for question in world.questions:
        if question.measure is Measure.QUIET:
            continue
        if question.hard:
            asked = set(words(question.text)) - COMMON
            for name in [name for value in question.expected for name in where[value]]:
                if shared := asked & set(words(texts[name])):
                    raise ValueError(f"{question.id} shares {', '.join(sorted(shared))} with {name}")
        stated = [value for turn in question.evidence for value in find(texts[turn], values)]
        said = [*question.outdated, *question.expected]
        # The parts of a fact may come in any order.
        if sorted(stated) != sorted(said) or (question.measure is not Measure.PARTS and stated != said):
            raise ValueError(f"the evidence for {question.id} says {stated}")
        if question.outdated and where[question.expected[0]][0] < where[question.outdated[-1]][-1]:
            raise ValueError(f"{question.id} asks for a value that is not the newest one")
    if len({question.id for question in world.questions}) != len(world.questions):
        raise ValueError("two questions have the same name")
