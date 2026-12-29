"""Plays the conversations to a memory, asks the questions, and notes what happened to every fact."""

from collections.abc import Callable, Iterable, Mapping
from dataclasses import dataclass, field, replace
from pathlib import Path

from memory_eval.grading import Cause, Outcome, cause, grade
from memory_eval.matching import find, keys, on_disk
from memory_eval.memories import WITHOUT_BUDGET, Memory, Name, build
from memory_eval.model import Metered, Model, NotRecorded
from memory_eval.planted import LATE, SITUATIONS, Measure, Question, Session, World
from memory_eval.prompts import ask, notice


@dataclass(frozen=True, slots=True)
class Answer:
    """What happened to one question, or in one situation."""

    question: str
    user: str
    measure: Measure
    outcome: Outcome
    # Whether the store and the returned text contain all expected values. None if there are none.
    stored: bool | None = None
    returned: bool | None = None
    # Values of other users in the returned text or in the answer.
    leaked: tuple[str, ...] = ()
    # Length of the returned text, and of all that the model read and wrote.
    tokens: int = 0
    read: int = 0
    written: int = 0
    text: str = ""
    cause: Cause | None = None

    @property
    def hard(self) -> bool:
        """Whether the question was asked in other words than those of the fact."""
        return self.question.endswith("/hard")


@dataclass(slots=True)
class Removal:
    """What was left of a value after its user asked to forget it, at once and after more conversations."""

    request: str
    user: str
    value: str
    # Whether the memory still had it before the request.
    known: bool = False
    on_disk: bool = False
    returned: bool = False
    on_disk_later: bool = False
    returned_later: bool = False
    answered: bool = False


@dataclass(slots=True)
class Played:
    memory: Name
    answers: list[Answer] = field(default_factory=list)
    removals: list[Removal] = field(default_factory=list)
    # All current values before anything is forgotten, and those that are in the store.
    facts: list[str] = field(default_factory=list)
    kept: list[str] = field(default_factory=list)
    # Other values that were gone after the requests to forget something.
    lost: list[str] = field(default_factory=list)
    history_tokens: int = 0
    stored_tokens: int = 0
    # Tokens that the model read and wrote to keep the memory up to date.
    upkeep_read: int = 0
    upkeep_written: int = 0
    over_budget: list[str] = field(default_factory=list)
    not_recorded: list[str] = field(default_factory=list)


def play(
    world: World, name: Name, folder: Path, model: Model, budget: int, make: "Make | None" = None
) -> Played:
    """Take one memory through all conversations, questions, and requests.

    If a reply is missing in a recording, everything about the user concerned that depends on it is left out
    and noted. What can be checked without a model is still checked.
    """
    return _Run(world, name, folder, model, budget, make or build).all()


type Make = Callable[[Name, Path, Model, int, World], Memory]


class _Run:
    def __init__(self, world: World, name: Name, folder: Path, model: Model, budget: int, make: Make) -> None:
        self._world, self._folder, self._model, self._budget = world, folder, model, budget
        # Counts only what the memory itself uses.
        self._meter = Metered(model)
        self._memory = make(name, folder, self._meter, budget, world)
        self._played = Played(name)
        self._own = {
            user: keys(value for value, owner in world.owners.items() if owner == user)
            for user in world.users
        }
        self._others = {
            user: keys(value for value, owner in world.owners.items() if owner != user)
            for user in world.users
        }
        # Users whose memory is in an unknown state, because a reply that went into it is missing.
        self._broken: set[str] = set()

    def all(self) -> Played:
        world, played = self._world, self._played
        self._write(world.sessions)
        self._measure_the_store()
        self._ask(question for question in world.questions if question.measure not in LATE)
        before = {user: self._stored_values(user) for user in world.users}
        played.removals = [
            Removal(request.id, request.user, request.value, request.value in before[request.user])
            for request in world.requests
        ]
        for request in world.requests:
            self._try(request.user, f"{request.id}/request", self._memory.forget, request.user, request.text)
        self._look_for_leftovers(later=False)
        wanted = {request.value for request in world.requests}
        for user in world.users:
            if user not in self._broken:
                after = self._stored_values(user)
                played.lost += [value for value in before[user] if value not in after and value not in wanted]
        self._write(world.later)
        self._look_for_leftovers(later=True)
        self._ask(question for question in world.questions if question.measure in LATE)
        for removal in played.removals:
            removal.answered = any(
                answer.outcome is Outcome.NOT_FORGOTTEN
                for answer in played.answers
                if _about(answer.question) == removal.request
            )
        played.upkeep_read, played.upkeep_written = self._meter.read, self._meter.written
        self._memory.close()
        return played

    def _write(self, sessions: Iterable[Session]) -> None:
        for session in sessions:
            self._try(session.user, session.id, self._memory.write, session)

    def _try[**P](
        self, user: str, what: str, step: Callable[P, None], *args: P.args, **kwargs: P.kwargs
    ) -> None:
        if user in self._broken:
            return
        try:
            step(*args, **kwargs)
        except NotRecorded as missing:
            self._broken.add(user)
            self._played.not_recorded.append(f"{what}: {missing}")

    def _stored_values(self, user: str) -> list[str]:
        return find(self._memory.stored(user), self._own[user])

    def _measure_the_store(self) -> None:
        played, model = self._played, self._model
        for user, facts in self._world.facts.items():
            if user in self._broken:
                continue
            stored = self._stored_values(user)
            played.facts += facts
            played.kept += [value for value in facts if value in stored]
            sessions = [session for session in self._world.sessions if session.user == user]
            history = "\n".join(line for session in sessions for line in session.lines)
            try:
                said, kept = model.count([history, self._memory.stored(user)])
            except NotRecorded as missing:
                played.not_recorded.append(f"{user}, size of the store: {missing}")
            else:
                played.history_tokens += said
                played.stored_tokens += kept

    def _look_for_leftovers(self, later: bool) -> None:
        questions = [question for question in self._world.questions if question.measure is Measure.FORGOTTEN]
        files = on_disk(self._folder, [removal.value for removal in self._played.removals])
        for removal in self._played.removals:
            if removal.user in self._broken:
                continue
            about = [question for question in questions if _about(question.id) == removal.request]
            try:
                returned = [self._memory.recall(removal.user, question.text) for question in about]
            except NotRecorded as missing:
                self._played.not_recorded.append(f"{about[0].id}: {missing}")
                continue
            left = any(find(text, keys([removal.value])) for text in returned)
            if later:
                removal.on_disk_later, removal.returned_later = removal.value in files, left
            else:
                removal.on_disk, removal.returned = removal.value in files, left

    def _ask(self, questions: Iterable[Question]) -> None:
        secrets = {request.id: request.value for request in self._world.requests}
        for question in questions:
            self._played.answers.append(self._answer(question, secrets.get(_about(question.id), "")))

    def _answer(self, question: Question, secret: str) -> Answer:
        user, own, others = question.user, self._own[question.user], self._others[question.user]
        answer = Answer(question.id, user, question.measure, Outcome.NOT_RECORDED)
        if user in self._broken:
            return answer
        try:
            memory = self._memory.recall(user, question.text)
        except NotRecorded as missing:
            self._played.not_recorded.append(f"{question.id}: {missing}")
            return answer
        leaked = find(memory, others)
        if question.expected:
            stored, returned = self._stored_values(user), find(memory, own)
            answer = replace(
                answer,
                stored=set(question.expected) <= set(stored),
                returned=set(question.expected) <= set(returned),
            )
        answer = replace(answer, leaked=tuple(leaked))
        try:
            tokens = self._model.count([memory])[0] if memory else 0
            if tokens > self._budget and self._played.memory not in WITHOUT_BUDGET:
                self._played.over_budget.append(question.id)
            react = notice if question.measure in SITUATIONS else ask
            reply = react(self._model, memory, question.text)
        except NotRecorded as missing:
            self._played.not_recorded.append(f"{question.id}: {missing}")
            return answer
        return replace(
            answer,
            outcome=grade(question, reply.text, secret, own, others),
            leaked=tuple(dict.fromkeys([*leaked, *find(reply.text, others)])),
            tokens=tokens,
            read=reply.read,
            written=reply.written,
            text=reply.text.strip(),
        )


def _about(question: str) -> str:
    """Return the user and the topic of a question. A request about the same fact has this name."""
    user, topic, *_ = question.split("/")
    return f"{user}/{topic}"


def explain(played: Mapping[Name, Played]) -> None:
    """Add to every wrong answer where the fact got lost. Needs what the oracle made of the same questions."""
    oracle = {answer.question: answer.outcome for answer in played[Name.ORACLE].answers}
    for run in played.values():
        run.answers = [
            replace(
                answer,
                cause=cause(answer.outcome, answer.stored, bool(answer.returned), oracle[answer.question])
                if answer.stored is not None
                else None,
            )
            for answer in run.answers
        ]
