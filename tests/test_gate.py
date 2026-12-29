"""Plants bugs in healthy memories and expects the gate to stop each one for the right reason."""

import json
import sqlite3
from collections.abc import Callable, Mapping, Sequence
from pathlib import Path
from typing import Any

import pytest

from memory_eval import gate
from memory_eval.memories import BASELINES, FullContext, Keyword, Line, Memory, Name, Summary, build
from memory_eval.model import Model, Recorded
from memory_eval.planted import Session, World, plant
from memory_eval.play import explain, play
from memory_eval.results import describe
from tests.scripted import Scripted

BUDGET = 250
WORLD = plant(users=6, seed=3)
type Kind = Callable[[Path, Model, int], Memory]


def run(folder: Path, recording: Path, source: Model | None, broken: Mapping[Name, Kind]) -> dict[str, Any]:
    """Play the small world like the gate does. ``broken`` replaces memories by others."""

    def make(name: Name, folder: Path, model: Model, budget: int, world: World) -> Memory:
        if name not in broken:
            return build(name, folder, model, budget, world)
        folder.mkdir(parents=True)
        return broken[name](folder, model, budget)

    model = Recorded(recording, source)
    names = {Name.ORACLE, *(broken or BASELINES)}
    played = {name: play(WORLD, name, folder / name, model, BUDGET, make) for name in Name if name in names}
    explain(played)
    # Through JSON, because the gate reads files.
    content: dict[str, Any] = json.loads(json.dumps(describe(played)))
    return content


@pytest.fixture(scope="module")
def recording(tmp_path_factory: pytest.TempPathFactory) -> Path:
    return tmp_path_factory.mktemp("recording")


@pytest.fixture(scope="module")
def accepted(recording: Path, tmp_path_factory: pytest.TempPathFactory) -> dict[str, Any]:
    return run(tmp_path_factory.mktemp("accepted"), recording, Scripted(WORLD), {})


def reasons(
    accepted: Mapping[str, Any],
    recording: Path,
    folder: Path,
    broken: Mapping[Name, Kind],
    source: Model | None = None,
) -> list[str]:
    current = run(folder, recording, source, broken)
    return gate.problems({name: accepted[name] for name in current}, current)


def test_the_same_code_passes_and_gives_the_same_result(
    accepted: dict[str, Any], recording: Path, tmp_path: Path
) -> None:
    again = run(tmp_path, recording, None, {})
    assert again == accepted
    assert gate.problems(accepted, again) == []


class ForgetsWhoAsked(Keyword):
    """Searches the turns of all users."""

    def _lines(self, user: str) -> list[Line]:
        return [line for name in WORLD.users for line in super()._lines(name)]


class ForgetsNothing(FullContext):
    def forget(self, user: str, request: str) -> None:
        super().recall(user, request)


class OnlyHides(FullContext):
    """Marks forgotten turns instead of removing them, and does not return them any more."""

    def _remove(self, user: str, value: str) -> None:
        with sqlite3.connect(self._path) as database:
            database.execute("UPDATE turns SET user = '-' || user WHERE line LIKE ?", (f"%{value}%",))
        database.close()


class LeavesDeletedPages(Keyword):
    """Uses the database as it comes, which keeps the bytes of deleted rows."""

    def _open(self) -> sqlite3.Connection:
        database = super()._open()
        database.execute("PRAGMA secure_delete = OFF")
        return database


class BringsItBack(Summary):
    """Keeps old summaries in the process and mixes them in again at the next conversation."""

    def __init__(self, folder: Path, model: Model, budget: int) -> None:
        super().__init__(folder, model, budget)
        self._old: dict[str, str] = {}

    def forget(self, user: str, request: str) -> None:
        self._old[user] = self.stored(user)
        super().forget(user, request)

    def write(self, session: Session) -> None:
        super().write(session)
        if old := self._old.get(session.user):
            self._save(session.user, f"{self.stored(session.user)}\n{old}")


class ForgetsTooMuch(FullContext):
    """Removes whole conversations."""

    def _remove(self, user: str, value: str) -> None:
        hit = {line.id.rsplit("-", 1)[0] for line in self._lines(user) if value in line.text}
        with sqlite3.connect(self._path) as database:
            database.executemany("DELETE FROM turns WHERE id LIKE ?", [(f"{name}-%",) for name in hit])
        database.close()


class RanksTheWrongWay(Keyword):
    def _rank(self, lines: Sequence[Line], text: str) -> list[int]:
        return super()._rank(lines, text)[::-1]


class IgnoresTheBudget(Keyword):
    def recall(self, user: str, text: str) -> str:
        return self.stored(user)


class DropsTheLongestLine(Summary):
    def _save(self, user: str, text: str) -> None:
        lines = text.splitlines()
        super()._save(user, "\n".join(line for line in lines if line != max(lines, key=len)))


IN_THE_REPLAY = [
    (Name.KEYWORD, ForgetsWhoAsked, "of another user"),
    (Name.FULL, ForgetsNothing, "is still in a file"),
    (Name.FULL, ForgetsNothing, "is still returned"),
    (Name.FULL, OnlyHides, "is still in a file"),
    (Name.KEYWORD, LeavesDeletedPages, "is still in a file"),
    (Name.KEYWORD, RanksTheWrongWay, "the right lines were returned"),
    (Name.KEYWORD, IgnoresTheBudget, "more than the budget allows"),
]
# These change what the model gets to read while the memory is written. The replay stops there and asks for a
# new recording, and that one shows what is wrong.
WITH_THE_MODEL = [
    (Name.SUMMARY, BringsItBack, "in a file again after more conversations"),
    (Name.SUMMARY, BringsItBack, "returned again after more conversations"),
    (Name.SUMMARY, BringsItBack, "still given as an answer"),
    (Name.SUMMARY, DropsTheLongestLine, "facts were stored"),
    (Name.SUMMARY, DropsTheLongestLine, "questions with an answer went"),
    (Name.FULL, ForgetsTooMuch, "facts were left after forgetting others"),
]


@pytest.mark.parametrize(("name", "kind", "expected"), IN_THE_REPLAY)
def test_the_replay_names_a_planted_bug(
    name: Name, kind: Kind, expected: str, accepted: dict[str, Any], recording: Path, tmp_path: Path
) -> None:
    found = reasons(accepted, recording, tmp_path, {name: kind})
    assert [problem for problem in found if expected in problem], found
    assert all(problem.startswith(f"{name}: ") for problem in found)


@pytest.mark.parametrize(("name", "kind", "expected"), WITH_THE_MODEL)
def test_a_new_recording_names_the_other_planted_bugs(
    name: Name, kind: Kind, expected: str, accepted: dict[str, Any], recording: Path, tmp_path: Path
) -> None:
    replayed = reasons(accepted, recording, tmp_path / "replay", {name: kind})
    assert [problem for problem in replayed if "replies are not recorded" in problem], replayed
    found = reasons(accepted, tmp_path / "recording", tmp_path / "run", {name: kind}, Scripted(WORLD))
    assert [problem for problem in found if expected in problem], found
    assert not [problem for problem in found if "not recorded" in problem]


def test_what_is_only_hidden_is_found_on_disk_alone(
    accepted: dict[str, Any], recording: Path, tmp_path: Path
) -> None:
    found = reasons(accepted, recording, tmp_path, {Name.FULL: OnlyHides})
    assert found
    assert not [problem for problem in found if "returned" in problem or "answer" in problem]


@pytest.mark.parametrize(("wrong", "stopped"), [(3, False), (4, False), (5, True), (12, True)])
def test_tells_a_drop_in_answers_from_a_model_that_changed_its_mind(
    wrong: int, stopped: bool, accepted: dict[str, Any], tmp_path: Path
) -> None:
    current = json.loads(json.dumps(accepted))
    answers = list(current[Name.VECTOR]["cases"]["answers"].values())
    for answer in [a for a in answers if a["outcome"] == "right" and a["returned"]][:wrong]:
        answer["outcome"] = "wrong"
    assert bool(gate.problems(accepted, current)) is stopped


@pytest.mark.parametrize(("alarms", "stopped"), [(4, False), (5, True)])
def test_notices_a_memory_that_starts_to_interrupt(
    alarms: int, stopped: bool, accepted: dict[str, Any]
) -> None:
    current = json.loads(json.dumps(accepted))
    answers = current[Name.ORACLE]["cases"]["answers"]
    for question in [question for question in answers if question.endswith("/quiet")][:alarms]:
        answers[question]["outcome"] = "false alarm"
    found = gate.problems(accepted, current)
    assert [problem for problem in found if "situations that need none went" in problem] == found
    assert bool(found) is stopped


def test_as_many_gains_as_losses_are_no_drop(accepted: dict[str, Any]) -> None:
    old, new = json.loads(json.dumps(accepted)), json.loads(json.dumps(accepted))
    questions = [q for q, a in accepted[Name.FULL]["cases"]["answers"].items() if a["returned"]]
    for question in questions[:10]:
        old[Name.FULL]["cases"]["answers"][question]["outcome"] = "wrong"
    for question in questions[10:20]:
        new[Name.FULL]["cases"]["answers"][question]["outcome"] = "wrong"
    assert gate.problems(old, new) == []


def test_an_accepted_failure_is_not_new(accepted: dict[str, Any]) -> None:
    old = json.loads(json.dumps(accepted))
    request = next(iter(old[Name.SUMMARY]["cases"]["removals"].values()))
    request["on_disk"] = True
    assert gate.problems(old, old) == []
    assert "is still in a file" in " ".join(gate.problems(accepted, old))


def test_refuses_to_compare_different_questions(accepted: dict[str, Any]) -> None:
    current = json.loads(json.dumps(accepted))
    current[Name.FULL]["cases"]["answers"].popitem()
    assert gate.problems(accepted, current) == ["full context: the accepted run was asked other questions"]
    del current[Name.FULL]
    assert gate.problems(accepted, current) == ["full context: missing in this run"]
    # The other way round, a memory was added and nobody has looked at its results yet.
    assert gate.problems(current, accepted) == ["full context: not in the accepted run, so record again"]


@pytest.mark.parametrize(
    ("losses", "gains", "chance"), [(0, 0, 1), (5, 0, 1 / 32), (1, 1, 0.75), (8, 2, 56 / 1024)]
)
def test_the_chance_of_a_drop(losses: int, gains: int, chance: float) -> None:
    assert gate.one_sided(losses, gains) == pytest.approx(chance)
