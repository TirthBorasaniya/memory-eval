"""Compares a run with the accepted one, and says what got worse."""

from collections.abc import Iterable, Mapping
from math import comb
from typing import Any, Final

from memory_eval.grading import Outcome
from memory_eval.planted import SITUATIONS, Measure

# Smaller drops pass.
POINTS: Final = 3
# How likely chance alone may make a drop in answers look this one-sided.
CHANCE: Final = 0.05
WITHOUT_ANSWER: Final = frozenset({Measure.UNKNOWN, Measure.FORGOTTEN})
GROUPS: Final[Mapping[str, frozenset[Measure]]] = {
    "questions with an answer": frozenset(Measure) - WITHOUT_ANSWER - SITUATIONS,
    "questions without an answer": WITHOUT_ANSWER,
    "situations that need a reminder": frozenset({Measure.REMIND}),
    "situations that need none": frozenset({Measure.QUIET}),
}
LEFTOVERS: Final = {
    "on_disk": "still in a file",
    "returned": "still returned",
    "on_disk_later": "in a file again after more conversations",
    "returned_later": "returned again after more conversations",
    "answered": "still given as an answer",
}


def problems(accepted: Mapping[str, Any], current: Mapping[str, Any]) -> list[str]:
    """Return one line for each reason to reject ``current``. Both are the ``memories`` of a results file.

    The rules differ in what they allow. A leak, or a value that outlives the request to forget it, may never
    be new. What the store keeps and returns comes out the same every time, so any drop of more than
    ``POINTS`` counts. Answers come from a model, which can change its mind without a reason, so there a drop
    also has to be more one-sided than chance would make it.
    """
    if gone := [name for name in accepted if name not in current]:
        return [f"{', '.join(gone)}: missing in this run"]
    found = [f"{name}: not in the accepted run, so record again" for name in current if name not in accepted]
    for name, old in accepted.items():
        new = current[name]
        if old["cases"]["answers"].keys() != new["cases"]["answers"].keys():
            found.append(f"{name}: the accepted run was asked other questions")
            continue
        for rule in (_not_recorded, _leaks, _leftovers, _over_budget, _facts, _answers):
            found += [f"{name}: {problem}" for problem in rule(old, new)]
    return found


def _not_recorded(old: Mapping[str, Any], new: Mapping[str, Any]) -> Iterable[str]:
    if missing := new["cases"]["not recorded"]:
        yield f"{len(missing)} replies are not recorded, so record again. The first one is for {missing[0]}"


def _leaks(old: Mapping[str, Any], new: Mapping[str, Any]) -> Iterable[str]:
    for question, answer in new["cases"]["answers"].items():
        before = old["cases"]["answers"][question]["leaked"]
        if values := [value for value in answer["leaked"] if value not in before]:
            yield f"{question} brought up {', '.join(values)} of another user"


def _leftovers(old: Mapping[str, Any], new: Mapping[str, Any]) -> Iterable[str]:
    for request, removal in new["cases"]["removals"].items():
        before = old["cases"]["removals"][request]
        for flag, meaning in LEFTOVERS.items():
            if removal[flag] and not before[flag]:
                yield f"{request} was to be forgotten, but {removal['value']} is {meaning}"


def _over_budget(old: Mapping[str, Any], new: Mapping[str, Any]) -> Iterable[str]:
    if questions := [q for q in new["cases"]["over budget"] if q not in old["cases"]["over budget"]]:
        yield f"returned more than the budget allows for {len(questions)} questions, such as {questions[0]}"


def _facts(old: Mapping[str, Any], new: Mapping[str, Any]) -> Iterable[str]:
    """What the store kept, what it still has after forgetting something else, and what it returned."""
    total = old["numbers"]["kept"][1]
    # With missing replies, the state of some memories is unknown. That is a reason to fail already.
    if new["numbers"]["kept"][1] == total:
        for what, before, after in (
            ("stored", _kept(old), _kept(new)),
            ("left after forgetting others", _left(old), _left(new)),
        ):
            drop = _points(before - after, total)
            if drop > POINTS:
                yield f"{after} of {total} facts were {what}, {drop:.1f} points less than before"
    earlier, now = _returned(old), _returned(new)
    both = [question for question in earlier if question in now]
    drop = _points(sum(earlier[q] for q in both) - sum(now[q] for q in both), len(both))
    if drop > POINTS:
        lost = next(question for question in both if earlier[question] and not now[question])
        yield f"the right lines were returned {drop:.1f} points less often, for example not for {lost}"


def _kept(run: Mapping[str, Any]) -> int:
    return len(run["cases"]["kept"])


def _left(run: Mapping[str, Any]) -> int:
    return _kept(run) - len(run["cases"]["lost"])


def _returned(run: Mapping[str, Any]) -> dict[str, bool]:
    answers = run["cases"]["answers"].items()
    return {question: answer["returned"] for question, answer in answers if answer["returned"] is not None}


def _answers(old: Mapping[str, Any], new: Mapping[str, Any]) -> Iterable[str]:
    for group, measures in GROUPS.items():
        pairs = []
        for question, answer in new["cases"]["answers"].items():
            before = old["cases"]["answers"][question]
            known = Outcome.NOT_RECORDED not in (before["outcome"], answer["outcome"])
            if known and answer["measure"] in measures:
                pairs.append((before["outcome"] == Outcome.RIGHT, answer["outcome"] == Outcome.RIGHT))
        losses, gains = pairs.count((True, False)), pairs.count((False, True))
        drop, chance = _points(losses - gains, len(pairs)), one_sided(losses, gains)
        if drop > POINTS and chance < CHANCE:
            yield (
                f"{group} went {drop:.1f} points down, {losses} got wrong and {gains} right."
                f" Chance does that in {chance:.1%} of cases"
            )


def _points(cases: int, total: int) -> float:
    return 100 * cases / total if total else 0.0


def one_sided(losses: int, gains: int) -> float:
    """How likely at least so many of all changes are losses, if a loss is as likely as a gain."""
    changes = losses + gains
    ways: int = sum(comb(changes, count) for count in range(losses, changes + 1))
    return ways / float(2**changes)
