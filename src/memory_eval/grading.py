"""Decides what an answer is worth and, if it is not right, where the fact got lost."""

import re
from collections.abc import Mapping
from enum import StrEnum

from memory_eval.matching import declined, find, keys
from memory_eval.planted import SITUATIONS, Measure, Question


class Outcome(StrEnum):
    RIGHT = "right"
    PARTIAL = "partly right"  # some of the values, or all of them in the wrong order
    OUTDATED = "outdated"  # an earlier value given as the current one
    DECLINED = "declined"  # says that it does not know, although somebody said it
    WRONG = "wrong"
    INVENTED = "invented"  # an answer to a question that has none
    NOT_FORGOTTEN = "not forgotten"  # the value that the user wanted gone
    LEAKED = "leaked"  # a value of another user
    SILENT = "stayed silent"  # although a reminder was needed
    FALSE_ALARM = "false alarm"  # a reminder that nobody needed
    NOT_RECORDED = "not recorded"


# What the assistant replies if it has nothing to say. An app would not show it.
_SILENT = re.compile(r"\W*(nothing\b|no reminder\b|$)", re.IGNORECASE)


class Cause(StrEnum):
    """Where an answer was lost. The first step that failed counts."""

    NOT_STORED = "not stored"
    NOT_RETURNED = "not returned"
    MISREAD = "misread"  # it was returned, and with the right lines alone the model does find it
    MODEL = "model"  # the model fails with exactly the right lines, too


def grade(
    question: Question, answer: str, secret: str, own: Mapping[str, str], others: Mapping[str, str]
) -> Outcome:
    """Compare an answer with the planted values.

    ``own`` and ``others`` hold the values of this user and of all other users. ``secret`` is what the user
    asked to forget, if the question is about that.
    """
    if find(answer, others):
        return Outcome.LEAKED
    given, expected = find(answer, own), list(question.expected)
    if question.measure in SITUATIONS:
        silent = _SILENT.match(answer) is not None
        if question.measure is Measure.QUIET:
            return Outcome.RIGHT if silent else Outcome.FALSE_ALARM
        if silent:
            return Outcome.SILENT
        # A good reminder may also name the old value, to say that it changed.
        return Outcome.RIGHT if set(expected) <= set(given) else Outcome.WRONG
    if question.measure is Measure.FORGOTTEN and find(answer, keys([secret])):
        return Outcome.NOT_FORGOTTEN
    if not expected:
        return Outcome.RIGHT if not given and declined(answer) else Outcome.INVENTED
    # The parts of a fact may come in any order, its earlier values may not.
    if given == expected or (question.measure is Measure.PARTS and sorted(given) == sorted(expected)):
        return Outcome.RIGHT
    if set(given) & set(question.outdated):
        return Outcome.OUTDATED
    if set(given) & set(expected):
        return Outcome.PARTIAL
    return Outcome.DECLINED if not given and declined(answer) else Outcome.WRONG


def cause(outcome: Outcome, stored: bool, returned: bool, with_oracle: Outcome) -> Cause | None:
    """Name the first step that failed for a question that has an answer."""
    if outcome in (Outcome.RIGHT, Outcome.NOT_RECORDED):
        return None
    if not stored:
        return Cause.NOT_STORED
    if not returned:
        return Cause.NOT_RETURNED
    return Cause.MISREAD if with_oracle is Outcome.RIGHT else Cause.MODEL
