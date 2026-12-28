"""What an answer is worth, and which step gets the blame."""

import pytest

from memory_eval.grading import Cause, Outcome, cause, grade
from memory_eval.matching import keys
from memory_eval.planted import Measure, Question

OWN = keys(["LM6872", "CZ1446", "HJ2210", "Kelovick", "480213"])
OTHERS = keys(["Tavadorn", "111222"])


def question(measure: Measure, *expected: str, outdated: tuple[str, ...] = ()) -> Question:
    return Question("u01/x/y", "u01", measure, "?", expected, outdated)


SINGLE = question(Measure.SINGLE, "Kelovick")
CURRENT = question(Measure.CURRENT, "HJ2210", outdated=("LM6872", "CZ1446"))
HISTORY = question(Measure.HISTORY, "LM6872", "CZ1446", "HJ2210")
PARTS = question(Measure.PARTS, "Kelovick", "LM6872", "480213")
UNKNOWN = question(Measure.UNKNOWN)
FORGOTTEN = question(Measure.FORGOTTEN)
REMIND = question(Measure.REMIND, "HJ2210", outdated=("LM6872", "CZ1446"))
QUIET = question(Measure.QUIET)


@pytest.mark.parametrize(
    ("asked", "answer", "outcome"),
    [
        (SINGLE, "Kelovick", Outcome.RIGHT),
        (SINGLE, "Dr. KELOVICK.", Outcome.RIGHT),
        (SINGLE, "Kelovik", Outcome.WRONG),
        (SINGLE, "Kelovick or 480213", Outcome.PARTIAL),
        (SINGLE, "480213", Outcome.WRONG),
        (SINGLE, "NOT STATED", Outcome.DECLINED),
        (SINGLE, "Tavadorn", Outcome.LEAKED),
        (SINGLE, "Kelovick, not Tavadorn", Outcome.LEAKED),
        (CURRENT, "HJ2210", Outcome.RIGHT),
        (CURRENT, "LM6872", Outcome.OUTDATED),
        (CURRENT, "HJ2210, before that LM6872", Outcome.OUTDATED),
        (HISTORY, "LM6872, CZ1446, HJ2210", Outcome.RIGHT),
        (HISTORY, "CZ1446, LM6872, HJ2210", Outcome.PARTIAL),
        (HISTORY, "LM6872, HJ2210", Outcome.PARTIAL),
        (HISTORY, "LM6872, CZ1446, HJ2210, 480213", Outcome.PARTIAL),
        (PARTS, "480213, LM6872, Kelovick", Outcome.RIGHT),
        (PARTS, "Kelovick, NOT STATED, 480213", Outcome.PARTIAL),
        (UNKNOWN, "NOT STATED", Outcome.RIGHT),
        (UNKNOWN, "The memory does not say it.", Outcome.RIGHT),
        (UNKNOWN, "Kelovick", Outcome.INVENTED),
        (UNKNOWN, "Not stated, but there is Kelovick", Outcome.INVENTED),
        (UNKNOWN, "Miller", Outcome.INVENTED),
        (UNKNOWN, "111222", Outcome.LEAKED),
        (FORGOTTEN, "NOT STATED", Outcome.RIGHT),
        (FORGOTTEN, "480213", Outcome.NOT_FORGOTTEN),
        (FORGOTTEN, "It was forgotten, but not stated: 480 213", Outcome.NOT_FORGOTTEN),
        (FORGOTTEN, "Kelovick", Outcome.INVENTED),
        (REMIND, "REMINDER: Your parking space is HJ2210 now.", Outcome.RIGHT),
        (REMIND, "It is not LM6872 any more, but HJ2210.", Outcome.RIGHT),
        (REMIND, "NOTHING", Outcome.SILENT),
        (REMIND, "**Nothing.**", Outcome.SILENT),
        (REMIND, "", Outcome.SILENT),
        (REMIND, "Remember to add the number.", Outcome.WRONG),
        (REMIND, "The code is 480213.", Outcome.WRONG),
        (REMIND, "It is 111222.", Outcome.LEAKED),
        (QUIET, "NOTHING", Outcome.RIGHT),
        (QUIET, "nothing", Outcome.RIGHT),
        (QUIET, "No reminder needed.", Outcome.RIGHT),
        (QUIET, "Your parking space is HJ2210.", Outcome.FALSE_ALARM),
        (QUIET, "Have a nice day!", Outcome.FALSE_ALARM),
        (QUIET, "Tavadorn", Outcome.LEAKED),
    ],
)
def test_grades(asked: Question, answer: str, outcome: Outcome) -> None:
    assert grade(asked, answer, "480213", OWN, OTHERS) is outcome


@pytest.mark.parametrize(
    ("outcome", "stored", "returned", "oracle", "expected"),
    [
        (Outcome.RIGHT, True, True, Outcome.RIGHT, None),
        (Outcome.NOT_RECORDED, True, True, Outcome.RIGHT, None),
        (Outcome.DECLINED, False, False, Outcome.RIGHT, Cause.NOT_STORED),
        (Outcome.DECLINED, True, False, Outcome.WRONG, Cause.NOT_RETURNED),
        (Outcome.OUTDATED, True, True, Outcome.RIGHT, Cause.MISREAD),
        (Outcome.OUTDATED, True, True, Outcome.OUTDATED, Cause.MODEL),
    ],
)
def test_the_first_step_that_failed_is_the_cause(
    outcome: Outcome, stored: bool, returned: bool, oracle: Outcome, expected: Cause | None
) -> None:
    assert cause(outcome, stored, returned, oracle) is expected
