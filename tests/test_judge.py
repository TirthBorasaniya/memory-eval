"""Which answers a person labels, what a judge is told, and how the two are compared."""

import json
from collections import Counter
from collections.abc import Mapping, Sequence
from datetime import date

import pytest

from memory_eval.judge import (
    CHOOSE,
    LABELS,
    LOCOMO,
    LONGMEMEVAL,
    RULES,
    TEST,
    Case,
    Label,
    assess,
    cases,
    draw,
    interval,
    prompt,
    verdict,
)
from memory_eval.public import Open

RIGHT, WRONG, UNCLEAR = Label.RIGHT, Label.WRONG, Label.UNCLEAR
# How the two candidates mark their thoughts and their answer.
GPT_OSS = "<|channel|>analysis<|message|>{}<|end|><|start|>assistant<|channel|>final<|message|>{}<|return|>"
GEMMA = "<|channel>thought\n{}\n<channel|>{}<turn|>"


def question(name: str, answer: str = "a red kite") -> Open:
    return Open(name, "u", "kind", f"What did I buy, {name}?", answer, date(2024, 1, 12), ())


def unit(data: str, memory: str, *runs: Mapping[str, str]) -> str:
    """Write the line of a unit. Every run has the replies to some questions."""
    return json.dumps(
        {
            "unit": f"{data}/h/{memory}",
            "runs": {
                str(budget): {"answers": [{"question": q, "text": text} for q, text in replies.items()]}
                for budget, replies in enumerate(runs)
            },
        }
    )


def test_finds_every_open_answer_once() -> None:
    questions = {name: question(name) for name in ("one", "two")} | {"none": question("none", "")}
    found = cases(
        [
            unit(LOCOMO, "mem0", {"one": "A kite in red.", "two": "a red kite"}, {"one": "a kite, in red"}),
            unit(
                LOCOMO, "vector", {"one": "The kite in red", "two": "NOT STATED"}, {"one": "a kite, in red"}
            ),
            # Nobody has to judge an answer to a question without one, or about a made-up user.
            unit(LONGMEMEVAL, "vector", {"two": "a boat", "none": "a boat"}),
            unit("planted", "vector", {"other": "PK4399"}),
            json.dumps({"unit": f"{LOCOMO}/h/summary", "failed": "why"}),
        ],
        questions,
    )
    assert {(case.data, case.question.id, case.reply, case.uses) for case in found.values()} == {
        (LOCOMO, "one", "a kite, in red", 4),
        (LONGMEMEVAL, "two", "a boat", 1),
    }
    assert all(key == case.key for key, case in found.items())


def many(replies: Sequence[int]) -> dict[str, Case]:
    """Return cases for many questions. Each number is how often one of the replies was given."""
    found = {}
    for data, count in ((LONGMEMEVAL, 80), (LOCOMO, 400)):
        for number in range(count):
            for place, uses in enumerate(replies):
                key = f"{data}-{number}-{place}"
                found[key] = Case(key, data, question(f"{data}-{number}"), f"reply {place}", uses)
    return found


def test_draws_the_planned_number_and_no_question_twice() -> None:
    drawn = draw(many([1, 1, 1]))
    assert [part for part, _ in drawn] == [CHOOSE] * 60 + [TEST] * 140
    for part, numbers in LABELS.items():
        assert Counter(case.data for name, case in drawn if name == part) == numbers
    assert len({case.question.id for _, case in drawn}) == 200
    # The same answers again, so that a person can go on.
    assert draw(many([1, 1, 1])) == drawn
    # Both benchmarks are mixed, so that a person does not get used to one of them.
    assert len({case.data for _, case in drawn[:20]}) == 2


def test_draws_a_reply_as_often_as_it_was_given() -> None:
    common = sum(case.reply == "reply 0" for _, case in draw(many([9, 1])))
    assert 165 <= common <= 195


def test_needs_enough_questions() -> None:
    few = {key: case for key, case in many([1]).items() if not key.startswith(f"{LONGMEMEVAL}-7")}
    draw(few)
    few = {key: case for key, case in few.items() if case.data == LOCOMO}
    with pytest.raises(ValueError, match="longmemeval has only 0 questions with an open answer"):
        draw(few)


def test_a_judge_gets_the_same_rules_as_a_person_and_nothing_about_the_memory() -> None:
    system, case = prompt(Case("k", LOCOMO, question("today"), "a kite", 7))
    assert all(rule in system for rule in RULES)
    assert system.endswith("End with one word: RIGHT or WRONG.")
    assert case == (
        "Asked on 12 January 2024: What did I buy, today?\n\nExpected answer: a red kite\n\nReply: a kite"
    )


@pytest.mark.parametrize(
    ("text", "label"),
    [
        (GPT_OSS.format("RIGHT?", "WRONG"), WRONG),
        (GEMMA.format("It may be WRONG.", "RIGHT"), RIGHT),
        ("RIGHT", RIGHT),
        ("It is not WRONG, so: **RIGHT**.", RIGHT),
        # Cut off while thinking, or without a word that counts.
        (GPT_OSS.format("This is RIGHT", "").partition("<|end|>")[0], UNCLEAR),
        (GEMMA.format("This is WRONG", "").partition("<channel|>")[0], UNCLEAR),
        (GEMMA.format("RIGHT", "I cannot say."), UNCLEAR),
        ("That is right.", UNCLEAR),
        ("", UNCLEAR),
    ],
)
def test_reads_the_last_word_after_the_thoughts(text: str, label: Label) -> None:
    assert verdict(text) is label


def test_the_first_part_chooses_the_judge_and_the_second_tests_it() -> None:
    drawn = draw(many([1]))
    keys = [case.key for _, case in drawn]
    # A person who cannot tell in four cases, two in each part.
    labels = {key: RIGHT if place % 2 else WRONG for place, key in enumerate(keys)}
    labels |= dict.fromkeys([keys[0], keys[1], keys[60], keys[61]], UNCLEAR)

    def judge(*mistakes: int, unread: Sequence[int] = ()) -> dict[str, Label]:
        """Return verdicts like the labels, but for the cases at some places."""
        other = {RIGHT: WRONG, WRONG: RIGHT}
        verdicts = {key: other[labels[key]] if n in mistakes else labels[key] for n, key in enumerate(keys)}
        # One of them has no verdict at all, as after a job that was stopped.
        return {key: UNCLEAR if n in unread else v for n, (key, v) in enumerate(verdicts.items())}

    # The first is perfect in the second part, which must not play a role.
    judges = {"a": judge(2, 3, 4), "b": judge(5, 62, 63, 65, unread=[70, 71, 72])}
    found = assess(drawn, labels, judges)
    assert found["chosen"] == "b"
    assert {name: (each.same, each.total) for name, each in found["choice"].items()} == {
        "a": (55, 58),
        "b": (57, 58),
    }
    test = found["test"]
    assert (test.same, test.total, test.lenient, test.strict, test.unread) == (132, 138, 1, 2, 3)
    assert found["passed"]
    assert {data: each.total for data, each in found["by data"].items()} == {
        data: sum(1 for key in keys[62:] if key.startswith(data)) for data in (LONGMEMEVAL, LOCOMO)
    }
    # One more mistake, and it is not good enough.
    assert not assess(drawn, labels, {"b": judge(5, 62, 63, 65, 66, unread=[70, 71, 72])})["passed"]


def test_waits_until_every_answer_has_a_label() -> None:
    drawn = draw(many([1]))
    labels = {case.key: RIGHT for _, case in drawn[3:]}
    with pytest.raises(ValueError, match="3 of 200 answers have no label yet"):
        assess(drawn, labels, {"a": labels})


@pytest.mark.parametrize(
    ("hits", "total", "low", "high"),
    # The first is the example of Newcombe (1998), table I. The second has a simple formula: n / (n + z²).
    [(81, 263, 0.2553, 0.3662), (10, 10, 0.7225, 1.0), (0, 10, 0.0, 0.2775)],
)
def test_the_interval_of_a_share(hits: int, total: int, low: float, high: float) -> None:
    assert interval(hits, total) == pytest.approx((low, high), abs=1e-4)
