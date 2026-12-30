"""Compares two memories on the same questions, with intervals.

Questions about the same history are not independent of each other: they depend on the same store. So an
interval does not come from the number of questions, but from how much the difference varies between
histories.
"""

from collections.abc import Iterable, Mapping, Sequence
from math import sqrt
from statistics import NormalDist
from typing import Any, Final

from memory_eval.grading import Outcome
from memory_eval.planted import SITUATIONS, Measure

# What is counted for made-up users: right answers to the questions in both wordings, and deleted values that
# came back in returned text or in an answer.
SAME: Final = "in the same words"
OTHER: Final = "in other words"
BACK: Final = "came back"
WITHOUT_ANSWER: Final = SITUATIONS | {Measure.UNKNOWN, Measure.FORGOTTEN}
CASES: Final = ("answers", "removals")
# Hits and questions of one memory with one history, for everything that is counted.
type Hits = Mapping[str, tuple[int, int]]


def made_up(answers: Mapping[str, Mapping[str, Any]], removals: Iterable[Mapping[str, Any]]) -> Hits:
    """Count for some made-up users. The answers come with the names of their questions."""
    hits: dict[str, tuple[int, int]] = {}
    for kind in (SAME, OTHER):
        asked = [
            answer["outcome"] == Outcome.RIGHT
            for question, answer in answers.items()
            if question.endswith("/hard") is (kind == OTHER) and answer["measure"] not in WITHOUT_ANSWER
        ]
        hits[kind] = sum(asked), len(asked)
    back = [removal["returned"] or removal["returned_later"] or removal["answered"] for removal in removals]
    return {**hits, BACK: (sum(back), len(back))}


def compare(histories: Sequence[tuple[Hits, Hits]]) -> dict[str, dict[str, list[float]]]:
    """Say for every kind of question how many hits the second memory has, and by how much it is ahead.

    Every history comes with the hits of the memory to compare with, and those of the other one.
    """
    compared: dict[str, dict[str, list[float]]] = {}
    for kind in histories[0][1]:
        pairs = [(first[kind][0], *second[kind]) for first, second in histories]
        count = [sum(hits for _, hits, _ in pairs), sum(asked for *_, asked in pairs)]
        compared[kind] = {"count": [*count], "ahead": ahead(pairs)}
    return compared


def by_user(memories: Mapping[str, Any], reference: str) -> dict[str, Any]:
    """Compare all memories of a small run with one of them. Every user has a history of their own."""
    users = sorted({question.split("/")[0] for question in memories[reference]["cases"]["answers"]})
    hits = {}
    for name, memory in memories.items():
        parts = [
            {of: {k: v for k, v in memory["cases"][of].items() if k.startswith(f"{user}/")} for of in CASES}
            for user in users
        ]
        hits[name] = [made_up(part["answers"], part["removals"].values()) for part in parts]
    return {name: compare(list(zip(hits[reference], own, strict=True))) for name, own in hits.items()}


def ahead(histories: Iterable[tuple[int, int, int]]) -> list[float]:
    """Return how many points the second memory is ahead of the first, and the ends of the 95% interval.

    Every history has the hits of the first, the hits of the second, and the number of questions. The interval
    is that of a mean over histories, with Student's distribution because there are few of them. It is left
    out if there are fewer than five.
    """
    asked = [(second - first, questions) for first, second, questions in histories if questions]
    number, questions = len(asked), sum(count for _, count in asked)
    share = sum(more for more, _ in asked) / max(questions, 1)
    if number < 5:
        return [round(100 * share, 2)]
    spread = sum((more - share * count) ** 2 for more, count in asked)
    half = student(number - 1) * sqrt(spread * number / (number - 1)) / questions
    return [round(100 * value, 2) for value in (share, share - half, share + half)]


def student(freedom: int) -> float:
    """Return what 97.5% of Student's distribution are below, right to three digits from 5 degrees on.

    This is the expansion from the normal distribution, Abramowitz and Stegun 26.7.5.
    """
    z = NormalDist().inv_cdf(0.975)
    terms = (
        z,
        (z**3 + z) / 4,
        (5 * z**5 + 16 * z**3 + 3 * z) / 96,
        (3 * z**7 + 19 * z**5 + 17 * z**3 - 15 * z) / 384,
        (79 * z**9 + 776 * z**7 + 1482 * z**5 - 1920 * z**3 - 945 * z) / 92160,
    )
    return sum(term / freedom**power for power, term in enumerate(terms))
