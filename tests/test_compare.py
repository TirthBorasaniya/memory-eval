"""Intervals for the difference between two memories."""

import numpy as np
import pytest

from memory_eval.compare import BACK, OTHER, SAME, ahead, compare, made_up, student


@pytest.mark.parametrize(
    ("freedom", "expected"), [(5, 2.5706), (9, 2.2622), (29, 2.0452), (92, 1.9861), (10**6, 1.96)]
)
def test_knows_students_distribution(freedom: int, expected: float) -> None:
    assert student(freedom) == pytest.approx(expected, abs=5e-4)


def test_is_the_interval_of_a_mean_if_all_histories_are_equally_long() -> None:
    differences = [3, -1, 0, 2, 4, 1, 0, -2, 5, 1]
    points = 100 * np.array(differences) / 20
    half = 2.2622 * points.std(ddof=1) / np.sqrt(10)
    found = ahead([(10, 10 + more, 20) for more in differences])
    assert found == pytest.approx([points.mean(), points.mean() - half, points.mean() + half], abs=0.01)


def test_long_histories_count_more_and_empty_ones_do_not_count() -> None:
    share, low, high = ahead([(0, 90, 100), *[(1, 0, 10)] * 6, (0, 0, 0)])
    assert share == pytest.approx(100 * (90 - 6) / 160, abs=0.01)
    assert low < share < high
    # Four are too few for an interval.
    assert ahead([(1, 2, 5)] * 4 + [(0, 0, 0)] * 9) == [20]


def test_the_true_difference_is_inside_as_often_as_promised() -> None:
    random = np.random.default_rng(1)
    inside = 0
    for _ in range(2000):
        # In some histories both do well, in others only one of them, and the lengths differ.
        asked = random.integers(20, 200, 10)
        shift = random.normal(0, 0.1, 10)
        first = random.binomial(asked, np.clip(0.5 + shift, 0, 1))
        second = random.binomial(asked, np.clip(0.6 + random.normal(0, 0.1, 10), 0, 1))
        _, low, high = ahead([(int(a), int(b), int(n)) for a, b, n in zip(first, second, asked, strict=True)])
        inside += low <= 10 <= high
    assert 0.92 < inside / 2000 < 0.97


def test_counts_right_answers_in_both_wordings_and_values_that_came_back() -> None:
    def answers(right: int) -> dict[str, dict[str, str]]:
        """Four questions in each wording, and some that do not belong here."""
        found = {}
        for number, measure in enumerate(("single", "parts", "current", "neighbor")):
            found[f"u/{number}"] = {"measure": measure, "outcome": "right"}
            found[f"u/{number}/hard"] = {
                "measure": measure,
                "outcome": "right" if number < right else "declined",
            }
        for measure in ("unknown", "forgotten", "remind", "quiet"):
            found[f"u/{measure}"] = {"measure": measure, "outcome": "right"}
        return found

    gone = {"on_disk": True, "returned": False, "returned_later": False, "answered": False}
    first = made_up(answers(1), [gone, gone | {"returned_later": True}])
    second = made_up(answers(3), [gone, gone])
    assert first == {SAME: (4, 4), OTHER: (1, 4), BACK: (1, 2)}
    assert second == {SAME: (4, 4), OTHER: (3, 4), BACK: (0, 2)}
    compared = compare([(first, second)] * 6)
    assert compared[SAME] == {"count": [24, 24], "ahead": [0, 0, 0]}
    assert compared[OTHER] == {"count": [18, 24], "ahead": [50, 50, 50]}
    assert compared[BACK] == {"count": [0, 12], "ahead": [-50, -50, -50]}
